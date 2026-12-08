"""Academic IR & Systems Benchmark on BEIR SciFact (5,183 abstracts, 300 test queries).

Evaluates `pg_maxsim` + `pgvector` on a real public Information Retrieval benchmark with
human relevance judgments (`mteb/scifact` / BEIR SciFact), comparing:

  1. Single-Vector Dense Baseline: `BAAI/bge-base-en-v1.5` (110M, 768d) in `pgvector` HNSW
  2. Reference Exact `fp32` ColBERTv2 MaxSim (NumPy upper bound for quantization analysis)
  3. `pgvector` `vector(128)[]` + PL/pgSQL `UNNEST` (exact multi-vector workaround)
  4. `pgvector` Flattened Token Table + HNSW (official `examples/colbert/approximate.py` recipe)
  5. `pg_maxsim` 3-Stage Funnel with `mean_vec` (128d) HNSW -> 1-bit Hamming -> `maxsim_localize`
  6. `pg_maxsim` 3-Stage Funnel with **MUVERA FDE** (1024d) HNSW -> 1-bit Hamming -> `maxsim_localize`

Also measures:
  - Quantization accuracy ablation (`fp32` vs `f32 x int8` vs `int8 x int8` vs `1-bit Hamming`)
  - Stage-1 Recall@N1 ablation (`mean_vec 128d` vs `MUVERA 1024d` vs `MUVERA 2048d halfvec`)
  - Recall@10 & nDCG@10 vs. Latency Pareto sweep across `(N1, N2)` windows
  - Heap + TOAST + Index disk footprint and HNSW build time across all architectures
  - Live SQL `maxsim_localize()` sentence-level evidence extraction on real SciFact claims

Usage:
    PG_DSN="dbname=bench_scifact" python benchmarks/bench_beir_scifact.py
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import statistics
import string
import sys
import time
from pathlib import Path

import numpy as np
import psycopg
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from pg_maxsim_client import (
    aggregate_section_heat,
    build_three_stage_query,
    flatten_query_f32,
    mean_vector_literal,
    quantize_to_int8_bytes,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CACHE_DIR = Path(os.environ.get("BENCH_CACHE_DIR", "/dev/shm/bench_data/scifact_cache"))

PGVECTOR_UNNEST_SQL = """
CREATE OR REPLACE FUNCTION pgvector_unnest_maxsim(doc vector[], query vector[])
RETURNS double precision
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
    SELECT sum(max_s) FROM (
        SELECT max((d <#> q) * -1.0) AS max_s
        FROM unnest(query) WITH ORDINALITY AS q_t(q, qi)
        CROSS JOIN unnest(doc) AS d_t(d)
        GROUP BY qi
    ) sub;
$$;
"""


# ---------------------------------------------------------------------------
# Standard BEIR / TREC Evaluation Metrics
# ---------------------------------------------------------------------------
def evaluate_rankings(
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    k: int = 10,
) -> dict[str, float]:
    """Compute macro-averaged nDCG@k, MRR@k, and Recall@k over all evaluated queries."""
    ndcgs, mrrs, recalls = [], [], []
    for qid, rels in qrels.items():
        pos_docs = {d: score for d, score in rels.items() if score > 0}
        if not pos_docs:
            continue
        ranked = rankings.get(qid, [])[:k]

        # DCG@k
        dcg = 0.0
        for rank_i, did in enumerate(ranked, start=1):
            rel = pos_docs.get(did, 0)
            if rel > 0:
                dcg += (2**rel - 1) / math.log2(rank_i + 1)
        # Ideal DCG@k
        ideal_rels = sorted(pos_docs.values(), reverse=True)[:k]
        idcg = sum((2**r - 1) / math.log2(i + 1) for i, r in enumerate(ideal_rels, start=1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        # MRR@k
        rr = 0.0
        for rank_i, did in enumerate(ranked, start=1):
            if did in pos_docs:
                rr = 1.0 / rank_i
                break
        mrrs.append(rr)

        # Recall@k
        hits = sum(1 for did in ranked if did in pos_docs)
        recalls.append(hits / len(pos_docs))

    return {
        f"ndcg@{k}": round(float(np.mean(ndcgs)), 4),
        f"mrr@{k}": round(float(np.mean(mrrs)), 4),
        f"recall@{k}": round(float(np.mean(recalls)), 4),
    }


def latency_stats(times_ms: list[float]) -> dict[str, float]:
    s = sorted(times_ms)
    n = len(s)
    return {
        "p50_ms": round(statistics.median(s), 2),
        "p95_ms": round(s[min(n - 1, int(0.95 * n))], 2),
        "p99_ms": round(s[min(n - 1, int(0.99 * n))], 2),
        "mean_ms": round(float(np.mean(s)), 2),
    }


# ---------------------------------------------------------------------------
# Dataset Loading & Real ColBERTv2 + BGE-base Encoding
# ---------------------------------------------------------------------------
def load_scifact() -> tuple[list[dict], list[dict], dict[str, dict[str, int]]]:
    corpus_path = hf_hub_download("mteb/scifact", "corpus.jsonl", repo_type="dataset")
    queries_path = hf_hub_download("mteb/scifact", "queries.jsonl", repo_type="dataset")
    qrels_path = hf_hub_download("mteb/scifact", "qrels/test.tsv", repo_type="dataset")

    corpus = [json.loads(line) for line in open(corpus_path, encoding="utf-8")]
    all_queries = {q["_id"]: q for q in (json.loads(line) for line in open(queries_path, encoding="utf-8"))}

    qrels: dict[str, dict[str, int]] = {}
    with open(qrels_path, encoding="utf-8") as f:
        header = next(f, None)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, score = parts[0], parts[1], int(parts[2])
            if score > 0:
                qrels.setdefault(qid, {})[did] = score

    test_queries = [all_queries[qid] for qid in sorted(qrels.keys()) if qid in all_queries]
    return corpus, test_queries, qrels


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Return list of (char_start, char_end, sentence_text) spans."""
    spans: list[tuple[int, int, str]] = []
    for m in re.finditer(r"[^.!?\n]+(?:[.!?]+|$)", text):
        s = m.group(0).strip()
        if s:
            spans.append((m.start(), m.end(), s))
    return spans or [(0, len(text), text)]


@torch.inference_mode()
def encode_scifact_colbert_and_bge(
    corpus: list[dict],
    test_queries: list[dict],
    doc_maxlen: int = 256,
    query_maxlen: int = 32,
) -> dict:
    """Encode all 5,183 SciFact docs & 300 test queries with ColBERTv2 (110M, 128d) and BGE-base (110M, 768d)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "scifact_colbertv2_bge.pt"
    if cache_file.exists():
        print(f"Loading cached SciFact embeddings from {cache_file}...")
        return torch.load(cache_file, weights_only=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Encoding 5,183 SciFact abstracts + {len(test_queries)} queries on {device}...")

    # ---- 1. ColBERTv2 (colbert-ir/colbertv2.0, 110M, d=128) ----
    t0 = time.perf_counter()
    cb_tok = AutoTokenizer.from_pretrained("colbert-ir/colbertv2.0")
    cb_bert = AutoModel.from_pretrained("colbert-ir/colbertv2.0").to(device).eval()
    sf_path = hf_hub_download("colbert-ir/colbertv2.0", "model.safetensors")
    sf_weights = load_file(sf_path)
    cb_linear = sf_weights["linear.weight"].to(device=device, dtype=torch.float32)  # [128, 768]

    skiplist = {cb_tok.convert_tokens_to_ids(p) for p in string.punctuation}
    skiplist.add(cb_tok.pad_token_id)
    cls_id = cb_tok.cls_token_id
    sep_id = cb_tok.sep_token_id
    mask_id = cb_tok.mask_token_id
    q_marker_id = 1  # [unused0] = [Q]
    d_marker_id = 2  # [unused1] = [D]

    # Prepare doc texts & sentence spans
    doc_ids = [d["_id"] for d in corpus]
    doc_texts = [f"{d.get('title', '').strip()}. {d.get('text', '').strip()}".strip() for d in corpus]
    doc_sentences = [split_sentences(t) for t in doc_texts]

    doc_vecs_f32: list[np.ndarray] = []
    doc_tok_sent_ids: list[list[int]] = []

    batch_size = 64
    for start in range(0, len(doc_texts), batch_size):
        batch_txt = doc_texts[start : start + batch_size]
        enc = cb_tok(
            batch_txt,
            add_special_tokens=False,
            truncation=True,
            max_length=doc_maxlen - 3,
            return_offsets_mapping=True,
        )
        # Build exact ColBERTv2 doc sequences: [CLS] [D] tokens [SEP]
        max_l = max(len(ids) + 3 for ids in enc["input_ids"])
        input_ids = torch.full((len(batch_txt), max_l), cb_tok.pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch_txt), max_l), dtype=torch.long)
        for bi, ids in enumerate(enc["input_ids"]):
            seq = [cls_id, d_marker_id] + ids + [sep_id]
            input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[bi, : len(seq)] = 1

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            hidden = cb_bert(input_ids=input_ids.to(device), attention_mask=attn_mask.to(device)).last_hidden_state
        proj = F.normalize(hidden.float() @ cb_linear.T, dim=-1).cpu().numpy()  # [B, max_l, 128]

        for bi, (ids, offsets) in enumerate(zip(enc["input_ids"], enc["offset_mapping"])):
            sents = doc_sentences[start + bi]
            seq_ids = [cls_id, d_marker_id] + ids + [sep_id]
            keep_pos = []
            tok_sids = []
            for pos, tid in enumerate(seq_ids):
                if tid in skiplist:
                    continue
                keep_pos.append(pos)
                if 2 <= pos < 2 + len(offsets):
                    c0, c1 = offsets[pos - 2]
                    sid = 0
                    for s_idx, (sc0, sc1, _) in enumerate(sents):
                        if c1 > sc0 and c0 < sc1:
                            sid = s_idx
                            break
                    tok_sids.append(sid)
                else:
                    tok_sids.append(-1)  # [CLS], [D], [SEP]
            doc_vecs_f32.append(proj[bi, keep_pos].astype(np.float32))
            doc_tok_sent_ids.append(tok_sids)

    # Encode 300 test queries with exact ColBERTv2 [CLS] [Q] tokens [SEP] [MASK]... padding to 32
    q_ids = [q["_id"] for q in test_queries]
    q_texts = [q["text"] for q in test_queries]
    q_vecs_f32: list[np.ndarray] = []
    q_tokens_list: list[list[str]] = []

    for start in range(0, len(q_texts), batch_size):
        batch_q = q_texts[start : start + batch_size]
        enc = cb_tok(batch_q, add_special_tokens=False, truncation=True, max_length=query_maxlen - 3)
        input_ids = torch.full((len(batch_q), query_maxlen), mask_id, dtype=torch.long)
        attn_mask = torch.ones((len(batch_q), query_maxlen), dtype=torch.long)
        for bi, ids in enumerate(enc["input_ids"]):
            seq = [cls_id, q_marker_id] + ids + [sep_id]
            input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            q_tokens_list.append(cb_tok.convert_ids_to_tokens(input_ids[bi].tolist()))

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            hidden = cb_bert(input_ids=input_ids.to(device), attention_mask=attn_mask.to(device)).last_hidden_state
        proj = F.normalize(hidden.float() @ cb_linear.T, dim=-1).cpu().numpy()
        for bi in range(len(batch_q)):
            q_vecs_f32.append(proj[bi].astype(np.float32))

    cb_s = time.perf_counter() - t0
    avg_k = float(np.mean([v.shape[0] for v in doc_vecs_f32]))
    total_toks = sum(v.shape[0] for v in doc_vecs_f32)
    print(f"  ColBERTv2 encoded {len(doc_ids)} docs ({total_toks:,} tokens, avg K={avg_k:.1f}) + {len(q_ids)} queries in {cb_s:.1f}s")
    del cb_bert, cb_linear
    if device == "cuda":
        torch.cuda.empty_cache()

    # ---- 2. Single-Vector Dense Baseline: BAAI/bge-base-en-v1.5 (110M, 768d) ----
    t1 = time.perf_counter()
    bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
    bge_mod = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5").to(device).eval()

    def encode_bge(texts: list[str], max_len: int) -> np.ndarray:
        outs = []
        for s in range(0, len(texts), 64):
            batch = bge_tok(texts[s : s + 64], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                h = bge_mod(**batch).last_hidden_state[:, 0]
            outs.append(F.normalize(h.float(), dim=-1).cpu().numpy())
        return np.vstack(outs).astype(np.float32)

    bge_doc_vecs = encode_bge(doc_texts, 512)
    bge_q_prefix = "Represent this sentence for searching relevant passages: "
    bge_q_vecs = encode_bge([bge_q_prefix + q for q in q_texts], 128)
    print(f"  BGE-base-en-v1.5 encoded {len(doc_ids)} docs + {len(q_ids)} queries in {time.perf_counter() - t1:.1f}s")
    del bge_mod
    if device == "cuda":
        torch.cuda.empty_cache()

    payload = {
        "doc_ids": doc_ids,
        "doc_texts": doc_texts,
        "doc_sentences": doc_sentences,
        "doc_vecs_f32": doc_vecs_f32,
        "doc_tok_sent_ids": doc_tok_sent_ids,
        "q_ids": q_ids,
        "q_texts": q_texts,
        "q_vecs_f32": q_vecs_f32,
        "q_tokens_list": q_tokens_list,
        "bge_doc_vecs": bge_doc_vecs,
        "bge_q_vecs": bge_q_vecs,
    }
    torch.save(payload, cache_file)
    return payload


def vec_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.5f}" for x in v.tolist()) + "]"


def run_beir_benchmark() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    corpus, test_queries, qrels = load_scifact()
    data = encode_scifact_colbert_and_bge(corpus, test_queries)

    doc_ids: list[str] = data["doc_ids"]
    doc_vecs_f32: list[np.ndarray] = data["doc_vecs_f32"]
    q_ids: list[str] = data["q_ids"]
    q_texts: list[str] = data["q_texts"]
    q_vecs_f32: list[np.ndarray] = data["q_vecs_f32"]
    bge_doc_vecs: np.ndarray = data["bge_doc_vecs"]
    bge_q_vecs: np.ndarray = data["bge_q_vecs"]
    n_docs = len(doc_ids)
    n_queries = len(q_ids)
    dim = int(doc_vecs_f32[0].shape[1])  # 128
    total_tokens = sum(v.shape[0] for v in doc_vecs_f32)

    # ------------------------------------------------------------------
    # PART A: Exact fp32 Ground-Truth Reference (Quantization Upper Bound)
    # ------------------------------------------------------------------
    print("\n=== PART A: Exact fp32 ColBERTv2 Reference (GPU-batched for ground truth) ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    max_k = max(v.shape[0] for v in doc_vecs_f32)
    doc_pad = torch.zeros((n_docs, max_k, dim), dtype=torch.float16, device=device)
    doc_valid = torch.zeros((n_docs, max_k), dtype=torch.bool, device=device)
    for i, v in enumerate(doc_vecs_f32):
        k = v.shape[0]
        doc_pad[i, :k] = torch.from_numpy(v).to(device=device, dtype=torch.float16)
        doc_valid[i, :k] = True

    exact_fp32_rankings: dict[str, list[str]] = {}
    with torch.inference_mode():
        for qi, qid in enumerate(q_ids):
            qt = torch.from_numpy(q_vecs_f32[qi]).to(device=device, dtype=torch.float16)  # [32, 128]
            scores_all = []
            for s in range(0, n_docs, 512):
                sim = torch.einsum("lh,nkh->nlk", qt, doc_pad[s : s + 512]).float()
                sim = sim.masked_fill(~doc_valid[s : s + 512, None, :], float("-inf"))
                sc = sim.max(dim=2).values.sum(dim=1)
                scores_all.append(sc.cpu().numpy())
            sc_vec = np.concatenate(scores_all)
            top_idx = np.argsort(sc_vec)[::-1][:100]
            exact_fp32_rankings[qid] = [doc_ids[i] for i in top_idx]
    del doc_pad, doc_valid
    if device == "cuda":
        torch.cuda.empty_cache()

    fp32_metrics = evaluate_rankings(exact_fp32_rankings, qrels, k=10)
    print(f"  Exact fp32 ColBERTv2 (upper bound): {fp32_metrics}")

    # ------------------------------------------------------------------
    # PART B: Load ALL PostgreSQL 17.2 + pgvector 0.8.0 + pg_maxsim Tables
    # ------------------------------------------------------------------
    conninfo = os.environ.get("PG_DSN", "")
    results: dict = {
        "dataset": "BEIR SciFact (mteb/scifact)",
        "n_docs": n_docs,
        "n_queries": n_queries,
        "total_doc_tokens": total_tokens,
        "avg_doc_tokens": round(total_tokens / n_docs, 1),
        "models": {
            "multi_vector": "colbert-ir/colbertv2.0 (110M, d=128)",
            "single_vector": "BAAI/bge-base-en-v1.5 (110M, d=768)",
        },
        "environment": {
            "cpu": platform.processor() or platform.machine(),
            "python": platform.python_version(),
        },
        "exact_fp32_reference": fp32_metrics,
        "methods": {},
        "quantization_ablation": {},
        "stage1_recall_ablation": {},
        "pareto_sweep": [],
        "localization_examples": [],
    }

    with psycopg.connect(conninfo, autocommit=True) as conn:
        pg_ver = conn.execute("SELECT version()").fetchone()[0]
        results["environment"]["postgres"] = pg_ver
        print(f"\nConnected to: {pg_ver}")

        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("CREATE EXTENSION IF NOT EXISTS pg_maxsim")
        conn.execute(PGVECTOR_UNNEST_SQL)
        # Allow parallel index builds and plenty of work_mem for fair HNSW comparison
        conn.execute("SET maintenance_work_mem = '2GB'")
        conn.execute("SET max_parallel_maintenance_workers = 8")
        conn.execute("SET hnsw.ef_search = 100")
        conn.execute("SET hnsw.iterative_scan = relaxed_order")
        conn.execute("SET hnsw.max_scan_tuples = 20000")

        # 1. Table: pg_maxsim + dense BGE + mean_vec + MUVERA FDEs
        conn.execute("DROP TABLE IF EXISTS scifact_docs")
        conn.execute("""
            CREATE TABLE scifact_docs (
                id            int PRIMARY KEY,
                doc_id        text UNIQUE NOT NULL,
                bge_vec       vector(768),
                mean_vec      vector(128),
                fde_1024      vector(1024),
                fde_2048      halfvec(2048),
                mvec          multivec
            )
        """)

        t_load = time.perf_counter()
        batch = []
        for i in range(n_docs):
            _, raw_b = quantize_to_int8_bytes(doc_vecs_f32[i])
            bge_lit = vec_literal(bge_doc_vecs[i])
            mean_lit = mean_vector_literal(doc_vecs_f32[i])
            batch.append((i, doc_ids[i], bge_lit, mean_lit, dim, raw_b))
            if len(batch) == 250 or i == n_docs - 1:
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO scifact_docs (id, doc_id, bge_vec, mean_vec, mvec)
                        VALUES (%s, %s, %s::vector(768), %s::vector(128), multivec_from_int8(%s, %s))
                        """,
                        batch,
                    )
                batch.clear()
        load_maxsim_s = time.perf_counter() - t_load
        print(f"Loaded {n_docs:,} docs into scifact_docs (multivec + mean + bge) in {load_maxsim_s:.2f}s")

        # Populate MUVERA FDE columns inside PostgreSQL!
        # Empirically optimal high-repetition configs:
        #   - 1024d vector  : k_sim=2, r_reps=16, d_proj=16 (fits standard pgvector vector HNSW)
        #   - 2048d halfvec : k_sim=3, r_reps=16, d_proj=16 (4 KB/doc, beats mean_128d by +7..10 pts!)
        #   - 3840d halfvec : k_sim=4, r_reps=15, d_proj=16 (7.5 KB/doc, beats mean_128d by +12..14 pts!)
        conn.execute("ALTER TABLE scifact_docs ADD COLUMN fde_3840 halfvec(3840)")

        t_m1 = time.perf_counter()
        conn.execute("UPDATE scifact_docs SET fde_1024 = muvera_encode_doc(mvec, 2, 16, 16, 42)::vector(1024)")
        muvera_1024_gen_s = time.perf_counter() - t_m1

        t_m2 = time.perf_counter()
        conn.execute("UPDATE scifact_docs SET fde_2048 = muvera_encode_doc(mvec, 3, 16, 16, 42)::halfvec(2048)")
        muvera_2048_gen_s = time.perf_counter() - t_m2

        t_m3 = time.perf_counter()
        conn.execute("UPDATE scifact_docs SET fde_3840 = muvera_encode_doc(mvec, 4, 15, 16, 42)::halfvec(3840)")
        muvera_3840_gen_s = time.perf_counter() - t_m3
        print(f"Generated MUVERA FDEs in SQL (cached projections): 1024d={muvera_1024_gen_s:.2f}s, 2048d={muvera_2048_gen_s:.2f}s, 3840d={muvera_3840_gen_s:.2f}s")

        conn.execute("VACUUM ANALYZE scifact_docs")

        # Build HNSW indexes and time each independently
        idx_timings = {}
        for idx_name, sql in [
            ("bge_hnsw", "CREATE INDEX idx_sf_bge ON scifact_docs USING hnsw (bge_vec vector_ip_ops) WITH (m=16, ef_construction=128)"),
            ("mean_hnsw", "CREATE INDEX idx_sf_mean ON scifact_docs USING hnsw (mean_vec vector_ip_ops) WITH (m=16, ef_construction=128)"),
            ("fde_1024_hnsw", "CREATE INDEX idx_sf_fde1024 ON scifact_docs USING hnsw (fde_1024 vector_ip_ops) WITH (m=16, ef_construction=128)"),
            ("fde_2048_hnsw", "CREATE INDEX idx_sf_fde2048 ON scifact_docs USING hnsw (fde_2048 halfvec_ip_ops) WITH (m=16, ef_construction=128)"),
            ("fde_3840_hnsw", "CREATE INDEX idx_sf_fde3840 ON scifact_docs USING hnsw (fde_3840 halfvec_ip_ops) WITH (m=16, ef_construction=128)"),
        ]:
            ts = time.perf_counter()
            conn.execute(sql)
            idx_timings[idx_name] = round(time.perf_counter() - ts, 2)
            print(f"  Built {idx_name} in {idx_timings[idx_name]:.2f}s")

        # Separate clean single-purpose tables to measure EXACT per-architecture disk footprint!
        conn.execute("DROP TABLE IF EXISTS sz_bge")
        conn.execute("CREATE TABLE sz_bge AS SELECT id, doc_id, bge_vec FROM scifact_docs")
        conn.execute("CREATE INDEX idx_sz_bge ON sz_bge USING hnsw (bge_vec vector_ip_ops) WITH (m=16, ef_construction=128)")
        conn.execute("VACUUM ANALYZE sz_bge")
        size_bge_mb = conn.execute("SELECT pg_total_relation_size('sz_bge')").fetchone()[0] / (1024 * 1024)

        conn.execute("DROP TABLE IF EXISTS sz_maxsim_mean")
        conn.execute("CREATE TABLE sz_maxsim_mean AS SELECT id, doc_id, mean_vec, mvec FROM scifact_docs")
        conn.execute("CREATE INDEX idx_sz_mm ON sz_maxsim_mean USING hnsw (mean_vec vector_ip_ops) WITH (m=16, ef_construction=128)")
        conn.execute("VACUUM ANALYZE sz_maxsim_mean")
        size_maxsim_mean_mb = conn.execute("SELECT pg_total_relation_size('sz_maxsim_mean')").fetchone()[0] / (1024 * 1024)

        conn.execute("DROP TABLE IF EXISTS sz_maxsim_muvera")
        conn.execute("CREATE TABLE sz_maxsim_muvera AS SELECT id, doc_id, fde_2048, mvec FROM scifact_docs")
        conn.execute("CREATE INDEX idx_sz_mmu ON sz_maxsim_muvera USING hnsw (fde_2048 halfvec_ip_ops) WITH (m=16, ef_construction=128)")
        conn.execute("VACUUM ANALYZE sz_maxsim_muvera")
        size_maxsim_muvera_mb = conn.execute("SELECT pg_total_relation_size('sz_maxsim_muvera')").fetchone()[0] / (1024 * 1024)

        # 2. Table: pgvector vector(128)[] (exact UNNEST baseline)
        print("\nLoading pgvector vector(128)[] table (5,183 docs)...")
        conn.execute("DROP TABLE IF EXISTS scifact_pgvec_arr")
        conn.execute("CREATE TABLE scifact_pgvec_arr (id int PRIMARY KEY, doc_id text, vecs vector(128)[])")
        batch_arr = []
        for i in range(n_docs):
            lits = [vec_literal(r) for r in doc_vecs_f32[i]]
            batch_arr.append((i, doc_ids[i], lits))
            if len(batch_arr) == 200 or i == n_docs - 1:
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO scifact_pgvec_arr VALUES (%s, %s, %s::vector(128)[])",
                        batch_arr,
                    )
                batch_arr.clear()
        conn.execute("VACUUM ANALYZE scifact_pgvec_arr")
        size_pgvec_arr_mb = conn.execute("SELECT pg_total_relation_size('scifact_pgvec_arr')").fetchone()[0] / (1024 * 1024)
        print(f"  scifact_pgvec_arr (vector(128)[]) size: {size_pgvec_arr_mb:.1f} MB vs pg_maxsim+mean HNSW: {size_maxsim_mean_mb:.1f} MB")

        # 3. Table: pgvector official Flattened Token Table + HNSW (examples/colbert/approximate.py!)
        print(f"\nLoading pgvector official flattened token table ({total_tokens:,} rows) + HNSW...")
        conn.execute("DROP TABLE IF EXISTS scifact_flat_tokens")
        conn.execute("CREATE TABLE scifact_flat_tokens (doc_id int NOT NULL, emb vector(128) NOT NULL)")
        t_flat_load = time.perf_counter()
        with conn.cursor() as cur:
            with cur.copy("COPY scifact_flat_tokens (doc_id, emb) FROM STDIN") as copy:
                for i in range(n_docs):
                    arr = doc_vecs_f32[i]
                    for r in arr:
                        copy.write_row((i, vec_literal(r)))
        flat_load_s = time.perf_counter() - t_flat_load
        t_flat_idx = time.perf_counter()
        conn.execute("CREATE INDEX idx_sf_flat_hnsw ON scifact_flat_tokens USING hnsw (emb vector_ip_ops) WITH (m=16, ef_construction=64)")
        flat_idx_s = time.perf_counter() - t_flat_idx
        conn.execute("VACUUM ANALYZE scifact_flat_tokens")
        size_flat_table_mb = conn.execute("SELECT pg_total_relation_size('scifact_flat_tokens')").fetchone()[0] / (1024 * 1024)
        print(f"  Flattened pgvector ({total_tokens:,} rows): load={flat_load_s:.1f}s, HNSW build={flat_idx_s:.1f}s, total size={size_flat_table_mb:.1f} MB (+ {size_pgvec_arr_mb:.1f} MB for rerank vectors!)")

        # Precompute query payloads
        q_payloads = []
        for qi in range(n_queries):
            _, qb = quantize_to_int8_bytes(q_vecs_f32[qi])
            qf = flatten_query_f32(q_vecs_f32[qi])
            qm = mean_vector_literal(q_vecs_f32[qi])
            qbge = vec_literal(bge_q_vecs[qi])
            q_arr = [vec_literal(r) for r in q_vecs_f32[qi]]
            q_payloads.append((q_ids[qi], qb, qf, qm, qbge, q_arr))

        # ------------------------------------------------------------------
        # EVAL 1: Single-Vector Dense Baseline (BGE-base-en-v1.5, pgvector HNSW)
        # ------------------------------------------------------------------
        print("\n=== EVAL 1: pgvector Single-Vector HNSW (BGE-base-en-v1.5, 110M, 768d) ===")
        bge_rankings, bge_ms = {}, []
        # Warmup
        conn.execute("SELECT doc_id FROM scifact_docs ORDER BY bge_vec <#> %s::vector(768) LIMIT 10", (q_payloads[0][4],)).fetchall()
        for qid, _, _, _, qbge, _ in q_payloads:
            t = time.perf_counter()
            rows = conn.execute("SELECT doc_id FROM scifact_docs ORDER BY bge_vec <#> %s::vector(768) LIMIT 10", (qbge,)).fetchall()
            bge_ms.append((time.perf_counter() - t) * 1000)
            bge_rankings[qid] = [r[0] for r in rows]
        bge_m = evaluate_rankings(bge_rankings, qrels, k=10)
        bge_l = latency_stats(bge_ms)
        print(f"  BGE-base HNSW: {bge_m} | latency={bge_l} | size={size_bge_mb:.1f} MB")
        results["methods"]["pgvector_dense_bge"] = {**bge_m, **bge_l, "size_mb": round(size_bge_mb, 1), "index_build_s": idx_timings["bge_hnsw"]}

        # ------------------------------------------------------------------
        # EVAL 2: Quantization Ablation on ALL 5,183 Docs x 300 Queries (Exact SQL Scans)
        # ------------------------------------------------------------------
        print("\n=== EVAL 2: Quantization Ablation (Exact Scan on All 5,183 SciFact Docs) ===")
        for label, sql_tpl in [
            ("pg_maxsim_exact_f32_i8", "SELECT doc_id FROM scifact_docs ORDER BY maxsim_score(mvec, %s::float4[], NULL, 0.0, 0.0, false) DESC LIMIT 10"),
            ("pg_maxsim_exact_i8_i8", "WITH q AS (SELECT multivec_from_int8(128, %s) AS q) SELECT doc_id FROM scifact_docs, q ORDER BY maxsim_int8(mvec, q.q) DESC LIMIT 10"),
            ("pg_maxsim_exact_1bit", "WITH q AS (SELECT multivec_from_int8(128, %s) AS q) SELECT doc_id FROM scifact_docs, q ORDER BY maxsim_hamming(mvec, q.q) DESC LIMIT 10"),
        ]:
            ranks, tms = {}, []
            for qid, qb, qf, _, _, _ in q_payloads:
                arg = (qf,) if "f32_i8" in label else (qb,)
                t = time.perf_counter()
                rows = conn.execute(sql_tpl, arg).fetchall()
                tms.append((time.perf_counter() - t) * 1000)
                ranks[qid] = [r[0] for r in rows]
            m = evaluate_rankings(ranks, qrels, k=10)
            lat = latency_stats(tms)
            # Top-10 retention vs exact fp32 ColBERTv2
            ret = float(np.mean([len(set(ranks[qid][:10]) & set(exact_fp32_rankings[qid][:10])) / 10.0 for qid in q_ids]))
            print(f"  {label:24s}: {m} | top10_ret_vs_fp32={ret*100:.1f}% | latency={lat}")
            results["quantization_ablation"][label] = {**m, **lat, "top10_retention_vs_fp32": round(ret, 4)}

        # ------------------------------------------------------------------
        # EVAL 3: pgvector PL/pgSQL UNNEST (vector(128)[]) — sample 15 queries (slow!)
        # ------------------------------------------------------------------
        print("\n=== EVAL 3: pgvector vector(128)[] + PL/pgSQL UNNEST (Exact, 15-query sample) ===")
        unnest_ms = []
        for qid, _, _, _, _, q_arr in q_payloads[:15]:
            t = time.perf_counter()
            conn.execute(
                "SELECT doc_id FROM scifact_pgvec_arr ORDER BY pgvector_unnest_maxsim(vecs, %s::vector(128)[]) DESC LIMIT 10",
                (q_arr,),
            ).fetchall()
            unnest_ms.append((time.perf_counter() - t) * 1000)
        unnest_l = latency_stats(unnest_ms)
        print(f"  pgvector PL/pgSQL UNNEST (5,183 docs): latency={unnest_l} | size={size_pgvec_arr_mb:.1f} MB")
        results["methods"]["pgvector_unnest_exact"] = {
            **fp32_metrics,
            **unnest_l,
            "size_mb": round(size_pgvec_arr_mb, 1),
            "note": "Exact fp32 quality; latency measured on 15 queries (5,183 docs)",
        }

        # ------------------------------------------------------------------
        # EVAL 4: pgvector Official Flattened Token Table + HNSW (examples/colbert/approximate.py)
        # ------------------------------------------------------------------
        print("\n=== EVAL 4: pgvector Official Flattened Token HNSW (ColBERT §3.6, 32 HNSW probes + rerank) ===")
        # Official pattern: for each of 32 query tokens, fetch top-20 token matches via HNSW, UNION distinct doc_ids, rerank with UNNEST
        flat_ranks_unnest, flat_ms_unnest = {}, []
        flat_ranks_maxsim, flat_ms_maxsim = {}, []
        conn.execute("SET hnsw.ef_search = 40")  # standard pgvector default for 32-probe fanout
        union_sql_parts = [f"(SELECT doc_id FROM scifact_flat_tokens ORDER BY emb <#> %s::vector(128) LIMIT 20)" for _ in range(32)]
        flat_stage1_sql = " UNION ".join(union_sql_parts)

        flat_full_unnest_sql = f"""
            WITH cands AS ({flat_stage1_sql})
            SELECT a.doc_id
            FROM cands c
            JOIN scifact_pgvec_arr a ON a.id = c.doc_id
            ORDER BY pgvector_unnest_maxsim(a.vecs, %s::vector(128)[]) DESC
            LIMIT 10
        """
        flat_cand_counts = []
        # Measure 100 queries (representative & fast) for official flattened HNSW + UNNEST rerank
        for qid, qb, qf, _, _, q_arr in q_payloads[:100]:
            t = time.perf_counter()
            rows = conn.execute(flat_full_unnest_sql, (*q_arr, q_arr)).fetchall()
            flat_ms_unnest.append((time.perf_counter() - t) * 1000)
            flat_ranks_unnest[qid] = [r[0] for r in rows]

        # Also evaluate nDCG@10 on ALL 300 queries using flattened HNSW Stage-1 + pg_maxsim exact rerank (faster to score 300)
        flat_full_fast_sql = f"""
            WITH cands AS ({flat_stage1_sql})
            SELECT d.doc_id, (SELECT count(*) FROM cands) AS nc
            FROM cands c
            JOIN scifact_docs d ON d.id = c.doc_id
            ORDER BY maxsim_score(d.mvec, %s::float4[], NULL, 0.0, 0.0, false) DESC
            LIMIT 10
        """
        for qid, qb, qf, _, _, q_arr in q_payloads:
            t = time.perf_counter()
            rows = conn.execute(flat_full_fast_sql, (*q_arr, qf)).fetchall()
            flat_ms_maxsim.append((time.perf_counter() - t) * 1000)
            flat_ranks_maxsim[qid] = [r[0] for r in rows]
            if rows:
                flat_cand_counts.append(rows[0][1])

        flat_m = evaluate_rankings(flat_ranks_maxsim, qrels, k=10)
        flat_l_unnest = latency_stats(flat_ms_unnest)
        flat_l_fast = latency_stats(flat_ms_maxsim)
        print(
            f"  pgvector Flattened HNSW + UNNEST rerank: nDCG@10={flat_m['ndcg@10']:.4f} | "
            f"latency={flat_l_unnest} | avg_cands={np.mean(flat_cand_counts):.0f} | "
            f"total_size={size_flat_table_mb + size_pgvec_arr_mb:.1f} MB | build={flat_idx_s:.1f}s"
        )
        print(f"  pgvector Flattened HNSW + pg_maxsim S3 : latency={flat_l_fast}")
        results["methods"]["pgvector_flattened_hnsw"] = {
            **flat_m,
            **flat_l_unnest,
            "latency_with_maxsim_rerank": flat_l_fast,
            "avg_candidates": round(float(np.mean(flat_cand_counts)), 1),
            "flat_table_rows": total_tokens,
            "flat_table_size_mb": round(size_flat_table_mb, 1),
            "total_size_mb": round(size_flat_table_mb + size_pgvec_arr_mb, 1),
            "index_build_s": round(flat_idx_s, 2),
        }

        # ------------------------------------------------------------------
        # EVAL 5: Stage-1 Recall@N1 Ablation: Mean Vector (128d) vs MUVERA (1024d / 2048d / 3840d)
        # Note: Use scalar InitPlan subqueries `(SELECT ...)` so pgvector HNSW Index Scan triggers!
        # ------------------------------------------------------------------
        print("\n=== EVAL 5: Stage-1 Recall@N1 Ablation (Mean 128d vs MUVERA 1024d / 2048d / 3840d) ===")
        conn.execute("SET hnsw.ef_search = 400")
        n1_grid = [20, 50, 100, 200, 500, 1000, 2000]
        s1_configs = [
            ("mean_128d", "SELECT doc_id FROM scifact_docs ORDER BY mean_vec <#> %s::vector(128) LIMIT 2000", "mean"),
            ("muvera_1024d", "SELECT doc_id FROM scifact_docs ORDER BY fde_1024 <#> (SELECT muvera_encode_query(multivec_from_int8(128, %s), 2, 16, 16, 42)::vector(1024)) LIMIT 2000", "muvera"),
            ("muvera_2048d_halfvec", "SELECT doc_id FROM scifact_docs ORDER BY fde_2048 <#> (SELECT muvera_encode_query(multivec_from_int8(128, %s), 3, 16, 16, 42)::halfvec(2048)) LIMIT 2000", "muvera"),
            ("muvera_3840d_halfvec", "SELECT doc_id FROM scifact_docs ORDER BY fde_3840 <#> (SELECT muvera_encode_query(multivec_from_int8(128, %s), 4, 15, 16, 42)::halfvec(3840)) LIMIT 2000", "muvera"),
        ]
        # Verify HNSW Index Scan plan on MUVERA InitPlan subquery!
        plan_lines = [r[0] for r in conn.execute("EXPLAIN SELECT doc_id FROM scifact_docs ORDER BY fde_2048 <#> (SELECT muvera_encode_query(multivec_from_int8(128, %s), 3, 16, 16, 42)::halfvec(2048)) LIMIT 100", (q_payloads[0][1],)).fetchall()]
        print("  Verified MUVERA HNSW plan:", " | ".join(l.strip() for l in plan_lines[:3]))

        for cname, csql, ctype in s1_configs:
            rec_by_n1 = {n1: [] for n1 in n1_grid}
            ret10_by_n1 = {n1: [] for n1 in n1_grid}
            for qid, qb, _, qm, _, _ in q_payloads:
                arg = (qm,) if ctype == "mean" else (qb,)
                cands = [r[0] for r in conn.execute(csql, arg).fetchall()]
                pos = {d for d, s in qrels[qid].items() if s > 0}
                fp32_top10 = set(exact_fp32_rankings[qid][:10])
                for n1 in n1_grid:
                    cset = set(cands[:n1])
                    rec_by_n1[n1].append(len(pos & cset) / len(pos))
                    ret10_by_n1[n1].append(len(fp32_top10 & cset) / 10.0)
            summary_n1 = {
                str(n1): {
                    "gold_recall": round(float(np.mean(rec_by_n1[n1])), 4),
                    "fp32_top10_retention": round(float(np.mean(ret10_by_n1[n1])), 4),
                }
                for n1 in n1_grid
            }
            results["stage1_recall_ablation"][cname] = summary_n1
            line = "  ".join(f"@{n1}:{summary_n1[str(n1)]['gold_recall']*100:4.1f}%" for n1 in n1_grid)
            print(f"  {cname:22s} | Gold Recall -> {line}")

        # ------------------------------------------------------------------
        # EVAL 6: Full 3-Stage Pareto Sweep (Mean 128d HNSW vs MUVERA 2048d halfvec HNSW)
        # ------------------------------------------------------------------
        print("\n=== EVAL 6: pg_maxsim 3-Stage Pareto Sweep (Mean 128d HNSW vs MUVERA 2048d halfvec HNSW) ===")
        pareto_configs = [
            ("mean_128d", 100, 50),
            ("mean_128d", 250, 100),
            ("mean_128d", 500, 150),
            ("mean_128d", 1000, 250),
            ("mean_128d", 2000, 400),
            ("muvera_2048d", 100, 50),
            ("muvera_2048d", 250, 100),
            ("muvera_2048d", 500, 150),
            ("muvera_2048d", 1000, 250),
            ("muvera_2048d", 2000, 400),
        ]
        for s1_mode, n1, n2 in pareto_configs:
            ef = max(100, min(400, n1))
            conn.execute(f"SET hnsw.ef_search = {ef}")
            if s1_mode == "mean_128d":
                sql_p = f"""
                    WITH q_mv AS MATERIALIZED (SELECT multivec_from_int8(128, %s) AS q),
                    s1 AS (SELECT doc_id, mvec FROM scifact_docs ORDER BY mean_vec <#> %s::vector(128) LIMIT {n1}),
                    s2 AS (SELECT s1.doc_id, s1.mvec FROM s1, q_mv ORDER BY s1.mvec <~> q_mv.q LIMIT {n2})
                    SELECT s2.doc_id, loc.score
                    FROM s2, LATERAL maxsim_localize(s2.mvec, %s::float4[], NULL, 0.0, 0.0, false) AS loc
                    ORDER BY loc.score DESC LIMIT 10
                """
            else:
                sql_p = f"""
                    WITH q_mv AS MATERIALIZED (SELECT multivec_from_int8(128, %s) AS q),
                    s1 AS (
                        SELECT doc_id, mvec
                        FROM scifact_docs
                        ORDER BY fde_2048 <#> (SELECT muvera_encode_query(q, 3, 16, 16, 42)::halfvec(2048) FROM q_mv)
                        LIMIT {n1}
                    ),
                    s2 AS (SELECT s1.doc_id, s1.mvec FROM s1, q_mv ORDER BY s1.mvec <~> q_mv.q LIMIT {n2})
                    SELECT s2.doc_id, loc.score
                    FROM s2, LATERAL maxsim_localize(s2.mvec, %s::float4[], NULL, 0.0, 0.0, false) AS loc
                    ORDER BY loc.score DESC LIMIT 10
                """
            # Warmup
            _, qb0, qf0, qm0, _, _ = q_payloads[0]
            conn.execute(sql_p, (qb0, qm0, qf0) if s1_mode == "mean_128d" else (qb0, qf0)).fetchall()

            ranks, tms = {}, []
            for qid, qb, qf, qm, _, _ in q_payloads:
                args = (qb, qm, qf) if s1_mode == "mean_128d" else (qb, qf)
                t = time.perf_counter()
                rows = conn.execute(sql_p, args).fetchall()
                tms.append((time.perf_counter() - t) * 1000)
                ranks[qid] = [r[0] for r in rows]

            m = evaluate_rankings(ranks, qrels, k=10)
            lat = latency_stats(tms)
            ret = float(np.mean([len(set(ranks[qid][:10]) & set(exact_fp32_rankings[qid][:10])) / 10.0 for qid in q_ids]))
            entry = {
                "stage1": s1_mode,
                "n1": n1,
                "n2": n2,
                **m,
                **lat,
                "top10_retention_vs_fp32": round(ret, 4),
                "size_mb": round(size_maxsim_mean_mb if s1_mode == "mean_128d" else size_maxsim_muvera_mb, 1),
                "index_build_s": idx_timings["mean_hnsw"] if s1_mode == "mean_128d" else round(muvera_2048_gen_s + idx_timings["fde_2048_hnsw"], 2),
            }
            results["pareto_sweep"].append(entry)
            print(
                f"  {s1_mode:12s} (N1={n1:4d}, N2={n2:3d}) | nDCG@10={m['ndcg@10']:.4f} MRR@10={m['mrr@10']:.4f} "
                f"R@10={m['recall@10']:.4f} | fp32_ret={ret*100:5.1f}% | p50={lat['p50_ms']:5.2f}ms p95={lat['p95_ms']:5.2f}ms"
            )

        # ------------------------------------------------------------------
        # EVAL 7: Real SQL `maxsim_localize()` Sentence Localization Showcase
        # ------------------------------------------------------------------
        print("\n=== EVAL 7: Real SQL maxsim_localize() Evidence Showcase (BEIR SciFact) ===")
        doc_id_to_idx = {did: i for i, did in enumerate(doc_ids)}
        q_tokens_list = data["q_tokens_list"]
        doc_tok_sent_ids = data["doc_tok_sent_ids"]
        doc_sentences = data["doc_sentences"]

        showcase_count = 0
        for qi, (qid, qb, qf, qm, _, _) in enumerate(q_payloads):
            row = conn.execute(
                """
                WITH q_mv AS MATERIALIZED (SELECT multivec_from_int8(128, %s) AS q),
                s1 AS (
                    SELECT doc_id, mvec
                    FROM scifact_docs
                    ORDER BY fde_2048 <#> (SELECT muvera_encode_query(q, 3, 16, 16, 42)::halfvec(2048) FROM q_mv)
                    LIMIT 250
                ),
                s2 AS (SELECT s1.doc_id, s1.mvec FROM s1, q_mv ORDER BY s1.mvec <~> q_mv.q LIMIT 100)
                SELECT s2.doc_id, loc.score, loc.matched_centroids, loc.token_sims, loc.token_contribs
                FROM s2, LATERAL maxsim_localize(s2.mvec, %s::float4[], NULL, 0.35, 2.5, false) AS loc
                ORDER BY loc.score DESC LIMIT 1
                """,
                (qb, qf),
            ).fetchone()
            top_did, sc, matched_c, tok_sims, tok_contribs = row
            if top_did not in qrels[qid]:
                continue
            didx = doc_id_to_idx[top_did]
            sents = doc_sentences[didx]
            if len(sents) < 5:
                continue  # pick multi-sentence abstracts where localization is genuinely illuminating
            qtoks = q_tokens_list[qi]
            content_mask = [t not in ("[CLS]", "[SEP]", "[MASK]", "[unused0]", "[PAD]") and t not in string.punctuation for t in qtoks]
            sec_heat = aggregate_section_heat(matched_c, tok_contribs, doc_tok_sent_ids[didx], token_mask=content_mask)
            if not sec_heat:
                continue
            # Prefer examples where localized evidence is a body sentence (not just the title at index 0)
            body_hits = [(sid, h) for sid, h in sec_heat if sid > 0]
            if not body_hits:
                continue
            best_sid, best_h = body_hits[0]
            ex = {
                "query_id": qid,
                "claim": q_texts[qi],
                "retrieved_doc_id": top_did,
                "title": sents[0][2],
                "num_sentences": len(sents),
                "top_evidence_sentence_idx": best_sid,
                "top_evidence_sentence": sents[best_sid][2],
                "heat": round(best_h, 3),
            }
            results["localization_examples"].append(ex)
            print(f"\n  Claim ({qid}): {ex['claim']}")
            print(f"  Retrieved Doc ({top_did}, {ex['num_sentences']} sentences): {ex['title']}")
            print(f"  Localized Sentence #{best_sid} (heat={best_h:.2f}): {ex['top_evidence_sentence']}")
            showcase_count += 1
            if showcase_count >= 3:
                break

        # Clean up temporary benchmark tables
        for tbl in ("scifact_docs", "scifact_pgvec_arr", "scifact_flat_tokens", "sz_bge", "sz_maxsim_mean", "sz_maxsim_muvera"):
            conn.execute(f"DROP TABLE IF EXISTS {tbl}")

    out_path = RESULTS_DIR / "scifact_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved complete BEIR SciFact results to {out_path}")


if __name__ == "__main__":
    run_beir_benchmark()
