"""Systems Scaling (1K -> 10K -> 50K docs) & SIMD Microbenchmark (AVX2+FMA+POPCNT vs Portable C).

Usage:
    # 1. Measure the portable kernels (make OPTFLAGS="-O3 -DPG_MAXSIM_NO_SIMD" install, then restart)
    PG_DSN="dbname=bench" python benchmarks/bench_scaling_simd.py --mode simd --label portable_c

    # 2. Reinstall the default build (runtime-dispatched AVX2+FMA / POPCNT; check SELECT pg_maxsim_simd()),
    #    then measure SIMD + 1K/10K/50K scaling
    PG_DSN="dbname=bench" python benchmarks/bench_scaling_simd.py --mode all --label avx2_fma_popcnt
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from pg_maxsim_client import (
    build_three_stage_query,
    flatten_query_f32,
    mean_vector_literal,
    quantize_to_int8_bytes,
)

RESULTS_PATH = Path(__file__).resolve().parent / "results" / "scaling_simd_results.json"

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


def stats_ms(vals: list[float]) -> dict[str, float]:
    s = sorted(vals)
    n = len(s)
    return {
        "p50_ms": round(statistics.median(s), 2),
        "p95_ms": round(s[min(n - 1, int(0.95 * n))], 2),
        "p99_ms": round(s[min(n - 1, int(0.99 * n))], 2),
        "min_ms": round(min(s), 2),
    }


def run_simd_microbenchmark(conn: psycopg.Connection, label: str, include_unnest: bool) -> dict:
    """Measure exact scan over 500 docs across d=64 (OmniEVIE) and d=128 (ColBERT/ColPali)."""
    rng = np.random.default_rng(1234)
    n_docs = 500
    n_queries = 15
    out: dict = {}

    for cfg_name, k_doc, dim, q_len in [
        ("omnievie_d64_k128_q20", 128, 64, 20),
        ("colbert_d128_k128_q32", 128, 128, 32),
    ]:
        print(f"\n--- SIMD Microbenchmark [{label}] : {cfg_name} ({n_docs} docs x {n_queries} queries) ---")
        conn.execute("DROP TABLE IF EXISTS simd_mv")
        conn.execute("CREATE TABLE simd_mv (id int PRIMARY KEY, mvec multivec)")

        rows = []
        pgvec_rows = []
        for i in range(n_docs):
            raw = rng.standard_normal((k_doc, dim)).astype(np.float32)
            _, raw_b = quantize_to_int8_bytes(raw)
            rows.append((i, dim, raw_b))
            if include_unnest:
                unit = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
                pgvec_rows.append((i, ["[" + ",".join(f"{x:.4f}" for x in r) + "]" for r in unit]))

        with conn.cursor() as cur:
            cur.executemany("INSERT INTO simd_mv VALUES (%s, multivec_from_int8(%s, %s))", rows)
        conn.execute("VACUUM ANALYZE simd_mv")
        mv_per_doc = conn.execute("SELECT pg_total_relation_size('simd_mv')").fetchone()[0] / n_docs

        queries = []
        for _ in range(n_queries):
            q = rng.standard_normal((q_len, dim)).astype(np.float32)
            q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            _, qb = quantize_to_int8_bytes(q)
            qf = flatten_query_f32(q)
            qw = rng.uniform(0.6, 1.6, size=q_len).astype(np.float32).tolist()
            qpv = ["[" + ",".join(f"{x:.4f}" for x in r) + "]" for r in q] if include_unnest else None
            queries.append((qb, qf, qw, qpv))

        # Warmup
        conn.execute("WITH q AS (SELECT multivec_from_int8(%s,%s) AS q) SELECT id FROM simd_mv, q ORDER BY maxsim_hamming(mvec, q.q) DESC LIMIT 10", (dim, queries[0][0])).fetchall()
        conn.execute("SELECT id FROM simd_mv ORDER BY maxsim_score(mvec, %s::float4[], %s::float4[], 0.38, 2.5, true) DESC LIMIT 10", (queries[0][1], queries[0][2])).fetchall()

        t_ham, t_i8, t_s3 = [], [], []
        for qb, qf, qw, _ in queries:
            t = time.perf_counter()
            conn.execute("WITH q AS (SELECT multivec_from_int8(%s,%s) AS q) SELECT id, maxsim_hamming(mvec, q.q) AS s FROM simd_mv, q ORDER BY s DESC LIMIT 10", (dim, qb)).fetchall()
            t_ham.append((time.perf_counter() - t) * 1000)

            t = time.perf_counter()
            conn.execute("WITH q AS (SELECT multivec_from_int8(%s,%s) AS q) SELECT id, maxsim_int8(mvec, q.q) AS s FROM simd_mv, q ORDER BY s DESC LIMIT 10", (dim, qb)).fetchall()
            t_i8.append((time.perf_counter() - t) * 1000)

            t = time.perf_counter()
            conn.execute("SELECT id, maxsim_score(mvec, %s::float4[], %s::float4[], 0.38, 2.5, true) AS s FROM simd_mv ORDER BY s DESC LIMIT 10", (qf, qw)).fetchall()
            t_s3.append((time.perf_counter() - t) * 1000)

        entry = {
            "multivec_bytes_per_doc": round(mv_per_doc),
            "hamming_1bit": stats_ms(t_ham),
            "int8_x_int8": stats_ms(t_i8),
            "f32_x_int8_s3": stats_ms(t_s3),
        }
        print(f"  1-bit Hamming : {entry['hamming_1bit']}")
        print(f"  int8 x int8   : {entry['int8_x_int8']}")
        print(f"  f32 x int8 S3 : {entry['f32_x_int8_s3']}")

        if include_unnest:
            conn.execute("DROP TABLE IF EXISTS simd_pv")
            conn.execute(f"CREATE TABLE simd_pv (id int PRIMARY KEY, vecs vector({dim})[])")
            with conn.cursor() as cur:
                cur.executemany(f"INSERT INTO simd_pv VALUES (%s, %s::vector({dim})[])", pgvec_rows)
            conn.execute("VACUUM ANALYZE simd_pv")
            pv_per_doc = conn.execute("SELECT pg_total_relation_size('simd_pv')").fetchone()[0] / n_docs
            t_un = []
            # 6 queries is plenty for slow UNNEST (~175-400ms each)
            for _, _, _, qpv in queries[:6]:
                t = time.perf_counter()
                conn.execute(f"SELECT id, pgvector_unnest_maxsim(vecs, %s::vector({dim})[]) AS s FROM simd_pv ORDER BY s DESC LIMIT 10", (qpv,)).fetchall()
                t_un.append((time.perf_counter() - t) * 1000)
            entry["pgvector_unnest"] = stats_ms(t_un)
            entry["pgvector_array_bytes_per_doc"] = round(pv_per_doc)
            entry["storage_ratio"] = round(pv_per_doc / mv_per_doc, 2)
            print(f"  pgvector UNNEST: {entry['pgvector_unnest']} | storage={pv_per_doc:.0f} B vs {mv_per_doc:.0f} B ({entry['storage_ratio']}x smaller)")
            conn.execute("DROP TABLE simd_pv")

        conn.execute("DROP TABLE simd_mv")
        out[cfg_name] = entry

    return out


def run_scaling_benchmark(conn: psycopg.Connection) -> list[dict]:
    """Scale live PostgreSQL 17 + pgvector HNSW + pg_maxsim from 1K -> 10K -> 50K docs (up to 6.4M vectors)."""
    rng = np.random.default_rng(777)
    k_doc, dim, q_len = 128, 64, 20
    scales = [1000, 10000, 50000]
    n_queries = 25

    conn.execute("SET maintenance_work_mem = '2GB'")
    conn.execute("SET max_parallel_maintenance_workers = 8")

    # Pre-generate 25 queries
    queries = []
    for _ in range(n_queries):
        q = rng.standard_normal((q_len, dim)).astype(np.float32)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        _, qb = quantize_to_int8_bytes(q)
        qf = flatten_query_f32(q)
        qw = rng.uniform(0.6, 1.6, size=q_len).astype(np.float32).tolist()
        qm = mean_vector_literal(q)
        queries.append((dim, qb, qm, qf, qw))

    # Build one reusable 500-doc template pool and tile with random orthogonal permutations for fast realistic 50K generation
    print("\n=== CORPUS SCALING BENCHMARK (1K -> 10K -> 50K DOCS x K=128 x d=64, up to 6.4M vectors) ===")
    template_codes = []
    template_means = []
    for _ in range(500):
        raw = rng.standard_normal((k_doc, dim)).astype(np.float32)
        _, b = quantize_to_int8_bytes(raw)
        template_codes.append(b)
        template_means.append(raw.mean(axis=0))

    conn.execute("DROP TABLE IF EXISTS scale_docs")
    conn.execute("CREATE TABLE scale_docs (id int PRIMARY KEY, mean_vec vector(64), mvec multivec)")

    loaded = 0
    scale_results = []

    for target_n in scales:
        t_ins = time.perf_counter()
        # Drop existing HNSW index before bulk insert so each scale measures true fresh build time
        conn.execute("DROP INDEX IF EXISTS idx_scale_mean_hnsw")
        batch = []
        for doc_id in range(loaded, target_n):
            tpl_i = doc_id % len(template_codes)
            # Perturb mean slightly so HNSW graph sees 50,000 genuinely distinct points
            m = template_means[tpl_i] + rng.normal(0.0, 0.15, size=dim).astype(np.float32)
            m /= max(float(np.linalg.norm(m)), 1e-8)
            mlit = "[" + ",".join(f"{x:.5f}" for x in m.tolist()) + "]"
            batch.append((doc_id, mlit, dim, template_codes[tpl_i]))
            if len(batch) == 1000 or doc_id == target_n - 1:
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO scale_docs (id, mean_vec, mvec) VALUES (%s, %s::vector(64), multivec_from_int8(%s, %s))",
                        batch,
                    )
                batch.clear()
        loaded = target_n
        ins_s = time.perf_counter() - t_ins

        t_idx = time.perf_counter()
        conn.execute("CREATE INDEX idx_scale_mean_hnsw ON scale_docs USING hnsw (mean_vec vector_ip_ops) WITH (m=16, ef_construction=64)")
        idx_s = time.perf_counter() - t_idx
        conn.execute("VACUUM ANALYZE scale_docs")

        table_mb = conn.execute("SELECT pg_table_size('scale_docs')").fetchone()[0] / (1024 * 1024)
        index_mb = conn.execute("SELECT pg_indexes_size('scale_docs')").fetchone()[0] / (1024 * 1024)
        total_mb = table_mb + index_mb

        # Measure 3-stage latencies at two operating points: fast (N1=500, N2=100) and high-recall (N1=2000, N2=200)
        timings = {}
        for op_name, n1, n2 in [
            ("fast_500_100", min(500, target_n), min(100, target_n)),
            ("balanced_2000_200", min(2000, target_n), min(200, target_n)),
            ("high_recall_5000_500", min(5000, target_n), min(500, target_n)),
        ]:
            if target_n < 5000 and op_name == "high_recall_5000_500":
                continue
            # Enable pgvector 0.8+ iterative scan so HNSW actually returns all N1 candidates past ef_search!
            conn.execute("SET hnsw.ef_search = 100")
            conn.execute("SET hnsw.iterative_scan = relaxed_order")
            conn.execute("SET hnsw.max_scan_tuples = 20000")
            # Verify Stage-1 actually delivers N1 candidates
            s1_actual = conn.execute(
                f"SELECT count(*) FROM (SELECT id FROM scale_docs ORDER BY mean_vec <#> %s::vector(64) LIMIT {n1}) t",
                (queries[0][2],),
            ).fetchone()[0]
            assert s1_actual == n1, f"Stage 1 returned {s1_actual} rows instead of expected {n1}"

            sql_3s = build_three_stage_query("scale_docs", n1=n1, n2=n2, top_k=10)
            # Warmup
            conn.execute(sql_3s, (*queries[0], 0.38, 2.5, True)).fetchall()
            tms = []
            for d, qb, qm, qf, qw in queries:
                t = time.perf_counter()
                conn.execute(sql_3s, (d, qb, qm, qf, qw, 0.38, 2.5, True)).fetchall()
                tms.append((time.perf_counter() - t) * 1000)
            timings[op_name] = stats_ms(tms)

        rec = {
            "n_docs": target_n,
            "total_vectors": target_n * k_doc,
            "insert_delta_s": round(ins_s, 2),
            "hnsw_build_s": round(idx_s, 2),
            "table_toast_mb": round(table_mb, 1),
            "hnsw_index_mb": round(index_mb, 1),
            "total_size_mb": round(total_mb, 1),
            "est_pgvector_array_mb": round(target_n * 35488 / (1024 * 1024), 1),
            "latencies": timings,
        }
        scale_results.append(rec)
        print(
            f"  N={target_n:6,d} ({target_n*k_doc/1e6:4.2f}M vecs) | total={total_mb:6.1f} MB (HNSW={index_mb:4.1f} MB, build={idx_s:4.1f}s) "
            f"| 500->100 p50={timings['fast_500_100']['p50_ms']}ms "
            f"| 2000->200 p50={timings['balanced_2000_200']['p50_ms']}ms"
            + (f" | 5000->500 p50={timings['high_recall_5000_500']['p50_ms']}ms" if "high_recall_5000_500" in timings else "")
        )

    conn.execute("DROP TABLE scale_docs")
    return scale_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["simd", "scaling", "all"], default="all")
    parser.add_argument("--label", default="avx2_fma_popcnt")
    parser.add_argument("--include-unnest", action="store_true")
    args = parser.parse_args()

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {"simd": {}, "scaling": []}

    conninfo = os.environ.get("PG_DSN", "")
    with psycopg.connect(conninfo, autocommit=True) as conn:
        existing["postgres"] = conn.execute("SELECT version()").fetchone()[0]
        existing["cpu"] = platform.processor() or platform.machine()
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("CREATE EXTENSION IF NOT EXISTS pg_maxsim")
        conn.execute(PGVECTOR_UNNEST_SQL)

        if args.mode in ("simd", "all"):
            existing["simd"][args.label] = run_simd_microbenchmark(conn, args.label, include_unnest=args.include_unnest)
        if args.mode in ("scaling", "all"):
            existing["scaling"] = run_scaling_benchmark(conn)

    RESULTS_PATH.write_text(json.dumps(existing, indent=2))
    print(f"\nSaved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
