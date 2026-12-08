"""Live PostgreSQL 17 Benchmark: pg_maxsim vs pgvector PL/pgSQL UNNEST MaxSim.

Benchmarks `pg_maxsim` against `pgvector`'s exact PL/pgSQL `UNNEST` MaxSim on a live
PostgreSQL 17 + pgvector 0.8.0 + pg_maxsim instance (OmniEVIE record shape: K=128 x d=64):
  - Storage footprint (including TOAST): `multivec` vs `pgvector vector(64)[]`
  - Exact scan latency: `maxsim_hamming`, `maxsim_int8`, `maxsim_score` vs PL/pgSQL `UNNEST`
  - Full 3-stage pipeline: `pgvector` HNSW (N1=2000) -> 1-bit Hamming (N2=200) -> `maxsim_localize` (top-10)
"""

from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from pg_maxsim_client import (
    aggregate_section_heat,
    build_three_stage_query,
    flatten_query_f32,
    int8_array_to_bytes,
    mean_vector_literal,
    quantize_to_int8_bytes,
)

# Official pgvector exact ColBERT PL/pgSQL MaxSim pattern (from pgvector/pgvector-python examples/colbert/exact.py)
PGVECTOR_PLPGSQL_MAXSIM = """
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


def fmt_ms(times: list[float]) -> str:
    return f"median={statistics.median(times):.2f} ms (min={min(times):.2f}, p95={sorted(times)[int(0.95*len(times))]:.2f})"


def run_benchmark() -> None:
    # Uses PG_DSN if set; otherwise respects standard libpq env vars (PGHOST/PGPORT/PGUSER/PGDATABASE).
    conninfo = os.environ.get("PG_DSN", "")
    n_docs = int(os.environ.get("BENCH_DOCS", "10000"))
    n_pgvec_compare = min(500, n_docs)  # PL/pgSQL UNNEST is so slow we measure on 500 docs and extrapolate cleanly
    k_doc, dim, q_len = 128, 64, 20
    rng = np.random.default_rng(42)

    with psycopg.connect(conninfo, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("CREATE EXTENSION IF NOT EXISTS pg_maxsim")
        conn.execute(PGVECTOR_PLPGSQL_MAXSIM)

        print(f"=== BENCHMARK 1: {n_docs:,} DOCS x K={k_doc} x d={dim} (OmniEVIE shape), Lq={q_len} ===")

        conn.execute("DROP TABLE IF EXISTS bench_maxsim")
        conn.execute("DROP TABLE IF EXISTS bench_pgvec")
        conn.execute("""
            CREATE TABLE bench_maxsim (
                id       int PRIMARY KEY,
                mean_vec vector(64),
                mvec     multivec
            )
        """)
        conn.execute("""
            CREATE TABLE bench_pgvec (
                id   int PRIMARY KEY,
                vecs vector(64)[]
            )
        """)

        # Bulk-load 10,000 docs into bench_maxsim (and 500 identical docs into bench_pgvec for apples-to-apples speed/storage)
        t0 = time.perf_counter()
        batch_rows = []
        pgvec_rows = []
        for i in range(n_docs):
            raw = rng.standard_normal((k_doc, dim)).astype(np.float32)
            _, b = quantize_to_int8_bytes(raw)
            mean_lit = mean_vector_literal(raw)
            batch_rows.append((i, mean_lit, dim, b))
            if i < n_pgvec_compare:
                norms = np.linalg.norm(raw, axis=1, keepdims=True)
                unit = raw / np.maximum(norms, 1e-12)
                vec_lits = ["[" + ",".join(f"{v:.4f}" for v in row) + "]" for row in unit]
                pgvec_rows.append((i, vec_lits))

            if len(batch_rows) == 500 or i == n_docs - 1:
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO bench_maxsim (id, mean_vec, mvec) VALUES (%s, %s::vector(64), multivec_from_int8(%s, %s))",
                        batch_rows,
                    )
                batch_rows.clear()

        with conn.cursor() as cur:
            cur.executemany("INSERT INTO bench_pgvec (id, vecs) VALUES (%s, %s::vector(64)[])", pgvec_rows)
        conn.execute("VACUUM ANALYZE bench_maxsim")
        conn.execute("VACUUM ANALYZE bench_pgvec")
        load_s = time.perf_counter() - t0
        print(f"Loaded {n_docs:,} multivec docs + {n_pgvec_compare} pgvector vector[] docs in {load_s:.1f}s")

        # Storage comparison per doc (including TOAST!)
        maxsim_size_total = conn.execute("SELECT pg_total_relation_size('bench_maxsim')").fetchone()[0]
        pgvec_size_total = conn.execute("SELECT pg_total_relation_size('bench_pgvec')").fetchone()[0]
        maxsim_per_doc = maxsim_size_total / n_docs
        pgvec_per_doc = pgvec_size_total / n_pgvec_compare
        print(
            f"Storage / doc (incl. TOAST): pg_maxsim = {maxsim_per_doc:,.0f} B ({maxsim_size_total/1e6:.1f} MB for {n_docs:,}) "
            f"vs pgvector vector(64)[] = {pgvec_per_doc:,.0f} B -> {pgvec_per_doc/maxsim_per_doc:.2f}x smaller!"
        )

        # Build HNSW index on Stage-1 mean_vec (64d)
        t_idx = time.perf_counter()
        conn.execute("CREATE INDEX idx_bench_mean_hnsw ON bench_maxsim USING hnsw (mean_vec vector_ip_ops)")
        print(f"Built pgvector HNSW (64d mean) over {n_docs:,} docs in {time.perf_counter() - t_idx:.2f}s")

        # Prepare 10 test queries
        queries = []
        for _ in range(10):
            q = rng.standard_normal((q_len, dim)).astype(np.float32)
            q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            _, qb = quantize_to_int8_bytes(q)
            q_flat = flatten_query_f32(q)
            q_w = rng.uniform(0.6, 1.6, size=q_len).astype(np.float32).tolist()
            q_mean = mean_vector_literal(q)
            q_pgvec = ["[" + ",".join(f"{v:.4f}" for v in row) + "]" for row in q]
            queries.append((dim, qb, q_flat, q_w, q_mean, q_pgvec))

        # Warmup
        d0, qb0, qf0, qw0, qm0, qpv0 = queries[0]
        conn.execute("SELECT id FROM bench_pgvec ORDER BY pgvector_unnest_maxsim(vecs, %s::vector(64)[]) DESC LIMIT 10", (qpv0,)).fetchall()
        conn.execute("SELECT id FROM bench_maxsim WHERE id < %s ORDER BY maxsim_int8(mvec, multivec_from_int8(%s, %s)) DESC LIMIT 10", (n_pgvec_compare, d0, qb0)).fetchall()

        # A. Apples-to-apples brute-force scan on identical 500 docs!
        t_pgvec, t_m_ham, t_m_i8, t_m_s3 = [], [], [], []
        for d, qb, qf, qw, qm, qpv in queries:
            t = time.perf_counter()
            conn.execute("SELECT id, pgvector_unnest_maxsim(vecs, %s::vector(64)[]) AS s FROM bench_pgvec ORDER BY s DESC LIMIT 10", (qpv,)).fetchall()
            t_pgvec.append((time.perf_counter() - t) * 1000)

            t = time.perf_counter()
            conn.execute("WITH q AS (SELECT multivec_from_int8(%s,%s) AS q) SELECT id, maxsim_hamming(mvec, q.q) AS s FROM bench_maxsim, q WHERE id < %s ORDER BY s DESC LIMIT 10", (d, qb, n_pgvec_compare)).fetchall()
            t_m_ham.append((time.perf_counter() - t) * 1000)

            t = time.perf_counter()
            conn.execute("WITH q AS (SELECT multivec_from_int8(%s,%s) AS q) SELECT id, maxsim_int8(mvec, q.q) AS s FROM bench_maxsim, q WHERE id < %s ORDER BY s DESC LIMIT 10", (d, qb, n_pgvec_compare)).fetchall()
            t_m_i8.append((time.perf_counter() - t) * 1000)

            t = time.perf_counter()
            conn.execute("SELECT id, maxsim_score(mvec, %s::float4[], %s::float4[], 0.38, 2.5, true) AS s FROM bench_maxsim WHERE id < %s ORDER BY s DESC LIMIT 10", (qf, qw, n_pgvec_compare)).fetchall()
            t_m_s3.append((time.perf_counter() - t) * 1000)

        print(f"\n--- Exact Brute-Force Scan on Identical {n_pgvec_compare} Docs (K=128, d=64, Lq=20) ---")
        print(f"  pgvector PL/pgSQL UNNEST : {fmt_ms(t_pgvec)}")
        print(f"  pg_maxsim 1-bit Hamming  : {fmt_ms(t_m_ham)}  ({statistics.median(t_pgvec)/statistics.median(t_m_ham):.1f}x faster!)")
        print(f"  pg_maxsim AVX2 int8xint8 : {fmt_ms(t_m_i8)}  ({statistics.median(t_pgvec)/statistics.median(t_m_i8):.1f}x faster!)")
        print(f"  pg_maxsim AVX2 f32xi8 S3 : {fmt_ms(t_m_s3)}  ({statistics.median(t_pgvec)/statistics.median(t_m_s3):.1f}x faster!)")

        # B. Full 3-Stage Pipeline over ALL 10,000 docs (HNSW N1=2000 -> Hamming N2=200 -> S3 + localize top-10)
        sql_3s = build_three_stage_query("bench_maxsim", n1=2000, n2=200, top_k=10)
        t_3s = []
        for d, qb, qf, qw, qm, _ in queries:
            t = time.perf_counter()
            conn.execute(sql_3s, (d, qb, qm, qf, qw, 0.38, 2.5, True)).fetchall()
            t_3s.append((time.perf_counter() - t) * 1000)
        print(f"\n--- Full 3-Stage Funnel on ALL {n_docs:,} Docs (HNSW 2000 -> 1-bit 200 -> S3 + localize top-10) ---")
        print(f"  pg_maxsim 3-stage + localize : {fmt_ms(t_3s)}")

        conn.execute("DROP TABLE bench_maxsim")
        conn.execute("DROP TABLE bench_pgvec")


if __name__ == "__main__":
    run_benchmark()
