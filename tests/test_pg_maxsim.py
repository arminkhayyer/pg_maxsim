"""Live PostgreSQL integration tests verifying pg_maxsim numerical parity vs a NumPy reference.

Requires PostgreSQL 15+ with `vector` (pgvector 0.8+) and `pg_maxsim` installed. The suite creates a
throwaway database (so PG_DSN needs CREATEDB) and never touches existing databases:
    PG_DSN="postgresql://postgres@localhost:5432/postgres" python tests/test_pg_maxsim.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from pg_maxsim_client import (
    aggregate_section_heat,
    build_three_stage_query,
    flatten_query_f32,
    int8_array_to_bytes,
    mean_vector_literal,
    quantize_to_int8_bytes,
)


def ref_maxsim_s3(
    doc_codes: np.ndarray,
    q_f32: np.ndarray,
    weights: np.ndarray | None,
    theta: float,
    beta: float,
    normalize: bool,
) -> tuple[float, list[int], list[float], list[float]]:
    """Exact NumPy reference matching omnievie/index.py::_noise_floor_maxsim."""
    u = q_f32 / np.maximum(np.linalg.norm(q_f32, axis=1, keepdims=True), 1e-12)
    mu = doc_codes.astype(np.float32) / 127.0
    sim = u @ mu.T
    arg = sim.argmax(axis=1)
    best = sim[np.arange(u.shape[0]), arg]
    excess = np.maximum(0.0, best - theta)
    boosted = best + beta * excess
    w = np.ones(u.shape[0], dtype=np.float32) if weights is None else weights.astype(np.float32)
    raw = float((boosted * w).sum())
    score = raw / float(w.sum()) if normalize else raw
    return score, arg.tolist(), best.tolist(), (w * excess).tolist()


def ref_hamming_maxsim(doc_codes: np.ndarray, q_codes: np.ndarray) -> float:
    """Exact NumPy reference matching omnievie/index.py::_hamming_maxsim."""
    d_bits = (doc_codes > 0).astype(np.uint8)
    q_bits = (q_codes > 0).astype(np.uint8)
    dim = doc_codes.shape[1]
    total = 0.0
    for qi in range(q_bits.shape[0]):
        dists = (q_bits[qi : qi + 1] ^ d_bits).sum(axis=1)
        total += 1.0 - float(dists.min()) / dim
    return total


def run_tests() -> None:
    # PG_DSN (or the standard libpq env vars) selects the server; tests run in a scratch database.
    admin_dsn = os.environ.get("PG_DSN", "")
    test_db = f"pg_maxsim_test_{os.getpid()}"
    with psycopg.connect(admin_dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(test_db)))
    try:
        with psycopg.connect(make_conninfo(admin_dsn, dbname=test_db), autocommit=True) as conn:
            run_suite(conn)
    finally:
        with psycopg.connect(admin_dsn, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(test_db)))


def run_suite(conn: psycopg.Connection) -> None:
    rng = np.random.default_rng(2026)
    conn.execute("CREATE EXTENSION vector")
    conn.execute("CREATE EXTENSION pg_maxsim")
    print(f"  pg_maxsim kernel: {conn.execute('SELECT pg_maxsim_simd()').fetchone()[0]}")

    # ------------------------------------------------------------------
    # 1. Exact numerical parity on OmniEVIE (d=64, K=128) & ColBERT (d=128)
    # ------------------------------------------------------------------
    for dim, d_k, q_k in [(64, 128, 19), (128, 96, 15), (96, 33, 7)]:
        doc_raw = rng.standard_normal((d_k, dim)).astype(np.float32)
        q_raw = rng.standard_normal((q_k, dim)).astype(np.float32)
        weights = rng.uniform(0.55, 1.80, size=q_k).astype(np.float32)

        _, d_bytes = quantize_to_int8_bytes(doc_raw)
        _, q_bytes = quantize_to_int8_bytes(q_raw)
        d_codes = np.frombuffer(d_bytes, dtype=np.int8).reshape(d_k, dim)
        q_codes = np.frombuffer(q_bytes, dtype=np.int8).reshape(q_k, dim)

        # Verify exact byte size: 16 + k*ceil(dim/64)*8 + k*dim
        stride = (dim + 63) // 64
        expected_bytes = 16 + d_k * stride * 8 + d_k * dim
        row = conn.execute(
            """
            WITH t AS (
                SELECT multivec_from_int8(%s, %s) AS d, multivec_from_int8(%s, %s) AS q
            )
            SELECT
                multivec_k(d),
                multivec_dim(d),
                multivec_bytes(d),
                maxsim_hamming(d, q),
                maxsim_int8(d, q),
                maxsim_score(d, %s::float4[], %s::float4[], 0.38, 2.5, true),
                (loc).score,
                (loc).matched_centroids,
                (loc).token_sims,
                (loc).token_contribs
            FROM t,
                 LATERAL maxsim_localize(t.d, %s::float4[], %s::float4[], 0.38, 2.5, true) AS loc
            """,
            (
                dim, d_bytes, dim, q_bytes,
                flatten_query_f32(q_raw), weights.tolist(),
                flatten_query_f32(q_raw), weights.tolist(),
            ),
        ).fetchone()

        k_sql, dim_sql, bytes_sql, ham_sql, i8_sql, sc_sql, loc_sc, loc_arg, loc_sims, loc_contribs = row
        assert k_sql == d_k and dim_sql == dim, f"Shape mismatch: {k_sql}x{dim_sql}"
        assert bytes_sql == expected_bytes, f"Bytes mismatch: {bytes_sql} != {expected_bytes}"

        # Stage 2 Hamming exact parity
        ham_ref = ref_hamming_maxsim(d_codes, q_codes)
        assert abs(ham_sql - ham_ref) < 1e-4, f"Hamming mismatch (dim={dim}): sql={ham_sql}, ref={ham_ref}"

        # Stage 3 weighted + noise floor + argmax exact parity
        sc_ref, arg_ref, sims_ref, contribs_ref = ref_maxsim_s3(d_codes, q_raw, weights, 0.38, 2.5, True)
        assert abs(sc_sql - sc_ref) < 1e-4, f"Score mismatch (dim={dim}): sql={sc_sql}, ref={sc_ref}"
        assert abs(loc_sc - sc_ref) < 1e-4, f"Localize score mismatch: {loc_sc} vs {sc_ref}"
        assert loc_arg == arg_ref, f"Argmax mismatch (dim={dim}): {loc_arg} != {arg_ref}"
        assert np.allclose(loc_sims, sims_ref, atol=1e-4), f"Sims mismatch (dim={dim})"
        assert np.allclose(loc_contribs, contribs_ref, atol=1e-4), f"Contribs mismatch (dim={dim})"

        # int8 x int8 parity
        i8_ref = float(np.max((q_codes.astype(np.int32) @ d_codes.astype(np.int32).T), axis=1).sum()) / (127.0 * 127.0)
        assert abs(i8_sql - i8_ref) < 1e-4, f"int8 mismatch: {i8_sql} vs {i8_ref}"

        print(f"  [PASS] Parity check dim={dim:3d}, K={d_k:3d}, Lq={q_k:2d} | bytes={bytes_sql:5d} | ham={ham_sql:.4f} | S3={sc_sql:.4f} | argmax 100% exact")

    # ------------------------------------------------------------------
    # 2. Full 3-Stage pgvector HNSW + pg_maxsim Hamming + Localize pipeline
    # ------------------------------------------------------------------
    conn.execute("DROP TABLE IF EXISTS test_docs")
    conn.execute("""
        CREATE TABLE test_docs (
            id       int PRIMARY KEY,
            category text,
            mean_vec vector(64),
            fde_vec  vector(1024),
            mvec     multivec
        )
    """)

    # Plant 1 needle document with 3 distinct orthogonal signal vectors among 200 distractors
    target_vecs = np.zeros((3, 64), dtype=np.float32)
    target_vecs[0, 0:8] = 1.0
    target_vecs[1, 16:24] = 1.0
    target_vecs[2, 32:40] = 1.0

    doc_codes: dict[int, np.ndarray] = {}
    for doc_id in range(200):
        vecs = rng.standard_normal((64, 64)).astype(np.float32)
        if doc_id == 42:
            vecs[5] = target_vecs[0]
            vecs[27] = target_vecs[1]
            vecs[51] = target_vecs[2]
        dim, raw_b = quantize_to_int8_bytes(vecs)
        doc_codes[doc_id] = np.frombuffer(raw_b, dtype=np.int8).reshape(64, 64)
        mean_lit = mean_vector_literal(vecs)
        conn.execute(
            """
            WITH mv AS (SELECT multivec_from_int8(%s, %s) AS m)
            INSERT INTO test_docs (id, category, mean_vec, fde_vec, mvec)
            SELECT %s, %s, %s::vector(64), muvera_encode_doc(mv.m)::vector(1024), mv.m
            FROM mv
            """,
            (dim, raw_b, doc_id, "target" if doc_id % 2 == 0 else "other", mean_lit),
        )

    conn.execute("CREATE INDEX idx_test_mean ON test_docs USING hnsw (mean_vec vector_ip_ops)")
    conn.execute("CREATE INDEX idx_test_fde  ON test_docs USING hnsw (fde_vec vector_ip_ops)")

    q_dim, q_bytes = quantize_to_int8_bytes(target_vecs)
    q_flat = flatten_query_f32(target_vecs)
    q_mean = mean_vector_literal(target_vecs)

    # Test 3-stage query (with SQL WHERE filter!)
    sql_3stage = build_three_stage_query(
        "test_docs", where_sql="category = 'target'", n1=100, n2=30, top_k=3
    )
    hits = conn.execute(
        sql_3stage, (q_dim, q_bytes, q_mean, q_flat, [1.0, 1.0, 1.0], 0.38, 2.5, True)
    ).fetchall()
    assert hits[0][0] == 42, f"Expected needle doc 42 at #1, got {hits[0]}"
    assert hits[0][2] == [5, 27, 51], f"Expected exact localized centroids [5, 27, 51], got {hits[0][2]}"
    print(f"  [PASS] 3-stage pgvector HNSW + Hamming + Localize found needle doc #42 at rank 1 with exact centroids {hits[0][2]}")

    # Test MUVERA Stage-1 recall via pgvector HNSW (using scalar InitPlan subquery!)
    muvera_hits = conn.execute(
        """
        SELECT id, (fde_vec <#> (SELECT muvera_encode_query(multivec_from_int8(%s, %s))::vector(1024))) AS dist
        FROM test_docs
        ORDER BY fde_vec <#> (SELECT muvera_encode_query(multivec_from_int8(%s, %s))::vector(1024))
        LIMIT 10
        """,
        (q_dim, q_bytes, q_dim, q_bytes),
    ).fetchall()
    muvera_ids = [r[0] for r in muvera_hits]
    assert 42 in muvera_ids, f"MUVERA HNSW Stage-1 missed needle doc 42: top10={muvera_ids}"
    print(f"  [PASS] MUVERA FDE (1024d) + pgvector HNSW recalled needle doc #42 at rank {muvera_ids.index(42) + 1}")

    # Stage-2 Hamming on out-of-line (TOASTed) docs reads only the bitmap prefix; check vs NumPy
    assert conn.execute("SELECT multivec_k(mvec), multivec_dim(mvec) FROM test_docs WHERE id = 42").fetchone() == (64, 64)
    q_codes_t = np.frombuffer(q_bytes, dtype=np.int8).reshape(-1, 64)
    for doc_id, ham in conn.execute(
        "SELECT id, maxsim_hamming(mvec, multivec_from_int8(%s, %s)) FROM test_docs WHERE id < 25 ORDER BY id",
        (q_dim, q_bytes),
    ).fetchall():
        ref = ref_hamming_maxsim(doc_codes[doc_id], q_codes_t)
        assert abs(ham - ref) < 1e-4, f"TOASTed Hamming mismatch on doc {doc_id}: {ham} vs {ref}"
    print("  [PASS] Stage-2 Hamming on TOASTed docs (bitmap-prefix fetch) matches NumPy")

    # Python floats are sent as float8: scalar parameters must bind without casts
    plain = conn.execute(
        "SELECT maxsim_score(mvec, %s::float4[], NULL, %s, %s, %s) FROM test_docs WHERE id = 42",
        (q_flat, 0.38, 2.5, True),
    ).fetchone()[0]
    assert abs(plain - hits[0][1]) < 1e-4, f"float8 parameter binding changed the score: {plain} vs {hits[0][1]}"
    print("  [PASS] float8 parameters bind without explicit casts")

    # Test section heat aggregation helper
    c2s = [i // 10 for i in range(64)]
    sec_heat = aggregate_section_heat(hits[0][2], hits[0][4], c2s)
    assert [s for s, _ in sec_heat] == [0, 2, 5] or set(s for s, _ in sec_heat) == {0, 2, 5}
    print(f"  [PASS] Section heat aggregation helper: {sec_heat}")

    # ------------------------------------------------------------------
    # 3. Verify error handling & NULL safety
    # ------------------------------------------------------------------
    for bad_sql in [
        "SELECT '[[1,2],[1,2,3]]'::multivec",
        "SELECT '[]'::multivec",
        "SELECT maxsim_int8('[[1,0,0,0]]'::multivec, '[[1,0]]'::multivec)",
        "SELECT maxsim_score('[[1,0,0,0]]'::multivec, ARRAY[1,0,0,0]::float4[], ARRAY[1,2]::float4[])",
    ]:
        raised = False
        try:
            conn.execute(bad_sql)
        except psycopg.Error:
            raised = True
        assert raised, f"Expected error for: {bad_sql}"
    print("  [PASS] Validation & bounds-checking tests passed")

    conn.execute("DROP TABLE test_docs")

    # ------------------------------------------------------------------
    # 4. Lossless text and binary round-trips (pg_dump, COPY, logical replication)
    # ------------------------------------------------------------------
    sparse = np.zeros((64, 64), dtype=np.float32)
    for i in range(64):
        sparse[i, rng.choice(64, 3, replace=False)] = rng.standard_normal(3)
    peaky = rng.standard_normal((64, 64)).astype(np.float32) * 0.05
    peaky[:, 0] += 1.0
    conn.execute("CREATE TABLE rt (id int, m multivec)")
    for i, arr in enumerate([sparse, peaky, rng.standard_normal((128, 128)).astype(np.float32)]):
        d, b = quantize_to_int8_bytes(arr)
        conn.execute("INSERT INTO rt VALUES (%s, multivec_from_int8(%s, %s))", (i, d, b))
    conn.execute("INSERT INTO rt VALUES (99, multivec_from_int8(4, %s, 31.5))", (bytes([1, 255, 3, 128, 127, 129, 0, 2]),))
    changed = conn.execute("SELECT count(*) FROM rt WHERE multivec_send(m) <> multivec_send(m::text::multivec)").fetchone()[0]
    assert changed == 0, f"{changed} values changed after a text round-trip"

    conn.execute("CREATE TABLE rt_copy (id int, m multivec)")
    with conn.cursor() as cur:
        with cur.copy("COPY rt TO STDOUT (FORMAT BINARY)") as copy_out:
            data = b"".join(bytes(chunk) for chunk in copy_out)
        with cur.copy("COPY rt_copy FROM STDIN (FORMAT BINARY)") as copy_in:
            copy_in.write(data)
    copied, mismatched = conn.execute(
        "SELECT count(*), count(*) FILTER (WHERE multivec_send(rt.m) <> multivec_send(c.m)) FROM rt JOIN rt_copy c USING (id)"
    ).fetchone()
    assert copied == 4 and mismatched == 0, f"binary COPY round-trip: copied={copied} mismatched={mismatched}"
    conn.execute("DROP TABLE rt, rt_copy")
    print("  [PASS] Text (pg_dump/COPY) and binary COPY round-trips are bit-exact")

    print(f"\nALL pg_maxsim INTEGRATION TESTS PASSED (PostgreSQL {conn.info.server_version // 10000})")


if __name__ == "__main__":
    run_tests()
