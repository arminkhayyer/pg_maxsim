-- pg_maxsim regression tests (run with `make installcheck`)
CREATE EXTENSION pg_maxsim;
SELECT pg_maxsim_simd() IN ('avx2', 'popcnt', 'neon', 'scalar') AS known_kernel;

-- 1. Text I/O: float literals are L2-normalized and quantized at 127; output is the exact code form
SELECT '[[1,0,0,0],[0,2,0,0]]'::multivec;
SELECT '[[0.5,0.5,0.5,0.5]]'::multivec;
SELECT '[[3,4]]'::multivec;
SELECT ' [ [ 1 , -1 ] ] '::multivec AS whitespace_ok;
SELECT '[[1e-40, 1, 0]]'::multivec AS subnormal_ok;

-- The exact form keeps codes and scale verbatim, so text round-trips (pg_dump, COPY) are lossless
SELECT '[[12,-5,0,127],[-127,3,40,1]]/127'::multivec;
SELECT '[[1,1,1,1],[2,2,2,-2]]/50'::multivec;
SELECT multivec_from_int8(4, '\x01010101020202fe'::bytea, 50.0);
PREPARE mk(int, bytea, float8) AS SELECT multivec_from_int8($1, $2, $3);
EXECUTE mk(2, '\x7f01', 31.5);
DEALLOCATE mk;
SELECT m::text::multivec::text = m::text AS text_roundtrip_exact
FROM (SELECT multivec_from_flat(16, (SELECT array_agg(sin(i * 0.7)::float4) FROM generate_series(1, 16 * 9) i)) AS m) s;
SELECT multivec_send(m) = multivec_send(m::text::multivec) AS bytes_roundtrip_exact
FROM (SELECT multivec_from_int8(8, decode(repeat('7f81050afb', 8), 'hex'), 31.5) AS m) s;
-- stored codes may use the full int8 range (0.1.0 accepted -128); every output reads back
SELECT m, m::text::multivec::text = m::text AS full_range_roundtrip
FROM (SELECT multivec_from_int8(2, '\x80ff7f01'::bytea) AS m) s;

-- 2. Shape accessors and byte footprint (16 + k * ceil(dim / 64) * 8 + k * dim)
SELECT multivec_k(m) AS k, multivec_dim(m) AS dim, multivec_bytes(m) AS bytes
FROM (SELECT '[[1,0,0,0],[0,1,0,0]]'::multivec AS m) s;

-- 3. MaxSim identities
SELECT round(maxsim_int8('[[1,0,0,0],[0,1,0,0]]', '[[1,0,0,0],[0,1,0,0]]')::numeric, 3) AS exact_match_2,
       round(maxsim_int8('[[1,0,0,0],[0,1,0,0]]', '[[0,0,1,0],[0,0,0,1]]')::numeric, 3) AS orthogonal_0,
       round(maxsim_hamming('[[1,-1,1,-1],[-1,1,-1,1]]', '[[1,-1,1,-1]]')::numeric, 3) AS hamming_perfect_1,
       round(maxsim_score('[[1,0,0,0],[0,1,0,0]]', ARRAY[1,0,0,0, 0,1,0,0]::float4[])::numeric, 3) AS score_2;

-- 4. Distance operators return negative similarity (ORDER BY ... ASC = best first)
SELECT ('[[1,0,0,0]]'::multivec <#> '[[1,0,0,0]]') < ('[[0,1,0,0]]'::multivec <#> '[[1,0,0,0]]') AS int8_order_ok,
       ('[[1,-1,1,-1]]'::multivec <~> '[[1,-1,1,-1]]') < ('[[-1,1,-1,1]]'::multivec <~> '[[1,-1,1,-1]]') AS hamming_order_ok;

-- 5. Weighted spherical noise floor + argmax localization in one pass
SELECT round(loc.score::numeric, 3) AS score,
       loc.matched_centroids,
       (SELECT array_agg(round(s::numeric, 3)) FROM unnest(loc.token_sims) s) AS sims,
       (SELECT array_agg(round(c::numeric, 3)) FROM unnest(loc.token_contribs) c) AS contribs
FROM maxsim_localize('[[1,0,0,0],[0,1,0,0],[0,0,1,0]]'::multivec,
                     ARRAY[0,0,1,0, 1,0,0,0]::float4[],
                     ARRAY[2.0, 1.0]::float4[], 0.38, 2.5, true) AS loc;

-- maxsim_score and maxsim_localize share defaults (classic MaxSim) and agree on every parameter set
SELECT round(maxsim_score(d, q)::numeric, 4) = round((maxsim_localize(d, q)).score::numeric, 4) AS defaults_agree,
       round(maxsim_score(d, q, w, 0.38, 2.5, true)::numeric, 4)
         = round((maxsim_localize(d, q, w, 0.38, 2.5, true)).score::numeric, 4) AS params_agree
FROM (SELECT '[[1,0,0,0],[0.6,0.8,0,0]]'::multivec AS d,
             ARRAY[0.7,0.7,0.1,0, 0,0,1,0]::float4[] AS q,
             ARRAY[1.5,0.5]::float4[] AS w) s;

-- double precision parameters bind without casts (what drivers send for floats)
PREPARE nf(float8, float8, boolean) AS
    SELECT round(maxsim_score('[[1,0],[0,1]]'::multivec, ARRAY[1,0, 0.6,0.8]::float4[], NULL, $1, $2, $3)::numeric, 4) AS score;
EXECUTE nf(0.38, 2.5, true);
DEALLOCATE nf;

-- multivec query overload and 2-D [q_k][dim] query arrays
SELECT (maxsim_localize('[[1,0,0,0],[0,1,0,0]]'::multivec, '[[0,1,0,0]]'::multivec)).matched_centroids AS mv_query;
SELECT round(maxsim_score('[[1,0,0,0],[0,1,0,0]]', ARRAY[[0,1,0,0],[1,0,0,0]]::float4[])::numeric, 3) AS query_2d;

-- 6. NULL handling: NULL doc/query -> NULL; NULL parameters -> defaults
SELECT maxsim_score(NULL, ARRAY[1,0,0,0]::float4[]) IS NULL AS null_doc,
       maxsim_localize('[[1,0,0,0]]'::multivec, NULL::float4[]) IS NULL AS null_query,
       round((maxsim_localize('[[1,0,0,0]]'::multivec, ARRAY[1,0,0,0]::float4[], NULL, NULL, NULL, NULL)).score::numeric, 3) AS null_params;

-- 7. L2-normalized mean centroid (castable to pgvector `vector`)
SELECT (SELECT array_agg(round(x::numeric, 4)) FROM unnest(multivec_mean('[[1,0,0,0],[0,1,0,0]]')) x) AS mean;

-- 8. MUVERA FDE: output size r_reps * 2^k_sim * d_proj, deterministic, seeded
SELECT array_length(muvera_encode_doc(m, 2, 2, 4, 42), 1) AS doc_fde_dim,
       array_length(muvera_encode_query(m, 2, 2, 4, 42), 1) AS query_fde_dim,
       muvera_encode_doc(m, 2, 2, 4, 42) = muvera_encode_doc(m, 2, 2, 4, 42) AS deterministic,
       muvera_encode_doc(m, 2, 2, 4, 42) <> muvera_encode_doc(m, 2, 2, 4, 7) AS seed_matters
FROM (SELECT '[[1,0,0,0,1,0,0,0],[0,1,0,0,0,1,0,0]]'::multivec AS m) s;

-- 9. Out-of-line (TOASTed) docs: accessors and Stage-2 Hamming read only a prefix and must
--    match the same values held in memory
CREATE TABLE toast_docs (id int, m multivec);
INSERT INTO toast_docs
SELECT g, multivec_from_flat(64, (SELECT array_agg(sin(g * 13 + i * 0.37)::float4) FROM generate_series(1, 64 * 64) i))
FROM generate_series(1, 4) g;
SELECT pg_relation_size(reltoastrelid) > 0 AS stored_out_of_line FROM pg_class WHERE relname = 'toast_docs';
SELECT t.id, multivec_k(t.m) AS k, multivec_dim(t.m) AS dim, multivec_bytes(t.m) AS bytes,
       maxsim_hamming(t.m, q.q) = maxsim_hamming(t.m::text::multivec, q.q) AS hamming_prefix_ok,
       (t.m <~> q.q) = -maxsim_hamming(t.m::text::multivec, q.q) AS operator_prefix_ok
FROM toast_docs t,
     (SELECT multivec_from_flat(64, (SELECT array_agg(cos(i * 0.11)::float4) FROM generate_series(1, 64 * 3) i)) AS q) q
ORDER BY t.id;
-- a dimension mismatch against an out-of-line doc is reported, never misread
SELECT maxsim_hamming(m, '[[1,0,0,0]]') FROM toast_docs WHERE id = 1;
DROP TABLE toast_docs;

-- compressed inline values (STORAGE main) are decompressed transparently
CREATE TABLE comp_docs (id int, m multivec);
ALTER TABLE comp_docs ALTER COLUMN m SET STORAGE main;
INSERT INTO comp_docs SELECT 1, multivec_from_int8(64, decode(repeat('7f0001fe', 64 * 64 / 4), 'hex'));
SELECT pg_column_compression(m) IS NOT NULL AS compressed, pg_column_size(m) < multivec_bytes(m) AS smaller,
       multivec_k(m) AS k, multivec_dim(m) AS dim, multivec_bytes(m) AS bytes,
       maxsim_hamming(m, '[[1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0]]')
         = maxsim_hamming(m::text::multivec, '[[1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0]]') AS hamming_ok
FROM comp_docs;
DROP TABLE comp_docs;

-- 10. Input validation
SELECT '[[1,2],[1,2,3]]'::multivec;
SELECT '[]'::multivec;
SELECT '[[]]'::multivec;
SELECT '[[1,NaN]]'::multivec;
SELECT '[[1,1e39]]'::multivec;
SELECT '[[1,2]] x'::multivec;
SELECT '{1,2}'::multivec;
SELECT '[[1.5,2]]/127'::multivec;
SELECT '[[128,2]]/127'::multivec;
SELECT '[[-129,2]]/127'::multivec;
SELECT '[[1,2]]/0'::multivec;
SELECT multivec_from_int8(3, '\x0102'::bytea);
SELECT multivec_from_int8(2, '\x0102'::bytea, 0);
SELECT multivec_from_int8(2, '\x0102'::bytea, 1e300);
SELECT multivec_from_flat(2, '{{1,2,3},{4,5,6}}'::float4[]);
SELECT maxsim_int8('[[1,0,0,0]]', '[[1,0]]');
SELECT maxsim_score('[[1,0,0,0]]', ARRAY[1,0,0]::float4[]);
SELECT maxsim_score('[[1,0,0,0]]', ARRAY[1,0,0,0]::float4[], ARRAY[1,2]::float4[]);
SELECT maxsim_score('[[1,0,0,0]]', ARRAY[1,0,0,0]::float4[], NULL, 'NaN');
SELECT muvera_encode_doc('[[1,0,0,0]]', 0);
SELECT muvera_encode_doc('[[1,0,0,0]]', 2, 16, 5);

DROP EXTENSION pg_maxsim;
