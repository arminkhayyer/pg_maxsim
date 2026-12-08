-- Core SQL regression tests for pg_maxsim 0.1.0
CREATE EXTENSION pg_maxsim;

-- 1. Text I/O, shape accessors, compact byte footprint
SELECT
    multivec_k('[[1,0,0,0],[0,1,0,0]]'::multivec) AS k,
    multivec_dim('[[1,0,0,0],[0,1,0,0]]'::multivec) AS dim,
    multivec_bytes('[[1,0,0,0],[0,1,0,0]]'::multivec) AS bytes;

-- 2. Exact MaxSim identity & orthogonal test
SELECT round(maxsim_int8('[[1,0,0,0],[0,1,0,0]]'::multivec, '[[1,0,0,0],[0,1,0,0]]'::multivec)::numeric, 3) AS exact_match_2;
SELECT round(maxsim_int8('[[1,0,0,0],[0,1,0,0]]'::multivec, '[[0,0,1,0],[0,0,0,1]]'::multivec)::numeric, 3) AS orthogonal_0;
SELECT round(maxsim_hamming('[[1,-1,1,-1],[-1,1,-1,1]]'::multivec, '[[1,-1,1,-1]]'::multivec)::numeric, 3) AS hamming_perfect_1;

-- 3. Distance operators (<#> and <~>) return negative similarity for ORDER BY ASC
SELECT
    ('[[1,0,0,0]]'::multivec <#> '[[1,0,0,0]]'::multivec) < ('[[0,1,0,0]]'::multivec <#> '[[1,0,0,0]]'::multivec) AS int8_order_ok,
    ('[[1,-1,1,-1]]'::multivec <~> '[[1,-1,1,-1]]'::multivec) < ('[[-1,1,-1,1]]'::multivec <~> '[[1,-1,1,-1]]'::multivec) AS hamming_order_ok;

-- 4. Weighted + spherical noise floor + argmax localization
SELECT
    round(loc.score::numeric, 3) AS score,
    loc.matched_centroids,
    (SELECT array_agg(round(s::numeric, 2)) FROM unnest(loc.token_sims) AS s) AS sims
FROM maxsim_localize(
    '[[1,0,0,0],[0,1,0,0],[0,0,1,0]]'::multivec,
    ARRAY[0,0,1,0,  1,0,0,0]::float4[],
    ARRAY[2.0, 1.0]::float4[],
    0.38,
    2.5,
    true
) AS loc;

-- 5. NULL weights default to uniform 1.0; NULL doc returns NULL cleanly
SELECT (maxsim_localize('[[1,0,0,0]]'::multivec, ARRAY[1,0,0,0]::float4[], NULL, 0.38, 2.5, true)).matched_centroids;
SELECT maxsim_score(NULL, ARRAY[1,0,0,0]::float4[]) IS NULL AS null_doc_safe;

-- 6. Mean vector accessor (casts cleanly to float4[])
SELECT array_length(multivec_mean('[[1,0,0,0],[0,1,0,0]]'::multivec), 1) AS mean_dim;

-- 7. Lossless int8 bytea constructor
SELECT
    multivec_k(multivec_from_int8(4, E'\\x7f000000007f0000'::bytea)) AS k_raw,
    multivec_dim(multivec_from_int8(4, E'\\x7f000000007f0000'::bytea)) AS dim_raw;

-- 8. MUVERA FDE asymmetric encoding (doc vs query)
SELECT
    array_length(muvera_encode_doc('[[1,0,0,0,1,0,0,0],[0,1,0,0,0,1,0,0]]'::multivec, 2, 2, 4, 42), 1) AS doc_fde_dim,
    array_length(muvera_encode_query('[[1,0,0,0,1,0,0,0]]'::multivec, 2, 2, 4, 42), 1) AS query_fde_dim;

-- 9. Validation errors (jagged input, mismatched dims)
\set ON_ERROR_STOP off
SELECT '[[1,2],[1,2,3]]'::multivec;
SELECT maxsim_int8('[[1,0,0,0]]'::multivec, '[[1,0]]'::multivec);
\set ON_ERROR_STOP on

DROP EXTENSION pg_maxsim;
