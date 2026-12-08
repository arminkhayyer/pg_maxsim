-- pg_maxsim 0.2.0
-- SIMD-accelerated multi-vector late-interaction (MaxSim, 1-bit Hamming, localization, MUVERA)

\echo Use "CREATE EXTENSION pg_maxsim" to load this file. \quit

-- ============================================================================
-- 1. Core `multivec` packed varlena type (int8 fixed-scale + packed 1-bit signs)
-- ============================================================================

-- Text form: '[[0.1,-0.2,...],[...]]' (rows L2-normalized, quantized at 127) or the exact
-- output form '[[12,-5,...],[...]]/127' (int8 codes + scale), which round-trips losslessly.
CREATE TYPE multivec;

CREATE FUNCTION multivec_in(cstring)
RETURNS multivec
AS 'MODULE_PATHNAME', 'multivec_in'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION multivec_out(multivec)
RETURNS cstring
AS 'MODULE_PATHNAME', 'multivec_out'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION multivec_recv(internal)
RETURNS multivec
AS 'MODULE_PATHNAME', 'multivec_recv'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION multivec_send(multivec)
RETURNS bytea
AS 'MODULE_PATHNAME', 'multivec_send'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE TYPE multivec (
    INPUT = multivec_in,
    OUTPUT = multivec_out,
    RECEIVE = multivec_recv,
    SEND = multivec_send,
    INTERNALLENGTH = VARIABLE,
    STORAGE = external,
    ALIGNMENT = double
);

-- ============================================================================
-- 2. Constructors & Inspection Helpers
-- ============================================================================

CREATE FUNCTION multivec_k(multivec)
RETURNS int4
AS 'MODULE_PATHNAME', 'multivec_k'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION multivec_dim(multivec)
RETURNS int4
AS 'MODULE_PATHNAME', 'multivec_dim'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION multivec_bytes(multivec)
RETURNS int4
AS 'MODULE_PATHNAME', 'multivec_bytes'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION multivec_mean(multivec)
RETURNS float4[]
AS 'MODULE_PATHNAME', 'multivec_mean'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION multivec_from_int8(dim int4, raw_codes bytea, scale float8 DEFAULT 127.0)
RETURNS multivec
AS 'MODULE_PATHNAME', 'multivec_from_int8_v2'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION multivec_from_flat(dim int4, vals float4[])
RETURNS multivec
AS 'MODULE_PATHNAME', 'multivec_from_flat'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

-- ============================================================================
-- 3. Stage-2 (1-Bit Hamming) & Stage-3 (int8 / Weighted Noise-Floor) MaxSim
-- ============================================================================

CREATE FUNCTION maxsim_hamming(doc multivec, query multivec)
RETURNS float4
AS 'MODULE_PATHNAME', 'maxsim_hamming'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;

CREATE FUNCTION maxsim_hamming_distance(doc multivec, query multivec)
RETURNS float4
AS 'MODULE_PATHNAME', 'maxsim_hamming_distance'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 10;

CREATE FUNCTION maxsim_int8(doc multivec, query multivec)
RETURNS float4
AS 'MODULE_PATHNAME', 'maxsim_int8'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 25;

CREATE FUNCTION maxsim_int8_distance(doc multivec, query multivec)
RETURNS float4
AS 'MODULE_PATHNAME', 'maxsim_int8_distance'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 25;

-- Stage 3: float32 query x int8 doc MaxSim with optional saliency weights and spherical noise floor.
-- Defaults give classic ColBERT/ColPali MaxSim (OmniEVIE: noise_theta 0.38, noise_beta 2.5, length_norm true).
CREATE FUNCTION maxsim_score(
    doc         multivec,
    query_flat  float4[],
    weights     float4[] DEFAULT NULL,
    noise_theta float8   DEFAULT 0.0,
    noise_beta  float8   DEFAULT 0.0,
    length_norm boolean  DEFAULT false
)
RETURNS float4
AS 'MODULE_PATHNAME', 'maxsim_score_v2'
LANGUAGE C IMMUTABLE CALLED ON NULL INPUT PARALLEL SAFE COST 50;

-- ============================================================================
-- 4. Evidence Localization: Score + Per-Token argmax Centroid IDs & Heat
-- ============================================================================

CREATE TYPE maxsim_localization AS (
    score              float4,
    matched_centroids  int4[],
    token_sims         float4[],
    token_contribs     float4[]
);

CREATE FUNCTION maxsim_localize(
    doc         multivec,
    query_flat  float4[],
    weights     float4[] DEFAULT NULL,
    noise_theta float8   DEFAULT 0.0,
    noise_beta  float8   DEFAULT 0.0,
    length_norm boolean  DEFAULT false
)
RETURNS maxsim_localization
AS 'MODULE_PATHNAME', 'maxsim_localize_v2'
LANGUAGE C IMMUTABLE CALLED ON NULL INPUT PARALLEL SAFE COST 50;

CREATE FUNCTION maxsim_localize(
    doc         multivec,
    query       multivec,
    weights     float4[] DEFAULT NULL,
    noise_theta float8   DEFAULT 0.0,
    noise_beta  float8   DEFAULT 0.0,
    length_norm boolean  DEFAULT false
)
RETURNS maxsim_localization
AS 'MODULE_PATHNAME', 'maxsim_localize_mv_v2'
LANGUAGE C IMMUTABLE CALLED ON NULL INPUT PARALLEL SAFE COST 50;

-- ============================================================================
-- 5. Ergonomic Distance Operators (negative MaxSim for ORDER BY ... ASC)
-- ============================================================================

-- <#> : negative int8 MaxSim distance
CREATE OPERATOR <#> (
    LEFTARG = multivec,
    RIGHTARG = multivec,
    FUNCTION = maxsim_int8_distance
);

-- <~> : negative 1-bit Hamming MaxSim distance (Stage-2 fast filter)
CREATE OPERATOR <~> (
    LEFTARG = multivec,
    RIGHTARG = multivec,
    FUNCTION = maxsim_hamming_distance
);

-- ============================================================================
-- 6. MUVERA Fixed-Dimensional Encoding (FDE) for pgvector HNSW Stage-1 Recall
-- ============================================================================

CREATE FUNCTION muvera_encode_doc(
    doc    multivec,
    k_sim  int4 DEFAULT 2,
    r_reps int4 DEFAULT 16,
    d_proj int4 DEFAULT 16,
    seed   int4 DEFAULT 42
)
RETURNS float4[]
AS 'MODULE_PATHNAME', 'muvera_encode_doc'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;

CREATE FUNCTION muvera_encode_query(
    query  multivec,
    k_sim  int4 DEFAULT 2,
    r_reps int4 DEFAULT 16,
    d_proj int4 DEFAULT 16,
    seed   int4 DEFAULT 42
)
RETURNS float4[]
AS 'MODULE_PATHNAME', 'muvera_encode_query'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE COST 1000;

-- ============================================================================
-- 7. Diagnostics
-- ============================================================================

-- Kernel set selected for this server's CPU at load time: avx2, popcnt, neon, or scalar.
CREATE FUNCTION pg_maxsim_simd()
RETURNS text
AS 'MODULE_PATHNAME', 'pg_maxsim_simd'
LANGUAGE C STABLE STRICT PARALLEL SAFE;
