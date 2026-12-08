-- pg_maxsim 0.1.0 -> 0.2.0

\echo Use "ALTER EXTENSION pg_maxsim UPDATE TO '0.2.0'" to load this file. \quit

-- Scalar parameters become float8 (drivers bind floating-point values as float8), and
-- maxsim_localize defaults to classic MaxSim like maxsim_score. Changing argument types
-- requires recreating the functions; objects that depend on them (views, expression
-- indexes) must be dropped before updating and recreated afterwards.

DROP FUNCTION multivec_from_int8(int4, bytea, float4);
CREATE FUNCTION multivec_from_int8(dim int4, raw_codes bytea, scale float8 DEFAULT 127.0)
RETURNS multivec
AS 'MODULE_PATHNAME', 'multivec_from_int8_v2'
LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

DROP FUNCTION maxsim_score(multivec, float4[], float4[], float4, float4, boolean);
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

DROP FUNCTION maxsim_localize(multivec, float4[], float4[], float4, float4, boolean);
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

DROP FUNCTION maxsim_localize(multivec, multivec, float4[], float4, float4, boolean);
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

-- Planner costs (units of cpu_operator_cost)
ALTER FUNCTION maxsim_hamming(multivec, multivec) COST 10;
ALTER FUNCTION maxsim_hamming_distance(multivec, multivec) COST 10;
ALTER FUNCTION maxsim_int8(multivec, multivec) COST 25;
ALTER FUNCTION maxsim_int8_distance(multivec, multivec) COST 25;
ALTER FUNCTION muvera_encode_doc(multivec, int4, int4, int4, int4) COST 1000;
ALTER FUNCTION muvera_encode_query(multivec, int4, int4, int4, int4) COST 1000;

-- Kernel set selected for this server's CPU at load time: avx2, popcnt, neon, or scalar.
CREATE FUNCTION pg_maxsim_simd()
RETURNS text
AS 'MODULE_PATHNAME', 'pg_maxsim_simd'
LANGUAGE C STABLE STRICT PARALLEL SAFE;
