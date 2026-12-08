#include "pg_maxsim.h"

#include "access/htup_details.h"
#include "catalog/pg_type.h"
#include "funcapi.h"
#include "utils/array.h"
#include "utils/builtins.h"

#include <float.h>

PG_FUNCTION_INFO_V1(maxsim_hamming);
PG_FUNCTION_INFO_V1(maxsim_hamming_distance);
PG_FUNCTION_INFO_V1(maxsim_int8);
PG_FUNCTION_INFO_V1(maxsim_int8_distance);
PG_FUNCTION_INFO_V1(maxsim_score_v2);
PG_FUNCTION_INFO_V1(maxsim_localize_v2);
PG_FUNCTION_INFO_V1(maxsim_localize_mv_v2);
PG_FUNCTION_INFO_V1(pg_maxsim_simd);

/*
 * Entry points of the 0.1.0 SQL definitions. A database keeps calling them
 * after the library is upgraded until ALTER EXTENSION pg_maxsim UPDATE is run,
 * so they keep the 0.1.0 calling convention (see ParamConvention).
 */
PG_FUNCTION_INFO_V1(maxsim_score);
PG_FUNCTION_INFO_V1(maxsim_localize);
PG_FUNCTION_INFO_V1(maxsim_localize_mv);

/* L2-normalized float32 query rows in the padded layout the kernels expect. */
typedef struct QueryRows
{
    float      *rows;           /* q_k rows, stride pg_maxsim_f32_stride(dim), 32-byte aligned */
    uint16      q_k;
    char       *raw;            /* allocation backing `rows` */
} QueryRows;

/* Optional QueryGate weights + spherical noise floor (maxsim_score / maxsim_localize args 2..5). */
typedef struct NoiseFloorArgs
{
    const float *weights;       /* NULL means uniform 1.0 */
    float       theta;
    float       beta;
    bool        length_norm;
} NoiseFloorArgs;

/*
 * How a SQL definition passes noise_theta / noise_beta and what NULL means.
 * 0.2.0 declares them float8 with classic MaxSim defaults; 0.1.0 declared them
 * float4, and its maxsim_localize treated NULLs as the OmniEVIE settings.
 */
typedef struct ParamConvention
{
    bool        float8_params;
    float       theta;          /* used when noise_theta is NULL */
    float       beta;           /* used when noise_beta is NULL */
    bool        length_norm;    /* used when length_norm is NULL */
} ParamConvention;

static const ParamConvention v2_params = {true, 0.0f, 0.0f, false};
static const ParamConvention v1_score_params = {false, 0.0f, 0.0f, false};
static const ParamConvention v1_localize_params = {false, 0.38f, 2.5f, true};

/*
 * Prepared query rows cached in fn_extra for the life of the calling query,
 * keyed by the exact bytes of the query argument (and the doc dim), so a
 * constant query is normalized once rather than once per document row.
 */
typedef struct QueryCache
{
    uint16      dim;
    Size        src_len;
    char       *src;            /* copy of the detoasted query argument */
    QueryRows   q;
} QueryCache;

static void
check_dims(const MultiVec *doc, const MultiVec *query)
{
    if (doc->dim != query->dim)
        ereport(ERROR,
                (errcode(ERRCODE_DATA_EXCEPTION),
                 errmsg("different multivec dimensions: doc has %u, query has %u", doc->dim, query->dim)));
}

static void
check_matching_dims(const MultiVec *doc, const MultiVec *query)
{
    multivec_validate_header(doc);
    multivec_validate_header(query);
    check_dims(doc, query);
}

static void
query_rows_alloc(QueryRows *q, uint16 q_k, uint16 dim)
{
    q->raw = palloc0((size_t) q_k * pg_maxsim_f32_stride(dim) * sizeof(float) + 32);
    q->rows = (float *) TYPEALIGN(32, q->raw);
    q->q_k = q_k;
}

/* L2-normalize one row in place (zero rows stay zero). */
static void
normalize_row(float *row, uint16 dim)
{
    double      nsq = 0.0;

    for (uint32 j = 0; j < dim; j++)
        nsq += (double) row[j] * (double) row[j];
    if (nsq > 1e-16)
    {
        float       inv = (float) (1.0 / sqrt(nsq));

        for (uint32 j = 0; j < dim; j++)
            row[j] *= inv;
    }
}

/* Validate a flat [q_k * dim] (or 2-D [q_k][dim]) float4[] query and copy it L2-normalized. */
static void
query_rows_from_array(QueryRows *q, ArrayType *arr, uint16 dim)
{
    uint32      qs = pg_maxsim_f32_stride(dim);
    int         nelems;
    uint16      q_k;
    const float *src;

    if (ARR_ELEMTYPE(arr) != FLOAT4OID)
        ereport(ERROR,
                (errcode(ERRCODE_DATATYPE_MISMATCH),
                 errmsg("query array must be float4[]")));
    if (ARR_HASNULL(arr) && array_contains_nulls(arr))
        ereport(ERROR,
                (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                 errmsg("query array cannot contain NULL elements")));
    if (ARR_NDIM(arr) > 2 || (ARR_NDIM(arr) == 2 && ARR_DIMS(arr)[1] != (int) dim))
        ereport(ERROR,
                (errcode(ERRCODE_ARRAY_SUBSCRIPT_ERROR),
                 errmsg("query array must be 1-D [q_k * dim] or 2-D [q_k][dim] with dim = %u", dim)));

    nelems = ArrayGetNItems(ARR_NDIM(arr), ARR_DIMS(arr));
    if (nelems <= 0 || (nelems % (int) dim) != 0)
        ereport(ERROR,
                (errcode(ERRCODE_DATA_EXCEPTION),
                 errmsg("query array length (%d) must be a positive multiple of doc dim (%u)", nelems, dim)));
    if ((nelems / (int) dim) > MULTIVEC_MAX_K)
        ereport(ERROR,
                (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                 errmsg("query token count (%d) exceeds limit %d", nelems / (int) dim, MULTIVEC_MAX_K)));

    q_k = (uint16) (nelems / (int) dim);
    src = (const float *) ARR_DATA_PTR(arr);
    query_rows_alloc(q, q_k, dim);

    for (uint32 qi = 0; qi < q_k; qi++)
    {
        const float *srow = src + (size_t) qi * dim;
        float      *drow = q->rows + (size_t) qi * qs;

        for (uint32 j = 0; j < dim; j++)
        {
            if (!isfinite(srow[j]))
                ereport(ERROR,
                        (errcode(ERRCODE_DATA_EXCEPTION),
                         errmsg("query array cannot contain NaN or Inf")));
            drow[j] = srow[j];
        }
        normalize_row(drow, dim);
    }
}

/* Dequantize a `multivec` query into L2-normalized float32 rows. */
static void
query_rows_from_multivec(QueryRows *q, const MultiVec *mv)
{
    uint32      qs = pg_maxsim_f32_stride(mv->dim);
    const int8 *codes = multivec_codes_cptr(mv);
    float       inv_scale = 1.0f / mv->scale;

    query_rows_alloc(q, mv->k, mv->dim);
    for (uint32 qi = 0; qi < mv->k; qi++)
    {
        const int8 *srow = codes + (size_t) qi * mv->dim;
        float      *drow = q->rows + (size_t) qi * qs;

        for (uint32 j = 0; j < mv->dim; j++)
            drow[j] = (float) srow[j] * inv_scale;
        normalize_row(drow, mv->dim);
    }
}

/*
 * Normalized rows for the query argument `src` (a detoasted float4[] or, when
 * is_multivec, a multivec), served from the fn_extra cache when unchanged.
 */
static const QueryRows *
cached_query_rows(FunctionCallInfo fcinfo, const struct varlena *src, uint16 dim, bool is_multivec)
{
    QueryCache *cache = (QueryCache *) fcinfo->flinfo->fn_extra;
    Size        len = VARSIZE_ANY(src);
    MemoryContext oldctx;

    if (cache != NULL && cache->dim == dim && cache->src_len == len &&
        memcmp(cache->src, src, len) == 0)
        return &cache->q;

    /* Detach first so an error while rebuilding never leaves a stale cache behind. */
    fcinfo->flinfo->fn_extra = NULL;
    if (cache != NULL)
    {
        pfree(cache->q.raw);
        pfree(cache->src);
        pfree(cache);
    }

    oldctx = MemoryContextSwitchTo(fcinfo->flinfo->fn_mcxt);
    cache = (QueryCache *) palloc(sizeof(QueryCache));
    if (is_multivec)
        query_rows_from_multivec(&cache->q, (const MultiVec *) src);
    else
        query_rows_from_array(&cache->q, (ArrayType *) src, dim);
    cache->dim = dim;
    cache->src_len = len;
    cache->src = (char *) palloc(len);
    memcpy(cache->src, src, len);
    MemoryContextSwitchTo(oldctx);

    fcinfo->flinfo->fn_extra = cache;
    return &cache->q;
}

static float
get_noise_param(FunctionCallInfo fcinfo, int argno, float dflt, bool float8_params, const char *name)
{
    double      v;

    if (PG_ARGISNULL(argno))
        return dflt;
    v = float8_params ? PG_GETARG_FLOAT8(argno) : (double) PG_GETARG_FLOAT4(argno);
    if (!isfinite(v) || fabs(v) > FLT_MAX)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("%s must be finite", name)));
    return (float) v;
}

/* Reads args 2..5 (weights, noise_theta, noise_beta, length_norm); NULL args mean the convention's defaults. */
static void
read_noise_floor_args(FunctionCallInfo fcinfo, uint16 q_k, const ParamConvention *conv, NoiseFloorArgs *nf)
{
    nf->weights = NULL;
    if (!PG_ARGISNULL(2))
    {
        ArrayType  *warr = PG_GETARG_ARRAYTYPE_P(2);
        int         wlen;
        const float *wptr;

        if (ARR_ELEMTYPE(warr) != FLOAT4OID)
            ereport(ERROR,
                    (errcode(ERRCODE_DATATYPE_MISMATCH),
                     errmsg("weights must be float4[]")));
        if (ARR_HASNULL(warr) && array_contains_nulls(warr))
            ereport(ERROR,
                    (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                     errmsg("weights cannot contain NULL elements")));

        wlen = ArrayGetNItems(ARR_NDIM(warr), ARR_DIMS(warr));
        if (wlen != (int) q_k)
            ereport(ERROR,
                    (errcode(ERRCODE_DATA_EXCEPTION),
                     errmsg("weights length (%d) must equal query token count (%u)", wlen, q_k)));

        wptr = (const float *) ARR_DATA_PTR(warr);
        for (int i = 0; i < wlen; i++)
        {
            if (!isfinite(wptr[i]))
                ereport(ERROR,
                        (errcode(ERRCODE_DATA_EXCEPTION),
                         errmsg("weights cannot contain NaN or Inf")));
        }
        nf->weights = wptr;
    }
    nf->theta = get_noise_param(fcinfo, 3, conv->theta, conv->float8_params, "noise_theta");
    nf->beta = get_noise_param(fcinfo, 4, conv->beta, conv->float8_params, "noise_beta");
    nf->length_norm = PG_ARGISNULL(5) ? conv->length_norm : PG_GETARG_BOOL(5);
}

/*
 * r_i = max_j <q_i, d_j> / doc->scale,  e_i = max(0, r_i - theta)
 * score = sum_i w_i * (r_i + beta * e_i) / (length_norm ? sum_i w_i : 1)
 * Optionally reports r_i (sims) and w_i * e_i (contribs) per query token.
 */
static float
noise_floor_score(const MultiVec *doc, const float *best_dot, uint16 q_k, const NoiseFloorArgs *nf,
                  float *out_sims, float *out_contribs)
{
    float       inv_scale = 1.0f / doc->scale;
    float       total = 0.0f;
    float       weight_sum = 0.0f;

    for (uint32 qi = 0; qi < q_k; qi++)
    {
        float       sim = best_dot[qi] * inv_scale;
        float       excess = (sim > nf->theta) ? (sim - nf->theta) : 0.0f;
        float       w = (nf->weights != NULL) ? nf->weights[qi] : 1.0f;

        total += w * (sim + nf->beta * excess);
        weight_sum += w;
        if (out_sims != NULL)
            out_sims[qi] = sim;
        if (out_contribs != NULL)
            out_contribs[qi] = w * excess;
    }

    if (nf->length_norm && weight_sum > 1e-6f)
        return total / weight_sum;
    return total;
}

/* Stage 2: 1-bit Hamming MaxSim similarity (higher = better) */
static float
hamming_from_args(FunctionCallInfo fcinfo)
{
    MultiVec   *query = PG_GETARG_MULTIVEC(1);
    MultiVec   *doc;

    multivec_validate_header(query);
    /* Only the header and sign bitmaps of an out-of-line doc are fetched from TOAST. */
    doc = multivec_fetch_bits_prefix(PG_GETARG_DATUM(0), query->dim);
    return pg_maxsim_hamming(doc, query);
}

Datum
maxsim_hamming(PG_FUNCTION_ARGS)
{
    PG_RETURN_FLOAT4(hamming_from_args(fcinfo));
}

/* Stage 2 distance operator <~> (negative similarity for ORDER BY ASC) */
Datum
maxsim_hamming_distance(PG_FUNCTION_ARGS)
{
    PG_RETURN_FLOAT4(-hamming_from_args(fcinfo));
}

/* Exact int8 x int8 MaxSim similarity (higher = better) */
Datum
maxsim_int8(PG_FUNCTION_ARGS)
{
    MultiVec   *doc = PG_GETARG_MULTIVEC(0);
    MultiVec   *query = PG_GETARG_MULTIVEC(1);

    check_matching_dims(doc, query);
    PG_RETURN_FLOAT4(pg_maxsim_int8_score(doc, query));
}

/* Distance operator <#> (negative int8 MaxSim for ORDER BY ASC) */
Datum
maxsim_int8_distance(PG_FUNCTION_ARGS)
{
    MultiVec   *doc = PG_GETARG_MULTIVEC(0);
    MultiVec   *query = PG_GETARG_MULTIVEC(1);

    check_matching_dims(doc, query);
    PG_RETURN_FLOAT4(-pg_maxsim_int8_score(doc, query));
}

/*
 * Stage 3: float32 query x int8 doc MaxSim with optional weights and noise floor.
 * CALLED ON NULL INPUT so that weights/parameters may be NULL (= defaults).
 */
static Datum
score_common(FunctionCallInfo fcinfo, const ParamConvention *conv)
{
    MultiVec   *doc;
    const QueryRows *q;
    NoiseFloorArgs nf;
    float      *best;
    int32      *best_idx;
    float       score;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
        PG_RETURN_NULL();

    doc = PG_GETARG_MULTIVEC(0);
    multivec_validate_header(doc);
    q = cached_query_rows(fcinfo, (struct varlena *) PG_GETARG_ARRAYTYPE_P(1), doc->dim, false);
    read_noise_floor_args(fcinfo, q->q_k, conv, &nf);

    best = (float *) palloc((size_t) q->q_k * sizeof(float));
    best_idx = (int32 *) palloc((size_t) q->q_k * sizeof(int32));
    pg_maxsim_f32_best(doc, q->rows, q->q_k, best, best_idx);
    score = noise_floor_score(doc, best, q->q_k, &nf, NULL, NULL);

    pfree(best);
    pfree(best_idx);
    PG_RETURN_FLOAT4(score);
}

Datum
maxsim_score_v2(PG_FUNCTION_ARGS)
{
    return score_common(fcinfo, &v2_params);
}

Datum
maxsim_score(PG_FUNCTION_ARGS)
{
    return score_common(fcinfo, &v1_score_params);
}

/* One kernel pass -> (score, matched_centroids int4[], token_sims float4[], token_contribs float4[]). */
static Datum
build_localize_tuple(FunctionCallInfo fcinfo, const MultiVec *doc, const QueryRows *q, const ParamConvention *conv)
{
    TupleDesc   tupdesc;
    NoiseFloorArgs nf;
    uint16      q_k = q->q_k;
    float      *best = (float *) palloc((size_t) q_k * sizeof(float));
    int32      *centroids = (int32 *) palloc((size_t) q_k * sizeof(int32));
    float      *sims = (float *) palloc((size_t) q_k * sizeof(float));
    float      *contribs = (float *) palloc((size_t) q_k * sizeof(float));
    Datum      *c_datums = (Datum *) palloc((size_t) q_k * sizeof(Datum));
    Datum      *s_datums = (Datum *) palloc((size_t) q_k * sizeof(Datum));
    Datum      *h_datums = (Datum *) palloc((size_t) q_k * sizeof(Datum));
    Datum       values[4];
    bool        nulls[4] = {false, false, false, false};
    float       score;
    HeapTuple   tuple;

    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
        ereport(ERROR,
                (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
                 errmsg("maxsim_localize must return a composite record")));
    tupdesc = BlessTupleDesc(tupdesc);

    read_noise_floor_args(fcinfo, q_k, conv, &nf);
    pg_maxsim_f32_best(doc, q->rows, q_k, best, centroids);
    score = noise_floor_score(doc, best, q_k, &nf, sims, contribs);

    for (uint32 i = 0; i < q_k; i++)
    {
        c_datums[i] = Int32GetDatum(centroids[i]);
        s_datums[i] = Float4GetDatum(sims[i]);
        h_datums[i] = Float4GetDatum(contribs[i]);
    }

    values[0] = Float4GetDatum(score);
    values[1] = PointerGetDatum(construct_array(c_datums, (int) q_k, INT4OID, sizeof(int32), true, TYPALIGN_INT));
    values[2] = PointerGetDatum(construct_array(s_datums, (int) q_k, FLOAT4OID, sizeof(float4), true, TYPALIGN_INT));
    values[3] = PointerGetDatum(construct_array(h_datums, (int) q_k, FLOAT4OID, sizeof(float4), true, TYPALIGN_INT));
    tuple = heap_form_tuple(tupdesc, values, nulls);

    pfree(best);
    pfree(centroids);
    pfree(sims);
    pfree(contribs);
    pfree(c_datums);
    pfree(s_datums);
    pfree(h_datums);
    return HeapTupleGetDatum(tuple);
}

/*
 * maxsim_localize(doc multivec, query_flat float4[], weights, noise_theta, noise_beta, length_norm)
 */
static Datum
localize_common(FunctionCallInfo fcinfo, const ParamConvention *conv)
{
    MultiVec   *doc;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
        PG_RETURN_NULL();

    doc = PG_GETARG_MULTIVEC(0);
    multivec_validate_header(doc);
    return build_localize_tuple(fcinfo, doc,
                                cached_query_rows(fcinfo, (struct varlena *) PG_GETARG_ARRAYTYPE_P(1), doc->dim, false),
                                conv);
}

/* Overload accepting a `multivec` query (dequantized to float32 rows). */
static Datum
localize_mv_common(FunctionCallInfo fcinfo, const ParamConvention *conv)
{
    MultiVec   *doc;
    MultiVec   *query;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
        PG_RETURN_NULL();

    doc = PG_GETARG_MULTIVEC(0);
    query = PG_GETARG_MULTIVEC(1);
    check_matching_dims(doc, query);
    return build_localize_tuple(fcinfo, doc,
                                cached_query_rows(fcinfo, (struct varlena *) query, query->dim, true),
                                conv);
}

Datum
maxsim_localize_v2(PG_FUNCTION_ARGS)
{
    return localize_common(fcinfo, &v2_params);
}

Datum
maxsim_localize_mv_v2(PG_FUNCTION_ARGS)
{
    return localize_mv_common(fcinfo, &v2_params);
}

Datum
maxsim_localize(PG_FUNCTION_ARGS)
{
    return localize_common(fcinfo, &v1_localize_params);
}

Datum
maxsim_localize_mv(PG_FUNCTION_ARGS)
{
    return localize_mv_common(fcinfo, &v1_localize_params);
}

/* Name of the kernel set selected for this CPU: avx2, popcnt, neon, or scalar. */
Datum
pg_maxsim_simd(PG_FUNCTION_ARGS)
{
    PG_RETURN_TEXT_P(cstring_to_text(pg_maxsim_kernel_name()));
}
