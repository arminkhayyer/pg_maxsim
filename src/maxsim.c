#include "pg_maxsim.h"

#include "access/htup_details.h"
#include "catalog/pg_type.h"
#include "funcapi.h"
#include "utils/array.h"
#include "utils/builtins.h"

PG_FUNCTION_INFO_V1(maxsim_hamming);
PG_FUNCTION_INFO_V1(maxsim_hamming_distance);
PG_FUNCTION_INFO_V1(maxsim_int8);
PG_FUNCTION_INFO_V1(maxsim_int8_distance);
PG_FUNCTION_INFO_V1(maxsim_score);
PG_FUNCTION_INFO_V1(maxsim_localize);
PG_FUNCTION_INFO_V1(maxsim_localize_mv);

static void
check_matching_dims(const MultiVec *doc, const MultiVec *query)
{
    multivec_validate_header(doc);
    multivec_validate_header(query);
    if (doc->dim != query->dim)
        ereport(ERROR,
                (errcode(ERRCODE_DATA_EXCEPTION),
                 errmsg("different multivec dimensions: doc has %u, query has %u", doc->dim, query->dim)));
}

/*
 * Extract & L2-normalize a flat float4[] query matrix [q_k * dim] into freshly palloc'd float buffer.
 */
static float *
extract_normalized_query_f32(ArrayType *arr, uint16 dim, uint16 *out_qk)
{
    int nelems;
    uint16 q_k;
    const float *src;
    float *normed;

    if (ARR_ELEMTYPE(arr) != FLOAT4OID)
        ereport(ERROR,
                (errcode(ERRCODE_DATATYPE_MISMATCH),
                 errmsg("query array must be float4[]")));
    if (ARR_HASNULL(arr))
        ereport(ERROR,
                (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                 errmsg("query array cannot contain NULL elements")));

    nelems = ArrayGetNItems(ARR_NDIM(arr), ARR_DIMS(arr));
    if (nelems <= 0 || (nelems % (int)dim) != 0)
        ereport(ERROR,
                (errcode(ERRCODE_DATA_EXCEPTION),
                 errmsg("query array length (%d) must be a positive multiple of doc dim (%u)", nelems, dim)));

    if ((nelems / (int)dim) > MULTIVEC_MAX_K)
        ereport(ERROR,
                (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                 errmsg("query token count (%d) exceeds limit %d", nelems / (int)dim, MULTIVEC_MAX_K)));

    q_k = (uint16)(nelems / (int)dim);
    src = (const float *) ARR_DATA_PTR(arr);
    normed = (float *) palloc((size_t)nelems * sizeof(float));

    for (uint16 qi = 0; qi < q_k; qi++)
    {
        const float *srow = src + (size_t)qi * dim;
        float *drow = normed + (size_t)qi * dim;
        double nsq = 0.0;

        for (uint16 j = 0; j < dim; j++)
        {
            if (!isfinite(srow[j]))
                ereport(ERROR,
                        (errcode(ERRCODE_DATA_EXCEPTION),
                         errmsg("query array cannot contain NaN or Inf")));
            nsq += (double)srow[j] * (double)srow[j];
        }

        if (nsq > 1e-16)
        {
            float inv = (float)(1.0 / sqrt(nsq));
            for (uint16 j = 0; j < dim; j++)
                drow[j] = srow[j] * inv;
        }
        else
        {
            memset(drow, 0, (size_t)dim * sizeof(float));
        }
    }

    *out_qk = q_k;
    return normed;
}

/*
 * Dequantize a `multivec` query into L2-normalized float32 rows for localize/weighted calls.
 */
static float *
dequantize_multivec_f32(const MultiVec *mv)
{
    const int8 *codes = multivec_codes_cptr(mv);
    size_t n = (size_t)mv->k * (size_t)mv->dim;
    float *out = (float *) palloc(n * sizeof(float));
    float inv_scale = 1.0f / mv->scale;

    for (uint16 i = 0; i < mv->k; i++)
    {
        const int8 *srow = codes + (size_t)i * mv->dim;
        float *drow = out + (size_t)i * mv->dim;
        double nsq = 0.0;
        for (uint16 j = 0; j < mv->dim; j++)
        {
            float v = (float)srow[j] * inv_scale;
            drow[j] = v;
            nsq += (double)v * (double)v;
        }
        if (nsq > 1e-16)
        {
            float inv = (float)(1.0 / sqrt(nsq));
            for (uint16 j = 0; j < mv->dim; j++)
                drow[j] *= inv;
        }
    }
    return out;
}

static const float *
extract_optional_weights(FunctionCallInfo fcinfo, int argno, uint16 q_k)
{
    ArrayType *warr;
    int wlen;
    const float *wptr;

    if (PG_ARGISNULL(argno))
        return NULL;

    warr = PG_GETARG_ARRAYTYPE_P(argno);
    if (ARR_ELEMTYPE(warr) != FLOAT4OID)
        ereport(ERROR,
                (errcode(ERRCODE_DATATYPE_MISMATCH),
                 errmsg("weights must be float4[]")));
    if (ARR_HASNULL(warr))
        ereport(ERROR,
                (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                 errmsg("weights cannot contain NULL elements")));

    wlen = ArrayGetNItems(ARR_NDIM(warr), ARR_DIMS(warr));
    if (wlen != (int)q_k)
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
    return wptr;
}

/* Stage 2: 1-bit Hamming MaxSim similarity (higher = better) */
Datum
maxsim_hamming(PG_FUNCTION_ARGS)
{
    MultiVec *doc = PG_GETARG_MULTIVEC(0);
    MultiVec *query = PG_GETARG_MULTIVEC(1);

    check_matching_dims(doc, query);
    PG_RETURN_FLOAT4(pg_maxsim_hamming(doc, query));
}

/* Stage 2 distance operator <~> (negative similarity for ORDER BY ASC) */
Datum
maxsim_hamming_distance(PG_FUNCTION_ARGS)
{
    MultiVec *doc = PG_GETARG_MULTIVEC(0);
    MultiVec *query = PG_GETARG_MULTIVEC(1);

    check_matching_dims(doc, query);
    PG_RETURN_FLOAT4(-pg_maxsim_hamming(doc, query));
}

/* Fast int8 x int8 MaxSim similarity (higher = better) */
Datum
maxsim_int8(PG_FUNCTION_ARGS)
{
    MultiVec *doc = PG_GETARG_MULTIVEC(0);
    MultiVec *query = PG_GETARG_MULTIVEC(1);

    check_matching_dims(doc, query);
    PG_RETURN_FLOAT4(pg_maxsim_int8_score(doc, query));
}

/* Distance operator <#> (negative int8 MaxSim for ORDER BY ASC) */
Datum
maxsim_int8_distance(PG_FUNCTION_ARGS)
{
    MultiVec *doc = PG_GETARG_MULTIVEC(0);
    MultiVec *query = PG_GETARG_MULTIVEC(1);

    check_matching_dims(doc, query);
    PG_RETURN_FLOAT4(-pg_maxsim_int8_score(doc, query));
}

/*
 * Stage 3: Exact OmniEVIE float32 x int8 MaxSim + QueryGate weights + spherical noise floor.
 * Declared CALLED ON NULL INPUT so weights can be NULL.
 */
Datum
maxsim_score(PG_FUNCTION_ARGS)
{
    MultiVec *doc;
    ArrayType *qarr;
    uint16 q_k;
    float *q_norm;
    const float *weights;
    float noise_theta;
    float noise_beta;
    bool normalize;
    float score;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
        PG_RETURN_NULL();

    doc = PG_GETARG_MULTIVEC(0);
    multivec_validate_header(doc);
    qarr = PG_GETARG_ARRAYTYPE_P(1);
    q_norm = extract_normalized_query_f32(qarr, doc->dim, &q_k);
    weights = extract_optional_weights(fcinfo, 2, q_k);
    noise_theta = PG_ARGISNULL(3) ? 0.0f : PG_GETARG_FLOAT4(3);
    noise_beta  = PG_ARGISNULL(4) ? 0.0f : PG_GETARG_FLOAT4(4);
    normalize   = PG_ARGISNULL(5) ? false : PG_GETARG_BOOL(5);

    score = pg_maxsim_f32_score_and_localize(
        doc, q_norm, q_k, weights, noise_theta, noise_beta, normalize,
        NULL, NULL, NULL);

    pfree(q_norm);
    PG_RETURN_FLOAT4(score);
}

static Datum
build_localize_tuple(
    FunctionCallInfo fcinfo,
    const MultiVec *doc,
    const float *q_norm,
    uint16 q_k,
    const float *weights,
    float noise_theta,
    float noise_beta,
    bool normalize)
{
    TupleDesc tupdesc;
    int32 *centroids;
    float *sims;
    float *contribs;
    float score;
    Datum *c_datums;
    Datum *s_datums;
    Datum *h_datums;
    Datum values[4];
    bool  nulls[4] = {false, false, false, false};
    HeapTuple tuple;

    if (get_call_result_type(fcinfo, NULL, &tupdesc) != TYPEFUNC_COMPOSITE)
        ereport(ERROR,
                (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
                 errmsg("maxsim_localize must return a composite record")));
    tupdesc = BlessTupleDesc(tupdesc);

    centroids = (int32 *) palloc((size_t)q_k * sizeof(int32));
    sims      = (float *) palloc((size_t)q_k * sizeof(float));
    contribs  = (float *) palloc((size_t)q_k * sizeof(float));

    score = pg_maxsim_f32_score_and_localize(
        doc, q_norm, q_k, weights, noise_theta, noise_beta, normalize,
        centroids, sims, contribs);

    c_datums = (Datum *) palloc((size_t)q_k * sizeof(Datum));
    s_datums = (Datum *) palloc((size_t)q_k * sizeof(Datum));
    h_datums = (Datum *) palloc((size_t)q_k * sizeof(Datum));
    for (uint16 i = 0; i < q_k; i++)
    {
        c_datums[i] = Int32GetDatum(centroids[i]);
        s_datums[i] = Float4GetDatum(sims[i]);
        h_datums[i] = Float4GetDatum(contribs[i]);
    }

    values[0] = Float4GetDatum(score);
    values[1] = PointerGetDatum(construct_array(c_datums, (int)q_k, INT4OID, sizeof(int32), true, TYPALIGN_INT));
    values[2] = PointerGetDatum(construct_array(s_datums, (int)q_k, FLOAT4OID, sizeof(float4), true, TYPALIGN_INT));
    values[3] = PointerGetDatum(construct_array(h_datums, (int)q_k, FLOAT4OID, sizeof(float4), true, TYPALIGN_INT));

    tuple = heap_form_tuple(tupdesc, values, nulls);

    pfree(centroids);
    pfree(sims);
    pfree(contribs);
    pfree(c_datums);
    pfree(s_datums);
    pfree(h_datums);

    return HeapTupleGetDatum(tuple);
}

/*
 * maxsim_localize(doc multivec, query_flat float4[], weights float4[], noise_theta, noise_beta, normalize)
 * Returns RECORD (score float4, matched_centroids int4[], token_sims float4[], token_contribs float4[]).
 */
Datum
maxsim_localize(PG_FUNCTION_ARGS)
{
    MultiVec *doc;
    ArrayType *qarr;
    uint16 q_k;
    float *q_norm;
    const float *weights;
    float noise_theta;
    float noise_beta;
    bool normalize;
    Datum res;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
        PG_RETURN_NULL();

    doc = PG_GETARG_MULTIVEC(0);
    multivec_validate_header(doc);
    qarr = PG_GETARG_ARRAYTYPE_P(1);
    q_norm = extract_normalized_query_f32(qarr, doc->dim, &q_k);
    weights = extract_optional_weights(fcinfo, 2, q_k);
    noise_theta = PG_ARGISNULL(3) ? 0.38f : PG_GETARG_FLOAT4(3);
    noise_beta  = PG_ARGISNULL(4) ? 2.5f  : PG_GETARG_FLOAT4(4);
    normalize   = PG_ARGISNULL(5) ? true  : PG_GETARG_BOOL(5);

    res = build_localize_tuple(fcinfo, doc, q_norm, q_k, weights, noise_theta, noise_beta, normalize);
    pfree(q_norm);
    return res;
}

/*
 * Convenience overload accepting a `multivec` query directly.
 */
Datum
maxsim_localize_mv(PG_FUNCTION_ARGS)
{
    MultiVec *doc;
    MultiVec *query;
    float *q_norm;
    const float *weights;
    float noise_theta;
    float noise_beta;
    bool normalize;
    Datum res;

    if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
        PG_RETURN_NULL();

    doc = PG_GETARG_MULTIVEC(0);
    query = PG_GETARG_MULTIVEC(1);
    check_matching_dims(doc, query);

    q_norm = dequantize_multivec_f32(query);
    weights = extract_optional_weights(fcinfo, 2, query->k);
    noise_theta = PG_ARGISNULL(3) ? 0.38f : PG_GETARG_FLOAT4(3);
    noise_beta  = PG_ARGISNULL(4) ? 2.5f  : PG_GETARG_FLOAT4(4);
    normalize   = PG_ARGISNULL(5) ? true  : PG_GETARG_BOOL(5);

    res = build_localize_tuple(fcinfo, doc, q_norm, query->k, weights, noise_theta, noise_beta, normalize);
    pfree(q_norm);
    return res;
}
