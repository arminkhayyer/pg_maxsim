#include "pg_maxsim.h"

#include "catalog/pg_type.h"
#include "lib/stringinfo.h"
#include "libpq/pqformat.h"
#include "utils/array.h"
#include "utils/builtins.h"
#include "utils/lsyscache.h"

#include <ctype.h>
#include <errno.h>
#include <stdlib.h>

PG_MODULE_MAGIC;

PG_FUNCTION_INFO_V1(multivec_in);
PG_FUNCTION_INFO_V1(multivec_out);
PG_FUNCTION_INFO_V1(multivec_recv);
PG_FUNCTION_INFO_V1(multivec_send);
PG_FUNCTION_INFO_V1(multivec_k);
PG_FUNCTION_INFO_V1(multivec_dim);
PG_FUNCTION_INFO_V1(multivec_bytes);
PG_FUNCTION_INFO_V1(multivec_mean);
PG_FUNCTION_INFO_V1(multivec_from_int8);
PG_FUNCTION_INFO_V1(multivec_from_flat);

MultiVec *
multivec_alloc(uint16 k, uint16 dim, float4 scale)
{
    size_t size;
    MultiVec *mv;

    if (k < 1 || k > MULTIVEC_MAX_K)
        ereport(ERROR,
                (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                 errmsg("multivec vector count %u out of range [1, %d]", k, MULTIVEC_MAX_K)));
    if (dim < 1 || dim > MULTIVEC_MAX_DIM)
        ereport(ERROR,
                (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                 errmsg("multivec dimension %u out of range [1, %d]", dim, MULTIVEC_MAX_DIM)));
    if (!isfinite(scale) || scale <= 0.0f)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("multivec scale must be finite and positive")));

    size = multivec_total_size(k, dim);
    mv = (MultiVec *) palloc0(size);
    SET_VARSIZE(mv, size);
    mv->k = k;
    mv->dim = dim;
    mv->version = MULTIVEC_FORMAT_VERSION;
    mv->flags = MULTIVEC_FLAG_HAS_BITS;
    mv->stride_u64 = multivec_stride_u64(dim);
    mv->scale = scale;
    return mv;
}

void
multivec_validate_header(const MultiVec *mv)
{
    size_t actual_size = VARSIZE_ANY(mv);
    size_t expected_size;

    if (actual_size < sizeof(MultiVec))
        ereport(ERROR,
                (errcode(ERRCODE_DATA_CORRUPTED),
                 errmsg("corrupted multivec header (size %zu)", actual_size)));
    if (mv->version != MULTIVEC_FORMAT_VERSION)
        ereport(ERROR,
                (errcode(ERRCODE_DATA_CORRUPTED),
                 errmsg("unsupported multivec format version %u", mv->version)));
    if (mv->k < 1 || mv->k > MULTIVEC_MAX_K || mv->dim < 1 || mv->dim > MULTIVEC_MAX_DIM)
        ereport(ERROR,
                (errcode(ERRCODE_DATA_CORRUPTED),
                 errmsg("corrupted multivec shape (%u x %u)", mv->k, mv->dim)));

    expected_size = multivec_total_size(mv->k, mv->dim);
    if (actual_size != expected_size)
        ereport(ERROR,
                (errcode(ERRCODE_DATA_CORRUPTED),
                 errmsg("corrupted multivec payload size: got %zu, expected %zu", actual_size, expected_size)));
}

/*
 * Pack 1-bit signs (> 0 -> 1, <= 0 -> 0) into contiguous uint64 words.
 * Matches omnievie/index.py::_pack64 semantics (bit position j % 64 in word j / 64).
 */
void
multivec_pack_bits_from_codes(MultiVec *mv)
{
    const int8 *codes = multivec_codes_cptr(mv);
    uint8 *bits = multivec_bits_ptr(mv);
    uint16 k = mv->k;
    uint16 dim = mv->dim;
    uint16 stride = mv->stride_u64;
    size_t row_bytes = (size_t)stride * 8;

    memset(bits, 0, multivec_bits_bytes(k, stride));
    for (uint16 i = 0; i < k; i++)
    {
        const int8 *row = codes + (size_t)i * dim;
        uint8 *bit_row = bits + (size_t)i * row_bytes;
        for (uint16 w = 0; w < stride; w++)
        {
            uint64 word = 0;
            uint16 base = (uint16)(w * 64);
            uint16 end = (base + 64 < dim) ? (uint16)(base + 64) : dim;
            for (uint16 j = base; j < end; j++)
            {
                if (row[j] > 0)
                    word |= (1ULL << (j - base));
            }
            store_u64_unaligned(bit_row + (size_t)w * 8, word);
        }
    }
    mv->flags |= MULTIVEC_FLAG_HAS_BITS;
}

/* Quantize L2-normalized float rows into fixed-scale int8 [-127, 127]. */
static MultiVec *
multivec_from_float_rows(const float *vals, uint16 k, uint16 dim)
{
    MultiVec *mv = multivec_alloc(k, dim, MULTIVEC_DEFAULT_SCALE);
    int8 *codes = multivec_codes_ptr(mv);

    for (uint16 i = 0; i < k; i++)
    {
        const float *src = vals + (size_t)i * dim;
        int8 *dst = codes + (size_t)i * dim;
        double norm_sq = 0.0;

        for (uint16 j = 0; j < dim; j++)
        {
            if (!isfinite(src[j]))
                ereport(ERROR,
                        (errcode(ERRCODE_DATA_EXCEPTION),
                         errmsg("multivec cannot contain NaN or Inf")));
            norm_sq += (double)src[j] * (double)src[j];
        }

        if (norm_sq > 1e-16)
        {
            float scale_over_norm = MULTIVEC_DEFAULT_SCALE / (float)sqrt(norm_sq);
            for (uint16 j = 0; j < dim; j++)
            {
                float q = roundf(src[j] * scale_over_norm);
                if (q > 127.0f)
                    q = 127.0f;
                else if (q < -127.0f)
                    q = -127.0f;
                dst[j] = (int8)q;
            }
        }
        else
        {
            memset(dst, 0, dim);
        }
    }

    multivec_pack_bits_from_codes(mv);
    return mv;
}

static inline const char *
skip_ws(const char *p)
{
    while (*p && isspace((unsigned char)*p))
        p++;
    return p;
}

/*
 * Text input: '[[0.1,-0.2,...],[0.3,0.4,...]]'::multivec
 */
Datum
multivec_in(PG_FUNCTION_ARGS)
{
    const char *str = PG_GETARG_CSTRING(0);
    const char *p = skip_ws(str);
    size_t cap = 256;
    size_t total_vals = 0;
    float *buf = (float *) palloc(cap * sizeof(float));
    uint16 k = 0;
    uint16 dim = 0;
    MultiVec *mv;

    if (*p != '[')
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                 errmsg("invalid input syntax for type multivec: must start with \"[[\"")));
    p = skip_ws(p + 1);

    if (*p == ']')
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                 errmsg("multivec must contain at least one vector")));

    for (;;)
    {
        uint16 cur_dim = 0;

        if (*p != '[')
            ereport(ERROR,
                    (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                     errmsg("invalid input syntax for type multivec: expected \"[\" for inner vector")));
        p = skip_ws(p + 1);

        if (*p == ']')
            ereport(ERROR,
                    (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                     errmsg("multivec inner vector cannot be empty")));

        for (;;)
        {
            char *endptr;
            float val;

            errno = 0;
            val = strtof(p, &endptr);
            if (endptr == p || errno == ERANGE || !isfinite(val))
                ereport(ERROR,
                        (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                         errmsg("invalid float value in multivec literal near \"%.20s\"", p)));

            if (total_vals >= cap)
            {
                cap *= 2;
                buf = (float *) repalloc(buf, cap * sizeof(float));
            }
            buf[total_vals++] = val;
            cur_dim++;
            if (cur_dim > MULTIVEC_MAX_DIM)
                ereport(ERROR,
                        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                         errmsg("multivec dimension exceeds limit %d", MULTIVEC_MAX_DIM)));

            p = skip_ws(endptr);
            if (*p == ',')
            {
                p = skip_ws(p + 1);
                continue;
            }
            if (*p == ']')
            {
                p = skip_ws(p + 1);
                break;
            }
            ereport(ERROR,
                    (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                     errmsg("invalid input syntax for type multivec near \"%.20s\"", p)));
        }

        if (k == 0)
            dim = cur_dim;
        else if (cur_dim != dim)
            ereport(ERROR,
                    (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                     errmsg("multivec vectors must have uniform dimension: expected %u, got %u", dim, cur_dim)));

        k++;
        if (k > MULTIVEC_MAX_K)
            ereport(ERROR,
                    (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                     errmsg("multivec vector count exceeds limit %d", MULTIVEC_MAX_K)));

        if (*p == ',')
        {
            p = skip_ws(p + 1);
            continue;
        }
        if (*p == ']')
        {
            p = skip_ws(p + 1);
            break;
        }
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                 errmsg("invalid input syntax for type multivec near \"%.20s\"", p)));
    }

    if (*p != '\0')
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                 errmsg("unexpected trailing characters in multivec literal: \"%.20s\"", p)));

    mv = multivec_from_float_rows(buf, k, dim);
    pfree(buf);
    PG_RETURN_MULTIVEC(mv);
}

/*
 * Text output: dequantized [[v00,v01,...],[v10,...]]
 */
Datum
multivec_out(PG_FUNCTION_ARGS)
{
    MultiVec *mv = PG_GETARG_MULTIVEC(0);
    const int8 *codes;
    float inv_scale;
    StringInfoData buf;

    multivec_validate_header(mv);
    codes = multivec_codes_cptr(mv);
    inv_scale = 1.0f / mv->scale;

    initStringInfo(&buf);
    appendStringInfoChar(&buf, '[');
    for (uint16 i = 0; i < mv->k; i++)
    {
        const int8 *row = codes + (size_t)i * mv->dim;
        if (i > 0)
            appendStringInfoChar(&buf, ',');
        appendStringInfoChar(&buf, '[');
        for (uint16 j = 0; j < mv->dim; j++)
        {
            if (j > 0)
                appendStringInfoChar(&buf, ',');
            appendStringInfo(&buf, "%.4f", (double)((float)row[j] * inv_scale));
        }
        appendStringInfoChar(&buf, ']');
    }
    appendStringInfoChar(&buf, ']');

    PG_RETURN_CSTRING(buf.data);
}

/*
 * Binary wire protocol:
 *   uint8  version (1)
 *   uint16 k
 *   uint16 dim
 *   float4 scale
 *   int8   codes[k * dim]
 * Sign bitmaps are reconstructed deterministically on receive.
 */
Datum
multivec_recv(PG_FUNCTION_ARGS)
{
    StringInfo buf = (StringInfo) PG_GETARG_POINTER(0);
    uint8  version = (uint8) pq_getmsgbyte(buf);
    uint16 k = (uint16) pq_getmsgint(buf, 2);
    uint16 dim = (uint16) pq_getmsgint(buf, 2);
    float4 scale = pq_getmsgfloat4(buf);
    MultiVec *mv;
    size_t nbytes;
    const char *raw;

    if (version != MULTIVEC_FORMAT_VERSION)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_BINARY_REPRESENTATION),
                 errmsg("unsupported multivec binary version %u", version)));

    mv = multivec_alloc(k, dim, scale);
    nbytes = multivec_codes_bytes(k, dim);
    raw = pq_getmsgbytes(buf, (int)nbytes);
    memcpy(multivec_codes_ptr(mv), raw, nbytes);
    pq_getmsgend(buf);

    multivec_pack_bits_from_codes(mv);
    PG_RETURN_MULTIVEC(mv);
}

Datum
multivec_send(PG_FUNCTION_ARGS)
{
    MultiVec *mv = PG_GETARG_MULTIVEC(0);
    StringInfoData buf;

    multivec_validate_header(mv);
    pq_begintypsend(&buf);
    pq_sendbyte(&buf, mv->version);
    pq_sendint16(&buf, mv->k);
    pq_sendint16(&buf, mv->dim);
    pq_sendfloat4(&buf, mv->scale);
    pq_sendbytes(&buf, (const char *)multivec_codes_cptr(mv), (int)multivec_codes_bytes(mv->k, mv->dim));
    PG_RETURN_BYTEA_P(pq_endtypsend(&buf));
}

/* Metadata accessors */
Datum
multivec_k(PG_FUNCTION_ARGS)
{
    MultiVec *mv = PG_GETARG_MULTIVEC(0);
    multivec_validate_header(mv);
    PG_RETURN_INT32((int32)mv->k);
}

Datum
multivec_dim(PG_FUNCTION_ARGS)
{
    MultiVec *mv = PG_GETARG_MULTIVEC(0);
    multivec_validate_header(mv);
    PG_RETURN_INT32((int32)mv->dim);
}

Datum
multivec_bytes(PG_FUNCTION_ARGS)
{
    MultiVec *mv = PG_GETARG_MULTIVEC(0);
    multivec_validate_header(mv);
    PG_RETURN_INT32((int32)VARSIZE_ANY(mv));
}

/* Return L2-normalized mean centroid as float4[] (casts cleanly to pgvector `vector`) */
Datum
multivec_mean(PG_FUNCTION_ARGS)
{
    MultiVec *mv = PG_GETARG_MULTIVEC(0);
    float *mean;
    Datum *elems;
    ArrayType *result;

    multivec_validate_header(mv);
    mean = (float *) palloc((size_t)mv->dim * sizeof(float));
    pg_maxsim_compute_mean(mv, mean);

    elems = (Datum *) palloc((size_t)mv->dim * sizeof(Datum));
    for (uint16 j = 0; j < mv->dim; j++)
        elems[j] = Float4GetDatum(mean[j]);

    result = construct_array(elems, (int)mv->dim, FLOAT4OID, sizeof(float4), true, TYPALIGN_INT);
    pfree(mean);
    pfree(elems);
    PG_RETURN_ARRAYTYPE_P(result);
}

/*
 * Fast lossless constructor from pre-quantized int8 bytes (e.g. OmniEVIE codes_int8.tobytes()).
 * SQL: multivec_from_int8(dim int4, raw_codes bytea, scale float4 DEFAULT 127.0)
 */
Datum
multivec_from_int8(PG_FUNCTION_ARGS)
{
    int32 dim_arg = PG_GETARG_INT32(0);
    bytea *raw = PG_GETARG_BYTEA_PP(1);
    float4 scale = PG_GETARG_FLOAT4(2);
    size_t raw_len = (size_t)VARSIZE_ANY_EXHDR(raw);
    size_t k_calc;
    MultiVec *mv;

    if (dim_arg < 1 || dim_arg > MULTIVEC_MAX_DIM)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("dim %d out of range [1, %d]", dim_arg, MULTIVEC_MAX_DIM)));
    if (raw_len == 0 || (raw_len % (size_t)dim_arg) != 0)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("raw_codes byte length (%zu) must be a positive multiple of dim (%d)", raw_len, dim_arg)));

    k_calc = raw_len / (size_t)dim_arg;
    if (k_calc > MULTIVEC_MAX_K)
        ereport(ERROR,
                (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                 errmsg("vector count %zu exceeds limit %d", k_calc, MULTIVEC_MAX_K)));

    mv = multivec_alloc((uint16)k_calc, (uint16)dim_arg, scale);
    memcpy(multivec_codes_ptr(mv), VARDATA_ANY(raw), raw_len);
    multivec_pack_bits_from_codes(mv);
    PG_RETURN_MULTIVEC(mv);
}

/*
 * Fast constructor from flat float4[] array + dim (handles 1D flat or 2D Postgres float4[][]).
 * SQL: multivec_from_flat(dim int4, vals float4[])
 */
Datum
multivec_from_flat(PG_FUNCTION_ARGS)
{
    int32 dim_arg = PG_GETARG_INT32(0);
    ArrayType *arr = PG_GETARG_ARRAYTYPE_P(1);
    int nelems;
    float *vals;
    MultiVec *mv;

    if (dim_arg < 1 || dim_arg > MULTIVEC_MAX_DIM)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("dim %d out of range [1, %d]", dim_arg, MULTIVEC_MAX_DIM)));
    if (ARR_ELEMTYPE(arr) != FLOAT4OID)
        ereport(ERROR,
                (errcode(ERRCODE_DATATYPE_MISMATCH),
                 errmsg("vals must be float4[]")));
    if (ARR_HASNULL(arr))
        ereport(ERROR,
                (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                 errmsg("multivec input array cannot contain NULL elements")));

    nelems = ArrayGetNItems(ARR_NDIM(arr), ARR_DIMS(arr));
    if (nelems <= 0 || (nelems % dim_arg) != 0)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("array length (%d) must be a positive multiple of dim (%d)", nelems, dim_arg)));

    if ((nelems / dim_arg) > MULTIVEC_MAX_K)
        ereport(ERROR,
                (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                 errmsg("vector count %d exceeds limit %d", nelems / dim_arg, MULTIVEC_MAX_K)));

    vals = (float *) ARR_DATA_PTR(arr);
    mv = multivec_from_float_rows(vals, (uint16)(nelems / dim_arg), (uint16)dim_arg);
    PG_RETURN_MULTIVEC(mv);
}
