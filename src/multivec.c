#include "pg_maxsim.h"

#include "access/detoast.h"
#include "catalog/pg_type.h"
#include "common/shortest_dec.h"
#include "lib/stringinfo.h"
#include "libpq/pqformat.h"
#include "utils/array.h"
#include "utils/builtins.h"

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <stdlib.h>

#ifdef PG_MODULE_MAGIC_EXT
PG_MODULE_MAGIC_EXT(.name = "pg_maxsim", .version = PG_MAXSIM_VERSION_STR);
#else
PG_MODULE_MAGIC;
#endif

extern PGDLLEXPORT void _PG_init(void);

void
_PG_init(void)
{
    pg_maxsim_init_kernels();
}

PG_FUNCTION_INFO_V1(multivec_in);
PG_FUNCTION_INFO_V1(multivec_out);
PG_FUNCTION_INFO_V1(multivec_recv);
PG_FUNCTION_INFO_V1(multivec_send);
PG_FUNCTION_INFO_V1(multivec_k);
PG_FUNCTION_INFO_V1(multivec_dim);
PG_FUNCTION_INFO_V1(multivec_bytes);
PG_FUNCTION_INFO_V1(multivec_mean);
PG_FUNCTION_INFO_V1(multivec_from_int8);     /* 0.1.0 SQL definition */
PG_FUNCTION_INFO_V1(multivec_from_int8_v2);
PG_FUNCTION_INFO_V1(multivec_from_flat);

MultiVec *
multivec_alloc(uint16 k, uint16 dim, float4 scale)
{
    size_t      size;
    MultiVec   *mv;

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

/*
 * Check every header field against the full (detoasted) size of the value, so
 * corrupted data can never steer a kernel outside the allocation. `mv` may be
 * a prefix slice of the value; callers check that the slice covers what they read.
 */
static void
validate_header_fields(const MultiVec *mv, Size full_size)
{
    if (VARSIZE_ANY(mv) < sizeof(MultiVec) || full_size < sizeof(MultiVec))
        ereport(ERROR,
                (errcode(ERRCODE_DATA_CORRUPTED),
                 errmsg("corrupted multivec header (size %zu)", (size_t) full_size)));
    if (mv->version != MULTIVEC_FORMAT_VERSION)
        ereport(ERROR,
                (errcode(ERRCODE_DATA_CORRUPTED),
                 errmsg("unsupported multivec format version %u", mv->version)));
    if (mv->k < 1 || mv->k > MULTIVEC_MAX_K || mv->dim < 1 || mv->dim > MULTIVEC_MAX_DIM ||
        mv->stride_u64 != multivec_stride_u64(mv->dim) ||
        (mv->flags & MULTIVEC_FLAG_HAS_BITS) == 0)
        ereport(ERROR,
                (errcode(ERRCODE_DATA_CORRUPTED),
                 errmsg("corrupted multivec header (%u x %u, stride %u, flags 0x%02x)",
                        mv->k, mv->dim, mv->stride_u64, mv->flags)));
    if (!isfinite(mv->scale) || mv->scale <= 0.0f)
        ereport(ERROR,
                (errcode(ERRCODE_DATA_CORRUPTED),
                 errmsg("corrupted multivec scale")));
    if (full_size != multivec_total_size(mv->k, mv->dim))
        ereport(ERROR,
                (errcode(ERRCODE_DATA_CORRUPTED),
                 errmsg("corrupted multivec payload size: got %zu, expected %zu",
                        (size_t) full_size, multivec_total_size(mv->k, mv->dim))));
}

void
multivec_validate_header(const MultiVec *mv)
{
    validate_header_fields(mv, VARSIZE_ANY(mv));
}

/* Validate a slice holding the header and sign bitmaps of a value of `full_size` bytes. */
void
multivec_validate_prefix(const MultiVec *mv, Size full_size)
{
    validate_header_fields(mv, full_size);
    if (VARSIZE_ANY(mv) < sizeof(MultiVec) + multivec_bits_bytes(mv->k, mv->stride_u64))
        ereport(ERROR,
                (errcode(ERRCODE_DATA_CORRUPTED),
                 errmsg("corrupted multivec sign bitmap")));
}

/*
 * Header + sign bitmaps of a doc for Stage-2 Hamming. For an out-of-line value
 * only that prefix (bitmaps are stored before the int8 codes) is read from
 * TOAST; the doc's k is derived from its raw size and the expected dim.
 * Errors if the doc's dim differs from expected_dim.
 */
MultiVec *
multivec_fetch_bits_prefix(Datum datum, uint16 expected_dim)
{
    MultiVec   *mv = NULL;
    Size        full_size = 0;

    if (VARATT_IS_EXTERNAL_ONDISK(DatumGetPointer(datum)))
    {
        uint16      stride = multivec_stride_u64(expected_dim);
        Size        per_vec = (Size) stride * sizeof(uint64) + expected_dim;

        full_size = toast_raw_datum_size(datum);
        if (full_size > sizeof(MultiVec) && (full_size - sizeof(MultiVec)) % per_vec == 0)
        {
            Size        k = (full_size - sizeof(MultiVec)) / per_vec;

            if (k >= 1 && k <= MULTIVEC_MAX_K)
                mv = (MultiVec *) PG_DETOAST_DATUM_SLICE(datum, 0,
                                                         sizeof(MultiVec) - VARHDRSZ + k * stride * sizeof(uint64));
        }
    }
    if (mv == NULL)
    {
        mv = DatumGetMultiVec(datum);
        full_size = VARSIZE_ANY(mv);
    }

    validate_header_fields(mv, full_size);
    if (mv->dim != expected_dim)
        ereport(ERROR,
                (errcode(ERRCODE_DATA_EXCEPTION),
                 errmsg("different multivec dimensions: doc has %u, query has %u", mv->dim, expected_dim)));
    multivec_validate_prefix(mv, full_size);
    return mv;
}

/* Header only, without detoasting the payload. */
static MultiVec *
multivec_fetch_header(Datum datum)
{
    Size        full_size = toast_raw_datum_size(datum);
    MultiVec   *mv;

    if (VARATT_IS_EXTENDED(DatumGetPointer(datum)))
        mv = (MultiVec *) PG_DETOAST_DATUM_SLICE(datum, 0, sizeof(MultiVec) - VARHDRSZ);
    else
        mv = (MultiVec *) DatumGetPointer(datum);
    validate_header_fields(mv, full_size);
    return mv;
}

/*
 * Pack 1-bit signs (> 0 -> 1, <= 0 -> 0) into contiguous uint64 words
 * (bit j % 64 of word j / 64).
 */
void
multivec_pack_bits_from_codes(MultiVec *mv)
{
    const int8 *codes = multivec_codes_cptr(mv);
    uint8      *bits = multivec_bits_ptr(mv);
    uint16      k = mv->k;
    uint16      dim = mv->dim;
    uint16      stride = mv->stride_u64;
    size_t      row_bytes = (size_t) stride * 8;

    memset(bits, 0, multivec_bits_bytes(k, stride));
    for (uint32 i = 0; i < k; i++)
    {
        const int8 *row = codes + (size_t) i * dim;
        uint8      *bit_row = bits + (size_t) i * row_bytes;

        for (uint32 w = 0; w < stride; w++)
        {
            uint64      word = 0;
            uint16      base = (uint16) (w * 64);
            uint16      end = (base + 64 < dim) ? (uint16) (base + 64) : dim;

            for (uint32 j = base; j < end; j++)
            {
                if (row[j] > 0)
                    word |= (1ULL << (j - base));
            }
            store_u64_unaligned(bit_row + (size_t) w * 8, word);
        }
    }
    mv->flags |= MULTIVEC_FLAG_HAS_BITS;
}

/* L2-normalize float rows and quantize them to fixed-scale int8 in [-127, 127]. */
static MultiVec *
multivec_from_float_rows(const float *vals, uint16 k, uint16 dim)
{
    MultiVec   *mv = multivec_alloc(k, dim, MULTIVEC_DEFAULT_SCALE);
    int8       *codes = multivec_codes_ptr(mv);

    for (uint32 i = 0; i < k; i++)
    {
        const float *src = vals + (size_t) i * dim;
        int8       *dst = codes + (size_t) i * dim;
        double      norm_sq = 0.0;

        for (uint32 j = 0; j < dim; j++)
        {
            if (!isfinite(src[j]))
                ereport(ERROR,
                        (errcode(ERRCODE_DATA_EXCEPTION),
                         errmsg("multivec cannot contain NaN or Inf")));
            norm_sq += (double) src[j] * (double) src[j];
        }

        if (norm_sq > 1e-16)
        {
            float       scale_over_norm = MULTIVEC_DEFAULT_SCALE / (float) sqrt(norm_sq);

            for (uint32 j = 0; j < dim; j++)
            {
                float       q = roundf(src[j] * scale_over_norm);

                if (q > (float) MULTIVEC_MAX_CODE)
                    q = (float) MULTIVEC_MAX_CODE;
                else if (q < (float) -MULTIVEC_MAX_CODE)
                    q = (float) -MULTIVEC_MAX_CODE;
                dst[j] = (int8) q;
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

/*
 * Store already-quantized integer codes verbatim (the exact "[[...]]/scale" text form).
 * Any int8 value is accepted so that everything multivec_out emits reads back.
 */
static MultiVec *
multivec_from_exact_codes(const float *vals, uint16 k, uint16 dim, float4 scale)
{
    MultiVec   *mv = multivec_alloc(k, dim, scale);
    int8       *codes = multivec_codes_ptr(mv);
    size_t      n = (size_t) k * dim;

    for (size_t i = 0; i < n; i++)
    {
        float       v = vals[i];

        if (v != rintf(v) || v < (float) PG_INT8_MIN || v > (float) PG_INT8_MAX)
            ereport(ERROR,
                    (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                     errmsg("quantized multivec literal must contain integer codes in [-128, 127]"),
                     errdetail("Found %g at position %zu.", (double) v, i)));
        codes[i] = (int8) v;
    }
    multivec_pack_bits_from_codes(mv);
    return mv;
}

static inline const char *
skip_ws(const char *p)
{
    while (*p && isspace((unsigned char) *p))
        p++;
    return p;
}

/* Like float4in: reject syntax errors, NaN/Inf and overflow; accept underflow (subnormal or 0). */
static float
parse_float_element(const char *p, char **endptr)
{
    float       val;

    errno = 0;
    val = strtof(p, endptr);
    if (*endptr == p)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                 errmsg("invalid float value in multivec literal near \"%.20s\"", p)));
    if (!isfinite(val))
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                 errmsg("multivec cannot contain NaN or Inf (near \"%.20s\")", p)));
    return val;
}

/*
 * Text input:
 *   '[[0.1,-0.2,...],[0.3,0.4,...]]'   float rows, L2-normalized and quantized at scale 127
 *   '[[12,-5,...],[3,40,...]]/127'     exact int8 codes with an explicit scale (multivec_out form)
 */
Datum
multivec_in(PG_FUNCTION_ARGS)
{
    const char *str = PG_GETARG_CSTRING(0);
    const char *p = skip_ws(str);
    size_t      cap = 256;
    size_t      total_vals = 0;
    float      *buf = (float *) palloc(cap * sizeof(float));
    uint16      k = 0;
    uint16      dim = 0;
    bool        exact = false;
    float4      scale = MULTIVEC_DEFAULT_SCALE;
    MultiVec   *mv;

    if (*p != '[')
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                 errmsg("invalid input syntax for type multivec: must start with \"[[\""),
                 (*p == '{') ? errhint("To pass a query as float4[], cast it explicitly, e.g. '{...}'::float4[].") : 0));
    p = skip_ws(p + 1);

    if (*p == ']')
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                 errmsg("multivec must contain at least one vector")));

    for (;;)
    {
        uint16      cur_dim = 0;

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
            char       *endptr;
            float       val = parse_float_element(p, &endptr);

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

    if (*p == '/')
    {
        char       *endptr;

        p = skip_ws(p + 1);
        scale = parse_float_element(p, &endptr);
        if (scale <= 0.0f)
            ereport(ERROR,
                    (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                     errmsg("multivec scale must be positive")));
        p = skip_ws(endptr);
        exact = true;
    }

    if (*p != '\0')
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
                 errmsg("unexpected trailing characters in multivec literal: \"%.20s\"", p)));

    if (exact)
        mv = multivec_from_exact_codes(buf, k, dim, scale);
    else
        mv = multivec_from_float_rows(buf, k, dim);
    pfree(buf);
    PG_RETURN_MULTIVEC(mv);
}

static inline char *
write_code(char *out, int v)
{
    unsigned int u;

    if (v < 0)
    {
        *out++ = '-';
        u = (unsigned int) (-v);
    }
    else
        u = (unsigned int) v;

    if (u >= 100)
    {
        *out++ = (char) ('0' + u / 100);
        u %= 100;
        *out++ = (char) ('0' + u / 10);
        *out++ = (char) ('0' + u % 10);
    }
    else if (u >= 10)
    {
        *out++ = (char) ('0' + u / 10);
        *out++ = (char) ('0' + u % 10);
    }
    else
        *out++ = (char) ('0' + u);
    return out;
}

/*
 * Text output: exact int8 codes plus scale, e.g. [[127,0],[0,-90]]/127.
 * multivec_in parses this form back bit-for-bit, so pg_dump/restore, text
 * COPY and logical replication are lossless.
 */
Datum
multivec_out(PG_FUNCTION_ARGS)
{
    MultiVec   *mv = PG_GETARG_MULTIVEC(0);
    const int8 *codes;
    StringInfoData buf;
    char        scale_buf[FLOAT_SHORTEST_DECIMAL_LEN];
    char       *out;

    multivec_validate_header(mv);
    codes = multivec_codes_cptr(mv);

    initStringInfo(&buf);
    /* Worst case per code: "-127," (5 chars); per row: "[],"; plus outer brackets and scale. */
    enlargeStringInfo(&buf, (int) ((size_t) mv->k * ((size_t) mv->dim * 5 + 3) + 32));
    out = buf.data + buf.len;
    *out++ = '[';
    for (uint32 i = 0; i < mv->k; i++)
    {
        const int8 *row = codes + (size_t) i * mv->dim;

        if (i > 0)
            *out++ = ',';
        *out++ = '[';
        for (uint32 j = 0; j < mv->dim; j++)
        {
            if (j > 0)
                *out++ = ',';
            out = write_code(out, row[j]);
        }
        *out++ = ']';
    }
    *out++ = ']';
    *out++ = '/';
    buf.len = (int) (out - buf.data);
    buf.data[buf.len] = '\0';

    float_to_shortest_decimal_buf(mv->scale, scale_buf);
    appendStringInfoString(&buf, scale_buf);
    PG_RETURN_CSTRING(buf.data);
}

/*
 * Binary wire protocol:
 *   uint8  version (1)
 *   uint16 k
 *   uint16 dim
 *   float4 scale
 *   int8   codes[k * dim]
 * Sign bitmaps are rebuilt deterministically on receive.
 */
Datum
multivec_recv(PG_FUNCTION_ARGS)
{
    StringInfo  buf = (StringInfo) PG_GETARG_POINTER(0);
    uint8       version = (uint8) pq_getmsgbyte(buf);
    uint16      k = (uint16) pq_getmsgint(buf, 2);
    uint16      dim = (uint16) pq_getmsgint(buf, 2);
    float4      scale = pq_getmsgfloat4(buf);
    MultiVec   *mv;
    size_t      nbytes;
    const char *raw;

    if (version != MULTIVEC_FORMAT_VERSION)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_BINARY_REPRESENTATION),
                 errmsg("unsupported multivec binary version %u", version)));

    mv = multivec_alloc(k, dim, scale);
    nbytes = multivec_codes_bytes(k, dim);
    raw = pq_getmsgbytes(buf, (int) nbytes);
    memcpy(multivec_codes_ptr(mv), raw, nbytes);
    pq_getmsgend(buf);

    multivec_pack_bits_from_codes(mv);
    PG_RETURN_MULTIVEC(mv);
}

Datum
multivec_send(PG_FUNCTION_ARGS)
{
    MultiVec   *mv = PG_GETARG_MULTIVEC(0);
    StringInfoData buf;

    multivec_validate_header(mv);
    pq_begintypsend(&buf);
    pq_sendbyte(&buf, mv->version);
    pq_sendint16(&buf, mv->k);
    pq_sendint16(&buf, mv->dim);
    pq_sendfloat4(&buf, mv->scale);
    pq_sendbytes(&buf, (const char *) multivec_codes_cptr(mv), (int) multivec_codes_bytes(mv->k, mv->dim));
    PG_RETURN_BYTEA_P(pq_endtypsend(&buf));
}

/* Metadata accessors read only the 16-byte header, never the TOASTed payload. */
Datum
multivec_k(PG_FUNCTION_ARGS)
{
    PG_RETURN_INT32((int32) multivec_fetch_header(PG_GETARG_DATUM(0))->k);
}

Datum
multivec_dim(PG_FUNCTION_ARGS)
{
    PG_RETURN_INT32((int32) multivec_fetch_header(PG_GETARG_DATUM(0))->dim);
}

Datum
multivec_bytes(PG_FUNCTION_ARGS)
{
    Datum       d = PG_GETARG_DATUM(0);

    (void) multivec_fetch_header(d);
    PG_RETURN_INT32((int32) toast_raw_datum_size(d));
}

/* L2-normalized mean centroid as float4[] (casts to pgvector `vector`). */
Datum
multivec_mean(PG_FUNCTION_ARGS)
{
    MultiVec   *mv = PG_GETARG_MULTIVEC(0);
    float      *mean;
    Datum      *elems;
    ArrayType  *result;

    multivec_validate_header(mv);
    mean = (float *) palloc((size_t) mv->dim * sizeof(float));
    pg_maxsim_compute_mean(mv, mean);

    elems = (Datum *) palloc((size_t) mv->dim * sizeof(Datum));
    for (uint32 j = 0; j < mv->dim; j++)
        elems[j] = Float4GetDatum(mean[j]);

    result = construct_array(elems, (int) mv->dim, FLOAT4OID, sizeof(float4), true, TYPALIGN_INT);
    pfree(mean);
    pfree(elems);
    PG_RETURN_ARRAYTYPE_P(result);
}

/*
 * Lossless constructor from pre-quantized int8 bytes (row-major [K, dim]).
 * SQL: multivec_from_int8(dim int4, raw_codes bytea, scale float8 DEFAULT 127.0)
 */
static Datum
from_int8_common(FunctionCallInfo fcinfo, float8 scale_arg)
{
    int32       dim_arg = PG_GETARG_INT32(0);
    bytea      *raw = PG_GETARG_BYTEA_PP(1);
    size_t      raw_len = (size_t) VARSIZE_ANY_EXHDR(raw);
    size_t      k_calc;
    MultiVec   *mv;

    /* The scale is stored as float4; reject values that would overflow or underflow to 0. */
    if (!isfinite(scale_arg) || scale_arg <= 0.0 || scale_arg > FLT_MAX || (float4) scale_arg <= 0.0f)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("multivec scale must be finite and positive")));

    if (dim_arg < 1 || dim_arg > MULTIVEC_MAX_DIM)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("dim %d out of range [1, %d]", dim_arg, MULTIVEC_MAX_DIM)));
    if (raw_len == 0 || (raw_len % (size_t) dim_arg) != 0)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("raw_codes byte length (%zu) must be a positive multiple of dim (%d)", raw_len, dim_arg)));

    k_calc = raw_len / (size_t) dim_arg;
    if (k_calc > MULTIVEC_MAX_K)
        ereport(ERROR,
                (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                 errmsg("vector count %zu exceeds limit %d", k_calc, MULTIVEC_MAX_K)));

    mv = multivec_alloc((uint16) k_calc, (uint16) dim_arg, (float4) scale_arg);
    memcpy(multivec_codes_ptr(mv), VARDATA_ANY(raw), raw_len);
    multivec_pack_bits_from_codes(mv);
    PG_RETURN_MULTIVEC(mv);
}

Datum
multivec_from_int8_v2(PG_FUNCTION_ARGS)
{
    return from_int8_common(fcinfo, PG_GETARG_FLOAT8(2));
}

/* Entry point of the 0.1.0 SQL definition (scale float4), kept until ALTER EXTENSION ... UPDATE. */
Datum
multivec_from_int8(PG_FUNCTION_ARGS)
{
    return from_int8_common(fcinfo, (float8) PG_GETARG_FLOAT4(2));
}

/*
 * Constructor from a flat [K * dim] or 2-D [K][dim] float4[] (rows are L2-normalized).
 * SQL: multivec_from_flat(dim int4, vals float4[])
 */
Datum
multivec_from_flat(PG_FUNCTION_ARGS)
{
    int32       dim_arg = PG_GETARG_INT32(0);
    ArrayType  *arr = PG_GETARG_ARRAYTYPE_P(1);
    int         nelems;
    MultiVec   *mv;

    if (dim_arg < 1 || dim_arg > MULTIVEC_MAX_DIM)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("dim %d out of range [1, %d]", dim_arg, MULTIVEC_MAX_DIM)));
    if (ARR_ELEMTYPE(arr) != FLOAT4OID)
        ereport(ERROR,
                (errcode(ERRCODE_DATATYPE_MISMATCH),
                 errmsg("vals must be float4[]")));
    if (ARR_HASNULL(arr) && array_contains_nulls(arr))
        ereport(ERROR,
                (errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
                 errmsg("multivec input array cannot contain NULL elements")));
    if (ARR_NDIM(arr) > 2 || (ARR_NDIM(arr) == 2 && ARR_DIMS(arr)[1] != dim_arg))
        ereport(ERROR,
                (errcode(ERRCODE_ARRAY_SUBSCRIPT_ERROR),
                 errmsg("vals must be 1-D [K * dim] or 2-D [K][dim] with dim = %d", dim_arg)));

    nelems = ArrayGetNItems(ARR_NDIM(arr), ARR_DIMS(arr));
    if (nelems <= 0 || (nelems % dim_arg) != 0)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("array length (%d) must be a positive multiple of dim (%d)", nelems, dim_arg)));

    if ((nelems / dim_arg) > MULTIVEC_MAX_K)
        ereport(ERROR,
                (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                 errmsg("vector count %d exceeds limit %d", nelems / dim_arg, MULTIVEC_MAX_K)));

    mv = multivec_from_float_rows((const float *) ARR_DATA_PTR(arr), (uint16) (nelems / dim_arg), (uint16) dim_arg);
    PG_RETURN_MULTIVEC(mv);
}
