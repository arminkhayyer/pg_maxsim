#include "pg_maxsim.h"

#include "catalog/pg_type.h"
#include "utils/array.h"
#include "utils/builtins.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

PG_FUNCTION_INFO_V1(muvera_encode_doc);
PG_FUNCTION_INFO_V1(muvera_encode_query);

/* Deterministic SplitMix64 PRNG so doc & query encoders share identical projections statelessly */
static inline uint64
splitmix64_next(uint64 *state)
{
    uint64 z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float
prng_uniform01(uint64 *state)
{
    /* Map upper 53 bits to (0, 1] for safe Box-Muller log */
    uint64 r = splitmix64_next(state) >> 11;
    return (float)(((double)r + 0.5) * (1.0 / 9007199254740992.0));
}

static inline float
prng_normal(uint64 *state)
{
    float u1 = prng_uniform01(state);
    float u2 = prng_uniform01(state);
    return sqrtf(-2.0f * logf(u1)) * cosf((float)(2.0 * M_PI) * u2);
}

static inline int
bucket_hamming(uint32 a, uint32 b)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(a ^ b);
#else
    uint32 x = a ^ b;
    int c = 0;
    while (x)
    {
        x &= x - 1;
        c++;
    }
    return c;
#endif
}

typedef struct MuveraPlanCache
{
    uint16 dim;
    int32  k_sim;
    int32  r_reps;
    int32  d_proj;
    uint64 seed;
    float *hyperplanes; /* [r_reps * k_sim * dim] */
    int8  *jl_signs;    /* [r_reps * d_proj * dim] or NULL */
} MuveraPlanCache;

static void
muvera_fill_projections(
    uint16 dim,
    int32 k_sim,
    int32 r_reps,
    int32 d_proj,
    uint64 seed,
    float *hyperplanes,
    int8 *jl_signs)
{
    uint64 prng = seed ^ 0xA5A5A5A55A5A5A5AULL;
    size_t hp_stride = (size_t)k_sim * (size_t)dim;
    size_t jl_stride = (size_t)d_proj * (size_t)dim;

    for (int32 rep = 0; rep < r_reps; rep++)
    {
        float *hp_rep = hyperplanes + (size_t)rep * hp_stride;
        for (size_t idx = 0; idx < hp_stride; idx++)
            hp_rep[idx] = prng_normal(&prng);

        if (jl_signs != NULL)
        {
            int8 *jl_rep = jl_signs + (size_t)rep * jl_stride;
            size_t idx = 0;
            while (idx < jl_stride)
            {
                uint64 bits = splitmix64_next(&prng);
                for (int b = 0; b < 64 && idx < jl_stride; b++, idx++)
                    jl_rep[idx] = ((bits >> b) & 1ULL) ? 1 : -1;
            }
        }
    }
}

/*
 * Exact SimHash projection <hp, row>: every float x int8 product is exact in
 * double and the summation order is fixed, so bucket ids do not depend on the
 * SIMD kernels or on compiler FMA contraction.
 */
static inline double
simhash_dot(const float *hp, const int8 *row, uint16 dim)
{
    double      acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    uint32      j = 0;

    for (; j + 4 <= dim; j += 4)
    {
        acc0 += (double) hp[j] * (double) row[j];
        acc1 += (double) hp[j + 1] * (double) row[j + 1];
        acc2 += (double) hp[j + 2] * (double) row[j + 2];
        acc3 += (double) hp[j + 3] * (double) row[j + 3];
    }
    for (; j < dim; j++)
        acc0 += (double) hp[j] * (double) row[j];
    return (acc0 + acc1) + (acc2 + acc3);
}

static void
muvera_encode_with_projections(
    const MultiVec *mv,
    bool is_query,
    int32 k_sim,
    int32 r_reps,
    int32 d_proj,
    const float *all_hyperplanes,
    const int8 *all_jl_signs,
    float *out_fde)
{
    uint16      k = mv->k;
    uint16      dim = mv->dim;
    const int8 *codes = multivec_codes_cptr(mv);
    float       inv_scale = 1.0f / mv->scale;
    int32       n_buckets = 1 << k_sim;
    float       rep_scale = 1.0f / sqrtf((float) r_reps);
    float       proj_scale = (d_proj < (int32) dim) ? (1.0f / sqrtf((float) d_proj)) : 1.0f;
    float       combined_scale = rep_scale * proj_scale;
    size_t      hp_stride = (size_t) k_sim * (size_t) dim;
    size_t      jl_stride = (size_t) d_proj * (size_t) dim;

    uint32     *vec_buckets = (uint32 *) palloc((size_t) k * sizeof(uint32));
    int32      *bucket_sum = (int32 *) palloc((size_t) n_buckets * (size_t) dim * sizeof(int32));
    int32      *bucket_cnt = (int32 *) palloc((size_t) n_buckets * sizeof(int32));
    float      *val = (float *) palloc((size_t) dim * sizeof(float));

    for (int32 rep = 0; rep < r_reps; rep++)
    {
        const float *hyperplanes = all_hyperplanes + (size_t) rep * hp_stride;
        const int8 *jl_signs = (all_jl_signs != NULL) ? (all_jl_signs + (size_t) rep * jl_stride) : NULL;
        float      *rep_out = out_fde + (size_t) rep * (size_t) n_buckets * (size_t) d_proj;

        /* 1. Assign every vector to its SimHash bucket; sum integer codes exactly. */
        memset(bucket_sum, 0, (size_t) n_buckets * (size_t) dim * sizeof(int32));
        memset(bucket_cnt, 0, (size_t) n_buckets * sizeof(int32));

        for (uint32 i = 0; i < k; i++)
        {
            const int8 *row = codes + (size_t) i * dim;
            uint32      bucket = 0;
            int32      *sum;

            for (int32 h = 0; h < k_sim; h++)
            {
                if (simhash_dot(hyperplanes + (size_t) h * dim, row, dim) >= 0.0)
                    bucket |= (1U << h);
            }
            vec_buckets[i] = bucket;
            bucket_cnt[bucket]++;

            sum = bucket_sum + (size_t) bucket * dim;
            for (uint32 j = 0; j < dim; j++)
                sum[j] += row[j];
        }

        for (int32 b = 0; b < n_buckets; b++)
        {
            float      *dst = rep_out + (size_t) b * d_proj;

            /*
             * 2. Asymmetric aggregation: queries sum their bucket, documents
             * average it, and empty document buckets copy the vector whose
             * SimHash code is nearest (MUVERA fill_empty_partitions).
             */
            if (bucket_cnt[b] > 0)
            {
                const int32 *sum = bucket_sum + (size_t) b * dim;
                float       factor = is_query ? inv_scale : inv_scale / (float) bucket_cnt[b];

                for (uint32 j = 0; j < dim; j++)
                    val[j] = (float) sum[j] * factor;
            }
            else if (!is_query)
            {
                int         best_hd = k_sim + 1;
                uint16      best_i = 0;
                const int8 *src;

                for (uint32 i = 0; i < k; i++)
                {
                    int         hd = bucket_hamming((uint32) b, vec_buckets[i]);

                    if (hd < best_hd)
                    {
                        best_hd = hd;
                        best_i = i;
                        if (best_hd == 1)
                            break;
                    }
                }
                src = codes + (size_t) best_i * dim;
                for (uint32 j = 0; j < dim; j++)
                    val[j] = (float) src[j] * inv_scale;
            }
            else
            {
                memset(dst, 0, (size_t) d_proj * sizeof(float));
                continue;
            }

            /* 3. Project the bucket to d_proj dims (identity when d_proj == dim, else +-1 JL). */
            if (jl_signs == NULL)
            {
                for (int32 j = 0; j < d_proj; j++)
                    dst[j] = val[j] * combined_scale;
            }
            else
            {
                for (int32 p = 0; p < d_proj; p++)
                {
                    const int8 *srow = jl_signs + (size_t) p * dim;
                    float       s = 0.0f;

                    for (uint32 j = 0; j < dim; j++)
                        s += (srow[j] > 0) ? val[j] : -val[j];
                    dst[p] = s * combined_scale;
                }
            }
        }
    }

    pfree(vec_buckets);
    pfree(bucket_sum);
    pfree(bucket_cnt);
    pfree(val);
}

static MuveraPlanCache *
muvera_get_cached_plan(
    FunctionCallInfo fcinfo,
    uint16 dim,
    int32 k_sim,
    int32 r_reps,
    int32 d_proj,
    uint64 seed)
{
    MuveraPlanCache *cache = (MuveraPlanCache *) fcinfo->flinfo->fn_extra;
    MemoryContext oldctx;

    if (cache != NULL &&
        cache->dim == dim &&
        cache->k_sim == k_sim &&
        cache->r_reps == r_reps &&
        cache->d_proj == d_proj &&
        cache->seed == seed)
    {
        return cache;
    }

    oldctx = MemoryContextSwitchTo(fcinfo->flinfo->fn_mcxt);
    if (cache != NULL)
    {
        if (cache->hyperplanes != NULL)
            pfree(cache->hyperplanes);
        if (cache->jl_signs != NULL)
            pfree(cache->jl_signs);
        pfree(cache);
    }

    cache = (MuveraPlanCache *) palloc(sizeof(MuveraPlanCache));
    cache->dim = dim;
    cache->k_sim = k_sim;
    cache->r_reps = r_reps;
    cache->d_proj = d_proj;
    cache->seed = seed;
    cache->hyperplanes = (float *) palloc((size_t)r_reps * (size_t)k_sim * (size_t)dim * sizeof(float));
    cache->jl_signs = (d_proj < (int32)dim) ? (int8 *) palloc((size_t)r_reps * (size_t)d_proj * (size_t)dim) : NULL;

    muvera_fill_projections(dim, k_sim, r_reps, d_proj, seed, cache->hyperplanes, cache->jl_signs);
    fcinfo->flinfo->fn_extra = cache;
    MemoryContextSwitchTo(oldctx);
    return cache;
}

static Datum
muvera_encode_common(PG_FUNCTION_ARGS, bool is_query)
{
    MultiVec *mv = PG_GETARG_MULTIVEC(0);
    int32 k_sim  = PG_GETARG_INT32(1);
    int32 r_reps = PG_GETARG_INT32(2);
    int32 d_proj = PG_GETARG_INT32(3);
    int32 seed   = PG_GETARG_INT32(4);
    int32 out_dim;
    MuveraPlanCache *cache;
    float *fde;
    Datum *elems;
    ArrayType *result;

    multivec_validate_header(mv);

    if (k_sim < 1 || k_sim > 8)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("k_sim (%d) must be in [1, 8]", k_sim)));
    if (r_reps < 1 || r_reps > 32)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("r_reps (%d) must be in [1, 32]", r_reps)));
    if (d_proj < 1 || d_proj > (int32)mv->dim)
        ereport(ERROR,
                (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
                 errmsg("d_proj (%d) must be in [1, dim=%u]", d_proj, mv->dim)));

    out_dim = r_reps * (1 << k_sim) * d_proj;
    if (out_dim > 16000)
        ereport(ERROR,
                (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
                 errmsg("MUVERA output dimension %d exceeds maximum 16000", out_dim)));

    cache = muvera_get_cached_plan(fcinfo, mv->dim, k_sim, r_reps, d_proj, (uint64)(uint32)seed);
    fde = (float *) palloc((size_t)out_dim * sizeof(float));
    muvera_encode_with_projections(mv, is_query, k_sim, r_reps, d_proj, cache->hyperplanes, cache->jl_signs, fde);

    elems = (Datum *) palloc((size_t)out_dim * sizeof(Datum));
    for (int32 i = 0; i < out_dim; i++)
        elems[i] = Float4GetDatum(fde[i]);

    result = construct_array(elems, out_dim, FLOAT4OID, sizeof(float4), true, TYPALIGN_INT);
    pfree(fde);
    pfree(elems);
    PG_RETURN_ARRAYTYPE_P(result);
}

Datum
muvera_encode_doc(PG_FUNCTION_ARGS)
{
    return muvera_encode_common(fcinfo, false);
}

Datum
muvera_encode_query(PG_FUNCTION_ARGS)
{
    return muvera_encode_common(fcinfo, true);
}
