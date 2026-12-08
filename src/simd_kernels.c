#include "pg_maxsim.h"

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static inline int
popcount64_fast(uint64 x)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (int)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

/*
 * Exact int8 x int8 dot product returning int32.
 * Uses AVX2 _mm256_madd_epi16 (16 int16xint16->int32 multiply-adds per instruction)
 * or ARM NEON / portable scalar fallback. Never overflows int32 for dim <= 4096.
 */
int32
pg_maxsim_dot_i8_i8(const int8 *a, const int8 *b, uint16 dim)
{
    uint16 i = 0;
    int32 sum = 0;

#if defined(__AVX2__)
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m128i lo, hi, s128;

    for (; i + 32 <= dim; i += 32)
    {
        __m128i a0_8 = _mm_loadu_si128((const __m128i *)(a + i));
        __m128i b0_8 = _mm_loadu_si128((const __m128i *)(b + i));
        __m256i a0_16 = _mm256_cvtepi8_epi16(a0_8);
        __m256i b0_16 = _mm256_cvtepi8_epi16(b0_8);
        __m128i a1_8 = _mm_loadu_si128((const __m128i *)(a + i + 16));
        __m128i b1_8 = _mm_loadu_si128((const __m128i *)(b + i + 16));
        __m256i a1_16 = _mm256_cvtepi8_epi16(a1_8);
        __m256i b1_16 = _mm256_cvtepi8_epi16(b1_8);

        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0_16, b0_16));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1_16, b1_16));
    }

    for (; i + 16 <= dim; i += 16)
    {
        __m128i a0_8 = _mm_loadu_si128((const __m128i *)(a + i));
        __m128i b0_8 = _mm_loadu_si128((const __m128i *)(b + i));
        __m256i a0_16 = _mm256_cvtepi8_epi16(a0_8);
        __m256i b0_16 = _mm256_cvtepi8_epi16(b0_8);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0_16, b0_16));
    }

    acc0 = _mm256_add_epi32(acc0, acc1);
    lo = _mm256_castsi256_si128(acc0);
    hi = _mm256_extracti128_si256(acc0, 1);
    s128 = _mm_add_epi32(lo, hi);
    s128 = _mm_hadd_epi32(s128, s128);
    s128 = _mm_hadd_epi32(s128, s128);
    sum = _mm_cvtsi128_si32(s128);

#elif defined(__ARM_NEON)
    int32x4_t acc = vdupq_n_s32(0);
    for (; i + 16 <= dim; i += 16)
    {
        int8x16_t va = vld1q_s8(a + i);
        int8x16_t vb = vld1q_s8(b + i);
        int16x8_t p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        int16x8_t p_hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        acc = vpadalq_s16(acc, p_lo);
        acc = vpadalq_s16(acc, p_hi);
    }
    sum = vaddvq_s32(acc);
#endif

    for (; i < dim; i++)
        sum += (int32)a[i] * (int32)b[i];

    return sum;
}

/*
 * High-precision float32 query x int8 doc dot product (unscaled; caller divides by doc->scale).
 * Matches upstream OmniEVIE S3: einsum("lh,ckh->clk", u_f32, codes_i8) / 127.0.
 */
float
pg_maxsim_dot_f32_i8(const float *q, const int8 *d, uint16 dim)
{
    uint16 i = 0;
    float sum = 0.0f;

#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m128 lo, hi, s;

    for (; i + 16 <= dim; i += 16)
    {
        __m128i d0_8 = _mm_loadl_epi64((const __m128i *)(d + i));
        __m256  d0_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(d0_8));
        __m256  q0_f = _mm256_loadu_ps(q + i);
        __m128i d1_8 = _mm_loadl_epi64((const __m128i *)(d + i + 8));
        __m256  d1_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(d1_8));
        __m256  q1_f = _mm256_loadu_ps(q + i + 8);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(q0_f, d0_f, acc0);
        acc1 = _mm256_fmadd_ps(q1_f, d1_f, acc1);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(q0_f, d0_f));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(q1_f, d1_f));
#endif
    }

    for (; i + 8 <= dim; i += 8)
    {
        __m128i d0_8 = _mm_loadl_epi64((const __m128i *)(d + i));
        __m256  d0_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(d0_8));
        __m256  q0_f = _mm256_loadu_ps(q + i);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(q0_f, d0_f, acc0);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(q0_f, d0_f));
#endif
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    lo = _mm256_castps256_ps128(acc0);
    hi = _mm256_extractf128_ps(acc0, 1);
    s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    sum = _mm_cvtss_f32(s);

#elif defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 8 <= dim; i += 8)
    {
        int8x8_t  d8  = vld1_s8(d + i);
        int16x8_t d16 = vmovl_s8(d8);
        float32x4_t df0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(d16)));
        float32x4_t df1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(d16)));
        acc = vmlaq_f32(acc, vld1q_f32(q + i), df0);
        acc = vmlaq_f32(acc, vld1q_f32(q + i + 4), df1);
    }
    sum = vaddvq_f32(acc);
#endif

    for (; i < dim; i++)
        sum += q[i] * (float)d[i];

    return sum;
}

/*
 * Stage 2: Symmetric 1-bit Hamming MaxSim using hardware POPCNT.
 * Exact match to omnievie/index.py::_hamming_maxsim:
 *   sum_i (1.0 - min_j popcount(q_bits[i] ^ d_bits[j]) / dim)
 */
float
pg_maxsim_hamming(const MultiVec *doc, const MultiVec *query)
{
    const uint8 *d_bits = multivec_bits_cptr(doc);
    const uint8 *q_bits = multivec_bits_cptr(query);
    uint16 d_k = doc->k;
    uint16 q_k = query->k;
    uint16 stride = doc->stride_u64;
    float  inv_dim = 1.0f / (float)doc->dim;
    float  total = 0.0f;

    if (stride == 1)
    {
        /* Fast path for d <= 64 (OmniEVIE d=64): 4x unrolled 1 XOR + 1 popcnt */
        for (uint16 qi = 0; qi < q_k; qi++)
        {
            uint64 qw = load_u64_unaligned(q_bits + (size_t)qi * 8);
            int best_dist = doc->dim;
            uint16 di = 0;

            for (; di + 4 <= d_k; di += 4)
            {
                int d0 = popcount64_fast(qw ^ load_u64_unaligned(d_bits + (size_t)(di + 0) * 8));
                int d1 = popcount64_fast(qw ^ load_u64_unaligned(d_bits + (size_t)(di + 1) * 8));
                int d2 = popcount64_fast(qw ^ load_u64_unaligned(d_bits + (size_t)(di + 2) * 8));
                int d3 = popcount64_fast(qw ^ load_u64_unaligned(d_bits + (size_t)(di + 3) * 8));
                int m01 = (d0 < d1) ? d0 : d1;
                int m23 = (d2 < d3) ? d2 : d3;
                int m = (m01 < m23) ? m01 : m23;
                if (m < best_dist)
                    best_dist = m;
            }
            for (; di < d_k; di++)
            {
                int dist = popcount64_fast(qw ^ load_u64_unaligned(d_bits + (size_t)di * 8));
                if (dist < best_dist)
                    best_dist = dist;
            }
            total += 1.0f - (float)best_dist * inv_dim;
        }
    }
    else if (stride == 2)
    {
        /* Fast path for 64 < d <= 128 (ColBERT / ColPali d=128): 2 XOR + 2 popcnt */
        for (uint16 qi = 0; qi < q_k; qi++)
        {
            uint64 qw0 = load_u64_unaligned(q_bits + (size_t)qi * 16);
            uint64 qw1 = load_u64_unaligned(q_bits + (size_t)qi * 16 + 8);
            int best_dist = doc->dim;
            for (uint16 di = 0; di < d_k; di++)
            {
                uint64 dw0 = load_u64_unaligned(d_bits + (size_t)di * 16);
                uint64 dw1 = load_u64_unaligned(d_bits + (size_t)di * 16 + 8);
                int dist = popcount64_fast(qw0 ^ dw0) + popcount64_fast(qw1 ^ dw1);
                if (dist < best_dist)
                    best_dist = dist;
            }
            total += 1.0f - (float)best_dist * inv_dim;
        }
    }
    else
    {
        /* General arbitrary-dimension path */
        size_t row_bytes = (size_t)stride * 8;
        for (uint16 qi = 0; qi < q_k; qi++)
        {
            const uint8 *q_row = q_bits + (size_t)qi * row_bytes;
            int best_dist = doc->dim;
            for (uint16 di = 0; di < d_k; di++)
            {
                const uint8 *d_row = d_bits + (size_t)di * row_bytes;
                int dist = 0;
                for (uint16 w = 0; w < stride; w++)
                {
                    uint64 qw = load_u64_unaligned(q_row + (size_t)w * 8);
                    uint64 dw = load_u64_unaligned(d_row + (size_t)w * 8);
                    dist += popcount64_fast(qw ^ dw);
                }
                if (dist < best_dist)
                    best_dist = dist;
            }
            total += 1.0f - (float)best_dist * inv_dim;
        }
    }

    return total;
}

#if defined(__AVX2__)
/*
 * Compute 4 dot products (q_row . d_row[0..3]) simultaneously in AVX2 registers.
 * Shares each q_row load across 4 doc centroids, cutting L1 load traffic 4x and
 * exposing 4 independent FMA dependency chains for ~3-4x higher throughput!
 */
static inline void
dot4_f32_i8_avx2(
    const float *q,
    const int8 *d0,
    const int8 *d1,
    const int8 *d2,
    const int8 *d3,
    uint16 dim,
    float out[4])
{
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    uint16 i = 0;
    __m128 h0, h1, h2, h3, t0, t1;

    for (; i + 8 <= dim; i += 8)
    {
        __m256 qv = _mm256_loadu_ps(q + i);
        __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(d0 + i))));
        __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(d1 + i))));
        __m256 v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(d2 + i))));
        __m256 v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(d3 + i))));
#if defined(__FMA__)
        a0 = _mm256_fmadd_ps(qv, v0, a0);
        a1 = _mm256_fmadd_ps(qv, v1, a1);
        a2 = _mm256_fmadd_ps(qv, v2, a2);
        a3 = _mm256_fmadd_ps(qv, v3, a3);
#else
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(qv, v0));
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(qv, v1));
        a2 = _mm256_add_ps(a2, _mm256_mul_ps(qv, v2));
        a3 = _mm256_add_ps(a3, _mm256_mul_ps(qv, v3));
#endif
    }

    /* Fold 4 x __m256 horizontally into 4 floats in one batched shuffle */
    h0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    h1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
    h2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    h3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
    t0 = _mm_hadd_ps(h0, h1);
    t1 = _mm_hadd_ps(h2, h3);
    _mm_storeu_ps(out, _mm_hadd_ps(t0, t1));

    for (; i < dim; i++)
    {
        float qf = q[i];
        out[0] += qf * (float)d0[i];
        out[1] += qf * (float)d1[i];
        out[2] += qf * (float)d2[i];
        out[3] += qf * (float)d3[i];
    }
}

static inline void
dot4_i8_i8_avx2(
    const int8 *q,
    const int8 *d0,
    const int8 *d1,
    const int8 *d2,
    const int8 *d3,
    uint16 dim,
    int32 out[4])
{
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    uint16 i = 0;
    __m128i h0, h1, h2, h3, t0, t1;

    for (; i + 16 <= dim; i += 16)
    {
        __m256i q16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(q + i)));
        __m256i v0  = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(d0 + i)));
        __m256i v1  = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(d1 + i)));
        __m256i v2  = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(d2 + i)));
        __m256i v3  = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(d3 + i)));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(q16, v0));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(q16, v1));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(q16, v2));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(q16, v3));
    }

    h0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
    h1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
    h2 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1));
    h3 = _mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256(a3, 1));
    t0 = _mm_hadd_epi32(h0, h1);
    t1 = _mm_hadd_epi32(h2, h3);
    _mm_storeu_si128((__m128i *)out, _mm_hadd_epi32(t0, t1));

    for (; i < dim; i++)
    {
        int32 qi = (int32)q[i];
        out[0] += qi * (int32)d0[i];
        out[1] += qi * (int32)d1[i];
        out[2] += qi * (int32)d2[i];
        out[3] += qi * (int32)d3[i];
    }
}
#endif

/*
 * Fast int8 x int8 MaxSim when both document and query are `multivec`.
 */
float
pg_maxsim_int8_score(const MultiVec *doc, const MultiVec *query)
{
    const int8 *d_codes = multivec_codes_cptr(doc);
    const int8 *q_codes = multivec_codes_cptr(query);
    uint16 d_k = doc->k;
    uint16 q_k = query->k;
    uint16 dim = doc->dim;
    float  inv_scale = 1.0f / (doc->scale * query->scale);
    int64  total_int = 0;

    for (uint16 qi = 0; qi < q_k; qi++)
    {
        const int8 *q_row = q_codes + (size_t)qi * dim;
        int32 best = INT32_MIN;
        uint16 di = 0;

#if defined(__AVX2__)
        for (; di + 4 <= d_k; di += 4)
        {
            int32 dots[4];
            dot4_i8_i8_avx2(
                q_row,
                d_codes + (size_t)(di + 0) * dim,
                d_codes + (size_t)(di + 1) * dim,
                d_codes + (size_t)(di + 2) * dim,
                d_codes + (size_t)(di + 3) * dim,
                dim, dots);
            if (dots[0] > best) best = dots[0];
            if (dots[1] > best) best = dots[1];
            if (dots[2] > best) best = dots[2];
            if (dots[3] > best) best = dots[3];
        }
#endif
        for (; di < d_k; di++)
        {
            int32 dot = pg_maxsim_dot_i8_i8(q_row, d_codes + (size_t)di * dim, dim);
            if (dot > best)
                best = dot;
        }
        total_int += best;
    }

    return (float)total_int * inv_scale;
}

/*
 * Stage 3: Full OmniEVIE S3 int8 MaxSim + QueryGate weights + spherical noise floor
 * + optional free argmax centroid localization (4-way AVX2 FMA tiled!).
 */
float
pg_maxsim_f32_score_and_localize(
    const MultiVec *doc,
    const float *query_flat,
    uint16 q_k,
    const float *weights,
    float noise_theta,
    float noise_beta,
    bool normalize,
    int32 *out_centroids,
    float *out_sims,
    float *out_contribs)
{
    const int8 *d_codes = multivec_codes_cptr(doc);
    uint16 d_k = doc->k;
    uint16 dim = doc->dim;
    float  inv_scale = 1.0f / doc->scale;
    float  total_score = 0.0f;
    float  weight_sum = 0.0f;

    for (uint16 qi = 0; qi < q_k; qi++)
    {
        const float *q_row = query_flat + (size_t)qi * dim;
        float best_dot = -INFINITY;
        int32 best_idx = 0;
        uint16 di = 0;
        float sim, excess, boosted, w;

#if defined(__AVX2__)
        for (; di + 4 <= d_k; di += 4)
        {
            float dots[4];
            dot4_f32_i8_avx2(
                q_row,
                d_codes + (size_t)(di + 0) * dim,
                d_codes + (size_t)(di + 1) * dim,
                d_codes + (size_t)(di + 2) * dim,
                d_codes + (size_t)(di + 3) * dim,
                dim, dots);
            if (dots[0] > best_dot) { best_dot = dots[0]; best_idx = (int32)(di + 0); }
            if (dots[1] > best_dot) { best_dot = dots[1]; best_idx = (int32)(di + 1); }
            if (dots[2] > best_dot) { best_dot = dots[2]; best_idx = (int32)(di + 2); }
            if (dots[3] > best_dot) { best_dot = dots[3]; best_idx = (int32)(di + 3); }
        }
#endif
        for (; di < d_k; di++)
        {
            float dot = pg_maxsim_dot_f32_i8(q_row, d_codes + (size_t)di * dim, dim);
            if (dot > best_dot)
            {
                best_dot = dot;
                best_idx = (int32)di;
            }
        }

        sim = best_dot * inv_scale;
        excess = (sim > noise_theta) ? (sim - noise_theta) : 0.0f;
        boosted = sim + noise_beta * excess;
        w = (weights != NULL) ? weights[qi] : 1.0f;

        total_score += w * boosted;
        weight_sum += w;

        if (out_centroids != NULL)
            out_centroids[qi] = best_idx;
        if (out_sims != NULL)
            out_sims[qi] = sim;
        if (out_contribs != NULL)
            out_contribs[qi] = w * excess;
    }

    if (normalize && weight_sum > 1e-6f)
        return total_score / weight_sum;
    return total_score;
}

/*
 * Compute L2-normalized mean vector across all stored centroids (for Stage-1 pgvector HNSW).
 */
void
pg_maxsim_compute_mean(const MultiVec *mv, float *out_mean)
{
    const int8 *codes = multivec_codes_cptr(mv);
    uint16 k = mv->k;
    uint16 dim = mv->dim;
    double norm_sq = 0.0;
    float inv_k_scale = 1.0f / ((float)k * mv->scale);

    memset(out_mean, 0, (size_t)dim * sizeof(float));
    for (uint16 i = 0; i < k; i++)
    {
        const int8 *row = codes + (size_t)i * dim;
        for (uint16 j = 0; j < dim; j++)
            out_mean[j] += (float)row[j];
    }

    for (uint16 j = 0; j < dim; j++)
    {
        out_mean[j] *= inv_k_scale;
        norm_sq += (double)out_mean[j] * (double)out_mean[j];
    }

    if (norm_sq > 1e-16)
    {
        float inv_norm = (float)(1.0 / sqrt(norm_sq));
        for (uint16 j = 0; j < dim; j++)
            out_mean[j] *= inv_norm;
    }
}
