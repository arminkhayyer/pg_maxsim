/*
 * MaxSim kernels with runtime CPU dispatch.
 *
 * On x86-64 (GCC/Clang) the AVX2+FMA and POPCNT variants are compiled with
 * function-level target attributes and selected once at load time, so a single
 * binary is safe on every x86-64 CPU and still uses AVX2 where available.
 * AArch64 uses NEON, which is part of the base ISA. Other targets, or builds
 * with -DPG_MAXSIM_NO_SIMD, use the portable kernels.
 *
 * The int8 and float32 kernels are register-blocked: a tile of DOC_TILE doc
 * centroids is widened once into an L1-resident buffer and scored against two
 * query rows at a time (8 independent accumulator chains, no int8 conversion
 * in the inner loop).
 */
#include "pg_maxsim.h"

#if !defined(PG_MAXSIM_NO_SIMD) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define PGMS_X86 1
#include <immintrin.h>
#define PGMS_TARGET_AVX2   __attribute__((target("avx2,fma,popcnt")))
#define PGMS_TARGET_POPCNT __attribute__((target("popcnt")))
#elif !defined(PG_MAXSIM_NO_SIMD) && defined(__aarch64__) && defined(__ARM_NEON)
#define PGMS_NEON 1
#include <arm_neon.h>
#endif

#define DOC_TILE 4

typedef float (*hamming_fn) (const MultiVec *doc, const MultiVec *query);
typedef int64 (*int8_total_fn) (const int8 *q, uint16 q_k, const int8 *d, uint16 d_k, uint16 dim);
typedef void (*f32_best_fn) (const float *q, uint16 q_k, const int8 *d, uint16 d_k, uint16 dim,
                             float *best, int32 *best_idx);

/* ------------------------------------------------------------------------
 * Stage 2: symmetric 1-bit Hamming MaxSim
 *   sum_i (1 - min_j popcount(q_bits[i] ^ d_bits[j]) / dim)
 * ------------------------------------------------------------------------ */

static inline int
popcount64(uint64 x)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (int) ((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

/* Shared body; inlined into each target-specific wrapper so POPCNT is emitted where enabled. */
static pg_attribute_always_inline float
hamming_core(const MultiVec *doc, const MultiVec *query)
{
    const uint8 *d_bits = multivec_bits_cptr(doc);
    const uint8 *q_bits = multivec_bits_cptr(query);
    uint32      d_k = doc->k;
    uint32      q_k = query->k;
    uint32      stride = doc->stride_u64;
    size_t      row_bytes = (size_t) stride * 8;
    float       inv_dim = 1.0f / (float) doc->dim;
    float       total = 0.0f;

    for (uint32 qi = 0; qi < q_k; qi++)
    {
        const uint8 *q_row = q_bits + (size_t) qi * row_bytes;
        int         best = doc->dim;
        uint32      di = 0;

        if (stride == 1)
        {
            uint64      qw = load_u64_unaligned(q_row);

            /*
             * Four independent XOR+POPCNT chains reduced with a branchless min tree;
             * the rarely-taken update of `best` is a well-predicted branch.
             */
            for (; di + 4 <= d_k; di += 4)
            {
                const uint8 *p = d_bits + (size_t) di * 8;
                int         h0 = popcount64(qw ^ load_u64_unaligned(p));
                int         h1 = popcount64(qw ^ load_u64_unaligned(p + 8));
                int         h2 = popcount64(qw ^ load_u64_unaligned(p + 16));
                int         h3 = popcount64(qw ^ load_u64_unaligned(p + 24));
                int         m01 = h0 < h1 ? h0 : h1;
                int         m23 = h2 < h3 ? h2 : h3;
                int         m = m01 < m23 ? m01 : m23;

                if (m < best)
                    best = m;
            }
            for (; di < d_k; di++)
            {
                int         h = popcount64(qw ^ load_u64_unaligned(d_bits + (size_t) di * 8));

                if (h < best)
                    best = h;
            }
        }
        else if (stride == 2)
        {
            uint64      qw0 = load_u64_unaligned(q_row);
            uint64      qw1 = load_u64_unaligned(q_row + 8);

            for (; di + 4 <= d_k; di += 4)
            {
                const uint8 *p = d_bits + (size_t) di * 16;
                int         h0 = popcount64(qw0 ^ load_u64_unaligned(p)) + popcount64(qw1 ^ load_u64_unaligned(p + 8));
                int         h1 = popcount64(qw0 ^ load_u64_unaligned(p + 16)) + popcount64(qw1 ^ load_u64_unaligned(p + 24));
                int         h2 = popcount64(qw0 ^ load_u64_unaligned(p + 32)) + popcount64(qw1 ^ load_u64_unaligned(p + 40));
                int         h3 = popcount64(qw0 ^ load_u64_unaligned(p + 48)) + popcount64(qw1 ^ load_u64_unaligned(p + 56));
                int         m01 = h0 < h1 ? h0 : h1;
                int         m23 = h2 < h3 ? h2 : h3;
                int         m = m01 < m23 ? m01 : m23;

                if (m < best)
                    best = m;
            }
            for (; di < d_k; di++)
            {
                const uint8 *p = d_bits + (size_t) di * 16;
                int         h = popcount64(qw0 ^ load_u64_unaligned(p)) + popcount64(qw1 ^ load_u64_unaligned(p + 8));

                if (h < best)
                    best = h;
            }
        }
        else
        {
            for (; di < d_k; di++)
            {
                const uint8 *d_row = d_bits + (size_t) di * row_bytes;
                int         h = 0;

                for (uint32 w = 0; w < stride; w++)
                    h += popcount64(load_u64_unaligned(q_row + (size_t) w * 8) ^ load_u64_unaligned(d_row + (size_t) w * 8));
                if (h < best)
                    best = h;
            }
        }
        total += 1.0f - (float) best * inv_dim;
    }
    return total;
}

static float
hamming_portable(const MultiVec *doc, const MultiVec *query)
{
    return hamming_core(doc, query);
}

#ifdef PGMS_X86
PGMS_TARGET_POPCNT static float
hamming_popcnt(const MultiVec *doc, const MultiVec *query)
{
    return hamming_core(doc, query);
}
#endif

/* ------------------------------------------------------------------------
 * Portable int8 x int8 and float32 x int8 kernels
 * ------------------------------------------------------------------------ */

static int64
int8_total_portable(const int8 *q, uint16 q_k, const int8 *d, uint16 d_k, uint16 dim)
{
    int64       total = 0;

    for (uint32 qi = 0; qi < q_k; qi++)
    {
        const int8 *q_row = q + (size_t) qi * dim;
        int32       best = PG_INT32_MIN;

        for (uint32 di = 0; di < d_k; di++)
        {
            const int8 *d_row = d + (size_t) di * dim;
            int32       dot = 0;

            for (uint32 j = 0; j < dim; j++)
                dot += (int32) q_row[j] * (int32) d_row[j];
            if (dot > best)
                best = dot;
        }
        total += best;
    }
    return total;
}

/* Eight independent partial sums let compilers vectorize without -ffast-math. */
static inline float
dot_f32_i8_portable(const float *q, const int8 *d, uint16 dim)
{
    float       acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float       sum;
    uint32      j = 0;

    for (; j + 8 <= dim; j += 8)
        for (int l = 0; l < 8; l++)
            acc[l] += q[j + l] * (float) d[j + l];
    sum = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; j < dim; j++)
        sum += q[j] * (float) d[j];
    return sum;
}

static void
f32_best_portable(const float *q, uint16 q_k, const int8 *d, uint16 d_k, uint16 dim,
                  float *best, int32 *best_idx)
{
    uint32      qs = pg_maxsim_f32_stride(dim);

    for (uint32 qi = 0; qi < q_k; qi++)
    {
        const float *q_row = q + (size_t) qi * qs;
        float       b = -INFINITY;
        int32       bi = 0;

        for (uint32 di = 0; di < d_k; di++)
        {
            float       s = dot_f32_i8_portable(q_row, d + (size_t) di * dim, dim);

            if (s > b)
            {
                b = s;
                bi = (int32) di;
            }
        }
        best[qi] = b;
        best_idx[qi] = bi;
    }
}

/* ------------------------------------------------------------------------
 * x86-64 AVX2 + FMA kernels
 * ------------------------------------------------------------------------ */
#ifdef PGMS_X86

/* Horizontal sums of four 8-lane accumulators -> one 4-lane vector. */
PGMS_TARGET_AVX2 static inline __m128
hsum4_ps(__m256 a0, __m256 a1, __m256 a2, __m256 a3)
{
    __m128      h0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    __m128      h1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
    __m128      h2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    __m128      h3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));

    return _mm_hadd_ps(_mm_hadd_ps(h0, h1), _mm_hadd_ps(h2, h3));
}

PGMS_TARGET_AVX2 static inline __m128i
hsum4_epi32(__m256i a0, __m256i a1, __m256i a2, __m256i a3)
{
    __m128i     h0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
    __m128i     h1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
    __m128i     h2 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1));
    __m128i     h3 = _mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256(a3, 1));

    return _mm_hadd_epi32(_mm_hadd_epi32(h0, h1), _mm_hadd_epi32(h2, h3));
}

PGMS_TARGET_AVX2 static void
f32_best_avx2(const float *q, uint16 q_k, const int8 *d, uint16 d_k, uint16 dim,
              float *best, int32 *best_idx)
{
    uint32      qs = pg_maxsim_f32_stride(dim);
    char       *raw = palloc0((size_t) DOC_TILE * qs * sizeof(float) + 32);
    float      *tile = (float *) TYPEALIGN(32, raw);

    for (uint32 qi = 0; qi < q_k; qi++)
    {
        best[qi] = -INFINITY;
        best_idx[qi] = 0;
    }

    for (uint32 db = 0; db < d_k; db += DOC_TILE)
    {
        uint32      nrows = Min(DOC_TILE, (uint32) d_k - db);
        uint32      qi = 0;

        /*
         * Widen the tile once; it is reused by every query row. Padding
         * columns stay zero, and rows past nrows in the last tile hold stale
         * values whose results are ignored.
         */
        for (uint32 r = 0; r < nrows; r++)
        {
            const int8 *src = d + (size_t) (db + r) * dim;
            float      *dst = tile + (size_t) r * qs;
            uint32      j = 0;

            for (; j + 8 <= dim; j += 8)
                _mm256_store_ps(dst + j, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (src + j)))));
            for (; j < dim; j++)
                dst[j] = (float) src[j];
        }

        for (; qi + 2 <= q_k; qi += 2)
        {
            const float *q0 = q + (size_t) qi * qs;
            const float *q1 = q0 + qs;
            __m256      a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
            __m256      a10 = a00, a11 = a00, a12 = a00, a13 = a00;
            float       o0[4], o1[4];

            for (uint32 j = 0; j < qs; j += 8)
            {
                __m256      v0 = _mm256_loadu_ps(q0 + j);
                __m256      v1 = _mm256_loadu_ps(q1 + j);
                __m256      t0 = _mm256_load_ps(tile + j);
                __m256      t1 = _mm256_load_ps(tile + qs + j);
                __m256      t2 = _mm256_load_ps(tile + 2 * qs + j);
                __m256      t3 = _mm256_load_ps(tile + 3 * qs + j);

                a00 = _mm256_fmadd_ps(v0, t0, a00);
                a01 = _mm256_fmadd_ps(v0, t1, a01);
                a02 = _mm256_fmadd_ps(v0, t2, a02);
                a03 = _mm256_fmadd_ps(v0, t3, a03);
                a10 = _mm256_fmadd_ps(v1, t0, a10);
                a11 = _mm256_fmadd_ps(v1, t1, a11);
                a12 = _mm256_fmadd_ps(v1, t2, a12);
                a13 = _mm256_fmadd_ps(v1, t3, a13);
            }
            _mm_storeu_ps(o0, hsum4_ps(a00, a01, a02, a03));
            _mm_storeu_ps(o1, hsum4_ps(a10, a11, a12, a13));
            for (uint32 r = 0; r < nrows; r++)
            {
                if (o0[r] > best[qi])
                {
                    best[qi] = o0[r];
                    best_idx[qi] = (int32) (db + r);
                }
                if (o1[r] > best[qi + 1])
                {
                    best[qi + 1] = o1[r];
                    best_idx[qi + 1] = (int32) (db + r);
                }
            }
        }

        if (qi < q_k)
        {
            const float *q0 = q + (size_t) qi * qs;
            __m256      a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            float       o0[4];

            for (uint32 j = 0; j < qs; j += 8)
            {
                __m256      v0 = _mm256_loadu_ps(q0 + j);

                a0 = _mm256_fmadd_ps(v0, _mm256_load_ps(tile + j), a0);
                a1 = _mm256_fmadd_ps(v0, _mm256_load_ps(tile + qs + j), a1);
                a2 = _mm256_fmadd_ps(v0, _mm256_load_ps(tile + 2 * qs + j), a2);
                a3 = _mm256_fmadd_ps(v0, _mm256_load_ps(tile + 3 * qs + j), a3);
            }
            _mm_storeu_ps(o0, hsum4_ps(a0, a1, a2, a3));
            for (uint32 r = 0; r < nrows; r++)
            {
                if (o0[r] > best[qi])
                {
                    best[qi] = o0[r];
                    best_idx[qi] = (int32) (db + r);
                }
            }
        }
    }
    pfree(raw);
}

/*
 * int8 codes are widened to int16 so _mm256_madd_epi16 can accumulate pairs
 * into int32 lanes: |sum| <= 4096 * 128 * 128 < 2^31, so no overflow.
 */
PGMS_TARGET_AVX2 static int64
int8_total_avx2(const int8 *q, uint16 q_k, const int8 *d, uint16 d_k, uint16 dim)
{
    uint32      qs = ((uint32) dim + 15U) & ~15U;
    char       *q_raw = palloc0((size_t) q_k * qs * sizeof(int16) + 32);
    char       *t_raw = palloc0((size_t) DOC_TILE * qs * sizeof(int16) + 32);
    int16      *q16 = (int16 *) TYPEALIGN(32, q_raw);
    int16      *tile = (int16 *) TYPEALIGN(32, t_raw);
    int32      *best = (int32 *) palloc((size_t) q_k * sizeof(int32));
    int64       total = 0;

    for (uint32 qi = 0; qi < q_k; qi++)
    {
        const int8 *src = q + (size_t) qi * dim;
        int16      *dst = q16 + (size_t) qi * qs;
        uint32      j = 0;

        for (; j + 16 <= dim; j += 16)
            _mm256_store_si256((__m256i *) (dst + j), _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (src + j))));
        for (; j < dim; j++)
            dst[j] = src[j];
        best[qi] = PG_INT32_MIN;
    }

    for (uint32 db = 0; db < d_k; db += DOC_TILE)
    {
        uint32      nrows = Min(DOC_TILE, (uint32) d_k - db);
        uint32      qi = 0;

        for (uint32 r = 0; r < nrows; r++)
        {
            const int8 *src = d + (size_t) (db + r) * dim;
            int16      *dst = tile + (size_t) r * qs;
            uint32      j = 0;

            for (; j + 16 <= dim; j += 16)
                _mm256_store_si256((__m256i *) (dst + j), _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *) (src + j))));
            for (; j < dim; j++)
                dst[j] = src[j];
        }

        for (; qi + 2 <= q_k; qi += 2)
        {
            const int16 *q0 = q16 + (size_t) qi * qs;
            const int16 *q1 = q0 + qs;
            __m256i     a00 = _mm256_setzero_si256(), a01 = a00, a02 = a00, a03 = a00;
            __m256i     a10 = a00, a11 = a00, a12 = a00, a13 = a00;
            int32       o0[4], o1[4];

            for (uint32 j = 0; j < qs; j += 16)
            {
                __m256i     v0 = _mm256_load_si256((const __m256i *) (q0 + j));
                __m256i     v1 = _mm256_load_si256((const __m256i *) (q1 + j));
                __m256i     t0 = _mm256_load_si256((const __m256i *) (tile + j));
                __m256i     t1 = _mm256_load_si256((const __m256i *) (tile + qs + j));
                __m256i     t2 = _mm256_load_si256((const __m256i *) (tile + 2 * qs + j));
                __m256i     t3 = _mm256_load_si256((const __m256i *) (tile + 3 * qs + j));

                a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(v0, t0));
                a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(v0, t1));
                a02 = _mm256_add_epi32(a02, _mm256_madd_epi16(v0, t2));
                a03 = _mm256_add_epi32(a03, _mm256_madd_epi16(v0, t3));
                a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(v1, t0));
                a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(v1, t1));
                a12 = _mm256_add_epi32(a12, _mm256_madd_epi16(v1, t2));
                a13 = _mm256_add_epi32(a13, _mm256_madd_epi16(v1, t3));
            }
            _mm_storeu_si128((__m128i *) o0, hsum4_epi32(a00, a01, a02, a03));
            _mm_storeu_si128((__m128i *) o1, hsum4_epi32(a10, a11, a12, a13));
            for (uint32 r = 0; r < nrows; r++)
            {
                if (o0[r] > best[qi])
                    best[qi] = o0[r];
                if (o1[r] > best[qi + 1])
                    best[qi + 1] = o1[r];
            }
        }

        if (qi < q_k)
        {
            const int16 *q0 = q16 + (size_t) qi * qs;
            __m256i     a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
            int32       o0[4];

            for (uint32 j = 0; j < qs; j += 16)
            {
                __m256i     v0 = _mm256_load_si256((const __m256i *) (q0 + j));

                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(v0, _mm256_load_si256((const __m256i *) (tile + j))));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(v0, _mm256_load_si256((const __m256i *) (tile + qs + j))));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(v0, _mm256_load_si256((const __m256i *) (tile + 2 * qs + j))));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(v0, _mm256_load_si256((const __m256i *) (tile + 3 * qs + j))));
            }
            _mm_storeu_si128((__m128i *) o0, hsum4_epi32(a0, a1, a2, a3));
            for (uint32 r = 0; r < nrows; r++)
            {
                if (o0[r] > best[qi])
                    best[qi] = o0[r];
            }
        }
    }

    for (uint32 qi = 0; qi < q_k; qi++)
        total += best[qi];

    pfree(best);
    pfree(t_raw);
    pfree(q_raw);
    return total;
}
#endif                          /* PGMS_X86 */

/* ------------------------------------------------------------------------
 * AArch64 NEON kernels
 * ------------------------------------------------------------------------ */
#ifdef PGMS_NEON

static void
f32_best_neon(const float *q, uint16 q_k, const int8 *d, uint16 d_k, uint16 dim,
              float *best, int32 *best_idx)
{
    uint32      qs = pg_maxsim_f32_stride(dim);
    char       *raw = palloc0((size_t) DOC_TILE * qs * sizeof(float) + 16);
    float      *tile = (float *) TYPEALIGN(16, raw);

    for (uint32 qi = 0; qi < q_k; qi++)
    {
        best[qi] = -INFINITY;
        best_idx[qi] = 0;
    }

    for (uint32 db = 0; db < d_k; db += DOC_TILE)
    {
        uint32      nrows = Min(DOC_TILE, (uint32) d_k - db);
        uint32      qi = 0;

        for (uint32 r = 0; r < nrows; r++)
        {
            const int8 *src = d + (size_t) (db + r) * dim;
            float      *dst = tile + (size_t) r * qs;
            uint32      j = 0;

            for (; j + 8 <= dim; j += 8)
            {
                int16x8_t   w = vmovl_s8(vld1_s8(src + j));

                vst1q_f32(dst + j, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w))));
                vst1q_f32(dst + j + 4, vcvtq_f32_s32(vmovl_high_s16(w)));
            }
            for (; j < dim; j++)
                dst[j] = (float) src[j];
        }

        for (; qi + 2 <= q_k; qi += 2)
        {
            const float *q0 = q + (size_t) qi * qs;
            const float *q1 = q0 + qs;
            float32x4_t a00 = vdupq_n_f32(0.0f), a01 = a00, a02 = a00, a03 = a00;
            float32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
            float       o0[4], o1[4];

            for (uint32 j = 0; j < qs; j += 4)
            {
                float32x4_t v0 = vld1q_f32(q0 + j);
                float32x4_t v1 = vld1q_f32(q1 + j);
                float32x4_t t0 = vld1q_f32(tile + j);
                float32x4_t t1 = vld1q_f32(tile + qs + j);
                float32x4_t t2 = vld1q_f32(tile + 2 * qs + j);
                float32x4_t t3 = vld1q_f32(tile + 3 * qs + j);

                a00 = vfmaq_f32(a00, v0, t0);
                a01 = vfmaq_f32(a01, v0, t1);
                a02 = vfmaq_f32(a02, v0, t2);
                a03 = vfmaq_f32(a03, v0, t3);
                a10 = vfmaq_f32(a10, v1, t0);
                a11 = vfmaq_f32(a11, v1, t1);
                a12 = vfmaq_f32(a12, v1, t2);
                a13 = vfmaq_f32(a13, v1, t3);
            }
            o0[0] = vaddvq_f32(a00);
            o0[1] = vaddvq_f32(a01);
            o0[2] = vaddvq_f32(a02);
            o0[3] = vaddvq_f32(a03);
            o1[0] = vaddvq_f32(a10);
            o1[1] = vaddvq_f32(a11);
            o1[2] = vaddvq_f32(a12);
            o1[3] = vaddvq_f32(a13);
            for (uint32 r = 0; r < nrows; r++)
            {
                if (o0[r] > best[qi])
                {
                    best[qi] = o0[r];
                    best_idx[qi] = (int32) (db + r);
                }
                if (o1[r] > best[qi + 1])
                {
                    best[qi + 1] = o1[r];
                    best_idx[qi + 1] = (int32) (db + r);
                }
            }
        }

        if (qi < q_k)
        {
            const float *q0 = q + (size_t) qi * qs;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            float       o0[4];

            for (uint32 j = 0; j < qs; j += 4)
            {
                float32x4_t v0 = vld1q_f32(q0 + j);

                a0 = vfmaq_f32(a0, v0, vld1q_f32(tile + j));
                a1 = vfmaq_f32(a1, v0, vld1q_f32(tile + qs + j));
                a2 = vfmaq_f32(a2, v0, vld1q_f32(tile + 2 * qs + j));
                a3 = vfmaq_f32(a3, v0, vld1q_f32(tile + 3 * qs + j));
            }
            o0[0] = vaddvq_f32(a0);
            o0[1] = vaddvq_f32(a1);
            o0[2] = vaddvq_f32(a2);
            o0[3] = vaddvq_f32(a3);
            for (uint32 r = 0; r < nrows; r++)
            {
                if (o0[r] > best[qi])
                {
                    best[qi] = o0[r];
                    best_idx[qi] = (int32) (db + r);
                }
            }
        }
    }
    pfree(raw);
}

/* One query row against four doc centroids; int8 products are exact in int16. */
static int64
int8_total_neon(const int8 *q, uint16 q_k, const int8 *d, uint16 d_k, uint16 dim)
{
    int64       total = 0;

    for (uint32 qi = 0; qi < q_k; qi++)
    {
        const int8 *qr = q + (size_t) qi * dim;
        int32       best = PG_INT32_MIN;
        uint32      di = 0;

        for (; di + 4 <= d_k; di += 4)
        {
            const int8 *d0 = d + (size_t) di * dim;
            const int8 *d1 = d0 + dim;
            const int8 *d2 = d1 + dim;
            const int8 *d3 = d2 + dim;
            int32x4_t   a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
            int32       s[4];
            uint32      j = 0;

            for (; j + 16 <= dim; j += 16)
            {
                int8x16_t   qv = vld1q_s8(qr + j);
                int8x16_t   x0 = vld1q_s8(d0 + j);
                int8x16_t   x1 = vld1q_s8(d1 + j);
                int8x16_t   x2 = vld1q_s8(d2 + j);
                int8x16_t   x3 = vld1q_s8(d3 + j);

                a0 = vpadalq_s16(a0, vmull_s8(vget_low_s8(qv), vget_low_s8(x0)));
                a0 = vpadalq_s16(a0, vmull_high_s8(qv, x0));
                a1 = vpadalq_s16(a1, vmull_s8(vget_low_s8(qv), vget_low_s8(x1)));
                a1 = vpadalq_s16(a1, vmull_high_s8(qv, x1));
                a2 = vpadalq_s16(a2, vmull_s8(vget_low_s8(qv), vget_low_s8(x2)));
                a2 = vpadalq_s16(a2, vmull_high_s8(qv, x2));
                a3 = vpadalq_s16(a3, vmull_s8(vget_low_s8(qv), vget_low_s8(x3)));
                a3 = vpadalq_s16(a3, vmull_high_s8(qv, x3));
            }
            s[0] = vaddvq_s32(a0);
            s[1] = vaddvq_s32(a1);
            s[2] = vaddvq_s32(a2);
            s[3] = vaddvq_s32(a3);
            for (; j < dim; j++)
            {
                int32       qv = qr[j];

                s[0] += qv * d0[j];
                s[1] += qv * d1[j];
                s[2] += qv * d2[j];
                s[3] += qv * d3[j];
            }
            for (int r = 0; r < 4; r++)
                best = s[r] > best ? s[r] : best;
        }
        for (; di < d_k; di++)
        {
            const int8 *dr = d + (size_t) di * dim;
            int32       dot = 0;

            for (uint32 j = 0; j < dim; j++)
                dot += (int32) qr[j] * (int32) dr[j];
            best = dot > best ? dot : best;
        }
        total += best;
    }
    return total;
}
#endif                          /* PGMS_NEON */

/* ------------------------------------------------------------------------
 * Dispatch
 * ------------------------------------------------------------------------ */

static hamming_fn hamming_impl = hamming_portable;
static int8_total_fn int8_impl = int8_total_portable;
static f32_best_fn f32_impl = f32_best_portable;
static const char *kernel_name = "scalar";

void
pg_maxsim_init_kernels(void)
{
#if defined(PGMS_X86)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("popcnt"))
    {
        hamming_impl = hamming_popcnt;
        kernel_name = "popcnt";
    }
    /* __builtin_cpu_supports also verifies that the OS saves YMM state. */
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
        __builtin_cpu_supports("popcnt"))
    {
        int8_impl = int8_total_avx2;
        f32_impl = f32_best_avx2;
        kernel_name = "avx2";
    }
#elif defined(PGMS_NEON)
    int8_impl = int8_total_neon;
    f32_impl = f32_best_neon;
    kernel_name = "neon";
#endif
}

const char *
pg_maxsim_kernel_name(void)
{
    return kernel_name;
}

float
pg_maxsim_hamming(const MultiVec *doc, const MultiVec *query)
{
    return hamming_impl(doc, query);
}

float
pg_maxsim_int8_score(const MultiVec *doc, const MultiVec *query)
{
    int64       total = int8_impl(multivec_codes_cptr(query), query->k,
                                  multivec_codes_cptr(doc), doc->k, doc->dim);

    return (float) ((double) total / ((double) doc->scale * (double) query->scale));
}

void
pg_maxsim_f32_best(const MultiVec *doc, const float *query, uint16 q_k,
                   float *best_dot, int32 *best_idx)
{
    f32_impl(query, q_k, multivec_codes_cptr(doc), doc->k, doc->dim, best_dot, best_idx);
}

/* L2-normalized mean of all dequantized centroids (Stage-1 pgvector HNSW key). */
void
pg_maxsim_compute_mean(const MultiVec *mv, float *out_mean)
{
    const int8 *codes = multivec_codes_cptr(mv);
    uint16      k = mv->k;
    uint16      dim = mv->dim;
    double      norm_sq = 0.0;
    float       inv_k_scale = 1.0f / ((float) k * mv->scale);

    memset(out_mean, 0, (size_t) dim * sizeof(float));
    for (uint32 i = 0; i < k; i++)
    {
        const int8 *row = codes + (size_t) i * dim;

        for (uint32 j = 0; j < dim; j++)
            out_mean[j] += (float) row[j];
    }

    for (uint32 j = 0; j < dim; j++)
    {
        out_mean[j] *= inv_k_scale;
        norm_sq += (double) out_mean[j] * (double) out_mean[j];
    }

    if (norm_sq > 1e-16)
    {
        float       inv_norm = (float) (1.0 / sqrt(norm_sq));

        for (uint32 j = 0; j < dim; j++)
            out_mean[j] *= inv_norm;
    }
}
