#ifndef PG_MAXSIM_H
#define PG_MAXSIM_H

#include "postgres.h"
#include "fmgr.h"
#if PG_VERSION_NUM >= 160000
#include "varatt.h"
#endif

#include <math.h>
#include <stdint.h>
#include <string.h>

/* Format limits and constants */
#define MULTIVEC_FORMAT_VERSION 1
#define MULTIVEC_MAX_K          4096
#define MULTIVEC_MAX_DIM        4096
#define MULTIVEC_DEFAULT_SCALE  127.0f

#define MULTIVEC_FLAG_HAS_BITS  0x01

/*
 * Packed `multivec` varlena layout (single contiguous allocation, STORAGE = external):
 *
 *   Header (16 bytes):
 *     int32  vl_len_       PostgreSQL varlena length header
 *     uint16 k             Number of vectors/centroids (1..4096)
 *     uint16 dim           Vector dimension (1..4096; e.g. 64 OmniEVIE, 128 ColBERT)
 *     uint8  version       Format version (1)
 *     uint8  flags         Bit 0 = packed 1-bit sign bitmap present
 *     uint16 stride_u64    ceil(dim / 64) uint64 words per vector
 *     float4 scale         Fixed int8 quantization scale (default 127.0f)
 *
 *   Payload (immediately follows header):
 *     1. uint64 bits[k * stride_u64]   Packed sign bits (> 0 -> 1, <= 0 -> 0)
 *     2. int8   codes[k * dim]         Fixed-scale int8 quantized unit vectors [-127, 127]
 */
typedef struct MultiVec
{
    int32  vl_len_;
    uint16 k;
    uint16 dim;
    uint8  version;
    uint8  flags;
    uint16 stride_u64;
    float4 scale;
} MultiVec;

StaticAssertDecl(sizeof(MultiVec) == 16, "MultiVec header must be 16 bytes");

static inline uint16
multivec_stride_u64(uint16 dim)
{
    return (uint16)(((uint32)dim + 63U) >> 6);
}

static inline size_t
multivec_bits_bytes(uint16 k, uint16 stride_u64)
{
    return (size_t)k * (size_t)stride_u64 * sizeof(uint64);
}

static inline size_t
multivec_codes_bytes(uint16 k, uint16 dim)
{
    return (size_t)k * (size_t)dim * sizeof(int8);
}

static inline size_t
multivec_total_size(uint16 k, uint16 dim)
{
    uint16 stride = multivec_stride_u64(dim);
    return sizeof(MultiVec) + multivec_bits_bytes(k, stride) + multivec_codes_bytes(k, dim);
}

static inline const uint8 *
multivec_bits_cptr(const MultiVec *mv)
{
    return (const uint8 *)mv + sizeof(MultiVec);
}

static inline uint8 *
multivec_bits_ptr(MultiVec *mv)
{
    return (uint8 *)mv + sizeof(MultiVec);
}

static inline const int8 *
multivec_codes_cptr(const MultiVec *mv)
{
    return (const int8 *)((const uint8 *)mv + sizeof(MultiVec) + multivec_bits_bytes(mv->k, mv->stride_u64));
}

static inline int8 *
multivec_codes_ptr(MultiVec *mv)
{
    return (int8 *)((uint8 *)mv + sizeof(MultiVec) + multivec_bits_bytes(mv->k, mv->stride_u64));
}

static inline uint64
load_u64_unaligned(const uint8 *ptr)
{
    uint64 val;
    memcpy(&val, ptr, sizeof(uint64));
    return val;
}

static inline void
store_u64_unaligned(uint8 *ptr, uint64 val)
{
    memcpy(ptr, &val, sizeof(uint64));
}

/* Datum extraction helpers */
#define DatumGetMultiVec(x)     ((MultiVec *) PG_DETOAST_DATUM(x))
#define PG_GETARG_MULTIVEC(n)   DatumGetMultiVec(PG_GETARG_DATUM(n))
#define PG_RETURN_MULTIVEC(x)   PG_RETURN_POINTER(x)

/* Internal constructors & packing helpers (multivec.c) */
MultiVec *multivec_alloc(uint16 k, uint16 dim, float4 scale);
void multivec_pack_bits_from_codes(MultiVec *mv);
void multivec_validate_header(const MultiVec *mv);

/* SIMD kernels (simd_kernels.c) */
int32  pg_maxsim_dot_i8_i8(const int8 *a, const int8 *b, uint16 dim);
float  pg_maxsim_dot_f32_i8(const float *q, const int8 *d, uint16 dim);
float  pg_maxsim_hamming(const MultiVec *doc, const MultiVec *query);
float  pg_maxsim_int8_score(const MultiVec *doc, const MultiVec *query);
float  pg_maxsim_f32_score_and_localize(
    const MultiVec *doc,
    const float *query_flat,
    uint16 q_k,
    const float *weights,
    float noise_theta,
    float noise_beta,
    bool normalize,
    int32 *out_centroids,     /* optional: length q_k */
    float *out_sims,          /* optional: length q_k */
    float *out_contribs       /* optional: length q_k */
);
void   pg_maxsim_compute_mean(const MultiVec *mv, float *out_mean);

/* MUVERA FDE encoder (muvera.c) */
void   pg_maxsim_muvera_encode(
    const MultiVec *mv,
    bool is_query,
    int32 k_sim,
    int32 r_reps,
    int32 d_proj,
    uint64 seed,
    float *out_fde
);

#endif /* PG_MAXSIM_H */
