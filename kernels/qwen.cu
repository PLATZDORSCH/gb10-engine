// Qwen3.5-family text model kernels (everything except the dense projections).
// Rounding points follow the reference implementation: every tensor that the
// reference keeps in bf16 is rounded to bf16 at the same place here;
// recurrences and reductions are fp32.
//
// Common shapes: full attention heads of 256 with rotary embedding on the
// first 64 dimensions; Gated DeltaNet heads of 128, depthwise causal conv of
// width 4 over q|k|v, fp32 state [value heads][128][128] per layer. The
// model-dependent kernels live in qwen_dims.cuh and are instantiated per
// model at the end of this file (qwen_* for Qwen3.5-9B, b27_* for Bonsai 27B).

#define QW_HD 128
#define QW_HEAD_DIM 256
#define QW_ROT 64
#define QW_THREADS 256

__device__ __forceinline__ float qw_bf(const bf16 *p, uint64_t i) { return __bfloat162float(p[i]); }
__device__ __forceinline__ float qw_round(float x) { return __bfloat162float(__float2bfloat16(x)); }
// Conversions between fp32 and the storage types; qw_rnd<T>(x) rounds x to T.
__device__ __forceinline__ float qw_f(float x) { return x; }
__device__ __forceinline__ float qw_f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float qw_f(__half x) { return __half2float(x); }
template <class T> __device__ __forceinline__ T qw_cv(float x);
template <> __device__ __forceinline__ float qw_cv<float>(float x) { return x; }
template <> __device__ __forceinline__ bf16 qw_cv<bf16>(float x) { return __float2bfloat16(x); }
template <> __device__ __forceinline__ __half qw_cv<__half>(float x) { return __float2half(x); }
template <class T> __device__ __forceinline__ float qw_rnd(float x) { return qw_f(qw_cv<T>(x)); }
// Attention splits of a decode forward with `keys` visible keys (the host
// rule in Model.attention).
__device__ __forceinline__ uint32_t qw_attn_splits(uint32_t keys) { return min(max((keys + 1023u) / 1024u, 1u), 32u); }
__device__ __forceinline__ float qw_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float qw_silu(float x) { return x / (1.0f + expf(-x)); }

// Sum over the block; `scratch` holds blockDim.x floats.
__device__ __forceinline__ float qw_block_sum(float v, float *scratch) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float total = 0.f;
    for (uint32_t w = 0; w < warps; ++w) total += scratch[w];
    return total;
}

// ------------------------------------------------------------ decode GEMM

// y[m][n] = x[m][k] . w[n][k]^T for at most 8 rows, bandwidth-oriented:
// one warp per output column n reads its weight row once in 16-byte pieces
// (lane l takes pieces l, l + 32, ...), multiplies it with all m input rows
// (served from L1), and reduces across the warp. A row's result does not
// depend on m. Requires k % 8 == 0 and 16-byte aligned rows.
template <int M>
__device__ __forceinline__ void qw_gemv(const bf16 *x, const bf16 *w, void *y, uint32_t n, uint32_t k, uint32_t out_f32) {
    const uint32_t lane = threadIdx.x & 31;
    const uint64_t col = (uint64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (col >= n) return;
    // Weights first (independent of the previous kernel), then the inputs.
    pdl_prefetch_warp(w + col * k, (uint64_t)k * 2, lane);
    PDL_WAIT();
    const uint4 *wr = (const uint4 *)(w + col * k);
    const uint32_t pieces = k / 8;
    float acc[M];
#pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = 0.f;
#pragma unroll 4
    for (uint32_t i = lane; i < pieces; i += 32) {
        const uint4 wv = __ldcs(wr + i);
        const __nv_bfloat162 *wp = (const __nv_bfloat162 *)&wv;
        float wf[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 f = __bfloat1622float2(wp[e]);
            wf[2 * e] = f.x;
            wf[2 * e + 1] = f.y;
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const uint4 xv = __ldg((const uint4 *)(x + (uint64_t)r * k) + i);
            const __nv_bfloat162 *xp = (const __nv_bfloat162 *)&xv;
            float a = acc[r];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __bfloat1622float2(xp[e]);
                a = fmaf(wf[2 * e], f.x, a);
                a = fmaf(wf[2 * e + 1], f.y, a);
            }
            acc[r] = a;
        }
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
        float v = acc[r];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) {
            if (out_f32) ((float *)y)[(uint64_t)r * n + col] = v;
            else ((bf16 *)y)[(uint64_t)r * n + col] = __float2bfloat16(v);
        }
    }
}

#define QW_GEMV(M) \
    KERNEL qwen_gemv##M(const bf16 *x, const bf16 *w, void *y, uint32_t n, uint32_t k, uint32_t out_f32) { PDL_TRIGGER(); qw_gemv<M>(x, w, y, n, k, out_f32); }
QW_GEMV(1)
QW_GEMV(2)
QW_GEMV(3)
QW_GEMV(4)
QW_GEMV(5)
QW_GEMV(6)
QW_GEMV(7)
QW_GEMV(8)

// ------------------------------------------------------------ FP8 weights

#include <cuda_fp8.h>

// Quantizes a bf16 weight matrix [n][k] to E4M3 with one fp32 scale per 128
// consecutive k of a row: s = amax / 448, q = e4m3(w / s). Grid n rows;
// one thread per 128-block.
KERNEL qwen_quant_fp8(const bf16 *w, uint8_t *q, float *scales, uint32_t k) { PDL_ENTRY();
    const uint64_t row = blockIdx.x;
    const uint32_t blocks = k / 128;
    for (uint32_t b = threadIdx.x; b < blocks; b += blockDim.x) {
        const bf16 *src = w + row * k + (uint64_t)b * 128;
        float amax = 0.f;
        for (int i = 0; i < 128; ++i) amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
        const float s = amax > 0.f ? amax / 448.0f : 1.0f;
        scales[row * blocks + b] = s;
        const float inv = 1.0f / s;
        uint8_t *dst = q + row * k + (uint64_t)b * 128;
        for (int i = 0; i < 128; i += 2) {
            const float2 v = make_float2(__bfloat162float(src[i]) * inv, __bfloat162float(src[i + 1]) * inv);
            const __nv_fp8x2_storage_t p = __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3);
            dst[i] = (uint8_t)(p & 0xff);
            dst[i + 1] = (uint8_t)(p >> 8);
        }
    }
}

// The decode GEMM with E4M3 weights: lane l of the warp for column n reads
// 16 weights (one 16-byte piece) at a time and scales them by the block scale.
template <int M>
__device__ __forceinline__ void qw_gemv_fp8(const bf16 *x, const uint8_t *q, const float *scales, void *y, uint32_t n, uint32_t k, uint32_t out_f32) {
    const uint32_t lane = threadIdx.x & 31;
    const uint64_t col = (uint64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (col >= n) return;
    pdl_prefetch_warp(q + col * k, k, lane);
    pdl_prefetch_warp(scales + col * (k / 128), k / 128 * 4, lane);
    PDL_WAIT();
    const uint4 *wr = (const uint4 *)(q + col * k);
    const float *sr = scales + col * (k / 128);
    const uint32_t pieces = k / 16;
    float acc[M];
#pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = 0.f;
#pragma unroll 4
    for (uint32_t i = lane; i < pieces; i += 32) {
        const uint4 wv = __ldcs(wr + i);
        const float s = __ldg(sr + i / 8);
        const __nv_fp8x2_storage_t *wp = (const __nv_fp8x2_storage_t *)&wv;
        float wf[16];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(wp[e], __NV_E4M3);
            const float2 f = __half22float2(*(const __half2 *)&h);
            wf[2 * e] = f.x * s;
            wf[2 * e + 1] = f.y * s;
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const uint4 *xr = (const uint4 *)(x + (uint64_t)r * k) + 2 * i;
            float a = acc[r];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4 xv = __ldg(xr + h);
                const __nv_bfloat162 *xp = (const __nv_bfloat162 *)&xv;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 f = __bfloat1622float2(xp[e]);
                    a = fmaf(wf[8 * h + 2 * e], f.x, a);
                    a = fmaf(wf[8 * h + 2 * e + 1], f.y, a);
                }
            }
            acc[r] = a;
        }
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
        float v = acc[r];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) {
            if (out_f32) ((float *)y)[(uint64_t)r * n + col] = v;
            else ((bf16 *)y)[(uint64_t)r * n + col] = __float2bfloat16(v);
        }
    }
}

#define QW_GEMV_FP8(M)                                                                                              \
    KERNEL qwen_gemv_fp8_##M(const bf16 *x, const uint8_t *q, const float *scales, void *y, uint32_t n, uint32_t k, \
                             uint32_t out_f32) { PDL_TRIGGER();                                                                    \
        qw_gemv_fp8<M>(x, q, scales, y, n, k, out_f32);                                                             \
    }
QW_GEMV_FP8(1)
QW_GEMV_FP8(2)
QW_GEMV_FP8(3)
QW_GEMV_FP8(4)
QW_GEMV_FP8(5)
QW_GEMV_FP8(6)
QW_GEMV_FP8(7)
QW_GEMV_FP8(8)

#define QW_TILE 16
// State columns per block of gdn_rule_tiled.
#define QW_RCOLS 32
#define QW_PARTS 8
#define QW_PER (QW_HD / QW_PARTS)

#define QWA_QT 64
#define QWA_KT 32
#define QWA_QS (QW_HEAD_DIM + 8)
#define QWA_VS (QWA_KT + 8)
#define QWA_SMEM ((QWA_QT * QWA_QS + QWA_KT * QWA_QS + QW_HEAD_DIM * QWA_VS) * 2)

// attn_prefill2: 128 query rows per block (8 warps), K and V tiles of 32 keys
// in their natural row layout.
#define QWA2_QT 128
#define QWA2_SMEM (2 * QWA_KT * QWA_QS * 2)

__device__ __forceinline__ void qwa_cp16(void *dst, const void *src, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    const int n = valid ? 16 : 0;  // zero-fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(n));
}

__device__ __forceinline__ void qwa_ldsm_x4_trans(uint32_t r[4], const void *p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

// MMA and operand packing for bf16 and f16 operands (first argument selects).
__device__ __forceinline__ void qwa_mma(bf16, float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void qwa_mma(__half, float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t qwa_pack(bf16, float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(const uint32_t *)&v;
}
__device__ __forceinline__ uint32_t qwa_pack(__half, float lo, float hi) {
    const __half2 v = __floats2half2_rn(lo, hi);
    return *(const uint32_t *)&v;
}

// ------------------------------------------------------------ per-model kernels

// Qwen3.5-9B: grouped value heads (value head h reads key head h / 2).
#define QWNS qwen9b
#define QWK(name) qwen_##name
#define QW_ACT bf16
#define QW_KV bf16
#define QW_NW bf16
#define QW_NW_ADD 1.0f
#define QW_PW bf16
#define QW_GGML 0
#define QW_D 4096
#define QW_HEADS 16
#define QW_KV_HEADS 4
#define QW_CONV 8192
#define QW_KEY_DIM 2048
#define QW_K_HEADS 16
#define QW_V_HEADS 32
#define QW_VHEAD(kh, r) ((kh) * QW_V_PER_K + (r))
#include "qwen_dims.cuh"
#undef QWNS
#undef QWK
#undef QW_ACT
#undef QW_KV
#undef QW_NW
#undef QW_NW_ADD
#undef QW_PW
#undef QW_GGML
#undef QW_D
#undef QW_HEADS
#undef QW_KV_HEADS
#undef QW_CONV
#undef QW_KEY_DIM
#undef QW_K_HEADS
#undef QW_V_HEADS
#undef QW_VHEAD

// Bonsai 2 27B (GGUF qwen35): value heads tiled (value head h reads key head h % 16).
#define QWNS bonsai27b
#define QWK(name) b27_##name
#define QW_ACT float
#define QW_KV __half
#define QW_NW float
#define QW_NW_ADD 0.0f
#define QW_PW float
#define QW_GGML 1
#define QW_D 5120
#define QW_HEADS 24
#define QW_KV_HEADS 4
#define QW_CONV 10240
#define QW_KEY_DIM 2048
#define QW_K_HEADS 16
#define QW_V_HEADS 48
#define QW_VHEAD(kh, r) ((kh) + (r) * QW_K_HEADS)
#include "qwen_dims.cuh"
#undef QWNS
#undef QWK
#undef QW_ACT
#undef QW_KV
#undef QW_NW
#undef QW_NW_ADD
#undef QW_PW
#undef QW_GGML
#undef QW_D
#undef QW_HEADS
#undef QW_KV_HEADS
#undef QW_CONV
#undef QW_KEY_DIM
#undef QW_K_HEADS
#undef QW_V_HEADS
#undef QW_VHEAD
