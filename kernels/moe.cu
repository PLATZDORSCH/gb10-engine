// Mixture-of-experts feed-forward path.
//
// Per token: router logits -> top-8 experts and routing weights; the input row
// is quantized once (NVFP4 or MXFP8) and multiplied with the gate/up weights
// of its 8 experts; a softcapped SwiGLU scaled by the routing weight is
// re-quantized and multiplied with the down weights; the 8 results are summed.
//
// Rows of the intermediate buffers are indexed by pair = token * 8 + slot,
// slots in descending order of the selection key.
//
// Two tiers:
//   plain  scalar code throughout: one thread per output element of the
//          router and of the expert GEMMs, dequantization in scalar code,
//          scalar models of the tensor-core accumulation, software number
//          conversions in the quantizers.
//   fast   tensor-core MMA for the router and the expert GEMMs
//          (moe_fast_gemm_*: weight rows on operand A, read from a load-time
//          repacking in lane order; the rows routed to one expert on operand
//          B) and the hardware conversion instructions in the quantizers.

#include <limits.h>

#define MOE_H 2304       // hidden size
#define MOE_I 1152       // expert intermediate size
#define MOE_E 128        // experts
#define MOE_TOPK 8       // experts per token
#define MOE_TILES 144    // 16-row tiles of a 2304-row weight
#define MOE_FLT_MAX 3.4028234663852886e38f
#define MOE_PLAN_HEADER 8

// ------------------------------------------------------------------ scalars

__device__ __forceinline__ float moe_bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

// fp32 -> bf16, round to nearest even.
__device__ __forceinline__ uint16_t moe_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);  // NaN stays NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// E4M3 (sign in bit 7) -> fp32.
__device__ __forceinline__ float moe_e4m3_to_f32(uint8_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    const float mag = e == 0 ? (float)m * 0.001953125f : (float)(8u + m) * __uint_as_float((e + 117u) << 23);
    return (b & 0x80u) ? -mag : mag;
}

// fp32 -> E4M3, round to nearest even, saturating at +-448. Software version.
__device__ __forceinline__ uint8_t moe_f32_to_e4m3_soft(float v) {
    const uint32_t u = __float_as_uint(v);
    const uint8_t sign = (uint8_t)((u >> 31) << 7);
    const float a = fabsf(v);
    if (a >= 448.0f) return sign | 0x7e;
    // Below 2^-6 the grid is uniform with step 2^-9; 8 steps are the first normal.
    if (a < 0.015625f) return sign | (uint8_t)(int)rintf(a * 512.0f);
    const uint32_t e = ((u >> 23) & 0xffu) - 127u + 7u;
    const uint32_t mant = u & 0x7fffffu;
    uint32_t code = (e << 3) | (mant >> 20);
    const uint32_t rem = mant & 0xfffffu;
    code += (rem > 0x80000u) || (rem == 0x80000u && (code & 1u));
    return sign | (uint8_t)(code > 0x7eu ? 0x7eu : code);
}

// The same conversion as one instruction.
__device__ __forceinline__ uint8_t moe_f32_to_e4m3_hw(float v) {
    uint32_t r;
    asm("{ .reg .b16 q; cvt.rn.satfinite.e4m3x2.f32 q, %1, %1; cvt.u32.u16 %0, q; }" : "=r"(r) : "f"(v));
    return (uint8_t)r;
}

template <bool HW>
__device__ __forceinline__ uint8_t moe_f32_to_e4m3(float v) {
    return HW ? moe_f32_to_e4m3_hw(v) : moe_f32_to_e4m3_soft(v);
}

// Twice the value of an E2M1 code (sign in bit 3): magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6.
__device__ __forceinline__ int moe_e2m1_times2(uint32_t code) {
    const int mag = (int)((0xC8643210u >> (4u * (code & 7u))) & 15u);
    return (code & 8u) ? -mag : mag;
}

// fp32 -> E2M1 code, round to nearest even with saturation. Software version.
__device__ __forceinline__ uint32_t moe_f32_to_e2m1_soft(float x) {
    const float a = fabsf(x);
    const uint32_t code = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.0f ? 6 : 7;
    return code | ((__float_as_uint(x) >> 31) << 3);
}

// Converts (lo, hi) to one E2M1x2 byte (lo in the low nibble) and returns the
// two rounded values.
template <bool HW>
__device__ __forceinline__ uint32_t moe_e2m1_pair(float lo, float hi, float *rlo, float *rhi) {
    if (HW) {
        uint32_t byte;
        asm("{ .reg .b8 q; .reg .b32 h; .reg .b16 l, u; "
            "cvt.rn.satfinite.e2m1x2.f32 q, %4, %3; cvt.u32.u8 %0, q; "
            "cvt.rn.f16x2.e2m1x2 h, q; mov.b32 {l, u}, h; "
            "cvt.f32.f16 %1, l; cvt.f32.f16 %2, u; }"
            : "=r"(byte), "=f"(*rlo), "=f"(*rhi)
            : "f"(lo), "f"(hi));
        return byte;
    }
    const uint32_t cl = moe_f32_to_e2m1_soft(lo), ch = moe_f32_to_e2m1_soft(hi);
    *rlo = 0.5f * (float)moe_e2m1_times2(cl);
    *rhi = 0.5f * (float)moe_e2m1_times2(ch);
    // The sign of zero is kept in the code but not in the value's magnitude.
    if (cl == 8u) *rlo = -0.0f;
    if (ch == 8u) *rhi = -0.0f;
    return cl | (ch << 4);
}

__device__ __forceinline__ float moe_tanh_approx(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// 1 / (1 + 2^(-x * log2(e))) with the approximate exponential and reciprocal.
__device__ __forceinline__ float moe_sigmoid_approx(float x) {
    float y;
    asm("{ .reg .f32 t; mul.rn.f32 t, %1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
        "add.rn.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 %0, t; }"
        : "=f"(y)
        : "f"(x));
    return y;
}

// softcap4(gate) * sigmoid(gate) * softcap25(up) * gamma, rounded to bf16;
// softcap_c(x) = c * tanh(x / c).
__device__ __forceinline__ float moe_situ(uint16_t gate_bits, uint16_t up_bits, float gamma) {
    const float gate = moe_bf16_to_f32(gate_bits), up = moe_bf16_to_f32(up_bits);
    const float sigmoid = moe_sigmoid_approx(gate);
    const float g = 4.0f * moe_tanh_approx(gate * 0.25f);
    const float u = 25.0f * moe_tanh_approx(up / 25.0f);
    return moe_bf16_to_f32(moe_f32_to_bf16(((g * sigmoid) * u) * gamma));
}

// Maximum of `m` over all threads of the block (full warps only).
__device__ __forceinline__ float moe_block_max(float m, float *warp_max) {
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = m;
    __syncthreads();
    float r = warp_max[0];
    for (uint32_t w = 1; w < (blockDim.x >> 5); ++w) r = fmaxf(r, warp_max[w]);
    return r;
}

// ------------------------------------------------------------------- router

__device__ __forceinline__ void moe_mma_bf16(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Router projection x[t][2304] . w[128][2304] as one fp32 partial sum per
// 1024-wide K group: partials[g][t][128]. Tokens on operand A, experts on
// operand B, accumulation on the tensor cores in K order within the group.
// The logit is (partial 0 + partial 1) + partial 2 (moe_select).
// Grid (4 expert groups of 32 x 3 K groups, ceil(t / 16)), 4 warps per block,
// each warp 16 tokens x 8 experts.
KERNEL moe_router(const uint16_t *x, const uint16_t *w, float *partials, uint32_t t) { PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t group = blockIdx.x >> 2;
    const uint32_t e0 = (blockIdx.x & 3) * 32 + warp * 8;
    const uint32_t r_lo = blockIdx.y * 16 + (lane >> 2), r_hi = r_lo + 8;
    const uint32_t kk = (lane & 3) * 2;
    // Rows past the batch read row 0; their results are not stored.
    const uint32_t *x_lo = (const uint32_t *)(x + (uint64_t)(r_lo < t ? r_lo : 0) * MOE_H + kk);
    const uint32_t *x_hi = (const uint32_t *)(x + (uint64_t)(r_hi < t ? r_hi : 0) * MOE_H + kk);
    const uint32_t *wp = (const uint32_t *)(w + (uint64_t)(e0 + (lane >> 2)) * MOE_H + kk);
    const uint32_t first = group * 64, last = first + 64 < MOE_H / 16 ? first + 64 : MOE_H / 16;
    float acc[4] = {0, 0, 0, 0};
    // Four 16-K steps per iteration: all loads are issued before the MMAs.
    for (uint32_t c = first; c < last; c += 4) {
        uint32_t a[4][4], b[4][2];
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t o = (c + j) * 8;
            a[j][0] = x_lo[o], a[j][1] = x_hi[o], a[j][2] = x_lo[o + 4], a[j][3] = x_hi[o + 4];
            b[j][0] = wp[o], b[j][1] = wp[o + 4];
        }
        for (uint32_t j = 0; j < 4; ++j) moe_mma_bf16(acc, a[j], b[j]);
    }
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t row = blockIdx.y * 16 + (lane >> 2) + 8 * (i >> 1);
        if (row < t) partials[((uint64_t)group * t + row) * MOE_E + e0 + 2 * (lane & 3) + (i & 1)] = acc[i];
    }
}

// Scalar model of one accumulator element of the bf16 MMA (m16n8k16, fp32
// accumulate), fitted to the tensor cores of this chip and checked bit for
// bit against them by `moe-test`: the accumulator and the 16 exact products
// are aligned to the largest exponent among them, where a product counts
// with the sum of its factors' exponents (its mantissa may reach 4); each
// term is truncated toward zero 2 bits below the fp32 precision at that
// exponent; the truncated terms are added exactly and the sum is truncated
// toward zero to fp32. The order of the 16 products does not matter.
__device__ __forceinline__ float moe_mma_bf16_model(float acc, const float a[16], const float b[16]) {
    const int none = INT_MIN;
    int top = none, e;
    if (acc != 0.0f) {
        frexpf(acc, &e);  // acc = f * 2^e with f in [0.5, 1)
        top = e - 1;
    }
    for (int i = 0; i < 16; ++i) {
        if (a[i] == 0.0f || b[i] == 0.0f) continue;
        int ea, eb;
        frexpf(a[i], &ea);
        frexpf(b[i], &eb);
        if (ea + eb - 2 > top) top = ea + eb - 2;
    }
    if (top == none) return acc;
    const double quantum = ldexp(1.0, top - 25);
    double sum = trunc((double)acc / quantum);
    for (int i = 0; i < 16; ++i) sum += trunc((double)a[i] * (double)b[i] / quantum);
    const double exact = sum * quantum;
    float r = (float)exact;
    if (fabs((double)r) > fabs(exact)) r = nextafterf(r, 0.0f);
    return r;
}

// The same partials in scalar arithmetic: moe_router's MMA steps (16 K each,
// in K order within a 1024-wide K group) through the scalar model.
// One thread per (token, expert): grid (1, t), 128 threads.
KERNEL moe_router_plain(const uint16_t *x, const uint16_t *w, float *partials, uint32_t t) { PDL_ENTRY();
    const uint16_t *xr = x + (uint64_t)blockIdx.y * MOE_H, *wr = w + (uint64_t)threadIdx.x * MOE_H;
    for (uint32_t group = 0; group * 1024 < MOE_H; ++group) {
        float partial = 0.0f;
        for (uint32_t k = group * 1024; k < (group + 1) * 1024 && k < MOE_H; k += 16) {
            float a[16], b[16];
            for (uint32_t i = 0; i < 16; ++i) a[i] = moe_bf16_to_f32(xr[k + i]), b[i] = moe_bf16_to_f32(wr[k + i]);
            partial = moe_mma_bf16_model(partial, a, b);
        }
        partials[((uint64_t)group * t + blockIdx.y) * MOE_E + threadIdx.x] = partial;
    }
}

// Top-8 experts and routing weights of one token per block; thread e handles
// expert e (128 threads).
//   logit: the router's K-group partials added in order
//   selection key: sigmoid(logit) + bias, ties to the lower expert index
//   slot: rank of the key, largest first
//   routing weight: route_scale * softmax over the selected experts'
//                   log-sigmoid(logit)  (the bias takes no part)
KERNEL moe_select(const float *partials, const float *bias, float *logits, int32_t *ids, float *gammas, uint32_t t, float route_scale) { PDL_ENTRY();
    __shared__ uint64_t keys[MOE_E];
    __shared__ float log_prob[MOE_TOPK];
    const uint32_t token = blockIdx.x, e = threadIdx.x;
    const uint64_t at = (uint64_t)token * MOE_E + e, plane = (uint64_t)t * MOE_E;
    const float l = (partials[at] + partials[plane + at]) + partials[2 * plane + at];
    logits[at] = l;
    const float selection = 1.0f / (1.0f + expf(-l)) + bias[e];
    // Keys order like the selection value (high bits), then by reversed index.
    uint32_t bits = __float_as_uint(selection);
    bits ^= (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    const uint64_t key = ((uint64_t)bits << 16) | (uint64_t)(MOE_E - e);
    keys[e] = key;
    __syncthreads();
    uint32_t rank = 0;
    for (uint32_t i = 0; i < MOE_E; ++i) rank += keys[i] > key;
    if (rank < MOE_TOPK) {
        ids[token * MOE_TOPK + rank] = (int32_t)e;
        log_prob[rank] = fminf(l, 0.0f) - log1pf(expf(-fabsf(l)));
    }
    __syncthreads();
    if (rank >= MOE_TOPK) return;
    float max_log_prob = log_prob[0];
    for (uint32_t k = 1; k < MOE_TOPK; ++k) max_log_prob = fmaxf(max_log_prob, log_prob[k]);
    float s[MOE_TOPK];
    for (uint32_t k = 0; k < MOE_TOPK; ++k) s[k] = expf(log_prob[k] - max_log_prob);
    const float total = ((s[0] + s[2]) + (s[1] + s[3])) + ((s[4] + s[6]) + (s[5] + s[7]));
    const float logsumexp = max_log_prob + logf(total);
    gammas[token * MOE_TOPK + rank] = expf(log_prob[rank] - logsumexp) * route_scale;
}

// Groups the pairs by expert for the fast GEMMs. An item is one expert with
// at most cap = 1 << cap_shift of its pairs; an expert with more pairs gets
// several items.
//   plan[0]                      number of items
//   plan[8 + i]                  expert of item i
//   plan[8 + max_items + i]      first position of item i in `order`
//   plan[8 + 2 * max_items + i]  pairs of item i
//   plan[8 + 3 * max_items + j]  order: pairs sorted by (expert, pair)
// One block of 1024 threads. Counting uses shared atomics; the stable order
// is built per tile of 1024 pairs (rank within the warp by __match_any_sync,
// prefix over the warps per expert), the same result as a sequential scan.
KERNEL moe_plan(const int32_t *ids, uint32_t n_pairs, uint32_t cap_shift, uint32_t max_items, uint32_t *plan) { PDL_ENTRY();
    __shared__ uint32_t count[MOE_E], start[MOE_E], placed[MOE_E];
    __shared__ uint32_t wcount[32][MOE_E];
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cap = 1u << cap_shift;
    if (tid < MOE_E) count[tid] = 0;
    __syncthreads();
    for (uint32_t p = tid; p < n_pairs; p += blockDim.x) atomicAdd(&count[ids[p]], 1u);
    __syncthreads();
    uint32_t *item_expert = plan + MOE_PLAN_HEADER, *item_start = item_expert + max_items, *item_count = item_start + max_items;
    uint32_t *order = item_count + max_items;
    if (tid < MOE_E) {
        const uint32_t e = tid, c = count[e];
        uint32_t st = 0, first_item = 0;
        for (uint32_t i = 0; i < e; ++i) {
            st += count[i];
            first_item += (count[i] + cap - 1) >> cap_shift;
        }
        start[e] = st;
        placed[e] = 0;
        if (e == MOE_E - 1) plan[0] = first_item + ((c + cap - 1) >> cap_shift);
        for (uint32_t j = 0; j * cap < c; ++j) {
            item_expert[first_item + j] = e;
            item_start[first_item + j] = st + j * cap;
            item_count[first_item + j] = c - j * cap < cap ? c - j * cap : cap;
        }
    }
    for (uint32_t base = 0; base < n_pairs; base += blockDim.x) {
        for (uint32_t i = tid; i < 32 * MOE_E; i += blockDim.x) (&wcount[0][0])[i] = 0;
        __syncthreads();
        const uint32_t p = base + tid;
        const bool valid = p < n_pairs;
        const uint32_t e = valid ? (uint32_t)ids[p] : 0xffffffffu;
        const uint32_t same = __match_any_sync(0xffffffffu, e);
        const uint32_t rank = __popc(same & ((1u << lane) - 1));
        if (valid && rank == 0) wcount[warp][e] = __popc(same);
        __syncthreads();
        if (tid < MOE_E) {
            uint32_t run = 0;
            for (uint32_t w = 0; w < 32; ++w) {
                const uint32_t v = wcount[w][tid];
                wcount[w][tid] = run;
                run += v;
            }
            count[tid] = run;  // pairs of this expert in the tile
        }
        __syncthreads();
        if (valid) order[start[e] + placed[e] + wcount[warp][e] + rank] = p;
        __syncthreads();
        if (tid < MOE_E) placed[tid] += count[tid];
        __syncthreads();
    }
}

// --------------------------------------------------------------- quantizers

// Which reconstruction-error terms are computed with a fused multiply-subtract:
// bit 0 the low element of a pair, bit 1 the high element, bits 0-1 for the
// 6-based candidate and bits 2-3 for the 4-based one. One mask for the input
// quantizer and one for the activation quantizer.
#ifndef MOE_FUSE_INPUT
#define MOE_FUSE_INPUT 15
#endif
#ifndef MOE_FUSE_ACT
#define MOE_FUSE_ACT 15
#endif

// One candidate of an NVFP4 block: values scaled by `inverse`, rounded to
// E2M1; returns the packed block and the summed absolute reconstruction
// error (pairwise summation).
template <bool HW>
__device__ __forceinline__ uint64_t moe_nvfp4_candidate(const float x[16], float inverse, float scale, float outer, int fused, float *error) {
    uint64_t packed = 0;
    float err[8];
    for (int k = 0; k < 8; ++k) {
        float lo, hi;
        const uint32_t byte = moe_e2m1_pair<HW>(x[2 * k] * inverse, x[2 * k + 1] * inverse, &lo, &hi);
        packed |= (uint64_t)byte << (8 * k);
        // The deployed reference kernels are assembled by ptxas 13.0, which
        // fuses multiply-subtracts into FMAs here even though fusion is
        // disabled; exact ties between the two candidates depend on it.
        const float el = (fused & 1) ? fmaf(lo * scale, outer, -x[2 * k]) : (lo * scale) * outer - x[2 * k];
        const float eh = (fused & 2) ? fmaf(hi * scale, outer, -x[2 * k + 1]) : (hi * scale) * outer - x[2 * k + 1];
        err[k] = fabsf(el) + fabsf(eh);
    }
    *error = ((err[0] + err[1]) + (err[2] + err[3])) + ((err[4] + err[5]) + (err[6] + err[7]));
    return packed;
}

// NVFP4 "fouroversix_mae" quantization of one 16-element block of a row with
// maximum magnitude `amax`: the block scale is derived once from mapping the
// block maximum to 6 and once to 4; the candidate with the smaller error wins
// (6 on a tie).
template <bool HW>
__device__ __forceinline__ uint64_t moe_nvfp4_block(const float x[16], float amax, int fuse, uint8_t *scale_code) {
    const float encoder = fminf(1536.0f / amax, MOE_FLT_MAX);
    const float decoder = 1.0f / encoder;
    const float outer = amax * (float)(1.0 / 1536.0);
    float block_max = 0.0f;
    for (int i = 0; i < 16; ++i) block_max = fmaxf(block_max, fabsf(x[i]));
    const uint8_t code6 = moe_f32_to_e4m3<HW>(fminf(block_max * (encoder * (float)(1.0 / 6.0)), 448.0f));
    const uint8_t code4 = moe_f32_to_e4m3<HW>(fminf(block_max * (encoder * 0.25f), 448.0f));
    const float scale6 = moe_e4m3_to_f32(code6), scale4 = moe_e4m3_to_f32(code4);
    const float inverse6 = fminf(1.0f / (scale6 * decoder), MOE_FLT_MAX);
    const float inverse4 = fminf(1.0f / (scale4 * decoder), MOE_FLT_MAX);
    float error6, error4;
    const uint64_t packed6 = moe_nvfp4_candidate<HW>(x, inverse6, scale6, outer, fuse & 3, &error6);
    const uint64_t packed4 = moe_nvfp4_candidate<HW>(x, inverse4, scale4, outer, (fuse >> 2) & 3, &error4);
    const bool choose4 = error4 < error6;
    *scale_code = choose4 ? code4 : code6;
    return choose4 ? packed4 : packed6;
}

// MXFP8 quantization of one 32-element block: power-of-two scale 2^(exp-127),
// the smallest that brings the block maximum to at most 448; values in E4M3.
// Also returns the dequantized values as bf16.
template <bool HW>
__device__ __forceinline__ uint8_t moe_mxfp8_block(const float x[32], uint8_t values[32], uint16_t dequantized[32]) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
    const float raw = amax * (float)(1.0 / 448.0);
    const float min_scale = __uint_as_float(0x00400000u);  // 2^-127
    uint32_t exponent = ((__float_as_uint(raw) + 0x007fffffu) & 0x7f800000u) >> 23;
    exponent = raw <= min_scale ? 0u : (exponent < 254u ? exponent : 254u);
    const float scale = fmaxf(__uint_as_float(exponent << 23), min_scale);
    const float inverse = exponent == 0 ? 1.7014118346046923e38f : 1.0f / scale;
    for (int i = 0; i < 32; ++i) {
        const float v = fminf(fmaxf(x[i] * inverse, -448.0f), 448.0f);
        values[i] = moe_f32_to_e4m3<HW>(v);
        dequantized[i] = moe_f32_to_bf16(moe_e4m3_to_f32(values[i]) * scale);
    }
    return (uint8_t)exponent;
}

__device__ __forceinline__ void moe_store8(uint8_t *dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) dst[i] = (uint8_t)(v >> (8 * i));
}

// Quantizes input rows to NVFP4. Grid = tokens, 160 threads, one 16-element
// block per thread. values [t][1152], scales [t][144], amax [t].
template <bool HW>
__device__ __forceinline__ void moe_quant_x_nvfp4(const uint16_t *x, uint8_t *values, uint8_t *scales, float *amax_out) {
    __shared__ float warp_max[8];
    const uint32_t b = threadIdx.x;
    const uint64_t row = blockIdx.x;
    float v[16], m = 0.0f;
    if (b < MOE_H / 16) {
        for (int i = 0; i < 16; ++i) {
            v[i] = moe_bf16_to_f32(x[row * MOE_H + b * 16 + i]);
            m = fmaxf(m, fabsf(v[i]));
        }
    }
    const float amax = moe_block_max(m, warp_max);
    if (b == 0) amax_out[row] = amax;
    if (b >= MOE_H / 16) return;
    uint8_t code;
    const uint64_t packed = moe_nvfp4_block<HW>(v, amax, MOE_FUSE_INPUT, &code);
    moe_store8(values + row * (MOE_H / 2) + b * 8, packed);
    scales[row * (MOE_H / 16) + b] = code;
}
KERNEL moe_quant_x_nvfp4_plain(const uint16_t *x, uint8_t *values, uint8_t *scales, float *amax) { PDL_ENTRY();
    moe_quant_x_nvfp4<false>(x, values, scales, amax);
}
KERNEL moe_quant_x_nvfp4_fast(const uint16_t *x, uint8_t *values, uint8_t *scales, float *amax) { PDL_ENTRY();
    moe_quant_x_nvfp4<true>(x, values, scales, amax);
}

// Quantizes input rows to MXFP8. Grid = tokens, 96 threads, one 32-element
// block per thread. values [t][2304], scales [t][72], dequantized bf16 [t][2304].
template <bool HW>
__device__ __forceinline__ void moe_quant_x_mxfp8(const uint16_t *x, uint8_t *values, uint8_t *scales, uint16_t *dequantized) {
    const uint32_t b = threadIdx.x;
    const uint64_t row = blockIdx.x;
    if (b >= MOE_H / 32) return;
    float v[32];
    uint8_t q[32];
    uint16_t d[32];
    for (int i = 0; i < 32; ++i) v[i] = moe_bf16_to_f32(x[row * MOE_H + b * 32 + i]);
    scales[row * (MOE_H / 32) + b] = moe_mxfp8_block<HW>(v, q, d);
    for (int i = 0; i < 32; ++i) {
        values[row * MOE_H + b * 32 + i] = q[i];
        dequantized[row * MOE_H + b * 32 + i] = d[i];
    }
}
KERNEL moe_quant_x_mxfp8_plain(const uint16_t *x, uint8_t *values, uint8_t *scales, uint16_t *dequantized) { PDL_ENTRY();
    moe_quant_x_mxfp8<false>(x, values, scales, dequantized);
}
KERNEL moe_quant_x_mxfp8_fast(const uint16_t *x, uint8_t *values, uint8_t *scales, uint16_t *dequantized) { PDL_ENTRY();
    moe_quant_x_mxfp8<true>(x, values, scales, dequantized);
}

// Activation of gate/up rows (interleaved gate_j, up_j) fused with NVFP4
// quantization. Grid = pairs, 96 threads, one 16-element block per thread.
// values [pairs][576], scales [pairs][72], amax [pairs].
template <bool HW>
__device__ __forceinline__ void moe_act_nvfp4(const uint16_t *gate_up, const float *gammas, uint8_t *values, uint8_t *scales, float *amax_out) {
    __shared__ float warp_max[8];
    const uint32_t b = threadIdx.x;
    const uint64_t row = blockIdx.x;
    const float gamma = gammas[row];
    float v[16], m = 0.0f;
    if (b < MOE_I / 16) {
        const uint16_t *p = gate_up + row * (2 * MOE_I) + b * 32;
        for (int i = 0; i < 16; ++i) {
            v[i] = moe_situ(p[2 * i], p[2 * i + 1], gamma);
            m = fmaxf(m, fabsf(v[i]));
        }
    }
    const float amax = moe_block_max(m, warp_max);
    if (b == 0) amax_out[row] = amax;
    if (b >= MOE_I / 16) return;
    uint8_t code;
    const uint64_t packed = moe_nvfp4_block<HW>(v, amax, MOE_FUSE_ACT, &code);
    moe_store8(values + row * (MOE_I / 2) + b * 8, packed);
    scales[row * (MOE_I / 16) + b] = code;
}
KERNEL moe_act_nvfp4_plain(const uint16_t *gate_up, const float *gammas, uint8_t *values, uint8_t *scales, float *amax) { PDL_ENTRY();
    moe_act_nvfp4<false>(gate_up, gammas, values, scales, amax);
}
KERNEL moe_act_nvfp4_fast(const uint16_t *gate_up, const float *gammas, uint8_t *values, uint8_t *scales, float *amax) { PDL_ENTRY();
    moe_act_nvfp4<true>(gate_up, gammas, values, scales, amax);
}

// Activation fused with MXFP8 quantization. Grid = pairs, 64 threads, one
// 32-element block per thread. values [pairs][1152], scales [pairs][36],
// dequantized bf16 [pairs][1152].
template <bool HW>
__device__ __forceinline__ void moe_act_mxfp8(const uint16_t *gate_up, const float *gammas, uint8_t *values, uint8_t *scales, uint16_t *dequantized) {
    const uint32_t b = threadIdx.x;
    const uint64_t row = blockIdx.x;
    if (b >= MOE_I / 32) return;
    const float gamma = gammas[row];
    const uint16_t *p = gate_up + row * (2 * MOE_I) + b * 64;
    float v[32];
    uint8_t q[32];
    uint16_t d[32];
    for (int i = 0; i < 32; ++i) v[i] = moe_situ(p[2 * i], p[2 * i + 1], gamma);
    scales[row * (MOE_I / 32) + b] = moe_mxfp8_block<HW>(v, q, d);
    for (int i = 0; i < 32; ++i) {
        values[row * MOE_I + b * 32 + i] = q[i];
        dequantized[row * MOE_I + b * 32 + i] = d[i];
    }
}
KERNEL moe_act_mxfp8_plain(const uint16_t *gate_up, const float *gammas, uint8_t *values, uint8_t *scales, uint16_t *dequantized) { PDL_ENTRY();
    moe_act_mxfp8<false>(gate_up, gammas, values, scales, dequantized);
}
KERNEL moe_act_mxfp8_fast(const uint16_t *gate_up, const float *gammas, uint8_t *values, uint8_t *scales, uint16_t *dequantized) { PDL_ENTRY();
    moe_act_mxfp8<true>(gate_up, gammas, values, scales, dequantized);
}

// out[token] = bf16(sum over the 8 slots, in slot order, in fp32).
// Grid (9, t), 256 threads: one thread per element.
KERNEL moe_combine(const uint16_t *down, uint16_t *out) { PDL_ENTRY();
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t token = blockIdx.y;
    float acc = 0.0f;
    for (uint32_t slot = 0; slot < MOE_TOPK; ++slot) acc += moe_bf16_to_f32(down[(token * MOE_TOPK + slot) * MOE_H + col]);
    out[token * MOE_H + col] = moe_f32_to_bf16(acc);
}

// --------------------------------------------------------- plain expert GEMMs

// out[pair][n] = bf16(row_scale * sum_k q[row][k] * w[expert][n][k]) for
// NVFP4 operands in the checkpoint layout, row = pair >> in_shift (3: the
// token's shared input row; 0: the pair's own row),
// row_scale = (q_amax[row] * w_amax[expert]) * rcp_den.
// The sum advances 64 K at a time like the FP4 MMA: the four 16-element block
// products of a step are exact and are added to the fp32 accumulator with a
// single rounding to nearest (probing the instruction shows products that
// cancel within a step leaving no trace, unlike in the bf16 MMA).
// Grid (N / 256, pairs), 256 threads: one thread per output element.
KERNEL moe_plain_gemm_nvfp4(const uint8_t *w, const uint8_t *w_scale, const float *w_amax, float rcp_den,
                            const int32_t *ids, const uint8_t *q_values, const uint8_t *q_scales, const float *q_amax,
                            uint16_t *out, uint32_t k_size, uint32_t in_shift) { PDL_ENTRY();
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t pair = blockIdx.y, row = pair >> in_shift;
    const uint64_t expert = (uint64_t)ids[pair];
    const uint8_t *wv = w + (expert * MOE_H + n) * (k_size / 2), *ws = w_scale + (expert * MOE_H + n) * (k_size / 16);
    const uint8_t *av = q_values + row * (k_size / 2), *as = q_scales + row * (k_size / 16);
    float acc = 0.0f;
    for (uint32_t c = 0; c < k_size / 64; ++c) {
        float term[4];
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t blk = c * 4 + j;
            int dot = 0;  // in units of 1/4
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t a = av[blk * 8 + i], b = wv[blk * 8 + i];
                dot += moe_e2m1_times2(a & 15u) * moe_e2m1_times2(b & 15u) + moe_e2m1_times2(a >> 4) * moe_e2m1_times2(b >> 4);
            }
            term[j] = ((float)dot * 0.25f) * (moe_e4m3_to_f32(as[blk] & 0x7f) * moe_e4m3_to_f32(ws[blk] & 0x7f));
        }
        // One MMA step: the accumulator plus the four exact block products,
        // rounded once.
        acc = (float)((double)acc + (((double)term[0] + (double)term[1]) + ((double)term[2] + (double)term[3])));
    }
    const float row_scale = (q_amax[row] * w_amax[expert]) * rcp_den;
    out[pair * MOE_H + n] = moe_f32_to_bf16(acc * row_scale);
}

// The same for MXFP8 operands: both sides are dequantized to bf16 values
// (E4M3 value times 2^(scale - 127)); no row scale. The fp32 accumulator
// advances in the steps of the reference's bf16 MMAs: per 32-K block first
// the 16 K with K % 4 < 2, then the other 16.
KERNEL moe_plain_gemm_mxfp8(const uint8_t *w, const uint8_t *w_scale, const int32_t *ids,
                            const uint8_t *q_values, const uint8_t *q_scales,
                            uint16_t *out, uint32_t k_size, uint32_t in_shift) { PDL_ENTRY();
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t pair = blockIdx.y, row = pair >> in_shift;
    const uint64_t expert = (uint64_t)ids[pair];
    const uint8_t *wv = w + (expert * MOE_H + n) * k_size, *ws = w_scale + (expert * MOE_H + n) * (k_size / 32);
    const uint8_t *av = q_values + row * k_size, *as = q_scales + row * (k_size / 32);
    float acc = 0.0f;
    for (uint32_t blk = 0; blk < k_size / 32; ++blk) {
        const float sa = __uint_as_float(as[blk] == 0 ? 0x00400000u : (uint32_t)as[blk] << 23);
        const float sw = __uint_as_float(ws[blk] == 0 ? 0x00400000u : (uint32_t)ws[blk] << 23);
        for (uint32_t m = 0; m < 2; ++m) {
            float a[16], b[16];
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t k = blk * 32 + (i >> 1) * 4 + m * 2 + (i & 1);
                a[i] = moe_bf16_to_f32(moe_f32_to_bf16(moe_e4m3_to_f32(av[k]) * sa));
                b[i] = moe_bf16_to_f32(moe_f32_to_bf16(moe_e4m3_to_f32(wv[k]) * sw));
            }
            acc = moe_mma_bf16_model(acc, a, b);
        }
    }
    out[pair * MOE_H + n] = moe_f32_to_bf16(acc);
}

// ------------------------------------------------- load-time weight repacking

// NVFP4 weights in the order the FP4 MMA lanes consume them with the weight
// rows on operand A. One record of 576 bytes per (expert, 16-row tile, 64-K
// chunk):
//   bytes [16 * lane, 16 * lane + 16)  the lane's four A registers; register
//       reg holds K (lane & 3) * 8 + (reg >> 1) * 32 + 0..7 of tile row
//       (lane >> 2) + 8 * (reg & 1)
//   bytes [512 + 4 * r, 512 + 4 * r + 4)  the four block scales of tile row r
// Grid (144, 128): block = (tile, expert); threads stride over the words.
KERNEL moe_repack_nvfp4(const uint8_t *w, const uint8_t *w_scale, uint32_t *dst, uint32_t n_chunks) { PDL_ENTRY();
    const uint64_t tile = blockIdx.x, expert = blockIdx.y;
    const uint64_t k_bytes = n_chunks * 32, k_scales = n_chunks * 4;
    uint32_t *out = dst + (expert * MOE_TILES + tile) * n_chunks * 144;
    for (uint32_t i = threadIdx.x; i < n_chunks * 144; i += blockDim.x) {
        const uint32_t chunk = i / 144, word = i % 144;
        const uint8_t *src;
        if (word < 128) {
            const uint32_t lane = word >> 2, reg = word & 3;
            const uint64_t row = tile * 16 + (lane >> 2) + 8 * (reg & 1);
            src = w + (expert * MOE_H + row) * k_bytes + chunk * 32 + (lane & 3) * 4 + (reg >> 1) * 16;
        } else {
            src = w_scale + (expert * MOE_H + tile * 16 + (word - 128)) * k_scales + chunk * 4;
        }
        out[i] = (uint32_t)src[0] | ((uint32_t)src[1] << 8) | ((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 24);
    }
}

// MXFP8 weights in the order the bf16 MMA lanes consume them. One record of
// 528 bytes per (expert, 16-row tile, 32-K block), which feeds two MMAs:
// MMA m of a block takes the 16 K with (K % 4) / 2 == m, the grouping the
// reference kernel's operand layout produces (the fp32 result depends on
// which products share an MMA, not on their order within it).
//   byte 16 * lane + 8 * m + 2 * reg + h  E4M3 value of tile row
//       (lane >> 2) + 8 * (reg & 1) at K (reg >> 1) * 16 + (lane & 3) * 4 + 2 * m + h
//   byte 512 + 2 * r + j  scale exponent of tile row r + 8 * j
// Grid (144, 128); threads stride over the bytes.
KERNEL moe_repack_mxfp8(const uint8_t *w, const uint8_t *w_scale, uint8_t *dst, uint32_t n_blocks) { PDL_ENTRY();
    const uint64_t tile = blockIdx.x, expert = blockIdx.y;
    const uint64_t k_size = n_blocks * 32;
    uint8_t *out = dst + (expert * MOE_TILES + tile) * n_blocks * 528;
    for (uint32_t i = threadIdx.x; i < n_blocks * 528; i += blockDim.x) {
        const uint32_t blk = i / 528, byte = i % 528;
        if (byte < 512) {
            const uint32_t lane = byte >> 4, m = (byte >> 3) & 1, reg = (byte >> 1) & 3, h = byte & 1;
            const uint64_t row = tile * 16 + (lane >> 2) + 8 * (reg & 1);
            out[i] = w[(expert * MOE_H + row) * k_size + blk * 32 + (reg >> 1) * 16 + (lane & 3) * 4 + m * 2 + h];
        } else {
            const uint32_t j = byte - 512;
            out[i] = w_scale[(expert * MOE_H + tile * 16 + (j >> 1) + 8 * (j & 1)) * n_blocks + blk];
        }
    }
}

// ---------------------------------------------------------- fast expert GEMMs

// Item of this block and its pairs; false when the block has nothing to do.
struct moe_item {
    uint32_t expert, count;
    const uint32_t *order;
};
__device__ __forceinline__ bool moe_load_item(const uint32_t *plan, uint32_t max_items, moe_item *item) {
    const uint32_t i = blockIdx.y;
    if (i >= plan[0]) return false;
    item->expert = plan[MOE_PLAN_HEADER + i];
    item->order = plan + MOE_PLAN_HEADER + 3 * max_items + plan[MOE_PLAN_HEADER + max_items + i];
    item->count = plan[MOE_PLAN_HEADER + 2 * max_items + i];
    return true;
}

// NVFP4 expert GEMM on the block-scaled FP4 MMA. D[16 x 8] += A[16 x 64] *
// B[64 x 8] with A = 16 weight rows from the repacked stream and B = up to 8
// of the item's rows (NG column groups of 8 share every A load).
// Grid (144 / tiles per block, items); every warp walks its tiles' streams
// front to back, 576 bytes per step.
template <int NG>
__device__ __forceinline__ void moe_fast_gemm_nvfp4(const uint8_t *packed, const uint32_t *plan, uint32_t max_items,
                                                    const uint8_t *q_values, const uint8_t *q_scales, const float *q_amax,
                                                    const float *w_amax, float rcp_den, uint16_t *out,
                                                    uint32_t n_chunks, uint32_t in_shift) {
    moe_item item;
    if (!moe_load_item(plan, max_items, &item)) return;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const uint32_t tiles_per_block = MOE_TILES / gridDim.x;

    // Operand B: column c of group g is the item's row g * 8 + c. Columns past
    // the item's rows compute on its first row and are not stored.
    const uint8_t *b_values[NG], *b_scales[NG];
    for (int g = 0; g < NG; ++g) {
        const uint32_t col = g * 8 + (lane >> 2);
        const uint64_t row = item.order[col < item.count ? col : 0] >> in_shift;
        b_values[g] = q_values + row * (n_chunks * 32) + (lane & 3) * 4;
        b_scales[g] = q_scales + row * (n_chunks * 4);
    }
    // The lane's accumulators i hold column 2 * (lane & 3) + (i & 1).
    uint16_t *out_row[NG][2];
    float row_scale[NG][2];
    for (int g = 0; g < NG; ++g) {
        for (int j = 0; j < 2; ++j) {
            const uint32_t col = g * 8 + 2 * (lane & 3) + j;
            out_row[g][j] = nullptr;
            row_scale[g][j] = 0.0f;
            if (col < item.count) {
                const uint64_t pair = item.order[col];
                out_row[g][j] = out + pair * MOE_H;
                row_scale[g][j] = (q_amax[pair >> in_shift] * w_amax[item.expert]) * rcp_den;
            }
        }
    }
    // Scale word of tile row r is taken from lane (r % 8) * 4 + r / 8.
    const uint32_t scale_offset = 512 + 4 * ((lane >> 2) + 8 * (lane & 1));

    for (uint32_t tile = blockIdx.x * tiles_per_block + warp; tile < (blockIdx.x + 1) * tiles_per_block; tile += warps) {
        const uint8_t *a = packed + ((uint64_t)item.expert * MOE_TILES + tile) * n_chunks * 576;
        float acc[NG][4];
        for (int g = 0; g < NG; ++g)
            for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;
        for (uint32_t c = 0; c < n_chunks; ++c, a += 576) {
            const uint4 av = *(const uint4 *)(a + lane * 16);
            const uint32_t sfa = *(const uint32_t *)(a + scale_offset);
            const uint32_t ar[4] = {av.x, av.y, av.z, av.w};
            for (int g = 0; g < NG; ++g) {
                const uint32_t br[2] = {*(const uint32_t *)(b_values[g] + c * 32), *(const uint32_t *)(b_values[g] + c * 32 + 16)};
                mma_nvfp4(acc[g], ar, br, sfa, *(const uint32_t *)(b_scales[g] + c * 4));
            }
        }
        for (int g = 0; g < NG; ++g) {
            for (int i = 0; i < 4; ++i) {
                uint16_t *o = out_row[g][i & 1];
                if (o) o[tile * 16 + (lane >> 2) + 8 * (i >> 1)] = moe_f32_to_bf16(acc[g][i] * row_scale[g][i & 1]);
            }
        }
    }
}
// Tiled NVFP4 expert GEMM for prefill items (up to 64 rows): a block of 8
// warps owns 8 weight tiles (128 output rows) of one item; per 64-wide K
// chunk the 8 tiles' repacked weights (8 x 576 bytes) and the item's 64
// activation rows (32 value bytes + 4 scale bytes each, padded to 48) are
// staged in shared memory by cp.async in a MOE_TL_STAGES-deep pipeline, and
// every warp runs its tile against the 8 column groups from there. Each
// output is the same chain of MMAs over the chunks as in moe_fast_gemm_nvfp4,
// so the results are the same bits.
//   grid (144 / 8, items), block 256, plan with cap 64.
#define MOE_TL_STAGES 4
#define MOE_TL_ROWB 48
#define MOE_TL_ABYTES (8 * 576)
#define MOE_TL_STAGE (MOE_TL_ABYTES + 64 * MOE_TL_ROWB)
__device__ __forceinline__ void moe_cp16(uint32_t dst, const void *src, uint32_t bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void moe_cp4(uint32_t dst, const void *src, uint32_t bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(bytes));
}
template <int G>
__device__ __forceinline__ void moe_tiled_nvfp4_impl(const uint8_t *packed, const uint32_t *plan, uint32_t max_items,
                                              const uint8_t *q_values, const uint8_t *q_scales, const float *q_amax,
                                              const float *w_amax, float rcp_den, uint16_t *out, uint32_t n_chunks,
                                              uint32_t in_shift) {
    constexpr uint32_t ROWS = 8 * G, STAGE = MOE_TL_ABYTES + ROWS * MOE_TL_ROWB;
    __shared__ __align__(16) uint8_t sm[MOE_TL_STAGES][STAGE];
    moe_item item;
    if (!moe_load_item(plan, max_items, &item)) return;
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t tile0 = blockIdx.x * 8, tile = tile0 + warp;
    const uint32_t groups = (item.count + 7) / 8;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(&sm[0][0]);
    const uint8_t *a_src = packed + ((uint64_t)item.expert * MOE_TILES + tile0) * n_chunks * 576;
    const uint64_t row_vbytes = n_chunks * 32, row_sbytes = n_chunks * 4;

    // Copy roles: A pieces i < 8 * 36 (tile i / 36, piece i % 36); B parts
    // j < 64 * 3 (row j / 3: two 16-byte value halves and the scale word).
    auto issue = [&](uint32_t c) {
        if (c < n_chunks) {
            const uint32_t st = sbase + (c % MOE_TL_STAGES) * STAGE;
            for (uint32_t i = tid; i < 8 * 36; i += 256) {
                const uint32_t w = i / 36, piece = i % 36;
                moe_cp16(st + w * 576 + piece * 16, a_src + ((uint64_t)w * n_chunks + c) * 576 + piece * 16, 16);
            }
            for (uint32_t i = tid; i < ROWS * 3; i += 256) {
                const uint32_t r = i / 3, part = i % 3;
                const bool ok = r < item.count;
                const uint64_t row = ok ? (item.order[r] >> in_shift) : 0;
                const uint32_t dst = st + MOE_TL_ABYTES + r * MOE_TL_ROWB + part * 16;
                if (part < 2) moe_cp16(dst, q_values + row * row_vbytes + c * 32 + part * 16, ok ? 16 : 0);
                else moe_cp4(dst, q_scales + row * row_sbytes + c * 4, ok ? 4 : 0);
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    for (uint32_t c = 0; c < MOE_TL_STAGES - 1; ++c) issue(c);

    const uint32_t scale_offset = 512 + 4 * ((lane >> 2) + 8 * (lane & 1));
    const uint32_t b_off = MOE_TL_ABYTES + (lane >> 2) * MOE_TL_ROWB + (lane & 3) * 4;
    float acc[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g)
        for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;

    for (uint32_t c = 0; c < n_chunks; ++c) {
        asm volatile("cp.async.wait_group %0;" ::"n"(MOE_TL_STAGES - 2));
        __syncthreads();
        issue(c + MOE_TL_STAGES - 1);
        const uint8_t *st = &sm[c % MOE_TL_STAGES][0];
        const uint4 av = *(const uint4 *)(st + warp * 576 + lane * 16);
        const uint32_t sfa = *(const uint32_t *)(st + warp * 576 + scale_offset);
        const uint32_t ar[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if ((uint32_t)g >= groups) continue;
            const uint8_t *b = st + b_off + g * 8 * MOE_TL_ROWB;
            const uint32_t br[2] = {*(const uint32_t *)b, *(const uint32_t *)(b + 16)};
            const uint32_t sfb = *(const uint32_t *)(st + MOE_TL_ABYTES + (g * 8 + (lane >> 2)) * MOE_TL_ROWB + 32);
            mma_nvfp4(acc[g], ar, br, sfa, sfb);
        }
    }
    asm volatile("cp.async.wait_group 0;");
    // Output rows and scales only now, to keep registers for the accumulators.
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const uint32_t col = g * 8 + 2 * (lane & 3) + jj;
            if (col >= item.count) continue;
            const uint64_t pair = item.order[col];
            uint16_t *o = out + pair * MOE_H + tile * 16 + (lane >> 2);
            const float scale = (q_amax[pair >> in_shift] * w_amax[item.expert]) * rcp_den;
            o[0] = moe_f32_to_bf16(acc[g][jj] * scale);
            o[8] = moe_f32_to_bf16(acc[g][2 + jj] * scale);
        }
    }
}

KERNEL __launch_bounds__(256) moe_tiled_nvfp4_r64(const uint8_t *packed, const uint32_t *plan, uint32_t max_items,
                                              const uint8_t *q_values, const uint8_t *q_scales, const float *q_amax,
                                              const float *w_amax, float rcp_den, uint16_t *out, uint32_t n_chunks,
                                              uint32_t in_shift) { PDL_ENTRY();
    moe_tiled_nvfp4_impl<8>(packed, plan, max_items, q_values, q_scales, q_amax, w_amax, rcp_den, out, n_chunks, in_shift);
}
KERNEL __launch_bounds__(256) moe_tiled_nvfp4_r128(const uint8_t *packed, const uint32_t *plan, uint32_t max_items,
                                              const uint8_t *q_values, const uint8_t *q_scales, const float *q_amax,
                                              const float *w_amax, float rcp_den, uint16_t *out, uint32_t n_chunks,
                                              uint32_t in_shift) { PDL_ENTRY();
    moe_tiled_nvfp4_impl<16>(packed, plan, max_items, q_values, q_scales, q_amax, w_amax, rcp_den, out, n_chunks, in_shift);
}

KERNEL moe_fast_gemm_nvfp4_g1(const uint8_t *packed, const uint32_t *plan, uint32_t max_items, const uint8_t *q_values,
                              const uint8_t *q_scales, const float *q_amax, const float *w_amax, float rcp_den,
                              uint16_t *out, uint32_t n_chunks, uint32_t in_shift) { PDL_ENTRY();
    moe_fast_gemm_nvfp4<1>(packed, plan, max_items, q_values, q_scales, q_amax, w_amax, rcp_den, out, n_chunks, in_shift);
}
KERNEL moe_fast_gemm_nvfp4_g4(const uint8_t *packed, const uint32_t *plan, uint32_t max_items, const uint8_t *q_values,
                              const uint8_t *q_scales, const float *q_amax, const float *w_amax, float rcp_den,
                              uint16_t *out, uint32_t n_chunks, uint32_t in_shift) { PDL_ENTRY();
    moe_fast_gemm_nvfp4<4>(packed, plan, max_items, q_values, q_scales, q_amax, w_amax, rcp_den, out, n_chunks, in_shift);
}

// Two E4M3 bytes of one weight row -> two bf16 scaled by the row's block
// scale. `adjust` is (scale exponent - 15) << 7 in both halves: the
// conversion to f16 is exact and normal for every nonzero E4M3 value, so the
// bf16 exponent field is the f16 one plus that difference and the mantissa
// is the top of the f16 mantissa.
__device__ __forceinline__ uint32_t moe_e4m3x2_to_bf16x2(uint32_t two_bytes, uint32_t adjust) {
    uint32_t h;
    asm("{ .reg .b16 s; cvt.u16.u32 s, %1; cvt.rn.f16x2.e4m3x2 %0, s; }" : "=r"(h) : "r"(two_bytes));
    const uint32_t mag = h & 0x7fff7fffu, sign = h & 0x80008000u;
    const uint32_t nonzero = (((mag + 0x7fff7fffu) >> 15) & 0x00010001u) * 0xffffu;
    return sign | ((((mag >> 3) & 0x0fff0fffu) + adjust) & nonzero);
}

// MXFP8 expert GEMM on the bf16 MMA (m16n8k16, fp32 accumulate): A = 16
// weight rows dequantized in registers from the repacked stream, B = up to 8
// of the item's rows, already dequantized to bf16 by the quantizer.
// Grid (144 / tiles per block, items); 528 bytes and two MMAs per step, MMA m
// taking the K with (K % 4) / 2 == m of the step's 32.
template <int NG>
__device__ __forceinline__ void moe_fast_gemm_mxfp8(const uint8_t *packed, const uint32_t *plan, uint32_t max_items,
                                                    const uint16_t *q_bf16, uint16_t *out, uint32_t n_blocks, uint32_t in_shift) {
    moe_item item;
    if (!moe_load_item(plan, max_items, &item)) return;
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const uint32_t tiles_per_block = MOE_TILES / gridDim.x;

    const uint32_t *b_rows[NG];
    for (int g = 0; g < NG; ++g) {
        const uint32_t col = g * 8 + (lane >> 2);
        const uint64_t row = item.order[col < item.count ? col : 0] >> in_shift;
        b_rows[g] = (const uint32_t *)(q_bf16 + row * (n_blocks * 32) + (lane & 3) * 4);
    }
    uint16_t *out_row[NG][2];
    for (int g = 0; g < NG; ++g) {
        for (int j = 0; j < 2; ++j) {
            const uint32_t col = g * 8 + 2 * (lane & 3) + j;
            out_row[g][j] = col < item.count ? out + (uint64_t)item.order[col] * MOE_H : nullptr;
        }
    }

    for (uint32_t tile = blockIdx.x * tiles_per_block + warp; tile < (blockIdx.x + 1) * tiles_per_block; tile += warps) {
        const uint8_t *a = packed + ((uint64_t)item.expert * MOE_TILES + tile) * n_blocks * 528;
        float acc[NG][4];
        for (int g = 0; g < NG; ++g)
            for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;
        for (uint32_t blk = 0; blk < n_blocks; ++blk, a += 528) {
            const uint4 av = *(const uint4 *)(a + lane * 16);
            const uint32_t sc = *(const uint16_t *)(a + 512 + 2 * (lane >> 2));
            const uint32_t adjust_lo = (((sc & 0xffu) - 15u) << 7) * 0x00010001u;
            const uint32_t adjust_hi = (((sc >> 8) - 15u) << 7) * 0x00010001u;
            const uint32_t raw[4] = {av.x, av.y, av.z, av.w};
            for (uint32_t m = 0; m < 2; ++m) {
                const uint32_t ar[4] = {
                    moe_e4m3x2_to_bf16x2(raw[2 * m], adjust_lo),
                    moe_e4m3x2_to_bf16x2(raw[2 * m] >> 16, adjust_hi),
                    moe_e4m3x2_to_bf16x2(raw[2 * m + 1], adjust_lo),
                    moe_e4m3x2_to_bf16x2(raw[2 * m + 1] >> 16, adjust_hi),
                };
                for (int g = 0; g < NG; ++g) {
                    const uint32_t *b = b_rows[g] + blk * 16 + m;
                    const uint32_t br[2] = {b[0], b[8]};
                    moe_mma_bf16(acc[g], ar, br);
                }
            }
        }
        for (int g = 0; g < NG; ++g) {
            for (int i = 0; i < 4; ++i) {
                uint16_t *o = out_row[g][i & 1];
                if (o) o[tile * 16 + (lane >> 2) + 8 * (i >> 1)] = moe_f32_to_bf16(acc[g][i]);
            }
        }
    }
}
// Tiled MXFP8 expert GEMM for prefill items, the scheme of
// moe_tiled_nvfp4_impl: 8 warps = 8 weight tiles, per 32-wide K block the
// tiles' repacked bytes (8 x 528) and the item's bf16 rows (64 bytes, padded
// to 80) are staged by cp.async; same MMA chain per output as
// moe_fast_gemm_mxfp8, so the same bits.
#define MOE_TX_STAGES 3
#define MOE_TX_ROWB 80
#define MOE_TX_ABYTES (8 * 528)
template <int G>
__device__ __forceinline__ void moe_tiled_mxfp8_impl(const uint8_t *packed, const uint32_t *plan, uint32_t max_items,
                                                     const uint16_t *q_bf16, uint16_t *out, uint32_t n_blocks,
                                                     uint32_t in_shift) {
    constexpr uint32_t ROWS = 8 * G, STAGE = MOE_TX_ABYTES + ROWS * MOE_TX_ROWB;
    __shared__ __align__(16) uint8_t sm[MOE_TX_STAGES][STAGE];
    moe_item item;
    if (!moe_load_item(plan, max_items, &item)) return;
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t tile0 = blockIdx.x * 8, tile = tile0 + warp;
    const uint32_t groups = (item.count + 7) / 8;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(&sm[0][0]);
    const uint8_t *a_src = packed + ((uint64_t)item.expert * MOE_TILES + tile0) * n_blocks * 528;
    const uint64_t row_bytes = (uint64_t)n_blocks * 64;
    auto issue = [&](uint32_t c) {
        if (c < n_blocks) {
            const uint32_t st = sbase + (c % MOE_TX_STAGES) * STAGE;
            for (uint32_t i = tid; i < 8 * 33; i += 256) {
                const uint32_t w = i / 33, piece = i % 33;
                moe_cp16(st + w * 528 + piece * 16, a_src + ((uint64_t)w * n_blocks + c) * 528 + piece * 16, 16);
            }
            for (uint32_t i = tid; i < ROWS * 4; i += 256) {
                const uint32_t r = i / 4, part = i % 4;
                const bool ok = r < item.count;
                const uint64_t row = ok ? (item.order[r] >> in_shift) : 0;
                moe_cp16(st + MOE_TX_ABYTES + r * MOE_TX_ROWB + part * 16, (const uint8_t *)q_bf16 + row * row_bytes + c * 64 + part * 16, ok ? 16 : 0);
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    for (uint32_t c = 0; c < MOE_TX_STAGES - 1; ++c) issue(c);

    float acc[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g)
        for (int i = 0; i < 4; ++i) acc[g][i] = 0.0f;
    const uint32_t b_off = MOE_TX_ABYTES + (lane >> 2) * MOE_TX_ROWB + (lane & 3) * 8;
    for (uint32_t c = 0; c < n_blocks; ++c) {
        asm volatile("cp.async.wait_group %0;" ::"n"(MOE_TX_STAGES - 2));
        __syncthreads();
        issue(c + MOE_TX_STAGES - 1);
        const uint8_t *st = &sm[c % MOE_TX_STAGES][0];
        const uint4 av = *(const uint4 *)(st + warp * 528 + lane * 16);
        const uint32_t sc = *(const uint16_t *)(st + warp * 528 + 512 + 2 * (lane >> 2));
        const uint32_t adjust_lo = (((sc & 0xffu) - 15u) << 7) * 0x00010001u;
        const uint32_t adjust_hi = (((sc >> 8) - 15u) << 7) * 0x00010001u;
        const uint32_t raw[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
        for (uint32_t m = 0; m < 2; ++m) {
            const uint32_t ar[4] = {
                moe_e4m3x2_to_bf16x2(raw[2 * m], adjust_lo),
                moe_e4m3x2_to_bf16x2(raw[2 * m] >> 16, adjust_hi),
                moe_e4m3x2_to_bf16x2(raw[2 * m + 1], adjust_lo),
                moe_e4m3x2_to_bf16x2(raw[2 * m + 1] >> 16, adjust_hi),
            };
#pragma unroll
            for (int g = 0; g < G; ++g) {
                if ((uint32_t)g >= groups) continue;
                const uint32_t *b = (const uint32_t *)(st + b_off + g * 8 * MOE_TX_ROWB) + m;
                const uint32_t br[2] = {b[0], b[8]};
                moe_mma_bf16(acc[g], ar, br);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;");
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const uint32_t col = g * 8 + 2 * (lane & 3) + jj;
            if (col >= item.count) continue;
            uint16_t *o = out + (uint64_t)item.order[col] * MOE_H + tile * 16 + (lane >> 2);
            o[0] = moe_f32_to_bf16(acc[g][jj]);
            o[8] = moe_f32_to_bf16(acc[g][2 + jj]);
        }
    }
}
KERNEL __launch_bounds__(256) moe_tiled_mxfp8_r64(const uint8_t *packed, const uint32_t *plan, uint32_t max_items,
                                                  const uint16_t *q_bf16, uint16_t *out, uint32_t n_blocks, uint32_t in_shift) { PDL_ENTRY();
    moe_tiled_mxfp8_impl<8>(packed, plan, max_items, q_bf16, out, n_blocks, in_shift);
}
KERNEL __launch_bounds__(256) moe_tiled_mxfp8_r128(const uint8_t *packed, const uint32_t *plan, uint32_t max_items,
                                                   const uint16_t *q_bf16, uint16_t *out, uint32_t n_blocks, uint32_t in_shift) { PDL_ENTRY();
    moe_tiled_mxfp8_impl<16>(packed, plan, max_items, q_bf16, out, n_blocks, in_shift);
}

KERNEL moe_fast_gemm_mxfp8_g1(const uint8_t *packed, const uint32_t *plan, uint32_t max_items, const uint16_t *q_bf16,
                              uint16_t *out, uint32_t n_blocks, uint32_t in_shift) { PDL_ENTRY();
    moe_fast_gemm_mxfp8<1>(packed, plan, max_items, q_bf16, out, n_blocks, in_shift);
}
KERNEL moe_fast_gemm_mxfp8_g4(const uint8_t *packed, const uint32_t *plan, uint32_t max_items, const uint16_t *q_bf16,
                              uint16_t *out, uint32_t n_blocks, uint32_t in_shift) { PDL_ENTRY();
    moe_fast_gemm_mxfp8<4>(packed, plan, max_items, q_bf16, out, n_blocks, in_shift);
}
