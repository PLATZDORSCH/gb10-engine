// DSpark drafter and sampling kernels.
//
// The drafter runs an 8-row block (anchor + 7 masks) through three dense
// transformer layers that attend to per-position context keys/values derived
// from four target-model feature taps, then a recurrent Markov head that
// produces one vocabulary-wide distribution per drafted token.
//
// Two tiers share the same buffers and cache layouts:
//   plain  one scalar fp32 loop per output element, a direct transcription
//          of the reference math; used to cross-check the fast tier.
//   fast   bf16 tensor-core products (mma.sync m16n8k16) that read every
//          weight byte once per call; used by the engine.
// Small element-wise kernels (norms, RoPE, gates) are shared by both tiers.
//
// Storage rounding follows the reference: every projection, norm, activation
// and attention output is rounded to bf16 once, sums feeding a norm are kept
// in fp32, and the recurrent head rounds after each elementary operation.

#define DSPARK_D 2304
#define DSPARK_HD 128
#define DSPARK_HALF 64
#define DSPARK_HEADS 24
#define DSPARK_KV 8
#define DSPARK_GROUP 3
#define DSPARK_ROWS 8
#define DSPARK_RANK 256
#define DSPARK_QKV (DSPARK_HEADS * DSPARK_HD + 2 * DSPARK_KV * DSPARK_HD)
#define DSPARK_LOG2E 1.4426950408889634f

__device__ __forceinline__ float dspark_bf(const bf16 *p, uint64_t i) { return __bfloat162float(p[i]); }

// fp32 -> bf16 -> fp32, round to nearest even.
__device__ __forceinline__ float dspark_round(float x) { return __bfloat162float(__float2bfloat16(x)); }

__device__ __forceinline__ float dspark_rsqrt_ftz(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float dspark_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// D[16x8] += A[16x16] * B[16x8] on bf16 operands with fp32 accumulation.
// Lane (g = lane / 4, t = lane % 4) holds
//   A: a0 = (row g,   k 2t..2t+1)   a1 = (row g+8, k 2t..2t+1)
//      a2 = (row g,   k 8+2t..9+2t) a3 = (row g+8, k 8+2t..9+2t)
//   B: b0 = (k 2t..2t+1, col g)     b1 = (k 8+2t..9+2t, col g)
//   D: d0 = (row g, col 2t) d1 = (row g, col 2t+1) d2 = (row g+8, col 2t) d3 = (row g+8, col 2t+1)
__device__ __forceinline__ void dspark_mma(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t dspark_lo(uint64_t v) { return (uint32_t)v; }
__device__ __forceinline__ uint32_t dspark_hi(uint64_t v) { return (uint32_t)(v >> 32); }

__device__ __forceinline__ uint32_t dspark_pack(float a, float b) {
    return (uint32_t)__bfloat16_as_ushort(__float2bfloat16(a)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(b)) << 16);
}

// ---------------------------------------------------------------------------
// Counter-based random numbers: a murmur3 hash of (seed, position, token),
// so a draw does not depend on batching or on the order of evaluation.

__device__ __forceinline__ uint32_t dspark_rotl(uint32_t v, int s) { return (v << s) | (v >> (32 - s)); }

__device__ __forceinline__ uint32_t dspark_murmur_mix(uint32_t h, uint32_t key) {
    key *= 0xCC9E2D51u;
    key = dspark_rotl(key, 15);
    key *= 0x1B873593u;
    h ^= key;
    h = dspark_rotl(h, 13);
    return h * 5u + 0xE6546B64u;
}

__device__ __forceinline__ uint32_t dspark_hash(uint32_t seed_lo, uint32_t seed_hi, uint32_t pos, uint32_t offset,
                                                uint32_t domain) {
    uint32_t h = domain;
    h = dspark_murmur_mix(h, seed_lo);
    h = dspark_murmur_mix(h, seed_hi);
    h = dspark_murmur_mix(h, pos);
    h = dspark_murmur_mix(h, offset);
    h ^= 16u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h ^ (h >> 16);
}

// Uniform in (0, 1): the correctly rounded fp32 value of (r + 0.5) * 2^-32.
__device__ __forceinline__ float dspark_uniform(uint32_t r) {
    return (float)(r >> 16) * 1.52587890625e-05f + ((float)(r & 0xFFFFu) + 0.5f) * 2.3283064365386963e-10f;
}

// log(1 - v) that stays accurate for small v (the tail that wins an argmax).
__device__ __forceinline__ float dspark_log1p_neg(float v) {
    float p = 1.0f / 8.0f;
    p = fmaf(v, p, 1.0f / 7.0f);
    p = fmaf(v, p, 1.0f / 6.0f);
    p = fmaf(v, p, 1.0f / 5.0f);
    p = fmaf(v, p, 1.0f / 4.0f);
    p = fmaf(v, p, 1.0f / 3.0f);
    p = fmaf(v, p, 1.0f / 2.0f);
    p = fmaf(v, p, 1.0f);
    const float series = -v * p;
    const float direct = logf(fmaxf(1.0f - v, 5.960464477539063e-08f));
    return v < 0.25f ? series : direct;
}

// Standard Gumbel noise of token `token` at stream (seed, pos).
__device__ __forceinline__ float dspark_gumbel(uint32_t seed_lo, uint32_t seed_hi, uint32_t pos, uint32_t token) {
    const float u = dspark_uniform(dspark_hash(seed_lo, seed_hi, pos, token, 0u));
    return -logf(-dspark_log1p_neg(u));
}

// Draft noise is drawn at position + 2^30 with the step index mixed into the
// high seed word; acceptance tests use their own hash domain. The three
// streams (draft proposal, acceptance, residual/bonus sample) never coincide.
#define DSPARK_DRAFT_SALT (1u << 30)
#define DSPARK_ACCEPT_DOMAIN 0x5AC3A7B1u

// Keeps the larger value; equal values keep the smaller index.
__device__ __forceinline__ void dspark_take_max(float &best, uint32_t &best_i, float v, uint32_t i) {
    if (v > best || (v == best && i < best_i)) {
        best = v;
        best_i = i;
    }
}

// Block-wide (value, index) maximum; `sv`/`si` hold blockDim.x entries.
__device__ __forceinline__ void dspark_block_argmax(float &v, uint32_t &i, float *sv, uint32_t *si) {
    sv[threadIdx.x] = v;
    si[threadIdx.x] = i;
    __syncthreads();
    for (uint32_t step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            float a = sv[threadIdx.x];
            uint32_t ai = si[threadIdx.x];
            dspark_take_max(a, ai, sv[threadIdx.x + step], si[threadIdx.x + step]);
            sv[threadIdx.x] = a;
            si[threadIdx.x] = ai;
        }
        __syncthreads();
    }
    v = sv[0];
    i = si[0];
    __syncthreads();
}

// Block-wide sum in a fixed order (blockDim.x a power of two).
__device__ __forceinline__ float dspark_block_sum(float v, float *scratch) {
    scratch[threadIdx.x] = v;
    __syncthreads();
    for (uint32_t step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) scratch[threadIdx.x] += scratch[threadIdx.x + step];
        __syncthreads();
    }
    const float total = scratch[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float dspark_block_max(float v, float *scratch) {
    scratch[threadIdx.x] = v;
    __syncthreads();
    for (uint32_t step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + step]);
        __syncthreads();
    }
    const float total = scratch[0];
    __syncthreads();
    return total;
}

// ---------------------------------------------------------------------------
// Derived weights.

// fold_weight[v] = unembed[v] . hidden_out_weight, fold_bias[v] = unembed[v] . hidden_out_bias,
// accumulated in fp64 and rounded to bf16. Block = one vocabulary row, 256 threads + bias on thread 0.
KERNEL dspark_fold(const bf16 *unembed, const bf16 *proj, const bf16 *proj_bias, bf16 *fold_weight, bf16 *fold_bias) { PDL_ENTRY();
    __shared__ float row[DSPARK_D];
    const uint64_t v = blockIdx.x;
    for (uint32_t k = threadIdx.x; k < DSPARK_D; k += blockDim.x) row[k] = dspark_bf(unembed, v * DSPARK_D + k);
    __syncthreads();
    const uint32_t r = threadIdx.x;
    double acc = 0.0;
    for (uint32_t k = 0; k < DSPARK_D; ++k) acc += (double)row[k] * (double)dspark_bf(proj, (uint64_t)k * DSPARK_RANK + r);
    fold_weight[v * DSPARK_RANK + r] = __float2bfloat16((float)acc);
    if (r == 0) {
        double b = 0.0;
        for (uint32_t k = 0; k < DSPARK_D; ++k) b += (double)row[k] * (double)dspark_bf(proj_bias, k);
        fold_bias[v] = __float2bfloat16((float)b);
    }
}

// ---------------------------------------------------------------------------
// Row norms. Thread i owns elements 8i..8i+7; squares are accumulated with a
// fused multiply-add per thread, then by XOR-shuffle trees inside each warp
// and across warps (the summation order of the reference norm).

#define DSPARK_NORM_THREADS (DSPARK_D / 8)
#define DSPARK_NORM_WARPS (DSPARK_NORM_THREADS / 32)

__device__ __forceinline__ float dspark_norm_reduce(float sum_sq, float *smem) {
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        sum_sq = lane < DSPARK_NORM_WARPS ? smem[lane] : 0.f;
        for (int offset = 16; offset > 0; offset >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
        if (lane == 0) smem[0] = sum_sq;
    }
    __syncthreads();
    return smem[0];
}

// out[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * w
KERNEL dspark_rmsnorm(const bf16 *x_all, const bf16 *w, bf16 *out_all, float eps) { PDL_ENTRY();
    __shared__ float smem[32];
    const bf16 *x = x_all + (uint64_t)blockIdx.x * DSPARK_D + threadIdx.x * 8;
    float v[8];
    float sum_sq = 0.f;
    for (int j = 0; j < 8; ++j) {
        v[j] = __bfloat162float(x[j]);
        sum_sq = fmaf(v[j], v[j], sum_sq);
    }
    const float rcp = dspark_rsqrt_ftz(dspark_norm_reduce(sum_sq, smem) / (float)DSPARK_D + eps);
    bf16 *out = out_all + (uint64_t)blockIdx.x * DSPARK_D + threadIdx.x * 8;
    for (int j = 0; j < 8; ++j) out[j] = __float2bfloat16(v[j] * rcp * dspark_bf(w, threadIdx.x * 8 + j));
}

// s = x[r] + residual[r] (fp32); residual[r] = bf16(s); x[r] = bf16(s * rsqrt(mean(s^2) + eps) * w)
KERNEL dspark_add_rmsnorm(bf16 *x_all, bf16 *res_all, const bf16 *w, float eps) { PDL_ENTRY();
    __shared__ float smem[32];
    bf16 *x = x_all + (uint64_t)blockIdx.x * DSPARK_D + threadIdx.x * 8;
    bf16 *res = res_all + (uint64_t)blockIdx.x * DSPARK_D + threadIdx.x * 8;
    float v[8];
    float sum_sq = 0.f;
    for (int j = 0; j < 8; ++j) {
        v[j] = __bfloat162float(x[j]) + __bfloat162float(res[j]);
        sum_sq = fmaf(v[j], v[j], sum_sq);
        res[j] = __float2bfloat16(v[j]);
    }
    const float rcp = dspark_rsqrt_ftz(dspark_norm_reduce(sum_sq, smem) / (float)DSPARK_D + eps);
    for (int j = 0; j < 8; ++j) x[j] = __float2bfloat16(v[j] * rcp * dspark_bf(w, threadIdx.x * 8 + j));
}

// Block input: row 0 = rms_norm(embed[anchor]) * embed_norm, rows 1..7 = mask_embed.
// One block of 256 threads per row.
KERNEL dspark_embed_block(const bf16 *embed, const bf16 *embed_norm, const bf16 *mask_embed, const uint32_t *anchor,
                          bf16 *out, float eps) { PDL_ENTRY();
    __shared__ float scratch[256];
    const uint32_t r = blockIdx.x;
    if (r > 0) {
        for (uint32_t d = threadIdx.x; d < DSPARK_D; d += 256) out[(uint64_t)r * DSPARK_D + d] = mask_embed[d];
        return;
    }
    const bf16 *x = embed + (uint64_t)anchor[0] * DSPARK_D;
    float ss = 0.f;
    for (uint32_t d = threadIdx.x; d < DSPARK_D; d += 256) {
        const float v = dspark_bf(x, d);
        ss += v * v;
    }
    const float rstd = rsqrt_approx(dspark_block_sum(ss, scratch) / DSPARK_D + eps);
    for (uint32_t d = threadIdx.x; d < DSPARK_D; d += 256) out[d] = __float2bfloat16((dspark_bf(x, d) * rstd) * dspark_bf(embed_norm, d));
}

// Feature mix of one fuse row: m = sum_t alpha[t] * tap_t[r] (fp32),
// out[r] = bf16(m * rsqrt(mean(m^2) + eps) * w). With out_ring != 0 row r is
// written to out[(out_pos0 + r) % out_ring] (the f_rnn history).
// One block of 256 threads per row.
KERNEL dspark_mix(const bf16 *tap0, const bf16 *tap1, const bf16 *tap2, const bf16 *tap3, const float *alpha,
                  const bf16 *w, bf16 *out, float eps, uint32_t out_pos0, uint32_t out_ring) { PDL_ENTRY();
    __shared__ float scratch[256];
    const uint64_t row = (uint64_t)blockIdx.x * DSPARK_D;
    const bf16 *taps[4] = {tap0, tap1, tap2, tap3};
    float m[DSPARK_D / 256];
    float ss = 0.f;
    uint32_t i = 0;
    for (uint32_t d = threadIdx.x; d < DSPARK_D; d += 256, ++i) {
        float a = 0.f;
        for (int t = 0; t < 4; ++t) a = fmaf(dspark_bf(taps[t], row + d), alpha[t], a);
        m[i] = a;
        ss = fmaf(a, a, ss);
    }
    const float inv = rsqrt_approx(dspark_block_sum(ss, scratch) / DSPARK_D + eps);
    const uint64_t dst = out_ring ? (uint64_t)((out_pos0 + blockIdx.x) % out_ring) * DSPARK_D : row;
    i = 0;
    for (uint32_t d = threadIdx.x; d < DSPARK_D; d += 256, ++i) out[dst + d] = __float2bfloat16(m[i] * inv * dspark_bf(w, d));
}

// ---------------------------------------------------------------------------
// Rotary embedding and key/value storage.
//
// `cs` holds one row [cos(64) | sin(64)] per position. The rotation pairs
// element i with element i + 64: o1 = x1*cos - x2*sin, o2 = x2*cos + x1*sin.

__device__ __forceinline__ void dspark_rotate(float x1, float x2, float c, float s, bf16 *o1, bf16 *o2) {
    *o1 = __float2bfloat16(fmaf(x1, c, -(x2 * s)));
    *o2 = __float2bfloat16(fmaf(x2, c, x1 * s));
}

// Per-head RMSNorm (rounded to bf16) and rotation of the q and k heads of the
// fused block projection qkv[8][5120], in place. Grid (32 heads, rows), 64 threads.
KERNEL dspark_qk_norm_rope(bf16 *qkv, const bf16 *q_norm, const bf16 *k_norm, const float *cs, float eps) { PDL_ENTRY();
    __shared__ float scratch[64];
    const uint32_t h = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
    bf16 *x = qkv + (uint64_t)r * DSPARK_QKV + h * DSPARK_HD;
    const bf16 *w = h < DSPARK_HEADS ? q_norm : k_norm;
    const float a = __bfloat162float(x[i]), b = __bfloat162float(x[i + DSPARK_HALF]);
    const float ms = dspark_block_sum(a * a + b * b, scratch) / (float)DSPARK_HD;
    const float inv = 1.0f / sqrtf(ms + eps);
    const float x1 = dspark_round(a * inv * dspark_bf(w, i));
    const float x2 = dspark_round(b * inv * dspark_bf(w, i + DSPARK_HALF));
    const float *row = cs + (uint64_t)r * DSPARK_HD;
    dspark_rotate(x1, x2, row[i], row[i + DSPARK_HALF], &x[i], &x[i + DSPARK_HALF]);
}

// Context keys: per-head RMSNorm with the reference norm's summation order
// (8 elements per lane, XOR-shuffle tree), rounded to bf16, then rotated.
// k[rows][8][128] in place. Grid (8 heads, rows), 64 threads.
KERNEL dspark_ctx_k_norm_rope(bf16 *k, const bf16 *k_norm, const float *cs, float eps) { PDL_ENTRY();
    __shared__ float normed[DSPARK_HD];
    const uint32_t h = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
    bf16 *x = k + ((uint64_t)r * DSPARK_KV + h) * DSPARK_HD;
    if (i < 32) {
        float v[8];
        float sum_sq = 0.f;
        for (int j = 0; j < 8; ++j) {
            v[j] = i < 16 ? __bfloat162float(x[i * 8 + j]) : 0.f;
            sum_sq = fmaf(v[j], v[j], sum_sq);
        }
        for (int offset = 16; offset > 0; offset >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
        const float rcp = dspark_rsqrt_ftz(sum_sq / (float)DSPARK_HD + eps);
        if (i < 16)
            for (int j = 0; j < 8; ++j) normed[i * 8 + j] = dspark_round(v[j] * rcp * dspark_bf(k_norm, i * 8 + j));
    }
    __syncthreads();
    const float *row = cs + (uint64_t)r * DSPARK_HD;
    dspark_rotate(normed[i], normed[i + DSPARK_HALF], row[i], row[i + DSPARK_HALF], &x[i], &x[i + DSPARK_HALF]);
}

// Cache layouts. `ring` = 0 addresses slot = position; otherwise slot =
// position mod ring (ring even).
//   keys    [slot][head][128]
//   values  [slot / 2][head][128][slot & 1]  (two consecutive slots interleaved
//           per element, the operand layout of the P.V tensor-core product)
__device__ __forceinline__ uint64_t dspark_slot(uint32_t pos, uint32_t ring) { return ring ? pos % ring : pos; }
__device__ __forceinline__ uint64_t dspark_v_index(uint64_t slot, uint32_t head, uint32_t d) {
    return (((slot >> 1) * DSPARK_KV + head) * DSPARK_HD + d) * 2 + (slot & 1);
}

// Writes keys and values of `rows` consecutive positions starting at pos0.
// k and v are [rows][8][128] with the given row strides (in elements).
// Grid (rows), 1024 threads.
KERNEL dspark_store_kv(const bf16 *k, const bf16 *v, uint32_t k_stride, uint32_t v_stride, bf16 *k_cache, bf16 *v_cache,
                       uint32_t pos0, uint32_t ring) { PDL_ENTRY();
    const uint32_t r = blockIdx.x, e = threadIdx.x;
    const uint64_t slot = dspark_slot(pos0 + r, ring);
    k_cache[slot * (DSPARK_KV * DSPARK_HD) + e] = k[(uint64_t)r * k_stride + e];
    v_cache[dspark_v_index(slot, e / DSPARK_HD, e % DSPARK_HD)] = v[(uint64_t)r * v_stride + e];
}

// Reads back keys and values of `rows` positions in the plain [rows][8][128] layout (tests).
KERNEL dspark_load_kv(bf16 *k, bf16 *v, const bf16 *k_cache, const bf16 *v_cache, uint32_t pos0, uint32_t ring) { PDL_ENTRY();
    const uint32_t r = blockIdx.x, e = threadIdx.x;
    const uint64_t slot = dspark_slot(pos0 + r, ring);
    k[(uint64_t)r * (DSPARK_KV * DSPARK_HD) + e] = k_cache[slot * (DSPARK_KV * DSPARK_HD) + e];
    v[(uint64_t)r * (DSPARK_KV * DSPARK_HD) + e] = v_cache[dspark_v_index(slot, e / DSPARK_HD, e % DSPARK_HD)];
}

// Whether `slot` holds a position in [lo, hi). In a ring the slot holds the
// newest position <= hi - 1 that maps to it.
__device__ __forceinline__ bool dspark_slot_visible(uint32_t slot, uint32_t lo, uint32_t hi, uint32_t ring) {
    if (!ring) return slot >= lo && slot < hi;
    const uint32_t newest = hi - 1;
    const uint32_t back = (newest % ring + ring - slot) % ring;
    return back <= newest && newest - back >= lo;
}

// ---------------------------------------------------------------------------
// Plain tier.

// y[m][n] = bf16(sum_k x[m][k] * w[n][k]). Grid (ceil(N / 256), M), 256 threads.
KERNEL dspark_linear_plain(const bf16 *x, const bf16 *w, bf16 *y, uint32_t N, uint32_t K, uint32_t y_stride) { PDL_ENTRY();
    const uint32_t n = blockIdx.x * 256 + threadIdx.x, m = blockIdx.y;
    if (n >= N) return;
    const bf16 *xr = x + (uint64_t)m * K;
    const bf16 *wr = w + (uint64_t)n * K;
    float acc = 0.f;
    for (uint32_t k = 0; k < K; ++k) acc += __bfloat162float(xr[k]) * __bfloat162float(wr[k]);
    y[(uint64_t)m * y_stride + n] = __float2bfloat16(acc);
}

// act[m][n] = bf16(silu(g) * u), g = bf16(x[m] . wg[n]), u = bf16(x[m] . wu[n]).
__device__ __forceinline__ bf16 dspark_silu_mul(float gate_acc, float up_acc) {
    const float g = dspark_round(gate_acc), u = dspark_round(up_acc);
    const float silu = g / (1.0f + expf(-g));
    return __float2bfloat16(silu * u);
}

KERNEL dspark_gate_up_plain(const bf16 *x, const bf16 *wg, const bf16 *wu, bf16 *act, uint32_t N, uint32_t K) { PDL_ENTRY();
    const uint32_t n = blockIdx.x * 256 + threadIdx.x, m = blockIdx.y;
    if (n >= N) return;
    const bf16 *xr = x + (uint64_t)m * K;
    float g = 0.f, u = 0.f;
    for (uint32_t k = 0; k < K; ++k) {
        const float xv = __bfloat162float(xr[k]);
        g += xv * dspark_bf(wg, (uint64_t)n * K + k);
        u += xv * dspark_bf(wu, (uint64_t)n * K + k);
    }
    act[(uint64_t)m * N + n] = dspark_silu_mul(g, u);
}

// Block attention of one (query head, row) over the visible cache slots:
// softmax(q.k / sqrt(128)) with the weights rounded to bf16 before they
// multiply the values, fp32 accumulation, bf16 output.
// Grid (24 heads, 8 rows), 128 threads.
KERNEL dspark_attn_plain(const bf16 *qkv, const bf16 *k_cache, const bf16 *v_cache, bf16 *out, uint32_t lo, uint32_t hi,
                         uint32_t ring, uint32_t n_slots) { PDL_ENTRY();
    __shared__ float q[DSPARK_HD];
    __shared__ float scratch[DSPARK_HD];
    __shared__ float prob[DSPARK_HD];
    const uint32_t h = blockIdx.x, r = blockIdx.y, t = threadIdx.x, kh = h / DSPARK_GROUP;
    q[t] = dspark_bf(qkv, (uint64_t)r * DSPARK_QKV + h * DSPARK_HD + t);
    __syncthreads();
    const float scale = 0.08838834764831845f * DSPARK_LOG2E; // 128^-0.5 * log2(e)

    float m = -INFINITY;
    for (uint32_t s = t; s < n_slots; s += DSPARK_HD) {
        if (!dspark_slot_visible(s, lo, hi, ring)) continue;
        const bf16 *k = k_cache + ((uint64_t)s * DSPARK_KV + kh) * DSPARK_HD;
        float dot = 0.f;
        for (uint32_t d = 0; d < DSPARK_HD; ++d) dot += q[d] * __bfloat162float(k[d]);
        m = fmaxf(m, dot * scale);
    }
    m = dspark_block_max(m, scratch);

    float acc = 0.f, l = 0.f;
    for (uint32_t s0 = 0; s0 < n_slots; s0 += DSPARK_HD) {
        const uint32_t s = s0 + t;
        float p = 0.f;
        if (s < n_slots && dspark_slot_visible(s, lo, hi, ring)) {
            const bf16 *k = k_cache + ((uint64_t)s * DSPARK_KV + kh) * DSPARK_HD;
            float dot = 0.f;
            for (uint32_t d = 0; d < DSPARK_HD; ++d) dot += q[d] * __bfloat162float(k[d]);
            p = exp2f(dot * scale - m);
        }
        l += p;
        prob[t] = dspark_round(p);
        __syncthreads();
        for (uint32_t j = 0; j < DSPARK_HD && s0 + j < n_slots; ++j) {
            if (prob[j] != 0.f) acc += prob[j] * dspark_bf(v_cache, dspark_v_index(s0 + j, kh, t));
        }
        __syncthreads();
    }
    l = dspark_block_sum(l, scratch);
    out[(uint64_t)r * (DSPARK_HEADS * DSPARK_HD) + h * DSPARK_HD + t] = __float2bfloat16(acc / l);
}

// ---------------------------------------------------------------------------
// Fast tier: tensor-core products for up to 8 input rows.
//
// A warp owns 16 weight rows (the A operand, rows g and g + 8 per lane) and
// multiplies them with up to 8 input rows (the B operand, row g per lane).
// The 16 k-slots of one product are a permutation of 16 consecutive columns
// chosen so that every lane reads 16 contiguous bytes per operand row and 32
// columns: lane t takes columns 32c + 8t .. 32c + 8t + 7.

#define DSPARK_GEMM_WARPS 4

// d[i] = w[i][n0 .. n0 + 15][0 .. K) . x[m0 .. m0 + 7][0 .. K)^T for NW weight
// tensors. `w_stride` / `x_stride` are the row lengths in elements; a caller
// that wants a column range passes pointers advanced to its first column.
template <int NW>
__device__ __forceinline__ void dspark_rows16(const bf16 *const w[NW], uint64_t n0, uint32_t w_stride, uint32_t K,
                                              const bf16 *x, uint32_t x_stride, uint32_t m0, uint32_t M, float d[NW][4]) {
    const uint32_t lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint64_t *wa[NW], *wb[NW];
    for (int i = 0; i < NW; ++i) {
        wa[i] = (const uint64_t *)(w[i] + (n0 + g) * w_stride) + 2 * t;
        wb[i] = (const uint64_t *)(w[i] + (n0 + 8 + g) * w_stride) + 2 * t;
        d[i][0] = d[i][1] = d[i][2] = d[i][3] = 0.f;
    }
    const bool has_x = m0 + g < M;
    const uint64_t *xp = (const uint64_t *)(x + (uint64_t)(has_x ? m0 + g : 0) * x_stride) + 2 * t;
    const uint32_t chunks = K / 32;
#pragma unroll 2
    for (uint32_t c = 0; c < chunks; ++c) {
        const uint64_t x0 = has_x ? xp[8 * c] : 0, x1 = has_x ? xp[8 * c + 1] : 0;
        for (int i = 0; i < NW; ++i) {
            const uint64_t a0 = wa[i][8 * c], a1 = wa[i][8 * c + 1];
            const uint64_t b0 = wb[i][8 * c], b1 = wb[i][8 * c + 1];
            dspark_mma(d[i], dspark_lo(a0), dspark_lo(b0), dspark_hi(a0), dspark_hi(b0), dspark_lo(x0), dspark_hi(x0));
            dspark_mma(d[i], dspark_lo(a1), dspark_lo(b1), dspark_hi(a1), dspark_hi(b1), dspark_lo(x1), dspark_hi(x1));
        }
    }
}

// Sums the accumulators of the four warps of a block (each holds a quarter
// of the K range) into warp 0, in the order (0 + 1) + (2 + 3).
__device__ __forceinline__ void dspark_join_warps(float d[4], float (*part)[32][4]) {
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = 0; i < 4; ++i) part[warp][lane][i] = d[i];
    __syncthreads();
    if (warp == 0)
        for (int i = 0; i < 4; ++i) d[i] = (part[0][lane][i] + part[1][lane][i]) + (part[2][lane][i] + part[3][lane][i]);
}

// y[m][n] = bf16(x[m] . w[n]); N a multiple of 16, K of 32 (of 128 when split).
// k_split = 0: a warp owns 16 weight rows over all of K; grid (ceil(N / 64), ceil(M / 8)).
// k_split = 1: the four warps of a block share 16 weight rows and take a
//   quarter of K each, which keeps enough warps reading when N is small;
//   grid (N / 16, ceil(M / 8)). 128 threads.
KERNEL dspark_gemm8(const bf16 *x, const bf16 *w, bf16 *y, uint32_t N, uint32_t K, uint32_t M, uint32_t y_stride,
                    uint32_t k_split) { PDL_ENTRY();
    __shared__ float part[DSPARK_GEMM_WARPS][32][4];
    const uint32_t lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const uint64_t n0 = k_split ? (uint64_t)blockIdx.x * 16 : ((uint64_t)blockIdx.x * DSPARK_GEMM_WARPS + warp) * 16;
    const uint32_t m0 = blockIdx.y * 8;
    if (n0 >= N) return;
    const uint32_t k_len = k_split ? K / DSPARK_GEMM_WARPS : K;
    const uint32_t k0 = k_split ? warp * k_len : 0;
    float d[1][4];
    const bf16 *const ws[1] = {w + k0};
    dspark_rows16<1>(ws, n0, K, k_len, x + k0, K, m0, M, d);
    if (k_split) {
        dspark_join_warps(d[0], part);
        if (warp != 0) return;
    }
    for (int i = 0; i < 2; ++i) {
        const uint32_t m = m0 + 2 * t + i;
        if (m >= M) continue;
        y[(uint64_t)m * y_stride + n0 + g] = __float2bfloat16(d[0][i]);
        y[(uint64_t)m * y_stride + n0 + 8 + g] = __float2bfloat16(d[0][2 + i]);
    }
}

// act[m][n] = bf16(silu(bf16(x[m] . wg[n])) * bf16(x[m] . wu[n])).
KERNEL dspark_gate_up8(const bf16 *x, const bf16 *wg, const bf16 *wu, bf16 *act, uint32_t N, uint32_t K, uint32_t M) { PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint64_t n0 = ((uint64_t)blockIdx.x * DSPARK_GEMM_WARPS + (threadIdx.x >> 5)) * 16;
    const uint32_t m0 = blockIdx.y * 8;
    if (n0 >= N) return;
    float d[2][4];
    const bf16 *const ws[2] = {wg, wu};
    dspark_rows16<2>(ws, n0, K, K, x, K, m0, M, d);
    for (int i = 0; i < 2; ++i) {
        const uint32_t m = m0 + 2 * t + i;
        if (m >= M) continue;
        act[(uint64_t)m * N + n0 + g] = dspark_silu_mul(d[0][i], d[1][i]);
        act[(uint64_t)m * N + n0 + 8 + g] = dspark_silu_mul(d[0][2 + i], d[1][2 + i]);
    }
}

// Block attention, fast tier. One warp owns a contiguous range of 16-slot
// groups of one KV head and all 24 queries of that head (3 query heads x 8
// rows). Per group:
//   S = Q.K^T   Q is the A operand (rows = queries), keys the B operand, 8
//               keys per product, so lane (g, t) ends up with the scores of
//               row g against slots 2t, 2t+1, 8+2t, 9+2t for the 3 heads;
//   P = 2^(S - max) with a running per-query maximum (online softmax),
//               rounded to bf16, already in the B-operand layout of
//   O += V^T.P  the A operand is the value cache: its two-slot interleaving
//               makes (row = dimension, k = slot pair) fragments contiguous.
//               Row g of dimension block b is dimension 16g + 2b, row g + 8
//               is 16g + 2b + 1, so a lane reads 64 contiguous bytes per pair.
// Each warp writes an unnormalized partial (O, max, sum); dspark_attn_merge
// combines the partials of all warps.
// Grid (blocks, 8 KV heads), 128 threads. Partials are indexed
// [blockIdx.x * 4 + warp][kv head][query head j][row].
#define DSPARK_ATTN_WARPS 4

KERNEL dspark_attn_fast(const bf16 *qkv, const bf16 *k_cache, const bf16 *v_cache, float *part_o, float *part_ml,
                        uint32_t lo, uint32_t hi, uint32_t ring, uint32_t n_groups, uint32_t groups_per_warp) { PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint32_t kh = blockIdx.y;
    const uint32_t split = blockIdx.x * DSPARK_ATTN_WARPS + (threadIdx.x >> 5);
    const uint32_t g_begin = split * groups_per_warp;
    const uint32_t g_end = min(g_begin + groups_per_warp, n_groups);
    const float scale = 0.08838834764831845f * DSPARK_LOG2E;

    // Query fragments: row g of query head j, columns 32t .. 32t + 31.
    uint64_t qf[DSPARK_GROUP][8];
    for (int j = 0; j < DSPARK_GROUP; ++j) {
        const uint64_t *p = (const uint64_t *)(qkv + (uint64_t)g * DSPARK_QKV + (kh * DSPARK_GROUP + j) * DSPARK_HD) + 8 * t;
        for (int i = 0; i < 8; ++i) qf[j][i] = p[i];
    }

    float o[DSPARK_GROUP][8][4];
    for (int j = 0; j < DSPARK_GROUP; ++j)
        for (int b = 0; b < 8; ++b) o[j][b][0] = o[j][b][1] = o[j][b][2] = o[j][b][3] = 0.f;
    float m_run[DSPARK_GROUP], l_run[DSPARK_GROUP];
    for (int j = 0; j < DSPARK_GROUP; ++j) {
        m_run[j] = -INFINITY;
        l_run[j] = 0.f;
    }

    for (uint32_t grp = g_begin; grp < g_end; ++grp) {
        const uint32_t s0 = grp * 16;
        // Scores of the two 8-key halves.
        float s01[2][4], s2[2][4];
        for (int half = 0; half < 2; ++half) {
            const uint64_t *kp = (const uint64_t *)(k_cache + ((uint64_t)(s0 + 8 * half + g) * DSPARK_KV + kh) * DSPARK_HD) + 8 * t;
            s01[half][0] = s01[half][1] = s01[half][2] = s01[half][3] = 0.f;
            s2[half][0] = s2[half][1] = s2[half][2] = s2[half][3] = 0.f;
            for (int i = 0; i < 8; ++i) {
                const uint64_t kv = kp[i];
                dspark_mma(s01[half], dspark_lo(qf[0][i]), dspark_lo(qf[1][i]), dspark_hi(qf[0][i]), dspark_hi(qf[1][i]),
                           dspark_lo(kv), dspark_hi(kv));
                dspark_mma(s2[half], dspark_lo(qf[2][i]), 0u, dspark_hi(qf[2][i]), 0u, dspark_lo(kv), dspark_hi(kv));
            }
        }
        // sc[j][c]: query head j, slots s0 + {2t, 2t+1, 8+2t, 9+2t}.
        float sc[DSPARK_GROUP][4];
        bool vis[4];
        for (int c = 0; c < 4; ++c) vis[c] = dspark_slot_visible(s0 + (c >> 1) * 8 + 2 * t + (c & 1), lo, hi, ring);
        for (int c = 0; c < 4; ++c) {
            const int half = c >> 1, i = c & 1;
            sc[0][c] = vis[c] ? s01[half][i] * scale : -INFINITY;
            sc[1][c] = vis[c] ? s01[half][2 + i] * scale : -INFINITY;
            sc[2][c] = vis[c] ? s2[half][i] * scale : -INFINITY;
        }
        float alpha[DSPARK_GROUP];
        bool moved = false;
        for (int j = 0; j < DSPARK_GROUP; ++j) {
            float mx = fmaxf(fmaxf(sc[j][0], sc[j][1]), fmaxf(sc[j][2], sc[j][3]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            alpha[j] = 1.f;
            if (mx > m_run[j]) {
                alpha[j] = dspark_ex2(m_run[j] - mx);
                m_run[j] = mx;
                moved = true;
            }
            l_run[j] *= alpha[j];
        }
        if (__any_sync(0xffffffffu, moved)) {
            for (int j = 0; j < DSPARK_GROUP; ++j) {
                const float a0 = __shfl_sync(0xffffffffu, alpha[j], (2 * t) * 4);
                const float a1 = __shfl_sync(0xffffffffu, alpha[j], (2 * t + 1) * 4);
                for (int b = 0; b < 8; ++b) {
                    o[j][b][0] *= a0;
                    o[j][b][1] *= a1;
                    o[j][b][2] *= a0;
                    o[j][b][3] *= a1;
                }
            }
        }
        uint32_t pb[DSPARK_GROUP][2];
        for (int j = 0; j < DSPARK_GROUP; ++j) {
            float p[4];
            for (int c = 0; c < 4; ++c) {
                p[c] = vis[c] ? dspark_ex2(sc[j][c] - m_run[j]) : 0.f;
                l_run[j] += p[c];
            }
            pb[j][0] = dspark_pack(p[0], p[1]);
            pb[j][1] = dspark_pack(p[2], p[3]);
        }
        // Values: slot pairs s0/2 + t and s0/2 + 4 + t, dimensions 16g .. 16g + 15.
        const uint64_t *v0 = (const uint64_t *)(v_cache + (((uint64_t)(s0 / 2 + t) * DSPARK_KV + kh) * DSPARK_HD + 16 * g) * 2);
        const uint64_t *v1 = (const uint64_t *)(v_cache + (((uint64_t)(s0 / 2 + 4 + t) * DSPARK_KV + kh) * DSPARK_HD + 16 * g) * 2);
        for (int b = 0; b < 8; ++b) {
            const uint64_t a = v0[b], c = v1[b];
            for (int j = 0; j < DSPARK_GROUP; ++j)
                dspark_mma(o[j][b], dspark_lo(a), dspark_hi(a), dspark_lo(c), dspark_hi(c), pb[j][0], pb[j][1]);
        }
    }

    for (int j = 0; j < DSPARK_GROUP; ++j) {
        float l = l_run[j];
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        const uint64_t base = (((uint64_t)split * DSPARK_KV + kh) * DSPARK_GROUP + j) * DSPARK_ROWS;
        if (t == 0) {
            part_ml[(base + g) * 2] = m_run[j];
            part_ml[(base + g) * 2 + 1] = l;
        }
        for (int b = 0; b < 8; ++b) {
            float *o0 = part_o + (base + 2 * t) * DSPARK_HD + 16 * g + 2 * b;
            float *o1 = part_o + (base + 2 * t + 1) * DSPARK_HD + 16 * g + 2 * b;
            o0[0] = o[j][b][0];
            o1[0] = o[j][b][1];
            o0[1] = o[j][b][2];
            o1[1] = o[j][b][3];
        }
    }
}

// Combines the partials of dspark_attn_fast: out[row][head][d] = bf16(sum_s O_s * 2^(m_s - m) / sum_s l_s * 2^(m_s - m)).
// Grid (24 heads, 8 rows), 128 threads.
KERNEL dspark_attn_merge(const float *part_o, const float *part_ml, bf16 *out, uint32_t n_splits) { PDL_ENTRY();
    const uint32_t h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const uint32_t kh = h / DSPARK_GROUP, j = h % DSPARK_GROUP;
    float m = -INFINITY;
    for (uint32_t s = 0; s < n_splits; ++s) {
        const uint64_t base = (((uint64_t)s * DSPARK_KV + kh) * DSPARK_GROUP + j) * DSPARK_ROWS + r;
        m = fmaxf(m, part_ml[base * 2]);
    }
    float acc = 0.f, l = 0.f;
    for (uint32_t s = 0; s < n_splits; ++s) {
        const uint64_t base = (((uint64_t)s * DSPARK_KV + kh) * DSPARK_GROUP + j) * DSPARK_ROWS + r;
        const float ms = part_ml[base * 2];
        if (ms == -INFINITY) continue;
        const float wgt = exp2f(ms - m);
        l += part_ml[base * 2 + 1] * wgt;
        acc += part_o[base * DSPARK_HD + d] * wgt;
    }
    out[(uint64_t)r * (DSPARK_HEADS * DSPARK_HD) + h * DSPARK_HD + d] = __float2bfloat16(acc / l);
}

// ---------------------------------------------------------------------------
// Markov head.
//
// rnn_proj columns: [0, 256) state | [256, 512) markov_w1[prev] |
// [512, 2816) block hidden | [2816, 5120) f_rnn.

#define DSPARK_RNN_OUT (3 * DSPARK_RANK)
#define DSPARK_RNN_IN (2 * DSPARK_RANK + 2 * DSPARK_D)

// ctx[s][o] = bias[o] + hidden[s] . W[o, 512:2816] + f_rnn . W[o, 2816:] (fp32)
// for the 7 mask rows. One block of 768 threads.
KERNEL dspark_rnn_context(const bf16 *hidden, const bf16 *f_rnn, const bf16 *w, const bf16 *bias, float *ctx) { PDL_ENTRY();
    const uint32_t o = threadIdx.x;
    const bf16 *wr = w + (uint64_t)o * DSPARK_RNN_IN + 2 * DSPARK_RANK;
    float acc[DSPARK_ROWS - 1];
    for (int s = 0; s < DSPARK_ROWS - 1; ++s) acc[s] = 0.f;
    for (uint32_t k = 0; k < DSPARK_D; ++k) {
        const float wv = __bfloat162float(wr[k]);
        for (int s = 0; s < DSPARK_ROWS - 1; ++s) acc[s] += dspark_bf(hidden, (uint64_t)s * DSPARK_D + k) * wv;
    }
    float f = 0.f;
    for (uint32_t k = 0; k < DSPARK_D; ++k) f += __bfloat162float(f_rnn[k]) * __bfloat162float(wr[DSPARK_D + k]);
    const float b = __bfloat162float(bias[o]);
    for (int s = 0; s < DSPARK_ROWS - 1; ++s) ctx[s * DSPARK_RNN_OUT + o] = (acc[s] + f) + b;
}

// The same on tensor cores: a block owns 16 output rows, its four warps a
// quarter of the 2304 columns each. Grid (48), 128 threads.
KERNEL dspark_rnn_context_fast(const bf16 *hidden, const bf16 *f_rnn, const bf16 *w, const bf16 *bias, float *ctx) { PDL_ENTRY();
    __shared__ float part_h[DSPARK_GEMM_WARPS][32][4];
    __shared__ float part_f[DSPARK_GEMM_WARPS][32][4];
    const uint32_t lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const uint64_t n0 = (uint64_t)blockIdx.x * 16;
    const uint32_t k_len = DSPARK_D / DSPARK_GEMM_WARPS, k0 = warp * k_len;
    float dh[1][4], df[1][4];
    const bf16 *const wh[1] = {w + 2 * DSPARK_RANK + k0};
    const bf16 *const wf[1] = {w + 2 * DSPARK_RANK + DSPARK_D + k0};
    dspark_rows16<1>(wh, n0, DSPARK_RNN_IN, k_len, hidden + k0, DSPARK_D, 0, DSPARK_ROWS - 1, dh);
    dspark_rows16<1>(wf, n0, DSPARK_RNN_IN, k_len, f_rnn + k0, DSPARK_D, 0, 1, df);
    dspark_join_warps(dh[0], part_h);
    dspark_join_warps(df[0], part_f);
    if (warp != 0) return;
    // The f_rnn term of rows g and g + 8 sits in lane (g, 0).
    const float f_lo = __shfl_sync(0xffffffffu, df[0][0], g * 4);
    const float f_hi = __shfl_sync(0xffffffffu, df[0][2], g * 4);
    for (int i = 0; i < 2; ++i) {
        const uint32_t s = 2 * t + i;
        if (s >= DSPARK_ROWS - 1) continue;
        ctx[s * DSPARK_RNN_OUT + n0 + g] = (dh[0][i] + f_lo) + dspark_bf(bias, n0 + g);
        ctx[s * DSPARK_RNN_OUT + n0 + 8 + g] = (dh[0][2 + i] + f_hi) + dspark_bf(bias, n0 + 8 + g);
    }
}

// One recurrence step. `in` = [state (256) | markov_w1[prev] (256)]:
//   raw = ctx + in . W[:, :512]^T                                     (fp32)
//   gate, cand, out = bf16(raw[0:256]), bf16(raw[256:512]), bf16(raw[512:768])
//   state' = bf16(bf16(sigmoid(gate) * state) + bf16(bf16(1 - sigmoid(gate)) * bf16(tanh(cand))))
//   latent = bf16(tanh(out))
// with sigmoid rounded to bf16 as well. state' goes to `state_out`, the
// state half of the next step's input (a different buffer than `in`).
__device__ __forceinline__ void dspark_rnn_gate(float raw_gate, float raw_cand, float raw_out, float state, bf16 *state_out,
                                                bf16 *latent) {
    float gate = dspark_round(raw_gate);
    float cand = dspark_round(raw_cand);
    const float out = dspark_round(raw_out);
    gate = dspark_round(1.0f / (1.0f + expf(-gate)));
    cand = dspark_round(tanhf(cand));
    const float keep = dspark_round(gate * state);
    const float update = dspark_round(dspark_round(1.0f - gate) * cand);
    *state_out = __float2bfloat16(keep + update);
    *latent = __float2bfloat16(tanhf(out));
}

// Plain tier: one block of 768 threads, one output row per thread.
KERNEL dspark_rnn_step_plain(const float *ctx, const bf16 *in, bf16 *state_out, const bf16 *w, bf16 *latent, float *raw_out) { PDL_ENTRY();
    __shared__ float raw[DSPARK_RNN_OUT];
    const uint32_t o = threadIdx.x;
    const bf16 *wr = w + (uint64_t)o * DSPARK_RNN_IN;
    float acc = 0.f;
    for (uint32_t k = 0; k < 2 * DSPARK_RANK; ++k) acc += __bfloat162float(in[k]) * __bfloat162float(wr[k]);
    raw[o] = ctx[o] + acc;
    raw_out[o] = raw[o];
    __syncthreads();
    if (o >= DSPARK_RANK) return;
    dspark_rnn_gate(raw[o], raw[DSPARK_RANK + o], raw[2 * DSPARK_RANK + o], __bfloat162float(in[o]), &state_out[o], &latent[o]);
}

// Fast tier: block j owns the state elements 16j .. 16j + 15; its three warps
// compute the gate, candidate and output rows of those elements.
// Grid (16), 96 threads.
KERNEL dspark_rnn_step(const float *ctx, const bf16 *in, bf16 *state_out, const bf16 *w, bf16 *latent, float *raw_out) { PDL_ENTRY();
    __shared__ float raw[3][16];
    const uint32_t lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, part = threadIdx.x >> 5;
    const uint32_t c0 = blockIdx.x * 16;
    const uint64_t n0 = (uint64_t)part * DSPARK_RANK + c0;
    float d[1][4];
    const bf16 *const ws[1] = {w};
    dspark_rows16<1>(ws, n0, DSPARK_RNN_IN, 2 * DSPARK_RANK, in, 2 * DSPARK_RANK, 0, 1, d);
    if (t == 0) {
        raw[part][g] = ctx[n0 + g] + d[0][0];
        raw[part][g + 8] = ctx[n0 + 8 + g] + d[0][2];
    }
    __syncthreads();
    if (threadIdx.x >= 16) return;
    const uint32_t c = c0 + threadIdx.x;
    for (int i = 0; i < 3; ++i) raw_out[i * DSPARK_RANK + c] = raw[i][threadIdx.x];
    dspark_rnn_gate(raw[0][threadIdx.x], raw[1][threadIdx.x], raw[2][threadIdx.x], __bfloat162float(in[c]), &state_out[c], &latent[c]);
}

// Final logit of one vocabulary entry and its sampling key:
//   bias  = bf16(fold_bias + latent . fold_weight)
//   logit = bf16(30 * tanh(bf16(base + bias) / 30))
// The key is the logit at temperature 0, else logit / temperature + Gumbel noise.
struct DsparkDraw {
    uint32_t seed_lo, seed_hi, pos;
    float temperature;
};

__device__ __forceinline__ float dspark_final_logit(float base, float fold_bias, float dot) {
    const float bias = dspark_round(fold_bias + dot);
    const float x = dspark_round(base + bias);
    return dspark_round(tanhf(x / 30.0f) * 30.0f);
}

__device__ __forceinline__ float dspark_draw_key(float logit, const DsparkDraw &draw, uint32_t token) {
    if (draw.temperature == 0.f) return logit;
    return logit / draw.temperature + dspark_gumbel(draw.seed_lo, draw.seed_hi, draw.pos, token);
}

// Plain tier of the vocabulary step. Writes the soft-capped logits (fp32) and
// one (key, token) candidate per block. Grid (ceil(vocab / 256)), 256 threads.
KERNEL dspark_vocab_step_plain(const bf16 *base, const bf16 *fold_weight, const bf16 *fold_bias, const bf16 *latent,
                               float *q_logits, float *part_key, uint32_t *part_id, uint32_t vocab, uint32_t seed_lo,
                               uint32_t seed_hi, uint32_t pos, float temperature) { PDL_ENTRY();
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    const uint32_t v = blockIdx.x * 256 + threadIdx.x;
    float key = -INFINITY;
    uint32_t id = 0xffffffffu;
    if (v < vocab) {
        float dot = 0.f;
        for (uint32_t k = 0; k < DSPARK_RANK; ++k) dot += __bfloat162float(latent[k]) * dspark_bf(fold_weight, (uint64_t)v * DSPARK_RANK + k);
        const float logit = dspark_final_logit(__bfloat162float(base[v]), __bfloat162float(fold_bias[v]), dot);
        q_logits[v] = logit;
        const DsparkDraw draw = {seed_lo, seed_hi, pos, temperature};
        key = dspark_draw_key(logit, draw, v);
        id = v;
    }
    dspark_block_argmax(key, id, sv, si);
    if (threadIdx.x == 0) {
        part_key[blockIdx.x] = key;
        part_id[blockIdx.x] = id;
    }
}

// Fast tier: a warp owns 16 vocabulary rows of fold_weight (A operand) and
// the latent as the single used column of B. Grid (ceil(vocab / 64)), 128 threads.
KERNEL dspark_vocab_step(const bf16 *base, const bf16 *fold_weight, const bf16 *fold_bias, const bf16 *latent,
                         float *q_logits, float *part_key, uint32_t *part_id, uint32_t vocab, uint32_t seed_lo,
                         uint32_t seed_hi, uint32_t pos, float temperature) { PDL_ENTRY();
    __shared__ float sv[128];
    __shared__ uint32_t si[128];
    const uint32_t lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint64_t n0 = ((uint64_t)blockIdx.x * DSPARK_GEMM_WARPS + (threadIdx.x >> 5)) * 16;
    float key = -INFINITY;
    uint32_t id = 0xffffffffu;
    if (n0 < vocab) {
        float d[1][4];
        const bf16 *const ws[1] = {fold_weight};
        dspark_rows16<1>(ws, n0, DSPARK_RANK, DSPARK_RANK, latent, DSPARK_RANK, 0, 1, d);
        if (t == 0) {
            const DsparkDraw draw = {seed_lo, seed_hi, pos, temperature};
            for (int i = 0; i < 2; ++i) {
                const uint32_t v = (uint32_t)n0 + 8 * i + g;
                if (v >= vocab) continue;
                const float logit = dspark_final_logit(__bfloat162float(base[v]), __bfloat162float(fold_bias[v]), d[0][2 * i]);
                q_logits[v] = logit;
                dspark_take_max(key, id, dspark_draw_key(logit, draw, v), v);
            }
        }
    }
    dspark_block_argmax(key, id, sv, si);
    if (threadIdx.x == 0) {
        part_key[blockIdx.x] = key;
        part_id[blockIdx.x] = id;
    }
}

// Picks the best candidate of a vocabulary step, records it as drafted token
// and writes its markov_w1 row into the second half of the next step's input.
// One block of 1024 threads.
KERNEL dspark_pick(const float *part_key, const uint32_t *part_id, uint32_t n_parts, uint32_t *token, const bf16 *markov_w1,
                   bf16 *next_in) { PDL_ENTRY();
    __shared__ float sv[1024];
    __shared__ uint32_t si[1024];
    float key = -INFINITY;
    uint32_t id = 0xffffffffu;
    for (uint32_t i = threadIdx.x; i < n_parts; i += 1024) dspark_take_max(key, id, part_key[i], part_id[i]);
    dspark_block_argmax(key, id, sv, si);
    if (threadIdx.x == 0) token[0] = id;
    if (threadIdx.x < DSPARK_RANK) next_in[DSPARK_RANK + threadIdx.x] = markov_w1[(uint64_t)id * DSPARK_RANK + threadIdx.x];
}

// ---------------------------------------------------------------------------
// Sampling on fp32 logit rows. One block of 1024 threads per row; a thread
// owns the tokens v = tid, tid + 1024, ...

#define DSPARK_SAMPLE_THREADS 1024

// Order-preserving map of a float to an unsigned key.
__device__ __forceinline__ uint32_t dspark_sort_key(float x) {
    const uint32_t b = __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Finds the key t such that the tokens with key > t have a total weight
// below `limit` while those with key >= t reach it, by four 8-bit radix
// passes. With `by_mass` the weight of a token is its probability in units of
// 2^-40 (exp(x - max) / sum), otherwise 1.
__device__ uint32_t dspark_select(const float *row, uint32_t vocab, bool by_mass, float max_logit, float inv_sum,
                                  unsigned long long limit, unsigned long long *hist, uint32_t *shared_word) {
    uint32_t prefix = 0;
    unsigned long long above = 0;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (uint32_t b = threadIdx.x; b < 256; b += DSPARK_SAMPLE_THREADS) hist[b] = 0;
        __syncthreads();
        for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS) {
            const float x = row[v];
            if (x == -INFINITY) continue;
            const uint32_t key = dspark_sort_key(x);
            if (pass > 0 && (key >> (shift + 8)) != (prefix >> (shift + 8))) continue;
            unsigned long long wgt = 1;
            if (by_mass) wgt = (unsigned long long)((double)(expf(x - max_logit) * inv_sum) * 1099511627776.0 + 0.5);
            atomicAdd(&hist[(key >> shift) & 0xFF], wgt);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            // Lowest bucket whose tokens still start below the limit.
            unsigned long long run = above;
            uint32_t pick = 0;
            unsigned long long pick_above = above;
            for (int b = 255; b >= 0; --b) {
                if (hist[b] == 0) continue;
                if (run < limit) {
                    pick = (uint32_t)b;
                    pick_above = run;
                }
                run += hist[b];
            }
            shared_word[0] = pick;
            hist[256] = pick_above;
        }
        __syncthreads();
        prefix |= shared_word[0] << shift;
        above = hist[256];
        __syncthreads();
    }
    return prefix;
}

// Penalties and temperature of one logit, shared by the full and the top-k path.
struct DsparkChain {
    const uint32_t *prompt_mask;
    const int32_t *output_counts;
    const uint32_t *row_tokens;
    float repetition, frequency, presence, temperature;
    uint32_t row;
    bool penalize, greedy;
};

__device__ __forceinline__ float dspark_chain_logit(const DsparkChain &ch, float x, uint32_t v) {
    if (ch.penalize) {
        int32_t count = ch.output_counts ? ch.output_counts[v] : 0;
        for (uint32_t i = 0; i < ch.row; ++i) count += ch.row_tokens[i] == v;
        const bool in_prompt = ch.prompt_mask && ((ch.prompt_mask[v >> 5] >> (v & 31)) & 1u);
        if (ch.repetition != 1.0f && (in_prompt || count > 0)) x *= x > 0.f ? 1.0f / ch.repetition : ch.repetition;
        x -= ch.frequency * (float)count;
        x -= ch.presence * (count > 0 ? 1.0f : 0.0f);
    }
    if (!ch.greedy && ch.temperature != 1.0f) x = x / ch.temperature;
    return x;
}

// Top-k fast path. A row with top_k <= DSPARK_TOPK_MAX keeps at most a few
// dozen tokens, so instead of rewriting the vocabulary the chain is produced
// as a candidate list (id, processed logit): every token with a key at or
// above the k-th largest one (ties are kept, as in the full path) that also
// passes min_p, then top_p on those. Two kernels do it. The slice kernel
// (one block per 8192 tokens of a row) applies penalties and temperature and
// keeps each slice's own top-k candidates, which contain every token of the
// row's top-k (a token's key is at least the row's k-th key, which is at
// least the slice's). The merge step in dspark_sample_process combines the
// slice lists and applies min_p and top_p.
#define DSPARK_TOPK_MAX 64
#define DSPARK_SLICE_ELEMS 8192                  // tokens per slice block, 8 per thread
#define DSPARK_SLICE_MAX 64                      // slices per row, so vocabularies up to 524288
#define DSPARK_SLICE_CAP 256                     // candidates a slice may hand over
#define DSPARK_SCRATCH_ROWS 8
// Slice scratch layout in 32-bit words: ids, logits, counts, maxima, lowest keys.
#define DSPARK_SL_IDS 0u
#define DSPARK_SL_VALS (DSPARK_SCRATCH_ROWS * DSPARK_SLICE_MAX * DSPARK_SLICE_CAP)
#define DSPARK_SL_N (2u * DSPARK_SL_VALS)
#define DSPARK_SL_MAX (DSPARK_SL_N + DSPARK_SCRATCH_ROWS * DSPARK_SLICE_MAX)
#define DSPARK_SL_LO (DSPARK_SL_MAX + DSPARK_SCRATCH_ROWS * DSPARK_SLICE_MAX)
#define DSPARK_CAND_CAP 1024                    // most candidates kept per row
#define DSPARK_CAND_BUF (DSPARK_CAND_CAP + 2048) // candidate buffer: the cap plus room for merging slice lists
#define DSPARK_CAND_OVERFLOW 0xFFFFFFFFu        // cand_n of a row that went through the full path

struct DsparkCand {
    uint32_t ids[DSPARK_CAND_BUF];
    float vals[DSPARK_CAND_BUF];
    unsigned long long w[DSPARK_CAND_CAP];
    uint32_t sn[DSPARK_SLICE_MAX];
    uint32_t count, thr, aux, kept;
};

// The k-th largest sort key among the n buffered values (n >= k): the
// smallest key that has fewer than k strictly larger ones. Up to 1024 values
// are ranked by pairwise comparison, more by four 8-bit radix passes.
// `keys` is scratch for n <= 1024 values.
__device__ uint32_t dspark_cand_kth(const DsparkCand *c, uint32_t n, uint32_t k, unsigned long long *hist, uint32_t *word,
                                    uint32_t *keys) {
    if (n <= DSPARK_SAMPLE_THREADS) {
        if (threadIdx.x == 0) word[0] = 0xffffffffu;
        keys[threadIdx.x] = threadIdx.x < n ? dspark_sort_key(c->vals[threadIdx.x]) : 0u;
        __syncthreads();
        if (threadIdx.x < n) {
            const uint32_t mine = keys[threadIdx.x];
            uint32_t greater = 0;
            for (uint32_t j = 0; j < n; ++j) greater += keys[j] > mine;
            if (greater < k) atomicMin(&word[0], mine);
        }
        __syncthreads();
        const uint32_t key = word[0];
        __syncthreads();
        return key;
    }
    uint32_t prefix = 0, above = 0;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (threadIdx.x < 256) hist[threadIdx.x] = 0;
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < n; i += DSPARK_SAMPLE_THREADS) {
            const uint32_t key = dspark_sort_key(c->vals[i]);
            if (pass > 0 && (key >> (shift + 8)) != (prefix >> (shift + 8))) continue;
            atomicAdd(&hist[(key >> shift) & 0xFF], 1ull);
        }
        __syncthreads();
        // Bucket 255 - t on thread t; the bucket where the running count from
        // the top reaches k holds the digit.
        const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const uint32_t h = threadIdx.x < 256 ? (uint32_t)hist[255 - threadIdx.x] : 0u;
        uint32_t incl = h;
        for (uint32_t off = 1; off < 32; off <<= 1) {
            const uint32_t o = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += o;
        }
        if (lane == 31 && warp < 8) word[2 + warp] = incl;
        __syncthreads();
        if (threadIdx.x < 256) {
            uint32_t base = above;
            for (uint32_t w = 0; w < warp; ++w) base += word[2 + w];
            if (base + incl - h < k && base + incl >= k) {
                word[0] = 255 - threadIdx.x;
                word[1] = base + incl - h;
            }
        }
        __syncthreads();
        prefix |= word[0] << shift;
        above = word[1];
        __syncthreads();
    }
    return prefix;
}

// Sets the threshold to the k-th largest key of the buffer and drops
// everything below it, and every value below `min_val`.
__device__ void dspark_cand_compact(DsparkCand *c, uint32_t k, float min_val, unsigned long long *hist, uint32_t *word,
                                    uint32_t *keys) {
    const uint32_t n = c->count;
    if (n >= k) {
        const uint32_t key = dspark_cand_kth(c, n, k, hist, word, keys);
        if (threadIdx.x == 0) c->thr = key;
    }
    float vs[3];
    uint32_t is[3];
    for (int j = 0; j < 3; ++j) {
        const uint32_t i = threadIdx.x + j * DSPARK_SAMPLE_THREADS;
        vs[j] = i < n ? c->vals[i] : -INFINITY;
        is[j] = i < n ? c->ids[i] : 0u;
    }
    __syncthreads();
    const uint32_t thr = c->thr;
    if (threadIdx.x == 0) c->count = 0;
    __syncthreads();
    for (int j = 0; j < 3; ++j) {
        if (threadIdx.x + j * DSPARK_SAMPLE_THREADS < n && dspark_sort_key(vs[j]) >= thr && !(vs[j] < min_val)) {
            const uint32_t idx = atomicAdd(&c->count, 1u);
            c->ids[idx] = is[j];
            c->vals[idx] = vs[j];
        }
    }
    __syncthreads();
}

// Sum of expf(value - mx) over the candidates in the order the full path adds
// them: thread t adds the tokens v = t (mod 1024) by ascending id.
__device__ __forceinline__ float dspark_cand_lane_sum(const DsparkCand *c, uint32_t n, float mx) {
    float s = 0.f;
    for (uint32_t j = 0; j < n; ++j)
        if ((c->ids[j] & (DSPARK_SAMPLE_THREADS - 1)) == threadIdx.x) s += expf(c->vals[j] - mx);
    return s;
}

// stats[row] = {max, log-sum-exp, argmax} of logits[row] / temperature (draft rows).
// The division by a positive temperature is monotone, so the maximum is the
// quotient of the largest logit. One block of 1024 threads per row.
__device__ void dspark_stats_row(const float *logits, uint32_t vocab, float temperature, float *stats, uint32_t r, float *sv,
                                 uint32_t *si) {
    const float *row = logits + (uint64_t)r * vocab;
    const float t = temperature == 0.f ? 1.f : temperature;
    float best = -INFINITY;
    uint32_t best_i = 0xffffffffu;
#pragma unroll 8
    for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS) dspark_take_max(best, best_i, row[v], v);
    dspark_block_argmax(best, best_i, sv, si);
    best = best / t;
    float sum = 0.f;
#pragma unroll 8
    for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS) sum += expf(row[v] / t - best);
    sum = dspark_block_sum(sum, sv);
    if (threadIdx.x == 0) {
        stats[r * 4 + 0] = best;
        stats[r * 4 + 1] = best + logf(sum);
        ((uint32_t *)stats)[r * 4 + 2] = best_i;
        stats[r * 4 + 3] = 0.f;
    }
}

KERNEL dspark_sample_stats(const float *logits, uint32_t vocab, float temperature, float *stats) { PDL_ENTRY();
    __shared__ float sv[DSPARK_SAMPLE_THREADS];
    __shared__ uint32_t si[DSPARK_SAMPLE_THREADS];
    dspark_stats_row(logits, vocab, temperature, stats, blockIdx.x, sv, si);
}

// Candidate list of one slice of a row: its tokens with a key at or above the
// slice's k-th largest, written to the scratch together with the slice maximum.
// A slice with more than DSPARK_SLICE_CAP of them is marked DSPARK_CAND_OVERFLOW.
// Also stores the slice's k-th largest key (0 if it has fewer than k tokens).
// Grid (slices, n_q + rows), 1024 threads. The first n_q grid rows run the
// statistics of draft rows `q_logits` (dspark_stats_row) alongside, as one
// block each; the others are the slices of target rows.
KERNEL dspark_sample_slices(const float *src_all, uint32_t vocab, const uint32_t *prompt_mask, const int32_t *output_counts,
                            const uint32_t *row_tokens, float repetition, float frequency, float presence, float temperature,
                            uint32_t top_k, uint32_t *scratch, const float *q_logits, uint32_t n_q, float *q_stats) { PDL_ENTRY();
    __shared__ float sv[DSPARK_SAMPLE_THREADS];
    __shared__ uint32_t si[DSPARK_SAMPLE_THREADS];
    __shared__ unsigned long long hist[257];
    __shared__ uint32_t word[10];
    __shared__ DsparkCand c;
    const uint32_t tid = threadIdx.x, slice = blockIdx.x;
    if (blockIdx.y < n_q) {
        if (slice == 0) dspark_stats_row(q_logits, vocab, temperature, q_stats, blockIdx.y, sv, si);
        return;
    }
    const uint32_t r = blockIdx.y - n_q;
    const float *src = src_all + (uint64_t)r * vocab;
    const bool penalize = repetition != 1.0f || frequency != 0.0f || presence != 0.0f;
    const DsparkChain ch = {prompt_mask, output_counts, row_tokens, repetition, frequency, presence, temperature, r, penalize, false};

    float x[DSPARK_SLICE_ELEMS / DSPARK_SAMPLE_THREADS];
    float tmax = -INFINITY;
    for (uint32_t j = 0; j < DSPARK_SLICE_ELEMS / DSPARK_SAMPLE_THREADS; ++j) {
        const uint32_t v = slice * DSPARK_SLICE_ELEMS + j * DSPARK_SAMPLE_THREADS + tid;
        x[j] = v < vocab ? dspark_chain_logit(ch, src[v], v) : -INFINITY;
        tmax = fmaxf(tmax, x[j]);
    }
    // The k-th largest of the maxima of groups of four threads (each a token
    // of the slice) is a lower bound of the slice's k-th largest, so it
    // already limits the first selection.
    float gmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));
    if ((tid & 3) == 0) c.vals[tid >> 2] = gmax;
    if (tid == 0) {
        c.count = 0;
        c.aux = 0xffffffffu;
    }
    __syncthreads();
    const uint32_t thr = dspark_cand_kth(&c, DSPARK_SAMPLE_THREADS / 4, top_k, hist, word, si);
    for (uint32_t j = 0; j < DSPARK_SLICE_ELEMS / DSPARK_SAMPLE_THREADS; ++j) {
        if (x[j] != -INFINITY && dspark_sort_key(x[j]) >= thr) {
            const uint32_t idx = atomicAdd(&c.count, 1u);
            if (idx < DSPARK_CAND_BUF) {
                c.ids[idx] = slice * DSPARK_SLICE_ELEMS + j * DSPARK_SAMPLE_THREADS + tid;
                c.vals[idx] = x[j];
            }
        }
    }
    __syncthreads();
    uint32_t cnt = c.count;
    __syncthreads();
    if (cnt <= DSPARK_CAND_BUF && cnt > top_k) {
        dspark_cand_compact(&c, top_k, -INFINITY, hist, word, si);
        cnt = c.count;
        __syncthreads();
    }
    const float smax = dspark_block_max(tmax, sv);
    const bool over = cnt > DSPARK_SLICE_CAP;
    const uint64_t row_slice = (uint64_t)r * DSPARK_SLICE_MAX + slice;
    // The list holds every key at or above the slice's k-th, so with at
    // least k entries the lowest one is that key.
    if (!over && tid < cnt) atomicMin(&c.aux, dspark_sort_key(c.vals[tid]));
    __syncthreads();
    if (tid == 0) {
        scratch[DSPARK_SL_N + row_slice] = over ? DSPARK_CAND_OVERFLOW : cnt;
        ((float *)scratch)[DSPARK_SL_MAX + row_slice] = smax;
        scratch[DSPARK_SL_LO + row_slice] = !over && cnt >= top_k ? c.aux : 0u;
    }
    if (!over && tid < cnt) {
        scratch[DSPARK_SL_IDS + row_slice * DSPARK_SLICE_CAP + tid] = c.ids[tid];
        ((float *)scratch)[DSPARK_SL_VALS + row_slice * DSPARK_SLICE_CAP + tid] = c.vals[tid];
    }
}

// Runs the chain of one row as a candidate list from the slice lists in
// `scratch`. Returns false (uniformly over the block) when the row needs the
// full path: a slice or the row has more candidates than its cap (mass ties
// at the threshold) or there is no candidate at all.
__device__ bool dspark_sample_topk(uint32_t vocab, float min_p, uint32_t top_k, float top_p, float *stats, uint32_t *cand_n,
                                   uint32_t *cand_id, float *cand_val, const uint32_t *scratch, DsparkCand *c, float *sv,
                                   uint32_t *si, unsigned long long *hist, uint32_t *word) {
    const uint32_t tid = threadIdx.x;
    const uint32_t r = blockIdx.x;
    const uint32_t slices = (vocab + DSPARK_SLICE_ELEMS - 1) / DSPARK_SLICE_ELEMS;
    const uint64_t row_slice = (uint64_t)r * DSPARK_SLICE_MAX;
    if (tid == 0) {
        c->count = 0;
        c->thr = 0;
    }
    if (tid < slices) c->sn[tid] = scratch[DSPARK_SL_N + row_slice + tid];
    __syncthreads();
    // The row's k-th key is at least every slice's own, which bounds what to collect.
    if (tid < slices) atomicMax(&c->thr, scratch[DSPARK_SL_LO + row_slice + tid]);
    const float mx = dspark_block_max(tid < slices ? ((const float *)scratch)[DSPARK_SL_MAX + row_slice + tid] : -INFINITY, sv);
    for (uint32_t t = 0; t < slices; ++t)
        if (c->sn[t] == DSPARK_CAND_OVERFLOW) return false;

    const uint32_t thr = c->thr;
    for (uint32_t t = tid >> 5; t < slices; t += DSPARK_SAMPLE_THREADS / 32) {
        for (uint32_t j = tid & 31; j < c->sn[t]; j += 32) {
            const float x = ((const float *)scratch)[DSPARK_SL_VALS + (row_slice + t) * DSPARK_SLICE_CAP + j];
            if (dspark_sort_key(x) >= thr) {
                const uint32_t idx = atomicAdd(&c->count, 1u);
                if (idx < DSPARK_CAND_BUF) {
                    c->ids[idx] = scratch[DSPARK_SL_IDS + (row_slice + t) * DSPARK_SLICE_CAP + j];
                    c->vals[idx] = x;
                }
            }
        }
    }
    __syncthreads();
    uint32_t cnt = c->count;
    __syncthreads();
    if (cnt > DSPARK_CAND_BUF) return false;
    dspark_cand_compact(c, top_k, min_p == 0.0f ? -INFINITY : mx + logf(min_p), hist, word, si);
    cnt = c->count;
    __syncthreads();
    if (cnt == 0 || cnt > DSPARK_CAND_CAP) return false;

    // Ascending token order, padded to a power of two.
    uint32_t n2 = 1;
    while (n2 < cnt) n2 <<= 1;
    if (tid >= cnt && tid < n2) {
        c->ids[tid] = 0xffffffffu;
        c->vals[tid] = -INFINITY;
    }
    __syncthreads();
    for (uint32_t size = 2; size <= n2; size <<= 1) {
        for (uint32_t stride = size >> 1; stride > 0; stride >>= 1) {
            const uint32_t j = tid ^ stride;
            if (tid < n2 && j > tid) {
                const bool asc = (tid & size) == 0;
                const uint32_t a = c->ids[tid], b = c->ids[j];
                if ((a > b) == asc) {
                    const float fa = c->vals[tid];
                    c->ids[tid] = b;
                    c->ids[j] = a;
                    c->vals[tid] = c->vals[j];
                    c->vals[j] = fa;
                }
            }
            __syncthreads();
        }
    }

    if (top_p < 1.0f) {
        // Same weights and cut as the radix select of the full path: a token
        // stays while the mass of the strictly larger ones is below top_p.
        const float sum = dspark_block_sum(dspark_cand_lane_sum(c, cnt, mx), sv);
        const float inv_sum = 1.0f / sum;
        const unsigned long long limit = (unsigned long long)((double)top_p * 1099511627776.0);
        if (tid == 0) c->aux = 0xffffffffu;
        if (tid < cnt) c->w[tid] = (unsigned long long)((double)(expf(c->vals[tid] - mx) * inv_sum) * 1099511627776.0 + 0.5);
        __syncthreads();
        if (tid < cnt && c->w[tid] > 0) {
            const uint32_t key = dspark_sort_key(c->vals[tid]);
            unsigned long long above = 0;
            for (uint32_t i = 0; i < cnt; ++i)
                if (dspark_sort_key(c->vals[i]) > key) above += c->w[i];
            if (above < limit) atomicMin(&c->aux, key);
        }
        __syncthreads();
        const uint32_t cut = c->aux == 0xffffffffu ? 0u : c->aux;
        if (tid < cnt && dspark_sort_key(c->vals[tid]) < cut) c->vals[tid] = -INFINITY;
        __syncthreads();
    }

    float best = -INFINITY;
    uint32_t best_i = 0xffffffffu;
    if (tid < cnt) dspark_take_max(best, best_i, c->vals[tid], c->ids[tid]);
    const float sum = dspark_block_sum(dspark_cand_lane_sum(c, cnt, mx), sv);
    dspark_block_argmax(best, best_i, sv, si);
    if (tid == 0) c->kept = 0;
    __syncthreads();
    if (tid < cnt && c->vals[tid] != -INFINITY) {
        uint32_t rank = 0;
        for (uint32_t i = 0; i < tid; ++i) rank += c->vals[i] != -INFINITY;
        cand_id[(uint64_t)r * DSPARK_CAND_CAP + rank] = c->ids[tid];
        cand_val[(uint64_t)r * DSPARK_CAND_CAP + rank] = c->vals[tid];
        atomicAdd(&c->kept, 1u);
    }
    __syncthreads();
    if (tid == 0) {
        stats[r * 4 + 0] = best;
        stats[r * 4 + 1] = best + logf(sum);
        ((uint32_t *)stats)[r * 4 + 2] = best_i;
        stats[r * 4 + 3] = 0.f;
        cand_n[r] = c->kept;
    }
    return true;
}

// The sampler chain of one row, in the reference order:
//   penalties (repetition, frequency, presence) -> temperature -> min_p -> top_k -> top_p.
// Reads `src`, writes `dst` (may alias). Removed tokens become -inf.
// stats[row] = {max, log-sum-exp, argmax as uint32 bits, 0} of the processed row.
// Rows after the first see the draft tokens of the earlier rows as output history.
// A temperature of 0 selects greedy decoding: only the penalties apply.
// With `cand_n` set and 0 < top_k <= DSPARK_TOPK_MAX at temperature > 0 the
// row is produced as a candidate list instead, merged from the lists that
// dspark_sample_slices left in `scratch` (`dst` untouched); cand_n[row] is DSPARK_CAND_OVERFLOW when the row went through
// the full path and `dst` holds it.
KERNEL dspark_sample_process(const float *src_all, float *dst_all, uint32_t vocab, const uint32_t *prompt_mask,
                             const int32_t *output_counts, const uint32_t *row_tokens, float repetition, float frequency,
                             float presence, float temperature, float min_p, uint32_t top_k, float top_p, float *stats,
                             uint32_t *cand_n, uint32_t *cand_id, float *cand_val, const uint32_t *scratch) { PDL_ENTRY();
    __shared__ float sv[DSPARK_SAMPLE_THREADS];
    __shared__ uint32_t si[DSPARK_SAMPLE_THREADS];
    __shared__ unsigned long long hist[257];
    __shared__ uint32_t word[10];
    __shared__ DsparkCand cand;
    const uint32_t r = blockIdx.x;
    const float *src = src_all + (uint64_t)r * vocab;
    float *dst = dst_all + (uint64_t)r * vocab;
    const bool penalize = repetition != 1.0f || frequency != 0.0f || presence != 0.0f;
    const bool greedy = temperature == 0.0f;
    const DsparkChain ch = {prompt_mask, output_counts, row_tokens, repetition, frequency, presence, temperature, r, penalize, greedy};

    if (cand_n) {
        if (!greedy && top_k != 0 && top_k <= DSPARK_TOPK_MAX && top_k < vocab &&
            dspark_sample_topk(vocab, min_p, top_k, top_p, stats, cand_n, cand_id, cand_val, scratch, &cand, sv, si, hist, word))
            return;
        if (threadIdx.x == 0) cand_n[r] = DSPARK_CAND_OVERFLOW;
        __syncthreads();
    }

    float mx = -INFINITY;
    for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS) {
        const float x = dspark_chain_logit(ch, src[v], v);
        dst[v] = x;
        mx = fmaxf(mx, x);
    }
    mx = dspark_block_max(mx, sv);

    if (!greedy && min_p != 0.0f) {
        const float threshold = mx + logf(min_p);
        for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS)
            if (dst[v] < threshold) dst[v] = -INFINITY;
        __syncthreads();
    }
    if (!greedy && top_k != 0 && top_k < vocab) {
        // The k-th largest value; ties with it are kept.
        const uint32_t key = dspark_select(dst, vocab, false, 0.f, 0.f, top_k, hist, word);
        for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS)
            if (dspark_sort_key(dst[v]) < key) dst[v] = -INFINITY;
        __syncthreads();
    }
    if (!greedy && top_p < 1.0f) {
        // A token stays while the probability mass of the strictly larger
        // tokens is below top_p (ascending cumulative mass > 1 - top_p).
        float sum = 0.f;
        for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS) sum += expf(dst[v] - mx);
        sum = dspark_block_sum(sum, sv);
        const unsigned long long limit = (unsigned long long)((double)top_p * 1099511627776.0);
        const uint32_t key = dspark_select(dst, vocab, true, mx, 1.0f / sum, limit, hist, word);
        for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS)
            if (dspark_sort_key(dst[v]) < key) dst[v] = -INFINITY;
        __syncthreads();
    }

    float best = -INFINITY, sum = 0.f;
    uint32_t best_i = 0xffffffffu;
    for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS) {
        const float x = dst[v];
        dspark_take_max(best, best_i, x, v);
        sum += expf(x - mx);
    }
    sum = dspark_block_sum(sum, sv);
    dspark_block_argmax(best, best_i, sv, si);
    if (threadIdx.x == 0) {
        stats[r * 4 + 0] = best;
        stats[r * 4 + 1] = best + logf(sum);
        ((uint32_t *)stats)[r * 4 + 2] = best_i;
        stats[r * 4 + 3] = 0.f;
    }
}

// Samples one token per processed row: argmax at temperature 0, otherwise
// argmax of logit + Gumbel(seed, pos0 + row, token). A row that the process
// kernel left as a candidate list (cand_n[row] != DSPARK_CAND_OVERFLOW) is
// drawn from its candidates; every other token of it is -inf.
KERNEL dspark_sample_draw(const float *logits, uint32_t vocab, float temperature, uint32_t seed_lo, uint32_t seed_hi,
                          uint32_t pos0, uint32_t *out, const uint32_t *cand_n, const uint32_t *cand_id, const float *cand_val) { PDL_ENTRY();
    __shared__ float sv[DSPARK_SAMPLE_THREADS];
    __shared__ uint32_t si[DSPARK_SAMPLE_THREADS];
    const uint32_t r = blockIdx.x;
    const float *row = logits + (uint64_t)r * vocab;
    float best = -INFINITY;
    uint32_t best_i = 0xffffffffu;
    if (cand_n && cand_n[r] != DSPARK_CAND_OVERFLOW) {
        for (uint32_t j = threadIdx.x; j < cand_n[r]; j += DSPARK_SAMPLE_THREADS) {
            const uint32_t v = cand_id[(uint64_t)r * DSPARK_CAND_CAP + j];
            const float x = cand_val[(uint64_t)r * DSPARK_CAND_CAP + j] + dspark_gumbel(seed_lo, seed_hi, pos0 + r, v);
            dspark_take_max(best, best_i, x, v);
        }
    } else {
        for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS) {
            float x = row[v];
            if (temperature != 0.f && x != -INFINITY) x += dspark_gumbel(seed_lo, seed_hi, pos0 + r, v);
            dspark_take_max(best, best_i, x, v);
        }
    }
    dspark_block_argmax(best, best_i, sv, si);
    if (threadIdx.x == 0) out[r] = best_i;
}

// Draws one token per row from softmax(logits[row] / temperature) with the
// draft noise stream; row r is draft step r for the token after position pos0 + r.
KERNEL dspark_sample_draft(const float *logits, uint32_t vocab, float temperature, uint32_t seed_lo, uint32_t seed_hi,
                           uint32_t pos0, uint32_t *out) { PDL_ENTRY();
    __shared__ float sv[DSPARK_SAMPLE_THREADS];
    __shared__ uint32_t si[DSPARK_SAMPLE_THREADS];
    const uint32_t r = blockIdx.x;
    const float *row = logits + (uint64_t)r * vocab;
    const DsparkDraw draw = {seed_lo, seed_hi ^ r, pos0 + r + DSPARK_DRAFT_SALT, temperature};
    float best = -INFINITY;
    uint32_t best_i = 0xffffffffu;
    for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS) dspark_take_max(best, best_i, dspark_draw_key(row[v], draw, v), v);
    dspark_block_argmax(best, best_i, sv, si);
    if (threadIdx.x == 0) out[r] = best_i;
}

// The n largest log-probabilities of one row plus the log-probability and
// rank of `token`. out_ids[n], out_logprobs[n + 1] (last = token's), out_rank[1].
KERNEL dspark_sample_topn(const float *row, uint32_t vocab, uint32_t n, uint32_t token, uint32_t *out_ids,
                          float *out_logprobs, uint32_t *out_rank) { PDL_ENTRY();
    __shared__ float sv[DSPARK_SAMPLE_THREADS];
    __shared__ uint32_t si[DSPARK_SAMPLE_THREADS];
    float mx = -INFINITY;
    for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS) mx = fmaxf(mx, row[v]);
    mx = dspark_block_max(mx, sv);
    float sum = 0.f;
    for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS) sum += expf(row[v] - mx);
    const float lse = logf(dspark_block_sum(sum, sv));
    const float tok = row[token];
    uint32_t rank = 0;
    for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS) rank += row[v] >= tok;
    sv[threadIdx.x] = (float)rank;
    __syncthreads();
    for (uint32_t step = DSPARK_SAMPLE_THREADS / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) sv[threadIdx.x] += sv[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_rank[0] = (uint32_t)sv[0];
        out_logprobs[n] = tok - mx - lse;
    }
    __syncthreads();
    // Selection in descending (value, ascending id) order.
    float last = INFINITY;
    uint32_t last_i = 0;
    for (uint32_t i = 0; i < n; ++i) {
        float best = -INFINITY;
        uint32_t best_i = 0xffffffffu;
        for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS) {
            const float x = row[v];
            const bool after = i == 0 || x < last || (x == last && v > last_i);
            if (after) dspark_take_max(best, best_i, x, v);
        }
        dspark_block_argmax(best, best_i, sv, si);
        last = best;
        last_i = best_i;
        if (threadIdx.x == 0) {
            out_ids[i] = best_i;
            out_logprobs[i] = best - mx - lse;
        }
    }
}

// Speculative verification of n drafted tokens against n + 1 processed target
// rows. Row i is the target distribution p_i of the token after draft i (the
// anchor for i = 0); q_i is the draft distribution softmax(q_logits[i] / T).
//   T = 0: accept d_i while it equals argmax p_i.
//   T > 0: accept d_i while log p_i(d_i) > log u_i + log q_i(d_i), u_i uniform
//          from the acceptance stream of position pos0 + i.
// result[0] = number of accepted tokens k. One warp. A target row held as a
// candidate list (cand_n[k] != DSPARK_CAND_OVERFLOW) has -inf outside it.
KERNEL dspark_verify_decide(const float *target, const float *q_logits, uint32_t vocab, const uint32_t *draft, uint32_t n,
                            const float *t_stats, const float *q_stats, float temperature, uint32_t seed_lo,
                            uint32_t seed_hi, uint32_t pos0, uint32_t *result, const uint32_t *cand_n,
                            const uint32_t *cand_id, const float *cand_val) { PDL_ENTRY();
    uint32_t k = 0;
    for (; k < n; ++k) {
        const uint32_t d = draft[k];
        if (d >= vocab) break;
        if (temperature == 0.f) {
            if (((const uint32_t *)t_stats)[k * 4 + 2] != d) break;
            continue;
        }
        float tv;
        if (cand_n && cand_n[k] != DSPARK_CAND_OVERFLOW) {
            tv = -INFINITY;
            for (uint32_t j = threadIdx.x; j < cand_n[k]; j += 32)
                if (cand_id[(uint64_t)k * DSPARK_CAND_CAP + j] == d) tv = cand_val[(uint64_t)k * DSPARK_CAND_CAP + j];
            for (int off = 16; off > 0; off >>= 1) tv = fmaxf(tv, __shfl_xor_sync(0xffffffffu, tv, off));
        } else {
            tv = target[(uint64_t)k * vocab + d];
        }
        const float lp = tv - t_stats[k * 4 + 1];
        const float lq = q_logits[(uint64_t)k * vocab + d] / temperature - q_stats[k * 4 + 1];
        const float u = dspark_uniform(dspark_hash(seed_lo, seed_hi, pos0 + k, 0u, DSPARK_ACCEPT_DOMAIN));
        if (!(lp > logf(u) + lq)) break;
    }
    if (threadIdx.x == 0) result[0] = k;
}

// Token emitted after the accepted prefix, from row k = result[0]:
//   T = 0:          argmax p_k;
//   k = n (bonus):  a sample of p_k;
//   k < n:          a sample of normalize(max(p_k - q_k, 0)), drawn as the
//                   argmax of log p + log1p(-q / p) + Gumbel noise.
// The noise is the target stream of position pos0 + k. result[1] = token.
// One block of 1024 threads.
KERNEL dspark_verify_emit(const float *target, const float *q_logits, uint32_t vocab, uint32_t n, const float *t_stats,
                          const float *q_stats, float temperature, uint32_t seed_lo, uint32_t seed_hi, uint32_t pos0,
                          uint32_t *result, const uint32_t *cand_n, const uint32_t *cand_id, const float *cand_val) { PDL_ENTRY();
    __shared__ float sv[DSPARK_SAMPLE_THREADS];
    __shared__ uint32_t si[DSPARK_SAMPLE_THREADS];
    const uint32_t k = result[0];
    if (temperature == 0.f) {
        if (threadIdx.x == 0) result[1] = ((const uint32_t *)t_stats)[k * 4 + 2];
        return;
    }
    const float *p_row = target + (uint64_t)k * vocab;
    const float *q_row = q_logits + (uint64_t)k * vocab;
    const float p_lse = t_stats[k * 4 + 1];
    const float q_lse = k < n ? q_stats[k * 4 + 1] : 0.f;
    float best = -INFINITY;
    uint32_t best_i = 0xffffffffu;
    if (cand_n && cand_n[k] != DSPARK_CAND_OVERFLOW) {
        // Candidate list: the residual has support only on the target's candidates.
        for (uint32_t j = threadIdx.x; j < cand_n[k]; j += DSPARK_SAMPLE_THREADS) {
            const uint32_t v = cand_id[(uint64_t)k * DSPARK_CAND_CAP + j];
            float x = cand_val[(uint64_t)k * DSPARK_CAND_CAP + j];
            if (k < n) {
                const float lp = x - p_lse;
                const float lq = q_row[v] / temperature - q_lse;
                const float ratio = expf(lq - lp);
                x = ratio < 1.0f ? lp + log1pf(-ratio) : -INFINITY;
            }
            if (x != -INFINITY) x += dspark_gumbel(seed_lo, seed_hi, pos0 + k, v);
            dspark_take_max(best, best_i, x, v);
        }
        dspark_block_argmax(best, best_i, sv, si);
        // An empty residual selects token 0, as the scan of the full row does.
        if (threadIdx.x == 0) result[1] = best == -INFINITY ? 0u : best_i;
        return;
    }
    for (uint32_t v = threadIdx.x; v < vocab; v += DSPARK_SAMPLE_THREADS) {
        float x = p_row[v];
        if (k < n) {
            const float lp = x - p_lse;
            const float lq = q_row[v] / temperature - q_lse;
            const float ratio = expf(lq - lp);
            x = ratio < 1.0f ? lp + log1pf(-ratio) : -INFINITY;
        }
        if (x != -INFINITY) x += dspark_gumbel(seed_lo, seed_hi, pos0 + k, v);
        dspark_take_max(best, best_i, x, v);
    }
    dspark_block_argmax(best, best_i, sv, si);
    if (threadIdx.x == 0) result[1] = best_i;
}

// Sequential read of `words_per_block` 64-bit words per block, 16 bytes per
// thread and step: the memory-rate reference of the benchmark.
KERNEL dspark_bench_read(const uint64_t *buf, uint64_t words_per_block, uint64_t *out) { PDL_ENTRY();
    __shared__ uint64_t part[1024];
    const uint64_t *p = buf + (uint64_t)blockIdx.x * words_per_block;
    uint64_t acc = 0;
    for (uint64_t i = (uint64_t)threadIdx.x * 2; i + 1 < words_per_block; i += (uint64_t)blockDim.x * 2) acc += p[i] + p[i + 1];
    part[threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t sum = 0;
        for (uint32_t t = 0; t < blockDim.x; ++t) sum += part[t];
        out[blockIdx.x] = sum;
    }
}
