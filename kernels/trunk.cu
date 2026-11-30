// Trunk kernels: everything of the forward pass that is neither attention nor
// MoE. Plain tier: each kernel is a direct transcription of the model math
// (fp32 arithmetic, one rounding to the storage type per output), written for
// clarity. One block handles one token row; a thread owns the elements
// d = tid, tid + TRUNK_THREADS, ...
#define TRUNK_THREADS 256
#define TRUNK_D 2304

__device__ __forceinline__ float trunk_bf(const bf16 *p, uint64_t i) { return __bfloat162float(p[i]); }

// Sum of one value per thread over the whole block. `scratch` holds
// TRUNK_THREADS floats of shared memory.
__device__ __forceinline__ float trunk_block_sum(float v, float *scratch) {
    scratch[threadIdx.x] = v;
    __syncthreads();
    for (uint32_t step = TRUNK_THREADS / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) scratch[threadIdx.x] += scratch[threadIdx.x + step];
        __syncthreads();
    }
    float total = scratch[0];
    __syncthreads();
    return total;
}

// Sums of N values per thread over the block (TRUNK_THREADS threads): warp
// shuffles, then the 8 warp sums in order. One barrier instead of a tree of
// them. `scratch` holds 8 * N floats of shared memory; all threads get the sums.
template <int N>
__device__ __forceinline__ void trunk_block_sums(float v[N], float *scratch) {
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = 0; i < N; ++i) {
        for (int o = 16; o > 0; o >>= 1) v[i] += __shfl_xor_sync(0xffffffffu, v[i], o);
        if (lane == 0) scratch[warp * N + i] = v[i];
    }
    __syncthreads();
    for (int i = 0; i < N; ++i) {
        float s = scratch[i];
        for (int w = 1; w < TRUNK_THREADS / 32; ++w) s += scratch[w * N + i];
        v[i] = s;
    }
    __syncthreads();
}

// out[t] = rms_norm(embed[ids[t]]) * w
KERNEL trunk_embed_norm(const uint32_t *ids, const bf16 *embed, const bf16 *w, bf16 *out, float eps) { PDL_ENTRY();
    __shared__ float scratch[TRUNK_THREADS];
    const uint64_t t = blockIdx.x;
    const bf16 *x = embed + (uint64_t)ids[t] * TRUNK_D;
    float ss = 0.f;
    for (uint32_t d = threadIdx.x; d < TRUNK_D; d += TRUNK_THREADS) {
        float v = trunk_bf(x, d);
        ss += v * v;
    }
    const float rstd = rsqrt_approx(trunk_block_sum(ss, scratch) / TRUNK_D + eps);
    for (uint32_t d = threadIdx.x; d < TRUNK_D; d += TRUNK_THREADS) {
        out[t * TRUNK_D + d] = __float2bfloat16((trunk_bf(x, d) * rstd) * trunk_bf(w, d));
    }
}

// out[t] = rms_norm(x[t]) * w
KERNEL trunk_rms_norm(const bf16 *x_all, const bf16 *w, bf16 *out, float eps) { PDL_ENTRY();
    __shared__ float scratch[TRUNK_THREADS];
    const uint64_t t = blockIdx.x;
    const bf16 *x = x_all + t * TRUNK_D;
    float ss = 0.f;
    for (uint32_t d = threadIdx.x; d < TRUNK_D; d += TRUNK_THREADS) {
        float v = trunk_bf(x, d);
        ss += v * v;
    }
    const float rstd = rsqrt_approx(trunk_block_sum(ss, scratch) / TRUNK_D + eps);
    for (uint32_t d = threadIdx.x; d < TRUNK_D; d += TRUNK_THREADS) {
        out[t * TRUNK_D + d] = __float2bfloat16((trunk_bf(x, d) * rstd) * trunk_bf(w, d));
    }
}

// Block attention residual. For token t (blockIdx.y) and pseudo-query q
// (blockIdx.x): softmax-weighted mix of up to four stored blocks and the
// running block `last` (+ `addend`, summed in fp32). Sources are scored by
// (query . x) * rsqrt(mean(x^2) + eps) and enter the mix RMS-normalized.
// With `normw` the mix goes through an RMSNorm and is stored as bf16
// [Q, T, D]; without it the fp32 mix is stored as float [Q, T, D].
#define MIX_MAX_SOURCES 5
KERNEL trunk_attn_res(const bf16 *s0, const bf16 *s1, const bf16 *s2, const bf16 *s3, uint32_t n_stack,
                      const bf16 *last, const bf16 *addend, const float *queries, const bf16 *normw,
                      void *out, uint32_t T, float eps, float norm_eps) { PDL_ENTRY();
    __shared__ float scratch[8 * 2 * MIX_MAX_SOURCES];
    constexpr int PER = TRUNK_D / TRUNK_THREADS;
    const uint32_t q = blockIdx.x;
    const uint64_t row = (uint64_t)blockIdx.y * TRUNK_D;
    const bf16 *src[MIX_MAX_SOURCES] = {s0, s1, s2, s3, nullptr};
    src[n_stack] = last;
    const uint32_t n_src = n_stack + 1;
    const float *qv = queries + (uint64_t)q * TRUNK_D;

    // All sources in registers, one pass for every sum of squares and dot product.
    float xs[MIX_MAX_SOURCES][PER];
    float sums[2 * MIX_MAX_SOURCES];
    for (int n = 0; n < 2 * MIX_MAX_SOURCES; ++n) sums[n] = 0.f;
    float qr[PER];
    for (int i = 0; i < PER; ++i) qr[i] = qv[threadIdx.x + i * TRUNK_THREADS];
    for (uint32_t n = 0; n < MIX_MAX_SOURCES; ++n) {
        if (n >= n_src) break;
        for (int i = 0; i < PER; ++i) {
            const uint32_t dd = threadIdx.x + i * TRUNK_THREADS;
            float x = trunk_bf(src[n], row + dd);
            if (n == n_stack && addend) x = x + trunk_bf(addend, row + dd);
            xs[n][i] = x;
            sums[2 * n] += x * x;
            sums[2 * n + 1] += qr[i] * x;
        }
    }
    trunk_block_sums<2 * MIX_MAX_SOURCES>(sums, scratch);
    float prob[MIX_MAX_SOURCES];
    float inv_rms[MIX_MAX_SOURCES];
    float max_logit = -INFINITY;
    for (uint32_t n = 0; n < n_src; ++n) {
        inv_rms[n] = rsqrt_approx(fmaf(sums[2 * n], 1.0f / TRUNK_D, eps));
        prob[n] = sums[2 * n + 1] * inv_rms[n];
        max_logit = fmaxf(max_logit, prob[n]);
    }
    float sum = 0.f;
    for (uint32_t n = 0; n < n_src; ++n) {
        prob[n] = expf(prob[n] - max_logit);
        sum += prob[n];
    }
    const float inv_sum = 1.0f / sum;
    for (uint32_t n = 0; n < n_src; ++n) prob[n] *= inv_rms[n];

    float acc[PER];
    float ss[1] = {0.f};
    for (int i = 0; i < PER; ++i) {
        float a = 0.f;
        for (uint32_t n = 0; n < MIX_MAX_SOURCES; ++n) {
            if (n >= n_src) break;
            a = fmaf(prob[n], xs[n][i], a);
        }
        a *= inv_sum;
        acc[i] = a;
        ss[0] += a * a;
    }
    const uint64_t dst = ((uint64_t)q * T + blockIdx.y) * TRUNK_D;
    if (normw) {
        trunk_block_sums<1>(ss, scratch);
        const float rstd = rsqrt_approx(ss[0] / TRUNK_D + norm_eps);
        const bf16 *w = normw + (uint64_t)q * TRUNK_D;
        for (int i = 0; i < PER; ++i) {
            const uint32_t dd = threadIdx.x + i * TRUNK_THREADS;
            ((bf16 *)out)[dst + dd] = __float2bfloat16((acc[i] * rstd) * trunk_bf(w, dd));
        }
    } else {
        for (int i = 0; i < PER; ++i) ((float *)out)[dst + threadIdx.x + i * TRUNK_THREADS] = acc[i];
    }
}

// Loop message controller, one stream, in three steps around two tensor-core
// products (rank-64 projection of the pair, then gain and forget):
//   pair = bf16([rms(dest), rms(message)])                    [2D]
//   h    = bf16(down . pair)                                  [rank]
//   x    = (1 - tanh(forget . h)) * dest + tanh(gain . h) * message
//   out  = bf16(rms_norm(x) * normw)
KERNEL trunk_blend_pair(const float *dest_all, const float *msg_all, bf16 *pair_all, float eps) { PDL_ENTRY();
    __shared__ float scratch[TRUNK_THREADS];
    const uint64_t row = (uint64_t)blockIdx.x * TRUNK_D;
    const float *dest = dest_all + row;
    const float *msg = msg_all + row;
    bf16 *pair = pair_all + 2 * row;
    float sd = 0.f, sm = 0.f;
    for (uint32_t d = threadIdx.x; d < TRUNK_D; d += TRUNK_THREADS) {
        sd += dest[d] * dest[d];
        sm += msg[d] * msg[d];
    }
    const float rd = rsqrt_approx(trunk_block_sum(sd, scratch) / TRUNK_D + eps);
    const float rm = rsqrt_approx(trunk_block_sum(sm, scratch) / TRUNK_D + eps);
    for (uint32_t d = threadIdx.x; d < TRUNK_D; d += TRUNK_THREADS) {
        pair[d] = __float2bfloat16(dest[d] * rd);
        pair[TRUNK_D + d] = __float2bfloat16(msg[d] * rm);
    }
}

KERNEL trunk_blend_final(const float *dest_all, const float *msg_all, const float *gain_all, const float *forget_all,
                         const bf16 *normw, bf16 *out, float norm_eps) { PDL_ENTRY();
    __shared__ float scratch[TRUNK_THREADS];
    const uint64_t row = (uint64_t)blockIdx.x * TRUNK_D;
    float xs[TRUNK_D / TRUNK_THREADS];
    float ss = 0.f;
    uint32_t i = 0;
    for (uint32_t d = threadIdx.x; d < TRUNK_D; d += TRUNK_THREADS, ++i) {
        const float x = (1.0f - tanhf(forget_all[row + d])) * dest_all[row + d] + tanhf(gain_all[row + d]) * msg_all[row + d];
        xs[i] = x;
        ss += x * x;
    }
    const float rstd = rsqrt_approx(trunk_block_sum(ss, scratch) / TRUNK_D + norm_eps);
    i = 0;
    for (uint32_t d = threadIdx.x; d < TRUNK_D; d += TRUNK_THREADS, ++i) {
        out[row + d] = __float2bfloat16((xs[i] * rstd) * trunk_bf(normw, d));
    }
}

// Causal depthwise short convolution over the hidden stream (4 taps, oldest
// first) plus the optional residual update:
//   y   = bf16((sum_k w[c,k] * x[t-3+k] + x[t]) * 5^-0.5)
//   out = addend ? bf16((res + addend) + y) : y
// Rows are consecutive positions pos0.. of one sequence. Taps before the
// first row come from `ring`, which holds the conv inputs of earlier
// positions at index (position % SCONV_RING); taps before position 0 are zero.
// The ring is read-only here; trunk_ring_store appends afterwards.
#define SCONV_RING 16
KERNEL trunk_sconv(const bf16 *x, const bf16 *ring, const bf16 *w, const bf16 *res, const bf16 *addend,
                   bf16 *out, uint32_t pos0, float scale) { PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint64_t row = (uint64_t)t * TRUNK_D;
    // grid.y splits the channels: one channel per thread when it is D / 256.
    for (uint32_t c = blockIdx.y * blockDim.x + threadIdx.x; c < TRUNK_D; c += gridDim.y * blockDim.x) {
        float acc = 0.f;
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t lag = 3 - k;
            float tap = 0.f;
            if (t >= lag) {
                tap = trunk_bf(x, row - (uint64_t)lag * TRUNK_D + c);
            } else if (pos0 + t >= lag) {
                tap = trunk_bf(ring, (uint64_t)((pos0 + t - lag) % SCONV_RING) * TRUNK_D + c);
            }
            acc = fmaf(tap, trunk_bf(w, (uint64_t)c * 4 + k), acc);
        }
        bf16 y = __float2bfloat16((acc + trunk_bf(x, row + c)) * scale);
        if (addend) {
            float base = trunk_bf(addend, row + c);
            if (res) base = trunk_bf(res, row + c) + base;
            y = __float2bfloat16(base + __bfloat162float(y));
        }
        out[row + c] = y;
    }
}

// Appends the last rows of a forward to a position-indexed ring of
// `ring_len` rows (only the newest ring_len rows are kept).
KERNEL trunk_ring_store(const bf16 *x, bf16 *ring, uint32_t pos0, uint32_t T, uint32_t ring_len) { PDL_ENTRY();
    const uint32_t first = T > ring_len ? T - ring_len : 0;
    const uint32_t t = first + blockIdx.x;
    if (t >= T) return;
    const uint64_t src = (uint64_t)t * TRUNK_D;
    const uint64_t dst = (uint64_t)((pos0 + t) % ring_len) * TRUNK_D;
    for (uint32_t c = threadIdx.x; c < TRUNK_D; c += TRUNK_THREADS) ring[dst + c] = x[src + c];
}

// Output head: logits[t][v] = cap * tanh((h[t] . unembed[v]) / cap), fp32.
// One thread per vocabulary row; blockIdx.y selects the token row.
KERNEL trunk_unembed(const bf16 *h_all, const bf16 *unembed, float *out, uint32_t n_vocab, float cap) { PDL_ENTRY();
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n_vocab) return;
    const bf16 *h = h_all + (uint64_t)blockIdx.y * TRUNK_D;
    const bf16 *w = unembed + (uint64_t)v * TRUNK_D;
    float acc = 0.f;
    for (uint32_t d = 0; d < TRUNK_D; ++d) acc = fmaf(trunk_bf(h, d), trunk_bf(w, d), acc);
    out[(uint64_t)blockIdx.y * n_vocab + v] = tanhf(acc / cap) * cap;
}

// In-place soft cap of fp32 logits: x = cap * tanh(x / cap).
KERNEL trunk_softcap(float *x, uint64_t n, float cap) { PDL_ENTRY();
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}
