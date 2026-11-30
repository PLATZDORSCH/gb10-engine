// Kernels that depend on the model's dimensions. Included once per model by
// kernels/qwen.cu with these macros defined (and undefined afterwards):
//   QWK(name)    kernel name with the model prefix
//   QW_D         hidden size
//   QW_HEADS, QW_KV_HEADS   full-attention query / KV heads (QW_GQA per KV head)
//   QW_CONV, QW_KEY_DIM     DeltaNet conv channels (q|k|v) and q (= k) width
//   QW_K_HEADS, QW_V_HEADS  DeltaNet key / value heads
//   QW_VHEAD(kh, r)         r-th value head that reads key head kh
//   QWNS         namespace of the instance
//   QW_ACT       activation storage type (bf16 rounds like the HF reference,
//                float keeps fp32 activations like ggml)
//   QW_KV        KV cache and attention query type (bf16 or __half)
//   QW_NW, QW_NW_ADD  RMSNorm weight type and the constant added to it
//   QW_PW        type of the DeltaNet conv weights and dt_bias
//   QW_GGML      1: ggml semantics (L2 norm with max(sum, eps^2), stored
//                ssm_a = -exp(A_log)), 0: HF semantics
// Head dims (QW_HEAD_DIM, QW_HD, QW_ROT) are common to all models.
#define QW_GQA (QW_HEADS / QW_KV_HEADS)
#define QW_V_PER_K (QW_V_HEADS / QW_K_HEADS)
#define QR(x) qw_rnd<act_t>(x)

namespace QWNS {
typedef QW_ACT act_t;
typedef QW_KV kv_t;
typedef QW_NW nw_t;
typedef QW_PW pw_t;
static_assert(sizeof(kv_t) == 2, "attention kernels load 8 cache values per 16 bytes");

// out[t] = embed[ids[t]]
KERNEL QWK(embed)(const uint32_t *ids, const act_t *table, act_t *out) { PDL_ENTRY();
    const uint64_t t = blockIdx.x;
    const uint4 *src = (const uint4 *)(table + (uint64_t)ids[t] * QW_D);
    uint4 *dst = (uint4 *)(out + t * QW_D);
    for (uint32_t i = threadIdx.x; i < QW_D * sizeof(act_t) / 16; i += blockDim.x) dst[i] = src[i];
}

// Residual update and RMSNorm of one row (weights stored as w with scale 1 + w):
//   if delta: x = bf16(x + delta)
//   out = bf16(x * rsqrt(mean(x^2) + eps) * (1 + w))
KERNEL QWK(add_rmsnorm)(act_t *x_all, const act_t *delta_all, const nw_t *w, act_t *out_all, float eps) { PDL_ENTRY();
    __shared__ float scratch[32];
    const uint64_t row = (uint64_t)blockIdx.x * QW_D;
    act_t *x = x_all + row;
    float v[QW_D / QW_THREADS];
    float ss = 0.f;
    for (uint32_t i = 0; i < QW_D / QW_THREADS; ++i) {
        const uint32_t d = threadIdx.x + i * QW_THREADS;
        float a = qw_f(x[d]);
        if (delta_all) {
            a = QR(a + qw_f(delta_all[row + d]));
            x[d] = qw_cv<act_t>(a);
        }
        v[i] = a;
        ss += a * a;
    }
    const float rstd = rsqrtf(qw_block_sum(ss, scratch) / QW_D + eps);
    for (uint32_t i = 0; i < QW_D / QW_THREADS; ++i) {
        const uint32_t d = threadIdx.x + i * QW_THREADS;
        out_all[row + d] = qw_cv<act_t>((v[i] * rstd) * (QW_NW_ADD + qw_f(w[d])));
    }
}

// act = bf16(bf16(silu(gate)) * up), gate and up of shape [T, n].
KERNEL QWK(silu_mul)(const act_t *gate, const act_t *up, act_t *out, uint64_t n) { PDL_ENTRY();
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = qw_cv<act_t>(QR(qw_silu(qw_f(gate[i]))) * qw_f(up[i]));
}

// Gated RMSNorm of one (row, value head), weight fp32:
//   out = bf16(w * bf16(x * rsqrt(mean(x^2) + eps)) * silu(z))
// Grid T * 32; 128 threads.
KERNEL QWK(gdn_norm)(const act_t *x_all, const act_t *z_all, const float *w, act_t *out, float eps) { PDL_ENTRY();
    __shared__ float scratch[32];
    const uint64_t base = (uint64_t)blockIdx.x * QW_HD;
    const uint32_t d = threadIdx.x;
    const float x = qw_f(x_all[base + d]);
    const float rstd = rsqrtf(qw_block_sum(x * x, scratch) / QW_HD + eps);
    const float y = (w[d] * QR(x * rstd)) * qw_silu(qw_f(z_all[base + d]));
    out[base + d] = qw_cv<act_t>(y);
}

// ------------------------------------------------------------ full attention

// Prepares the attention operands of `T` rows at positions pos0..:
//   q_proj [T][16][512] = per head 256 query values then 256 gate values;
//   query and key get a per-head RMSNorm (scale 1 + w) and rotary embedding
//   on their first 64 dimensions (rotate-half convention, theta 1e7, cos and
//   sin rounded to bf16 as the reference does); values are copied.
// Grid (T, 16 + 4 + 4): query heads, key heads, value heads; 256 threads.
KERNEL QWK(attn_prep)(const act_t *qp, const act_t *kp, const act_t *vp, const nw_t *qnw, const nw_t *knw,
                      kv_t *q_out, act_t *gate_out, kv_t *k_cache, kv_t *v_cache, uint32_t pos0_arg, float eps,
                      const uint32_t *posp) { PDL_ENTRY();
    // With posp the first position is read from device memory (graph replays).
    const uint32_t pos0 = posp ? *posp : pos0_arg;
    __shared__ float scratch[32];
    __shared__ float rowv[QW_HEAD_DIM];
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const uint32_t pos = pos0 + t;
    if (h >= QW_HEADS + QW_KV_HEADS) {
        const uint32_t kvh = h - QW_HEADS - QW_KV_HEADS;
        v_cache[((uint64_t)pos * QW_KV_HEADS + kvh) * QW_HEAD_DIM + d] = qw_cv<kv_t>(qw_f(vp[((uint64_t)t * QW_KV_HEADS + kvh) * QW_HEAD_DIM + d]));
        return;
    }
    const bool is_q = h < QW_HEADS;
    const uint32_t head = is_q ? h : h - QW_HEADS;
    const act_t *src = is_q ? qp + ((uint64_t)t * QW_HEADS + head) * 2 * QW_HEAD_DIM
                           : kp + ((uint64_t)t * QW_KV_HEADS + head) * QW_HEAD_DIM;
    if (is_q) gate_out[((uint64_t)t * QW_HEADS + head) * QW_HEAD_DIM + d] = src[QW_HEAD_DIM + d];
    const float x = qw_f(src[d]);
    const float rstd = rsqrtf(qw_block_sum(x * x, scratch) / QW_HEAD_DIM + eps);
    const float n = QR((x * rstd) * (QW_NW_ADD + qw_f((is_q ? qnw : knw)[d])));
    rowv[d] = n;
    __syncthreads();
    float y = n;
    if (d < QW_ROT) {
        const uint32_t i = d % (QW_ROT / 2);
        const float inv_freq = 1.0f / powf(10000000.0f, (float)(2 * i) / (float)QW_ROT);
        const float freq = inv_freq * (float)pos;
        const float c = QR(cosf(freq)), s = QR(sinf(freq));
        const float rot = d < QW_ROT / 2 ? -rowv[d + QW_ROT / 2] : rowv[d - QW_ROT / 2];
        y = QR(QR(n * c) + QR(rot * s));
    }
    if (is_q) {
        q_out[((uint64_t)t * QW_HEADS + head) * QW_HEAD_DIM + d] = qw_cv<kv_t>(y);
    } else {
        k_cache[((uint64_t)pos * QW_KV_HEADS + head) * QW_HEAD_DIM + d] = qw_cv<kv_t>(y);
    }
}

// Causal attention partials. Grid (4 KV heads, T rows, splits); 4 warps per
// block, each warp an independent partial over every (4 * splits)-th key of
// the row's visible range [0, pos0 + t]. A warp serves the 4 query heads of
// its KV head; lane l holds dimensions 8l..8l+7. Scores are fp32 (scale 1/16).
// part_o [P][T][16][256] fp32, part_ml [P][T][16][2] (running max, sum).
KERNEL QWK(attn)(const kv_t *q, const kv_t *k_cache, const kv_t *v_cache, float *part_o, float *part_ml,
                 uint32_t pos0_arg, uint32_t T, float scale, const uint32_t *posp) { PDL_ENTRY();
    const uint32_t kvh = blockIdx.x, t = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // With posp (graph replays) the grid has the maximum number of splits and
    // the split count follows from the position as on the host:
    // clamp((keys + 1023) / 1024, 1, 32).
    const uint32_t pos0 = posp ? *posp : pos0_arg;
    const uint32_t splits = posp ? qw_attn_splits(pos0 + T) : gridDim.z;
    if (blockIdx.z >= splits) return;
    const uint32_t part = blockIdx.z * 4 + warp, n_parts = splits * 4;
    const uint32_t n_keys = pos0 + t + 1;
    float qv[QW_GQA][8], acc[QW_GQA][8], m[QW_GQA], l[QW_GQA];
    for (int g = 0; g < QW_GQA; ++g) {
        const uint4 raw = *(const uint4 *)(q + (((uint64_t)t * QW_HEADS + kvh * QW_GQA + g) * QW_HEAD_DIM + lane * 8));
        const kv_t *p = (const kv_t *)&raw;
        for (int i = 0; i < 8; ++i) {
            qv[g][i] = qw_f(p[i]) * scale;
            acc[g][i] = 0.f;
        }
        m[g] = -INFINITY;
        l[g] = 0.f;
    }
    for (uint32_t key = part; key < n_keys; key += n_parts) {
        const uint64_t off = ((uint64_t)key * QW_KV_HEADS + kvh) * QW_HEAD_DIM + lane * 8;
        const uint4 kr = *(const uint4 *)(k_cache + off);
        const uint4 vr = *(const uint4 *)(v_cache + off);
        const kv_t *kp = (const kv_t *)&kr;
        const kv_t *vp = (const kv_t *)&vr;
        float kf[8], vf[8];
        for (int i = 0; i < 8; ++i) {
            kf[i] = qw_f(kp[i]);
            vf[i] = qw_f(vp[i]);
        }
        for (int g = 0; g < QW_GQA; ++g) {
            float s = 0.f;
            for (int i = 0; i < 8; ++i) s = fmaf(qv[g][i], kf[i], s);
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const float m_new = fmaxf(m[g], s);
            const float alpha = expf(m[g] - m_new);
            const float p = expf(s - m_new);
            l[g] = l[g] * alpha + p;
            for (int i = 0; i < 8; ++i) acc[g][i] = fmaf(p, vf[i], acc[g][i] * alpha);
            m[g] = m_new;
        }
    }
    for (int g = 0; g < QW_GQA; ++g) {
        const uint64_t base = ((uint64_t)part * T + t) * QW_HEADS + kvh * QW_GQA + g;
        float *o = part_o + base * QW_HEAD_DIM + lane * 8;
        for (int i = 0; i < 8; ++i) o[i] = acc[g][i];
        if (lane == 0) {
            part_ml[base * 2] = m[g];
            part_ml[base * 2 + 1] = l[g];
        }
    }
}

// Merges the partials and applies the output gate:
//   out = bf16(bf16(o) * bf16(sigmoid(gate)))      [T][16 * 256]
// Grid (T, 16); 256 threads.
KERNEL QWK(attn_combine)(const float *part_o, const float *part_ml, const act_t *gate, act_t *out, uint32_t T, uint32_t n_parts_arg,
                         const uint32_t *posp) { PDL_ENTRY();
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const uint32_t n_parts = posp ? qw_attn_splits(*posp + T) * 4 : n_parts_arg;
    float m = -INFINITY;
    for (uint32_t p = 0; p < n_parts; ++p) m = fmaxf(m, part_ml[(((uint64_t)p * T + t) * QW_HEADS + h) * 2]);
    float l = 0.f, o = 0.f;
    for (uint32_t p = 0; p < n_parts; ++p) {
        const uint64_t base = ((uint64_t)p * T + t) * QW_HEADS + h;
        const float mp = part_ml[base * 2];
        if (mp == -INFINITY) continue;
        const float w = expf(mp - m);
        l += part_ml[base * 2 + 1] * w;
        o += part_o[base * QW_HEAD_DIM + d] * w;
    }
    const uint64_t idx = ((uint64_t)t * QW_HEADS + h) * QW_HEAD_DIM + d;
    const float g = QR(qw_sigmoid(qw_f(gate[idx])));
    out[idx] = qw_cv<act_t>(QR(o / l) * g);
}

// ------------------------------------------------------------ Gated DeltaNet

// Depthwise causal conv (width 4) + SiLU over hist rows: hist holds the 3
// inputs before the forward followed by its T new inputs, [3 + T][8192].
//   out[t][c] = bf16(silu(bf16(sum_k w[c][k] * hist[t + k][c])))
KERNEL QWK(gdn_conv)(const act_t *hist, const pw_t *w, act_t *out, uint32_t T) { PDL_ENTRY();
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (c >= QW_CONV || t >= T) return;
    float acc = 0.f;
    for (uint32_t k = 0; k < 4; ++k) acc = fmaf(qw_f(w[(uint64_t)c * 4 + k]), qw_f(hist[(uint64_t)(t + k) * QW_CONV + c]), acc);
    out[(uint64_t)t * QW_CONV + c] = qw_cv<act_t>(qw_silu(QR(acc)));
}

// Keeps the conv inputs of the last 3 accepted positions: hist[0..3) =
// hist[keep..keep + 3). Grid over channels.
KERNEL QWK(gdn_conv_commit)(act_t *hist, uint32_t keep) { PDL_ENTRY();
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= QW_CONV) return;
    act_t r[3];
    for (uint32_t i = 0; i < 3; ++i) r[i] = hist[(uint64_t)(keep + i) * QW_CONV + c];
    for (uint32_t i = 0; i < 3; ++i) hist[(uint64_t)i * QW_CONV + c] = r[i];
}

// L2-normalizes one key head of q and k per row with the reference's bf16
// arithmetic and writes fp32 operands for both value heads that share it;
// q is additionally scaled by 128^-0.5. Grid (T, 16); 128 threads.
//   qn, kn [T][32][128] fp32
KERNEL QWK(gdn_qk)(const act_t *conv, float *qn, float *kn) { PDL_ENTRY();
    __shared__ float scratch[32];
    const uint32_t t = blockIdx.x, kh = blockIdx.y, d = threadIdx.x;
    const act_t *row = conv + (uint64_t)t * QW_CONV;
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
    for (int which = 0; which < 2; ++which) {
        const float x = qw_f(row[which * QW_KEY_DIM + kh * QW_HD + d]);
#if QW_GGML
        const float sum = qw_block_sum(x * x, scratch);
        float y = x * rsqrtf(fmaxf(sum, 1e-12f));
#else
        const float sum = qw_round(qw_block_sum(qw_round(x * x), scratch));
        const float inv = qw_round(rsqrtf(qw_round(sum + 1e-6f)));
        float y = qw_round(x * inv);
#endif
        if (which == 0) y = y * scale;
        float *dst = which == 0 ? qn : kn;
        for (int r = 0; r < QW_V_PER_K; ++r) dst[((uint64_t)t * QW_V_HEADS + QW_VHEAD(kh, r)) * QW_HD + d] = y;
    }
}

// gdn_conv and gdn_qk in one pass, without the history copy before them.
// Block (t, b) handles 128 channels of row t: b < 2 * QW_K_HEADS a query or
// key head (conv, SiLU, L2 norm as gdn_qk, written to qn / kn), else a value
// head (conv and SiLU written to out). The 3 inputs before the forward come
// from `state` (the sequence's conv history), the new ones from hist rows
// 3.. (where the projection wrote them); blocks of row 0 also store `state`
// into hist rows 0..2 for `accept`. Arithmetic as in the two kernels.
// Grid (T, 2 * QW_K_HEADS + QW_V_HEADS); 128 threads.
KERNEL QWK(gdn_conv_qk)(const act_t *state, act_t *hist, const pw_t *w, act_t *out, float *qn, float *kn, uint32_t T) { PDL_ENTRY();
    __shared__ float scratch[32];
    const uint32_t t = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const uint32_t c = b * QW_HD + d;
    act_t in[4];
#pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t r = t + k;
        in[k] = r < 3 ? state[(uint64_t)r * QW_CONV + c] : hist[(uint64_t)r * QW_CONV + c];
    }
    if (t == 0) {
#pragma unroll
        for (uint32_t r = 0; r < 3; ++r) hist[(uint64_t)r * QW_CONV + c] = state[(uint64_t)r * QW_CONV + c];
    }
    float acc = 0.f;
#pragma unroll
    for (uint32_t k = 0; k < 4; ++k) acc = fmaf(qw_f(w[(uint64_t)c * 4 + k]), qw_f(in[k]), acc);
    const act_t y_act = qw_cv<act_t>(qw_silu(QR(acc)));
    if (b >= 2 * QW_K_HEADS) {
        out[(uint64_t)t * QW_CONV + c] = y_act;
        return;
    }
    const bool is_q = b < QW_K_HEADS;
    const uint32_t kh = is_q ? b : b - QW_K_HEADS;
    const float x = qw_f(y_act);
#if QW_GGML
    const float sum = qw_block_sum(x * x, scratch);
    float y = x * rsqrtf(fmaxf(sum, 1e-12f));
#else
    const float sum = qw_round(qw_block_sum(qw_round(x * x), scratch));
    const float inv = qw_round(rsqrtf(qw_round(sum + 1e-6f)));
    float y = qw_round(x * inv);
#endif
    if (is_q) y = y * 0.08838834764831845f;  // 1 / sqrt(128)
    float *dst = is_q ? qn : kn;
    for (int r = 0; r < QW_V_PER_K; ++r) dst[((uint64_t)t * QW_V_HEADS + QW_VHEAD(kh, r)) * QW_HD + d] = y;
}

// Gated delta rule over T consecutive rows of one sequence. Block per value
// head (32 blocks), 512 threads: thread (j = tid / 4, part = tid % 4) owns
// state column j for keys part*32 .. part*32+31.
//   g = -exp(A_log) * softplus(a + dt_bias),  beta = bf16(sigmoid(b))
//   S = S * exp(g);  kv = S^T k;  delta = (v - kv) * beta;  S += k delta^T;
//   o = S^T q   (q already scaled)       o rounded to bf16 [T][32][128]
// S is fp32 [32][128 keys][128 values]. With `snap`, the state after each row
// but the last is also stored there ([T - 1][32][128][128]) so that a
// verification forward can be rolled back to any of its rows.
KERNEL __launch_bounds__(512) QWK(gdn_rule)(const float *qn, const float *kn, const act_t *conv, const act_t *a, const act_t *b,
                                            const float *A_log, const pw_t *dt_bias, float *S, float *snap, act_t *o, uint32_t T) { PDL_ENTRY();
    __shared__ float qs[QW_HD], ks[QW_HD];
    const uint32_t h = blockIdx.x, tid = threadIdx.x;
    const uint32_t j = tid >> 2, part = tid & 3;
    float *Sh = S + (uint64_t)h * QW_HD * QW_HD;
    float s[32];
    for (int i = 0; i < 32; ++i) s[i] = Sh[(uint64_t)(part * 32 + i) * QW_HD + j];
    const float A = QW_GGML ? A_log[h] : -expf(A_log[h]);
    const float dtb = qw_f(dt_bias[h]);
    for (uint32_t t = 0; t < T; ++t) {
        __syncthreads();
        if (tid < QW_HD) qs[tid] = qn[((uint64_t)t * QW_V_HEADS + h) * QW_HD + tid];
        else if (tid < 2 * QW_HD) ks[tid - QW_HD] = kn[((uint64_t)t * QW_V_HEADS + h) * QW_HD + tid - QW_HD];
        __syncthreads();
        const float av = qw_f(a[(uint64_t)t * QW_V_HEADS + h]) + dtb;
        const float sp = av > 20.0f ? av : log1pf(expf(av));
        const float decay = expf(A * sp);
        const float beta = QR(qw_sigmoid(qw_f(b[(uint64_t)t * QW_V_HEADS + h])));
        const float v = qw_f(conv[(uint64_t)t * QW_CONV + 2 * QW_KEY_DIM + h * QW_HD + j]);
        float kv = 0.f;
        for (int i = 0; i < 32; ++i) {
            s[i] *= decay;
            kv = fmaf(s[i], ks[part * 32 + i], kv);
        }
        kv += __shfl_xor_sync(0xffffffffu, kv, 1);
        kv += __shfl_xor_sync(0xffffffffu, kv, 2);
        const float delta = (v - kv) * beta;
        float out = 0.f;
        for (int i = 0; i < 32; ++i) {
            s[i] = fmaf(ks[part * 32 + i], delta, s[i]);
            out = fmaf(s[i], qs[part * 32 + i], out);
        }
        out += __shfl_xor_sync(0xffffffffu, out, 1);
        out += __shfl_xor_sync(0xffffffffu, out, 2);
        if (part == 0) o[((uint64_t)t * QW_V_HEADS + h) * QW_HD + j] = qw_cv<act_t>(out);
        if (snap && t + 1 < T) {
            float *dst = snap + ((uint64_t)t * QW_V_HEADS + h) * QW_HD * QW_HD;
            for (int i = 0; i < 32; ++i) dst[(uint64_t)(part * 32 + i) * QW_HD + j] = s[i];
        }
    }
    for (int i = 0; i < 32; ++i) Sh[(uint64_t)(part * 32 + i) * QW_HD + j] = s[i];
}

// ------------------------------------------------------------ MTP head

// Concatenates rows: out[t] = [a[t] (4096), b[t] (4096)].
KERNEL QWK(concat2)(const act_t *a, const act_t *b, act_t *out) { PDL_ENTRY();
    const uint64_t t = blockIdx.x;
    const uint4 *pa = (const uint4 *)(a + t * QW_D);
    const uint4 *pb = (const uint4 *)(b + t * QW_D);
    uint4 *po = (uint4 *)(out + t * 2 * QW_D);
    constexpr uint32_t n = QW_D * sizeof(act_t) / 16;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        po[i] = pa[i];
        po[n + i] = pb[i];
    }
}

// The gated delta rule (same math as gdn_rule) arranged for
// parallelism: state columns are independent, so each value head is split
// into blocks of QW_RCOLS columns, and each column into 8 threads of 16 keys
// (256 threads: column j = tid / 8, keys part*16 .. part*16+15). The per-row
// inputs are staged in shared memory 32 rows at a time so the sequential loop
// only reads shared memory. Used for every forward, so decode, verification
// and prefill share one summation order. Grid (value heads, 128 / QW_RCOLS);
// QW_RCOLS * 8 threads.
// With `cut`, the state after the first `cut_row` rows is also stored there.
KERNEL __launch_bounds__(QW_RCOLS * QW_PARTS) QWK(gdn_rule_tiled)(const float *qn, const float *kn, const act_t *conv, const act_t *a, const act_t *b,
                                                  const float *A_log, const pw_t *dt_bias, float *S, float *snap, act_t *o, uint32_t T,
                                                  float *cut, uint32_t cut_row) { PDL_TRIGGER();
    // Key k of a row is stored at k + (k / 16) * 4: the 8 parts of a warp then
    // read 16-byte pieces from 8 disjoint bank groups.
    __shared__ __align__(16) float qs[QW_TILE][QW_HD + 32], ks[QW_TILE][QW_HD + 32];
    __shared__ float vs[QW_TILE][QW_RCOLS], decays[QW_TILE], betas[QW_TILE];
    const uint32_t h = blockIdx.x, tid = threadIdx.x;
    const uint32_t jl = tid / QW_PARTS, part = tid % QW_PARTS;
    const uint32_t j = blockIdx.y * QW_RCOLS + jl;
    float *Sh = S + (uint64_t)h * QW_HD * QW_HD;
    // The state comes from the previous forward: fetch this block's
    // columns of all 128 keys into L2 before waiting for the inputs.
    if (tid < QW_HD) asm volatile("prefetch.global.L2 [%0];" ::"l"(Sh + (uint64_t)tid * QW_HD + blockIdx.y * QW_RCOLS));
    PDL_WAIT();
    float s[QW_PER];
#pragma unroll
    for (int i = 0; i < QW_PER; ++i) s[i] = Sh[(uint64_t)(part * QW_PER + i) * QW_HD + j];
    const float A = QW_GGML ? A_log[h] : -expf(A_log[h]);
    const float dtb = qw_f(dt_bias[h]);
    for (uint32_t t0 = 0; t0 < T; t0 += QW_TILE) {
        const uint32_t rows = min((uint32_t)QW_TILE, T - t0);
        __syncthreads();
        for (uint32_t idx = tid; idx < rows * QW_HD; idx += blockDim.x) {
            const uint32_t r = idx / QW_HD, d = idx % QW_HD;
            const uint64_t src = ((uint64_t)(t0 + r) * QW_V_HEADS + h) * QW_HD + d;
            qs[r][d + (d / 16) * 4] = qn[src];
            ks[r][d + (d / 16) * 4] = kn[src];
        }
        for (uint32_t idx = tid; idx < rows * QW_RCOLS; idx += blockDim.x) {
            const uint32_t r = idx / QW_RCOLS, c = idx % QW_RCOLS;
            vs[r][c] = qw_f(conv[(uint64_t)(t0 + r) * QW_CONV + 2 * QW_KEY_DIM + h * QW_HD + blockIdx.y * QW_RCOLS + c]);
        }
        if (tid < rows) {
            const uint32_t t = t0 + tid;
            const float av = qw_f(a[(uint64_t)t * QW_V_HEADS + h]) + dtb;
            const float sp = av > 20.0f ? av : log1pf(expf(av));
            decays[tid] = expf(A * sp);
            betas[tid] = QR(qw_sigmoid(qw_f(b[(uint64_t)t * QW_V_HEADS + h])));
        }
        __syncthreads();
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t t = t0 + r;
            const float decay = decays[r], beta = betas[r];
            float kr[QW_PER], qr[QW_PER];
#pragma unroll
            for (int v4 = 0; v4 < QW_PER / 4; ++v4) {
                const float4 kk = *(const float4 *)&ks[r][part * (QW_PER + 4) + 4 * v4];
                const float4 qq = *(const float4 *)&qs[r][part * (QW_PER + 4) + 4 * v4];
                kr[4 * v4] = kk.x; kr[4 * v4 + 1] = kk.y; kr[4 * v4 + 2] = kk.z; kr[4 * v4 + 3] = kk.w;
                qr[4 * v4] = qq.x; qr[4 * v4 + 1] = qq.y; qr[4 * v4 + 2] = qq.z; qr[4 * v4 + 3] = qq.w;
            }
            float kv = 0.f;
#pragma unroll
            for (int i = 0; i < QW_PER; ++i) {
                s[i] *= decay;
                kv = fmaf(s[i], kr[i], kv);
            }
            kv += __shfl_xor_sync(0xffffffffu, kv, 1);
            kv += __shfl_xor_sync(0xffffffffu, kv, 2);
            kv += __shfl_xor_sync(0xffffffffu, kv, 4);
            const float delta = (vs[r][jl] - kv) * beta;
            float out = 0.f;
#pragma unroll
            for (int i = 0; i < QW_PER; ++i) {
                s[i] = fmaf(kr[i], delta, s[i]);
                out = fmaf(s[i], qr[i], out);
            }
            out += __shfl_xor_sync(0xffffffffu, out, 1);
            out += __shfl_xor_sync(0xffffffffu, out, 2);
            out += __shfl_xor_sync(0xffffffffu, out, 4);
            if (part == 0) o[((uint64_t)t * QW_V_HEADS + h) * QW_HD + j] = qw_cv<act_t>(out);
            if (snap && t + 1 < T) {
                float *dst = snap + ((uint64_t)t * QW_V_HEADS + h) * QW_HD * QW_HD;
#pragma unroll
                for (int i = 0; i < QW_PER; ++i) dst[(uint64_t)(part * QW_PER + i) * QW_HD + j] = s[i];
            }
            if (cut && t + 1 == cut_row) {
                float *dst = cut + (uint64_t)h * QW_HD * QW_HD;
#pragma unroll
                for (int i = 0; i < QW_PER; ++i) dst[(uint64_t)(part * QW_PER + i) * QW_HD + j] = s[i];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < QW_PER; ++i) Sh[(uint64_t)(part * QW_PER + i) * QW_HD + j] = s[i];
}

// ------------------------------------------------------------ prefill attention

// Causal attention for many query rows on the tensor cores (bf16 MMA, fp32
// softmax and accumulation), fused with the output gate:
//   out = bf16(bf16(softmax(q k^T / 16) v) * bf16(sigmoid(gate)))
// Grid (16 query heads, ceil(T / 64)); 4 warps, each owning 16 query rows.
// Key tiles of 32 are staged in shared memory, V transposed so that the
// operand fragments of P.V are contiguous 32-bit loads.
KERNEL __launch_bounds__(128) QWK(attn_prefill)(const kv_t *q, const act_t *gate, const kv_t *k_cache, const kv_t *v_cache,
                                                act_t *out, uint32_t pos0, uint32_t T) { PDL_ENTRY();
    extern __shared__ __align__(16) unsigned char qwa_smem[];
    kv_t *qs = (kv_t *)qwa_smem;
    kv_t *ks = qs + QWA_QT * QWA_QS;
    kv_t *vt = ks + QWA_KT * QWA_QS;
    const uint32_t h = blockIdx.x, kvh = h / QW_GQA;
    const uint32_t t_base = blockIdx.y * QWA_QT;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t g = lane >> 2, tq = lane & 3;
    const float scale_log2 = 1.4426950408889634f / 16.0f;

    // Stage the query tile (rows past T are zero).
    for (uint32_t idx = tid; idx < QWA_QT * (QW_HEAD_DIM / 8); idx += blockDim.x) {
        const uint32_t r = idx / (QW_HEAD_DIM / 8), c = (idx % (QW_HEAD_DIM / 8)) * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t_base + r < T) v = *(const uint4 *)(q + ((uint64_t)(t_base + r) * QW_HEADS + h) * QW_HEAD_DIM + c);
        *(uint4 *)(qs + r * QWA_QS + c) = v;
    }

    const uint32_t row0 = warp * 16 + g, row1 = row0 + 8;  // rows within the tile
    const int64_t qpos0 = (int64_t)pos0 + t_base + row0, qpos1 = qpos0 + 8;
    float o[32][4];
#pragma unroll
    for (int n = 0; n < 32; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    const uint32_t last_row = min(T, t_base + QWA_QT) - 1;
    const uint32_t n_keys = pos0 + last_row + 1;
    for (uint32_t k0 = 0; k0 < n_keys; k0 += QWA_KT) {
        __syncthreads();
        for (uint32_t idx = tid; idx < QWA_KT * (QW_HEAD_DIM / 8); idx += blockDim.x) {
            const uint32_t r = idx / (QW_HEAD_DIM / 8), c = (idx % (QW_HEAD_DIM / 8)) * 8;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (k0 + r < n_keys) {
                const uint64_t off = ((uint64_t)(k0 + r) * QW_KV_HEADS + kvh) * QW_HEAD_DIM + c;
                kv = *(const uint4 *)(k_cache + off);
                vv = *(const uint4 *)(v_cache + off);
            }
            *(uint4 *)(ks + r * QWA_QS + c) = kv;
            const kv_t *vp = (const kv_t *)&vv;
#pragma unroll
            for (int i = 0; i < 8; ++i) vt[(c + i) * QWA_VS + r] = vp[i];
        }
        __syncthreads();
        // Skip the tile when it starts after the warp's last row. The test must
        // be the same for all lanes: mma.sync needs the whole warp.
        if ((int64_t)k0 > (int64_t)pos0 + t_base + warp * 16 + 15) continue;

        // S = Q K^T for 16 rows x 32 keys.
        float sc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < QW_HEAD_DIM / 16; ++kk) {
            uint32_t a[4];
            const kv_t *qa = qs + (warp * 16 + g) * QWA_QS + kk * 16 + 2 * tq;
            a[0] = *(const uint32_t *)qa;
            a[1] = *(const uint32_t *)(qa + 8 * QWA_QS);
            a[2] = *(const uint32_t *)(qa + 8);
            a[3] = *(const uint32_t *)(qa + 8 * QWA_QS + 8);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const kv_t *kb = ks + (n * 8 + g) * QWA_QS + kk * 16 + 2 * tq;
                qwa_mma(kv_t(), sc[n], a, *(const uint32_t *)kb, *(const uint32_t *)(kb + 8));
            }
        }
        // Causal mask and online softmax (base 2).
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int64_t key = (int64_t)k0 + n * 8 + 2 * tq + e;
                sc[n][e] = key <= qpos0 ? sc[n][e] * scale_log2 : -INFINITY;
                sc[n][2 + e] = key <= qpos1 ? sc[n][2 + e] * scale_log2 : -INFINITY;
                mx0 = fmaxf(mx0, sc[n][e]);
                mx1 = fmaxf(mx1, sc[n][2 + e]);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float al0 = mx0 == -INFINITY ? 1.f : exp2f(m0 - mx0);
        const float al1 = mx1 == -INFINITY ? 1.f : exp2f(m1 - mx1);
        m0 = mx0;
        m1 = mx1;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sc[n][e] = mx0 == -INFINITY ? 0.f : exp2f(sc[n][e] - mx0);
                sc[n][2 + e] = mx1 == -INFINITY ? 0.f : exp2f(sc[n][2 + e] - mx1);
                s0 += sc[n][e];
                s1 += sc[n][2 + e];
            }
        }
        l0 = l0 * al0 + s0;
        l1 = l1 * al1 + s1;
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            o[n][0] *= al0;
            o[n][1] *= al0;
            o[n][2] *= al1;
            o[n][3] *= al1;
        }
        // O += P V: P from the S accumulators, two 16-key steps.
#pragma unroll
        for (int ks2 = 0; ks2 < 2; ++ks2) {
            uint32_t a[4];
            a[0] = qwa_pack(kv_t(), sc[2 * ks2][0], sc[2 * ks2][1]);
            a[1] = qwa_pack(kv_t(), sc[2 * ks2][2], sc[2 * ks2][3]);
            a[2] = qwa_pack(kv_t(), sc[2 * ks2 + 1][0], sc[2 * ks2 + 1][1]);
            a[3] = qwa_pack(kv_t(), sc[2 * ks2 + 1][2], sc[2 * ks2 + 1][3]);
#pragma unroll
            for (int n = 0; n < 32; ++n) {
                const kv_t *vb = vt + (n * 8 + g) * QWA_VS + ks2 * 16 + 2 * tq;
                qwa_mma(kv_t(), o[n], a, *(const uint32_t *)vb, *(const uint32_t *)(vb + 8));
            }
        }
    }
    // Row sums are spread over the 4 lanes of a row.
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const uint32_t t0 = t_base + row0, t1 = t_base + row1;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint32_t d = n * 8 + 2 * tq + e;
            if (t0 < T) {
                const uint64_t idx = ((uint64_t)t0 * QW_HEADS + h) * QW_HEAD_DIM + d;
                out[idx] = qw_cv<act_t>(QR(o[n][e] / l0) * QR(qw_sigmoid(qw_f(gate[idx]))));
            }
            if (t1 < T) {
                const uint64_t idx = ((uint64_t)t1 * QW_HEADS + h) * QW_HEAD_DIM + d;
                out[idx] = qw_cv<act_t>(QR(o[n][2 + e] / l1) * QR(qw_sigmoid(qw_f(gate[idx]))));
            }
        }
    }
}

// The computation of attn_prefill (same key tiles of 32, same order of the
// MMAs and of the online softmax, so the same results) arranged for more
// parallelism: 128 query rows per block (8 warps of 16 rows) share each K/V
// tile; each lane keeps its query fragments in registers; K and V tiles are
// copied with cp.async in their row layout, and V is read transposed by
// ldmatrix.trans.
// Grid (query heads, ceil(T / 128)); 256 threads; dynamic shared memory QWA2_SMEM.
KERNEL __launch_bounds__(256, 1) QWK(attn_prefill2)(const kv_t *q, const act_t *gate, const kv_t *k_cache, const kv_t *v_cache,
                                                    act_t *out, uint32_t pos0, uint32_t T) { PDL_ENTRY();
    extern __shared__ __align__(16) unsigned char qwa_smem[];
    kv_t *ks = (kv_t *)qwa_smem;
    kv_t *vs = ks + QWA_KT * QWA_QS;
    const uint32_t h = blockIdx.x, kvh = h / QW_GQA;
    const uint32_t t_base = blockIdx.y * QWA2_QT;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t g = lane >> 2, tq = lane & 3;
    const float scale_log2 = 1.4426950408889634f / 16.0f;

    const uint32_t row0 = warp * 16 + g, row1 = row0 + 8;  // rows within the tile
    const uint32_t t0 = t_base + row0, t1 = t_base + row1;
    const int64_t qpos0 = (int64_t)pos0 + t0, qpos1 = qpos0 + 8;
    // Query rows of this lane (zero past T, as attn_prefill stages them).
    const kv_t *q0 = q + ((uint64_t)min(t0, T - 1) * QW_HEADS + h) * QW_HEAD_DIM;
    const kv_t *q1 = q + ((uint64_t)min(t1, T - 1) * QW_HEADS + h) * QW_HEAD_DIM;
    const bool v0 = t0 < T, v1 = t1 < T;
    // The A fragments of the 16 query steps, loaded once.
    uint32_t qa[QW_HEAD_DIM / 16][4];
#pragma unroll
    for (int kk = 0; kk < QW_HEAD_DIM / 16; ++kk) {
        const uint32_t c = kk * 16 + 2 * tq;
        qa[kk][0] = v0 ? *(const uint32_t *)(q0 + c) : 0u;
        qa[kk][1] = v1 ? *(const uint32_t *)(q1 + c) : 0u;
        qa[kk][2] = v0 ? *(const uint32_t *)(q0 + c + 8) : 0u;
        qa[kk][3] = v1 ? *(const uint32_t *)(q1 + c + 8) : 0u;
    }
    float o[32][4];
#pragma unroll
    for (int n = 0; n < 32; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    const uint32_t last_row = min(T, t_base + QWA2_QT) - 1;
    const uint32_t n_keys = pos0 + last_row + 1;
    const int64_t warp_last = (int64_t)pos0 + t_base + warp * 16 + 15;
    for (uint32_t k0 = 0; k0 < n_keys; k0 += QWA_KT) {
        __syncthreads();
        // 32 keys x 512 bytes of K and of V: 2048 pieces of 16 bytes.
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t p = tid + i * 256, which = p / 1024, r = (p % 1024) / 32, c = (p % 32) * 8;
            const bool valid = k0 + r < n_keys;
            const uint64_t off = ((uint64_t)(valid ? k0 + r : 0) * QW_KV_HEADS + kvh) * QW_HEAD_DIM + c;
            qwa_cp16((which ? vs : ks) + r * QWA_QS + c, (which ? v_cache : k_cache) + off, valid);
        }
        asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        // Skip the tile when it starts after the warp's last row (warp-uniform).
        if ((int64_t)k0 > warp_last) continue;

        float sc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < QW_HEAD_DIM / 16; ++kk) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const kv_t *kb = ks + (n * 8 + g) * QWA_QS + kk * 16 + 2 * tq;
                qwa_mma(kv_t(), sc[n], qa[kk], *(const uint32_t *)kb, *(const uint32_t *)(kb + 8));
            }
        }
        // Causal mask and online softmax (base 2), as attn_prefill.
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int64_t key = (int64_t)k0 + n * 8 + 2 * tq + e;
                sc[n][e] = key <= qpos0 ? sc[n][e] * scale_log2 : -INFINITY;
                sc[n][2 + e] = key <= qpos1 ? sc[n][2 + e] * scale_log2 : -INFINITY;
                mx0 = fmaxf(mx0, sc[n][e]);
                mx1 = fmaxf(mx1, sc[n][2 + e]);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float al0 = mx0 == -INFINITY ? 1.f : exp2f(m0 - mx0);
        const float al1 = mx1 == -INFINITY ? 1.f : exp2f(m1 - mx1);
        m0 = mx0;
        m1 = mx1;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sc[n][e] = mx0 == -INFINITY ? 0.f : exp2f(sc[n][e] - mx0);
                sc[n][2 + e] = mx1 == -INFINITY ? 0.f : exp2f(sc[n][2 + e] - mx1);
                s0 += sc[n][e];
                s1 += sc[n][2 + e];
            }
        }
        l0 = l0 * al0 + s0;
        l1 = l1 * al1 + s1;
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            o[n][0] *= al0;
            o[n][1] *= al0;
            o[n][2] *= al1;
            o[n][3] *= al1;
        }
        // O += P V: two 16-key steps; V fragments by transposed ldmatrix
        // (matrices: keys 0-7 / 8-15 of the step x dims of n-tiles n, n + 1).
#pragma unroll
        for (int ks2 = 0; ks2 < 2; ++ks2) {
            uint32_t a[4];
            a[0] = qwa_pack(kv_t(), sc[2 * ks2][0], sc[2 * ks2][1]);
            a[1] = qwa_pack(kv_t(), sc[2 * ks2][2], sc[2 * ks2][3]);
            a[2] = qwa_pack(kv_t(), sc[2 * ks2 + 1][0], sc[2 * ks2 + 1][1]);
            a[3] = qwa_pack(kv_t(), sc[2 * ks2 + 1][2], sc[2 * ks2 + 1][3]);
#pragma unroll
            for (int n = 0; n < 32; n += 2) {
                uint32_t b[4];
                qwa_ldsm_x4_trans(b, vs + (ks2 * 16 + (lane % 8) + ((lane / 8) % 2) * 8) * QWA_QS + n * 8 + (lane / 16) * 8);
                qwa_mma(kv_t(), o[n], a, b[0], b[1]);
                qwa_mma(kv_t(), o[n + 1], a, b[2], b[3]);
            }
        }
    }
    // Row sums are spread over the 4 lanes of a row.
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
#pragma unroll
    for (int n = 0; n < 32; ++n) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint32_t d = n * 8 + 2 * tq + e;
            if (t0 < T) {
                const uint64_t idx = ((uint64_t)t0 * QW_HEADS + h) * QW_HEAD_DIM + d;
                out[idx] = qw_cv<act_t>(QR(o[n][e] / l0) * QR(qw_sigmoid(qw_f(gate[idx]))));
            }
            if (t1 < T) {
                const uint64_t idx = ((uint64_t)t1 * QW_HEADS + h) * QW_HEAD_DIM + d;
                out[idx] = qw_cv<act_t>(QR(o[n][2 + e] / l1) * QR(qw_sigmoid(qw_f(gate[idx]))));
            }
        }
    }
}

}  // namespace QWNS
#undef QW_GQA
#undef QW_V_PER_K
#undef QR
