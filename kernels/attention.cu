// Attention sublayer of Inkling-2: projections, prologue (q/r clip, relative
// logits, K/V short convolution), KV cache, attention core, gate/sink.
//
// Two tiers. The `_plain` kernels transcribe the math in scalar code with
// sequential fp32 sums. The others are what the engine runs: tensor-core
// MMA for every bf16 dot product and the reference's summation order and
// PTX approximations, so that a row's result depends only on its position.
//
// KV cache layout. A page holds `1 << page_bits` consecutive positions
// (local layers: one page used as a ring, position & pos_mask):
//   K  [8 kv heads][page positions][128]            bf16
//   V  [8 kv heads][page positions / 2][128][2]     bf16
// V keeps the two positions of a pair next to each other per channel: the
// P·V product contracts over positions, and an MMA operand register holds
// two neighbours of the contraction index.

#define ATTN_HEADS 24
#define ATTN_KV_HEADS 8
#define ATTN_GROUP 3
#define ATTN_HD 128
#define ATTN_DREL 16
#define ATTN_EXTENT 1024
// Positions kept by the K/V conv-state ring.
#define ATTN_CONV_CAP 1088
#define ATTN_LOG2E 1.4426950408889634f
#define ATTN_LN2 0.6931471805599453f
#define ATTN_NEG_INF (-__int_as_float(0x7f800000))

__device__ __forceinline__ float attn_f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ uint32_t attn_bits(float x) { return (uint32_t)__bfloat16_as_ushort(__float2bfloat16(x)); }
__device__ __forceinline__ uint32_t attn_pack(float lo, float hi) { return attn_bits(lo) | (attn_bits(hi) << 16); }

__device__ __forceinline__ float attn_ex2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float attn_ex2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float attn_lg2_ftz(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float attn_rcp(float x) {
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
// Division as the reference's compiler emits it without IEEE rounding.
__device__ __forceinline__ float attn_div_full(float a, float b) {
    float y;
    asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}
__device__ __forceinline__ float attn_sigmoid(float x) { return attn_rcp(attn_ex2(x * -ATTN_LOG2E) + 1.0f); }

// D[16x8] += A[16x16] * B[16x8], bf16 operands, fp32 accumulate.
// Lane l, g = l / 4, j = l % 4:
//   a0: row g,   k 2j..2j+1      a1: row g+8, k 2j..2j+1
//   a2: row g,   k 8+2j..8+2j+1  a3: row g+8, k 8+2j..8+2j+1
//   b0: col g,   k 2j..2j+1      b1: col g,   k 8+2j..8+2j+1
//   d0,d1: row g, cols 2j,2j+1   d2,d3: row g+8, cols 2j,2j+1
__device__ __forceinline__ void attn_mma(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Summation orders of the reference kernels: contiguous groups are summed as
// below, then the group sums are reduced by a butterfly (i with i ^ n/2, then
// i ^ n/4, ...).
__device__ __forceinline__ float attn_sum4(const float *e) { return (e[0] + e[2]) + (e[1] + e[3]); }
__device__ __forceinline__ float attn_sum8(const float *e) { return ((e[0] + e[2]) + (e[4] + e[6])) + ((e[1] + e[3]) + (e[5] + e[7])); }
__device__ __forceinline__ float attn_butterfly(float *t, int n) {
    for (int h = n >> 1; h > 0; h >>= 1)
        for (int i = 0; i < n; ++i)
            if (!(i & h)) t[i] = t[i ^ h] = t[i] + t[i ^ h];
    return t[0];
}

// First key block a query at `pos` attends to.
__device__ __forceinline__ uint32_t attn_first_block(uint32_t pos, uint32_t window) {
    return (window && pos + 1 > window) ? (pos + 1 - window) >> 7 : 0;
}

// ---------------------------------------------------------------- projections

// Y[M, N] = X[M, K] · W[N, K]^T, bf16 inputs, fp32 accumulation over K in
// ascending 16-wide tensor-core steps; Y is bf16 or fp32. Each warp owns
// 16·MT rows and 8·NT columns and loads the operands of KC steps at a time;
// grid = (column blocks, row blocks). K must be a multiple of 16 and all
// rows 4-byte aligned.
template <int MT, int NT, int KC>
__device__ __forceinline__ void attn_linear_impl(const bf16 *X, const bf16 *W, void *Y, uint32_t M, uint32_t N, uint32_t K,
                                                 uint32_t out_f32) {
    const uint32_t lane = threadIdx.x & 31, g = lane >> 2, j = lane & 3;
    const uint32_t m0 = blockIdx.y * (16 * MT);
    const uint32_t n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * (8 * NT);
    if (n0 >= N) return;

    const uint32_t *xa[MT], *xb[MT], *wr[NT];
    bool xa_ok[MT], xb_ok[MT], w_ok[NT];
    for (int mt = 0; mt < MT; ++mt) {
        const uint32_t ra = m0 + mt * 16 + g, rb = ra + 8;
        xa_ok[mt] = ra < M;
        xb_ok[mt] = rb < M;
        xa[mt] = (const uint32_t *)(X + (uint64_t)(xa_ok[mt] ? ra : 0) * K) + j;
        xb[mt] = (const uint32_t *)(X + (uint64_t)(xb_ok[mt] ? rb : 0) * K) + j;
    }
    for (int nt = 0; nt < NT; ++nt) {
        const uint32_t n = n0 + nt * 8 + g;
        w_ok[nt] = n < N;
        wr[nt] = (const uint32_t *)(W + (uint64_t)(w_ok[nt] ? n : 0) * K) + j;
    }

    float acc[MT][NT][4];
    for (int mt = 0; mt < MT; ++mt)
        for (int nt = 0; nt < NT; ++nt)
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;

    // Operands of KC steps are loaded before their MMAs run, so that the
    // cache misses of a chunk overlap instead of stalling the warp one by one.
    const uint32_t steps = K / 16;
    for (uint32_t s0 = 0; s0 < steps; s0 += KC) {
        uint32_t a[KC][MT][4], bw[KC][NT][2];
        for (int kc = 0; kc < KC; ++kc) {
            const uint32_t ko = (s0 + kc) * 8;
            const bool in = s0 + kc < steps;
            for (int nt = 0; nt < NT; ++nt) {
                bw[kc][nt][0] = (in && w_ok[nt]) ? wr[nt][ko] : 0;
                bw[kc][nt][1] = (in && w_ok[nt]) ? wr[nt][ko + 4] : 0;
            }
            for (int mt = 0; mt < MT; ++mt) {
                a[kc][mt][0] = (in && xa_ok[mt]) ? xa[mt][ko] : 0;
                a[kc][mt][1] = (in && xb_ok[mt]) ? xb[mt][ko] : 0;
                a[kc][mt][2] = (in && xa_ok[mt]) ? xa[mt][ko + 4] : 0;
                a[kc][mt][3] = (in && xb_ok[mt]) ? xb[mt][ko + 4] : 0;
            }
        }
        for (int kc = 0; kc < KC; ++kc) {
            if (s0 + kc >= steps) break;
            for (int nt = 0; nt < NT; ++nt)
                for (int mt = 0; mt < MT; ++mt) attn_mma(acc[mt][nt], a[kc][mt], bw[kc][nt][0], bw[kc][nt][1]);
        }
    }

    for (int mt = 0; mt < MT; ++mt) {
        for (int half = 0; half < 2; ++half) {
            const uint32_t r = m0 + mt * 16 + g + half * 8;
            if (r >= M) continue;
            for (int nt = 0; nt < NT; ++nt) {
                for (int c = 0; c < 2; ++c) {
                    const uint32_t n = n0 + nt * 8 + 2 * j + c;
                    if (n >= N) continue;
                    const float v = acc[mt][nt][half * 2 + c];
                    if (out_f32) ((float *)Y)[(uint64_t)r * N + n] = v;
                    else ((bf16 *)Y)[(uint64_t)r * N + n] = __float2bfloat16(v);
                }
            }
        }
    }
}

// Up to 16 rows per row block: every weight byte is read once per row block.
// One 8-column tile per warp keeps the most weight streams in flight (the
// kernel is bound by memory latency). Block: 256 threads = 64 columns.
KERNEL attn_linear_small(const bf16 *X, const bf16 *W, void *Y, uint32_t M, uint32_t N, uint32_t K, uint32_t out_f32) { PDL_ENTRY();
    attn_linear_impl<1, 1, 8>(X, W, Y, M, N, K, out_f32);
}

// Up to 16 rows, as attn_linear_small (the same chain of mma steps over K per
// output, so the same bits), but bound by memory bandwidth instead of latency:
// every warp streams its 8 weight rows through a ring of ATTN_GV_STAGES
// shared-memory stages with cp.async and reads the fragments back with
// ldmatrix. Up to 4 segments (own X, W, Y, N; shared K) run in one launch,
// for products that share an input or run side by side.
//   K % 16 == 0. Block: 64 threads = 2 warps = 16 columns; grid = total warps / 2.
#define ATTN_GV_STAGES 4
#define ATTN_GV_CH 256
struct AttnGvSeg {
    const bf16 *x[4];
    const bf16 *w[4];
    void *y[4];
    uint32_t n[4];
};
__device__ __forceinline__ void attn_cp16(uint32_t dst, const void *src, uint32_t bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void attn_ldsm_x4(uint32_t r[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
KERNEL attn_gemv(const bf16 *x0, const bf16 *x1, const bf16 *x2, const bf16 *x3, const bf16 *w0, const bf16 *w1,
                 const bf16 *w2, const bf16 *w3, void *y0, void *y1, void *y2, void *y3, uint32_t n0_, uint32_t n1_,
                 uint32_t n2_, uint32_t n3_, uint32_t nseg, uint32_t M, uint32_t K, uint32_t out_f32) {
    const AttnGvSeg seg = {{x0, x1, x2, x3}, {w0, w1, w2, w3}, {y0, y1, y2, y3}, {n0_, n1_, n2_, n3_}};
    // A stage holds 8 weight rows x ATTN_GV_CH k values (32 chunks of 16 bytes
    // per row); chunk c of row r sits at slot c ^ r, so the 8 rows an
    // ldmatrix reads fall into distinct banks.
    __shared__ __align__(128) uint8_t ring[2][ATTN_GV_STAGES][8 * ATTN_GV_CH * 2];
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5, g = lane >> 2, j = lane & 3;
    uint32_t tile = blockIdx.x * 2 + wi, s = 0;
    while (s + 1 < nseg && tile >= (seg.n[s] + 7) / 8) {
        tile -= (seg.n[s] + 7) / 8;
        ++s;
    }
    const uint32_t N = seg.n[s];
    if (tile * 8 >= N) {
        PDL_ENTRY();
        return;
    }
    const uint32_t n0 = tile * 8;
    const bf16 *X = seg.x[s];
    constexpr uint32_t ROWB = ATTN_GV_CH * 2, CPR = ROWB / 16;  // bytes and chunks per row
    // Copy role: lane copies chunks p, p + 4, ... of row r.
    const uint32_t r = lane >> 2, p = lane & 3;
    const bool row_ok = n0 + r < N;
    const uint8_t *wsrc = (const uint8_t *)(seg.w[s] + (uint64_t)(row_ok ? n0 + r : 0) * K);
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(&ring[wi][0][0]);
    const uint32_t kbytes = K * 2, chunks = (K + ATTN_GV_CH - 1) / ATTN_GV_CH;
    auto issue = [&](uint32_t c) {
        if (c < chunks) {
            const uint32_t st = base + (c % ATTN_GV_STAGES) * (8 * ROWB) + r * ROWB;
            for (uint32_t i = 0; i < CPR / 4; ++i) {
                const uint32_t q = i * 4 + p, off = c * ROWB + q * 16;
                const bool ok = row_ok && off < kbytes;
                attn_cp16(st + ((q ^ r) << 4), wsrc + (ok ? off : 0), ok ? 16 : 0);
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    PDL_TRIGGER();
    for (uint32_t c = 0; c < ATTN_GV_STAGES - 1; ++c) issue(c);
    PDL_WAIT();

    // ldmatrix role: lane supplies row (lane & 7) of matrix lane / 8.
    const uint32_t lr = lane & 7, lq = lane >> 3;
    const bool ra = g < M, rb = g + 8 < M;
    const uint32_t *xa = (const uint32_t *)(X + (uint64_t)(ra ? g : 0) * K) + j;
    const uint32_t *xb = (const uint32_t *)(X + (uint64_t)(rb ? g + 8 : 0) * K) + j;
    const uint32_t steps_total = K / 16;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t c = 0; c < chunks; ++c) {
        asm volatile("cp.async.wait_group %0;" ::"n"(ATTN_GV_STAGES - 2));
        __syncwarp();
        const uint32_t st = base + (c % ATTN_GV_STAGES) * (8 * ROWB) + lr * ROWB;
        const uint32_t s0 = c * (ATTN_GV_CH / 16);
        uint32_t b[ATTN_GV_CH / 32][4];
        for (uint32_t q = 0; q < ATTN_GV_CH / 32; ++q) attn_ldsm_x4(b[q], st + (((q * 4 + lq) ^ lr) << 4));
        __syncwarp();
        issue(c + ATTN_GV_STAGES - 1);
        for (uint32_t q = 0; q < ATTN_GV_CH / 32; ++q) {
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t step = s0 + 2 * q + h;
                if (step >= steps_total) break;
                const uint32_t ko = step * 8;
                uint32_t a[4];
                a[0] = ra ? __ldg(xa + ko) : 0;
                a[1] = rb ? __ldg(xb + ko) : 0;
                a[2] = ra ? __ldg(xa + ko + 4) : 0;
                a[3] = rb ? __ldg(xb + ko + 4) : 0;
                attn_mma(acc, a, b[q][2 * h], b[q][2 * h + 1]);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;");
    for (int half = 0; half < 2; ++half) {
        const uint32_t row = g + half * 8;
        if (row >= M) continue;
        for (int cc = 0; cc < 2; ++cc) {
            const uint32_t n = n0 + 2 * j + cc;
            if (n >= N) continue;
            const float v = acc[half * 2 + cc];
            if (out_f32) ((float *)seg.y[s])[(uint64_t)row * N + n] = v;
            else ((bf16 *)seg.y[s])[(uint64_t)row * N + n] = __float2bfloat16(v);
        }
    }
}

// Bandwidth-bound product for up to 8 rows with fp32 FMAs: a warp owns 4
// weight rows (columns of Y) and one K slice; lanes read 16-byte pieces of
// the rows (a warp instruction covers 256 k values of a row) and sum their
// products; the KS warps of a block share the column group and split K, and
// their sums are added in a fixed order. A row's result depends on K and the
// launch's KS only, not on M. Up to 4 segments (own X, W, Y, N; shared K).
//   Block: 32 * KS threads; grid = total column groups (4 columns each).
template <int MT>
__device__ __forceinline__ void attn_gemv4_impl(const AttnGvSeg &seg, uint32_t nseg, uint32_t M, uint32_t K, uint32_t out_f32) {
    __shared__ float red[16][4][MT];
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5, ks = blockDim.x >> 5;
    uint32_t grp = blockIdx.x, s = 0;
    while (s + 1 < nseg && grp >= (seg.n[s] + 3) / 4) {
        grp -= (seg.n[s] + 3) / 4;
        ++s;
    }
    const uint32_t N = seg.n[s], n0 = grp * 4;
    // K slice of this warp in units of 256 values (the last unit may be partial).
    const uint32_t units = (K + 255) / 256, per = (units + ks - 1) / ks;
    const uint32_t u0 = wi * per, u1 = min(units, u0 + per);
    const uint4 *wr[4];
    bool wok[4];
    for (int c = 0; c < 4; ++c) {
        wok[c] = n0 + c < N;
        wr[c] = (const uint4 *)(seg.w[s] + (uint64_t)(wok[c] ? n0 + c : 0) * K);
    }
    PDL_TRIGGER();
    // Weights do not depend on the previous kernel: prefetch the slice into L2.
#ifdef ATTN_GV4_PREFETCH
    for (int c = 0; c < 4; ++c)
        if (wok[c] && u0 < u1) pdl_prefetch_warp(wr[c] + u0 * 32, (uint64_t)min(K * 2, u1 * 512) - u0 * 512, lane);
#endif
    PDL_WAIT();
    float acc[4][MT];
    for (int c = 0; c < 4; ++c)
        for (int m = 0; m < MT; ++m) acc[c][m] = 0.0f;
    const uint32_t k8 = K / 8;  // 16-byte pieces per row
    // Two units per iteration: 8 loads of 16 bytes in flight per lane.
    for (uint32_t u = u0; u < u1; u += 2) {
      uint4 wv2[2][4];
      for (int h = 0; h < 2; ++h) {
        const uint32_t piece = (u + h) * 32 + lane;
        const bool ok = u + h < u1 && piece < k8;
        for (int c = 0; c < 4; ++c) wv2[h][c] = (ok && wok[c]) ? __ldg(wr[c] + piece) : make_uint4(0, 0, 0, 0);
      }
      for (int h = 0; h < 2; ++h) {
        const uint32_t piece = (u + h) * 32 + lane;
        if (u + h >= u1 || piece >= k8) break;
        const uint4 *wv = wv2[h];
        for (int m = 0; m < MT; ++m) {
            if (m >= (int)M) break;
            const uint4 xv = __ldg((const uint4 *)(seg.x[s] + (uint64_t)m * K) + piece);
            const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
            float xf[8];
            for (int i = 0; i < 4; ++i) {
                xf[2 * i] = __uint_as_float(xw[i] << 16);
                xf[2 * i + 1] = __uint_as_float(xw[i] & 0xffff0000u);
            }
            for (int c = 0; c < 4; ++c) {
                const uint32_t ww[4] = {wv[c].x, wv[c].y, wv[c].z, wv[c].w};
                float a = acc[c][m];
                for (int i = 0; i < 4; ++i) {
                    a = fmaf(__uint_as_float(ww[i] << 16), xf[2 * i], a);
                    a = fmaf(__uint_as_float(ww[i] & 0xffff0000u), xf[2 * i + 1], a);
                }
                acc[c][m] = a;
            }
        }
      }
    }
    for (int c = 0; c < 4; ++c)
        for (int m = 0; m < MT; ++m) {
            float v = acc[c][m];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            acc[c][m] = v;
        }
    if (lane == 0)
        for (int c = 0; c < 4; ++c)
            for (int m = 0; m < MT; ++m) red[wi][c][m] = acc[c][m];
    __syncthreads();
    if (threadIdx.x < 4 * MT) {
        const uint32_t c = threadIdx.x / MT, m = threadIdx.x % MT;
        if (m < M && n0 + c < N) {
            float v = red[0][c][m];
            for (uint32_t w = 1; w < ks; ++w) v += red[w][c][m];
            if (out_f32) ((float *)seg.y[s])[(uint64_t)m * N + n0 + c] = v;
            else ((bf16 *)seg.y[s])[(uint64_t)m * N + n0 + c] = __float2bfloat16(v);
        }
    }
}
#define ATTN_GEMV4(MT)                                                                                                      \
    KERNEL attn_gemv4_##MT(const bf16 *x0, const bf16 *x1, const bf16 *x2, const bf16 *x3, const bf16 *w0, const bf16 *w1, \
                           const bf16 *w2, const bf16 *w3, void *y0, void *y1, void *y2, void *y3, uint32_t n0_,           \
                           uint32_t n1_, uint32_t n2_, uint32_t n3_, uint32_t nseg, uint32_t M, uint32_t K,               \
                           uint32_t out_f32) {                                                                             \
        const AttnGvSeg seg = {{x0, x1, x2, x3}, {w0, w1, w2, w3}, {y0, y1, y2, y3}, {n0_, n1_, n2_, n3_}};               \
        attn_gemv4_impl<MT>(seg, nseg, M, K, out_f32);                                                                     \
    }
ATTN_GEMV4(1)
ATTN_GEMV4(2)
ATTN_GEMV4(4)
ATTN_GEMV4(8)

// Tensor-core product for up to 8 rows with a K split: a warp owns 8
// columns and one K slice. Lane (g, j) loads 16 bytes of weight row g and of
// x row g at k = 32u + 8j; since every k is summed anyway, these 8 values
// serve as the k slots 2j, 2j+1, 8+2j, 8+2j+1 of two mma steps (the same
// slots in x and W). The KS warps of a block split K; their sums are added
// in a fixed order. Results depend on K and KS only, not on M.
//   Block: 32 * KS threads; grid = total 8-column tiles.
KERNEL attn_gemv8(const bf16 *x0, const bf16 *x1, const bf16 *x2, const bf16 *x3, const bf16 *w0, const bf16 *w1,
                  const bf16 *w2, const bf16 *w3, void *y0, void *y1, void *y2, void *y3, uint32_t n0_, uint32_t n1_,
                  uint32_t n2_, uint32_t n3_, uint32_t nseg, uint32_t M, uint32_t K, uint32_t out_f32) {
    const AttnGvSeg seg = {{x0, x1, x2, x3}, {w0, w1, w2, w3}, {y0, y1, y2, y3}, {n0_, n1_, n2_, n3_}};
    __shared__ float red[16][8][8];
    const uint32_t lane = threadIdx.x & 31, wi = threadIdx.x >> 5, ks = blockDim.x >> 5, g = lane >> 2, j = lane & 3;
    uint32_t tile = blockIdx.x, s = 0;
    while (s + 1 < nseg && tile >= (seg.n[s] + 7) / 8) {
        tile -= (seg.n[s] + 7) / 8;
        ++s;
    }
    const uint32_t N = seg.n[s], n0 = tile * 8;
    const uint32_t units = K / 32, per = (units + ks - 1) / ks;
    const uint32_t u0 = wi * per, u1 = min(units, u0 + per);
    const bool wok = n0 + g < N, xok = g < M;
    const uint4 *wr = (const uint4 *)(seg.w[s] + (uint64_t)(wok ? n0 + g : 0) * K) + j;
    const uint4 *xr = (const uint4 *)(seg.x[s] + (uint64_t)(xok ? g : 0) * K) + j;
    PDL_TRIGGER();
    // The first weights do not depend on the previous kernel.
    constexpr int U = 4;
    uint4 wv[U];
    for (int i = 0; i < U; ++i) wv[i] = (wok && u0 + i < u1) ? __ldg(wr + (u0 + i) * 4) : make_uint4(0, 0, 0, 0);
    PDL_WAIT();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t u = u0; u < u1; u += U) {
        uint4 xv[U];
        for (int i = 0; i < U; ++i) xv[i] = (xok && u + i < u1) ? __ldg(xr + (u + i) * 4) : make_uint4(0, 0, 0, 0);
        uint4 nv[U];
        for (int i = 0; i < U; ++i) nv[i] = (wok && u + U + i < u1) ? __ldg(wr + (u + U + i) * 4) : make_uint4(0, 0, 0, 0);
        for (int i = 0; i < U; ++i) {
            const uint32_t a0[4] = {xv[i].x, 0u, xv[i].y, 0u}, a1[4] = {xv[i].z, 0u, xv[i].w, 0u};
            attn_mma(acc, a0, wv[i].x, wv[i].y);
            attn_mma(acc, a1, wv[i].z, wv[i].w);
        }
        for (int i = 0; i < U; ++i) wv[i] = nv[i];
    }
    // acc[0..1]: row g, columns 2j, 2j+1 (rows g + 8 are unused).
    red[wi][g][2 * j] = acc[0];
    red[wi][g][2 * j + 1] = acc[1];
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < 64; e += blockDim.x) {
        const uint32_t m = e >> 3, c = e & 7;
        if (m < M && n0 + c < N) {
            float v = red[0][m][c];
            for (uint32_t w = 1; w < ks; ++w) v += red[w][m][c];
            if (out_f32) ((float *)seg.y[s])[(uint64_t)m * N + n0 + c] = v;
            else ((bf16 *)seg.y[s])[(uint64_t)m * N + n0 + c] = __float2bfloat16(v);
        }
    }
}

// 64 rows per row block. Block: 128 threads = 64 columns.
KERNEL attn_linear_large(const bf16 *X, const bf16 *W, void *Y, uint32_t M, uint32_t N, uint32_t K, uint32_t out_f32) { PDL_ENTRY();
    attn_linear_impl<4, 2, 2>(X, W, Y, M, N, K, out_f32);
}

// One thread per output element, sequential fp32 sum. grid = (ceil(N / block), M).
KERNEL attn_linear_plain(const bf16 *X, const bf16 *W, void *Y, uint32_t M, uint32_t N, uint32_t K, uint32_t out_f32) { PDL_ENTRY();
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
    if (n >= N) return;
    const bf16 *x = X + (uint64_t)m * K, *w = W + (uint64_t)n * K;
    float s = 0.0f;
    for (uint32_t k = 0; k < K; ++k) s += attn_f(x[k]) * attn_f(w[k]);
    if (out_f32) ((float *)Y)[(uint64_t)m * N + n] = s;
    else ((bf16 *)Y)[(uint64_t)m * N + n] = __float2bfloat16(s);
}

// ------------------------------------------------------------------ prologue

// Per-head L2 clip of x * scale to `threshold`; with tau the clipped value is
// rounded to bf16 first, then scaled. Returns values ready to round to bf16.
template <int N, bool REF_ORDER>
__device__ __forceinline__ void attn_l2_clip(const bf16 *x, const bf16 *scale, float threshold, bool has_tau, float tau, float *y) {
    float sq[N];
    for (int i = 0; i < N; ++i) {
        y[i] = attn_f(x[i]) * attn_f(scale[i]);
        sq[i] = y[i] * y[i];
    }
    float sum_sq;
    if (REF_ORDER) {
        if (N == 128) {
            float t[16];
            for (int i = 0; i < 16; ++i) t[i] = attn_sum8(sq + 8 * i);
            sum_sq = attn_butterfly(t, 16);
        } else {
            float t[N / 4];
            for (int i = 0; i < N / 4; ++i) t[i] = attn_sum4(sq + 4 * i);
            sum_sq = attn_butterfly(t, N / 4);
        }
    } else {
        sum_sq = 0.0f;
        for (int i = 0; i < N; ++i) sum_sq += sq[i];
    }
    const float norm = sum_sq > 0.0f ? sum_sq * rsqrt_approx(sum_sq) : 0.0f;
    const float factor = fminf(threshold / (norm + 1e-6f), 1.0f);
    for (int i = 0; i < N; ++i) {
        y[i] = y[i] * factor;
        if (has_tau) y[i] = attn_f(__float2bfloat16(y[i])) * tau;
    }
}

// Clips q and r of one token per block (threads 0..23 = query heads) and
// computes the relative logits rel[head][dist] = r[head] · proj[:, dist];
// the fast tier spreads the distances over the block's warps (128 threads).
//   Q [T][24][128], R [T][24][16], PROJ_T [1024][16] (proj transposed)
//   Q_OUT [T][24][128], REL [T][24][1024]
// tau = 1 + tau_alpha * ln(max((pos + 1) * tau_inv_floor, 1)) when has_tau.
template <bool FAST>
__device__ __forceinline__ void attn_qr_impl(const bf16 *Q, const bf16 *R, const bf16 *q_scale, const bf16 *r_scale,
                                             const bf16 *PROJ_T, bf16 *Q_OUT, bf16 *REL, uint32_t pos0, uint32_t has_tau,
                                             float tau_inv_floor, float tau_alpha, float q_threshold, float r_threshold) {
    __shared__ uint32_t rs[32][ATTN_DREL / 2];
    const uint32_t tok = blockIdx.x, h = threadIdx.x;
    float tau = 1.0f;
    if (has_tau) {
        const float ratio = fmaxf((float)(pos0 + tok + 1) * tau_inv_floor, 1.0f);
        tau = 1.0f + tau_alpha * logf(ratio);
    }
    float r[ATTN_DREL];
    for (int i = 0; i < ATTN_DREL; ++i) r[i] = 0.0f;
    if (h < ATTN_HEADS) {
        const uint64_t row = (uint64_t)tok * ATTN_HEADS + h;
        float q[ATTN_HD];
        attn_l2_clip<ATTN_HD, FAST>(Q + row * ATTN_HD, q_scale + h * ATTN_HD, q_threshold, has_tau, tau, q);
        for (int i = 0; i < ATTN_HD; ++i) Q_OUT[row * ATTN_HD + i] = __float2bfloat16(q[i]);
        attn_l2_clip<ATTN_DREL, FAST>(R + row * ATTN_DREL, r_scale + h * ATTN_DREL, r_threshold, has_tau, tau, r);
        for (int i = 0; i < ATTN_DREL; ++i) r[i] = attn_f(__float2bfloat16(r[i]));
    }
    if (FAST) {
        if (h < 32)
            for (int i = 0; i < ATTN_DREL / 2; ++i) rs[h][i] = attn_pack(r[2 * i], r[2 * i + 1]);
        __syncthreads();
        const uint32_t lane = h & 31, g = lane >> 2, j = lane & 3;
        const uint32_t warps = blockDim.x >> 5, tiles = ATTN_EXTENT / 8 / warps;
        uint32_t a[2][4];
        for (int mt = 0; mt < 2; ++mt) {
            a[mt][0] = rs[mt * 16 + g][j];
            a[mt][1] = rs[mt * 16 + g + 8][j];
            a[mt][2] = rs[mt * 16 + g][4 + j];
            a[mt][3] = rs[mt * 16 + g + 8][4 + j];
        }
        const uint32_t *proj = (const uint32_t *)PROJ_T;
        uint32_t *rel = (uint32_t *)(REL + (uint64_t)tok * ATTN_HEADS * ATTN_EXTENT);
        for (uint32_t nt = (h >> 5) * tiles; nt < ((h >> 5) + 1) * tiles; ++nt) {
            const uint32_t b0 = proj[(nt * 8 + g) * 8 + j], b1 = proj[(nt * 8 + g) * 8 + 4 + j];
            for (int mt = 0; mt < 2; ++mt) {
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                attn_mma(d, a[mt], b0, b1);
                const uint32_t ra = mt * 16 + g, rb = ra + 8;
                if (ra < ATTN_HEADS) rel[ra * (ATTN_EXTENT / 2) + nt * 4 + j] = attn_pack(d[0], d[1]);
                if (rb < ATTN_HEADS) rel[rb * (ATTN_EXTENT / 2) + nt * 4 + j] = attn_pack(d[2], d[3]);
            }
        }
    } else if (h < ATTN_HEADS) {
        bf16 *rel = REL + ((uint64_t)tok * ATTN_HEADS + h) * ATTN_EXTENT;
        for (uint32_t dist = 0; dist < ATTN_EXTENT; ++dist) {
            float s = 0.0f;
            for (int k = 0; k < ATTN_DREL; ++k) s += r[k] * attn_f(PROJ_T[dist * ATTN_DREL + k]);
            rel[dist] = __float2bfloat16(s);
        }
    }
}

// The fast tier with one warp per head (block: 24 warps): lane l holds q
// values 4l..4l+3 and lanes 0..3 the 16 r values. The sums of squares follow
// the reference order of attn_l2_clip exactly (groups of 8 or 4, then the
// butterfly), so the result is the same as attn_qr_impl<true>.
KERNEL attn_qr(const bf16 *Q, const bf16 *R, const bf16 *q_scale, const bf16 *r_scale, const bf16 *PROJ_T, bf16 *Q_OUT,
               bf16 *REL, uint32_t pos0, uint32_t has_tau, float tau_inv_floor, float tau_alpha, float q_threshold,
               float r_threshold) { PDL_ENTRY();
    __shared__ uint32_t rs[32][ATTN_DREL / 2];
    const uint32_t tok = blockIdx.x, lane = threadIdx.x & 31, h = threadIdx.x >> 5;
    float tau = 1.0f;
    if (has_tau) {
        const float ratio = fmaxf((float)(pos0 + tok + 1) * tau_inv_floor, 1.0f);
        tau = 1.0f + tau_alpha * logf(ratio);
    }
    if (threadIdx.x < (32 - ATTN_HEADS) * ATTN_DREL / 2) ((uint32_t *)rs)[ATTN_HEADS * ATTN_DREL / 2 + threadIdx.x] = 0;
    const uint64_t row = (uint64_t)tok * ATTN_HEADS + h;
    {
        // q: 4 values per lane; sum8 of lanes 2i, 2i+1, then the butterfly over the 16 groups.
        const bf16 *x = Q + row * ATTN_HD + 4 * lane;
        const bf16 *sc = q_scale + h * ATTN_HD + 4 * lane;
        float y[4], sq[4];
        for (int i = 0; i < 4; ++i) {
            y[i] = attn_f(x[i]) * attn_f(sc[i]);
            sq[i] = y[i] * y[i];
        }
        const float p0 = sq[0] + sq[2], p1 = sq[1] + sq[3];
        const float o0 = __shfl_xor_sync(0xffffffffu, p0, 1), o1 = __shfl_xor_sync(0xffffffffu, p1, 1);
        float t = (lane & 1) ? (o0 + p0) + (o1 + p1) : (p0 + o0) + (p1 + o1);
        for (int hb = 8; hb > 0; hb >>= 1) t = t + __shfl_xor_sync(0xffffffffu, t, 2 * hb);
        const float norm = t > 0.0f ? t * rsqrt_approx(t) : 0.0f;
        const float factor = fminf(q_threshold / (norm + 1e-6f), 1.0f);
        bf16 *o = Q_OUT + row * ATTN_HD + 4 * lane;
        for (int i = 0; i < 4; ++i) {
            float v = y[i] * factor;
            if (has_tau) v = attn_f(__float2bfloat16(v)) * tau;
            o[i] = __float2bfloat16(v);
        }
    }
    {
        // r: lanes 0..3 hold 4 values (sum4), then the butterfly over the 4 groups.
        const uint32_t l = lane & 3;
        const bf16 *x = R + row * ATTN_DREL + 4 * l;
        const bf16 *sc = r_scale + h * ATTN_DREL + 4 * l;
        float y[4], sq[4];
        for (int i = 0; i < 4; ++i) {
            y[i] = attn_f(x[i]) * attn_f(sc[i]);
            sq[i] = y[i] * y[i];
        }
        float t = (sq[0] + sq[2]) + (sq[1] + sq[3]);
        t = t + __shfl_xor_sync(0xffffffffu, t, 2);
        t = t + __shfl_xor_sync(0xffffffffu, t, 1);
        const float norm = t > 0.0f ? t * rsqrt_approx(t) : 0.0f;
        const float factor = fminf(r_threshold / (norm + 1e-6f), 1.0f);
        float r[4];
        for (int i = 0; i < 4; ++i) {
            float v = y[i] * factor;
            if (has_tau) v = attn_f(__float2bfloat16(v)) * tau;
            r[i] = attn_f(__float2bfloat16(v));
        }
        if (lane < 4) {
            rs[h][2 * l] = attn_pack(r[0], r[1]);
            rs[h][2 * l + 1] = attn_pack(r[2], r[3]);
        }
    }
    __syncthreads();
    const uint32_t g = lane >> 2, j = lane & 3, warps = blockDim.x >> 5;
    uint32_t a[2][4];
    for (int mt = 0; mt < 2; ++mt) {
        a[mt][0] = rs[mt * 16 + g][j];
        a[mt][1] = rs[mt * 16 + g + 8][j];
        a[mt][2] = rs[mt * 16 + g][4 + j];
        a[mt][3] = rs[mt * 16 + g + 8][4 + j];
    }
    const uint32_t *proj = (const uint32_t *)PROJ_T;
    uint32_t *rel = (uint32_t *)(REL + (uint64_t)tok * ATTN_HEADS * ATTN_EXTENT);
    for (uint32_t nt = h; nt < ATTN_EXTENT / 8; nt += warps) {
        const uint32_t b0 = proj[(nt * 8 + g) * 8 + j], b1 = proj[(nt * 8 + g) * 8 + 4 + j];
        for (int mt = 0; mt < 2; ++mt) {
            float dd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            attn_mma(dd, a[mt], b0, b1);
            const uint32_t ra = mt * 16 + g, rb = ra + 8;
            if (ra < ATTN_HEADS) rel[ra * (ATTN_EXTENT / 2) + nt * 4 + j] = attn_pack(dd[0], dd[1]);
            if (rb < ATTN_HEADS) rel[rb * (ATTN_EXTENT / 2) + nt * 4 + j] = attn_pack(dd[2], dd[3]);
        }
    }
}
// The previous fast kernel (one thread per head), kept for comparisons.
KERNEL attn_qr_thread(const bf16 *Q, const bf16 *R, const bf16 *q_scale, const bf16 *r_scale, const bf16 *PROJ_T, bf16 *Q_OUT,
                      bf16 *REL, uint32_t pos0, uint32_t has_tau, float tau_inv_floor, float tau_alpha, float q_threshold,
                      float r_threshold) { PDL_ENTRY();
    attn_qr_impl<true>(Q, R, q_scale, r_scale, PROJ_T, Q_OUT, REL, pos0, has_tau, tau_inv_floor, tau_alpha, q_threshold, r_threshold);
}
KERNEL attn_qr_plain(const bf16 *Q, const bf16 *R, const bf16 *q_scale, const bf16 *r_scale, const bf16 *PROJ_T, bf16 *Q_OUT,
                     bf16 *REL, uint32_t pos0, uint32_t has_tau, float tau_inv_floor, float tau_alpha, float q_threshold,
                     float r_threshold) { PDL_ENTRY();
    attn_qr_impl<false>(Q, R, q_scale, r_scale, PROJ_T, Q_OUT, REL, pos0, has_tau, tau_inv_floor, tau_alpha, q_threshold, r_threshold);
}

__device__ __forceinline__ uint8_t *attn_page(const uint64_t *pages, uint32_t pos_mask, uint32_t page_bits, uint32_t pos,
                                              uint32_t *offset) {
    const uint32_t idx = pos & pos_mask;
    *offset = idx & ((1u << page_bits) - 1);
    return (uint8_t *)pages[idx >> page_bits];
}

// K/V short convolution, K clip / V norm, KV-cache and conv-state insert.
// grid = (rows of this launch, 16): block y = kv head * 2 + stream (0 K, 1 V),
// 128 threads = channels of the head.
//   X [rows of the call][1024] projection of the stream (row 0 at pos_base)
//   static conv:  W [1024][4], tap k applies to position pos - 3 + k
//   dynamic conv: W [4][1024] + DYN [rows][8 heads][4], tap l applies to pos - l
//   RING [ATTN_CONV_CAP][2][1024] conv inputs of earlier positions
// Rows [row0, row0 + grid.x) are processed; taps inside the call come from X,
// earlier ones from RING, positions before 0 are zero.
template <bool FAST>
__device__ __forceinline__ void attn_kv_conv_impl(const bf16 *XK, const bf16 *XV, const bf16 *WK, const bf16 *WV, const bf16 *DK,
                                                  const bf16 *DV, bf16 *RING, const uint64_t *pages, uint32_t pos_mask,
                                                  uint32_t page_bits, uint32_t pos_base, uint32_t row0, uint32_t dynamic,
                                                  float conv_scale, float k_threshold, float v_eps) {
    __shared__ float sq[ATTN_HD];
    __shared__ float total;
    const uint32_t d = threadIdx.x, head = blockIdx.y >> 1, stream = blockIdx.y & 1;
    const uint32_t row = row0 + blockIdx.x, pos = pos_base + row, c = head * ATTN_HD + d;
    const bf16 *X = stream ? XV : XK, *W = stream ? WV : WK, *DYN = stream ? DV : DK;

    const bf16 cur_bits = X[(uint64_t)row * 1024 + c];
    const float cur = attn_f(cur_bits);
    float acc = 0.0f;
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t lag = dynamic ? k : 3 - k;
        float xt = 0.0f;
        if (pos >= lag) {
            if (row >= lag) xt = attn_f(X[(uint64_t)(row - lag) * 1024 + c]);
            else xt = attn_f(RING[((uint64_t)((pos - lag) % ATTN_CONV_CAP) * 2 + stream) * 1024 + c]);
        }
        if (dynamic) {
            const float w = attn_f(W[lag * 1024 + c]) + attn_f(DYN[(uint64_t)row * 32 + head * 4 + lag]);
            acc = k == 0 ? xt * w : fmaf(xt, w, acc);
        } else {
            acc = fmaf(xt, attn_f(W[c * 4 + k]), acc);
        }
    }
    RING[((uint64_t)(pos % ATTN_CONV_CAP) * 2 + stream) * 1024 + c] = cur_bits;
    const float y = attn_f(__float2bfloat16((acc + cur) * conv_scale));

    sq[d] = y * y;
    __syncthreads();
    if (FAST) {
        // Groups of 4 channels, then a butterfly over the 32 groups.
        if (d < 32) {
            float t = attn_sum4(sq + 4 * d);
            for (int h = 16; h > 0; h >>= 1) t += __shfl_xor_sync(0xffffffffu, t, h);
            if (d == 0) total = t;
        }
    } else if (d == 0) {
        float t = 0.0f;
        for (int i = 0; i < ATTN_HD; ++i) t += sq[i];
        total = t;
    }
    __syncthreads();
    const float sum_sq = total;

    uint32_t off;
    uint8_t *page = attn_page(pages, pos_mask, page_bits, pos, &off);
    const uint32_t psize = 1u << page_bits;
    if (stream) {
        const float out = y * rsqrt_approx(sum_sq / (float)ATTN_HD + v_eps);
        bf16 *v = (bf16 *)(page + (uint64_t)psize * 2048 + (uint64_t)(head * (psize / 2) + off / 2) * 512);
        v[d * 2 + (off & 1)] = __float2bfloat16(out);
    } else {
        const float norm = sum_sq > 0.0f ? sum_sq * rsqrt_approx(sum_sq) : 0.0f;
        const float out = y * fminf(k_threshold / (norm + 1e-6f), 1.0f);
        bf16 *kp = (bf16 *)(page + (uint64_t)(head * psize + off) * 256);
        kp[d] = __float2bfloat16(out);
    }
}

KERNEL attn_kv_conv(const bf16 *XK, const bf16 *XV, const bf16 *WK, const bf16 *WV, const bf16 *DK, const bf16 *DV, bf16 *RING,
                    const uint64_t *pages, uint32_t pos_mask, uint32_t page_bits, uint32_t pos_base, uint32_t row0,
                    uint32_t dynamic, float conv_scale, float k_threshold, float v_eps) { PDL_ENTRY();
    attn_kv_conv_impl<true>(XK, XV, WK, WV, DK, DV, RING, pages, pos_mask, page_bits, pos_base, row0, dynamic, conv_scale,
                            k_threshold, v_eps);
}
KERNEL attn_kv_conv_plain(const bf16 *XK, const bf16 *XV, const bf16 *WK, const bf16 *WV, const bf16 *DK, const bf16 *DV,
                          bf16 *RING, const uint64_t *pages, uint32_t pos_mask, uint32_t page_bits, uint32_t pos_base,
                          uint32_t row0, uint32_t dynamic, float conv_scale, float k_threshold, float v_eps) { PDL_ENTRY();
    attn_kv_conv_impl<false>(XK, XV, WK, WV, DK, DV, RING, pages, pos_mask, page_bits, pos_base, row0, dynamic, conv_scale,
                             k_threshold, v_eps);
}

// Copies the cached K and V of positions [pos0, pos0 + n) to plain
// [n][8][128] arrays. One block per position, 128 threads.
KERNEL attn_read_kv(const uint64_t *pages, uint32_t pos_mask, uint32_t page_bits, uint32_t pos0, bf16 *K_OUT, bf16 *V_OUT) { PDL_ENTRY();
    uint32_t off;
    const uint8_t *page = attn_page(pages, pos_mask, page_bits, pos0 + blockIdx.x, &off);
    const uint32_t psize = 1u << page_bits, d = threadIdx.x;
    for (uint32_t h = 0; h < ATTN_KV_HEADS; ++h) {
        const bf16 *k = (const bf16 *)(page + (uint64_t)(h * psize + off) * 256);
        const bf16 *v = (const bf16 *)(page + (uint64_t)psize * 2048 + (uint64_t)(h * (psize / 2) + off / 2) * 512);
        K_OUT[((uint64_t)blockIdx.x * ATTN_KV_HEADS + h) * ATTN_HD + d] = k[d];
        V_OUT[((uint64_t)blockIdx.x * ATTN_KV_HEADS + h) * ATTN_HD + d] = v[d * 2 + (off & 1)];
    }
}

// ------------------------------------------------------------ attention core

// Split-KV relative attention. Keys are processed in absolute blocks of 128
// positions; every (query row, slot) gets an independent online softmax whose
// fp32 partial (o = P·V / l, log2 l-sum) attn_combine merges:
//   window > 0 (local):  slot = key block - first block of the row's window,
//                        grid.x = blocks spanned by the launch, one block each
//   window = 0 (global): slot = grid.x index s < nsplit, running over the
//                        key blocks s, s + nsplit, s + 2 nsplit, ...
// grid = (slots, 8 kv heads, token groups); a warp owns 5 tokens x 3 query
// heads of the kv head (16 MMA rows, one unused); the warps of a block share
// the key and value bytes through the cache.
//   Q   [T][24][128] clipped queries      REL [T][24][1024] relative logits
//   PO  [T][24][nslot][128] fp32          PL  [T][24][nslot] fp32
// Logits are in base 2: s = (q·k) * qk_scale + rel * log2(e), qk_scale
// including the log2(e) factor.
KERNEL attn_core(const bf16 *Q, const bf16 *REL, const uint64_t *pages, uint32_t pos_mask, uint32_t page_bits, uint32_t pos0,
                 uint32_t T, uint32_t window, uint32_t nsplit, uint32_t nslot, float *PO, float *PL, float qk_scale) { PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31, g = lane >> 2, j = lane & 3;
    const uint32_t kvh = blockIdx.y;
    const uint32_t tok0 = (blockIdx.z * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 5;
    if (tok0 >= T) return;
    const uint32_t ntok = min(5u, T - tok0);
    const uint32_t pos_lo = pos0 + tok0, pos_hi = pos_lo + ntok - 1;

    uint32_t first, last, step;
    if (window) {
        first = last = attn_first_block(pos0, window) + blockIdx.x;
        step = 1;
        if (first < attn_first_block(pos_lo, window)) return;
    } else {
        first = blockIdx.x;
        last = pos_hi >> 7;
        step = nsplit;
    }
    if (first > (pos_hi >> 7)) return;

    // The lane's two rows: r = g and g + 8.
    bool valid[2];
    uint32_t qrow[2];
    int32_t pos[2];
    for (int half = 0; half < 2; ++half) {
        const uint32_t r = g + half * 8;
        valid[half] = r < ntok * ATTN_GROUP;
        const uint32_t tok = tok0 + (valid[half] ? r / ATTN_GROUP : 0);
        qrow[half] = tok * ATTN_HEADS + kvh * ATTN_GROUP + r % ATTN_GROUP;
        pos[half] = (int32_t)(pos0 + tok);
    }
    uint32_t aq[8][4];
    {
        const uint32_t *qa = (const uint32_t *)(Q + (uint64_t)qrow[0] * ATTN_HD) + j;
        const uint32_t *qb = (const uint32_t *)(Q + (uint64_t)qrow[1] * ATTN_HD) + j;
        for (int kt = 0; kt < 8; ++kt) {
            aq[kt][0] = valid[0] ? qa[kt * 8] : 0;
            aq[kt][1] = valid[1] ? qb[kt * 8] : 0;
            aq[kt][2] = valid[0] ? qa[kt * 8 + 4] : 0;
            aq[kt][3] = valid[1] ? qb[kt * 8 + 4] : 0;
        }
    }
    const bf16 *rel[2] = {REL + (uint64_t)qrow[0] * ATTN_EXTENT, REL + (uint64_t)qrow[1] * ATTN_EXTENT};

    float m[2] = {ATTN_NEG_INF, ATTN_NEG_INF}, l[2] = {0.0f, 0.0f};
    float o[16][4];
    for (int nt = 0; nt < 16; ++nt)
        for (int i = 0; i < 4; ++i) o[nt][i] = 0.0f;

    const uint32_t psize = 1u << page_bits;
    for (uint32_t b = first; b <= last; b += step) {
        const uint32_t kb = b << 7;
        uint32_t off;
        const uint8_t *page = attn_page(pages, pos_mask, page_bits, kb, &off);
        const uint8_t *kbase = page + (uint64_t)(kvh * psize + off) * 256;
        const uint8_t *vbase = page + (uint64_t)psize * 2048 + (uint64_t)(kvh * (psize / 2) + off / 2) * 512;

        // S = Q·K^T: 16 rows x 128 keys, contracted over the 128 channels.
        float s[16][4];
        for (int nt = 0; nt < 16; ++nt) {
            const uint32_t *kr = (const uint32_t *)(kbase + (uint32_t)(nt * 8 + g) * 256) + j;
            // All 16 operand words of the 8 keys first: their cache misses overlap.
            uint32_t kw[16];
            for (int i = 0; i < 16; ++i) kw[i] = kr[i * 4];
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            for (int kt = 0; kt < 8; ++kt) attn_mma(s[nt], aq[kt], kw[2 * kt], kw[2 * kt + 1]);
        }

        // Scale, relative bias, mask; row maximum.
        float mx[2] = {ATTN_NEG_INF, ATTN_NEG_INF};
        for (int nt = 0; nt < 16; ++nt) {
            for (int half = 0; half < 2; ++half) {
                for (int c = 0; c < 2; ++c) {
                    const int32_t dist = pos[half] - (int32_t)(kb + nt * 8 + 2 * j + c);
                    const bool visible = valid[half] && dist >= 0 && (window == 0 || dist < (int32_t)window);
                    float bias = 0.0f;
                    if (visible && dist < ATTN_EXTENT) bias = attn_f(rel[half][dist]);
                    const float v = visible ? fmaf(s[nt][half * 2 + c], qk_scale, bias * ATTN_LOG2E) : ATTN_NEG_INF;
                    s[nt][half * 2 + c] = v;
                    mx[half] = fmaxf(mx[half], v);
                }
            }
        }
        float alpha[2], m_safe[2];
        for (int half = 0; half < 2; ++half) {
            mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], 1));
            mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], 2));
            const float m_new = fmaxf(m[half], mx[half]);
            m_safe[half] = m_new == ATTN_NEG_INF ? 0.0f : m_new;
            alpha[half] = attn_ex2_ftz(m[half] - m_safe[half]);
            m[half] = m_new;
        }

        // P = 2^(S - m); row sums in the reference order: per 8 keys
        // ((e0+e2)+(e4+e6)) + ((e1+e3)+(e5+e7)), then a butterfly over the 16 groups.
        float t[2][16];
        for (int nt = 0; nt < 16; ++nt) {
            for (int half = 0; half < 2; ++half) {
                float e[2];
                for (int c = 0; c < 2; ++c) {
                    const float p = attn_ex2_ftz(s[nt][half * 2 + c] - m_safe[half]);
                    s[nt][half * 2 + c] = p;
                    float x = p + __shfl_xor_sync(0xffffffffu, p, 1);
                    e[c] = x + __shfl_xor_sync(0xffffffffu, x, 2);
                }
                t[half][nt] = e[0] + e[1];
            }
        }
        for (int half = 0; half < 2; ++half) l[half] = fmaf(l[half], alpha[half], attn_butterfly(t[half], 16));

        // O = O * alpha + P·V, P rounded to bf16, contracted over the keys.
        for (int nt = 0; nt < 16; ++nt) {
            o[nt][0] *= alpha[0];
            o[nt][1] *= alpha[0];
            o[nt][2] *= alpha[1];
            o[nt][3] *= alpha[1];
        }
        for (int kk = 0; kk < 8; ++kk) {
            uint32_t ap[4];
            ap[0] = attn_pack(s[2 * kk][0], s[2 * kk][1]);
            ap[1] = attn_pack(s[2 * kk][2], s[2 * kk][3]);
            ap[2] = attn_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            ap[3] = attn_pack(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            const uint32_t *v0 = (const uint32_t *)(vbase + (uint32_t)(kk * 8 + j) * 512) + g;
            const uint32_t *v1 = (const uint32_t *)(vbase + (uint32_t)(kk * 8 + 4 + j) * 512) + g;
            uint32_t vw[16][2];
            for (int nt = 0; nt < 16; ++nt) {
                vw[nt][0] = v0[nt * 8];
                vw[nt][1] = v1[nt * 8];
            }
            for (int nt = 0; nt < 16; ++nt) attn_mma(o[nt], ap, vw[nt][0], vw[nt][1]);
        }
    }

    for (int half = 0; half < 2; ++half) {
        if (!valid[half]) continue;
        uint32_t slot = blockIdx.x;
        if (window) {
            const uint32_t row_first = attn_first_block((uint32_t)pos[half], window);
            if (first < row_first || first > ((uint32_t)pos[half] >> 7)) continue;
            slot = first - row_first;
        }
        const bool empty = l[half] == 0.0f;
        const float denom = empty ? 1.0f : l[half];
        const uint64_t part = (uint64_t)qrow[half] * nslot + slot;
        if (j == 0) PL[part] = empty ? ATTN_NEG_INF : m[half] + log2f(l[half]);
        float *po = PO + part * ATTN_HD;
        for (int nt = 0; nt < 16; ++nt) {
            po[nt * 8 + 2 * j] = attn_div_full(o[nt][half * 2], denom);
            po[nt * 8 + 2 * j + 1] = attn_div_full(o[nt][half * 2 + 1], denom);
        }
    }
}

// ---------------------------------------------------------- prefill core

// Relative attention for prefill rows, core and combine in one pass: a block
// owns one kv head and ATTN_PF_Q consecutive query tokens (12 warps = 3 query
// heads x 4 groups of 16 tokens; a warp's MMA rows are 16 tokens of one
// head). Key/value tiles of 64 positions are staged in shared memory with
// cp.async (double buffered) and shared by all rows. The math is attn_core's
// (base-2 logits, P rounded to bf16 for P·V) followed by attn_combine's gate
// and sink; only the summation order differs (one online softmax per row).
//   Q [T][24][128], REL [T][24][1024], GATE [T][24][128], SINK [T][24], Y [T][24][128]
// grid = (ceil(T / 64), 8 kv heads), block 384, dynamic shared ATTN_PF_SMEM.
#define ATTN_PF_Q 64
#define ATTN_PF_KT 64
#define ATTN_PF_VSTRIDE 544  // bytes per key pair row (512 + 32 padding)
#define ATTN_PF_KBYTES (ATTN_PF_KT * 256)
#define ATTN_PF_VBYTES (ATTN_PF_KT / 2 * ATTN_PF_VSTRIDE)
#define ATTN_PF_SMEM (2 * (ATTN_PF_KBYTES + ATTN_PF_VBYTES))
KERNEL __launch_bounds__(384, 1) attn_prefill(const bf16 *Q, const bf16 *REL, const uint64_t *pages, uint32_t pos_mask, uint32_t page_bits,
                    uint32_t pos0, uint32_t T, uint32_t window, const bf16 *GATE, const bf16 *SINK, bf16 *Y,
                    float qk_scale) { PDL_ENTRY();
    extern __shared__ __align__(128) uint8_t pf_smem[];
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, j = lane & 3;
    const uint32_t kvh = blockIdx.y, head = kvh * ATTN_GROUP + warp % ATTN_GROUP;
    const uint32_t blk_tok0 = blockIdx.x * ATTN_PF_Q;
    const uint32_t tok0 = blk_tok0 + (warp / ATTN_GROUP) * 16;
    const uint32_t psize = 1u << page_bits;
    // Key range of the block: the window of its first row up to its last row.
    const uint32_t blk_last = min(T, blk_tok0 + ATTN_PF_Q) - 1;
    const uint32_t pos_first = pos0 + blk_tok0, pos_last = pos0 + blk_last;
    const uint32_t key_lo = ((window && pos_first + 1 > window) ? pos_first + 1 - window : 0) & ~(uint32_t)(ATTN_PF_KT - 1);
    const uint32_t ntiles = (pos_last - key_lo) / ATTN_PF_KT + 1;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(pf_smem);

    auto issue = [&](uint32_t t) {
        if (t < ntiles) {
            const uint32_t kb = key_lo + t * ATTN_PF_KT;
            uint32_t off;
            const uint8_t *page = attn_page(pages, pos_mask, page_bits, kb, &off);
            const uint8_t *ksrc = page + (uint64_t)(kvh * psize + off) * 256;
            const uint8_t *vsrc = page + (uint64_t)psize * 2048 + (uint64_t)(kvh * (psize / 2) + off / 2) * 512;
            const uint32_t kdst = sbase + (t & 1) * (ATTN_PF_KBYTES + ATTN_PF_VBYTES), vdst = kdst + ATTN_PF_KBYTES;
            for (uint32_t c = threadIdx.x; c < ATTN_PF_KT * 16; c += blockDim.x) {
                const uint32_t key = c >> 4, ch = c & 15;
                attn_cp16(kdst + key * 256 + ((ch ^ (key & 7)) << 4), ksrc + key * 256 + ch * 16, 16);
            }
            for (uint32_t c = threadIdx.x; c < ATTN_PF_KT / 2 * 32; c += blockDim.x) {
                const uint32_t pr = c >> 5, ch = c & 31;
                attn_cp16(vdst + pr * ATTN_PF_VSTRIDE + ch * 16, vsrc + pr * 512 + ch * 16, 16);
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    issue(0);

    // The lane's rows: tokens tok0 + g and tok0 + g + 8 of query head `head`.
    bool valid[2];
    int32_t pos[2];
    uint64_t qrow[2];
    for (int half = 0; half < 2; ++half) {
        const uint32_t tok = tok0 + g + half * 8;
        valid[half] = tok < T;
        qrow[half] = (uint64_t)(valid[half] ? tok : 0) * ATTN_HEADS + head;
        pos[half] = (int32_t)(pos0 + tok);
    }
    uint32_t aq[8][4];
    {
        const uint32_t *qa = (const uint32_t *)(Q + qrow[0] * ATTN_HD) + j;
        const uint32_t *qb = (const uint32_t *)(Q + qrow[1] * ATTN_HD) + j;
        for (int kt = 0; kt < 8; ++kt) {
            aq[kt][0] = valid[0] ? qa[kt * 8] : 0;
            aq[kt][1] = valid[1] ? qb[kt * 8] : 0;
            aq[kt][2] = valid[0] ? qa[kt * 8 + 4] : 0;
            aq[kt][3] = valid[1] ? qb[kt * 8 + 4] : 0;
        }
    }
    const bf16 *rel[2] = {REL + qrow[0] * ATTN_EXTENT, REL + qrow[1] * ATTN_EXTENT};
    const int32_t warp_pos_hi = (int32_t)(pos0 + min(T - 1, tok0 + 15));
    const int32_t warp_pos_lo = (int32_t)(pos0 + tok0);

    float m[2] = {ATTN_NEG_INF, ATTN_NEG_INF}, l[2] = {0.0f, 0.0f};
    float o[16][4];
    for (int nt = 0; nt < 16; ++nt)
        for (int i = 0; i < 4; ++i) o[nt][i] = 0.0f;
    const uint32_t lr = lane & 7, lq = lane >> 3;

    for (uint32_t t = 0; t < ntiles; ++t) {
        issue(t + 1);
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();
        const uint32_t kb = key_lo + t * ATTN_PF_KT;
        const uint32_t ks = sbase + (t & 1) * (ATTN_PF_KBYTES + ATTN_PF_VBYTES);
        const uint8_t *vs = pf_smem + (t & 1) * (ATTN_PF_KBYTES + ATTN_PF_VBYTES) + ATTN_PF_KBYTES;
        // Skip tiles no row of this warp can see.
        const bool after = (int32_t)kb > warp_pos_hi;
        const bool before = window && (int32_t)(kb + ATTN_PF_KT - 1) + (int32_t)window <= warp_pos_lo;
        if (tok0 < T && !after && !before) {
            float s[8][4];
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
                const uint32_t key = nt * 8 + lr;
                for (int kt = 0; kt < 8; kt += 2) {
                    uint32_t b[4];
                    const uint32_t ch = kt * 2 + lq;
                    attn_ldsm_x4(b, ks + key * 256 + ((ch ^ (key & 7)) << 4));
                    attn_mma(s[nt], aq[kt], b[0], b[1]);
                    attn_mma(s[nt], aq[kt + 1], b[2], b[3]);
                }
            }
            float mx[2] = {ATTN_NEG_INF, ATTN_NEG_INF};
            for (int nt = 0; nt < 8; ++nt)
                for (int half = 0; half < 2; ++half)
                    for (int c = 0; c < 2; ++c) {
                        const int32_t dist = pos[half] - (int32_t)(kb + nt * 8 + 2 * j + c);
                        const bool visible = valid[half] && dist >= 0 && (window == 0 || dist < (int32_t)window);
                        float bias = 0.0f;
                        if (visible && dist < ATTN_EXTENT) bias = attn_f(rel[half][dist]);
                        const float v = visible ? fmaf(s[nt][half * 2 + c], qk_scale, bias * ATTN_LOG2E) : ATTN_NEG_INF;
                        s[nt][half * 2 + c] = v;
                        mx[half] = fmaxf(mx[half], v);
                    }
            float alpha[2], m_safe[2];
            for (int half = 0; half < 2; ++half) {
                mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], 1));
                mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], 2));
                const float m_new = fmaxf(m[half], mx[half]);
                m_safe[half] = m_new == ATTN_NEG_INF ? 0.0f : m_new;
                alpha[half] = attn_ex2_ftz(m[half] - m_safe[half]);
                m[half] = m_new;
            }
            float ls[2] = {0.0f, 0.0f};
            for (int nt = 0; nt < 8; ++nt)
                for (int half = 0; half < 2; ++half)
                    for (int c = 0; c < 2; ++c) {
                        const float pv = attn_ex2_ftz(s[nt][half * 2 + c] - m_safe[half]);
                        s[nt][half * 2 + c] = pv;
                        ls[half] += pv;
                    }
            for (int half = 0; half < 2; ++half) l[half] = fmaf(l[half], alpha[half], ls[half]);
            for (int nt = 0; nt < 16; ++nt) {
                o[nt][0] *= alpha[0];
                o[nt][1] *= alpha[0];
                o[nt][2] *= alpha[1];
                o[nt][3] *= alpha[1];
            }
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t ap[4];
                ap[0] = attn_pack(s[2 * kk][0], s[2 * kk][1]);
                ap[1] = attn_pack(s[2 * kk][2], s[2 * kk][3]);
                ap[2] = attn_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]);
                ap[3] = attn_pack(s[2 * kk + 1][2], s[2 * kk + 1][3]);
                const uint32_t *v0 = (const uint32_t *)(vs + (kk * 8 + j) * ATTN_PF_VSTRIDE) + g;
                const uint32_t *v1 = (const uint32_t *)(vs + (kk * 8 + 4 + j) * ATTN_PF_VSTRIDE) + g;
                for (int nt = 0; nt < 16; ++nt) attn_mma(o[nt], ap, v0[nt * 8], v1[nt * 8]);
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;");

    for (int half = 0; half < 2; ++half) {
        float lt = l[half];
        lt += __shfl_xor_sync(0xffffffffu, lt, 1);
        lt += __shfl_xor_sync(0xffffffffu, lt, 2);
        if (!valid[half]) continue;
        const uint32_t tok = tok0 + g + half * 8;
        const float denom = lt == 0.0f ? 1.0f : lt;
        const float lse2 = lt == 0.0f ? ATTN_NEG_INF : m[half] + log2f(lt);
        const float sink = attn_f(SINK[(uint64_t)tok * ATTN_HEADS + head]);
        const float sg = attn_sigmoid(fmaf(lse2, ATTN_LN2, -sink));
        const bf16 *gate = GATE + ((uint64_t)tok * ATTN_HEADS + head) * ATTN_HD;
        bf16 *y = Y + ((uint64_t)tok * ATTN_HEADS + head) * ATTN_HD;
        for (int nt = 0; nt < 16; ++nt)
            for (int c = 0; c < 2; ++c) {
                const uint32_t dd = nt * 8 + 2 * j + c;
                float out = attn_div_full(o[nt][half * 2 + c], denom);
                out = out * attn_sigmoid(attn_f(gate[dd]));
                out = out * sg;
                y[dd] = __float2bfloat16(out);
            }
    }
}

// Merges the slot partials of attn_core and applies the output gate and the
// attention sink: y = o * sigmoid(gate) * sigmoid(lse - sink).
// grid = (T, 24 heads), 128 threads = channels. nslot is a power of two in
// [4, 64]; slots the row does not use count as empty.
KERNEL attn_combine(const float *PO, const float *PL, const bf16 *GATE, const bf16 *SINK, bf16 *Y, uint32_t pos0, uint32_t window,
                    uint32_t nsplit, uint32_t nslot) { PDL_ENTRY();
    __shared__ float sh_lse[64], sh_w[64], sh_c[64];
    __shared__ float sh_max, sh_sum;
    const uint32_t tok = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const uint32_t pos = pos0 + tok;
    const uint32_t used = window ? (pos >> 7) - attn_first_block(pos, window) + 1 : min(nsplit, (pos >> 7) + 1);
    const uint64_t part = ((uint64_t)tok * ATTN_HEADS + head) * nslot;

    // Slot weights w = 2^(lse - max lse), their sum and the normalized
    // coefficients are the same for all channels: threads 0..nslot-1 and
    // thread 0 compute them once per block.
    if (d < nslot) sh_lse[d] = d < used ? PL[part + d] : ATTN_NEG_INF;
    __syncthreads();
    if (d == 0) {
        float mx = ATTN_NEG_INF;
        for (uint32_t s = 0; s < nslot; ++s) mx = fmaxf(mx, sh_lse[s]);
        sh_max = mx == ATTN_NEG_INF ? 0.0f : mx;
    }
    __syncthreads();
    const float lse_max = sh_max;
    if (d < nslot) sh_w[d] = attn_ex2_ftz(sh_lse[d] - lse_max);
    __syncthreads();
    if (d == 0) {
        float t[64];
        for (uint32_t s = 0; s < nslot; ++s) t[s] = sh_w[s];
        sh_sum = attn_butterfly(t, nslot);
    }
    __syncthreads();
    const float w_sum = sh_sum;
    if (d < nslot) sh_c[d] = attn_div_full(sh_w[d], w_sum == 0.0f ? 1.0f : w_sum);
    __syncthreads();

    // Weighted sum over the slots: groups of 4 as
    // fma(c0, o0, c2*o2) + fma(c1, o1, c3*o3), then a butterfly over the
    // groups. Groups of unused slots contribute exact zeros.
    float z[16];
    const uint32_t groups = nslot / 4, used_groups = (used + 3) / 4;
    for (uint32_t q = 0; q < groups; ++q) {
        z[q] = 0.0f;
        if (q >= used_groups) continue;
        float c[4], ov[4];
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t s = q * 4 + i;
            c[i] = sh_c[s];
            ov[i] = sh_w[s] > 0.0f ? PO[(part + s) * ATTN_HD + d] : 0.0f;
        }
        z[q] = fmaf(c[0], ov[0], c[2] * ov[2]) + fmaf(c[1], ov[1], c[3] * ov[3]);
    }
    float out = attn_butterfly(z, groups);

    const float gate = attn_f(GATE[(uint64_t)tok * (ATTN_HEADS * ATTN_HD) + head * ATTN_HD + d]);
    const float sink = attn_f(SINK[(uint64_t)tok * ATTN_HEADS + head]);
    const float lse = fmaf(attn_lg2_ftz(w_sum) + lse_max, ATTN_LN2, -sink);
    out = out * attn_sigmoid(gate);
    out = out * attn_sigmoid(lse);
    Y[(uint64_t)tok * (ATTN_HEADS * ATTN_HD) + head * ATTN_HD + d] = __float2bfloat16(out);
}

// Whole attention core, gate and sink for one (token, query head) per thread:
// a plain two-pass softmax over the visible keys in natural-log units.
//   s_j = (q · k_j) / sqrt(128) + rel[pos - j]   (rel only for pos - j < 1024)
//   p_j = exp(s_j - max s),  o = sum_j bf16(p_j) v_j / sum_j p_j
//   y   = o * sigmoid(gate) * sigmoid(max s + ln(sum p) - sink)
KERNEL attn_core_plain(const bf16 *Q, const bf16 *REL, const uint64_t *pages, uint32_t pos_mask, uint32_t page_bits,
                       uint32_t pos0, uint32_t T, uint32_t window, const bf16 *GATE, const bf16 *SINK, bf16 *Y, float scale) { PDL_ENTRY();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * ATTN_HEADS) return;
    const uint32_t tok = i / ATTN_HEADS, head = i % ATTN_HEADS, kvh = head / ATTN_GROUP;
    const uint32_t pos = pos0 + tok, psize = 1u << page_bits;
    const uint32_t lo = (window && pos + 1 > window) ? pos + 1 - window : 0;
    const bf16 *q = Q + (uint64_t)i * ATTN_HD, *rel = REL + (uint64_t)i * ATTN_EXTENT;

    float o[ATTN_HD];
    for (int d = 0; d < ATTN_HD; ++d) o[d] = 0.0f;
    float mx = ATTN_NEG_INF, sum = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t key = lo; key <= pos; ++key) {
            uint32_t off;
            const uint8_t *page = attn_page(pages, pos_mask, page_bits, key, &off);
            const bf16 *k = (const bf16 *)(page + (uint64_t)(kvh * psize + off) * 256);
            float s = 0.0f;
            for (int d = 0; d < ATTN_HD; ++d) s += attn_f(q[d]) * attn_f(k[d]);
            s *= scale;
            if (pos - key < ATTN_EXTENT) s += attn_f(rel[pos - key]);
            if (pass == 0) {
                mx = fmaxf(mx, s);
            } else {
                const float p = expf(s - mx);
                sum += p;
                const float pb = attn_f(__float2bfloat16(p));
                const bf16 *v = (const bf16 *)(page + (uint64_t)psize * 2048 + (uint64_t)(kvh * (psize / 2) + off / 2) * 512);
                for (int d = 0; d < ATTN_HD; ++d) o[d] += pb * attn_f(v[d * 2 + (off & 1)]);
            }
        }
    }
    const float lse = mx + logf(sum);
    const float sink = attn_f(SINK[i]);
    const float sink_gate = 1.0f / (1.0f + expf(-(lse - sink)));
    for (int d = 0; d < ATTN_HD; ++d) {
        const float gate = attn_f(GATE[(uint64_t)i * ATTN_HD + d]);
        Y[(uint64_t)i * ATTN_HD + d] = __float2bfloat16(o[d] / sum * (1.0f / (1.0f + expf(-gate))) * sink_gate);
    }
}
