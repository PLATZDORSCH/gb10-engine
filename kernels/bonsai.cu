// Kernels specific to Bonsai 2 27B (GGUF qwen35 with Prism ternary weights).
//
// Weights: PQ2_0 blocks of 128 weights along k (fp16 scale d, 32 bytes of
// 2-bit codes, weight j of a block in byte j / 4 at bits 2 (j % 4), value
// (code - 1) d) and Q8_0 blocks of 32 (fp16 d, 32 int8). Both are repacked at
// load time into separate code and scale arrays so that rows and pieces are
// 16-byte aligned:
//   pq2: codes [n][k / 4] bytes, scales [n][k / 128] fp16
//   q8:  q [n][k] int8,          scales [n][k / 32]  fp16
//
// Rotated projections (all PQ2_0 weights) expect their input multiplied by a
// +-1 sign vector of the input width and then transformed by the normalized
// Sylvester-Walsh-Hadamard matrix of order 1024 (entries (-1)^popcount(i & j)
// / 32) on every 1024-block. The embedding table is stored in the rotated
// basis: a row is dequantized, transformed, and then multiplied by the signs.

#define B27_BLK 1024
#define B27_OUT_F32 0
#define B27_OUT_BF16 1
#define B27_OUT_LANES 2
// int8 per 32 values like ggml's quantize_q8_1 (d = amax / 127, q =
// round(x / d), d kept as fp16): row r of `width` values is stored as
// width int8 at r * b27_q8_stride(width), followed by width / 32 fp16 scales.
#define B27_OUT_Q8 3

__device__ __host__ __forceinline__ uint32_t b27_q8_stride(uint32_t width) { return width + width / 16; }

// Position of element i of a 1024-block in the lane order of b27_gemv_pq2:
// lane l owns the 32-element chunk l of the block, which it reads in steps of
// 4 elements; step s of all 32 lanes is stored contiguously.
__device__ __forceinline__ uint32_t b27_lane_pos(uint32_t i) {
    const uint32_t lane = i / 32, step = (i % 32) / 4, q = i % 4;
    return (step * 32 + lane) * 4 + q;
}

// Stores the transformed 1024-block `v` (already multiplied by the signs) of
// row `row` at element offset `base` in the requested layout. Needs 256
// threads for B27_OUT_Q8 (8 warps x 4 groups of 32).
__device__ __forceinline__ void b27_store_rot(const float *v, void *out, uint64_t row, uint32_t width, uint32_t base, uint32_t mode) {
    if (mode == B27_OUT_Q8) {
        const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        int8_t *qrow = (int8_t *)out + row * b27_q8_stride(width);
        __half *srow = (__half *)(qrow + width);
#pragma unroll
        for (uint32_t gi = 0; gi < 4; ++gi) {
            const uint32_t gr = warp * 4 + gi;  // group within the block
            const float x = v[gr * 32 + lane] * (1.0f / 32.0f);
            float amax = fabsf(x);
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d = amax / 127.0f;
            qrow[base + gr * 32 + lane] = (int8_t)(amax == 0.0f ? 0.0f : roundf(x / d));
            if (lane == 0) srow[(base / 32) + gr] = __float2half(d);
        }
        return;
    }
    for (uint32_t i = threadIdx.x; i < B27_BLK; i += blockDim.x) {
        const float y = v[i] * (1.0f / 32.0f);
        if (mode == B27_OUT_BF16) ((bf16 *)out)[row * width + base + i] = __float2bfloat16(y);
        else if (mode == B27_OUT_LANES) ((float *)out)[row * width + base + b27_lane_pos(i)] = y;
        else ((float *)out)[row * width + base + i] = y;
    }
}

// ------------------------------------------------------------ repacking

// Grid n rows; threads over the row's blocks.
KERNEL b27_repack_pq2(const uint8_t *src, uint8_t *codes, __half *scales, uint32_t k) { PDL_ENTRY();
    const uint64_t row = blockIdx.x;
    const uint32_t blocks = k / 128;
    for (uint32_t b = threadIdx.x; b < blocks; b += blockDim.x) {
        const uint8_t *s = src + (row * blocks + b) * 34;
        scales[row * blocks + b] = *(const __half *)s;  // 2-byte aligned: 34 is even
        uint8_t *dst = codes + row * (k / 4) + (uint64_t)b * 32;
        for (int i = 0; i < 32; ++i) dst[i] = s[2 + i];
    }
}

KERNEL b27_repack_q8(const uint8_t *src, int8_t *q, __half *scales, uint32_t k) { PDL_ENTRY();
    const uint64_t row = blockIdx.x;
    const uint32_t blocks = k / 32;
    for (uint32_t b = threadIdx.x; b < blocks; b += blockDim.x) {
        const uint8_t *s = src + (row * blocks + b) * 34;
        scales[row * blocks + b] = *(const __half *)s;
        int8_t *dst = q + row * k + (uint64_t)b * 32;
        for (int i = 0; i < 32; ++i) dst[i] = (int8_t)s[2 + i];
    }
}

// ------------------------------------------------------------ Hadamard

// In-place transform of 1024 values in shared memory by 256 threads
// (unnormalized; butterflies with strides 1, 2, ..., 512 like ggml's FWHT).
__device__ __forceinline__ void b27_fwht1024(float *v) {
    for (uint32_t h = 1; h < B27_BLK; h <<= 1) {
        __syncthreads();
        for (uint32_t p = threadIdx.x; p < B27_BLK / 2; p += blockDim.x) {
            const uint32_t i = (p / h) * 2 * h + (p % h), j = i + h;
            const float a = v[i], b = v[j];
            v[i] = a + b;
            v[j] = a - b;
        }
    }
    __syncthreads();
}

// out[t][blk] = H (signs * x[t][perm(blk)]) / 32 for each 1024-block of a row
// of `width`. With perm_rep > 1 the input holds DeltaNet value heads (128
// wide) in tiled order (head kh + r * nk for key head kh, repeat r) and is read
// in grouped order (head kh * rep + r), as the ssm_out weights expect.
// out_mode: B27_OUT_F32 plain fp32; B27_OUT_BF16 plain bf16 (input of a
// cuBLAS product); B27_OUT_LANES fp32 in the lane order of b27_gemv_pq2.
// Grid (rows, width / 1024); 256 threads.
KERNEL b27_rotate(const float *x, const float *signs, void *out, uint32_t width, uint32_t perm_rep, uint32_t out_mode) { PDL_ENTRY();
    __shared__ float v[B27_BLK];
    const uint64_t row = blockIdx.x;
    const uint32_t base = blockIdx.y * B27_BLK;
    const float *xr = x + row * width;
    const uint32_t nk = perm_rep > 1 ? width / 128 / perm_rep : 1;
    for (uint32_t i = threadIdx.x; i < B27_BLK; i += blockDim.x) {
        const uint32_t g = base + i;
        uint32_t src = g;
        if (perm_rep > 1) {
            const uint32_t head = g / 128, d = g % 128;
            const uint32_t kh = head / perm_rep, r = head % perm_rep;
            src = (kh + r * nk) * 128 + d;
        }
        v[i] = xr[src] * signs[g];
    }
    b27_fwht1024(v);
    b27_store_rot(v, out, row, width, base, out_mode);
}

// out[t] = signs * H(dequant(table[ids[t]])) / 32 per 1024-block, fp32 [T][5120].
// Grid (T, 5); 256 threads.
KERNEL b27_embed_pq2(const uint32_t *ids, const uint8_t *codes, const __half *scales, const float *signs, float *out) { PDL_ENTRY();
    __shared__ float v[B27_BLK];
    const uint32_t k = 5120;
    const uint64_t t = blockIdx.x, id = ids[t];
    const uint32_t base = blockIdx.y * B27_BLK;
    for (uint32_t i = threadIdx.x; i < B27_BLK; i += blockDim.x) {
        const uint32_t g = base + i;
        const uint32_t code = (codes[id * (k / 4) + g / 4] >> (2 * (g % 4))) & 3;
        v[i] = ((float)code - 1.0f) * __half2float(scales[id * (k / 128) + g / 128]);
    }
    b27_fwht1024(v);
    for (uint32_t i = threadIdx.x; i < B27_BLK; i += blockDim.x) {
        const uint32_t g = base + i;
        out[t * k + g] = v[i] * (1.0f / 32.0f) * signs[g];
    }
}

// ------------------------------------------------------------ ternary GEMV

// y[m][n] = x[m][k] . W[n][k]^T for at most 8 rows with fp32 activations and
// PQ2 weights. A warp computes B27_COLS adjacent columns: lane l takes the
// 32-weight chunks l, l + 32, ... of k; per chunk the activations of all rows
// are loaded 8 at a time and reused for every column. x is in the lane order
// written by b27_rotate (B27_OUT_LANES), so the loads of a warp are contiguous. A code c becomes the
// float f = 1 + c / 4 with two integer operations (c in the top mantissa
// bits), so per chunk sum_j (c_j - 1) x_j = 4 sum_j f_j x_j - 5 sum_j x_j,
// and the row sum of x is shared by the columns. fp32 accumulation; results
// do not depend on m.
#define B27_COLS 4

// Up to three weights with the same input share a launch: the columns of
// segment 1 follow those of segment 0, and so on (each n a multiple of
// B27_COLS, so a warp's columns lie in one segment).
struct B27Seg {
    const uint8_t *codes;
    const __half *scales;
    float *y;
    uint32_t n;
};

// With ksplit > 1 (a divisor of the warps per block), each group of ksplit
// consecutive warps computes the same columns, warp w of a group taking the
// 1024-blocks w, w + ksplit, ... of k; the partial sums are added in shared
// memory in warp order (for narrow products, whose long rows would otherwise
// leave few warps per SM).
template <int M>
__device__ __forceinline__ void b27_gemv_pq2(const float *x, B27Seg s0, B27Seg s1, B27Seg s2, uint32_t k, uint32_t ksplit) {
    __shared__ float red[4][B27_COLS][M];
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t kstep = ksplit > 1 ? ksplit : 1, kpart = warp % kstep;
    uint64_t col0 = ((uint64_t)blockIdx.x * ((blockDim.x >> 5) / kstep) + warp / kstep) * B27_COLS;
    B27Seg sg = s0;
    if (col0 >= s0.n) {
        col0 -= s0.n;
        sg = s1;
        if (col0 >= s1.n) {
            col0 -= s1.n;
            sg = s2;
            if (col0 >= s2.n) return;
        }
    }
    const uint8_t *codes = sg.codes;
    const __half *scales = sg.scales;
    float *y = sg.y;
    const uint32_t n = sg.n;
    const uint32_t chunks = k / 32;
    {
        // The weights do not depend on the previous kernel: pull this warp's
        // columns into L2 while that kernel finishes (with PDL), then wait
        // for the activations.
        const uint32_t lines = k / 4 / 128, scale_lines = (k / 128 * 2 + 127) / 128;
#pragma unroll
        for (int j = 0; j < B27_COLS; ++j) {
            const uint64_t col = min(col0 + j, (uint64_t)n - 1);
            const uint8_t *cp = codes + col * (k / 4);
            for (uint32_t l = lane + 32 * kpart; l < lines; l += 32 * kstep) asm volatile("prefetch.global.L2 [%0];" ::"l"(cp + l * 128));
            const uint8_t *spp = (const uint8_t *)(scales + col * (k / 128));
            if (kpart == 0 && lane < scale_lines) asm volatile("prefetch.global.L2 [%0];" ::"l"(spp + lane * 128));
        }
    }
    PDL_WAIT();
    float acc[B27_COLS][M];
#pragma unroll
    for (int j = 0; j < B27_COLS; ++j)
#pragma unroll
        for (int r = 0; r < M; ++r) acc[j][r] = 0.f;
    for (uint32_t c = lane + 32 * kpart; c < chunks; c += 32 * kstep) {
        uint2 cw[B27_COLS];
        float d[B27_COLS];
#pragma unroll
        for (int j = 0; j < B27_COLS; ++j) {
            const uint64_t col = min(col0 + j, (uint64_t)n - 1);
            cw[j] = __ldcs((const uint2 *)(codes + col * (k / 4)) + c);
            d[j] = __half2float(__ldg(scales + col * (k / 128) + c / 4));
        }
        float sf[B27_COLS][M], sx[M];
#pragma unroll
        for (int r = 0; r < M; ++r) {
            sx[r] = 0.f;
#pragma unroll
            for (int j = 0; j < B27_COLS; ++j) sf[j][r] = 0.f;
        }
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            float xv[M][8];
#pragma unroll
            for (int r = 0; r < M; ++r) {
                const float4 *xp = (const float4 *)(x + (uint64_t)r * k + (c / 32) * B27_BLK) + (2 * sub) * 32 + lane;
                const float4 a = __ldg(xp), b = __ldg(xp + 32);
                xv[r][0] = a.x; xv[r][1] = a.y; xv[r][2] = a.z; xv[r][3] = a.w;
                xv[r][4] = b.x; xv[r][5] = b.y; xv[r][6] = b.z; xv[r][7] = b.w;
                sx[r] += ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
            }
#pragma unroll
            for (int j = 0; j < B27_COLS; ++j) {
                const uint32_t word = sub < 2 ? cw[j].x : cw[j].y;
                const uint32_t base = 16 * (sub & 1);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    // bits of weight e at base + 2e, moved to bits 21..22
                    const int sh = 21 - (int)base - 2 * e;
                    const uint32_t moved = sh >= 0 ? word << sh : word >> -sh;
                    const float f = __uint_as_float((moved & (3u << 21)) | 0x3f800000u);
#pragma unroll
                    for (int r = 0; r < M; ++r) sf[j][r] = fmaf(f, xv[r][e], sf[j][r]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < B27_COLS; ++j)
#pragma unroll
            for (int r = 0; r < M; ++r) acc[j][r] = fmaf(d[j], fmaf(4.0f, sf[j][r], -5.0f * sx[r]), acc[j][r]);
    }
#pragma unroll
    for (int j = 0; j < B27_COLS; ++j) {
#pragma unroll
        for (int r = 0; r < M; ++r) {
            float v = acc[j][r];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (ksplit > 1) {
                if (lane == 0) red[warp][j][r] = v;
            } else if (lane == 0 && col0 + j < n) y[(uint64_t)r * n + col0 + j] = v;
        }
    }
    if (ksplit > 1) {
        __syncthreads();
        const uint32_t groups = (blockDim.x >> 5) / kstep;
        if (threadIdx.x < groups * B27_COLS * M) {
            const uint32_t gi = threadIdx.x / (B27_COLS * M), rem = threadIdx.x % (B27_COLS * M);
            const uint32_t j = rem / M, r = rem % M;
            col0 = ((uint64_t)blockIdx.x * groups + gi) * B27_COLS;
            float v = 0.f;
            for (uint32_t w = 0; w < kstep; ++w) v += red[gi * kstep + w][j][r];
            if (col0 + j < n) y[(uint64_t)r * n + col0 + j] = v;
        }
    }
}

// The ternary GEMV with int8 activations (B27_OUT_Q8 layout), the
// arithmetic of ggml's vec_dot_pq2_0_q8_1: per 32 weights the codes become
// int8 {-1, 0, 1} by byte permutation, the integer dot product comes from
// dp4a, and d_w * d_x * sum is added in fp32. Same work split as b27_gemv_pq2
// (segments, k split, weight prefetch before the PDL wait).
template <int M>
__device__ __forceinline__ void b27_gemv_pq2_i8(const int8_t *x, B27Seg s0, B27Seg s1, B27Seg s2, uint32_t k, uint32_t ksplit) {
    __shared__ float red[4][B27_COLS][M];
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t kstep = ksplit > 1 ? ksplit : 1, kpart = warp % kstep;
    uint64_t col0 = ((uint64_t)blockIdx.x * ((blockDim.x >> 5) / kstep) + warp / kstep) * B27_COLS;
    B27Seg sg = s0;
    if (col0 >= s0.n) {
        col0 -= s0.n;
        sg = s1;
        if (col0 >= s1.n) {
            col0 -= s1.n;
            sg = s2;
            if (col0 >= s2.n) return;
        }
    }
    const uint8_t *codes = sg.codes;
    const __half *scales = sg.scales;
    float *y = sg.y;
    const uint32_t n = sg.n;
    const uint32_t chunks = k / 32;
    const uint64_t xstride = b27_q8_stride(k);
    {
        const uint32_t lines = k / 4 / 128, scale_lines = (k / 128 * 2 + 127) / 128;
#pragma unroll
        for (int j = 0; j < B27_COLS; ++j) {
            const uint64_t col = min(col0 + j, (uint64_t)n - 1);
            const uint8_t *cp = codes + col * (k / 4);
            for (uint32_t l = lane + 32 * kpart; l < lines; l += 32 * kstep) asm volatile("prefetch.global.L2 [%0];" ::"l"(cp + l * 128));
            const uint8_t *spp = (const uint8_t *)(scales + col * (k / 128));
            if (kpart == 0 && lane < scale_lines) asm volatile("prefetch.global.L2 [%0];" ::"l"(spp + lane * 128));
        }
    }
    PDL_WAIT();
    float acc[B27_COLS][M];
#pragma unroll
    for (int j = 0; j < B27_COLS; ++j)
#pragma unroll
        for (int r = 0; r < M; ++r) acc[j][r] = 0.f;
    for (uint32_t c = lane + 32 * kpart; c < chunks; c += 32 * kstep) {
        uint2 cw[B27_COLS];
        float dw[B27_COLS];
#pragma unroll
        for (int j = 0; j < B27_COLS; ++j) {
            const uint64_t col = min(col0 + j, (uint64_t)n - 1);
            cw[j] = __ldcs((const uint2 *)(codes + col * (k / 4)) + c);
            dw[j] = __half2float(__ldg(scales + col * (k / 128) + c / 4));
        }
        int xi[M][8];
        float dx[M];
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const int8_t *xr = x + (uint64_t)r * xstride;
            const int4 a = __ldg((const int4 *)(xr + c * 32)), b = __ldg((const int4 *)(xr + c * 32) + 1);
            xi[r][0] = a.x; xi[r][1] = a.y; xi[r][2] = a.z; xi[r][3] = a.w;
            xi[r][4] = b.x; xi[r][5] = b.y; xi[r][6] = b.z; xi[r][7] = b.w;
            dx[r] = __half2float(__ldg((const __half *)(xr + k) + c));
        }
#pragma unroll
        for (int j = 0; j < B27_COLS; ++j) {
            // Weights as int8: 0x020100FF maps code 0, 1, 2, 3 to -1, 0, 1, 2.
            int wq[8];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const uint32_t q = ((h < 2 ? cw[j].x : cw[j].y) >> (16 * (h & 1))) & 0xffffu;
                const int qe = __byte_perm(0x020100FF, 0x020100FF, q);
                const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
                wq[2 * h] = __byte_perm(qe, qo, 0x5140);
                wq[2 * h + 1] = __byte_perm(qe, qo, 0x7362);
            }
#pragma unroll
            for (int r = 0; r < M; ++r) {
                int sumi = 0;
#pragma unroll
                for (int e = 0; e < 8; ++e) sumi = __dp4a(xi[r][e], wq[e], sumi);
                acc[j][r] = fmaf(dw[j] * dx[r], (float)sumi, acc[j][r]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < B27_COLS; ++j) {
#pragma unroll
        for (int r = 0; r < M; ++r) {
            float v = acc[j][r];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (ksplit > 1) {
                if (lane == 0) red[warp][j][r] = v;
            } else if (lane == 0 && col0 + j < n) y[(uint64_t)r * n + col0 + j] = v;
        }
    }
    if (ksplit > 1) {
        __syncthreads();
        const uint32_t groups = (blockDim.x >> 5) / kstep;
        if (threadIdx.x < groups * B27_COLS * M) {
            const uint32_t gi = threadIdx.x / (B27_COLS * M), rem = threadIdx.x % (B27_COLS * M);
            const uint32_t j = rem / M, r = rem % M;
            col0 = ((uint64_t)blockIdx.x * groups + gi) * B27_COLS;
            float v = 0.f;
            for (uint32_t w = 0; w < kstep; ++w) v += red[gi * kstep + w][j][r];
            if (col0 + j < n) y[(uint64_t)r * n + col0 + j] = v;
        }
    }
}

#define B27_GEMV_PQ2(M)                                                                                                    \
    KERNEL __launch_bounds__(128, (M) <= 2 ? 4 : (M) <= 4 ? 3 : 2) b27_gemv_pq2_##M(const float *x, uint32_t k, const uint8_t *c0, const __half *sc0, float *y0, uint32_t n0,     \
                            const uint8_t *c1, const __half *sc1, float *y1, uint32_t n1, const uint8_t *c2, const __half *sc2, \
                            float *y2, uint32_t n2, uint32_t ksplit) { PDL_TRIGGER();                                                 \
        b27_gemv_pq2<M>(x, B27Seg{c0, sc0, y0, n0}, B27Seg{c1, sc1, y1, n1}, B27Seg{c2, sc2, y2, n2}, k, ksplit);      \
    }                                                                                                                  \
    KERNEL __launch_bounds__(128, (M) <= 2 ? 4 : (M) <= 4 ? 3 : 2) b27_gemv_pq2_i8_##M(const int8_t *x, uint32_t k,       \
                            const uint8_t *c0, const __half *sc0, float *y0, uint32_t n0, const uint8_t *c1,             \
                            const __half *sc1, float *y1, uint32_t n1, const uint8_t *c2, const __half *sc2, float *y2,  \
                            uint32_t n2, uint32_t ksplit) { PDL_TRIGGER();                                               \
        b27_gemv_pq2_i8<M>(x, B27Seg{c0, sc0, y0, n0}, B27Seg{c1, sc1, y1, n1}, B27Seg{c2, sc2, y2, n2}, k, ksplit);   \
    }
B27_GEMV_PQ2(1)
B27_GEMV_PQ2(2)
B27_GEMV_PQ2(3)
B27_GEMV_PQ2(4)
B27_GEMV_PQ2(5)
B27_GEMV_PQ2(6)
B27_GEMV_PQ2(7)
B27_GEMV_PQ2(8)

// ------------------------------------------------------------ Q8_0 and bf16 GEMV (fp32 activations)

// y[m][n] = x[m][k] . W[n][k]^T, W int8 with an fp16 scale per 32 (Q8_0).
// Warp per column; lane l takes the 16-weight pieces l, l + 32, ...
template <int M>
__device__ __forceinline__ void b27_gemv_q8(const float *x, const int8_t *q, const __half *scales, float *y, uint32_t n, uint32_t k) {
    const uint32_t lane = threadIdx.x & 31;
    const uint64_t col = (uint64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (col >= n) return;
    pdl_prefetch_warp(q + col * k, k, lane);
    pdl_prefetch_warp(scales + col * (k / 32), k / 32 * 2, lane);
    PDL_WAIT();
    const uint4 *wr = (const uint4 *)(q + col * k);
    const __half *sr = scales + col * (k / 32);
    float acc[M];
#pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = 0.f;
    for (uint32_t i = lane; i < k / 16; i += 32) {
        const uint4 wv = __ldcs(wr + i);
        const float s = __half2float(__ldg(sr + i / 2));
        const int8_t *wb = (const int8_t *)&wv;
        float w[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) w[e] = (float)wb[e] * s;
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const float4 *xp = (const float4 *)(x + (uint64_t)r * k + i * 16);
            float a = acc[r];
#pragma unroll
            for (int v4 = 0; v4 < 4; ++v4) {
                const float4 xv = __ldg(xp + v4);
                a = fmaf(w[4 * v4], xv.x, a);
                a = fmaf(w[4 * v4 + 1], xv.y, a);
                a = fmaf(w[4 * v4 + 2], xv.z, a);
                a = fmaf(w[4 * v4 + 3], xv.w, a);
            }
            acc[r] = a;
        }
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
        float v = acc[r];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) y[(uint64_t)r * n + col] = v;
    }
}

// The same with bf16 weights (DeltaNet alpha / beta projections).
template <int M>
__device__ __forceinline__ void b27_gemv_bf16(const float *x, const bf16 *w, float *y, uint32_t n, uint32_t k) {
    const uint32_t lane = threadIdx.x & 31;
    const uint64_t col = (uint64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (col >= n) return;
    const uint4 *wr = (const uint4 *)(w + col * k);
    float acc[M];
#pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = 0.f;
    for (uint32_t i = lane; i < k / 8; i += 32) {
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
            const float4 *xp = (const float4 *)(x + (uint64_t)r * k + i * 8);
            const float4 a4 = __ldg(xp), b4 = __ldg(xp + 1);
            float a = acc[r];
            a = fmaf(wf[0], a4.x, a); a = fmaf(wf[1], a4.y, a); a = fmaf(wf[2], a4.z, a); a = fmaf(wf[3], a4.w, a);
            a = fmaf(wf[4], b4.x, a); a = fmaf(wf[5], b4.y, a); a = fmaf(wf[6], b4.z, a); a = fmaf(wf[7], b4.w, a);
            acc[r] = a;
        }
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
        float v = acc[r];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) y[(uint64_t)r * n + col] = v;
    }
}

#define B27_GEMV_Q8(M)                                                                                                    \
    KERNEL b27_gemv_q8_##M(const float *x, const int8_t *q, const __half *scales, float *y, uint32_t n, uint32_t k) { PDL_TRIGGER();  \
        b27_gemv_q8<M>(x, q, scales, y, n, k);                                                                            \
    }                                                                                                                     \
    KERNEL b27_gemv_bf16_##M(const float *x, const bf16 *w, float *y, uint32_t n, uint32_t k) { PDL_ENTRY(); b27_gemv_bf16<M>(x, w, y, n, k); }
B27_GEMV_Q8(1)
B27_GEMV_Q8(2)
B27_GEMV_Q8(3)
B27_GEMV_Q8(4)
B27_GEMV_Q8(5)
B27_GEMV_Q8(6)
B27_GEMV_Q8(7)
B27_GEMV_Q8(8)

// ------------------------------------------------------------ prefill helpers

// bf16 copy of rows [row0, row0 + rows) of a PQ2 weight: out [rows][k].
// Grid (rows, k / 1024); 256 threads, 4 weights each.
KERNEL b27_dequant_pq2(const uint8_t *codes, const __half *scales, bf16 *out, uint32_t k, uint32_t row0) { PDL_ENTRY();
    const uint64_t r = blockIdx.x, row = row0 + r;
    const uint32_t g = blockIdx.y * 1024 + threadIdx.x * 4;
    const uint32_t byte = codes[row * (k / 4) + g / 4];
    const float d = __half2float(scales[row * (k / 128) + g / 128]);
    __nv_bfloat162 lo = __floats2bfloat162_rn(((float)(byte & 3) - 1.0f) * d, ((float)((byte >> 2) & 3) - 1.0f) * d);
    __nv_bfloat162 hi = __floats2bfloat162_rn(((float)((byte >> 4) & 3) - 1.0f) * d, ((float)((byte >> 6) & 3) - 1.0f) * d);
    __nv_bfloat162 *dst = (__nv_bfloat162 *)(out + r * k + g);
    dst[0] = lo;
    dst[1] = hi;
}

// bf16 copy of a Q8 weight [n][k]. Grid (n, k / 1024); 256 threads.
KERNEL b27_dequant_q8(const int8_t *q, const __half *scales, bf16 *out, uint32_t k) { PDL_ENTRY();
    const uint64_t row = blockIdx.x;
    const uint32_t g = blockIdx.y * 1024 + threadIdx.x * 4;
    const float d = __half2float(scales[row * (k / 32) + g / 32]);
    for (int e = 0; e < 4; ++e) out[row * k + g + e] = __float2bfloat16((float)q[row * k + g + e] * d);
}

// bf16 copy of fp32 values. Grid over n.
KERNEL b27_to_bf16(const float *x, bf16 *out, uint64_t n) { PDL_ENTRY();
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(x[i]);
}

// ------------------------------------------------------------ fused rotations (decode and prefill)

// Residual update, RMSNorm (weights used as stored, ggml convention) and
// rotation of one row of 5120:
//   if delta: x_out = x_in + delta (else x_in is the row)
//   n = row * rsqrt(mean(row^2) + eps) * w      (written to n_out when given)
//   rot_out = H(signs * n) / 32 per 1024-block  (layout `mode`)
// With grid (T, 5), block (row, b) handles 1024-block b and every block
// computes the row's sum of squares itself in the same order (so all get the
// same value); with grid (T, 1) (many rows) one block does all five blocks
// of its row. Each writes its part of x_out, which must not alias x_in.
// 256 threads.
KERNEL __launch_bounds__(256) b27_norm_rot(const float *x_in, const float *delta_all, float *x_out, const float *w, float *n_out,
                                           const float *signs, void *rot_out, float eps, uint32_t mode) {
    PDL_ENTRY();
    constexpr uint32_t D = 5120;
    __shared__ float v[B27_BLK];
    __shared__ float scratch[32];
    const uint64_t row = blockIdx.x;
    const float *xr = x_in + row * D;
    const float *dr = delta_all ? delta_all + row * D : nullptr;
    float ss = 0.f;
    for (uint32_t i = threadIdx.x; i < D / 4; i += blockDim.x) {
        float4 a = ((const float4 *)xr)[i];
        if (dr) {
            const float4 b = ((const float4 *)dr)[i];
            a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        }
        ss += (a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w);
    }
    const float rstd = rsqrtf(qw_block_sum(ss, scratch) / D + eps);
    const uint32_t b_first = gridDim.y == 1 ? 0 : blockIdx.y, b_end = gridDim.y == 1 ? D / B27_BLK : blockIdx.y + 1;
    for (uint32_t b = b_first; b < b_end; ++b) {
        const uint32_t base = b * B27_BLK;
        if (b != b_first) __syncthreads();  // v is still being stored
        for (uint32_t i = threadIdx.x; i < B27_BLK; i += blockDim.x) {
            const uint64_t d = base + i;
            float a = xr[d];
            if (dr) {
                a += dr[d];
                x_out[row * D + d] = a;
            }
            const float n = (a * rstd) * w[d];
            if (n_out) n_out[row * D + d] = n;
            v[i] = n * signs[d];
        }
        b27_fwht1024(v);
        b27_store_rot(v, rot_out, row, D, base, mode);
    }
}

// out = rotation of silu(gate) * up (fp32, ggml order) for rows of `width`.
// Grid (T, width / 1024); 256 threads.
KERNEL b27_silu_rot(const float *gate, const float *up, const float *signs, void *out, uint32_t width, uint32_t mode) { PDL_ENTRY();
    __shared__ float v[B27_BLK];
    const uint64_t row = blockIdx.x;
    const uint32_t base = blockIdx.y * B27_BLK;
    for (uint32_t i = threadIdx.x; i < B27_BLK; i += blockDim.x) {
        const uint64_t idx = row * width + base + i;
        v[i] = qw_silu(gate[idx]) * up[idx] * signs[base + i];
    }
    b27_fwht1024(v);
    b27_store_rot(v, out, row, width, base, mode);
}

// Gated RMSNorm of the DeltaNet output (value heads of 128 in tiled order)
// fused with the grouped reordering and rotation before ssm_out:
//   y[head] = w * (o[head] * rsqrt(mean(o[head]^2) + eps)) * silu(z[head])
// Block b covers grouped heads 8b .. 8b + 7 (one warp each). n_heads value
// heads, rep value heads per key head. Grid (T, n_heads * 128 / 1024); 256 threads.
KERNEL b27_gdn_norm_rot(const float *o, const float *z, const float *w, const float *signs, void *out, float eps, uint32_t n_heads,
                        uint32_t rep, uint32_t mode) { PDL_ENTRY();
    __shared__ float v[B27_BLK];
    const uint64_t row = blockIdx.x;
    const uint32_t width = n_heads * 128;
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t gh = blockIdx.y * 8 + warp;  // grouped head
    const uint32_t nk = n_heads / rep;
    const uint32_t src = (gh / rep) + (gh % rep) * nk;  // tiled head
    const float4 xv = *(const float4 *)(o + row * width + src * 128 + lane * 4);
    float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float rstd = rsqrtf(ss / 128 + eps);
    const float4 zv = *(const float4 *)(z + row * width + src * 128 + lane * 4);
    const float xs[4] = {xv.x, xv.y, xv.z, xv.w}, zs[4] = {zv.x, zv.y, zv.z, zv.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint32_t d = lane * 4 + e, i = warp * 128 + d;
        v[i] = (w[d] * (xs[e] * rstd)) * qw_silu(zs[e]) * signs[blockIdx.y * B27_BLK + i];
    }
    b27_fwht1024(v);
    b27_store_rot(v, out, row, width, blockIdx.y * B27_BLK, mode);
}

// The DeltaNet alpha and beta projections (bf16 weights [n][k], n small) of
// up to 8 fp32 rows in one launch: block c < n computes column c of a, block
// n + c column c of b; its 8 warps split k and add up in shared memory.
// Grid 2n; 256 threads.
template <int M>
__device__ __forceinline__ void b27_ab(const float *x, const bf16 *wa, const bf16 *wb, float *ya, float *yb, uint32_t n, uint32_t k) {
    __shared__ float part[8][M];
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const bool is_b = blockIdx.x >= n;
    const uint32_t col = is_b ? blockIdx.x - n : blockIdx.x;
    const uint4 *wr = (const uint4 *)((is_b ? wb : wa) + (uint64_t)col * k);
    float acc[M];
#pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = 0.f;
    for (uint32_t i = threadIdx.x; i < k / 8; i += blockDim.x) {
        const uint4 wv = __ldg(wr + i);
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
            const float4 *xp = (const float4 *)(x + (uint64_t)r * k + i * 8);
            const float4 a4 = __ldg(xp), b4 = __ldg(xp + 1);
            float a = acc[r];
            a = fmaf(wf[0], a4.x, a); a = fmaf(wf[1], a4.y, a); a = fmaf(wf[2], a4.z, a); a = fmaf(wf[3], a4.w, a);
            a = fmaf(wf[4], b4.x, a); a = fmaf(wf[5], b4.y, a); a = fmaf(wf[6], b4.z, a); a = fmaf(wf[7], b4.w, a);
            acc[r] = a;
        }
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
        float v = acc[r];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) part[warp][r] = v;
    }
    __syncthreads();
    if (threadIdx.x < M) {
        float s = 0.f;
        for (int w = 0; w < 8; ++w) s += part[w][threadIdx.x];
        (is_b ? yb : ya)[(uint64_t)threadIdx.x * n + col] = s;
    }
}

#define B27_AB(M) \
    KERNEL b27_ab_##M(const float *x, const bf16 *wa, const bf16 *wb, float *ya, float *yb, uint32_t n, uint32_t k) { PDL_ENTRY(); b27_ab<M>(x, wa, wb, ya, yb, n, k); }
B27_AB(1)
B27_AB(2)
B27_AB(3)
B27_AB(4)
B27_AB(5)
B27_AB(6)
B27_AB(7)
B27_AB(8)

// ------------------------------------------------------------ ternary prefill GEMM

// y[m][n] (fp32) = x[m][k] (bf16, rotated) . W[n][k]^T for many rows, on the
// tensor cores (bf16 MMA, fp32 accumulation). The PQ2 codes stay 2-bit in
// shared memory; each lane builds its B fragments in registers: a weight is
// bf16(d) negated, zero or bf16(d) (byte permutation from a small table), so
// the values equal the bf16 dequantization (c - 1) * d with d rounded to
// bf16. No dequantized copy of the weight is written.
// Block tile 128 x 128 (m x n), k steps of 64, 8 warps of 64 x 32, two
// stages via cp.async. Requires n % 128 == 0, k % 128 == 0.
// Grid (n / 128, ceil(m / 128)); 256 threads; dynamic shared memory B27G_SMEM.
#define B27G_BM 128
#define B27G_BN 128
#define B27G_BK 64
#define B27G_LD (B27G_BK + 8)  // padded x row (bf16): conflict-free ldmatrix
#define B27G_XS (B27G_BM * B27G_LD * 2)
#define B27G_WS (B27G_BN * (B27G_BK / 4))
#define B27G_SMEM (2 * (B27G_XS + B27G_WS))

__device__ __forceinline__ void b27g_ldmatrix_x4(uint32_t r[4], const void *p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void b27g_cp16(void *dst, const void *src, bool valid) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    const int n = valid ? 16 : 0;  // zero-fill rows past m
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(n));
}

// Two bf16 weights from a nibble (codes c0 | c1 << 2): table bytes 0-1 hold
// -d, 2-3 zero, 4-5 +d; code c selects bytes 2c, 2c + 1.
__device__ __forceinline__ uint32_t b27g_pair(uint32_t nib, uint32_t t0, uint32_t t1) {
    const uint32_t sel = 0x1010u + 0x22u * (nib & 3u) + 0x2200u * (nib >> 2);
    return __byte_perm(t0, t1, sel);
}

KERNEL __launch_bounds__(256, 2) b27_gemm_pq2(const bf16 *x, const uint8_t *codes, const __half *scales, float *y, uint32_t m, uint32_t n, uint32_t k) {
    PDL_ENTRY();
    extern __shared__ __align__(16) unsigned char b27g_smem[];
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t g = lane >> 2, t4 = lane & 3;
    const uint32_t n0 = blockIdx.x * B27G_BN, m0 = blockIdx.y * B27G_BM;
    const uint32_t wm = (warp / 4) * 64, wn = (warp % 4) * 32;  // warp tile origin
    const uint32_t steps = k / B27G_BK;
    auto xs = [&](uint32_t buf) { return (bf16 *)(b27g_smem + buf * (B27G_XS + B27G_WS)); };
    auto wc = [&](uint32_t buf) { return b27g_smem + buf * (B27G_XS + B27G_WS) + B27G_XS; };

    // One step: x 128 rows x 128 bytes (4 pieces per thread), codes 128 rows
    // x 16 bytes (threads 0..127).
    auto load = [&](uint32_t s, uint32_t buf) {
        bf16 *xb = xs(buf);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t p = tid + i * 256, r = p / 8, c = (p % 8) * 8;
            const bool valid = m0 + r < m;
            const bf16 *src = x + (uint64_t)(valid ? m0 + r : 0) * k + (uint64_t)s * B27G_BK + c;
            b27g_cp16(xb + r * B27G_LD + c, src, valid);
        }
        if (tid < B27G_BN) b27g_cp16(wc(buf) + tid * 16, codes + (uint64_t)(n0 + tid) * (k / 4) + (uint64_t)s * (B27G_BK / 4), true);
        asm volatile("cp.async.commit_group;");
    };

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

    load(0, 0);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    for (uint32_t s = 0; s < steps; ++s) {
        const uint32_t buf = s & 1;
        if (s + 1 < steps) load(s + 1, buf ^ 1);
        // Tables of the 4 columns this lane serves (n = wn + 8 j + g).
        uint32_t t0[4], t1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t row = n0 + wn + j * 8 + g;
            const __nv_bfloat16 db = __float2bfloat16(__half2float(__ldg(scales + (uint64_t)row * (k / 128) + (s * B27G_BK) / 128)));
            const uint32_t dbits = __bfloat16_as_ushort(db);
            t0[j] = (dbits ^ 0x8000u);  // bytes 0-1: -d, bytes 2-3: 0
            t1[j] = dbits;              // bytes 4-5: +d
        }
        const bf16 *xb = xs(buf);
        const uint8_t *wb = wc(buf);
#pragma unroll
        for (int kk = 0; kk < B27G_BK; kk += 16) {
            uint32_t a[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                b27g_ldmatrix_x4(a[i], xb + (wm + i * 16 + (lane % 16)) * B27G_LD + kk + (lane / 16) * 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // Codes of k = kk .. kk + 15 of column n: one 32-bit word.
                const uint32_t word = *(const uint32_t *)(wb + (wn + j * 8 + g) * 16 + kk / 4);
                // b0: k = kk + 2 t4 (+1); b1: k = kk + 8 + 2 t4 (+1).
                const uint32_t b0 = b27g_pair((word >> (8 * (t4 / 2) + 4 * (t4 % 2))) & 15u, t0[j], t1[j]);
                const uint32_t b1 = b27g_pair((word >> (8 * (2 + t4 / 2) + 4 * (t4 % 2))) & 15u, t0[j], t1[j]);
#pragma unroll
                for (int i = 0; i < 4; ++i) qwa_mma(bf16(), acc[i][j], a[i], b0, b1);
            }
        }
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
    }
    // Accumulator (i, j): rows wm + 16 i + g (+ 8), columns wn + 8 j + 2 t (+ 1).
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t col = n0 + wn + j * 8 + 2 * t4;
            const uint32_t r0 = m0 + wm + i * 16 + g, r1 = r0 + 8;
            if (r0 < m) *(float2 *)(y + (uint64_t)r0 * n + col) = make_float2(acc[i][j][0], acc[i][j][1]);
            if (r1 < m) *(float2 *)(y + (uint64_t)r1 * n + col) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
    }
}
