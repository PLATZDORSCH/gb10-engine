// Chip probes: they establish facts about this GPU that the real kernels rely on.

// Smoke test for the build and launch path.
KERNEL probe_saxpy(float a, const float *x, float *y, uint32_t n) { PDL_ENTRY();
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

// Launch-overhead probe: does nothing useful.
KERNEL probe_noop(uint32_t *counter) { PDL_ENTRY();
    if (blockIdx.x == 0 && threadIdx.x == 0) counter[0] += 1;
}

// Sequential read-rate probe: each block sums its own contiguous slice of
// `words_per_block` 64-bit words, 16 bytes per thread per step.
KERNEL probe_read(const uint64_t *buf, uint64_t words_per_block, uint64_t *out) { PDL_ENTRY();
    const uint64_t *p = buf + (uint64_t)blockIdx.x * words_per_block;
    uint64_t acc = 0;
    for (uint64_t i = (uint64_t)threadIdx.x * 2; i + 1 < words_per_block; i += (uint64_t)blockDim.x * 2) {
        acc += p[i] + p[i + 1];
    }
    __shared__ uint64_t part[1024];
    part[threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t s = 0;
        for (uint32_t t = 0; t < blockDim.x; ++t) s += part[t];
        out[blockIdx.x] = s;
    }
}

// Raw access to the block-scaled FP4 MMA. One warp per block; every block is
// an independent test case whose per-lane operand registers come straight
// from host memory, so the host can discover the fragment layout empirically.
//   a   [tests][32 lanes][4]   b   [tests][32][2]
//   sfa [tests][32]            sfb [tests][32]
//   d   [tests][32][4]  (accumulators start at c_init)
KERNEL probe_mma(const uint32_t *a, const uint32_t *b, const uint32_t *sfa, const uint32_t *sfb,
                 float c_init, float *d) { PDL_ENTRY();
    const uint64_t t = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t *ap = a + (t * 32 + lane) * 4;
    const uint32_t *bp = b + (t * 32 + lane) * 2;
    uint32_t av[4] = {ap[0], ap[1], ap[2], ap[3]};
    uint32_t bv[2] = {bp[0], bp[1]};
    float acc[4] = {c_init, c_init, c_init, c_init};
    mma_nvfp4(acc, av, bv, sfa[t * 32 + lane], sfb[t * 32 + lane]);
    float *dp = d + (t * 32 + lane) * 4;
    dp[0] = acc[0];
    dp[1] = acc[1];
    dp[2] = acc[2];
    dp[3] = acc[3];
}
