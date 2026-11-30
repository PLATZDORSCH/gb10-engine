#pragma once
#include <stdint.h>
#include <cuda_bf16.h>

typedef __nv_bfloat16 bf16;

// Kernels are looked up by name from Zig, so they need unmangled symbols.
#define KERNEL extern "C" __global__ void

// Programmatic dependent launch: every kernel first lets the next kernel of
// the stream be scheduled, then waits until its predecessor has finished and
// its writes are visible. Without the launch attribute both are no-ops, so a
// kernel must not touch global memory before this.
#define PDL_ENTRY() asm volatile("griddepcontrol.launch_dependents;\n\tgriddepcontrol.wait;" ::: "memory")
// The two halves, for kernels that do independent work (such as prefetching
// weights) before they need their predecessor's results.
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")

// Warp-cooperative L2 prefetch of [p, p + bytes) (a hint; coherent with any
// later writes, which also go through L2).
__device__ __forceinline__ void pdl_prefetch_warp(const void *p, uint64_t bytes, uint32_t lane) {
    const char *c = (const char *)p;
    for (uint64_t off = (uint64_t)lane * 128; off < bytes; off += 32 * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(c + off));
}

// Reciprocal square root as the hardware approximation (not flush-to-zero).
__device__ __forceinline__ float rsqrt_approx(float x) {
    float y;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Warp-level block-scaled FP4 matrix multiply-accumulate of the GB10 (sm_121a):
// D[16x8] += A[16x64] * B[64x8], A and B in E2M1 (4 bit), one UE4M3 scale per
// 16 K elements on each side, fp32 accumulate. Each lane passes 4 words of A,
// 2 words of B, 4 accumulators and one scale word per side.
__device__ __forceinline__ void mma_nvfp4(float d[4], const uint32_t a[4], const uint32_t b[2],
                                          uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ".f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
}
