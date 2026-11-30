//! Minimal binding to cuBLAS for large bf16 matrix products (prefill), where
//! its tuned tensor-core GEMMs are much faster than our own kernel. It runs on
//! the context current on the calling thread and on the default stream, like
//! the engine's own launches.
const std = @import("std");
const cuda = @import("cuda.zig");
const DevicePtr = cuda.DevicePtr;

const Handle = ?*opaque {};
extern fn cublasCreate_v2(handle: *Handle) c_int;
extern fn cublasDestroy_v2(handle: Handle) c_int;
extern fn cublasGemmEx(
    handle: Handle,
    transa: c_int,
    transb: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const anyopaque,
    a: DevicePtr,
    a_type: c_int,
    lda: c_int,
    b: DevicePtr,
    b_type: c_int,
    ldb: c_int,
    beta: *const anyopaque,
    c: DevicePtr,
    c_type: c_int,
    ldc: c_int,
    compute_type: c_int,
    algo: c_int,
) c_int;

const op_n = 0;
const op_t = 1;
const r_16bf = 14;
const r_32f = 0;
const compute_32f = 68;
const gemm_default = -1;

pub const Blas = struct {
    handle: Handle,

    pub fn init() !Blas {
        var h: Handle = null;
        if (cublasCreate_v2(&h) != 0) return error.CublasInit;
        return .{ .handle = h };
    }

    pub fn deinit(self: *Blas) void {
        _ = cublasDestroy_v2(self.handle);
    }

    /// Row-major y[m, n] = x[m, k] . w[n, k]^T with fp32 accumulation; y is
    /// bf16 or fp32. In cuBLAS's column-major view this is
    /// y^T[n, m] = (w^T)^T[n, k] . x^T[k, m].
    pub fn gemm(self: *const Blas, x: DevicePtr, w: DevicePtr, y: DevicePtr, m: u32, n: u32, k: u32, y_f32: bool) !void {
        const alpha: f32 = 1.0;
        const beta: f32 = 0.0;
        const r = cublasGemmEx(self.handle, op_t, op_n, @intCast(n), @intCast(m), @intCast(k), &alpha, w, r_16bf, @intCast(k), x, r_16bf, @intCast(k), &beta, y, if (y_f32) r_32f else r_16bf, @intCast(n), compute_32f, gemm_default);
        if (r != 0) {
            std.log.err("cublasGemmEx failed with {d}", .{r});
            return error.Cublas;
        }
    }
};
