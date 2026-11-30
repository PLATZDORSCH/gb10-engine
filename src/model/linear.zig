//! bf16 matrix product y[m, n] = x[m, k] · w[n, k]^T on the tensor cores
//! (kernels/attention.cu). Each output element is one chain of 16-wide
//! `mma.sync` steps over k in ascending order with an fp32 accumulator, the
//! same arithmetic as the reference's low-M projection kernel, so a row's
//! result does not depend on how many rows share the call.
const std = @import("std");
const cuda = @import("../cuda.zig");
const DevicePtr = cuda.DevicePtr;
const Blas = @import("../cublas.zig").Blas;

/// One cuBLAS handle for all Linear instances of the process, made on first use.
var shared_blas: ?Blas = null;

pub const Output = enum(u32) { bf16 = 0, f32 = 1 };

pub const Linear = struct {
    gpu: *const cuda.Gpu,
    small: cuda.Function,
    large: cuda.Function,
    plain: cuda.Function,
    gemv: cuda.Function,
    /// attn_gemv4_{1,2,4,8}.
    gemv4: [4]cuda.Function,
    gemv8: cuda.Function,
    /// Which kernel serves up to 8 rows: 0 fp32 (attn_gemv4), 1 tensor cores (attn_gemv8).
    mode8: u32,
    /// Warps a tensor-core launch aims for through its K split.
    target_warps: u32,
    /// From this many 8-column tiles on, the exact streaming kernel runs.
    stream_tiles: u32,
    /// Use the exact single-chain attn_gemv instead of attn_gemv4.
    exact: bool,
    /// Use attn_linear_small instead of attn_gemv (for comparisons).
    old_small: bool,

    pub fn init(gpu: *const cuda.Gpu) !Linear {
        return .{
            .gpu = gpu,
            .small = try gpu.function("attn_linear_small"),
            .large = try gpu.function("attn_linear_large"),
            .plain = try gpu.function("attn_linear_plain"),
            .gemv = try gpu.function("attn_gemv"),
            .gemv4 = .{ try gpu.function("attn_gemv4_1"), try gpu.function("attn_gemv4_2"), try gpu.function("attn_gemv4_4"), try gpu.function("attn_gemv4_8") },
            .exact = std.c.getenv("INK_EXACT_LINEAR") != null,
            .gemv8 = try gpu.function("attn_gemv8"),
            .stream_tiles = if (std.c.getenv("INK_STREAM_TILES")) |v| std.fmt.parseInt(u32, std.mem.span(v), 10) catch 8192 else 8192,
            .target_warps = if (std.c.getenv("INK_GEMV_WARPS")) |v| std.fmt.parseInt(u32, std.mem.span(v), 10) catch 768 else 768,
            .mode8 = if (std.c.getenv("INK_GEMV_MODE")) |v| std.fmt.parseInt(u32, std.mem.span(v), 10) catch 1 else 1,
            .old_small = std.c.getenv("INK_OLD_LINEAR") != null,
        };
    }

    /// x: bf16 [m, k], w: bf16 [n, k], y: bf16 or fp32 [m, n]. k must be a
    /// multiple of 16; x and w must be 4-byte aligned. Up to 16 rows read
    /// every weight byte exactly once; more rows run in blocks of 64.
    pub fn run(self: *const Linear, x: DevicePtr, w: DevicePtr, y: DevicePtr, m: u32, n: u32, k: u32, out: Output) (cuda.Error || error{UnsupportedOperandLayout})!void {
        if (k % 16 != 0 or x % 4 != 0 or w % 4 != 0) return error.UnsupportedOperandLayout;
        if (m == 0) return;
        const args = .{ x, w, y, m, n, k, @backingInt(out) };
        if (m <= 8 and k % 8 == 0 and x % 16 == 0 and w % 16 == 0 and !self.old_small and !self.exact) {
            return self.runMulti(&.{.{ .x = x, .w = w, .y = y, .n = n }}, m, k, out);
        } else if (m > 16 and n > 64 and !self.exact and !self.old_small) {
            // Prefill-sized products: cuBLAS tensor-core GEMM.
            if (shared_blas == null) shared_blas = Blas.init() catch return error.UnsupportedOperandLayout;
            return shared_blas.?.gemm(x, w, y, m, n, k, out == .f32) catch error.UnsupportedOperandLayout;
        } else if (m <= 16 and k % 16 == 0 and !self.old_small) {
            return self.runMulti(&.{.{ .x = x, .w = w, .y = y, .n = n }}, m, k, out);
        } else if (m <= 16) {
            try self.gpu.launch(self.small, .{ divCeil(n, 64), 1, 1 }, .{ 256, 1, 1 }, args);
        } else {
            try self.gpu.launch(self.large, .{ divCeil(n, 64), divCeil(m, 64), 1 }, .{ 128, 1, 1 }, args);
        }
    }

    pub const Segment = struct { x: DevicePtr, w: DevicePtr, y: DevicePtr, n: u32 };

    /// Up to 4 products y = x · w^T of up to 16 rows with the same k in one
    /// launch; each gives the same bits as `run` alone. k % 16 == 0.
    pub fn runMulti(self: *const Linear, segs: []const Segment, m: u32, k: u32, out: Output) !void {
        if (segs.len == 0 or segs.len > 4 or m == 0 or m > 16 or k % 16 != 0) return error.UnsupportedOperandLayout;
        if (self.old_small) {
            for (segs) |s| try self.run(s.x, s.w, s.y, m, s.n, k, out);
            return;
        }
        var x: [4]DevicePtr = @splat(0);
        var w: [4]DevicePtr = @splat(0);
        var y: [4]DevicePtr = @splat(0);
        var n: [4]u32 = @splat(0);
        var tiles: u32 = 0;
        var groups: u32 = 0;
        for (segs, 0..) |s, i| {
            if (s.x % 16 != 0 or s.w % 16 != 0 or (k * 2) % 16 != 0) return error.UnsupportedOperandLayout;
            groups += divCeil(s.n, 4);
            x[i] = s.x;
            w[i] = s.w;
            y[i] = s.y;
            n[i] = s.n;
            tiles += divCeil(s.n, 8);
        }
        // Very wide products (the output head) have parallelism enough for
        // the exact single-chain kernel, which streams them faster.
        if (tiles >= self.stream_tiles and k % 16 == 0) {
            return self.gpu.launch(self.gemv, .{ divCeil(tiles, 2), 1, 1 }, .{ 64, 1, 1 }, .{
                x[0], x[1], x[2], x[3], w[0], w[1], w[2], w[3], y[0], y[1], y[2], y[3],
                n[0], n[1], n[2], n[3], @as(u32, @intCast(segs.len)), m, k, @backingInt(out),
            });
        }
        if (m <= 8 and !self.exact and self.mode8 == 1 and k % 32 == 0) {
            const units = k / 32;
            var ks: u32 = 1;
            while (ks < 16 and ks * 8 <= units and tiles * ks < self.target_warps) ks *= 2;
            return self.gpu.launch(self.gemv8, .{ tiles, 1, 1 }, .{ 32 * ks, 1, 1 }, .{
                x[0], x[1], x[2], x[3], w[0], w[1], w[2], w[3], y[0], y[1], y[2], y[3],
                n[0], n[1], n[2], n[3], @as(u32, @intCast(segs.len)), m, k, @backingInt(out),
            });
        }
        if (m <= 8 and !self.exact) {
            // K split: enough warps for the whole chip (~16 per SM), at most 16
            // per block and one 256-wide unit per warp. Depends on n and k only.
            const units = divCeil(k, 256);
            var ks: u32 = 1;
            while (ks < 16 and ks * 2 <= units and groups * ks < 768) ks *= 2;
            const f = self.gemv4[if (m == 1) 0 else if (m == 2) 1 else if (m <= 4) 2 else 3];
            return self.gpu.launch(f, .{ groups, 1, 1 }, .{ 32 * ks, 1, 1 }, .{
                x[0], x[1], x[2], x[3], w[0], w[1], w[2], w[3], y[0], y[1], y[2], y[3],
                n[0], n[1], n[2], n[3], @as(u32, @intCast(segs.len)), m, k, @backingInt(out),
            });
        }
        try self.gpu.launch(self.gemv, .{ divCeil(tiles, 2), 1, 1 }, .{ 64, 1, 1 }, .{
            x[0], x[1], x[2], x[3], w[0], w[1], w[2], w[3], y[0], y[1], y[2], y[3],
            n[0], n[1], n[2], n[3], @as(u32, @intCast(segs.len)), m, k, @backingInt(out),
        });
    }

    /// The same product as one sequential fp32 sum per output element.
    pub fn runPlain(self: *const Linear, x: DevicePtr, w: DevicePtr, y: DevicePtr, m: u32, n: u32, k: u32, out: Output) !void {
        if (m == 0) return;
        try self.gpu.launch(self.plain, .{ divCeil(n, 128), m, 1 }, .{ 128, 1, 1 }, .{ x, w, y, m, n, k, @backingInt(out) });
    }
};

fn divCeil(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}
