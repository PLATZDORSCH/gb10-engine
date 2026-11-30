//! `lin-test` command: runs the bf16 tensor-core GEMM on operands read from
//! raw files, for comparing its rounding behaviour with recorded results.
//!   lin-test <x.bin> <w.bin> <m> <n> <k> <bf16|f32> <out.bin>
const std = @import("std");
const cuda = @import("cuda.zig");
const util = @import("util.zig");
const Linear = @import("model/linear.zig").Linear;

pub fn run(gpa: std.mem.Allocator, gpu: *cuda.Gpu, args: []const [:0]const u8) !void {
    if (args.len >= 2 and std.mem.eql(u8, args[0], "--bench")) return bench(gpa, gpu, args[1]);
    if (args.len < 7) return error.Usage;
    const x = try util.readFile(gpa, args[0]);
    const w = try util.readFile(gpa, args[1]);
    const m = try std.fmt.parseInt(u32, args[2], 10);
    const n = try std.fmt.parseInt(u32, args[3], 10);
    const k = try std.fmt.parseInt(u32, args[4], 10);
    const as_f32 = std.mem.eql(u8, args[5], "f32");
    if (x.len != @as(usize, m) * k * 2 or w.len != @as(usize, n) * k * 2) return error.BadOperandSize;
    if (std.c.getenv("LIN_PIN_GB")) |gb| {
        const n_gb = try std.fmt.parseInt(usize, std.mem.span(gb), 10);
        const mem = try gpu.allocShared(n_gb << 30);
        @memset(mem, 1);
    }
    const lin = try Linear.init(gpu);
    const dx = try gpu.allocFrom(u8, x);
    const shift: usize = if (std.c.getenv("LIN_SHIFT")) |s| try std.fmt.parseInt(usize, std.mem.span(s), 10) else 0;
    const dw_base = try gpu.alloc(w.len + 256);
    const dw = dw_base + shift;
    try gpu.upload(u8, dw, w);
    const out_bytes = @as(usize, m) * n * (if (as_f32) @as(usize, 4) else 2);
    const dy = try gpu.alloc(out_bytes);
    const reps: usize = if (std.c.getenv("LIN_REPS")) |r| std.fmt.parseInt(usize, std.mem.span(r), 10) catch 1 else 1;
    for (0..reps) |_| try lin.run(dx, dw, dy, m, n, k, if (as_f32) .f32 else .bf16);
    const host = try gpa.alloc(u8, out_bytes);
    try gpu.download(u8, host, dy);
    try util.writeFile(args[6], host);
}

/// lin-test --bench <w.bin>: time per call of the decode shapes for 1 and 8
/// rows, each call on another slice of the (large) weight file so that the
/// weights come from DRAM, not L2.
fn bench(gpa: std.mem.Allocator, gpu: *cuda.Gpu, path: [:0]const u8) !void {
    const w = try util.readFile(gpa, path);
    const dw = try gpu.alloc(w.len);
    try gpu.upload(u8, dw, w);
    const lin = try Linear.init(gpu);
    const dx = try gpu.alloc(16 * 4608 * 2);
    try gpu.fill32(dx, 0x3c003c00, 16 * 4608 / 2);
    const dy = try gpu.alloc(16 * 8192 * 4);
    const shapes = [_][2]u32{ .{ 3072, 2304 }, .{ 6552, 2304 }, .{ 2048, 2304 }, .{ 1024, 2304 }, .{ 384, 2304 }, .{ 64, 4608 }, .{ 2304, 3072 }, .{ 2304, 64 } };
    for ([_]u32{ 1, 8 }) |m| {
        for (shapes) |s| {
            const bytes = @as(u64, s[0]) * s[1] * 2;
            const slots = w.len / (std.mem.alignForward(u64, bytes, 256));
            const reps: u64 = 200;
            try gpu.sync();
            const t0 = util.nowNs();
            for (0..reps) |i| {
                const off = (i % slots) * std.mem.alignForward(u64, bytes, 256);
                try lin.run(dx, dw + off, dy, m, s[0], s[1], .f32);
            }
            try gpu.sync();
            const us = @as(f64, @floatFromInt(util.nowNs() - t0)) / 1e3 / @as(f64, @floatFromInt(reps));
            std.debug.print("m {d:2} n {d:5} k {d:5}: {d:7.1} us  {d:6.1} GB/s\n", .{ m, s[0], s[1], us, @as(f64, @floatFromInt(bytes)) / us / 1e3 });
        }
    }
}
