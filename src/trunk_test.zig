//! `trunk-test` command: runs the trunk kernels on inputs recorded from the
//! reference ops (tools/golden_trunk.py) and reports the deviation.
const std = @import("std");
const cuda = @import("cuda.zig");
const util = @import("util.zig");
const Linear = @import("model/linear.zig").Linear;
const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;

const print = std.debug.print;
const D = 2304;
const threads = 256;

const Ctx = struct {
    gpa: Allocator,
    gpu: *cuda.Gpu,
    dir: []const u8,
    failed: bool = false,

    /// Loads tests/golden/trunk/<case>/<name>.bin into device memory.
    fn load(c: *Ctx, case: []const u8, name: []const u8) !struct { ptr: DevicePtr, host: []u8 } {
        var buf: [512]u8 = undefined;
        const path = try std.fmt.bufPrint(&buf, "{s}/{s}/{s}.bin\x00", .{ c.dir, case, name });
        const path_z: [:0]const u8 = path[0 .. path.len - 1 :0];
        const host = try util.readFile(c.gpa, path_z);
        return .{ .ptr = try c.gpu.allocFrom(u8, host), .host = host };
    }

    /// Compares a bf16 result on the device with the expected file contents.
    /// Values are O(1), so the deviation is judged as an absolute error
    /// against a relative floor: |got - want| <= tol * max(|want|, 1/16).
    fn checkBf16(c: *Ctx, label: []const u8, got_ptr: DevicePtr, want_bytes: []const u8, tol: f32) !void {
        const n = want_bytes.len / 2;
        const got = try c.gpa.alloc(u16, n);
        defer c.gpa.free(got);
        try c.gpu.download(u16, got, got_ptr);
        const want = std.mem.bytesAsSlice(u16, want_bytes);
        var exact: usize = 0;
        var worst: f32 = 0;
        var sum_abs: f64 = 0;
        for (got, want) |g, w| {
            if (g == w) exact += 1;
            const gf = bf16ToF32(g);
            const wf = bf16ToF32(w);
            const diff = @abs(gf - wf);
            sum_abs += diff;
            worst = @max(worst, diff / @max(@abs(wf), 1.0 / 16.0));
        }
        const ok = worst <= tol;
        if (!ok) c.failed = true;
        print("  {s:<32} {d:>7} values, bit-exact {d:>7.3}%, mean abs err {e:.2}, worst rel err {e:.2}  {s}\n", .{
            label, n, pct(exact, n), sum_abs / @as(f64, @floatFromInt(n)), worst, if (ok) "ok" else "FAIL",
        });
    }

    fn checkF32(c: *Ctx, label: []const u8, got_ptr: DevicePtr, want_bytes: []const u8) !void {
        const n = want_bytes.len / 4;
        const got = try c.gpa.alloc(f32, n);
        defer c.gpa.free(got);
        try c.gpu.download(f32, got, got_ptr);
        const want = std.mem.bytesAsSlice(f32, want_bytes);
        var worst: f32 = 0;
        var sum_abs: f64 = 0;
        for (got, want) |g, w| {
            const diff = @abs(g - w);
            sum_abs += diff;
            worst = @max(worst, diff / @max(@abs(w), 1.0 / 16.0));
        }
        const ok = worst <= 1e-4;
        if (!ok) c.failed = true;
        print("  {s:<32} {d:>7} values, mean abs err {e:.2}, worst rel err {e:.2}  {s}\n", .{
            label, n, sum_abs / @as(f64, @floatFromInt(n)), worst, if (ok) "ok" else "FAIL",
        });
    }
};

fn bf16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

fn pct(a: usize, n: usize) f64 {
    return 100.0 * @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(n));
}

pub fn run(gpa: Allocator, gpu: *cuda.Gpu, args: []const [:0]const u8) !void {
    var c: Ctx = .{ .gpa = gpa, .gpu = gpu, .dir = if (args.len > 0) args[0] else "tests/golden/trunk" };
    for ([_]u32{ 5, 300 }) |t| {
        print("T = {d}\n", .{t});
        var name: [64]u8 = undefined;
        try rmsNorm(&c, try std.fmt.bufPrint(&name, "rms_norm_T{d}", .{t}), t);
        var name2: [64]u8 = undefined;
        try mixNorm(&c, try std.fmt.bufPrint(&name2, "mix_norm_T{d}", .{t}), t);
        var name3: [64]u8 = undefined;
        try mixF32(&c, try std.fmt.bufPrint(&name3, "mix_f32_T{d}", .{t}), t);
        var name4: [64]u8 = undefined;
        try blend(&c, try std.fmt.bufPrint(&name4, "blend_T{d}", .{t}), t);
    }
    if (c.failed) return error.TrunkMismatch;
    print("trunk kernels match the reference ops\n", .{});
}

fn rmsNorm(c: *Ctx, case: []const u8, t: u32) !void {
    const x = try c.load(case, "x");
    const w = try c.load(case, "w");
    const want = try c.load(case, "out");
    const out = try c.gpu.alloc(t * D * 2);
    try c.gpu.launch(try c.gpu.function("trunk_rms_norm"), .{ t, 1, 1 }, .{ threads, 1, 1 }, .{ x.ptr, w.ptr, out, @as(f32, 1e-6) });
    try c.checkBf16("rms_norm", out, want.host, 0);
}

fn mixNorm(c: *Ctx, case: []const u8, t: u32) !void {
    const stack = try c.load(case, "stack");
    const last = try c.load(case, "last");
    const addend = try c.load(case, "addend");
    const queries = try c.load(case, "queries");
    const normw = try c.load(case, "normw");
    const want = try c.load(case, "out");
    const want_plain = try c.load(case, "out_no_addend");
    const out = try c.gpu.alloc(3 * t * D * 2);
    const f = try c.gpu.function("trunk_attn_res");
    const s1 = stack.ptr + @as(u64, t) * D * 2;
    const zero: DevicePtr = 0;
    try c.gpu.launch(f, .{ 3, t, 1 }, .{ threads, 1, 1 }, .{
        stack.ptr, s1, zero, zero, @as(u32, 2), last.ptr, addend.ptr, queries.ptr, normw.ptr, out, t, @as(f32, 1e-6), @as(f32, 1e-6),
    });
    try c.checkBf16("mix + norm, 3 queries, addend", out, want.host, 1.0 / 64.0);
    try c.gpu.launch(f, .{ 3, t, 1 }, .{ threads, 1, 1 }, .{
        stack.ptr, s1, zero, zero, @as(u32, 2), last.ptr, zero, queries.ptr, normw.ptr, out, t, @as(f32, 1e-6), @as(f32, 1e-6),
    });
    try c.checkBf16("mix + norm, 3 queries", out, want_plain.host, 1.0 / 64.0);
}

fn mixF32(c: *Ctx, case: []const u8, t: u32) !void {
    const stack = try c.load(case, "stack");
    const last = try c.load(case, "last");
    const queries = try c.load(case, "queries");
    const want = try c.load(case, "out");
    const out = try c.gpu.alloc(4 * t * D * 4);
    const zero: DevicePtr = 0;
    try c.gpu.launch(try c.gpu.function("trunk_attn_res"), .{ 4, t, 1 }, .{ threads, 1, 1 }, .{
        stack.ptr, zero, zero, zero, @as(u32, 1), last.ptr, zero, queries.ptr, zero, out, t, @as(f32, 1e-6), @as(f32, 0),
    });
    try c.checkF32("mix fp32, 4 message queries", out, want.host);
}

fn blend(c: *Ctx, case: []const u8, t: u32) !void {
    const dest = try c.load(case, "dest");
    const message = try c.load(case, "message");
    const down = try c.load(case, "down");
    const gain = try c.load(case, "gain");
    const forget = try c.load(case, "forget");
    const normw = try c.load(case, "normw");
    const want = try c.load(case, "out");
    const out = try c.gpu.alloc(4 * t * D * 2);
    const pair_k = try c.gpu.function("trunk_blend_pair");
    const final_k = try c.gpu.function("trunk_blend_final");
    const lin = try Linear.init(c.gpu);
    const rows_f32 = @as(u64, t) * D * 4;
    const pair = try c.gpu.alloc(@as(u64, t) * 2 * D * 2);
    const hidden = try c.gpu.alloc(@as(u64, t) * 64 * 2);
    const g = try c.gpu.alloc(rows_f32);
    const fg = try c.gpu.alloc(rows_f32);
    for (0..4) |s| {
        const dst = dest.ptr + s * rows_f32;
        const msg = message.ptr + s * rows_f32;
        try c.gpu.launch(pair_k, .{ t, 1, 1 }, .{ threads, 1, 1 }, .{ dst, msg, pair, @as(f32, 1e-6) });
        try lin.run(pair, down.ptr + s * 64 * 2 * D * 2, hidden, t, 64, 2 * D, .bf16);
        try lin.run(hidden, gain.ptr + s * D * 64 * 2, g, t, D, 64, .f32);
        try lin.run(hidden, forget.ptr + s * D * 64 * 2, fg, t, D, 64, .f32);
        try c.gpu.launch(final_k, .{ t, 1, 1 }, .{ threads, 1, 1 }, .{ dst, msg, g, fg, normw.ptr + s * D * 2, out + s * @as(u64, t) * D * 2, @as(f32, 1e-6) });
    }
    // The rank-64 hidden vector is rounded to bf16; a different summation
    // order flips a few of those roundings (0.3% of entries in the reference
    // itself versus exact arithmetic), which moves a few outputs noticeably.
    try c.checkBf16("controller blend, 4 streams", out, want.host, 1.0 / 8.0);
}
