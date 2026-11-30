//! `moe-test` command: checks the MoE feed-forward path against reference
//! results recorded by tools/golden_moe.py, checks the fast tier against the
//! plain tier, and measures the fast tier.
const std = @import("std");
const cuda = @import("cuda.zig");
const util = @import("util.zig");
const safetensors = @import("safetensors.zig");
const Weights = @import("model/weights.zig").Weights;
const moe = @import("model/moe.zig");
const Allocator = std.mem.Allocator;
const MoeLayer = moe.MoeLayer;

const print = std.debug.print;
const H = moe.hidden;

pub const usage =
    \\  moe-test [check|bench] [--model <file.safetensors>] [--golden <dir>] [--layers a,b,..] [--reps <n>]
    \\           [--blocks-per-item <divisor of 144>]
    \\             check: compare with the recorded reference results (default layers: 3,21)
    \\             bench: time per call and weight read rate for 1, 4 and 8 tokens
    \\
;

const default_model = "/opt/vllm/models/Inkling-2-Mini/model-00001-of-00001.safetensors";

pub fn run(gpa: Allocator, gpu: *cuda.Gpu, args: []const [:0]const u8) !void {
    var mode: []const u8 = "check";
    var model: [:0]const u8 = default_model;
    var golden_dir: []const u8 = "tests/golden/moe";
    var layers_arg: []const u8 = "3,21";
    var reps: usize = 200;
    var blocks_per_item: ?u32 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "check") or std.mem.eql(u8, a, "bench")) {
            mode = a;
        } else if (i + 1 < args.len and std.mem.eql(u8, a, "--model")) {
            i += 1;
            model = args[i];
        } else if (i + 1 < args.len and std.mem.eql(u8, a, "--golden")) {
            i += 1;
            golden_dir = args[i];
        } else if (i + 1 < args.len and std.mem.eql(u8, a, "--layers")) {
            i += 1;
            layers_arg = args[i];
        } else if (i + 1 < args.len and std.mem.eql(u8, a, "--reps")) {
            i += 1;
            reps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (i + 1 < args.len and std.mem.eql(u8, a, "--blocks-per-item")) {
            i += 1;
            const n = try std.fmt.parseInt(u32, args[i], 10);
            if (n == 0 or 144 % n != 0) return error.Usage;
            blocks_per_item = n;
        } else {
            print("{s}", .{usage});
            return error.Usage;
        }
    }

    var file = try safetensors.File.open(gpa, model);
    defer file.close();
    var failed = false;
    var it = std.mem.tokenizeScalar(u8, layers_arg, ',');
    while (it.next()) |text| {
        const layer_id = try std.fmt.parseInt(u32, text, 10);
        var prefix_buf: [64]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&prefix_buf, "model.llm.layers.{d}.mlp.", .{layer_id});
        const t0 = util.nowNs();
        var weights = try Weights.loadPrefix(gpa, gpu, &file, prefix, 16);
        defer weights.deinit();
        const t1 = util.nowNs();
        var layer = try MoeLayer.init(gpa, gpu, &weights, layer_id, 2048);
        defer layer.deinit();
        print("layer {d}: {s}, load {d:.2} s, init with repack {d:.3} s, packed weights {d:.1} MB\n", .{
            layer_id, @tagName(layer.format), seconds(t1 - t0), seconds(util.nowNs() - t1), mb(layer.packed_bytes),
        });
        if (blocks_per_item) |n| layer.blocks_per_item = n;
        var ctx: Ctx = .{ .gpa = gpa, .gpu = gpu, .layer = &layer, .layer_id = layer_id, .golden_dir = golden_dir };
        if (std.mem.eql(u8, mode, "bench")) {
            try ctx.bench(reps);
        } else {
            try ctx.check();
        }
        failed = failed or ctx.failed;
    }
    if (std.mem.eql(u8, mode, "check")) {
        print("{s}\n", .{if (failed) "moe-test: FAILED" else "moe-test: all checks passed"});
        if (failed) return error.MoeTestFailed;
    }
}

fn seconds(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) * 1e-9;
}
fn mb(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / 1e6;
}

// ------------------------------------------------------------ golden files

/// One file written by tools/golden_moe.py.
const Golden = struct {
    gpa: Allocator,
    bytes: []u8,

    fn open(gpa: Allocator, dir: []const u8, layer: u32, case: []const u8) !Golden {
        var buf: [512]u8 = undefined;
        const printed = try std.fmt.bufPrint(&buf, "{s}/layer{d}_{s}.bin\x00", .{ dir, layer, case });
        const bytes = try util.readFile(gpa, printed[0 .. printed.len - 1 :0]);
        errdefer gpa.free(bytes);
        if (bytes.len < 12 or !std.mem.eql(u8, bytes[0..8], "MOEGOLD1")) return error.BadGoldenFile;
        return .{ .gpa = gpa, .bytes = bytes };
    }

    fn close(g: *Golden) void {
        g.gpa.free(g.bytes);
    }

    fn find(g: *const Golden, name: []const u8) ?[]const u8 {
        const count = std.mem.readInt(u32, g.bytes[8..12], .little);
        var pos: usize = 12;
        for (0..count) |_| {
            const header = g.bytes[pos..][0..64];
            const len: usize = @intCast(std.mem.readInt(u64, header[56..64], .little));
            const data = g.bytes[pos + 64 ..][0..len];
            if (std.mem.eql(u8, std.mem.sliceTo(header[0..32], 0), name)) return data;
            pos += 64 + std.mem.alignForward(usize, len, 8);
        }
        return null;
    }

    /// An aligned copy of entry `name`; the caller frees it.
    fn get(g: *const Golden, comptime T: type, name: []const u8) ![]T {
        const data = g.find(name) orelse {
            std.log.err("golden entry '{s}' is missing", .{name});
            return error.MissingGoldenEntry;
        };
        const out = try g.gpa.alloc(T, data.len / @sizeOf(T));
        @memcpy(std.mem.sliceAsBytes(out), data);
        return out;
    }
};

/// Pseudo-random bf16 rows [t][2304]; the same function as `gen_rows` of
/// tools/golden_moe.py.
fn genRows(gpa: Allocator, seed: u64, t: usize) ![]u16 {
    const amps = [8]f32{ 1, 1, 0.5, 1, 2, 1, 0.25, 1 };
    const rows = try gpa.alloc(u16, t * H);
    for (0..t) |row| {
        const mul = @as(f32, 2.6429157e-05) * amps[row % 8];
        for (0..H) |col| {
            var z: u64 = (seed << 40) +% (row * H + col);
            z +%= 0x9E3779B97F4A7C15;
            z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
            z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
            z ^= z >> 31;
            var s: i64 = -131070;
            for (0..4) |f| s += @intCast((z >> @intCast(16 * f)) & 0xFFFF);
            rows[row * H + col] = f32ToBf16(@as(f32, @floatFromInt(s)) * mul);
        }
    }
    return rows;
}

fn f32ToBf16(v: f32) u16 {
    var u: u32 = @bitCast(v);
    u +%= 0x7fff + ((u >> 16) & 1);
    return @intCast(u >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Distance between neighbouring bf16 values at magnitude `v` (8 significant bits).
fn bf16Spacing(v: f32) f64 {
    if (v == 0) return std.math.floatTrueMin(f32);
    return std.math.ldexp(@as(f64, 1.0), std.math.ilogb(v) - 7);
}

// ---------------------------------------------------------------- stages

/// Host copies of every intermediate of one forward pass.
const Stages = struct {
    gpa: Allocator,
    logits: []f32,
    ids: []i32,
    gammas: []f32,
    xq_values: []u8,
    xq_scales: []u8,
    gate_up: []u16,
    aq_values: []u8,
    aq_scales: []u8,
    down: []u16,
    out: []u16,

    fn fetch(gpa: Allocator, gpu: *cuda.Gpu, layer: *const MoeLayer, t: usize, out_ptr: cuda.DevicePtr) !Stages {
        try gpu.sync();
        const n = t * moe.topk;
        const pack: usize, const group: usize = if (layer.format == .nvfp4) .{ 2, 16 } else .{ 1, 32 };
        const b = &layer.buf;
        var s: Stages = undefined;
        s.gpa = gpa;
        s.logits = try fetchOne(f32, gpa, gpu, b.logits, t * moe.experts);
        s.ids = try fetchOne(i32, gpa, gpu, b.ids, n);
        s.gammas = try fetchOne(f32, gpa, gpu, b.gammas, n);
        s.xq_values = try fetchOne(u8, gpa, gpu, b.xq_values, t * H / pack);
        s.xq_scales = try fetchOne(u8, gpa, gpu, b.xq_scales, t * H / group);
        s.gate_up = try fetchOne(u16, gpa, gpu, b.gate_up, n * H);
        s.aq_values = try fetchOne(u8, gpa, gpu, b.aq_values, n * moe.inter / pack);
        s.aq_scales = try fetchOne(u8, gpa, gpu, b.aq_scales, n * moe.inter / group);
        s.down = try fetchOne(u16, gpa, gpu, b.down, n * H);
        s.out = try fetchOne(u16, gpa, gpu, out_ptr, t * H);
        return s;
    }

    fn free(s: *Stages) void {
        inline for (.{ "logits", "ids", "gammas", "xq_values", "xq_scales", "gate_up", "aq_values", "aq_scales", "down", "out" }) |name| {
            s.gpa.free(@field(s, name));
        }
    }
};

fn fetchOne(comptime T: type, gpa: Allocator, gpu: *cuda.Gpu, ptr: cuda.DevicePtr, count: usize) ![]T {
    const out = try gpa.alloc(T, count);
    errdefer gpa.free(out);
    try gpu.download(T, out, ptr);
    return out;
}

// ---------------------------------------------------------------- checks

const Ctx = struct {
    gpa: Allocator,
    gpu: *cuda.Gpu,
    layer: *MoeLayer,
    layer_id: u32,
    golden_dir: []const u8,
    failed: bool = false,

    /// Counts differing elements of two equally typed slices.
    fn exact(c: *Ctx, comptime T: type, label: []const u8, got: []const T, want: []const T) void {
        var bad: usize = 0;
        for (got, want) |g, w| {
            if (T == f32) {
                if (@as(u32, @bitCast(g)) != @as(u32, @bitCast(w))) bad += 1;
            } else if (g != w) bad += 1;
        }
        const ok = got.len == want.len and bad == 0;
        if (!ok) c.failed = true;
        print("    {s:<24} {d:>9} values, {d:>7} differ ({d:.4}%)  {s}\n", .{
            label, got.len, bad, pct(bad, got.len), if (ok) "ok" else "FAIL",
        });
    }

    /// Compares bf16 values; any difference fails. The reported error of an
    /// element is |got - want| in units of the bf16 spacing at
    /// max(|want|, RMS of `want`): results of sums that nearly cancel are
    /// judged at the magnitude typical for the tensor, not at their own.
    fn bf16(c: *Ctx, label: []const u8, got: []const u16, want: []const u16) void {
        var sq: f64 = 0;
        for (want) |w| {
            const v: f64 = bf16ToF32(w);
            sq += v * v;
        }
        const rms: f32 = @floatCast(@sqrt(sq / @as(f64, @floatFromInt(@max(want.len, 1)))));
        var bad: usize = 0;
        var worst: f64 = 0;
        var sum: f64 = 0;
        for (got, want) |g, w| {
            if (g == w) continue;
            bad += 1;
            const gf = bf16ToF32(g);
            const wf = bf16ToF32(w);
            const err: f64 = if (std.math.isFinite(gf) and std.math.isFinite(wf))
                @abs(@as(f64, gf) - wf) / bf16Spacing(@max(@abs(wf), rms))
            else
                std.math.inf(f64);
            worst = @max(worst, err);
            sum += err;
        }
        const ok = got.len == want.len and bad == 0;
        if (!ok) c.failed = true;
        print("    {s:<24} {d:>9} values, {d:>7} differ ({d:.4}%), max {d:.3}, mean {d:.6} bf16 steps  {s}\n", .{
            label, got.len, bad, pct(bad, got.len), worst, sum / @as(f64, @floatFromInt(@max(got.len, 1))), if (ok) "ok" else "FAIL",
        });
    }

    /// Runs one tier end to end and returns all of its intermediates.
    fn forward(c: *Ctx, x: []const u16, tier: moe.Tier) !Stages {
        const t: u32 = @intCast(x.len / H);
        const dx = try c.gpu.allocFrom(u16, x);
        defer c.gpu.free(dx);
        const dout = try c.gpu.alloc(x.len * 2);
        defer c.gpu.free(dout);
        // Stale results of an earlier pass must not be able to satisfy a check.
        try c.layer.poison();
        try c.gpu.fill32(dout, 0x7fc07fc0, x.len / 2);
        try c.layer.forwardStages(dx, t, dout, tier, .route, .combine);
        return Stages.fetch(c.gpa, c.gpu, c.layer, t, dout);
    }

    fn check(c: *Ctx) !void {
        try c.checkSmall();
        try c.checkSizes();
        for ([_][]const u8{ "t40", "t300", "t2048" }) |case| try c.checkLarge(case);
    }

    /// Batch sizes around the boundaries of the kernels' tiling (16 tokens
    /// per router tile, 8 rows per MMA, 1 or 4 column groups): the fast
    /// tier's output against the plain tier's.
    fn checkSizes(c: *Ctx) !void {
        print("  generated rows, various batch sizes: fast tier against the plain tier\n", .{});
        for ([_]usize{ 2, 3, 5, 7, 9, 15, 16, 17, 31, 33, 100 }) |t| {
            const x = try genRows(c.gpa, 1000 + t, t);
            defer c.gpa.free(x);
            var fast = try c.forward(x, .fast);
            defer fast.free();
            var plain = try c.forward(x, .plain);
            defer plain.free();
            var label: [32]u8 = undefined;
            c.bf16(try std.fmt.bufPrint(&label, "t={d}: out", .{t}), fast.out, plain.out);
        }
    }

    /// 12 rows with every reference intermediate recorded.
    fn checkSmall(c: *Ctx) !void {
        const gpa = c.gpa;
        var g = try Golden.open(gpa, c.golden_dir, c.layer_id, "small");
        defer g.close();
        const x = try g.get(u16, "x");
        defer gpa.free(x);
        const t = x.len / H;
        print("  small: {d} rows\n", .{t});

        for ([_]moe.Tier{ .plain, .fast }) |tier| {
            print("  small: {s} tier, each stage on the reference's input to it\n", .{@tagName(tier)});
            try c.stagewise(&g, x, tier);
        }

        print("  small: plain tier end to end against the reference\n", .{});
        var plain = try c.forward(x, .plain);
        defer plain.free();
        try c.againstReference(&g, &plain);

        print("  small: fast tier end to end against the reference\n", .{});
        var fast = try c.forward(x, .fast);
        defer fast.free();
        try c.againstReference(&g, &fast);

        print("  small: fast tier against the plain tier\n", .{});
        c.tiers(&fast, &plain);

        // Decode-sized batches take the one-group kernels.
        const want_out = try g.get(u16, "out");
        defer gpa.free(want_out);
        for ([_]usize{ 1, 4, 8 }) |n| {
            var part = try c.forward(x[0 .. n * H], .fast);
            defer part.free();
            var label: [48]u8 = undefined;
            c.bf16(try std.fmt.bufPrint(&label, "fast, first {d}: out", .{n}), part.out, want_out[0 .. n * H]);
        }
    }

    /// Checks every stage of one tier in isolation: the gate/up GEMM on the
    /// tier's own (checked) routing and quantized input, the activation and
    /// the down GEMM on the reference's gate/up output, the combine on the
    /// reference's down output.
    fn stagewise(c: *Ctx, g: *const Golden, x: []const u16, tier: moe.Tier) !void {
        const gpa = c.gpa;
        const gpu = c.gpu;
        const t: u32 = @intCast(x.len / H);
        const dx = try gpu.allocFrom(u16, x);
        defer gpu.free(dx);
        const dout = try gpu.alloc(x.len * 2);
        defer gpu.free(dout);
        try c.layer.poison();
        try gpu.fill32(dout, 0x7fc07fc0, x.len / 2);

        try c.layer.forwardStages(dx, t, dout, tier, .route, .gate_up);
        {
            var s = try Stages.fetch(gpa, gpu, c.layer, t, dout);
            defer s.free();
            // The reference keeps one partial sum per 1024-wide K group.
            const partials = try g.get(f32, "partials");
            defer gpa.free(partials);
            const logits = try gpa.alloc(f32, s.logits.len);
            defer gpa.free(logits);
            for (logits, 0..) |*l, i| l.* = (partials[i] + partials[s.logits.len + i]) + partials[2 * s.logits.len + i];
            c.exact(f32, "router logits", s.logits, logits);
            try c.goldenExact(g, i32, "ids", s.ids);
            try c.goldenExact(g, f32, "gammas", s.gammas);
            try c.goldenExact(g, u8, "xq_values", s.xq_values);
            try c.goldenExact(g, u8, "xq_scales", s.xq_scales);
            try c.goldenBf16(g, "gate_up", s.gate_up);
        }

        const gate_up = try g.get(u16, "gate_up");
        defer gpa.free(gate_up);
        try gpu.upload(u16, c.layer.buf.gate_up, gate_up);
        try c.layer.forwardStages(dx, t, dout, tier, .activation, .down);
        {
            var s = try Stages.fetch(gpa, gpu, c.layer, t, dout);
            defer s.free();
            try c.goldenExact(g, u8, "aq_values", s.aq_values);
            try c.goldenExact(g, u8, "aq_scales", s.aq_scales);
            try c.goldenBf16(g, "down", s.down);
        }

        const down = try g.get(u16, "down");
        defer gpa.free(down);
        try gpu.upload(u16, c.layer.buf.down, down);
        try c.layer.forwardStages(dx, t, dout, tier, .combine, .combine);
        {
            var s = try Stages.fetch(gpa, gpu, c.layer, t, dout);
            defer s.free();
            try c.goldenBf16(g, "out", s.out);
        }
    }

    fn goldenExact(c: *Ctx, g: *const Golden, comptime T: type, comptime name: []const u8, got: []const T) !void {
        const want = try g.get(T, name);
        defer c.gpa.free(want);
        c.exact(T, name, got, want);
    }

    fn goldenBf16(c: *Ctx, g: *const Golden, comptime name: []const u8, got: []const u16) !void {
        const want = try g.get(u16, name);
        defer c.gpa.free(want);
        c.bf16(name, got, want);
    }

    /// A complete pass against the recorded intermediates.
    fn againstReference(c: *Ctx, g: *const Golden, s: *const Stages) !void {
        const gpa = c.gpa;
        inline for (.{ .{ i32, "ids" }, .{ f32, "gammas" }, .{ u8, "xq_values" }, .{ u8, "xq_scales" } }) |e| {
            try c.goldenExact(g, e[0], e[1], @field(s, e[1]));
        }
        inline for (.{ "gate_up", "aq_values", "aq_scales", "down", "out" }) |name| {
            const T = @typeInfo(@TypeOf(@field(s, name))).pointer.child;
            const want = try g.get(T, name);
            defer gpa.free(want);
            if (T == u16) c.bf16(name, @field(s, name), want) else c.exact(T, name, @field(s, name), want);
        }
    }

    fn tiers(c: *Ctx, fast: *const Stages, plain: *const Stages) void {
        c.exact(u8, "xq_values", fast.xq_values, plain.xq_values);
        c.exact(u8, "xq_scales", fast.xq_scales, plain.xq_scales);
        c.bf16("gate_up", fast.gate_up, plain.gate_up);
        c.exact(u8, "aq_values", fast.aq_values, plain.aq_values);
        c.exact(u8, "aq_scales", fast.aq_scales, plain.aq_scales);
        c.bf16("down", fast.down, plain.down);
        c.bf16("out", fast.out, plain.out);
    }

    /// Larger batches of generated rows: routing and a subset of the output
    /// rows against the reference, then the fast tier against the plain tier.
    fn checkLarge(c: *Ctx, case: []const u8) !void {
        const gpa = c.gpa;
        var g = try Golden.open(gpa, c.golden_dir, c.layer_id, case);
        defer g.close();
        const seed = try g.get(i32, "seed");
        defer gpa.free(seed);
        const rows = try g.get(i32, "out_rows");
        defer gpa.free(rows);
        const want_sub = try g.get(u16, "out_sub");
        defer gpa.free(want_sub);
        const t = (g.find("ids") orelse return error.MissingGoldenEntry).len / 4 / moe.topk;
        const x = try genRows(gpa, @intCast(seed[0]), t);
        defer gpa.free(x);

        const t0 = util.nowNs();
        var fast = try c.forward(x, .fast);
        defer fast.free();
        const t1 = util.nowNs();
        print("  {s}: fast tier against the reference\n", .{case});
        try c.goldenExact(&g, i32, "ids", fast.ids);
        try c.goldenExact(&g, f32, "gammas", fast.gammas);
        const got_sub = try gpa.alloc(u16, want_sub.len);
        defer gpa.free(got_sub);
        for (rows, 0..) |r, i| @memcpy(got_sub[i * H ..][0..H], fast.out[@as(usize, @intCast(r)) * H ..][0..H]);
        c.bf16("out (recorded rows)", got_sub, want_sub);

        var plain = try c.forward(x, .plain);
        defer plain.free();
        print("  {s}: fast tier against the plain tier (passes with transfers: fast {d:.3} s, plain {d:.1} s)\n", .{
            case, seconds(t1 - t0), seconds(util.nowNs() - t1),
        });
        c.tiers(&fast, &plain);
    }

    // ------------------------------------------------------------ benchmark

    /// Times the fast tier on decode-sized batches. Successive calls use
    /// different inputs, so they select different experts and the weights of
    /// a call are not left in the GPU's caches by the previous one (a decode
    /// step walks through 24 layers before a layer is used again).
    fn bench(c: *Ctx, reps: usize) !void {
        const gpa = c.gpa;
        const gpu = c.gpu;
        const all_times = try gpa.alloc(u64, reps);
        defer gpa.free(all_times);
        print("  tokens    items/call  weight MB/call  median ms    min ms  GB/s of weights   cumulative median ms after each stage\n", .{});
        // Decode-sized batches, then prefill-sized ones with fewer repetitions.
        for ([_]u32{ 1, 4, 8, 64, 512, 2048 }) |t| {
            const variants: usize = if (t <= 8) 32 else 2;
            const times = all_times[0..if (t <= 8) reps else @max(reps / 16, 5)];
            const x = try genRows(gpa, 7, t * variants);
            defer gpa.free(x);
            const dx = try gpu.allocFrom(u16, x);
            defer gpu.free(dx);
            const dout = try gpu.alloc(t * H * 2);
            defer gpu.free(dout);
            const row_bytes: u64 = t * H * 2;
            for (0..variants) |v| try c.layer.forward(dx + v * row_bytes, t, dout);
            try gpu.sync();

            var total_ns: u64 = 0;
            var total_items: u64 = 0;
            for (times, 0..) |*dt, r| {
                const t0 = util.nowNs();
                try c.layer.forward(dx + (r % variants) * row_bytes, t, dout);
                try gpu.sync();
                dt.* = util.nowNs() - t0;
                total_ns += dt.*;
                total_items += try c.layer.lastItemCount();
            }
            std.mem.sort(u64, times, {}, std.sort.asc(u64));
            const bytes = total_items * c.layer.bytesPerExpert();
            const calls: f64 = @floatFromInt(times.len);
            print("  {d:>6}  {d:>12.1}  {d:>14.1}  {d:>9.3}  {d:>8.3}  {d:>15.1}  ", .{
                t,                                       @as(f64, @floatFromInt(total_items)) / calls, mb(bytes) / calls,
                seconds(times[times.len / 2]) * 1e3,     seconds(times[0]) * 1e3,                      @as(f64, @floatFromInt(bytes)) / seconds(total_ns) / 1e9,
            });
            inline for (@typeInfo(moe.Stage).@"enum".field_names) |name| {
                const last = @field(moe.Stage, name);
                for (times, 0..) |*dt, r| {
                    const t0 = util.nowNs();
                    try c.layer.forwardStages(dx + (r % variants) * row_bytes, t, dout, .fast, .route, last);
                    try gpu.sync();
                    dt.* = util.nowNs() - t0;
                }
                std.mem.sort(u64, times, {}, std.sort.asc(u64));
                print(" {s} {d:.3}", .{ name, seconds(times[times.len / 2]) * 1e3 });
            }
            print("\n", .{});
        }
    }
};

fn pct(part: usize, whole: usize) f64 {
    return 100.0 * @as(f64, @floatFromInt(part)) / @as(f64, @floatFromInt(@max(whole, 1)));
}
