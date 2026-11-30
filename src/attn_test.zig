//! `attn-test` command: checks the attention sublayer against values recorded
//! from the reference ops (tools/golden_attn.py), checks that results do not
//! depend on how positions are chunked or on rejected speculative rows, and
//! measures the time per call.
const std = @import("std");
const cuda = @import("cuda.zig");
const util = @import("util.zig");
const safetensors = @import("safetensors.zig");
const Weights = @import("model/weights.zig").Weights;
const attention = @import("model/attention.zig");
const AttnLayer = attention.AttnLayer;
const AttnState = attention.AttnState;
const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;

const print = std.debug.print;
const D = attention.hidden;

pub const usage =
    \\  attn-test [golden] [consistency] [bench] [--model <file.safetensors>] [--golden-dir <dir>] [--splits <n>]
    \\             golden: replay tests/golden/attn against the fast and the plain tier;
    \\             consistency: chunking and truncate checks; bench: time per call
    \\             (--splits: key-block splits of the global layer, default 6).
    \\             Without a selection: golden and consistency.
    \\
;

const default_model = "/opt/vllm/models/Inkling-2-Mini/model-00001-of-00001.safetensors";
const default_golden = "tests/golden/attn";
const max_tokens = 2048;

// Flags of a recorded call (tools/golden_attn.py).
const flag_proj = 1;
const flag_rel = 2;
const flag_prefill = 4;

pub fn run(gpa: Allocator, gpu: *cuda.Gpu, args: []const [:0]const u8) !void {
    var model: [:0]const u8 = default_model;
    var golden_dir: []const u8 = default_golden;
    var do_golden = false;
    var do_consistency = false;
    var do_bench = false;
    var bench_splits: u32 = attention.default_global_splits;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "golden")) do_golden = true;
        if (std.mem.eql(u8, a, "consistency")) do_consistency = true;
        if (std.mem.eql(u8, a, "bench")) do_bench = true;
        if (std.mem.eql(u8, a, "--model") and i + 1 < args.len) {
            i += 1;
            model = args[i];
        }
        if (std.mem.eql(u8, a, "--golden-dir") and i + 1 < args.len) {
            i += 1;
            golden_dir = args[i];
        }
        if (std.mem.eql(u8, a, "--splits") and i + 1 < args.len) {
            i += 1;
            bench_splits = try std.fmt.parseInt(u32, args[i], 10);
        }
    }
    if (!do_golden and !do_consistency and !do_bench) {
        do_golden = true;
        do_consistency = true;
    }

    var file = try safetensors.File.open(gpa, model);
    defer file.close();
    var failed = false;
    if (do_consistency and !try linearChecks(gpa, gpu)) failed = true;
    // One local and one global layer; the recorded files are of these two.
    for ([_]u32{ 3, 5 }) |layer_index| {
        var prefix_buf: [64]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&prefix_buf, "model.llm.layers.{d}.attn.", .{layer_index});
        var weights = try Weights.loadPrefix(gpa, gpu, &file, prefix, 8);
        defer weights.deinit();
        var layer = try AttnLayer.init(gpa, gpu, &weights, layer_index, max_tokens);
        defer layer.deinit();
        // The checks against the reference need its summation order; the
        // engine's split-K decode products are checked in linearChecks.
        layer.linear.exact = true;
        layer.split_prefill = true;
        var env = try Env.init(gpa, gpu, &layer);
        defer env.deinit();
        print("== layer {d} ({s}), {d} weight copies for alignment\n", .{ layer_index, if (layer.is_local) "local" else "global", layer.owned_len - 1 });

        if (do_golden) {
            var path_buf: [512]u8 = undefined;
            const path = try std.fmt.bufPrint(&path_buf, "{s}/layer{d}.bin\x00", .{ golden_dir, layer_index });
            var golden = try Golden.load(gpa, path[0 .. path.len - 1 :0]);
            defer golden.deinit();
            if (!try goldenChecks(&env, &golden)) failed = true;
        }
        if (do_consistency) {
            if (!try consistencyChecks(&env)) failed = true;
        }
        if (do_bench) {
            layer.global_splits = bench_splits;
            defer layer.global_splits = attention.default_global_splits;
            try bench(&env);
        }
    }
    if (failed) {
        print("attn-test: FAILED\n", .{});
        return error.AttnTestFailed;
    }
    print("attn-test: ok\n", .{});
}

// ------------------------------------------------------------------ fixtures

/// Synthetic bf16 input rows: sign and mantissa from an integer hash of
/// (seed, stream, position, column), exponent 2^-3 .. 2^0. The same
/// function as `gen` in tools/golden_attn.py.
fn genRows(seed: u32, stream: u32, pos0: u32, dst: []u16) void {
    const n = dst.len / D;
    for (0..n) |r| {
        const pos: u32 = pos0 + @as(u32, @intCast(r));
        const base = seed +% stream *% 0x9E3779B9 +% pos *% 0x85EBCA6B;
        for (0..D) |c| {
            var x = base +% @as(u32, @intCast(c)) *% 0xC2B2AE35;
            x ^= x >> 16;
            x *%= 0x85EBCA6B;
            x ^= x >> 13;
            x *%= 0xC2B2AE35;
            x ^= x >> 16;
            dst[r * D + c] = @intCast(((x >> 31) << 15) | ((124 + ((x >> 7) & 3)) << 7) | (x & 0x7F));
        }
    }
}

/// A layer with device buffers for its inputs and output.
const Env = struct {
    gpa: Allocator,
    gpu: *cuda.Gpu,
    layer: *AttnLayer,
    x: [3]DevicePtr,
    out: DevicePtr,
    host: []u16,

    fn init(gpa: Allocator, gpu: *cuda.Gpu, layer: *AttnLayer) !Env {
        var e: Env = .{ .gpa = gpa, .gpu = gpu, .layer = layer, .x = @splat(0), .out = 0, .host = try gpa.alloc(u16, max_tokens * D) };
        for (&e.x) |*p| p.* = try gpu.alloc(max_tokens * D * 2);
        e.out = try gpu.alloc(max_tokens * D * 2);
        return e;
    }

    fn deinit(e: *Env) void {
        for (e.x) |p| e.gpu.free(p);
        e.gpu.free(e.out);
        e.gpa.free(e.host);
    }

    /// Runs `t` positions from state.len with inputs of `seed`.
    fn step(e: *Env, state: *AttnState, seed: u32, t: u32, opts: attention.ForwardOptions) !void {
        const streams: u32 = if (e.layer.is_local) 1 else 3;
        for (0..streams) |s| {
            genRows(seed, @intCast(s), state.len, e.host[0 .. t * D]);
            try e.gpu.upload(u16, e.x[s], e.host[0 .. t * D]);
        }
        const xk = if (e.layer.is_local) e.x[0] else e.x[1];
        const xv = if (e.layer.is_local) e.x[0] else e.x[2];
        try e.layer.forwardOpts(state, e.x[0], xk, xv, t, e.out, opts);
    }

    fn download(e: *Env, ptr: DevicePtr, n: usize) ![]u16 {
        const buf = try e.gpa.alloc(u16, n);
        errdefer e.gpa.free(buf);
        try e.gpu.download(u16, buf, ptr);
        return buf;
    }
};

const Golden = struct {
    const Entry = struct { dtype: u32, dims: [4]u32, data: []const u8 };

    gpa: Allocator,
    raw: []u8,
    entries: std.StringHashMapUnmanaged(Entry),

    fn load(gpa: Allocator, path: [:0]const u8) !Golden {
        const raw = try util.readFile(gpa, path);
        errdefer gpa.free(raw);
        if (raw.len < 8 or !std.mem.eql(u8, raw[0..4], "INKG")) return error.BadGoldenFile;
        var g: Golden = .{ .gpa = gpa, .raw = raw, .entries = .empty };
        errdefer g.entries.deinit(gpa);
        const count = std.mem.readInt(u32, raw[4..8], .little);
        var o: usize = 8;
        for (0..count) |_| {
            const name_len = raw[o];
            const name = raw[o + 1 ..][0..name_len];
            o += 1 + name_len;
            var e: Entry = .{ .dtype = std.mem.readInt(u32, raw[o..][0..4], .little), .dims = undefined, .data = &.{} };
            var elements: usize = 1;
            for (0..4) |d| {
                e.dims[d] = std.mem.readInt(u32, raw[o + 8 + 4 * d ..][0..4], .little);
                elements *= e.dims[d];
            }
            o += 24;
            const size = elements * @as(usize, if (e.dtype == 0) 2 else 4);
            e.data = raw[o..][0..size];
            o += size;
            try g.entries.put(gpa, name, e);
        }
        return g;
    }

    fn deinit(g: *Golden) void {
        g.entries.deinit(g.gpa);
        g.gpa.free(g.raw);
    }

    fn get(g: *const Golden, comptime fmt: []const u8, args: anytype) ?Entry {
        var buf: [64]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, args) catch return null;
        return g.entries.get(name);
    }

    fn u32s(e: Entry) []align(1) const u32 {
        return std.mem.bytesAsSlice(u32, e.data);
    }
};

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Spacing of bf16 values at the magnitude of `b`.
fn bf16Ulp(b: u16) f64 {
    // The power of two at or below |b| (the smallest normal one for zero
    // and subnormals); the 7 mantissa bits divide it into 128 steps.
    const exponent: u16 = @max((b >> 7) & 0xff, 1);
    return @as(f64, bf16ToF32(exponent << 7)) / 128.0;
}

/// Deviation of a bf16 result from the expected values.
const Stats = struct {
    n: usize = 0,
    exact: usize = 0,
    /// |got - want| in units of the bf16 spacing at |want|.
    max_ulp: f64 = 0,
    sum_ulp: f64 = 0,
    max_abs: f64 = 0,
    sum_abs: f64 = 0,
    sum_sq_want: f64 = 0,

    fn add(s: *Stats, got: []align(1) const u16, want: []align(1) const u16) void {
        for (got, want) |g, w| {
            s.n += 1;
            if (g == w) {
                s.exact += 1;
            } else {
                const diff = @abs(@as(f64, bf16ToF32(g)) - @as(f64, bf16ToF32(w)));
                const ulps = diff / bf16Ulp(w);
                s.max_ulp = @max(s.max_ulp, ulps);
                s.sum_ulp += ulps;
                s.max_abs = @max(s.max_abs, diff);
                s.sum_abs += diff;
            }
            const wf: f64 = bf16ToF32(w);
            s.sum_sq_want += wf * wf;
        }
    }

    fn rms(s: *const Stats) f64 {
        return @sqrt(s.sum_sq_want / @as(f64, @floatFromInt(@max(s.n, 1))));
    }

    /// Largest error as a fraction of the RMS of the expected values.
    fn maxRel(s: *const Stats) f64 {
        return s.max_abs / @max(s.rms(), 1e-30);
    }

    fn report(s: *const Stats, label: []const u8, result: []const u8) void {
        if (s.n == 0) return;
        const n: f64 = @floatFromInt(s.n);
        print("  {s:<26} {d:>8} values  exact {d:>8.4}%  err/ulp max {d:>8.2} mean {e:>9.2}  err/rms max {e:>9.2} mean {e:>9.2}  {s}\n", .{
            label,      s.n,                                  100.0 * @as(f64, @floatFromInt(s.exact)) / n, s.max_ulp, s.sum_ulp / n,
            s.maxRel(), s.sum_abs / n / @max(s.rms(), 1e-30), result,
        });
    }
};

// -------------------------------------------------------------- golden replay

const stage_names = [_][]const u8{ "pq", "pr", "pgate", "psink", "pk", "pv", "pdk", "pdv", "q", "rel", "k", "v", "y", "out" };
const stage_labels = [_][]const u8{
    "projection q",        "projection r",      "projection gate",   "projection sink",
    "projection k",        "projection v",      "conv taps k (dyn)", "conv taps v (dyn)",
    "q clip (+tau)",       "relative logits",   "K conv+clip cache", "V conv+norm cache",
    "gated attention out", "attn_partial (wo)",
};
const n_stages = stage_names.len;

const Config = struct {
    name: []const u8,
    tier: attention.Tier,
    /// Global layers only.
    splits: u32,
};

/// Results of one configuration at the recorded calls, per stage.
const Replay = struct {
    arena: std.heap.ArenaAllocator,
    /// [call][stage], empty when the stage was not recorded for the call.
    values: [][n_stages][]u16,

    fn deinit(r: *Replay) void {
        r.arena.deinit();
    }
};

/// Sizes of the history chunks between recorded calls.
const chunk_pattern = [_]u32{ 1, 7, 64, 300, 2048, 5, 16, 1000, 129, 2 };

/// Runs the whole recorded sequence under `cfg` and returns the stage results at every call.
fn replay(env: *Env, golden: *const Golden, cfg: Config) !Replay {
    const gpu = env.gpu;
    const layer = env.layer;
    layer.tier = cfg.tier;
    layer.global_splits = cfg.splits;
    defer {
        layer.tier = .fast;
        layer.global_splits = attention.default_global_splits;
    }
    const meta = Golden.u32s(golden.get("meta", .{}).?);
    const seed = meta[1];
    const calls = Golden.u32s(golden.get("calls", .{}).?);
    const n_calls = calls.len / 4;

    var result: Replay = .{ .arena = .init(env.gpa), .values = undefined };
    errdefer result.deinit();
    const arena = result.arena.allocator();
    result.values = try arena.alloc([n_stages][]u16, n_calls);

    // Calls in position order; a call that starts inside rows already run
    // rolls the state back first.
    const order = try arena.alloc(usize, n_calls);
    for (order, 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order, calls, struct {
        fn lessThan(c: []align(1) const u32, a: usize, b: usize) bool {
            return c[a * 4] < c[b * 4];
        }
    }.lessThan);

    var state = try AttnState.init(gpu, layer.is_local, 1 << 20);
    defer state.deinit();
    const kv_dev = try gpu.alloc(2 * 64 * attention.kv_width * 2);
    defer gpu.free(kv_dev);
    var chunk: usize = 0;
    for (order) |ci| {
        const pos = calls[ci * 4];
        const t = calls[ci * 4 + 1];
        if (state.len > pos) state.truncate(pos);
        while (state.len < pos) {
            const n = @min(chunk_pattern[chunk % chunk_pattern.len], pos - state.len);
            chunk += 1;
            // The plain tier only needs the cache of the history rows.
            try env.step(&state, seed, n, .{ .cache_only = cfg.tier == .plain });
        }
        try env.step(&state, seed, t, .{});
        try state.readKv(pos, t, kv_dev, kv_dev + 64 * attention.kv_width * 2);
        try gpu.sync();
        const ws = attention.workspace();
        const sources = [n_stages]struct { ptr: DevicePtr, width: usize }{
            .{ .ptr = ws.q, .width = attention.q_width },    .{ .ptr = ws.r, .width = attention.r_width },
            .{ .ptr = ws.gate, .width = attention.q_width }, .{ .ptr = ws.sink, .width = attention.heads },
            .{ .ptr = ws.k, .width = attention.kv_width },   .{ .ptr = ws.v, .width = attention.kv_width },
            .{ .ptr = ws.dk, .width = attention.dyn_width }, .{ .ptr = ws.dv, .width = attention.dyn_width },
            .{ .ptr = ws.qc, .width = attention.q_width },   .{ .ptr = ws.rel, .width = attention.heads * attention.rel_extent },
            .{ .ptr = kv_dev, .width = attention.kv_width }, .{ .ptr = kv_dev + 64 * attention.kv_width * 2, .width = attention.kv_width },
            .{ .ptr = ws.y, .width = attention.q_width },    .{ .ptr = env.out, .width = D },
        };
        for (sources, 0..) |src, s| {
            result.values[ci][s] = &.{};
            const want = golden.get("c{d}.{s}", .{ ci, stage_names[s] }) orelse continue;
            // The clipped q and the relative logits are per attention launch;
            // they are compared when the call fits one launch.
            const per_launch = std.mem.eql(u8, stage_names[s], "q") or std.mem.eql(u8, stage_names[s], "rel");
            if (per_launch and t > 16) continue;
            const n = want.data.len / 2;
            std.debug.assert(n % src.width == 0 and n / src.width <= t);
            const buf = try arena.alloc(u16, n);
            try gpu.download(u16, buf, src.ptr);
            result.values[ci][s] = buf;
        }
    }
    return result;
}

/// Limits on the deviation from the expected values: the share of identical
/// values, and the largest and the mean error as fractions of the RMS of
/// the expected tensor.
const Limit = struct { min_exact: f64, max_rel: f64, mean_rel: f64 };

/// Stages before the attention core reproduce the reference bit for bit.
const limit_identical: Limit = .{ .min_exact = 1.0, .max_rel = 0, .mean_rel = 0 };
/// The core in the reference's own split layout: the odd value one bf16 step off.
const limit_core: Limit = .{ .min_exact = 0.9995, .max_rel = 5e-3, .mean_rel = 1e-6 };
/// One changed input of wo moves all 2304 outputs of the row a little.
const limit_out: Limit = .{ .min_exact = 0.99, .max_rel = 1e-2, .mean_rel = 1e-5 };
/// Another summation order before a rounding to bf16 (weights, P, outputs).
/// The reference's own two attention paths are this far apart ("y_alt").
const limit_rounding: Limit = .{ .min_exact = 0.5, .max_rel = 0.25, .mean_rel = 3e-3 };

fn verdict(s: *const Stats, limit: Limit, failed: *bool) []const u8 {
    if (s.n == 0) return "";
    const n: f64 = @floatFromInt(s.n);
    const exact = @as(f64, @floatFromInt(s.exact)) / n;
    const mean_rel = s.sum_abs / n / @max(s.rms(), 1e-30);
    if (exact >= limit.min_exact and s.maxRel() <= limit.max_rel and mean_rel <= limit.mean_rel) return "ok";
    failed.* = true;
    return "FAIL";
}

const stage_y = 12;
const stage_out = 13;

fn goldenChecks(env: *Env, golden: *const Golden) !bool {
    const layer = env.layer;
    const calls = Golden.u32s(golden.get("calls", .{}).?);
    const n_calls = calls.len / 4;
    // The recorded decode calls used the reference's split count; the engine's
    // default must be the same for its results to be comparable bit for bit.
    if (!layer.is_local and calls[3] != attention.default_global_splits) return error.GoldenSplitCountMismatch;
    var failed = false;

    // How far the reference's split decode kernel and its unsplit prefill
    // kernel are apart on identical inputs: the yardstick for every
    // comparison that is not in the reference's own summation order.
    {
        var stats: Stats = .{};
        for (0..n_calls) |ci| {
            const alt = golden.get("c{d}.y_alt", .{ci}) orelse continue;
            const y = golden.get("c{d}.y", .{ci}).?;
            stats.add(std.mem.bytesAsSlice(u16, alt.data), std.mem.bytesAsSlice(u16, y.data));
        }
        print(" reference against itself: unsplit prefill attention kernel vs split decode kernel, same inputs\n", .{});
        stats.report(stage_labels[stage_y], "(yardstick)");
    }

    const configs = [_]Config{
        .{ .name = "fast tier", .tier = .fast, .splits = attention.default_global_splits },
        .{ .name = "fast tier, 64 key-block splits", .tier = .fast, .splits = 64 },
        .{ .name = "plain tier", .tier = .plain, .splits = 1 },
    };
    var results: [configs.len]?Replay = @splat(null);
    defer for (&results) |*r| if (r.*) |*x| x.deinit();

    for (configs, 0..) |cfg, c| {
        // A local layer has no split count.
        if (layer.is_local and c == 1) continue;
        results[c] = try replay(env, golden, cfg);
        const res = &results[c].?;
        // Decode calls ran the reference's tensor-core path (the arithmetic the
        // fast tier reproduces); prefill calls ran cuBLAS projections and the
        // unsplit attention kernel, which differ from it by rounding.
        for ([_]bool{ false, true }) |prefill| {
            print(" {s} vs reference {s}{s}\n", .{
                cfg.name,
                if (prefill) "prefill call (t=32: cuBLAS projections, unsplit attention)" else "decode/verify calls (t<=8)",
                if (layer.is_local or c != 0) "" else " [6 splits as the reference]",
            });
            // Same arithmetic as the reference: the fast tier on decode calls,
            // with the reference's split count on a global layer.
            const same_layout = cfg.tier == .fast and !prefill and (layer.is_local or c == 0);
            for (0..n_stages) |s| {
                var stats: Stats = .{};
                for (0..n_calls) |ci| {
                    if (((calls[ci * 4 + 2] & flag_prefill) != 0) != prefill) continue;
                    const got = res.values[ci][s];
                    if (got.len == 0) continue;
                    const want = golden.get("c{d}.{s}", .{ ci, stage_names[s] }).?;
                    stats.add(got, std.mem.bytesAsSlice(u16, want.data));
                }
                const limit: Limit = if (cfg.tier == .fast and !prefill and s < stage_y)
                    limit_identical
                else if (same_layout and s == stage_y)
                    limit_core
                else if (same_layout and s == stage_out)
                    limit_out
                else
                    limit_rounding;
                stats.report(stage_labels[s], verdict(&stats, limit, &failed));
            }
            if (!prefill) {
                var stats: Stats = .{};
                for (0..n_calls) |ci| {
                    const alt = golden.get("c{d}.y_alt", .{ci}) orelse continue;
                    stats.add(res.values[ci][stage_y], std.mem.bytesAsSlice(u16, alt.data));
                }
                stats.report("gated out vs y_alt", verdict(&stats, limit_rounding, &failed));
            }
        }
    }

    // The two tiers against each other at the recorded calls.
    if (results[2]) |*plain| {
        const fast = &results[0].?;
        print(" fast tier vs plain tier (all recorded calls)\n", .{});
        for (0..n_stages) |s| {
            var stats: Stats = .{};
            for (0..n_calls) |ci| {
                if (fast.values[ci][s].len == 0) continue;
                stats.add(fast.values[ci][s], plain.values[ci][s]);
            }
            stats.report(stage_labels[s], verdict(&stats, limit_rounding, &failed));
        }
    }
    return !failed;
}

// ---------------------------------------------------------------- consistency

const seed_main: u32 = 777;
const seed_rejected: u32 = 4242;

/// Runs `total` positions in chunks from `pattern` and returns all outputs
/// [total][D]. With `speculate`, rejected rows (other inputs) are run and
/// rolled back before some chunks.
fn runChunked(env: *Env, total: u32, pattern: []const u32, speculate: []const u32) ![]u16 {
    const outs = try env.gpa.alloc(u16, @as(usize, total) * D);
    errdefer env.gpa.free(outs);
    var state = try AttnState.init(env.gpu, env.layer.is_local, 1 << 20);
    defer state.deinit();
    var i: usize = 0;
    while (state.len < total) : (i += 1) {
        if (speculate.len != 0 and i % 3 == 1) {
            const pos = state.len;
            try env.step(&state, seed_rejected, speculate[(i / 3) % speculate.len], .{});
            state.truncate(pos);
        }
        const pos = state.len;
        const t = @min(pattern[i % pattern.len], total - pos);
        try env.step(&state, seed_main, t, .{});
        try env.gpu.download(u16, outs[@as(usize, pos) * D ..][0 .. @as(usize, t) * D], env.out);
    }
    return outs;
}

fn countRowMismatches(a: []const u16, b: []const u16) struct { rows: usize, first: usize } {
    var rows: usize = 0;
    var first: usize = std.math.maxInt(usize);
    var r: usize = 0;
    while (r * D < a.len) : (r += 1) {
        if (!std.mem.eql(u16, a[r * D ..][0..D], b[r * D ..][0..D])) {
            rows += 1;
            first = @min(first, r);
        }
    }
    return .{ .rows = rows, .first = first };
}

fn consistencyChecks(env: *Env) !bool {
    const gpa = env.gpa;
    const layer = env.layer;
    // Local: beyond the window and twice around the 2048-position ring.
    // Global: beyond position 8192, where tau starts to grow.
    const total: u32 = if (layer.is_local) 4500 else 8400;
    var failed = false;
    print(" consistency over {d} positions (fast tier, bit-exact comparison of attn_partial)\n", .{total});

    const t0 = util.nowNs();
    const single = try runChunked(env, total, &.{1}, &.{});
    defer gpa.free(single);
    const t1 = util.nowNs();
    print("  reference run: {d} calls of t=1, {d:.1} s\n", .{ total, seconds(t1 - t0) });

    const cases = [_]struct { name: []const u8, pattern: []const u32, speculate: []const u32 }{
        .{ .name = "one call per 2048 positions", .pattern = &.{2048}, .speculate = &.{} },
        .{ .name = "calls of t=8", .pattern = &.{8}, .speculate = &.{} },
        .{ .name = "mixed chunks 1..2048", .pattern = &.{ 1, 2, 3, 5, 8, 13, 40, 64, 65, 128, 300, 1, 1, 2048, 7, 16, 17, 700 }, .speculate = &.{} },
        .{ .name = "mixed chunks + rejected rows (1, 8, 64, 1024)", .pattern = &.{ 1, 8, 1, 1, 5, 130, 1, 2, 900, 1, 1, 33 }, .speculate = &.{ 1, 8, 64, 1024, 8, 3 } },
    };
    for (cases) |case| {
        const start = util.nowNs();
        const outs = try runChunked(env, total, case.pattern, case.speculate);
        defer gpa.free(outs);
        const diff = countRowMismatches(single, outs);
        if (diff.rows != 0) failed = true;
        if (diff.rows == 0) {
            print("  {s:<48} identical  ({d:.1} s)\n", .{ case.name, seconds(util.nowNs() - start) });
        } else {
            print("  {s:<48} {d} rows differ, first at position {d}  FAIL\n", .{ case.name, diff.rows, diff.first });
        }
    }

    // The engine's prefill kernel (attn_prefill) against the split kernels:
    // the same math in another summation order, so close but not bit-exact.
    {
        const saved = layer.split_prefill;
        layer.split_prefill = false;
        const start = util.nowNs();
        const outs = try runChunked(env, total, &.{ 2048, 300, 17, 1, 512 }, &.{});
        layer.split_prefill = saved;
        defer gpa.free(outs);
        var worst: f64 = 0;
        var sum_sq: f64 = 0;
        for (single, outs) |a_bits, b_bits| {
            const fa: f32 = @bitCast(@as(u32, a_bits) << 16);
            const fb: f32 = @bitCast(@as(u32, b_bits) << 16);
            sum_sq += @as(f64, fa) * fa;
            const e = @abs(@as(f64, fa) - fb);
            worst = if (std.math.isNan(e)) std.math.inf(f64) else @max(worst, e);
        }
        const rel = worst / @sqrt(sum_sq / @as(f64, @floatFromInt(single.len)));
        // Each path is within ~5% (max element / rms) of the fp32 plain tier,
        // so two independent rounding errors may add up to ~10%.
        const pass = rel <= 0.1;
        if (!pass) failed = true;
        print("  {s:<48} max err/rms {e:.2}  ({d:.1} s)  {s}\n", .{ "prefill kernel, chunks 2048/300/17/1/512", rel, seconds(util.nowNs() - start), if (pass) "ok" else "FAIL" });
    }

    // Both fast paths against the plain tier (fp32 two-pass softmax).
    {
        const n: u32 = 2100;
        layer.tier = .plain;
        const plain = try runChunked(env, n, &.{512}, &.{});
        layer.tier = .fast;
        defer gpa.free(plain);
        const saved = layer.split_prefill;
        defer layer.split_prefill = saved;
        for ([_]bool{ true, false }) |split| {
            layer.split_prefill = split;
            const outs = try runChunked(env, n, &.{512}, &.{});
            defer gpa.free(outs);
            var worst: f64 = 0;
            var worst_row: usize = 0;
            var sum_sq: f64 = 0;
            var sum_err: f64 = 0;
            for (plain, outs, 0..) |a_bits, b_bits, i| {
                const fa: f32 = @bitCast(@as(u32, a_bits) << 16);
                const fb: f32 = @bitCast(@as(u32, b_bits) << 16);
                sum_sq += @as(f64, fa) * fa;
                const e = @abs(@as(f64, fa) - fb);
                sum_err += e * e;
                if (e > worst) {
                    worst = e;
                    worst_row = i / D;
                }
            }
            const rms = @sqrt(sum_sq / @as(f64, @floatFromInt(plain.len)));
            print("  {s:<48} vs plain tier: max err/rms {e:.2} (row {d}), rms err/rms {e:.2}\n", .{ if (split) "split kernels, chunks of 512" else "prefill kernel, chunks of 512", worst / rms, worst_row, @sqrt(sum_err / @as(f64, @floatFromInt(plain.len))) / rms });
        }
    }

    // The plain tier must be chunking-independent as well (shorter run).
    {
        layer.tier = .plain;
        defer layer.tier = .fast;
        const n: u32 = 40;
        const a = try runChunked(env, n, &.{1}, &.{});
        defer gpa.free(a);
        const b = try runChunked(env, n, &.{ 3, 16, 5, 1 }, &.{ 2, 7 });
        defer gpa.free(b);
        const diff = countRowMismatches(a, b);
        if (diff.rows != 0) failed = true;
        print("  plain tier, {d} positions, t=1 vs chunks + rejected rows: {s}\n", .{ n, if (diff.rows == 0) "identical" else "FAIL" });
    }
    return !failed;
}

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    // Round to nearest, ties to even, on the 16 discarded bits.
    return @intCast((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

/// The bf16 GEMM on synthetic operands: row-count independence (16-row and
/// 64-row kernels), partial tiles, both output types, and the scalar kernel.
fn linearChecks(gpa: Allocator, gpu: *cuda.Gpu) !bool {
    var linear = try @import("model/linear.zig").Linear.init(gpu);
    linear.exact = true;
    const m_max = 70;
    const n_max = 1003;
    const host_x = try gpa.alloc(u16, m_max * D);
    defer gpa.free(host_x);
    const host_w = try gpa.alloc(u16, n_max * D);
    defer gpa.free(host_w);
    genRows(11, 0, 0, host_x);
    genRows(12, 1, 0, host_w);
    const x = try gpu.allocFrom(u16, host_x);
    defer gpu.free(x);
    const w = try gpu.allocFrom(u16, host_w);
    defer gpu.free(w);
    const y = try gpu.alloc(m_max * n_max * 4);
    defer gpu.free(y);
    const full = try gpa.alloc(f32, m_max * n_max);
    defer gpa.free(full);
    const part = try gpa.alloc(f32, m_max * n_max);
    defer gpa.free(part);
    const rounded = try gpa.alloc(u16, m_max * n_max);
    defer gpa.free(rounded);

    // Reference: all rows in one call (64-row kernel), fp32.
    try linear.run(x, w, y, m_max, n_max, D, .f32);
    try gpu.download(f32, full, y);
    var ok = true;

    // Fewer rows (16-row kernel for m <= 16) give the same bits per row.
    for ([_]u32{ 1, 3, 16, 17 }) |m| {
        try linear.run(x, w, y, m, n_max, D, .f32);
        try gpu.download(f32, part[0 .. m * n_max], y);
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(part[0 .. m * n_max]), std.mem.sliceAsBytes(full[0 .. m * n_max]))) ok = false;
    }
    // bf16 output is the fp32 result rounded once.
    try linear.run(x, w, y, m_max, n_max, D, .bf16);
    try gpu.download(u16, rounded, y);
    for (rounded, full) |r, f| {
        if (r != f32ToBf16(f)) ok = false;
    }
    // Scalar kernel: same values up to the summation order.
    try linear.runPlain(x, w, y, m_max, n_max, D, .f32);
    try gpu.download(f32, part, y);
    var worst: f64 = 0;
    var sum_sq: f64 = 0;
    for (part, full) |p, f| {
        worst = @max(worst, @abs(@as(f64, p) - f));
        sum_sq += @as(f64, f) * f;
    }
    const rel = worst / @sqrt(sum_sq / @as(f64, @floatFromInt(full.len)));
    // 2304 fp32 additions in another order: a few 1e-5 of the RMS at most.
    const pass = ok and rel <= 1e-4;
    print("linear {d}x{d}x{d}: rows 1/3/16/17 vs 70 and bf16 rounding {s}, scalar kernel max err/rms {e:.2}  {s}\n", .{
        m_max, n_max, D, if (ok) "identical" else "DIFFER", rel, if (pass) "ok" else "FAIL",
    });

    // Decode products (split K, up to 8 rows): the same bits for every row
    // count, and the exact chain's values up to the summation order.
    linear.exact = false;
    try linear.run(x, w, y, 8, n_max, D, .f32);
    const eight = try gpa.alloc(f32, 8 * n_max);
    defer gpa.free(eight);
    try gpu.download(f32, eight, y);
    var same = true;
    for ([_]u32{ 1, 2, 5 }) |m| {
        try linear.run(x, w, y, m, n_max, D, .f32);
        try gpu.download(f32, part[0 .. m * n_max], y);
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(part[0 .. m * n_max]), std.mem.sliceAsBytes(eight[0 .. m * n_max]))) same = false;
    }
    var worst8: f64 = 0;
    for (eight, full[0 .. 8 * n_max]) |p, f| worst8 = @max(worst8, @abs(@as(f64, p) - f));
    const rel8 = worst8 / @sqrt(sum_sq / @as(f64, @floatFromInt(full.len)));
    const pass8 = same and rel8 <= 1e-4;
    print("linear decode (split K) {d}x{d}: rows 1/2/5 vs 8 {s}, max err/rms vs exact {e:.2}  {s}\n", .{
        n_max, D, if (same) "identical" else "DIFFER", rel8, if (pass8) "ok" else "FAIL",
    });
    return pass and pass8;
}

fn seconds(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) * 1e-9;
}

// ------------------------------------------------------------------ benchmark

fn bench(env: *Env) !void {
    const gpu = env.gpu;
    const layer = env.layer;
    print(" time per forward call (fast tier, synthetic cache contents, {d} splits on global layers)\n", .{layer.global_splits});
    for ([_]u32{ 1000, 32_000, 256_000 }) |context| {
        var state = try AttnState.init(gpu, layer.is_local, context + max_tokens);
        defer state.deinit();
        // bf16 0.125 everywhere: finite keys and values of ordinary size.
        try state.fillSynthetic(context, 0x3E00);
        for ([_]u32{ 1, 8, 2048 }) |t| {
            // A prefill chunk is timed at the two shorter contexts only.
            if (t > 8 and context > 32_000) continue;
            const reps: u32 = if (t > 8) 5 else 30;
            var best: u64 = std.math.maxInt(u64);
            var sum: u64 = 0;
            for (0..reps + 3) |rep| {
                state.len = context;
                state.high_water = context;
                try env.step(&state, seed_main, t, .{ .cache_only = true });
                try gpu.sync();
                state.len = context;
                // Inputs are in place; time the launches up to completion.
                const xk = if (layer.is_local) env.x[0] else env.x[1];
                const xv = if (layer.is_local) env.x[0] else env.x[2];
                const start = util.nowNs();
                try layer.forward(&state, env.x[0], xk, xv, t, env.out);
                try gpu.sync();
                const dt = util.nowNs() - start;
                if (rep >= 3) {
                    best = @min(best, dt);
                    sum += dt;
                }
            }
            // One more call with a synchronization after every stage.
            var profile: attention.Profile = .{};
            {
                state.len = context;
                const xk = if (layer.is_local) env.x[0] else env.x[1];
                const xv = if (layer.is_local) env.x[0] else env.x[2];
                layer.profile = &profile;
                defer layer.profile = null;
                for (0..5) |_| {
                    state.len = context;
                    try layer.forward(&state, env.x[0], xk, xv, t, env.out);
                }
            }
            print("  context {d:>7}  t={d:<4}:  mean {d:>9.1} us  best {d:>9.1} us   state {d:.1} MiB\n", .{
                context,                                                    t, @as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(reps)) / 1e3, @as(f64, @floatFromInt(best)) / 1e3,
                @as(f64, @floatFromInt(state.bytes())) / (1024.0 * 1024.0),
            });
            print("      stages [us]:", .{});
            inline for (@typeInfo(attention.Profile.Stage).@"enum".field_names, 0..) |name, s| {
                print(" {s} {d:.0}", .{ name, @as(f64, @floatFromInt(profile.ns[s])) / 5.0 / 1e3 });
            }
            print("\n", .{});
        }
    }
}
