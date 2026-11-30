//! `dspark-test` command: checks the DSpark drafter and the sampler against
//! values recorded from the reference ops (tools/golden_dspark.py), checks
//! the verification rule statistically, and times draft cycles.
const std = @import("std");
const cuda = @import("cuda.zig");
const util = @import("util.zig");
const safetensors = @import("safetensors.zig");
const Weights = @import("model/weights.zig").Weights;
const dspark = @import("dspark.zig");
const sampler = @import("sampler.zig");
const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;

const print = std.debug.print;
const D = dspark.d_model;
const row_bytes = D * 2;

pub const usage =
    \\  dspark-test [golden] [--model-dir <dir>] [--golden <dir>] [--full <dir>]
    \\             compare derived weights, context K/V, the block forward, the
    \\             Markov head and drafted tokens with the reference (both kernel
    \\             tiers), then run the sampler and verification checks
    \\  dspark-test sampler
    \\             only the sampler and verification checks (no model files)
    \\  dspark-test sampler-bench
    \\             only the sampler timing (candidate path versus full path)
    \\  dspark-test bench [--model-dir <dir>]
    \\             kernel throughput, then median and best time per draft cycle
    \\             for n = 1, 3, 7 at context 1k and 32k, with a stage breakdown
    \\  dspark-test kernels [--model-dir <dir>]
    \\             only the kernel throughput part of the benchmark
    \\
;

const Case = struct { name: []const u8, context: u32, anchor: u32, taps_seed: u32, temperature: f32, seed: u64 };

/// The cases of tools/golden_dspark.py.
const cases = [_]Case{
    .{ .name = "ctx40_greedy", .context = 40, .anchor = 1000, .taps_seed = 1, .temperature = 0.0, .seed = 0 },
    .{ .name = "ctx1500_greedy", .context = 1500, .anchor = 31337, .taps_seed = 2, .temperature = 0.0, .seed = 0 },
    .{ .name = "ctx3000_t08", .context = 3000, .anchor = 150000, .taps_seed = 3, .temperature = 0.8, .seed = 1234567890123 },
    .{ .name = "ctx700_t10", .context = 700, .anchor = 77, .taps_seed = 4, .temperature = 1.0, .seed = 42 },
};

pub fn run(gpa: Allocator, gpu: *cuda.Gpu, args: []const [:0]const u8) !void {
    var mode: []const u8 = "golden";
    var model_dir: []const u8 = "/opt/vllm/models/Inkling-2-Mini";
    var golden_dir: []const u8 = "tests/golden/dspark";
    var full_dir: ?[]const u8 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--model-dir") and i + 1 < args.len) {
            i += 1;
            model_dir = args[i];
        } else if (std.mem.eql(u8, a, "--golden") and i + 1 < args.len) {
            i += 1;
            golden_dir = args[i];
        } else if (std.mem.eql(u8, a, "--full") and i + 1 < args.len) {
            i += 1;
            full_dir = args[i];
        } else if (std.mem.eql(u8, a, "golden") or std.mem.eql(u8, a, "sampler") or std.mem.eql(u8, a, "sampler-bench") or std.mem.eql(u8, a, "bench") or std.mem.eql(u8, a, "kernels")) {
            mode = a;
        } else {
            print("{s}", .{usage});
            return error.Usage;
        }
    }
    var failed = false;
    if (std.mem.eql(u8, mode, "sampler-bench")) {
        try fastPathTiming(gpa, gpu);
    } else if (std.mem.eql(u8, mode, "sampler")) {
        try samplerChecks(gpa, gpu, &failed);
    } else {
        var env = try Env.load(gpa, gpu, model_dir, !std.mem.eql(u8, mode, "golden"));
        defer env.deinit();
        if (std.mem.eql(u8, mode, "kernels")) {
            try kernelBench(&env);
        } else if (std.mem.eql(u8, mode, "bench")) {
            try bench(&env);
        } else {
            try goldenChecks(&env, golden_dir, full_dir, &failed);
            try samplerChecks(gpa, gpu, &failed);
        }
    }
    if (failed) return error.DsparkMismatch;
    print("dspark-test: all checks passed\n", .{});
}

// ---------------------------------------------------------------------------
// Model files.

const Env = struct {
    gpa: Allocator,
    gpu: *cuda.Gpu,
    target_file: safetensors.File,
    embed_norm: safetensors.Region,
    embed_info: safetensors.Info,
    drafter: dspark.Drafter,
    /// One embedding row at a time is resident (the table is 0.86 GiB).
    embed_row: ?safetensors.Region = null,
    /// The output head in host-shared memory, kept only on request.
    shared_unembed: ?safetensors.Region = null,
    shared_unembed_ptr: DevicePtr = 0,

    /// Loads the drafter and the parts of the target checkpoint it borrows.
    /// The drafter copies its tensors and (here) the output head into device
    /// memory, after which the checkpoint memory is released.
    fn load(gpa: Allocator, gpu: *cuda.Gpu, model_dir: []const u8, keep_shared_head: bool) !Env {
        var self: Env = undefined;
        self.gpa = gpa;
        self.gpu = gpu;
        self.embed_row = null;
        self.shared_unembed = null;
        self.shared_unembed_ptr = 0;
        const t0 = util.nowNs();
        var mtp_file = try safetensors.File.open(gpa, try pathZ(gpa, model_dir, "mtp.safetensors"));
        defer mtp_file.close();
        self.target_file = try safetensors.File.open(gpa, try pathZ(gpa, model_dir, "model-00001-of-00001.safetensors"));
        var weights = try Weights.loadPrefix(gpa, gpu, &mtp_file, "", 16);
        defer weights.deinit();
        const un = try self.target_file.loadTensor(gpu, "model.llm.unembed.weight");
        const en = try self.target_file.loadTensor(gpu, "model.llm.embed_norm.weight");
        self.embed_norm = en.region;
        self.embed_info = try self.target_file.require("model.llm.embed.weight");
        const t1 = util.nowNs();
        self.drafter = try dspark.Drafter.init(gpa, gpu, &weights, 0, en.region.devicePtr(en.info), un.region.devicePtr(un.info));
        const t2 = util.nowNs();
        try self.drafter.useDeviceOutputHead();
        if (keep_shared_head) {
            self.shared_unembed = un.region;
            self.shared_unembed_ptr = un.region.devicePtr(un.info);
        } else {
            gpu.freeShared(un.region.mem);
        }
        print("loaded drafter ({d:.2} GiB) and output head in {d:.2} s; derived weights in {d:.3} s\n", .{
            @as(f64, @floatFromInt(weights.bytesLoaded())) / (1 << 30), secs(t1 - t0), secs(t2 - t1),
        });
        return self;
    }

    fn deinit(self: *Env) void {
        self.drafter.deinit();
        if (self.embed_row) |r| self.gpu.freeShared(r.mem);
        if (self.shared_unembed) |r| self.gpu.freeShared(r.mem);
        self.gpu.freeShared(self.embed_norm.mem);
        self.target_file.close();
    }

    /// Makes the embedding row of `token` resident and points the drafter's
    /// table base so that this row is where the kernel looks for it.
    fn useAnchor(self: *Env, token: u32) !void {
        if (self.embed_row) |r| self.gpu.freeShared(r.mem);
        const begin = self.embed_info.begin + @as(u64, token) * row_bytes;
        const region = try self.target_file.loadRange(self.gpu, begin, begin + row_bytes, 1);
        self.embed_row = region;
        const row_ptr: u64 = @intFromPtr(region.mem.ptr) + (begin - region.file_base);
        self.drafter.embed = row_ptr -% @as(u64, token) * row_bytes;
    }
};

fn pathZ(gpa: Allocator, dir: []const u8, name: []const u8) ![:0]const u8 {
    return std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ dir, name }, 0);
}

fn secs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) * 1e-9;
}

// ---------------------------------------------------------------------------
// Synthetic target features, identical to make_taps() of the golden script.

fn fmix32(v: u32) u32 {
    var h = v;
    h ^= h >> 16;
    h *%= 0x85EBCA6B;
    h ^= h >> 13;
    h *%= 0xC2B2AE35;
    h ^= h >> 16;
    return h;
}

const tap_scale = [4]f32{ 1.0 / 128.0, 1.0 / 64.0, 1.0 / 32.0, 1.0 / 64.0 };

fn f32ToBf16(v: f32) u16 {
    // Exact for the values used here (at most 8 significant bits).
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

fn bf16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// Fills taps[t] (bf16 [count, D]) for positions first..first+count.
fn makeTaps(taps: [4][]u16, first: u32, count: u32, seed: u32) void {
    for (0..count) |r| {
        const pos = first + @as(u32, @intCast(r));
        for (0..4) |t| {
            const base = (pos *% 4 +% @as(u32, @intCast(t))) *% D +% seed *% 0x9E3779B9;
            const row = taps[t][r * D ..][0..D];
            for (row, 0..) |*o, c| {
                const hv = fmix32(base +% @as(u32, @intCast(c)));
                o.* = f32ToBf16((@as(f32, @floatFromInt(hv & 0xFF)) - 128.0) * tap_scale[t]);
            }
        }
    }
}

const TapBuffer = struct {
    gpu: *cuda.Gpu,
    mem: []align(4096) u8,
    rows: u32,

    fn init(gpu: *cuda.Gpu, rows: u32) !TapBuffer {
        return .{ .gpu = gpu, .mem = try gpu.allocShared(@as(usize, rows) * 4 * row_bytes), .rows = rows };
    }
    fn deinit(self: *TapBuffer) void {
        self.gpu.freeShared(self.mem);
    }
    fn slices(self: *TapBuffer) [4][]u16 {
        const all: []u16 = @alignCast(std.mem.bytesAsSlice(u16, self.mem));
        const per = @as(usize, self.rows) * D;
        return .{ all[0..per], all[per .. 2 * per], all[2 * per .. 3 * per], all[3 * per .. 4 * per] };
    }
    fn ptrs(self: *TapBuffer, skip_rows: u32) [4]DevicePtr {
        const base: u64 = @intFromPtr(self.mem.ptr);
        var p: [4]DevicePtr = undefined;
        for (&p, 0..) |*v, t| v.* = base + (@as(u64, t) * self.rows + skip_rows) * row_bytes;
        return p;
    }
};

/// Commits `count` synthetic positions in pieces of at most `tb.rows`.
fn commitSynthetic(d: *dspark.Drafter, state: *dspark.DraftState, tb: *TapBuffer, count: u32, seed: u32) !void {
    var done: u32 = 0;
    while (done < count) {
        const n = @min(tb.rows, count - done);
        makeTaps(tb.slices(), state.len, n, seed);
        try d.commit(state, tb.ptrs(0), n);
        done += n;
    }
}

// ---------------------------------------------------------------------------
// Comparison with recorded values.

/// Deviation of bf16-resolution values, measured in units of the expected
/// value's bf16 spacing (2^-7 of its binade).
const Deviation = struct {
    n: usize = 0,
    exact: usize = 0,
    sum_ulp: f64 = 0,
    max_ulp: f64 = 0,
    max_abs: f64 = 0,

    fn add(self: *Deviation, got: f32, want: f32) void {
        self.n += 1;
        if (got == want or (got != got and want != want)) {
            self.exact += 1;
            return;
        }
        const diff: f64 = @abs(@as(f64, got) - @as(f64, want));
        const mag: f64 = @max(@max(@abs(@as(f64, want)), @abs(@as(f64, got))), 1.0 / 65536.0);
        const ulp = std.math.pow(f64, 2.0, @floor(@log2(mag)) - 7.0);
        const e = diff / ulp;
        self.sum_ulp += e;
        self.max_ulp = @max(self.max_ulp, e);
        self.max_abs = @max(self.max_abs, diff);
    }

    fn merge(self: *Deviation, o: Deviation) void {
        self.n += o.n;
        self.exact += o.exact;
        self.sum_ulp += o.sum_ulp;
        self.max_ulp = @max(self.max_ulp, o.max_ulp);
        self.max_abs = @max(self.max_abs, o.max_abs);
    }

    fn report(self: Deviation, label: []const u8) void {
        if (self.n == 0) return;
        const n: f64 = @floatFromInt(self.n);
        print("    {s:<34} {d:>8} values  bit-exact {d:>7.3}%  mean {d:>7.4} ulp  max {d:>8.2} ulp  max abs {e:.2}\n", .{
            label, self.n, 100.0 * @as(f64, @floatFromInt(self.exact)) / n, self.sum_ulp / n, self.max_ulp, self.max_abs,
        });
    }
};

fn devBf16(got: []align(1) const u16, want: []align(1) const u16) Deviation {
    var dv: Deviation = .{};
    for (got, want) |g, w| dv.add(bf16ToF32(g), bf16ToF32(w));
    return dv;
}

fn devF32(got: []align(1) const f32, want: []align(1) const f32) Deviation {
    var dv: Deviation = .{};
    for (got, want) |g, w| dv.add(g, w);
    return dv;
}

const Golden = struct {
    gpa: Allocator,
    dir: []const u8,
    case: []const u8,

    fn read(self: Golden, comptime fmt: []const u8, args: anytype) ![]u8 {
        var name: [64]u8 = undefined;
        const n = try std.fmt.bufPrint(&name, fmt, args);
        const path = try std.fmt.allocPrintSentinel(self.gpa, "{s}/{s}/{s}.bin", .{ self.dir, self.case, n }, 0);
        return util.readFile(self.gpa, path);
    }

    fn tryRead(self: Golden, comptime fmt: []const u8, args: anytype) ?[]u8 {
        var name: [64]u8 = undefined;
        const n = std.fmt.bufPrint(&name, fmt, args) catch return null;
        const path = std.fmt.allocPrintSentinel(self.gpa, "{s}/{s}/{s}.bin", .{ self.dir, self.case, n }, 0) catch return null;
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return null;
        _ = std.c.close(fd);
        return util.readFile(self.gpa, path) catch null;
    }
};

const n_stages = @typeInfo(dspark.Stage).@"enum".field_names.len;

/// Trace sink of one draft cycle: compares each stage with the recording
/// and, when forcing, replaces the device buffer with the recorded values so
/// the following stage is measured in isolation.
const Tracer = struct {
    gpu: *cuda.Gpu,
    gpa: Allocator,
    golden: Golden,
    force: bool,
    dev: [n_stages]Deviation = @splat(.{}),
    failed: bool = false,

    fn file(stage: dspark.Stage) ?[]const u8 {
        return switch (stage) {
            .embed => "x_embed",
            .h_in => "h_in_{d}",
            .qkv_raw => "qkv_raw_{d}",
            .qkv => "qkv_{d}",
            .attn => "attn_{d}",
            .o => "o_{d}",
            .h_post => "h_post_{d}",
            .act => "act_{d}",
            .mlp => "mlp_{d}",
            .h_final => "h_final",
            .residual => "residual",
            .rnn_context => "rnn_context",
            .base, .rnn_raw, .rnn_state, .rnn_latent => null,
        };
    }

    fn call(ctx: *anyopaque, stage: dspark.Stage, index: u32, ptr: DevicePtr, bytes: usize) void {
        const self: *Tracer = @ptrCast(@alignCast(ctx));
        self.handle(stage, index, ptr, bytes) catch {
            self.failed = true;
        };
    }

    fn handle(self: *Tracer, stage: dspark.Stage, index: u32, ptr: DevicePtr, bytes: usize) !void {
        const got = try self.gpa.alloc(u8, bytes);
        defer self.gpa.free(got);
        const si = @backingInt(stage);
        switch (stage) {
            .base => {
                // Rows 1..7 of [8, vocab16], every 97th real column.
                const want = self.golden.tryRead("base_sub", .{}) orelse return;
                const w16 = std.mem.bytesAsSlice(u16, want);
                const cols = (dspark.vocab + 96) / 97;
                const stride = bytes / 2 / dspark.block_rows;
                try self.gpu.download(u8, got, ptr);
                const g16 = std.mem.bytesAsSlice(u16, got);
                for (0..dspark.max_draft) |s| for (0..cols) |c| {
                    self.dev[si].add(bf16ToF32(g16[(s + 1) * stride + c * 97]), bf16ToF32(w16[s * cols + c]));
                };
            },
            .rnn_raw, .rnn_state, .rnn_latent => {
                const name = switch (stage) {
                    .rnn_raw => "rnn_raw",
                    .rnn_state => "rnn_state",
                    else => "rnn_latent",
                };
                const want_all = self.golden.tryRead("{s}", .{name}) orelse return;
                const want = want_all[index * bytes ..][0..bytes];
                try self.gpu.download(u8, got, ptr);
                if (stage == .rnn_raw) {
                    self.dev[si].merge(devF32(std.mem.bytesAsSlice(f32, got), std.mem.bytesAsSlice(f32, want)));
                } else {
                    self.dev[si].merge(devBf16(std.mem.bytesAsSlice(u16, got), std.mem.bytesAsSlice(u16, want)));
                    if (self.force) try self.gpu.upload(u8, ptr, want);
                }
            },
            else => {
                const fmt = file(stage).?;
                var name: [64]u8 = undefined;
                const n = if (std.mem.indexOf(u8, fmt, "{d}")) |at|
                    try std.fmt.bufPrint(&name, "{s}{d}", .{ fmt[0..at], index })
                else
                    fmt;
                const want = self.golden.tryRead("{s}", .{n}) orelse return;
                if (want.len != bytes) return error.GoldenSize;
                try self.gpu.download(u8, got, ptr);
                if (stage == .rnn_context) {
                    self.dev[si].merge(devF32(std.mem.bytesAsSlice(f32, got), std.mem.bytesAsSlice(f32, want)));
                } else {
                    self.dev[si].merge(devBf16(std.mem.bytesAsSlice(u16, got), std.mem.bytesAsSlice(u16, want)));
                }
                if (self.force) try self.gpu.upload(u8, ptr, want);
            },
        }
    }

    fn report(self: *const Tracer) void {
        inline for (@typeInfo(dspark.Stage).@"enum".field_names, 0..) |name, si| self.dev[si].report(name);
    }
};

fn goldenChecks(env: *Env, golden_dir: []const u8, full_dir: ?[]const u8, failed: *bool) !void {
    const gpu = env.gpu;
    const gpa = env.gpa;
    const d = &env.drafter;
    try derivedChecks(env, golden_dir, failed);

    var tb = try TapBuffer.init(gpu, 512);
    defer tb.deinit();
    const scratch = try gpu.alloc(16 * dspark.n_kv_heads * dspark.head_dim * 2 * 2);
    defer gpu.free(scratch);
    const kv_bytes = 8 * dspark.n_kv_heads * dspark.head_dim * 2;

    var agree: [2]u32 = .{ 0, 0 };
    var total_tokens: u32 = 0;
    for (cases) |case| {
        const golden: Golden = .{ .gpa = gpa, .dir = golden_dir, .case = case.name };
        const want_tokens = std.mem.bytesAsSlice(u32, try golden.read("tokens", .{}));
        try env.useAnchor(case.anchor);
        total_tokens += dspark.max_draft;
        for ([_]dspark.Tier{ .plain, .fast }, 0..) |tier, ti| {
            print("case {s} (context {d}, temperature {d}), tier {s}\n", .{ case.name, case.context, case.temperature, @tagName(tier) });
            d.tier = tier;
            var state = try dspark.DraftState.init(gpu, case.context + 64);
            defer state.deinit();

            // Context of the first 8 positions, checked before the rings wrap.
            makeTaps(tb.slices(), 0, 8, case.taps_seed);
            if (ti == 0) {
                var mix_dev: Deviation = .{};
                for (0..dspark.n_layers) |l| {
                    const want = golden.tryRead("mix_{d}", .{l}) orelse continue;
                    const out = try gpu.alloc(8 * row_bytes);
                    defer gpu.free(out);
                    const taps = tb.ptrs(0);
                    try gpu.launch(try gpu.function("dspark_mix"), .{ 8, 1, 1 }, .{ 256, 1, 1 }, .{
                        taps[0], taps[1], taps[2], taps[3], @as(u64, @intFromPtr(&d.shared.fuse_alpha[l])), d.layers[l].dflare_norm, out, dspark.norm_eps, @as(u32, 0), @as(u32, 0),
                    });
                    const got = try gpa.alloc(u16, 8 * D);
                    try gpu.download(u16, got, out);
                    mix_dev.merge(devBf16(got, std.mem.bytesAsSlice(u16, want)));
                }
                mix_dev.report("feature mix (3 layers, 8 rows)");
            }
            try d.commit(&state, tb.ptrs(0), 8);
            var k_dev: Deviation = .{};
            var v_dev: Deviation = .{};
            const got_kv = try gpa.alloc(u16, 2 * kv_bytes / 2);
            for (0..dspark.n_layers) |l| {
                try d.readContext(&state, l, 0, 8, scratch, scratch + kv_bytes);
                try gpu.download(u16, got_kv, scratch);
                if (golden.tryRead("ctx_k_{d}", .{l})) |want| k_dev.merge(devBf16(got_kv[0 .. kv_bytes / 2], std.mem.bytesAsSlice(u16, want[0..kv_bytes])));
                if (golden.tryRead("ctx_v_{d}", .{l})) |want| v_dev.merge(devBf16(got_kv[kv_bytes / 2 ..], std.mem.bytesAsSlice(u16, want[0..kv_bytes])));
            }
            try commitSynthetic(d, &state, &tb, case.context - 8, case.taps_seed);
            for (0..dspark.n_layers) |l| {
                try d.readContext(&state, l, case.context - 8, 8, scratch, scratch + kv_bytes);
                try gpu.download(u16, got_kv, scratch);
                if (golden.tryRead("ctx_k_{d}", .{l})) |want| k_dev.merge(devBf16(got_kv[0 .. kv_bytes / 2], std.mem.bytesAsSlice(u16, want[kv_bytes..])));
                if (golden.tryRead("ctx_v_{d}", .{l})) |want| v_dev.merge(devBf16(got_kv[kv_bytes / 2 ..], std.mem.bytesAsSlice(u16, want[kv_bytes..])));
            }
            k_dev.report("context keys (16 positions)");
            v_dev.report("context values (16 positions)");
            if (golden.tryRead("f_rnn", .{})) |want| {
                const got = try gpa.alloc(u16, D);
                try gpu.download(u16, got, state.f_rnn + @as(u64, (case.context - 1) % 64) * row_bytes);
                devBf16(got, std.mem.bytesAsSlice(u16, want)).report("f_rnn");
            }

            const sampling: dspark.DraftSampling = .{ .temperature = case.temperature, .seed = case.seed };
            // Each stage from the recorded output of the previous one.
            var forced: Tracer = .{ .gpu = gpu, .gpa = gpa, .golden = golden, .force = true };
            d.trace = .{ .ctx = &forced, .func = Tracer.call };
            const forced_tokens = try gpa.dupe(u32, try d.draft(&state, case.anchor, dspark.max_draft, sampling));
            if (forced.dev[@backingInt(dspark.Stage.h_in)].n != 0) {
                print("  per stage, inputs taken from the recording{s}:\n", .{if (forced.dev[@backingInt(dspark.Stage.act)].n != 0) "" else " where recorded"});
                forced.report();
            }
            // The whole cycle on its own.
            var free: Tracer = .{ .gpu = gpu, .gpa = gpa, .golden = golden, .force = false };
            d.trace = .{ .ctx = &free, .func = Tracer.call };
            const tokens = try gpa.dupe(u32, try d.draft(&state, case.anchor, dspark.max_draft, sampling));
            d.trace = null;
            if (forced.failed or free.failed) return error.TraceFailed;
            // In isolation every stage must sit at the rounding level of the
            // reference: products and norms almost bit-exact, attention (whose
            // softmax weights are rounded to bf16 relative to a different
            // running maximum) within a few bf16 steps of small values.
            // Only cases recorded with every stage isolate each stage.
            const all_stages = forced.dev[@backingInt(dspark.Stage.act)].n != 0;
            inline for (@typeInfo(dspark.Stage).@"enum".field_names, 0..) |name, si| {
                const dv = forced.dev[si];
                if (all_stages and dv.n != 0) {
                    const exact = @as(f64, @floatFromInt(dv.exact)) / @as(f64, @floatFromInt(dv.n));
                    const stage: dspark.Stage = @fromBackingInt(@intCast(si));
                    const ok = switch (stage) {
                        .attn => exact >= 0.7 and dv.max_abs <= 0.07,
                        .rnn_context, .rnn_raw => dv.max_abs <= 1e-3,
                        else => exact >= 0.99 and dv.max_abs <= 0.26,
                    };
                    if (!ok) {
                        print("    stage {s} deviates more than expected\n", .{name});
                        failed.* = true;
                    }
                }
            }
            print("  end to end:\n", .{});
            free.dev[@backingInt(dspark.Stage.h_final)].report("block output h");
            free.dev[@backingInt(dspark.Stage.base)].report("base logits (every 97th)");
            free.dev[@backingInt(dspark.Stage.rnn_context)].report("rnn context (fp32)");
            free.dev[@backingInt(dspark.Stage.rnn_state)].report("rnn state");

            // Draft logits.
            const q = try gpa.alloc(f32, dspark.max_draft * dspark.vocab);
            defer gpa.free(q);
            try gpu.download(f32, q, d.q_logits);
            const cols = (dspark.vocab + 96) / 97;
            const q_sub = std.mem.bytesAsSlice(u16, try golden.read("q_sub", .{}));
            var q_dev: Deviation = .{};
            for (0..dspark.max_draft) |s| for (0..cols) |c| q_dev.add(q[s * dspark.vocab + c * 97], bf16ToF32(q_sub[s * cols + c]));
            q_dev.report("draft logits q (every 97th)");
            const top_ids = std.mem.bytesAsSlice(u32, try golden.read("q_top_ids", .{}));
            const top_values = std.mem.bytesAsSlice(f32, try golden.read("q_top_values", .{}));
            var top_dev: Deviation = .{};
            var argmax_same: u32 = 0;
            for (0..dspark.max_draft) |s| {
                for (0..32) |j| top_dev.add(q[s * dspark.vocab + top_ids[s * 32 + j]], top_values[s * 32 + j]);
                const row = q[s * dspark.vocab ..][0..dspark.vocab];
                var best: usize = 0;
                for (row, 0..) |v, id| {
                    if (v > row[best]) best = id;
                }
                // Recorded ties are listed in unspecified order.
                if (row[best] == row[top_ids[s * 32]]) argmax_same += 1;
            }
            top_dev.report("draft logits q (reference top 32)");
            {
                // All 7 x 200058 logits where recorded (next to the other files, or under --full).
                const full: Golden = .{ .gpa = gpa, .dir = full_dir orelse golden_dir, .case = case.name };
                if (full.tryRead("q_full", .{})) |want| {
                    defer gpa.free(want);
                    const w16 = std.mem.bytesAsSlice(u16, want);
                    var full_dev: Deviation = .{};
                    for (q, w16) |g, w| full_dev.add(g, bf16ToF32(w));
                    full_dev.report("draft logits q (all 7 x 200058)");
                }
            }
            var same: u32 = 0;
            for (tokens, want_tokens) |g, w| {
                if (g == w) same += 1;
            }
            var same_forced: u32 = 0;
            for (forced_tokens, want_tokens) |g, w| {
                if (g == w) same_forced += 1;
            }
            agree[ti] += same;
            print("    drafted tokens {any}\n    reference      {any}\n    token agreement {d}/7 end to end, {d}/7 stage-forced; argmax of q equals reference argmax in {d}/7 rows\n", .{
                tokens, want_tokens, same, same_forced, argmax_same,
            });
            if (same != dspark.max_draft or q_dev.max_abs > 0.5) failed.* = true;
        }
    }
    print("drafted-token agreement with the reference: plain tier {d}/{d}, fast tier {d}/{d}\n", .{ agree[0], total_tokens, agree[1], total_tokens });
    try tierChecks(env, failed);
}

fn derivedChecks(env: *Env, golden_dir: []const u8, failed: *bool) !void {
    const gpu = env.gpu;
    const gpa = env.gpa;
    const d = &env.drafter;
    const golden: Golden = .{ .gpa = gpa, .dir = golden_dir, .case = "derived" };
    print("derived weights\n", .{});
    const alpha_want = std.mem.bytesAsSlice(f32, try golden.read("fuse_alpha", .{}));
    var alpha_dev: f64 = 0;
    for (0..16) |i| alpha_dev = @max(alpha_dev, @abs(@as(f64, d.shared.fuse_alpha[i / 4][i % 4]) - alpha_want[i]));
    print("    softmax(fuse_weight)               16 values  max abs err {e:.2}\n", .{alpha_dev});

    const fb_want = std.mem.bytesAsSlice(u16, try golden.read("fold_bias", .{}));
    const fb = try gpa.alloc(u16, 200064);
    try gpu.download(u16, fb, d.fold_bias);
    var fb_dev: Deviation = .{};
    for (fb_want, 0..) |w, i| {
        if (i * 16 < fb.len) fb_dev.add(bf16ToF32(fb[i * 16]), bf16ToF32(w));
    }
    fb_dev.report("fold_bias (every 16th row)");

    const fw_want = std.mem.bytesAsSlice(u16, try golden.read("fold_weight", .{}));
    var fw_dev: Deviation = .{};
    var row: [dspark.markov_rank]u16 = undefined;
    var r: usize = 0;
    while (r * 1009 < 200064) : (r += 1) {
        try gpu.download(u16, &row, d.fold_weight + r * 1009 * dspark.markov_rank * 2);
        fw_dev.merge(devBf16(&row, fw_want[r * dspark.markov_rank ..][0..dspark.markov_rank]));
    }
    fw_dev.report("fold_weight (every 1009th row)");

    const cs_want = std.mem.bytesAsSlice(f32, try golden.read("cos_sin", .{}));
    const rope_rows = [_]u32{ 0, 1, 2, 3, 7, 100, 1023, 1024, 4097, 32767, 65535, 131071 };
    var cs_dev: f64 = 0;
    var cs_exact: usize = 0;
    for (rope_rows, 0..) |pos, i| {
        var got: [dspark.head_dim]f32 = undefined;
        d.fillRope(&got, pos);
        for (got, cs_want[i * dspark.head_dim ..][0..dspark.head_dim]) |g, w| {
            cs_dev = @max(cs_dev, @abs(@as(f64, g) - w));
            if (g == w) cs_exact += 1;
        }
    }
    print("    RoPE cos/sin table                 {d} values  bit-exact {d:.2}%  max abs err {e:.2}\n", .{
        rope_rows.len * dspark.head_dim, 100.0 * @as(f64, @floatFromInt(cs_exact)) / @as(f64, @floatFromInt(rope_rows.len * dspark.head_dim)), cs_dev,
    });
    if (alpha_dev > 1e-6 or cs_dev > 1e-5 or fb_dev.max_ulp > 1.0 or fw_dev.max_ulp > 1.0) failed.* = true;
}

/// Plain tier versus fast tier on contexts the recordings do not cover,
/// including one that exercises the ring wrap and a rollback.
fn tierChecks(env: *Env, failed: *bool) !void {
    const gpu = env.gpu;
    const gpa = env.gpa;
    const d = &env.drafter;
    print("plain tier versus fast tier\n", .{});
    var tb = try TapBuffer.init(gpu, 512);
    defer tb.deinit();
    const q_plain = try gpa.alloc(f32, dspark.max_draft * dspark.vocab);
    defer gpa.free(q_plain);
    const q_fast = try gpa.alloc(f32, dspark.max_draft * dspark.vocab);
    defer gpa.free(q_fast);
    const contexts = [_]u32{ 1, 9, 1032, 2600, 5000 };
    for (contexts, 0..) |context, ci| {
        const anchor: u32 = 5000 + 37 * @as(u32, @intCast(ci));
        try env.useAnchor(anchor);
        var tokens: [2][dspark.max_draft]u32 = undefined;
        var h: [2][]u16 = undefined;
        for ([_]dspark.Tier{ .plain, .fast }, 0..) |tier, ti| {
            d.tier = tier;
            var state = try dspark.DraftState.init(gpu, context + 64);
            defer state.deinit();
            // Commit past the context, then roll back: the stale positions
            // must not be visible.
            try commitSynthetic(d, &state, &tb, context + 5, 77);
            state.truncate(context);
            const sampling: dspark.DraftSampling = .{ .temperature = if (ci % 2 == 0) 0.0 else 0.9, .seed = 99 + ci };
            @memcpy(&tokens[ti], try d.draft(&state, anchor, dspark.max_draft, sampling));
            try gpu.download(f32, if (ti == 0) q_plain else q_fast, d.q_logits);
            h[ti] = try gpa.alloc(u16, dspark.block_rows * D);
            try gpu.download(u16, h[ti], d.h);
        }
        var q_dev: Deviation = .{};
        for (q_fast, q_plain) |g, w| q_dev.add(g, w);
        var label: [64]u8 = undefined;
        devBf16(h[1], h[0]).report(try std.fmt.bufPrint(&label, "context {d}: block output h", .{context}));
        q_dev.report(try std.fmt.bufPrint(&label, "context {d}: q logits (all)", .{context}));
        // A state that never held the rolled-back positions must give the
        // same logits bit for bit, and a shorter draft the same first tokens.
        {
            d.tier = .fast;
            var state = try dspark.DraftState.init(gpu, context + 64);
            defer state.deinit();
            try commitSynthetic(d, &state, &tb, context, 77);
            const sampling: dspark.DraftSampling = .{ .temperature = if (ci % 2 == 0) 0.0 else 0.9, .seed = 99 + ci };
            const short = try gpa.dupe(u32, try d.draft(&state, anchor, 3, sampling));
            _ = try d.draft(&state, anchor, dspark.max_draft, sampling);
            const q_straight = try gpa.alloc(f32, dspark.max_draft * dspark.vocab);
            defer gpa.free(q_straight);
            try gpu.download(f32, q_straight, d.q_logits);
            const identical = std.mem.eql(u8, std.mem.sliceAsBytes(q_straight), std.mem.sliceAsBytes(q_fast));
            const prefix_ok = std.mem.eql(u32, short, tokens[1][0..3]);
            print("    context {d}: rollback of 5 positions leaves q bit-identical: {s}; n = 3 draft equals the first 3 tokens: {s}\n", .{
                context, if (identical) "yes" else "NO", if (prefix_ok) "yes" else "NO",
            });
            if (!identical or !prefix_ok) failed.* = true;
        }
        // Verification on the full vocabulary with the target equal to the
        // draft distribution: every draft token must be accepted.
        {
            var smp = try sampler.Sampler.init(gpu, dspark.vocab);
            defer smp.deinit();
            const row_size: usize = dspark.vocab * 4;
            const target = try gpu.alloc((dspark.max_draft + 1) * row_size);
            defer gpu.free(target);
            try gpu.copy(target, d.q_logits, dspark.max_draft * row_size);
            try gpu.copy(target + dspark.max_draft * row_size, d.q_logits, row_size);
            const temperature: f32 = if (ci % 2 == 0) 0.0 else 0.9;
            const verdict = try smp.verify(target, d.q_logits, &tokens[1], .{ .temperature = temperature, .seed = 99 + ci }, context, null);
            const ok = verdict.accepted == dspark.max_draft and verdict.token < dspark.vocab;
            print("    context {d}: verify with target = draft distribution (T {d}): accepted {d}/7, bonus token {d} {s}\n", .{
                context, temperature, verdict.accepted, verdict.token, if (ok) "ok" else "FAIL",
            });
            if (!ok) failed.* = true;
        }
        const same = std.mem.eql(u32, &tokens[0], &tokens[1]);
        print("    context {d}: tokens plain {any} fast {any} {s}\n", .{ context, tokens[0], tokens[1], if (same) "equal" else "DIFFER" });
        if (q_dev.max_abs > 0.5) failed.* = true;
    }
    d.tier = .fast;
}

// ---------------------------------------------------------------------------
// Sampler and verification.

const Rng = struct {
    s: u64,
    fn next(self: *Rng) u64 {
        self.s +%= 0x9E3779B97F4A7C15;
        var z = self.s;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }
    fn uniform(self: *Rng) f32 {
        return @as(f32, @floatFromInt(self.next() >> 40)) / 16777216.0;
    }
    fn normal(self: *Rng) f32 {
        const u1v = @max(self.uniform(), 1e-7);
        const u2v = self.uniform();
        return @sqrt(-2.0 * @log(u1v)) * @cos(2.0 * std.math.pi * u2v);
    }
};

fn softmaxInto(out: []f64, logits: []const f32) void {
    var mx: f64 = -std.math.inf(f64);
    for (logits) |v| mx = @max(mx, v);
    var sum: f64 = 0;
    for (logits, out) |v, *o| {
        o.* = @exp(@as(f64, v) - mx);
        sum += o.*;
    }
    for (out) |*o| o.* /= sum;
}

/// Pearson chi-square of counts against expected probabilities; bins with
/// an expectation below 5 are pooled. Returns the statistic and its degrees
/// of freedom.
fn chiSquare(counts: []const u64, probs: []const f64, total: u64) struct { chi2: f64, df: f64, tv: f64 } {
    const n: f64 = @floatFromInt(total);
    var chi2: f64 = 0;
    var bins: f64 = 0;
    var pooled_obs: f64 = 0;
    var pooled_exp: f64 = 0;
    var tv: f64 = 0;
    for (counts, probs) |c, p| {
        const e = p * n;
        const o: f64 = @floatFromInt(c);
        tv += @abs(o / n - p);
        if (e < 5) {
            pooled_obs += o;
            pooled_exp += e;
            continue;
        }
        chi2 += (o - e) * (o - e) / e;
        bins += 1;
    }
    if (pooled_exp > 0) {
        if (pooled_exp >= 1) {
            chi2 += (pooled_obs - pooled_exp) * (pooled_obs - pooled_exp) / pooled_exp;
            bins += 1;
        } else if (pooled_obs > 0 and pooled_exp == 0) {
            chi2 = std.math.inf(f64);
        }
    }
    return .{ .chi2 = chi2, .df = @max(bins - 1, 1), .tv = tv / 2 };
}

fn samplerChecks(gpa: Allocator, gpu: *cuda.Gpu, failed: *bool) !void {
    try chainCheck(gpa, gpu, failed);
    try greedyVerifyCheck(gpa, gpu, failed);
    try verifyDistributionCheck(gpa, gpu, failed);
    try fastSampleDistributionCheck(gpa, gpu, failed);
    try fastPathEquivalenceCheck(gpa, gpu, failed);
    try fastPathTiming(gpa, gpu);
}

/// The sampler chain against a sort-based CPU transcription of the reference.
fn chainCheck(gpa: Allocator, gpu: *cuda.Gpu, failed: *bool) !void {
    const V = 5000;
    print("sampler chain versus CPU reference (vocabulary {d})\n", .{V});
    var s = try sampler.Sampler.init(gpu, V);
    defer s.deinit();
    var hist = try sampler.History.init(gpu, V);
    defer hist.deinit();
    var rng: Rng = .{ .s = 7 };
    const rows = 4;
    const host = try gpa.alloc(f32, rows * V);
    defer gpa.free(host);
    for (host) |*v| v.* = 3.0 * rng.normal();
    const logits = try gpu.allocFrom(f32, host);
    defer gpu.free(logits);
    var prompt: [300]u32 = undefined;
    for (&prompt) |*p| p.* = @intCast(rng.next() % V);
    hist.addPrompt(&prompt);
    var outs: [200]u32 = undefined;
    for (&outs) |*p| p.* = @intCast(rng.next() % 400);
    hist.addOutput(&outs);

    const configs = [_]sampler.Params{
        .{ .temperature = 0.7 },
        .{ .temperature = 1.0, .min_p = 0.05 },
        .{ .temperature = 1.3, .top_k = 50 },
        .{ .temperature = 0.9, .top_p = 0.9 },
        .{ .temperature = 0.8, .top_k = 200, .top_p = 0.95, .min_p = 0.001 },
        .{ .temperature = 1.0, .top_p = 0.5, .repetition_penalty = 1.2, .frequency_penalty = 0.3, .presence_penalty = 0.4 },
        .{ .temperature = 0.0, .repetition_penalty = 1.3 },
    };
    const got = try gpa.alloc(f32, rows * V);
    defer gpa.free(got);
    const want = try gpa.alloc(f32, V);
    defer gpa.free(want);
    const order = try gpa.alloc(u32, V);
    defer gpa.free(order);
    const row_tokens = [_]u32{ 11, 12, 11 };
    for (configs, 0..) |p, ci| {
        try s.process(logits, rows, p, &hist, &row_tokens);
        try gpu.sync();
        try gpu.download(f32, got, s.processed);
        var kept_diff: usize = 0;
        var value_diff: f64 = 0;
        var kept: usize = 0;
        for (0..rows) |r| {
            cpuChain(want, host[r * V ..][0..V], p, &hist, row_tokens[0..r], order);
            for (got[r * V ..][0..V], want) |g, w| {
                const g_kept = g != -std.math.inf(f32);
                const w_kept = w != -std.math.inf(f32);
                if (w_kept) kept += 1;
                if (g_kept != w_kept) {
                    kept_diff += 1;
                } else if (g_kept) {
                    value_diff = @max(value_diff, @abs(@as(f64, g) - w));
                }
            }
        }
        print("    config {d}: T {d} top_k {d} top_p {d} min_p {d} rep {d} freq {d} pres {d}: kept {d} tokens, mask mismatches {d}, max value diff {e:.1}\n", .{
            ci, p.temperature, p.top_k, p.top_p, p.min_p, p.repetition_penalty, p.frequency_penalty, p.presence_penalty, kept, kept_diff, value_diff,
        });
        if (kept_diff != 0 or value_diff > 1e-5) failed.* = true;
    }

    // Top log-probabilities and rank.
    const top = try s.topLogprobs(logits, 5, 1234);
    const probs = try gpa.alloc(f64, V);
    defer gpa.free(probs);
    softmaxInto(probs, host[0..V]);
    var lp_diff: f64 = 0;
    var descending = true;
    for (top.ids, top.logprobs, 0..) |id, lp, j| {
        lp_diff = @max(lp_diff, @abs(@as(f64, lp) - @log(probs[id])));
        if (j > 0 and probs[id] > probs[top.ids[j - 1]]) descending = false;
    }
    var best: usize = 0;
    var rank: u32 = 0;
    for (probs, 0..) |pv, id| {
        if (pv > probs[best]) best = id;
        if (pv >= probs[1234]) rank += 1;
    }
    lp_diff = @max(lp_diff, @abs(@as(f64, top.token_logprob) - @log(probs[1234])));
    const top_ok = top.ids[0] == best and descending and rank == top.token_rank and lp_diff < 1e-4;
    print("    top-5 logprobs: ids {any}, max logprob err {e:.1}, token rank {d} (expected {d}) {s}\n", .{ top.ids, lp_diff, top.token_rank, rank, if (top_ok) "ok" else "FAIL" });
    if (!top_ok) failed.* = true;

    // A draw depends on (seed, position, row contents) only, not on which
    // rows are sampled together.
    const params: sampler.Params = .{ .temperature = 0.9, .top_p = 0.95, .seed = 0xABCDEF0123 };
    var together: [rows]u32 = undefined;
    @memcpy(&together, try s.sample(logits, rows, params, 100, null));
    var batching_ok = true;
    for (0..rows) |r| {
        const one = try s.sample(logits + r * V * 4, 1, params, 100 + @as(u32, @intCast(r)), null);
        if (one[0] != together[r]) batching_ok = false;
    }
    print("    rows sampled together {any} equal rows sampled one by one: {s}\n", .{ together, if (batching_ok) "yes" else "NO" });
    if (!batching_ok) failed.* = true;
}

/// Sort-based transcription of the reference chain for one row.
fn cpuChain(out: []f32, row: []const f32, p: sampler.Params, hist: *const sampler.History, earlier: []const u32, order: []u32) void {
    const neg_inf = -std.math.inf(f32);
    const penal = p.repetition_penalty != 1.0 or p.frequency_penalty != 0.0 or p.presence_penalty != 0.0;
    const greedy = p.temperature == 0.0;
    for (row, out, 0..) |x0, *o, v| {
        var x = x0;
        if (penal) {
            var count: i32 = hist.output_counts[v];
            for (earlier) |t| {
                if (t == v) count += 1;
            }
            const in_prompt = (hist.prompt_mask[v >> 5] >> @intCast(v & 31)) & 1 != 0;
            if (p.repetition_penalty != 1.0 and (in_prompt or count > 0)) x *= if (x > 0) 1.0 / p.repetition_penalty else p.repetition_penalty;
            x -= p.frequency_penalty * @as(f32, @floatFromInt(count));
            x -= p.presence_penalty * @as(f32, if (count > 0) 1.0 else 0.0);
        }
        if (!greedy and p.temperature != 1.0) x = x / p.temperature;
        o.* = x;
    }
    if (greedy) return;
    if (p.min_p != 0.0) {
        var mx = neg_inf;
        for (out) |v| mx = @max(mx, v);
        const threshold = mx + @log(p.min_p);
        for (out) |*v| {
            if (v.* < threshold) v.* = neg_inf;
        }
    }
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const Ctx = struct {
        vals: []const f32,
        fn lessThan(c: @This(), a: u32, b: u32) bool {
            return c.vals[a] < c.vals[b];
        }
    };
    std.mem.sort(u32, order, Ctx{ .vals = out }, Ctx.lessThan);
    if (p.top_k != 0 and p.top_k < out.len) {
        const kth = out[order[out.len - p.top_k]];
        for (out) |*v| {
            if (v.* < kth) v.* = neg_inf;
        }
    }
    if (p.top_p < 1.0) {
        var mx: f64 = -std.math.inf(f64);
        for (out) |v| mx = @max(mx, v);
        var sum: f64 = 0;
        for (out) |v| sum += @exp(@as(f64, v) - mx);
        var cum: f64 = 0;
        // Ascending cumulative probability; tokens with cum <= 1 - top_p go.
        for (order[0 .. order.len - 1]) |id| {
            cum += @exp(@as(f64, out[id]) - mx) / sum;
            if (cum <= 1.0 - @as(f64, p.top_p)) out[id] = neg_inf;
        }
    }
}

/// Temperature 0: the accepted prefix is the run of drafts that equal the
/// target argmax, and the emitted token is the argmax of the next row.
fn greedyVerifyCheck(gpa: Allocator, gpu: *cuda.Gpu, failed: *bool) !void {
    const V = 1000;
    const n = 7;
    print("verification at temperature 0\n", .{});
    var s = try sampler.Sampler.init(gpu, V);
    defer s.deinit();
    var rng: Rng = .{ .s = 21 };
    const host = try gpa.alloc(f32, (n + 1) * V);
    defer gpa.free(host);
    for (host) |*v| v.* = rng.normal();
    var argmax: [n + 1]u32 = undefined;
    for (0..n + 1) |r| {
        var best: u32 = 0;
        for (host[r * V ..][0..V], 0..) |v, id| {
            if (v > host[r * V + best]) best = @intCast(id);
        }
        argmax[r] = best;
    }
    const target = try gpu.allocFrom(f32, host);
    defer gpu.free(target);
    const q = try gpu.allocFrom(f32, host[0 .. n * V]);
    defer gpu.free(q);
    var ok = true;
    for (0..n + 1) |first_wrong| {
        var draft: [n]u32 = undefined;
        for (&draft, 0..) |*t, i| t.* = if (i == first_wrong) (argmax[i] + 1) % V else argmax[i];
        // Tokens after the first mismatch must not matter.
        if (first_wrong + 2 < n) draft[first_wrong + 2] = 3;
        const verdict = try s.verify(target, q, &draft, .{ .temperature = 0 }, 500, null);
        if (verdict.accepted != first_wrong or verdict.token != argmax[first_wrong]) ok = false;
    }
    // Shorter drafts: n' tokens, n' + 1 rows.
    for (0..n) |len| {
        const verdict = try s.verify(target, q, argmax[0..len], .{ .temperature = 0 }, 500, null);
        if (verdict.accepted != len or verdict.token != argmax[len]) ok = false;
    }
    print("    accepted prefix and emitted token for every first-mismatch position 0..7 and every draft length 0..6: {s}\n", .{if (ok) "ok" else "FAIL"});
    if (!ok) failed.* = true;
}

/// Temperature > 0: over many seeds the token emitted at each position
/// follows the processed target distribution, for a draft distribution close
/// to the target and for an unrelated one.
fn verifyDistributionCheck(gpa: Allocator, gpu: *cuda.Gpu, failed: *bool) !void {
    const V = 48;
    const n = 3;
    const trials = 60000;
    print("verification at temperature > 0: emitted-token distribution over {d} seeds, vocabulary {d}, {d} draft tokens\n", .{ trials, V, n });
    var s = try sampler.Sampler.init(gpu, V);
    defer s.deinit();
    var draft_sampler = try DraftDraw.init(gpu);
    var rng: Rng = .{ .s = 1234 };
    const p_host = try gpa.alloc(f32, (n + 1) * V);
    defer gpa.free(p_host);
    for (p_host) |*v| v.* = 1.5 * rng.normal();
    const target = try gpu.allocFrom(f32, p_host);
    defer gpu.free(target);
    const q_host = try gpa.alloc(f32, n * V);
    defer gpa.free(q_host);
    const q = try gpu.alloc(n * V * 4);
    defer gpu.free(q);
    const processed = try gpa.alloc(f32, (n + 1) * V);
    defer gpa.free(processed);
    const probs = try gpa.alloc(f64, V);
    defer gpa.free(probs);

    const Config = struct { name: []const u8, noise: f32, mix: f32, params: sampler.Params };
    const configs = [_]Config{
        .{ .name = "good draft (q near p), T=1", .noise = 0.3, .mix = 1.0, .params = .{ .temperature = 1.0 } },
        .{ .name = "bad draft (q unrelated), T=1", .noise = 2.0, .mix = 0.0, .params = .{ .temperature = 1.0 } },
        .{ .name = "good draft, T=0.7 top_p=0.9", .noise = 0.3, .mix = 1.0, .params = .{ .temperature = 0.7, .top_p = 0.9 } },
        .{ .name = "bad draft, T=1.5 top_k=20", .noise = 2.0, .mix = 0.0, .params = .{ .temperature = 1.5, .top_k = 20 } },
        .{ .name = "good draft, T=0.8 top_k=8 top_p=0.9", .noise = 0.3, .mix = 1.0, .params = .{ .temperature = 0.8, .top_k = 8, .top_p = 0.9 } },
        .{ .name = "bad draft, T=1.0 top_k=12 min_p=0.02", .noise = 2.0, .mix = 0.0, .params = .{ .temperature = 1.0, .top_k = 12, .min_p = 0.02 } },
    };
    for (configs) |cfg| {
        // The draft rows are stored before temperature, like the drafter's.
        for (q_host, 0..) |*v, i| v.* = cfg.mix * p_host[i] + cfg.noise * rng.normal();
        try gpu.upload(f32, q, q_host);
        var counts: [n + 1][V]u64 = @splat(@splat(0));
        var reached: [n + 1]u64 = @splat(0);
        var accepted_total: u64 = 0;
        var params = cfg.params;
        for (0..trials) |trial| {
            params.seed = 0x5EED0000 + @as(u64, trial) * 0x10001;
            const pos0: u32 = @intCast(17 + trial % 5);
            const draft = try draft_sampler.draw(q, V, n, params.temperature, params.seed, pos0);
            const verdict = try s.verify(target, q, draft, params, pos0, null);
            accepted_total += verdict.accepted;
            for (0..verdict.accepted) |i| {
                counts[i][draft[i]] += 1;
                reached[i] += 1;
            }
            counts[verdict.accepted][verdict.token] += 1;
            reached[verdict.accepted] += 1;
        }
        // The expected distribution comes from the full-vocabulary path.
        try s.process(target, n + 1, params, null, &.{});
        try gpu.sync();
        try gpu.download(f32, processed, s.processed);
        print("    {s}{s}: mean accepted {d:.3} of {d}\n", .{ cfg.name, if (s.usesFastPath(params)) " [candidate path]" else "", @as(f64, @floatFromInt(accepted_total)) / trials, n });
        for (0..n + 1) |i| {
            softmaxInto(probs, processed[i * V ..][0..V]);
            const r = chiSquare(&counts[i], probs, reached[i]);
            // 5 standard deviations above the mean of the chi-square law.
            const limit = r.df + 5.0 * @sqrt(2.0 * r.df);
            var impossible: u64 = 0;
            for (counts[i], probs) |c, pv| {
                if (pv == 0) impossible += c;
            }
            const ok = r.chi2 <= limit and impossible == 0;
            print("      position {d}: {d:>6} samples, chi2 {d:>7.2} (df {d}, limit {d:.1}), total variation {d:.4}  {s}\n", .{
                i, reached[i], r.chi2, r.df, limit, r.tv, if (ok) "ok" else "FAIL",
            });
            if (!ok) failed.* = true;
        }
    }
}

/// `Sampler.sample` through the candidate path follows the processed
/// distribution (computed by the full path).
fn fastSampleDistributionCheck(gpa: Allocator, gpu: *cuda.Gpu, failed: *bool) !void {
    const V = 64;
    const trials = 80000;
    print("sampling through the candidate path: distribution over {d} seeds, vocabulary {d}\n", .{ trials, V });
    var s = try sampler.Sampler.init(gpu, V);
    defer s.deinit();
    var rng: Rng = .{ .s = 99 };
    const host = try gpa.alloc(f32, V);
    defer gpa.free(host);
    for (host) |*v| v.* = 1.2 * rng.normal();
    const logits = try gpu.allocFrom(f32, host);
    defer gpu.free(logits);
    const processed = try gpa.alloc(f32, V);
    defer gpa.free(processed);
    const probs = try gpa.alloc(f64, V);
    defer gpa.free(probs);
    const configs = [_]sampler.Params{
        .{ .temperature = 0.8, .top_k = 20, .top_p = 0.8 },
        .{ .temperature = 1.2, .top_k = 40 },
        .{ .temperature = 1.0, .top_k = 30, .min_p = 0.03, .top_p = 0.95 },
    };
    for (configs) |cfg| {
        var counts: [V]u64 = @splat(0);
        var params = cfg;
        for (0..trials) |trial| {
            params.seed = 0xC0FFEE00 + @as(u64, trial) * 0x9E3779B1;
            counts[(try s.sample(logits, 1, params, @intCast(trial % 7), null))[0]] += 1;
        }
        try s.process(logits, 1, cfg, null, &.{});
        try gpu.sync();
        try gpu.download(f32, processed, s.processed);
        softmaxInto(probs, processed);
        const r = chiSquare(&counts, probs, trials);
        const limit = r.df + 5.0 * @sqrt(2.0 * r.df);
        var impossible: u64 = 0;
        for (counts, probs) |c, pv| {
            if (pv == 0) impossible += c;
        }
        const ok = s.usesFastPath(cfg) and r.chi2 <= limit and impossible == 0;
        print("    T {d} top_k {d} top_p {d} min_p {d}: chi2 {d:.2} (df {d}, limit {d:.1}), total variation {d:.4}  {s}\n", .{
            cfg.temperature, cfg.top_k, cfg.top_p, cfg.min_p, r.chi2, r.df, limit, r.tv, if (ok) "ok" else "FAIL",
        });
        if (!ok) failed.* = true;
    }
}

/// The candidate path against the full path: sampled ids, the statistics of
/// the processed rows, and verification verdicts for random parameters,
/// logit rows (with ties, masked tokens and constant rows), draft qualities,
/// penalties, seeds and positions.
fn fastPathEquivalenceCheck(gpa: Allocator, gpu: *cuda.Gpu, failed: *bool) !void {
    print("candidate path versus full path (identical results expected)\n", .{});
    const vocabs = [_]u32{ 100, 1000, 5000, 9000, 16384, 248320, 524288 };
    const ks = [_]u32{ 1, 1, 2, 5, 8, 20, 20, 20, 33, 50, 64 };
    const temps = [_]f32{ 0.3, 0.7, 0.7, 1.0, 1.5 };
    const top_ps = [_]f32{ 1.0, 1.0, 0.95, 0.8, 0.8, 0.5 };
    const min_ps = [_]f32{ 0.0, 0.0, 0.0, 0.02, 0.2 };
    var draft_sampler = try DraftDraw.init(gpu);
    var rng: Rng = .{ .s = 0xFA57 };
    var total_sample: u64 = 0;
    var total_verify: u64 = 0;
    var bad_sample: u64 = 0;
    var bad_verify: u64 = 0;
    var bad_stats: u64 = 0;
    var accepted_any: u64 = 0;
    var rejected_any: u64 = 0;
    var fallback_rows: u64 = 0;
    var fast_rows: u64 = 0;
    for (vocabs) |V| {
        var s = try sampler.Sampler.init(gpu, V);
        defer s.deinit();
        var hist = try sampler.History.init(gpu, V);
        defer hist.deinit();
        const host = try gpa.alloc(f32, 8 * V);
        defer gpa.free(host);
        const q_host = try gpa.alloc(f32, 7 * V);
        defer gpa.free(q_host);
        const target = try gpu.alloc(8 * V * 4);
        defer gpu.free(target);
        const q = try gpu.alloc(7 * V * 4);
        defer gpu.free(q);
        const iterations: usize = if (V >= 500000) 100 else if (V >= 100000) 240 else 500;
        var v_bad: u64 = 0;
        for (0..iterations) |it| {
            const kind = it % 6;
            for (host) |*x| {
                const g = rng.normal();
                x.* = switch (kind) {
                    0 => 3.0 * g,
                    1 => @round(16.0 * 1.5 * g) / 16.0, // many ties near the top
                    2 => if (rng.uniform() < 0.3) -std.math.inf(f32) else 3.0 * g,
                    3 => 6.0 * g,
                    4 => @round(2.0 * g), // coarse: ties beyond the candidate cap on large vocabularies
                    else => 2.0 * g + 4.0 * @as(f32, if (rng.uniform() < 0.001) 1.0 else 0.0),
                };
            }
            if (it % 61 == 60) @memset(host, 1.25); // constant rows
            try gpu.upload(f32, target, host);

            var p: sampler.Params = .{
                .temperature = temps[rng.next() % temps.len],
                .top_k = ks[rng.next() % ks.len],
                .top_p = top_ps[rng.next() % top_ps.len],
                .min_p = min_ps[rng.next() % min_ps.len],
                .seed = rng.next(),
            };
            if (p.top_k >= V) p.top_k = V - 1;
            const penalized = rng.uniform() < 0.5;
            hist.reset();
            if (penalized) {
                var ids: [40]u32 = undefined;
                for (&ids) |*t| t.* = @intCast(rng.next() % V);
                hist.addPrompt(&ids);
                for (&ids) |*t| t.* = @intCast(rng.next() % V);
                hist.addOutput(ids[0..20]);
                p.presence_penalty = 1.5;
                p.repetition_penalty = if (rng.uniform() < 0.5) 1.0 else 1.2;
                p.frequency_penalty = if (rng.uniform() < 0.3) 0.3 else 0.0;
            }
            const pos0: u32 = @intCast(rng.next() % 100000);

            // sample, 1..4 rows
            const rows: u32 = 1 + @as(u32, @intCast(it % 4));
            s.fast_path = false;
            var want: [8]u32 = undefined;
            @memcpy(want[0..rows], try s.sample(target, rows, p, pos0, &hist));
            const want_stats = s.shared.t_stats;
            s.fast_path = true;
            std.debug.assert(s.usesFastPath(p));
            const got = try s.sample(target, rows, p, pos0, &hist);
            total_sample += rows;
            for (0..rows) |r| {
                if (got[r] != want[r]) bad_sample += 1;
                if (s.shared.cand_n[r] == std.math.maxInt(u32)) fallback_rows += 1 else fast_rows += 1;
                // The softmax normalization of the processed row matches bit for bit.
                if (!std.mem.eql(u32, &@as([4]u32, @bitCast(want_stats[r])), &@as([4]u32, @bitCast(s.shared.t_stats[r])))) bad_stats += 1;
            }

            // verify with a good, a random or the argmax draft
            const n: u32 = @intCast(rng.next() % 8);
            const mode = it % 3;
            for (q_host[0 .. n * V], 0..) |*x, i| x.* = if (mode == 0) host[i] + 0.3 * rng.normal() else 2.0 * rng.normal();
            try gpu.upload(f32, q, q_host[0 .. n * V]);
            var draft: [8]u32 = undefined;
            if (n > 0) {
                if (rng.uniform() < 0.5) {
                    @memcpy(draft[0..n], try draft_sampler.draw(q, V, n, p.temperature, p.seed, pos0));
                } else {
                    for (draft[0..n], 0..) |*t, i| {
                        var best: u32 = 0;
                        for (host[i * V ..][0..V], 0..) |x, id| {
                            if (x > host[i * V + best]) best = @intCast(id);
                        }
                        t.* = if (rng.uniform() < 0.8) best else @intCast(rng.next() % V);
                    }
                }
            }
            s.fast_path = false;
            const vw = try s.verify(target, q, draft[0..n], p, pos0, &hist);
            s.fast_path = true;
            const vg = try s.verify(target, q, draft[0..n], p, pos0, &hist);
            total_verify += 1;
            if (vw.accepted != vg.accepted or vw.token != vg.token) {
                bad_verify += 1;
                v_bad += 1;
                if (v_bad <= 3) print("    mismatch V {d} it {d}: k {d} top_p {d} min_p {d} T {d}: full {d}/{d}, candidate path {d}/{d}\n", .{ V, it, p.top_k, p.top_p, p.min_p, p.temperature, vw.accepted, vw.token, vg.accepted, vg.token });
            }
            if (vw.accepted > 0) accepted_any += 1;
            if (vw.accepted < n) rejected_any += 1;
        }
    }
    print("    {d} sampled rows, {d} verifications ({d} with accepted drafts, {d} with a rejection); {d} rows through the candidate list, {d} through the in-kernel fallback\n", .{ total_sample, total_verify, accepted_any, rejected_any, fast_rows, fallback_rows });
    print("    mismatches: sampled ids {d}, verdicts {d}, row statistics {d}\n", .{ bad_sample, bad_verify, bad_stats });
    if (bad_sample != 0 or bad_verify != 0 or bad_stats != 0) failed.* = true;
}

/// Median time of `sample` (1 row) and `verify` (4 rows) at the Qwen vocabulary
/// with the default request parameters, candidate path versus full path.
fn fastPathTiming(gpa: Allocator, gpu: *cuda.Gpu) !void {
    const V = 248320;
    const reps = 300;
    print("sampler timing, vocabulary {d}, T 0.7 top_p 0.8 top_k 20 presence 1.5 (median of {d}):\n", .{ V, reps });
    var s = try sampler.Sampler.init(gpu, V);
    defer s.deinit();
    var hist = try sampler.History.init(gpu, V);
    defer hist.deinit();
    var rng: Rng = .{ .s = 5 };
    const host = try gpa.alloc(f32, 4 * V);
    defer gpa.free(host);
    for (host) |*x| x.* = 3.0 * rng.normal();
    const target = try gpu.allocFrom(f32, host);
    defer gpu.free(target);
    const q = try gpu.allocFrom(f32, host[0 .. 3 * V]);
    defer gpu.free(q);
    var ids: [200]u32 = undefined;
    for (&ids) |*t| t.* = @intCast(rng.next() % V);
    hist.addPrompt(&ids);
    hist.addOutput(ids[0..50]);
    const p: sampler.Params = .{ .temperature = 0.7, .top_p = 0.8, .top_k = 20, .presence_penalty = 1.5, .seed = 77 };
    var draft: [3]u32 = .{ 5, 6, 7 };
    var times: [reps]u64 = undefined;
    {
        // Floor: the greedy path of the same launches.
        const pg: sampler.Params = .{ .temperature = 0 };
        for (&times, 0..) |*t, i| {
            const a = util.nowNs();
            _ = try s.sample(target, 1, pg, @intCast(i), null);
            t.* = util.nowNs() - a;
        }
        const sample_ns = median(&times);
        for (&times, 0..) |*t, i| {
            const a = util.nowNs();
            _ = try s.verify(target, q, &draft, pg, @intCast(i), null);
            t.* = util.nowNs() - a;
        }
        print("    temperature 0 (reference): sample (1 row) {d:.1} us, verify (4 rows) {d:.1} us\n", .{ @as(f64, @floatFromInt(sample_ns)) / 1e3, @as(f64, @floatFromInt(median(&times))) / 1e3 });
    }
    for ([_]bool{ true, false }) |with_history| {
        var pp = p;
        if (!with_history) pp.presence_penalty = 0;
        for ([_]bool{ false, true }) |fast| {
            s.fast_path = fast;
            const h: ?*const sampler.History = if (with_history) &hist else null;
            for (&times, 0..) |*t, i| {
                const a = util.nowNs();
                _ = try s.sample(target, 1, pp, @intCast(i), h);
                t.* = util.nowNs() - a;
            }
            const sample_ns = median(&times);
            for (&times, 0..) |*t, i| {
                const a = util.nowNs();
                _ = try s.verify(target, q, &draft, pp, @intCast(i), h);
                t.* = util.nowNs() - a;
            }
            const verify_ns = median(&times);
            print("    {s}, {s}: sample (1 row) {d:.1} us, verify (4 rows) {d:.1} us\n", .{
                if (fast) "candidate path" else "full path     ", if (with_history) "presence penalty" else "no penalties   ",
                @as(f64, @floatFromInt(sample_ns)) / 1e3,         @as(f64, @floatFromInt(verify_ns)) / 1e3,
            });
        }
    }
}

/// Draws draft tokens from logit rows with the drafter's noise stream.
const DraftDraw = struct {
    gpu: *cuda.Gpu,
    f: cuda.Function,
    out: [8]u32 align(8) = @splat(0),

    fn init(gpu: *cuda.Gpu) !DraftDraw {
        return .{ .gpu = gpu, .f = try gpu.function("dspark_sample_draft") };
    }

    fn draw(self: *DraftDraw, q: DevicePtr, vocab: u32, n: u32, temperature: f32, seed: u64, pos0: u32) ![]const u32 {
        const out = try self.gpu.alloc(8 * 4);
        defer self.gpu.free(out);
        try self.gpu.launch(self.f, .{ n, 1, 1 }, .{ 1024, 1, 1 }, .{
            q, vocab, temperature, @as(u32, @truncate(seed)), @as(u32, @truncate(seed >> 32)), pos0, out,
        });
        try self.gpu.sync();
        try self.gpu.download(u32, self.out[0..n], out);
        return self.out[0..n];
    }
};

// ---------------------------------------------------------------------------
// Benchmark.

const StageTimer = struct {
    gpu: *cuda.Gpu,
    last: u64 = 0,
    ns: [n_stages]u64 = @splat(0),

    fn call(ctx: *anyopaque, stage: dspark.Stage, index: u32, ptr: DevicePtr, bytes: usize) void {
        _ = index;
        _ = ptr;
        _ = bytes;
        const self: *StageTimer = @ptrCast(@alignCast(ctx));
        const now = util.nowNs();
        self.ns[@backingInt(stage)] += now - self.last;
        self.last = now;
    }
};

fn median(values: []u64) u64 {
    std.mem.sort(u64, values, {}, std.sort.asc(u64));
    return values[values.len / 2];
}

/// Best-of-`reps` time of one synchronized run of `launchFn`.
fn bestNs(gpu: *cuda.Gpu, reps: usize, ctx: anytype, comptime launchFn: fn (@TypeOf(ctx)) anyerror!void) !u64 {
    var best: u64 = std.math.maxInt(u64);
    for (0..reps) |_| {
        const a = util.nowNs();
        try launchFn(ctx);
        try gpu.sync();
        best = @min(best, util.nowNs() - a);
    }
    return best;
}

/// Times the large products on their own next to a plain sequential read of
/// the same amount of memory. Other processes share this GPU, so every
/// figure is the best of several runs and the read reference is taken in the
/// same breath.
fn kernelBench(env: *Env) !void {
    const gpu = env.gpu;
    const d = &env.drafter;
    const out = try gpu.alloc(8 << 20);
    defer gpu.free(out);
    const Read = struct {
        gpu: *cuda.Gpu,
        f: cuda.Function,
        buf: DevicePtr,
        bytes: u64,
        out: DevicePtr,
        fn go(c: @This()) anyerror!void {
            const words_per_block: u64 = 1 << 15;
            const blocks: u32 = @intCast(c.bytes / 8 / words_per_block);
            try c.gpu.launch(c.f, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, .{ c.buf, words_per_block, c.out });
        }
    };
    const Gemm = struct {
        gpu: *cuda.Gpu,
        f: cuda.Function,
        x: DevicePtr,
        w: DevicePtr,
        y: DevicePtr,
        n: u32,
        k: u32,
        fn go(c: @This()) anyerror!void {
            const split: u32 = if (c.n <= 4096) 1 else 0;
            const blocks = if (split != 0) c.n / 16 else (c.n + 63) / 64;
            try c.gpu.launch(c.f, .{ blocks, 1, 1 }, .{ 128, 1, 1 }, .{ c.x, c.w, c.y, c.n, c.k, @as(u32, 8), c.n, split });
        }
    };
    const Vocab = struct {
        gpu: *cuda.Gpu,
        d: *dspark.Drafter,
        fn go(c: @This()) anyerror!void {
            try c.gpu.launch(c.d.k.vocab_step, .{ 200064 / 64, 1, 1 }, .{ 128, 1, 1 }, .{
                c.d.base,    c.d.fold_weight,        c.d.fold_bias, c.d.rnn_latent, c.d.q_logits, c.d.part_key,
                c.d.part_id, @as(u32, dspark.vocab), @as(u32, 1),   @as(u32, 2),    @as(u32, 3),  @as(f32, 0.8),
            });
        }
    };
    print("kernel throughput, best of 15: weight bytes per second, next to a plain sequential read of the same region\n", .{});
    const read_f = try gpu.function("dspark_bench_read");
    const reps = 15;
    const items = [_]struct { name: []const u8, w: DevicePtr, n: u32, k: u32, x: DevicePtr, y: DevicePtr }{
        .{ .name = "output head 200064 x 2304", .w = d.unembed, .n = 200064, .k = D, .x = d.h, .y = d.base },
        .{ .name = "  same, host-shared memory", .w = env.shared_unembed_ptr, .n = 200064, .k = D, .x = d.h, .y = d.base },
        .{ .name = "gate_proj 9216 x 2304", .w = d.layers[0].gate_proj, .n = dspark.intermediate, .k = D, .x = d.h, .y = d.act },
        .{ .name = "down_proj 2304 x 9216", .w = d.layers[0].down_proj, .n = D, .k = dspark.intermediate, .x = d.act, .y = d.h },
        .{ .name = "q_proj 3072 x 2304", .w = d.layers[0].q_proj, .n = 3072, .k = D, .x = d.h, .y = d.qkv },
    };
    for (items) |it| {
        if (it.w == 0) continue;
        const bytes: u64 = @as(u64, it.n) * it.k * 2;
        var t_read: u64 = std.math.maxInt(u64);
        var t_gemm: u64 = std.math.maxInt(u64);
        for (0..3) |_| {
            t_read = @min(t_read, try bestNs(gpu, reps / 3, Read{ .gpu = gpu, .f = read_f, .buf = it.w, .bytes = bytes, .out = out }, Read.go));
            t_gemm = @min(t_gemm, try bestNs(gpu, reps / 3, Gemm{ .gpu = gpu, .f = d.k.gemm8, .x = it.x, .w = it.w, .y = it.y, .n = it.n, .k = it.k }, Gemm.go));
        }
        const gb = @as(f64, @floatFromInt(bytes)) / 1e9;
        print("  {s:<28} {d:>8.3} ms  {d:>6.1} GB/s   (read {d:>8.3} ms  {d:>6.1} GB/s)\n", .{
            it.name, secs(t_gemm) * 1e3, gb / secs(t_gemm), secs(t_read) * 1e3, gb / secs(t_read),
        });
    }
    {
        const bytes: u64 = 200064 * dspark.markov_rank * 2;
        var t_read: u64 = std.math.maxInt(u64);
        var t_k: u64 = std.math.maxInt(u64);
        for (0..3) |_| {
            t_read = @min(t_read, try bestNs(gpu, reps / 3, Read{ .gpu = gpu, .f = read_f, .buf = d.fold_weight, .bytes = bytes, .out = out }, Read.go));
            t_k = @min(t_k, try bestNs(gpu, reps / 3, Vocab{ .gpu = gpu, .d = d }, Vocab.go));
        }
        const gb = @as(f64, @floatFromInt(bytes)) / 1e9;
        print("  {s:<28} {d:>8.3} ms  {d:>6.1} GB/s   (read {d:>8.3} ms  {d:>6.1} GB/s)\n", .{
            "vocabulary step (fold + draw)", secs(t_k) * 1e3, gb / secs(t_k), secs(t_read) * 1e3, gb / secs(t_read),
        });
    }
}

fn bench(env: *Env) !void {
    const gpu = env.gpu;
    const d = &env.drafter;
    const anchor: u32 = 4242;
    try env.useAnchor(anchor);
    try kernelBench(env);
    var tb = try TapBuffer.init(gpu, 2048);
    defer tb.deinit();
    print("draft cycle benchmark (anchor {d}, synthetic context committed through the drafter)\n", .{anchor});
    for ([_]u32{ 1024, 32768 }) |context| {
        var state = try dspark.DraftState.init(gpu, context + 64);
        defer state.deinit();
        d.tier = .fast;
        const t0 = util.nowNs();
        try commitSynthetic(d, &state, &tb, context, 5);
        const dt = secs(util.nowNs() - t0);
        print("context {d}: state {d:.1} MiB; committed in {d:.3} s including feature synthesis\n", .{
            context, @as(f64, @floatFromInt(state.bytes())) / (1 << 20), dt,
        });
        // Commit of one verification cycle's rows (8 positions), repeated in place.
        {
            makeTaps(tb.slices(), state.len, 8, 5);
            var times: [21]u64 = undefined;
            for (&times) |*t| {
                const a = util.nowNs();
                try d.commit(&state, tb.ptrs(0), 8);
                t.* = util.nowNs() - a;
                state.truncate(context);
            }
            print("  commit of 8 positions: median {d:.3} ms\n", .{secs(median(&times)) * 1e3});
        }
        for ([_]dspark.Tier{ .fast, .plain }) |tier| {
            d.tier = tier;
            for ([_]u32{ 1, 3, 7 }) |n| {
                const sampling: dspark.DraftSampling = .{ .temperature = 0.8, .seed = 7 };
                const warm: usize = if (tier == .fast) 5 else 1;
                for (0..warm) |_| _ = try d.draft(&state, anchor, n, sampling);
                var times: [31]u64 = undefined;
                const runs: usize = if (tier == .fast) times.len else 5;
                for (times[0..runs]) |*t| {
                    const a = util.nowNs();
                    _ = try d.draft(&state, anchor, n, sampling);
                    t.* = util.nowNs() - a;
                }
                const med = median(times[0..runs]);
                print("  {s} tier, n = {d}: median {d:.3} ms, best {d:.3} ms per draft cycle ({d} runs)\n", .{ @tagName(tier), n, secs(med) * 1e3, secs(times[0]) * 1e3, runs });
            }
        }
        // Verification of the 7 drafts against 8 target rows of the full
        // vocabulary (here: the draft rows themselves), and a plain sample.
        {
            d.tier = .fast;
            const drafted = try env.gpa.dupe(u32, try d.draft(&state, anchor, 7, .{ .temperature = 0.8, .seed = 7 }));
            var smp = try sampler.Sampler.init(gpu, dspark.vocab);
            defer smp.deinit();
            const row_size: usize = dspark.vocab * 4;
            const target = try gpu.alloc(8 * row_size);
            defer gpu.free(target);
            try gpu.copy(target, d.q_logits, 7 * row_size);
            try gpu.copy(target + 7 * row_size, d.q_logits, row_size);
            const configs = [_]sampler.Params{
                .{ .temperature = 0.0 },
                .{ .temperature = 0.8, .seed = 7 },
                .{ .temperature = 0.8, .top_p = 0.95, .top_k = 64, .min_p = 0.01, .repetition_penalty = 1.1, .seed = 7 },
            };
            for (configs) |p| {
                var times: [21]u64 = undefined;
                var accepted: u32 = 0;
                for (&times) |*t| {
                    const a = util.nowNs();
                    accepted = (try smp.verify(target, d.q_logits, drafted, p, context, null)).accepted;
                    t.* = util.nowNs() - a;
                }
                var sample_times: [21]u64 = undefined;
                for (&sample_times) |*t| {
                    const a = util.nowNs();
                    _ = try smp.sample(target, 1, p, context, null);
                    t.* = util.nowNs() - a;
                }
                const med = median(&times);
                const sample_med = median(&sample_times);
                print("  verify 7 drafts (T {d}, top_p {d}, top_k {d}): median {d:.3} ms, best {d:.3} ms, accepted {d}; sample one row: median {d:.3} ms, best {d:.3} ms\n", .{
                    p.temperature, p.top_p, p.top_k, secs(med) * 1e3, secs(times[0]) * 1e3, accepted, secs(sample_med) * 1e3, secs(sample_times[0]) * 1e3,
                });
            }
        }
        // Where the time goes (fast tier, n = 7): each stage synchronized.
        d.tier = .fast;
        var timer: StageTimer = .{ .gpu = gpu };
        d.trace = .{ .ctx = &timer, .func = StageTimer.call };
        const reps = 20;
        var total: u64 = 0;
        for (0..reps) |_| {
            timer.last = util.nowNs();
            const a = timer.last;
            _ = try d.draft(&state, anchor, 7, .{ .temperature = 0.8, .seed = 7 });
            total += util.nowNs() - a;
        }
        d.trace = null;
        print("  fast tier, n = 7, synchronized after every stage: {d:.3} ms per cycle\n", .{secs(total) * 1e3 / reps});
        var traced: u64 = 0;
        inline for (@typeInfo(dspark.Stage).@"enum".field_names, 0..) |name, si| {
            if (timer.ns[si] != 0) print("    up to {s:<12} {d:>8.3} ms\n", .{ name, secs(timer.ns[si]) * 1e3 / reps });
            traced += timer.ns[si];
        }
        print("    vocabulary steps after the last trace point {d:>8.3} ms\n", .{secs(total - traced) * 1e3 / reps});
    }
}
