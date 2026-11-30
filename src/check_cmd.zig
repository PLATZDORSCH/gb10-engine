//! `check` command: end-to-end comparison of the target model with outputs
//! recorded from the reference deployment (tools/golden_model.py).
//!
//! Every prompt position is teacher-forced, so each row's next-token
//! distribution can be compared with the reference's top-20 log-probabilities:
//! the prompt rows exercise the prefill path, the generated rows the
//! single-token decode path with cached state.
const std = @import("std");
const cuda = @import("cuda.zig");
const util = @import("util.zig");
const safetensors = @import("safetensors.zig");
const Weights = @import("model/weights.zig").Weights;
const model_mod = @import("model/model.zig");
const Allocator = std.mem.Allocator;

const print = std.debug.print;

pub const usage =
    \\  check <model_dir> <golden.json>... [--chunk <n>] [--decode-batch <n>] [--verbose <rows>] [--plain-head]
    \\             compare next-token distributions with the recorded reference
    \\
;

pub const Stats = struct {
    rows: usize = 0,
    top1_match: usize = 0,
    /// Rows where the reference's best token leads its runner-up by > 0.1 nats.
    clear_rows: usize = 0,
    clear_top1_match: usize = 0,
    max_dev: f64 = 0,
    sum_dev: f64 = 0,
    n_dev: usize = 0,

    pub fn add(s: *Stats, o: Stats) void {
        s.rows += o.rows;
        s.top1_match += o.top1_match;
        s.clear_rows += o.clear_rows;
        s.clear_top1_match += o.clear_top1_match;
        s.max_dev = @max(s.max_dev, o.max_dev);
        s.sum_dev += o.sum_dev;
        s.n_dev += o.n_dev;
    }

    pub fn report(s: Stats, label: []const u8) void {
        print("  {s:<8} {d:>5} rows: top-1 {d}/{d}, clear-margin top-1 {d}/{d}, logprob deviation mean {d:.4} max {d:.4}\n", .{
            label,       s.rows,
            s.top1_match, s.rows,
            s.clear_top1_match, s.clear_rows,
            if (s.n_dev == 0) 0 else s.sum_dev / @as(f64, @floatFromInt(s.n_dev)),
            s.max_dev,
        });
    }
};

/// Reference distribution of one row: token ids with their log-probabilities.
pub const RefRow = struct { ids: []u32, logprobs: []f64 };

pub fn parseRows(arena: Allocator, v: std.json.Value) ![]RefRow {
    const out = try arena.alloc(RefRow, v.array.items.len);
    for (v.array.items, out) |row, *dst| {
        const n = row.object.count();
        dst.* = .{ .ids = try arena.alloc(u32, n), .logprobs = try arena.alloc(f64, n) };
        var it = row.object.iterator();
        var i: usize = 0;
        while (it.next()) |e| : (i += 1) {
            dst.ids[i] = try std.fmt.parseInt(u32, e.key_ptr.*, 10);
            dst.logprobs[i] = switch (e.value_ptr.*) {
                .float => |f| f,
                .integer => |n_int| @floatFromInt(n_int),
                else => return error.BadGolden,
            };
        }
    }
    return out;
}

pub fn parseIds(arena: Allocator, v: std.json.Value) ![]u32 {
    const out = try arena.alloc(u32, v.array.items.len);
    for (v.array.items, out) |item, *dst| dst.* = @intCast(item.integer);
    return out;
}

/// Compares one row of fp32 logits with the reference row.
var verbose_rows: usize = 0;

pub fn compareRow(logits: []const f32, ref: RefRow, stats: *Stats) void {
    // Rows without a recorded reference distribution are not compared.
    if (ref.ids.len == 0) return;
    var max: f32 = -std.math.inf(f32);
    var arg: u32 = 0;
    for (logits, 0..) |l, i| if (l > max) {
        max = l;
        arg = @intCast(i);
    };
    var sum: f64 = 0;
    for (logits) |l| sum += @exp(@as(f64, l - max));
    const lse = @as(f64, max) + @log(sum);

    var best: usize = 0;
    var second: f64 = -std.math.inf(f64);
    for (ref.logprobs, 0..) |lp, i| if (lp > ref.logprobs[best]) {
        best = i;
    };
    for (ref.logprobs, 0..) |lp, i| if (i != best) {
        second = @max(second, lp);
    };
    if (stats.rows < verbose_rows) {
        print("    row {d}: ours argmax {d} ({d:.3});", .{ stats.rows, arg, @as(f64, max) - lse });
        // Reference entries in descending order, with our log-probability beside each.
        var shown: usize = 0;
        var last: f64 = std.math.inf(f64);
        while (shown < 6) : (shown += 1) {
            var pick: ?usize = null;
            for (ref.logprobs, 0..) |lp, i| {
                if (lp < last and (pick == null or lp > ref.logprobs[pick.?])) pick = i;
            }
            const i = pick orelse break;
            last = ref.logprobs[i];
            print(" {d}: ref {d:.3} ours {d:.3};", .{ ref.ids[i], ref.logprobs[i], @as(f64, logits[ref.ids[i]]) - lse });
        }
        print("\n", .{});
    }
    stats.rows += 1;
    const match = arg == ref.ids[best];
    if (match) stats.top1_match += 1;
    if (ref.logprobs[best] - second > 0.1) {
        stats.clear_rows += 1;
        if (match) stats.clear_top1_match += 1;
    }
    for (ref.ids, ref.logprobs) |id, lp| {
        // Far-tail entries carry little information and large relative noise.
        if (lp < -12 or id >= logits.len) continue;
        const dev = @abs(@as(f64, logits[id]) - lse - lp);
        stats.max_dev = @max(stats.max_dev, dev);
        stats.sum_dev += dev;
        stats.n_dev += 1;
    }
}

pub fn run(gpa: Allocator, gpu: *cuda.Gpu, args: []const [:0]const u8) !void {
    if (args.len < 2) {
        print("{s}", .{usage});
        return error.Usage;
    }
    var chunk: u32 = 512;
    var decode_batch: u32 = 1;
    var plain_head = false;
    var profile = false;
    var dump_dir: ?[]const u8 = null;
    var force_dir: ?[]const u8 = null;
    var cases: std.ArrayList([:0]const u8) = .empty;
    defer cases.deinit(gpa);
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--chunk") and i + 1 < args.len) {
            i += 1;
            chunk = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--decode-batch") and i + 1 < args.len) {
            i += 1;
            decode_batch = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--verbose") and i + 1 < args.len) {
            i += 1;
            verbose_rows = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--dump") and i + 1 < args.len) {
            i += 1;
            dump_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--force") and i + 1 < args.len) {
            i += 1;
            force_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--profile")) {
            profile = true;
        } else if (std.mem.eql(u8, args[i], "--plain-head")) {
            plain_head = true;
        } else try cases.append(gpa, args[i]);
    }

    if (std.c.getenv("INK_PDL") != null) {
        gpu.stream = try gpu.createStream();
        gpu.pdl = true;
    }
    var path_buf: [1024]u8 = undefined;
    const ckpt = try std.fmt.bufPrint(&path_buf, "{s}/model-00001-of-00001.safetensors\x00", .{args[0]});
    var file = try safetensors.File.open(gpa, ckpt[0 .. ckpt.len - 1 :0]);
    defer file.close();
    const t_load = util.nowNs();
    var weights = try Weights.loadPrefix(gpa, gpu, &file, "model.llm.", 16);
    defer weights.deinit();
    try weights.copyToDevice(4 << 30);
    print("weights: {d:.2} GiB in {d:.1} s\n", .{
        @as(f64, @floatFromInt(weights.bytesLoaded())) / (1 << 30),
        @as(f64, @floatFromInt(util.nowNs() - t_load)) * 1e-9,
    });
    var model = try model_mod.Model.init(gpa, gpu, &weights, @max(chunk, decode_batch));
    defer model.deinit();
    if (std.c.getenv("INK_PTRS") != null) {
        for (weights.regions, weights.device) |r, dv| print("region host 0x{x} len {d} MiB device 0x{x}\n", .{ @intFromPtr(r.mem.ptr), r.mem.len >> 20, dv });
        print("unembed 0x{x} embed 0x{x} wq0 0x{x} wo23 0x{x}\n", .{ model.unembed, model.embed, (try weights.get("model.llm.layers.0.attn.wq_du.weight")).ptr, (try weights.get("model.llm.layers.23.attn.wo_ud.weight")).ptr });
        return;
    }
    model.plain_head = plain_head;
    model.dump_dir = dump_dir;
    model.force_dir = force_dir;

    const logit_rows = 32;
    const logits_dev = try gpu.alloc(logit_rows * model_mod.vocab * 4);
    defer gpu.free(logits_dev);
    const logits_host = try gpa.alloc(f32, logit_rows * model_mod.vocab);
    defer gpa.free(logits_host);

    var total: Stats = .{};
    for (cases.items) |case_path| {
        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const text = try util.readFile(arena, case_path);
        const root = (try std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{})).object;
        const prompt = try parseIds(arena, root.get("prompt_ids").?);
        const gen = try parseIds(arena, root.get("gen_ids").?);
        const prompt_top = try parseRows(arena, root.get("prompt_top").?);
        const gen_top = try parseRows(arena, root.get("gen_top").?);

        var seq = try model_mod.Sequence.init(gpu, @intCast(prompt.len + gen.len + 16));
        defer seq.deinit();
        print("{s}: prompt {d}, generated {d}\n", .{ case_path, prompt.len, gen.len });

        // Reference row r (0-based position of the input token) -> distribution.
        const Ctx = struct {
            prompt_top: []RefRow,
            gen_top: []RefRow,
            fn row(c: @This(), r: usize) ?RefRow {
                if (r < c.prompt_top.len) return c.prompt_top[r];
                const g = r - c.prompt_top.len;
                return if (g < c.gen_top.len) c.gen_top[g] else null;
            }
        };
        const refs: Ctx = .{ .prompt_top = prompt_top, .gen_top = gen_top };

        var prefill: Stats = .{};
        var decode: Stats = .{};
        var prof_prefill: model_mod.Profile = .{};
        var prof_decode: model_mod.Profile = .{};
        var n_prefill: u64 = 0;
        var n_decode: u64 = 0;
        if (profile) model.profile = &prof_prefill;
        var done: usize = 0;
        const t0 = util.nowNs();
        while (done < prompt.len) {
            const n: u32 = @intCast(@min(chunk, prompt.len - done));
            try model.forward(&seq, prompt[done..][0..n]);
            n_prefill += 1;
            try compareRows(gpu, &model, logits_dev, logits_host, logit_rows, done, n, refs, &prefill);
            done += n;
        }
        try gpu.sync();
        const t1 = util.nowNs();
        if (profile) model.profile = &prof_decode;
        // Decode: feed the reference's own continuation, `decode_batch` tokens per forward.
        var g: usize = 0;
        while (g + 1 < gen.len) {
            const n: u32 = @intCast(@min(decode_batch, gen.len - 1 - g));
            try model.forward(&seq, gen[g..][0..n]);
            n_decode += 1;
            try compareRows(gpu, &model, logits_dev, logits_host, logit_rows, prompt.len + g, n, refs, &decode);
            g += n;
        }
        try gpu.sync();
        const t2 = util.nowNs();
        if (profile) {
            model.profile = null;
            prof_prefill.report(n_prefill);
            prof_decode.report(n_decode);
        }
        prefill.report("prefill");
        decode.report("decode");
        print("  time: prefill {d:.2} s, decode {d:.2} s (includes logit downloads)\n", .{
            @as(f64, @floatFromInt(t1 - t0)) * 1e-9, @as(f64, @floatFromInt(t2 - t1)) * 1e-9,
        });
        total.add(prefill);
        total.add(decode);
    }
    total.report("total");
    if (total.clear_top1_match != total.clear_rows) return error.ReferenceMismatch;
}

fn compareRows(
    gpu: *cuda.Gpu,
    model: *model_mod.Model,
    logits_dev: cuda.DevicePtr,
    logits_host: []f32,
    logit_rows: u32,
    first_row: usize,
    n: u32,
    refs: anytype,
    stats: *Stats,
) !void {
    var r: u32 = 0;
    while (r < n) {
        const m = @min(logit_rows, n - r);
        try model.logits(model.out.hidden + @as(u64, r) * model_mod.d_model * 2, m, logits_dev);
        try gpu.download(f32, logits_host[0 .. @as(usize, m) * model_mod.vocab], logits_dev);
        for (0..m) |k| {
            const ref = refs.row(first_row + r + k) orelse continue;
            compareRow(logits_host[k * model_mod.vocab ..][0..model_mod.vocab], ref, stats);
        }
        r += m;
    }
}
