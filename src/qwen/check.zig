//! `qwen-check` command: runs recorded prompts through the Qwen3.5 model and
//! compares every next-token distribution with a recorded reference (vLLM via
//! tools/golden_model.py, or transformers via tools/qwen_reference.py).
//!
//! Prompt rows run in prefill chunks; the recorded continuation is fed back in
//! verification-sized forwards of `--decode-batch` rows. With `--rollback`
//! every such forward first runs with extra rows of garbage tokens that are
//! then rejected, which checks that a rollback leaves no trace.
const std = @import("std");
const cuda = @import("../cuda.zig");
const util = @import("../util.zig");
const check = @import("../check_cmd.zig");
const qwen = @import("model.zig");
const loader = @import("loader.zig");
const Allocator = std.mem.Allocator;

const print = std.debug.print;

pub fn run(gpa: Allocator, gpu: *cuda.Gpu, args: []const [:0]const u8) !void {
    if (args.len < 2) {
        print("qwen-check <model_dir> <golden.json>... [--chunk n] [--decode-batch n] [--rollback] [--dump dir]\n", .{});
        return error.Usage;
    }
    var chunk: u32 = 512;
    var decode_batch: u32 = 1;
    var rollback = false;
    var fp8 = false;
    var gdn_tiled = false;
    var act_int8 = true;
    var dump_dir: ?[]const u8 = null;
    var out_dir: ?[]const u8 = null;
    var cases: std.ArrayList([:0]const u8) = .empty;
    defer cases.deinit(gpa);
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--chunk") and i + 1 < args.len) {
            i += 1;
            chunk = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--decode-batch") and i + 1 < args.len) {
            i += 1;
            decode_batch = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--dump") and i + 1 < args.len) {
            i += 1;
            dump_dir = args[i];
        } else if (std.mem.eql(u8, a, "--out") and i + 1 < args.len) {
            i += 1;
            out_dir = args[i];
        } else if (std.mem.eql(u8, a, "--gdn-tiled")) {
            gdn_tiled = true;
        } else if (std.mem.eql(u8, a, "--f32-act")) {
            act_int8 = false;
        } else if (std.mem.eql(u8, a, "--fp8")) {
            fp8 = true;
        } else if (std.mem.eql(u8, a, "--rollback")) {
            rollback = true;
        } else try cases.append(gpa, a);
    }
    if (decode_batch > qwen.max_verify) return error.Usage;

    const t0 = util.nowNs();
    var loaded = try loader.Loaded.load(gpa, gpu, args[0], 16);
    defer loaded.deinit();
    print("weights: {d:.2} GiB in {d:.1} s\n", .{ @as(f64, @floatFromInt(loaded.bytes())) / (1 << 30), @as(f64, @floatFromInt(util.nowNs() - t0)) * 1e-9 });
    const cfg = loaded.cfg;
    var model = try loaded.model(gpa, gpu, @max(chunk, qwen.max_verify), fp8);
    defer model.deinit();
    model.dump_dir = dump_dir;
    if (cfg.ternary) model.linear.pq2_q8 = act_int8;
    model.gdn_tiled = gdn_tiled;

    const logit_rows = 16;
    const logits_dev = try gpu.alloc(logit_rows * @as(usize, cfg.vocab) * 4);
    defer gpu.free(logits_dev);
    const logits_host = try gpa.alloc(f32, logit_rows * @as(usize, cfg.vocab));
    defer gpa.free(logits_host);

    var total: check.Stats = .{};
    for (cases.items) |path| {
        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const text = try util.readFile(arena, path);
        const root = (try std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{})).object;
        const prompt = try check.parseIds(arena, root.get("prompt_ids").?);
        const gen = try check.parseIds(arena, root.get("gen_ids").?);
        var prompt_top = try check.parseRows(arena, root.get("prompt_top").?);
        if (prompt_top.len == 0 and prompt.len > 1) {
            // References without prompt rows (llama.cpp): rows that compare nothing.
            prompt_top = try arena.alloc(check.RefRow, prompt.len - 1);
            for (prompt_top) |*r| r.* = .{ .ids = &.{}, .logprobs = &.{} };
        }
        const gen_top = try check.parseRows(arena, root.get("gen_top").?);
        const all = try arena.alloc(u32, prompt.len + gen.len);
        @memcpy(all[0..prompt.len], prompt);
        @memcpy(all[prompt.len..], gen);
        const Refs = struct {
            p: []check.RefRow,
            g: []check.RefRow,
            fn row(r: @This(), n: usize) ?check.RefRow {
                if (n < r.p.len) return r.p[n];
                return if (n - r.p.len < r.g.len) r.g[n - r.p.len] else null;
            }
        };
        const refs: Refs = .{ .p = prompt_top, .g = gen_top };

        var seq = try qwen.Sequence.init(gpu, cfg, @intCast(all.len + 16));
        defer seq.deinit();
        print("{s}: prompt {d}, generated {d}\n", .{ path, prompt.len, gen.len });
        var rows_out: std.ArrayList(u8) = .empty;
        recorder = if (out_dir != null) .{ .arena = arena, .buf = &rows_out } else null;
        var prefill: check.Stats = .{};
        var decode: check.Stats = .{};
        const tp = util.nowNs();
        var done: usize = 0;
        while (done < prompt.len) {
            const n: u32 = @intCast(@min(chunk, prompt.len - done));
            try model.forward(&seq, all[done..][0..n], false);
            try model.accept(&seq, n);
            try compareRows(gpu, &model, logits_dev, logits_host, logit_rows, done, n, refs, &prefill);
            done += n;
        }
        try gpu.sync();
        const td = util.nowNs();
        var junk: [qwen.max_verify]u32 = undefined;
        while (done + 1 < all.len) {
            const n: u32 = @intCast(@min(decode_batch, all.len - 1 - done));
            if (rollback and n < qwen.max_verify) {
                // Run the real rows followed by rows that get rejected.
                @memcpy(junk[0..n], all[done..][0..n]);
                for (junk[n..]) |*j| j.* = 12345;
                try model.forward(&seq, &junk, true);
                try model.accept(&seq, n);
                try compareRows(gpu, &model, logits_dev, logits_host, logit_rows, done, n, refs, &decode);
            } else {
                try model.forward(&seq, all[done..][0..n], n > 1);
                try model.accept(&seq, n);
                try compareRows(gpu, &model, logits_dev, logits_host, logit_rows, done, n, refs, &decode);
            }
            done += n;
        }
        try gpu.sync();
        const te = util.nowNs();
        prefill.report("prefill");
        decode.report("decode");
        print("  time: prefill {d:.2} s, decode {d:.2} s ({d} forwards incl. logit downloads)\n", .{
            @as(f64, @floatFromInt(td - tp)) * 1e-9, @as(f64, @floatFromInt(te - td)) * 1e-9, (all.len - prompt.len + decode_batch - 1) / decode_batch,
        });
        total.add(prefill);
        total.add(decode);
        if (out_dir) |dir| {
            // Our own top-20 per row, in the golden format (all rows as prompt_top).
            var file_buf: [1024]u8 = undefined;
            const base = std.fs.path.basename(path);
            const out_path = try std.fmt.bufPrint(&file_buf, "{s}/{s}\x00", .{ dir, base });
            var doc: std.ArrayList(u8) = .empty;
            try doc.appendSlice(arena, "{\"prompt_ids\":");
            try appendIds(arena, &doc, prompt);
            try doc.appendSlice(arena, ",\"gen_ids\":");
            try appendIds(arena, &doc, gen);
            try doc.appendSlice(arena, ",\"rows\":[");
            try doc.appendSlice(arena, rows_out.items);
            try doc.appendSlice(arena, "]}");
            try util.writeFile(out_path[0 .. out_path.len - 1 :0], doc.items);
        }
        recorder = null;
    }
    total.report("total");
}

/// Compares the first `n` rows of the last forward's output with the
/// reference rows first_row.. (only rows of the last forward that were kept).
fn compareRows(gpu: *cuda.Gpu, model: *qwen.Model, logits_dev: cuda.DevicePtr, logits_host: []f32, logit_rows: u32, first_row: usize, n: u32, refs: anytype, stats: *check.Stats) !void {
    var r: u32 = 0;
    const vocab = model.cfg.vocab;
    while (r < n) {
        const m = @min(logit_rows, n - r);
        try model.logits(model.out.hidden + @as(u64, r) * model.cfg.rowBytes(), m, logits_dev);
        try gpu.download(f32, logits_host[0 .. @as(usize, m) * vocab], logits_dev);
        for (0..m) |k| {
            const ref = refs.row(first_row + r + k) orelse continue;
            const row = logits_host[k * vocab ..][0..vocab];
            check.compareRow(row, ref, stats);
            if (recorder) |*rec| try rec.add(row);
        }
        r += m;
    }
}

const Recorder = struct {
    arena: Allocator,
    buf: *std.ArrayList(u8),

    /// Appends {"id": logprob, ...} of the 20 most likely tokens of a row.
    fn add(self: *Recorder, row: []const f32) !void {
        var max: f32 = -std.math.inf(f32);
        for (row) |v| max = @max(max, v);
        var sum: f64 = 0;
        for (row) |v| sum += @exp(@as(f64, v - max));
        const lse = @as(f64, max) + @log(sum);
        var ids: [20]u32 = undefined;
        var n: usize = 0;
        while (n < 20) : (n += 1) {
            var best: u32 = 0;
            var best_v: f32 = -std.math.inf(f32);
            for (row, 0..) |v, id| {
                if (v <= best_v) continue;
                if (std.mem.indexOfScalar(u32, ids[0..n], @intCast(id)) != null) continue;
                best_v = v;
                best = @intCast(id);
            }
            ids[n] = best;
        }
        if (self.buf.items.len != 0) try self.buf.append(self.arena, ',');
        try self.buf.append(self.arena, '{');
        for (ids, 0..) |id, k| {
            if (k != 0) try self.buf.append(self.arena, ',');
            const lp = @as(f64, row[id]) - lse;
            const txt = try std.fmt.allocPrint(self.arena, "\"{d}\":{d}", .{ id, lp });
            try self.buf.appendSlice(self.arena, txt);
        }
        try self.buf.append(self.arena, '}');
    }
};

var recorder: ?Recorder = null;

fn appendIds(arena: Allocator, doc: *std.ArrayList(u8), ids: []const u32) !void {
    try doc.append(arena, '[');
    for (ids, 0..) |id, k| {
        if (k != 0) try doc.append(arena, ',');
        try doc.appendSlice(arena, try std.fmt.allocPrint(arena, "{d}", .{id}));
    }
    try doc.append(arena, ']');
}
