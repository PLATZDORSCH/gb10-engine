//! `qwen-gen` command: runs recorded prompts through the Qwen engine without
//! the HTTP server and reports speed and drafting statistics. With
//! temperature 0 it also checks that the output does not depend on the
//! draft length (drafting must not change greedy results).
//!
//!   qwen-gen <model_dir> <golden.json>... [--max-tokens n] [--draft n,n,...]
//!            [--temperature t] [--fixed-draft] [--no-graphs] [--f32-act]
const std = @import("std");
const Io = std.Io;
const api = @import("../engine_api.zig");
const util = @import("../util.zig");
const check = @import("../check_cmd.zig");
const engine_mod = @import("engine.zig");

const print = std.debug.print;

pub fn run(gpa: std.mem.Allocator, io: Io, cubin: []const u8, args: []const [:0]const u8) !void {
    if (args.len < 2) return error.Usage;
    var max_tokens: u32 = 256;
    var temperature: f32 = 0;
    var fixed = false;
    var fp8 = false;
    var graphs_on = true;
    var act_int8 = true;
    var chunk: u32 = 1024;
    var drafts: std.ArrayList(u32) = .empty;
    defer drafts.deinit(gpa);
    var cases: std.ArrayList([:0]const u8) = .empty;
    defer cases.deinit(gpa);
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--max-tokens") and i + 1 < args.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--temperature") and i + 1 < args.len) {
            i += 1;
            temperature = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--draft") and i + 1 < args.len) {
            i += 1;
            var it = std.mem.tokenizeScalar(u8, args[i], ',');
            while (it.next()) |w| try drafts.append(gpa, try std.fmt.parseInt(u32, w, 10));
        } else if (std.mem.eql(u8, a, "--chunk") and i + 1 < args.len) {
            i += 1;
            chunk = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--fp8")) {
            fp8 = true;
        } else if (std.mem.eql(u8, a, "--fixed-draft")) {
            fixed = true;
        } else if (std.mem.eql(u8, a, "--no-graphs")) {
            graphs_on = false;
        } else if (std.mem.eql(u8, a, "--f32-act")) {
            act_int8 = false;
        } else try cases.append(gpa, a);
    }
    if (drafts.items.len == 0) try drafts.append(gpa, 3);
    const max_draft = std.mem.max(u32, drafts.items);

    const eng = try engine_mod.Engine.create(gpa, io, .{
        .model_dir = args[0],
        .cubin = cubin,
        .draft_tokens = max_draft,
        .adaptive_draft = !fixed,
        .weights_fp8 = fp8,
        .prefill_chunk = chunk,
        .cuda_graphs = graphs_on,
        .activations_int8 = act_int8,
    });
    defer eng.destroy();

    for (cases.items) |path| {
        var arena_state: std.heap.ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const text = try util.readFile(arena, path);
        const root = (try std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{})).object;
        const prompt = try check.parseIds(arena, root.get("prompt_ids").?);
        const ref_gen = try check.parseIds(arena, root.get("gen_ids").?);
        var first: ?[]u32 = null;
        for (drafts.items) |d| {
            eng.options.draft_tokens = d;
            const req: api.Request = .{
                .prompt = prompt,
                .max_tokens = max_tokens,
                .sampling = .{ .temperature = temperature, .top_p = 1, .top_k = 0, .seed = 7 },
                .stop_token_ids = &.{ 248046, 248044 },
            };
            var stream = api.Stream.init(gpa, io);
            defer stream.deinit();
            const t0 = util.nowNs();
            try eng.engine().vtable.submit(eng.engine().ptr, &req, &stream);
            var out: std.ArrayList(u32) = .empty;
            var t_first: u64 = 0;
            var top: [api.max_top_logprobs]api.TokenLogprob = undefined;
            while (true) {
                const item = stream.next(1000, &top) orelse continue;
                switch (item) {
                    .token => |tok| {
                        if (out.items.len == 0) t_first = util.nowNs();
                        try out.append(arena, tok.id);
                    },
                    .finished => |f| {
                        const t1 = util.nowNs();
                        const gen_s = @as(f64, @floatFromInt(t1 - t_first)) * 1e-9;
                        var same_ref: usize = 0;
                        while (same_ref < @min(out.items.len, ref_gen.len) and out.items[same_ref] == ref_gen[same_ref]) same_ref += 1;
                        var same_first: usize = out.items.len;
                        if (first) |f0| {
                            same_first = 0;
                            while (same_first < @min(out.items.len, f0.len) and out.items[same_first] == f0[same_first]) same_first += 1;
                        } else first = out.items;
                        print("{s} draft {d}: {d} tokens ({s}), first token {d:.3} s, {d:.1} tok/s after it; agrees with vLLM greedy for {d}/{d}, with the first run for {d}/{d}\n", .{
                            std.fs.path.basename(path), d,                       out.items.len, @tagName(f.reason),
                            @as(f64, @floatFromInt(t_first - t0)) * 1e-9,         @as(f64, @floatFromInt(out.items.len - 1)) / @max(gen_s, 1e-9),
                            same_ref,                                              ref_gen.len,
                            same_first,                                            out.items.len,
                        });
                        break;
                    },
                }
            }
        }
    }
}
