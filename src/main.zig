const std = @import("std");
const cuda = @import("cuda.zig");
const probe = @import("probe.zig");
const frontend_cli = @import("frontend_cli.zig");
const weights_cmd = @import("weights_cmd.zig");
const gguf_cmd = @import("gguf_cmd.zig");
const bonsai_test = @import("qwen/bonsai_test.zig");
const trunk_test = @import("trunk_test.zig");
const check_cmd = @import("check_cmd.zig");
const qwen_check = @import("qwen/check.zig");
const qwen_gen = @import("qwen/gen_cmd.zig");
const lin_test = @import("lin_test.zig");
const attn_test = @import("attn_test.zig");
const moe_test = @import("moe_test.zig");
const dspark_test = @import("dspark_test.zig");

pub const kernels_cubin = @embedFile("kernels_cubin");

const usage =
    \\gb10-engine <command>
    \\
    \\  probe      measure chip facts the kernels rely on (FP4 MMA layout, read rate)
    \\  tokenize   print token ids for text, or check the tokenizer against golden files
    \\  serve      OpenAI-compatible HTTP server
    \\  weights    inspect a safetensors file and exercise the loader
    \\  gguf       inspect a GGUF file; --sums checks the device copies
    \\  bonsai-test check the Bonsai ternary kernels against fp64 references
    \\  qwen-gen   generate from recorded prompts with the Qwen engine (speed, drafting)
    \\  qwen-check compare the Qwen3.5 model with recorded reference outputs
    \\  check      compare the full model with recorded reference outputs
    \\  trunk-test compare the trunk kernels with recorded reference outputs
    \\  attn-test  check and time the attention sublayer (golden, consistency, bench)
    \\  moe-test   check and benchmark the MoE feed-forward path
    \\  dspark-test check the drafter and sampler against the reference; bench mode
    \\
;

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("{s}", .{usage});
        return;
    }
    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "probe")) {
        var gpu = try cuda.Gpu.init(kernels_cubin);
        defer gpu.deinit();
        try probe.run(init.gpa, &gpu, args[2..]);
    } else if (std.mem.eql(u8, cmd, "lin-test")) {
        var gpu = try cuda.Gpu.init(kernels_cubin);
        defer gpu.deinit();
        try lin_test.run(init.arena.allocator(), &gpu, args[2..]);
    } else if (std.mem.eql(u8, cmd, "qwen-gen")) {
        try qwen_gen.run(init.gpa, init.io, kernels_cubin, args[2..]);
    } else if (std.mem.eql(u8, cmd, "qwen-check")) {
        var gpu = try cuda.Gpu.init(kernels_cubin);
        defer gpu.deinit();
        try qwen_check.run(init.gpa, &gpu, args[2..]);
    } else if (std.mem.eql(u8, cmd, "check")) {
        var gpu = try cuda.Gpu.init(kernels_cubin);
        defer gpu.deinit();
        try check_cmd.run(init.gpa, &gpu, args[2..]);
    } else if (std.mem.eql(u8, cmd, "trunk-test")) {
        var gpu = try cuda.Gpu.init(kernels_cubin);
        defer gpu.deinit();
        try trunk_test.run(init.arena.allocator(), &gpu, args[2..]);
    } else if (std.mem.eql(u8, cmd, "dspark-test")) {
        var gpu = try cuda.Gpu.init(kernels_cubin);
        defer gpu.deinit();
        try dspark_test.run(init.arena.allocator(), &gpu, args[2..]);
    } else if (std.mem.eql(u8, cmd, "moe-test")) {
        var gpu = try cuda.Gpu.init(kernels_cubin);
        defer gpu.deinit();
        try moe_test.run(init.gpa, &gpu, args[2..]);
    } else if (std.mem.eql(u8, cmd, "attn-test")) {
        var gpu = try cuda.Gpu.init(kernels_cubin);
        defer gpu.deinit();
        try attn_test.run(init.gpa, &gpu, args[2..]);
    } else if (std.mem.eql(u8, cmd, "weights")) {
        var gpu = try cuda.Gpu.init(kernels_cubin);
        defer gpu.deinit();
        try weights_cmd.run(init.gpa, &gpu, args[2..]);
    } else if (std.mem.eql(u8, cmd, "bonsai-test")) {
        var gpu = try cuda.Gpu.init(kernels_cubin);
        defer gpu.deinit();
        try bonsai_test.run(init.gpa, &gpu, args[2..]);
    } else if (std.mem.eql(u8, cmd, "gguf")) {
        var gpu = try cuda.Gpu.init(kernels_cubin);
        defer gpu.deinit();
        try gguf_cmd.run(init.gpa, &gpu, args[2..]);
    } else if (std.mem.eql(u8, cmd, "tokenize")) {
        try frontend_cli.tokenize(init.gpa, init.io, args[2..]);
    } else if (std.mem.eql(u8, cmd, "serve")) {
        try frontend_cli.serve(init.gpa, init.io, args[2..]);
    } else {
        std.debug.print("unknown command '{s}'\n\n{s}", .{ cmd, usage });
        std.process.exit(2);
    }
}

test {
    _ = probe;
    _ = frontend_cli;
    _ = @import("tokenizer/scanner.zig");
    _ = @import("tokenizer/qwen_scanner.zig");
    _ = @import("tokenizer/qwen_normalize.zig");
    _ = @import("tokenizer/tokenizer.zig");
    _ = @import("tokenizer/golden.zig");
    _ = @import("json_canon.zig");
    _ = @import("chat/render.zig");
    _ = @import("chat/parse.zig");
    _ = @import("qwen/chat.zig");
    _ = @import("chat/format.zig");
    _ = @import("engine_api.zig");
    _ = @import("http.zig");
    _ = @import("openai.zig");
}
