//! Command-line entry points of the CPU-side frontend: `tokenize` and `serve`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const tk = @import("tokenizer/tokenizer.zig");
const golden = @import("tokenizer/golden.zig");
const api = @import("engine_api.zig");
const http = @import("http.zig");
const openai = @import("openai.zig");
const fake_scripts = @import("fake_scripts.zig");
const qwen_fake_scripts = @import("qwen/fake_scripts.zig");
const engine_mod = @import("engine.zig");
const qwen_engine = @import("qwen/engine.zig");
const chat_format = @import("chat/format.zig");

pub const default_model_dir = "/opt/vllm/models/Inkling-2-Mini";

pub const tokenize_usage =
    \\gb10-engine tokenize [options] [TEXT...]
    \\
    \\  Prints the token ids of TEXT (or of standard input when no TEXT is given).
    \\
    \\  --model-dir DIR   model directory (default /opt/vllm/models/Inkling-2-Mini)
    \\  --special         recognise special-token literals such as <|end_message|>
    \\  --strings         also print each token's bytes
    \\  --check FILE      compare against a golden file from tools/gen_tokenizer_golden.py
    \\                    (may be repeated); exits non-zero on any mismatch
    \\
;

fn nextValue(args: []const [:0]const u8, i: *usize) ![]const u8 {
    i.* += 1;
    if (i.* >= args.len) {
        std.debug.print("missing value for {s}\n", .{args[i.* - 1]});
        return error.InvalidArguments;
    }
    return args[i.*];
}

pub fn tokenize(gpa: Allocator, io: Io, args: []const [:0]const u8) !void {
    var model_dir: []const u8 = default_model_dir;
    var with_special = false;
    var strings = false;
    var checks: std.ArrayList([]const u8) = .empty;
    defer checks.deinit(gpa);
    var texts: std.ArrayList([]const u8) = .empty;
    defer texts.deinit(gpa);

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a: []const u8 = args[i];
        if (std.mem.eql(u8, a, "--model-dir")) {
            model_dir = try nextValue(args, &i);
        } else if (std.mem.eql(u8, a, "--special")) {
            with_special = true;
        } else if (std.mem.eql(u8, a, "--strings")) {
            strings = true;
        } else if (std.mem.eql(u8, a, "--check")) {
            try checks.append(gpa, try nextValue(args, &i));
        } else if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            std.debug.print("{s}", .{tokenize_usage});
            return;
        } else {
            try texts.append(gpa, a);
        }
    }

    var tok = try tk.Tokenizer.loadFromDir(gpa, io, model_dir);
    defer tok.deinit();

    var out_buf: [4096]u8 = undefined;
    var stdout = Io.File.stdout().writer(io, &out_buf);
    const w = &stdout.interface;

    if (checks.items.len > 0) {
        var failed = false;
        for (checks.items) |path| {
            const data = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
            defer gpa.free(data);
            const r = try golden.checkFile(gpa, &tok, data);
            try w.print("{s}: {d} strings, {d} mismatched, {d} decode round-trip failures\n", .{ path, r.checked, r.mismatched, r.round_trip_failed });
            if (r.mismatched != 0 or r.round_trip_failed != 0) failed = true;
        }
        try w.flush();
        if (failed) std.process.exit(1);
        return;
    }

    var text: []const u8 = undefined;
    var owned: ?[]u8 = null;
    defer if (owned) |o| gpa.free(o);
    if (texts.items.len == 0) {
        var in_buf: [4096]u8 = undefined;
        var stdin = Io.File.stdin().reader(io, &in_buf);
        owned = try stdin.interface.allocRemaining(gpa, .unlimited);
        text = owned.?;
    } else {
        owned = try std.mem.join(gpa, " ", texts.items);
        text = owned.?;
    }

    var ids: std.ArrayList(tk.TokenId) = .empty;
    defer ids.deinit(gpa);
    if (with_special) try tok.encodeWithSpecials(gpa, text, &ids) else try tok.encodeText(gpa, text, &ids);
    for (ids.items, 0..) |id, n| {
        if (strings) {
            try w.print("{d}\t\"{f}\"\n", .{ id, std.zig.fmtString(tok.tokenBytes(id)) });
        } else {
            try w.print("{s}{d}", .{ if (n == 0) "" else " ", id });
        }
    }
    if (!strings) try w.writeByte('\n');
    try w.flush();
}

pub const serve_usage =
    \\gb10-engine serve [options]
    \\
    \\  OpenAI-compatible HTTP server.
    \\
    \\  --host ADDR              listen address (default 127.0.0.1)
    \\  --port N                 listen port (default 8042)
    \\  --model-dir DIR          model directory; its contents select the model
    \\                           (default /opt/vllm/models/Inkling-2-Mini):
    \\                             config.json with model_type qwen3_5   Qwen3.5-9B (safetensors)
    \\                             no config.json, a .gguf file          Bonsai 2 27B (prefers a file
    \\                                                                   with MTP in its name)
    \\                             any other config.json                 Inkling-2-Mini
    \\  --model-name NAME        served model name (default inkling-2-mini, qwen3.5-9b or bonsai-2-27b)
    \\  --default-max-tokens N   max_tokens for requests that give none (default 8192)
    \\  --max-context N          context window in tokens (default 262144)
    \\  --draft-tokens N         most tokens drafted per cycle, 0 disables the drafter
    \\                           (default 3 for Qwen3.5 and Bonsai, 7 for Inkling; Inkling allows at most 7)
    \\  --prefix-cache-mib N     Qwen3.5 and Bonsai: device memory for reusing earlier prompts
    \\                           (default 16384, 0 = off)
    \\  --weights bf16|fp8       Qwen3.5-9B: decode with E4M3 copies of the weights (faster, approximate);
    \\                           ignored for Bonsai and Inkling
    \\  --fixed-draft            always draft --draft-tokens instead of adapting the length
    \\  --no-graphs              Qwen3.5 and Bonsai: launch every decode kernel directly (no CUDA graphs)
    \\  --activations int8|f32   Bonsai decode products: int8 activations like the
    \\                           llama.cpp fork (default) or fp32
    \\  --prefill-chunk N        prompt tokens per forward (default 1024 for Qwen3.5, 8192 for Bonsai, 2048 for Inkling)
    \\  --fake-engine            replay scripted token sequences instead of running the model
    \\  --fake-script FILE       token ids to replay (JSON array or whitespace separated);
    \\                           may be repeated, a request's seed selects the script
    \\  --fake-delay-ms N        pause between fake decode steps (default 5)
    \\  --fake-loop              restart a script that ends without a stop token
    \\
;

pub const ServeOptions = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8042,
    model_name: []const u8 = "inkling-2-mini",
    default_max_tokens: u32 = 8192,
    /// How prompts are rendered and responses parsed; see `chat_format`.
    format: chat_format.Format = .{ .kind = .inkling },
};

/// Serves the API on top of `engine` until the process is terminated. This
/// is the entry point for any engine implementation: the server only knows
/// the `engine_api` interface.
pub fn runServer(gpa: Allocator, io: Io, tok: *const tk.Tokenizer, engine: api.Engine, options: ServeOptions) !void {
    var app: openai.App = .{
        .gpa = gpa,
        .io = io,
        .tok = tok,
        .engine = engine,
        .config = .{ .model_name = options.model_name, .default_max_tokens = options.default_max_tokens },
        .format = options.format,
    };
    const address = try Io.net.IpAddress.parse(options.host, options.port);
    const server = try http.Server.listen(gpa, io, address, app.handler(), .{});
    defer server.destroy();
    std.debug.print("serving {s} on http://{s}:{d}\n", .{ options.model_name, options.host, server.port() });
    server.serve();
}

/// Reads a fake-engine script: token ids separated by anything that is not a digit.
fn readScript(gpa: Allocator, io: Io, path: []const u8) ![]api.TokenId {
    const data = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(data);
    var ids: std.ArrayList(api.TokenId) = .empty;
    errdefer ids.deinit(gpa);
    var it = std.mem.tokenizeAny(u8, data, " \t\r\n,[]");
    while (it.next()) |word| try ids.append(gpa, try std.fmt.parseInt(api.TokenId, word, 10));
    return ids.toOwnedSlice(gpa);
}

pub fn serve(gpa: Allocator, io: Io, args: []const [:0]const u8) !void {
    var options: ServeOptions = .{};
    var model_dir: []const u8 = default_model_dir;
    var use_fake = false;
    var max_context: u32 = 262144;
    var draft_tokens: u32 = 7;
    var draft_tokens_given = false;
    var model_name_given = false;
    var prefill_chunk: u32 = 0; // 0: the model's default
    var cuda_graphs = true;
    var activations_int8 = true;
    var adaptive_draft = true;
    var weights_fp8 = false;
    var prefix_cache_mib: u32 = 16 * 1024;
    var fake_delay_ms: u32 = 5;
    var fake_loop = false;
    var script_paths: std.ArrayList([]const u8) = .empty;
    defer script_paths.deinit(gpa);

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a: []const u8 = args[i];
        if (std.mem.eql(u8, a, "--host")) {
            options.host = try nextValue(args, &i);
        } else if (std.mem.eql(u8, a, "--port")) {
            options.port = try std.fmt.parseInt(u16, try nextValue(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--model-dir")) {
            model_dir = try nextValue(args, &i);
        } else if (std.mem.eql(u8, a, "--model-name")) {
            options.model_name = try nextValue(args, &i);
            model_name_given = true;
        } else if (std.mem.eql(u8, a, "--default-max-tokens")) {
            options.default_max_tokens = try std.fmt.parseInt(u32, try nextValue(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--max-context")) {
            max_context = try std.fmt.parseInt(u32, try nextValue(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--draft-tokens")) {
            draft_tokens = try std.fmt.parseInt(u32, try nextValue(args, &i), 10);
            draft_tokens_given = true;
        } else if (std.mem.eql(u8, a, "--prefix-cache-mib")) {
            prefix_cache_mib = try std.fmt.parseInt(u32, try nextValue(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--weights")) {
            const v = try nextValue(args, &i);
            if (std.mem.eql(u8, v, "fp8")) weights_fp8 = true else if (!std.mem.eql(u8, v, "bf16")) return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--fixed-draft")) {
            adaptive_draft = false;
        } else if (std.mem.eql(u8, a, "--activations")) {
            const v = try nextValue(args, &i);
            if (std.mem.eql(u8, v, "f32")) activations_int8 = false else if (std.mem.eql(u8, v, "int8")) activations_int8 = true else return error.InvalidArguments;
        } else if (std.mem.eql(u8, a, "--no-graphs")) {
            cuda_graphs = false;
        } else if (std.mem.eql(u8, a, "--prefill-chunk")) {
            prefill_chunk = try std.fmt.parseInt(u32, try nextValue(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--fake-engine")) {
            use_fake = true;
        } else if (std.mem.eql(u8, a, "--fake-script")) {
            try script_paths.append(gpa, try nextValue(args, &i));
        } else if (std.mem.eql(u8, a, "--fake-loop")) {
            fake_loop = true;
        } else if (std.mem.eql(u8, a, "--fake-delay-ms")) {
            fake_delay_ms = try std.fmt.parseInt(u32, try nextValue(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            std.debug.print("{s}", .{serve_usage});
            return;
        } else {
            std.debug.print("unknown option '{s}'\n\n{s}", .{ a, serve_usage });
            return error.InvalidArguments;
        }
    }
    var tok = try tk.Tokenizer.loadFromDir(gpa, io, model_dir);
    defer tok.deinit();
    options.format = try chat_format.Format.detectAny(gpa, io, model_dir);
    if (!model_name_given) options.model_name = options.format.defaultModelName();

    if (!use_fake) {
        if (options.format.kind == .qwen) {
            const eng = try qwen_engine.Engine.create(gpa, io, .{
                .model_dir = model_dir,
                .cubin = @embedFile("kernels_cubin"),
                .max_context_tokens = max_context,
                // Bonsai's prefill dequantizes every weight per chunk: larger chunks.
                .prefill_chunk = if (prefill_chunk != 0) prefill_chunk else if (options.format.variant == .qwen38) 8192 else 1024,
                .draft_tokens = if (draft_tokens_given) draft_tokens else 3,
                .adaptive_draft = adaptive_draft,
                .weights_fp8 = weights_fp8,
                .prefix_cache_mib = prefix_cache_mib,
                .cuda_graphs = cuda_graphs,
                .activations_int8 = activations_int8,
            });
            defer eng.destroy();
            return runServer(gpa, io, &tok, eng.engine(), options);
        }
        if (draft_tokens > 7) return error.InvalidArguments;
        const eng = try engine_mod.Engine.create(gpa, io, .{
            .model_dir = model_dir,
            .cubin = @embedFile("kernels_cubin"),
            .max_context_tokens = max_context,
            .draft_tokens = draft_tokens,
            .prefill_chunk = if (prefill_chunk == 0) 2048 else prefill_chunk,
            .adaptive_draft = adaptive_draft,
        });
        defer eng.destroy();
        return runServer(gpa, io, &tok, eng.engine(), options);
    }

    var scripts: std.ArrayList([]const api.TokenId) = .empty;
    defer {
        if (script_paths.items.len != 0) for (scripts.items) |s| gpa.free(s);
        scripts.deinit(gpa);
    }
    if (script_paths.items.len == 0) {
        try scripts.appendSlice(gpa, if (options.format.kind == .qwen) &qwen_fake_scripts.all else &fake_scripts.all);
    } else for (script_paths.items) |path| {
        try scripts.append(gpa, try readScript(gpa, io, path));
    }

    const fake = try api.FakeEngine.create(gpa, io, .{
        .scripts = scripts.items,
        .delay_ms = fake_delay_ms,
        .loop = fake_loop,
        .vocab_size = if (options.format.kind == .qwen) tok.vocabSize() else 200058,
    });
    defer fake.destroy();
    try runServer(gpa, io, &tok, fake.engine(), options);
}
