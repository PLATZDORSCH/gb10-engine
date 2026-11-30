//! The chat format of a model, as the OpenAI layer sees it: how a request's
//! messages become prompt token ids, how generated ids become deltas, which
//! tokens end a turn and which sampling parameters apply when a request does
//! not give its own. One `Format` value per served model, chosen from the
//! `model_type` in the model directory's config.json.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const json = @import("../json_canon.zig");
const Value = json.Value;
const tk = @import("../tokenizer/tokenizer.zig");
const Tokenizer = tk.Tokenizer;
const TokenId = tk.TokenId;
const api = @import("../engine_api.zig");
const render = @import("render.zig");
const parse = @import("parse.zig");
const qwen_chat = @import("../qwen/chat.zig");
const qwen_parser = @import("../qwen/parser.zig");
const gguf = @import("../gguf.zig");

pub const Error = render.Error;
pub const Diagnostic = render.Diagnostic;
pub const Delta = parse.Delta;
pub const ToolCallDelta = parse.ToolCallDelta;
pub const Accumulator = parse.Accumulator;

pub const Kind = enum { inkling, qwen };

/// The request fields that shape the prompt.
pub const RenderOptions = struct {
    tools: ?Value = null,
    tool_choice: ?Value = null,
    parallel_tool_calls: bool = true,
    /// The request's reasoning effort (top-level field, else the one in
    /// `chat_template_kwargs`).
    reasoning_effort: ?Value = null,
    chat_template_kwargs: ?Value = null,
};

/// The request fields that shape how the response is parsed. They must be
/// the ones given to `render` for the same request.
pub const ParserOptions = struct {
    stop: []const []const u8 = &.{},
    /// Ignore tool calls (tool_choice "none" with tools).
    suppress_tool_calls: bool = false,
    id_seed: u64 = 0,
    tools: ?Value = null,
    reasoning_effort: ?Value = null,
    chat_template_kwargs: ?Value = null,
    /// Deltas as tokens arrive (true), or the whole message from `finish`.
    stream: bool = true,
};

/// A response parser of either model. Slices in the returned deltas are valid
/// until the next call.
pub const ResponseParser = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        feed: *const fn (ptr: *anyopaque, id: TokenId) Allocator.Error!Delta,
        finish: *const fn (ptr: *anyopaque) Allocator.Error!Delta,
        done: *const fn (ptr: *const anyopaque) bool,
        reasoning_tokens: *const fn (ptr: *const anyopaque) usize,
        destroy: *const fn (ptr: *anyopaque) void,
    };

    pub fn feed(p: ResponseParser, id: TokenId) Allocator.Error!Delta {
        return p.vtable.feed(p.ptr, id);
    }

    /// Ends the response and returns what was held back.
    pub fn finish(p: ResponseParser) Allocator.Error!Delta {
        return p.vtable.finish(p.ptr);
    }

    /// True once no further tokens should be fed (end of turn, stop string).
    pub fn done(p: ResponseParser) bool {
        return p.vtable.done(p.ptr);
    }

    /// Generated tokens that belong to reasoning, for usage reporting.
    pub fn reasoningTokens(p: ResponseParser) usize {
        return p.vtable.reasoning_tokens(p.ptr);
    }

    pub fn destroy(p: ResponseParser) void {
        p.vtable.destroy(p.ptr);
    }
};

fn Wrapper(comptime P: type) type {
    return struct {
        gpa: Allocator,
        parser: P,

        fn cast(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn castConst(ptr: *const anyopaque) *const @This() {
            return @ptrCast(@alignCast(ptr));
        }
        fn feed(ptr: *anyopaque, id: TokenId) Allocator.Error!Delta {
            return cast(ptr).parser.feed(id);
        }
        fn finish(ptr: *anyopaque) Allocator.Error!Delta {
            return cast(ptr).parser.finish();
        }
        fn done(ptr: *const anyopaque) bool {
            return castConst(ptr).parser.done();
        }
        fn reasoningTokens(ptr: *const anyopaque) usize {
            return castConst(ptr).parser.reasoning_tokens;
        }
        fn destroy(ptr: *anyopaque) void {
            const self = cast(ptr);
            const gpa = self.gpa;
            self.parser.deinit();
            gpa.destroy(self);
        }
        const vtable: ResponseParser.VTable = .{ .feed = feed, .finish = finish, .done = done, .reasoning_tokens = reasoningTokens, .destroy = destroy };
    };
}

/// Stop tokens of a turn.
const inkling_chat_stop = [_]TokenId{
    tk.special.content_model_end_sampling,
    tk.special.message_user,
    tk.special.message_system,
    tk.special.message_tool,
    tk.special.endoftext,
};
const inkling_completion_stop = [_]TokenId{ tk.special.content_model_end_sampling, tk.special.endoftext };
const qwen_stop = [_]TokenId{ tk.qwen_special.im_end, tk.qwen_special.endoftext };

pub const Format = struct {
    kind: Kind,
    /// Chat template of a .qwen format.
    variant: qwen_chat.Variant = .qwen35,

    /// Picks the format from `<model_dir>/config.json`: model type
    /// `qwen3_5` is Qwen3.5, anything else (or no config) is Inkling-2.
    pub fn detect(gpa: Allocator, io: Io, model_dir: []const u8) !Format {
        const path = try std.fs.path.join(gpa, &.{ model_dir, "config.json" });
        defer gpa.free(path);
        const data = Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 << 20)) catch |err| switch (err) {
            error.FileNotFound => return .{ .kind = .inkling },
            else => return err,
        };
        defer gpa.free(data);
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const config = json.parse(arena_state.allocator(), data) catch return .{ .kind = .inkling };
        const model_type = config.getOrNull("model_type").asString() orelse "";
        return .{ .kind = if (std.mem.eql(u8, model_type, "qwen3_5")) .qwen else .inkling };
    }

    /// Like `detect`; a directory (or file) with a qwen35 GGUF model and no
    /// config.json is Bonsai 2 with the Qwen3.8 chat template.
    pub fn detectAny(gpa: Allocator, io: Io, model_path: []const u8) !Format {
        var buf: [1024]u8 = undefined;
        const config_path = try std.fs.path.join(gpa, &.{ model_path, "config.json" });
        defer gpa.free(config_path);
        const has_config = if (Io.Dir.cwd().access(io, config_path, .{})) true else |_| false;
        if (!has_config) {
            if (try gguf.findInDir(&buf, model_path)) |_| return .{ .kind = .qwen, .variant = .qwen38 };
        }
        return detect(gpa, io, model_path);
    }

    /// Served model name when none is configured.
    pub fn defaultModelName(f: Format) []const u8 {
        return switch (f.kind) {
            .inkling => "inkling-2-mini",
            .qwen => if (f.variant == .qwen38) "bonsai-2-27b" else "qwen3.5-9b",
        };
    }

    /// Sampling parameters for requests that leave them out.
    pub fn defaultSampling(f: Format) api.SamplingParams {
        return switch (f.kind) {
            .inkling => .{ .temperature = 1.0 },
            .qwen => if (f.variant == .qwen38)
                // The release's llama.cpp server settings (and the GGUF's general.sampling.*).
                .{ .temperature = 1.0, .top_p = 0.95, .top_k = 20, .min_p = 0.0, .repetition_penalty = 1.0 }
            else
                .{ .temperature = 0.7, .top_p = 0.8, .top_k = 20, .min_p = 0.0, .presence_penalty = 1.5, .repetition_penalty = 1.0 },
        };
    }

    /// Tokens that end a chat turn.
    pub fn chatStopTokens(f: Format) []const TokenId {
        return switch (f.kind) {
            .inkling => &inkling_chat_stop,
            .qwen => &qwen_stop,
        };
    }

    /// Tokens that end a raw completion.
    pub fn completionStopTokens(f: Format) []const TokenId {
        return switch (f.kind) {
            .inkling => &inkling_completion_stop,
            .qwen => &qwen_stop,
        };
    }

    /// Renders `messages` (the request's JSON array) to prompt token ids
    /// appended to `out`. All allocations, including `out`'s, come from
    /// `arena`. On `error.InvalidRequest`, `diag.message` says why.
    pub fn render(f: Format, arena: Allocator, tok: *const Tokenizer, messages: Value, opts: RenderOptions, out: *std.ArrayList(TokenId), diag: *Diagnostic) Error!void {
        switch (f.kind) {
            .inkling => return render_inkling(arena, tok, messages, opts, out, diag),
            .qwen => return qwen_chat.renderIds(arena, tok, messages, .{
                .variant = f.variant,
                .tools = opts.tools,
                .chat_template_kwargs = opts.chat_template_kwargs,
                .reasoning_effort = opts.reasoning_effort,
                .normalize_tools = true,
            }, out, diag),
        }
    }

    /// A parser for one response. Destroy it with `ResponseParser.destroy`.
    pub fn createParser(f: Format, gpa: Allocator, tok: *const Tokenizer, opts: ParserOptions) Allocator.Error!ResponseParser {
        switch (f.kind) {
            .inkling => {
                const W = Wrapper(parse.Parser);
                const w = try gpa.create(W);
                w.* = .{ .gpa = gpa, .parser = parse.Parser.init(gpa, tok, .{
                    .stop = opts.stop,
                    .suppress_tool_calls = opts.suppress_tool_calls,
                    .id_seed = opts.id_seed,
                }) };
                return .{ .ptr = w, .vtable = &W.vtable };
            },
            .qwen => {
                const W = Wrapper(qwen_parser.Parser);
                const w = try gpa.create(W);
                const thinking = qwen_chat.resolveThinkingFor(f.variant, opts.chat_template_kwargs, opts.reasoning_effort);
                w.* = .{ .gpa = gpa, .parser = qwen_parser.Parser.init(gpa, tok, .{
                    .stop = opts.stop,
                    .suppress_tool_calls = opts.suppress_tool_calls,
                    .id_seed = opts.id_seed,
                    .thinking = thinking.parser,
                    .tools = opts.tools,
                    .stream = opts.stream,
                }) };
                return .{ .ptr = w, .vtable = &W.vtable };
            },
        }
    }
};

fn render_inkling(arena: Allocator, tok: *const Tokenizer, messages: Value, opts: RenderOptions, out: *std.ArrayList(TokenId), diag: *Diagnostic) Error!void {
    return render.render(arena, tok, messages, .{
        .tools = opts.tools,
        .tool_choice = opts.tool_choice,
        .parallel_tool_calls = opts.parallel_tool_calls,
        .reasoning_effort = opts.reasoning_effort,
    }, out, diag);
}

test "default sampling and stop tokens" {
    const q: Format = .{ .kind = .qwen };
    try std.testing.expectEqual(@as(f32, 0.7), q.defaultSampling().temperature);
    try std.testing.expectEqual(@as(u32, 20), q.defaultSampling().top_k);
    try std.testing.expectEqualSlices(TokenId, &.{ 248046, 248044 }, q.chatStopTokens());
    const i: Format = .{ .kind = .inkling };
    try std.testing.expectEqual(@as(f32, 1.0), i.defaultSampling().temperature);
}
