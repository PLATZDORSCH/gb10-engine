//! OpenAI-compatible API on top of the tokenizer, the chat renderer/parser
//! and an `engine_api.Engine`.
//!
//!   GET  /health                 GET  /v1/models          GET /metrics
//!   POST /v1/chat/completions    POST /v1/completions
//!   POST /tokenize               POST /detokenize
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const http = @import("http.zig");
const json = @import("json_canon.zig");
const Value = json.Value;
const tk = @import("tokenizer/tokenizer.zig");
const Tokenizer = tk.Tokenizer;
const TokenId = tk.TokenId;
const special = tk.special;
const parse = @import("chat/parse.zig");
const chat_format = @import("chat/format.zig");
const api = @import("engine_api.zig");

pub const Config = struct {
    /// Name under which the model is served and which requests must use.
    model_name: []const u8 = "inkling-2-mini",
    /// `max_tokens` for requests that do not set one.
    default_max_tokens: u32 = 8192,
};

/// How often the connection is checked for a vanished client while waiting.
const poll_interval_ms = 100;

pub const Metrics = struct {
    requests_total: Counter = .init(0),
    chat_requests_total: Counter = .init(0),
    completion_requests_total: Counter = .init(0),
    request_errors_total: Counter = .init(0),
    requests_cancelled_total: Counter = .init(0),
    requests_running: Counter = .init(0),
    prompt_tokens_total: Counter = .init(0),
    generation_tokens_total: Counter = .init(0),
    finished_stop_total: Counter = .init(0),
    finished_length_total: Counter = .init(0),
    finished_tool_calls_total: Counter = .init(0),

    const Counter = std.atomic.Value(u64);

    fn add(c: *Counter, n: u64) void {
        _ = c.fetchAdd(n, .monotonic);
    }
};

pub const App = struct {
    gpa: Allocator,
    io: Io,
    tok: *const Tokenizer,
    engine: api.Engine,
    config: Config,
    /// How requests become prompts and responses become messages.
    format: chat_format.Format = .{ .kind = .inkling },
    metrics: Metrics = .{},

    pub fn handler(self: *App) http.Handler {
        return .{ .ptr = self, .handle = handle };
    }

    fn handle(ptr: *anyopaque, arena: Allocator, request: *const http.Request, response: *http.Response) void {
        const self: *App = @ptrCast(@alignCast(ptr));
        Metrics.add(&self.metrics.requests_total, 1);
        var ctx: Context = .{ .app = self, .arena = arena, .request = request, .response = response };
        ctx.route() catch |err| switch (err) {
            // The reason is in ctx.failure.
            error.Reported => ctx.sendFailure(),
            error.ClientDisconnected => {},
            error.OutOfMemory => {
                ctx.failure = .{ .status = 500, .message = "out of memory" };
                ctx.sendFailure();
            },
        };
    }
};

const Failure = struct {
    status: u16 = 500,
    message: []const u8 = "internal error",
    param: ?[]const u8 = null,
};

const HandlerError = error{ Reported, ClientDisconnected, OutOfMemory };

/// Final outcome of a generation as the API reports it.
const FinishReason = enum { stop, length, tool_calls };

/// Sampling and output options shared by the chat and completion endpoints.
const GenerationOptions = struct {
    sampling: api.SamplingParams = .{},
    max_tokens: ?u32 = null,
    stop: []const []const u8 = &.{},
    stop_token_ids: []const TokenId = &.{},
    stream: bool = false,
    include_usage: bool = false,
    logprobs: bool = false,
    top_logprobs: u8 = 0,
    tokens_as_ids: bool = false,
    return_token_ids: bool = false,
    skip_special_tokens: bool = true,
};

/// One generated token with its log-probabilities, kept for the response.
const LoggedToken = struct {
    id: TokenId,
    logprob: f32,
    top: []const api.TokenLogprob,
};

const Context = struct {
    app: *App,
    arena: Allocator,
    request: *const http.Request,
    response: *http.Response,
    failure: Failure = .{},

    // ---- plumbing --------------------------------------------------------

    fn fail(ctx: *Context, status: u16, param: ?[]const u8, comptime fmt: []const u8, args: anytype) HandlerError {
        ctx.failure = .{
            .status = status,
            .param = param,
            .message = std.fmt.allocPrint(ctx.arena, fmt, args) catch "invalid request",
        };
        return error.Reported;
    }

    fn failureBody(ctx: *Context) Allocator.Error![]const u8 {
        const a = ctx.arena;
        const f = ctx.failure;
        const type_name: []const u8 = switch (f.status) {
            400 => "BadRequestError",
            404 => "NotFoundError",
            405 => "MethodNotAllowedError",
            503 => "ServiceUnavailableError",
            else => "InternalServerError",
        };
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(a, "{\"error\":{\"message\":");
        try json.writeString(a, &out, f.message);
        try out.print(a, ",\"type\":\"{s}\",\"param\":", .{type_name});
        if (f.param) |p| try json.writeString(a, &out, p) else try out.appendSlice(a, "null");
        try out.print(a, ",\"code\":{d}}}}}", .{f.status});
        return out.items;
    }

    /// Writes the OpenAI-style error body for `ctx.failure`.
    fn sendFailure(ctx: *Context) void {
        Metrics.add(&ctx.app.metrics.request_errors_total, 1);
        const body = ctx.failureBody() catch
            "{\"error\":{\"message\":\"internal error\",\"type\":\"InternalServerError\",\"param\":null,\"code\":500}}";
        if (ctx.response.streaming) {
            // The status line is long gone; the error travels as a final event.
            const event = std.fmt.allocPrint(ctx.arena, "data: {s}\n\ndata: [DONE]\n\n", .{body}) catch return;
            ctx.response.writeChunk(event) catch return;
            ctx.response.endStream() catch {};
        } else if (!ctx.response.started) {
            ctx.response.send(ctx.failure.status, "application/json", body) catch {};
        }
    }

    fn sendJson(ctx: *Context, body: []const u8) HandlerError!void {
        return ctx.response.send(200, "application/json", body);
    }

    fn route(ctx: *Context) HandlerError!void {
        const path = ctx.request.path;
        const method = ctx.request.method;
        const Route = struct { path: []const u8, method: http.Method, run: *const fn (*Context) HandlerError!void };
        const routes = [_]Route{
            .{ .path = "/health", .method = .GET, .run = health },
            .{ .path = "/v1/models", .method = .GET, .run = models },
            .{ .path = "/metrics", .method = .GET, .run = metricsPage },
            .{ .path = "/v1/chat/completions", .method = .POST, .run = chatCompletions },
            .{ .path = "/v1/completions", .method = .POST, .run = completions },
            .{ .path = "/tokenize", .method = .POST, .run = tokenize },
            .{ .path = "/detokenize", .method = .POST, .run = detokenize },
        };
        for (routes) |r| {
            if (!std.mem.eql(u8, r.path, path)) continue;
            if (r.method == method or (r.method == .GET and method == .HEAD)) return r.run(ctx);
            return ctx.fail(405, null, "Method Not Allowed", .{});
        }
        return ctx.fail(404, null, "Not Found", .{});
    }

    fn parseBody(ctx: *Context) HandlerError!Value {
        const v = json.parse(ctx.arena, ctx.request.body) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidJson => return ctx.fail(400, null, "request body is not valid JSON", .{}),
        };
        if (v != .object) return ctx.fail(400, null, "request body must be a JSON object", .{});
        return v;
    }

    fn checkModel(ctx: *Context, body: Value) HandlerError!void {
        const m = body.getNonNull("model") orelse return;
        const name = m.asString() orelse return ctx.fail(400, "model", "model must be a string", .{});
        if (!std.mem.eql(u8, name, ctx.app.config.model_name)) {
            return ctx.fail(404, "model", "The model `{s}` does not exist.", .{name});
        }
    }

    fn now(ctx: *Context) i64 {
        return Io.Timestamp.now(ctx.app.io, .real).toSeconds();
    }

    fn randomId(ctx: *Context, comptime prefix: []const u8) HandlerError![]const u8 {
        var bytes: [8]u8 = undefined;
        ctx.app.io.random(&bytes);
        return std.fmt.allocPrint(ctx.arena, prefix ++ "{x}", .{&bytes});
    }

    // ---- request field access -------------------------------------------

    fn optBool(ctx: *Context, body: Value, name: []const u8) HandlerError!?bool {
        const v = body.getNonNull(name) orelse return null;
        if (v != .bool) return ctx.fail(400, name, "{s} must be a boolean", .{name});
        return v.bool;
    }

    fn optNumber(ctx: *Context, body: Value, name: []const u8, min: f64, max: f64) HandlerError!?f64 {
        const v = body.getNonNull(name) orelse return null;
        const f = v.asFloat() orelse return ctx.fail(400, name, "{s} must be a number", .{name});
        if (!(f >= min and f <= max)) return ctx.fail(400, name, "{s} must be in [{d}, {d}], got {d}", .{ name, min, max, f });
        return f;
    }

    fn optInt(ctx: *Context, body: Value, name: []const u8, min: i64, max: i64) HandlerError!?i64 {
        const v = body.getNonNull(name) orelse return null;
        const i = v.asInt() orelse return ctx.fail(400, name, "{s} must be an integer", .{name});
        if (i < min or i > max) return ctx.fail(400, name, "{s} must be in [{d}, {d}], got {d}", .{ name, min, max, i });
        return i;
    }

    /// Reads the options common to both generation endpoints.
    fn generationOptions(ctx: *Context, body: Value, comptime chat: bool) HandlerError!GenerationOptions {
        var o: GenerationOptions = .{};
        o.sampling = ctx.app.format.defaultSampling();

        if (body.getNonNull("n")) |n| {
            if (n.asInt() == null or n.asInt().? != 1) return ctx.fail(400, "n", "only n=1 is supported", .{});
        }
        if (body.getNonNull("response_format")) |rf| {
            const kind = rf.getOrNull("type").asString() orelse "";
            if (!std.mem.eql(u8, kind, "text")) {
                return ctx.fail(400, "response_format", "response_format type '{s}' is not supported; only 'text' is", .{kind});
            }
        }

        if (try ctx.optNumber(body, "temperature", 0, 100)) |v| o.sampling.temperature = @floatCast(v);
        if (try ctx.optNumber(body, "top_p", 0, 1)) |v| {
            if (v == 0) return ctx.fail(400, "top_p", "top_p must be in (0, 1], got 0", .{});
            o.sampling.top_p = @floatCast(v);
        }
        // -1 and 0 both mean "no top-k limit".
        if (try ctx.optInt(body, "top_k", -1, std.math.maxInt(i32))) |v| o.sampling.top_k = if (v < 1) 0 else @intCast(v);
        if (try ctx.optNumber(body, "min_p", 0, 1)) |v| o.sampling.min_p = @floatCast(v);
        if (try ctx.optNumber(body, "presence_penalty", -2, 2)) |v| o.sampling.presence_penalty = @floatCast(v);
        if (try ctx.optNumber(body, "frequency_penalty", -2, 2)) |v| o.sampling.frequency_penalty = @floatCast(v);
        if (try ctx.optNumber(body, "repetition_penalty", 0, 100)) |v| {
            if (v == 0) return ctx.fail(400, "repetition_penalty", "repetition_penalty must be greater than 0", .{});
            o.sampling.repetition_penalty = @floatCast(v);
        }
        if (body.getNonNull("seed")) |v| {
            const lexeme = if (v == .int) v.int else return ctx.fail(400, "seed", "seed must be an integer", .{});
            // Negative seeds are accepted and reinterpreted as unsigned.
            o.sampling.seed = if (std.fmt.parseInt(u64, lexeme, 10)) |u| u else |_| if (std.fmt.parseInt(i64, lexeme, 10)) |i| @bitCast(i) else |_| return ctx.fail(400, "seed", "seed is out of range", .{});
        }

        const max_field = if (chat and body.getNonNull("max_completion_tokens") != null) "max_completion_tokens" else "max_tokens";
        if (try ctx.optInt(body, max_field, 1, std.math.maxInt(i32))) |v| o.max_tokens = @intCast(v);

        if (body.getNonNull("stop")) |v| {
            var list: std.ArrayList([]const u8) = .empty;
            switch (v) {
                .string => |s| try list.append(ctx.arena, s),
                .array => |items| for (items) |item| {
                    try list.append(ctx.arena, item.asString() orelse return ctx.fail(400, "stop", "stop must be a string or an array of strings", .{}));
                },
                else => return ctx.fail(400, "stop", "stop must be a string or an array of strings", .{}),
            }
            for (list.items) |s| if (s.len == 0) return ctx.fail(400, "stop", "stop strings must not be empty", .{});
            o.stop = list.items;
        }
        if (body.getNonNull("stop_token_ids")) |v| {
            if (v != .array) return ctx.fail(400, "stop_token_ids", "stop_token_ids must be an array of integers", .{});
            const ids = try ctx.arena.alloc(TokenId, v.array.len);
            for (v.array, ids) |item, *id| {
                const n = item.asInt() orelse -1;
                if (n < 0 or n >= ctx.app.tok.vocabSize()) return ctx.fail(400, "stop_token_ids", "stop_token_ids must be valid token ids", .{});
                id.* = @intCast(n);
            }
            o.stop_token_ids = ids;
        }

        o.stream = (try ctx.optBool(body, "stream")) orelse false;
        if (body.getNonNull("stream_options")) |so| {
            if (so != .object) return ctx.fail(400, "stream_options", "stream_options must be an object", .{});
            if (!o.stream) return ctx.fail(400, "stream_options", "stream_options is only allowed with stream=true", .{});
            o.include_usage = (try ctx.optBool(so, "include_usage")) orelse false;
        }

        if (chat) {
            o.logprobs = (try ctx.optBool(body, "logprobs")) orelse false;
            if (try ctx.optInt(body, "top_logprobs", 0, api.max_top_logprobs)) |v| {
                if (!o.logprobs and v != 0) return ctx.fail(400, "top_logprobs", "top_logprobs requires logprobs=true", .{});
                o.top_logprobs = @intCast(v);
            }
        } else if (body.getNonNull("logprobs")) |v| {
            // Legacy completions: `logprobs` is the number of alternatives.
            switch (v) {
                .bool => |b| o.logprobs = b,
                else => {
                    const n = (try ctx.optInt(body, "logprobs", 0, api.max_top_logprobs)).?;
                    o.logprobs = true;
                    o.top_logprobs = @intCast(n);
                },
            }
        }
        o.tokens_as_ids = (try ctx.optBool(body, "return_tokens_as_token_ids")) orelse false;
        o.return_token_ids = (try ctx.optBool(body, "return_token_ids")) orelse false;
        o.skip_special_tokens = (try ctx.optBool(body, "skip_special_tokens")) orelse true;
        return o;
    }

    /// Builds the engine request; clamps `max_tokens` to the context window.
    fn engineRequest(ctx: *Context, prompt: []const TokenId, o: GenerationOptions, base_stop: []const TokenId) HandlerError!api.Request {
        if (prompt.len == 0) return ctx.fail(400, null, "the prompt is empty", .{});
        const context = ctx.app.engine.info().max_context_tokens;
        if (prompt.len >= context) {
            return ctx.fail(400, null, "This model's maximum context length is {d} tokens. However, your prompt has {d} tokens. Please reduce the length of the input.", .{ context, prompt.len });
        }
        const room: u32 = context - @as(u32, @intCast(prompt.len));
        if (o.max_tokens) |m| {
            if (m > room) return ctx.fail(400, "max_tokens", "This model's maximum context length is {d} tokens. However, you requested {d} output tokens and your prompt has {d} tokens. Please reduce the length of the input or max_tokens.", .{ context, m, prompt.len });
        }
        const stop_ids = try std.mem.concat(ctx.arena, TokenId, &.{ base_stop, o.stop_token_ids });
        return .{
            .prompt = prompt,
            .max_tokens = o.max_tokens orelse @min(ctx.app.config.default_max_tokens, room),
            .sampling = o.sampling,
            .stop_token_ids = stop_ids,
            .logprobs = o.logprobs,
            .top_logprobs = o.top_logprobs,
        };
    }

    // ---- simple endpoints ------------------------------------------------

    fn health(ctx: *Context) HandlerError!void {
        return ctx.response.send(200, "application/json", "");
    }

    fn models(ctx: *Context) HandlerError!void {
        var out: std.ArrayList(u8) = .empty;
        const a = ctx.arena;
        try out.appendSlice(a, "{\"object\":\"list\",\"data\":[{\"id\":");
        try json.writeString(a, &out, ctx.app.config.model_name);
        try out.print(a, ",\"object\":\"model\",\"created\":{d},\"owned_by\":\"gb10-engine\",\"root\":", .{ctx.now()});
        try json.writeString(a, &out, ctx.app.config.model_name);
        try out.print(a, ",\"parent\":null,\"max_model_len\":{d}}}]}}", .{ctx.app.engine.info().max_context_tokens});
        return ctx.sendJson(out.items);
    }

    fn metricsPage(ctx: *Context) HandlerError!void {
        const m = &ctx.app.metrics;
        var out: std.ArrayList(u8) = .empty;
        const a = ctx.arena;
        inline for (@typeInfo(Metrics).@"struct".field_names) |name| {
            const kind = if (comptime std.mem.endsWith(u8, name, "_total")) "counter" else "gauge";
            try out.print(a, "# TYPE inkling_{s} {s}\ninkling_{s} {d}\n", .{ name, kind, name, @field(m, name).load(.monotonic) });
        }
        return ctx.response.send(200, "text/plain; version=0.0.4; charset=utf-8", out.items);
    }

    /// The request fields that shape rendering and parsing. A top-level
    /// `reasoning_effort` wins over the one in `chat_template_kwargs`.
    fn templateInputs(ctx: *Context, body: Value) HandlerError!struct { effort: ?Value, kwargs: ?Value } {
        var effort = body.getNonNull("reasoning_effort");
        var kwargs_value: ?Value = null;
        if (body.getNonNull("chat_template_kwargs")) |kwargs| {
            if (kwargs != .object) return ctx.fail(400, "chat_template_kwargs", "chat_template_kwargs must be an object", .{});
            kwargs_value = kwargs;
            if (effort == null) effort = kwargs.get("reasoning_effort");
        }
        return .{ .effort = effort, .kwargs = kwargs_value };
    }

    fn renderPrompt(ctx: *Context, body: Value) HandlerError![]const TokenId {
        const messages = body.get("messages") orelse return ctx.fail(400, "messages", "messages is required", .{});
        const inputs = try ctx.templateInputs(body);
        var ids: std.ArrayList(TokenId) = .empty;
        var diag: chat_format.Diagnostic = .{};
        ctx.app.format.render(ctx.arena, ctx.app.tok, messages, .{
            .tools = body.get("tools"),
            .tool_choice = body.get("tool_choice"),
            .parallel_tool_calls = (try ctx.optBool(body, "parallel_tool_calls")) orelse true,
            .reasoning_effort = inputs.effort,
            .chat_template_kwargs = inputs.kwargs,
        }, &ids, &diag) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidRequest => return ctx.fail(400, null, "{s}", .{diag.message}),
        };
        return ids.items;
    }

    fn tokenize(ctx: *Context) HandlerError!void {
        const body = try ctx.parseBody();
        try ctx.checkModel(body);
        const a = ctx.arena;
        var ids: std.ArrayList(TokenId) = .empty;
        if (body.get("messages") != null) {
            try ids.appendSlice(a, try ctx.renderPrompt(body));
        } else if (body.getNonNull("prompt")) |p| {
            const text = p.asString() orelse return ctx.fail(400, "prompt", "prompt must be a string", .{});
            // add_special_tokens=false in the reference still recognises
            // special-token literals; there is no BOS to add either way.
            try ctx.app.tok.encodeWithSpecials(a, text, &ids);
        } else return ctx.fail(400, null, "either prompt or messages is required", .{});

        var out: std.ArrayList(u8) = .empty;
        try out.print(a, "{{\"count\":{d},\"max_model_len\":{d},\"tokens\":[", .{ ids.items.len, ctx.app.engine.info().max_context_tokens });
        for (ids.items, 0..) |id, i| try out.print(a, "{s}{d}", .{ if (i == 0) "" else ",", id });
        try out.appendSlice(a, "],\"token_strs\":");
        if ((try ctx.optBool(body, "return_token_strs")) orelse false) {
            try out.append(a, '[');
            var text: std.ArrayList(u8) = .empty;
            for (ids.items, 0..) |id, i| {
                if (i != 0) try out.append(a, ',');
                text.clearRetainingCapacity();
                try appendTokenString(a, &text, ctx.app.tok, id);
                try json.writeString(a, &out, text.items);
            }
            try out.append(a, ']');
        } else try out.appendSlice(a, "null");
        try out.append(a, '}');
        return ctx.sendJson(out.items);
    }

    fn detokenize(ctx: *Context) HandlerError!void {
        const body = try ctx.parseBody();
        try ctx.checkModel(body);
        const a = ctx.arena;
        const tokens = body.get("tokens") orelse return ctx.fail(400, "tokens", "tokens is required", .{});
        if (tokens != .array) return ctx.fail(400, "tokens", "tokens must be an array of integers", .{});
        var bytes: std.ArrayList(u8) = .empty;
        for (tokens.array) |t| {
            const n = t.asInt() orelse -1;
            if (n < 0 or n >= ctx.app.tok.vocabSize()) return ctx.fail(400, "tokens", "tokens must be valid token ids", .{});
            try bytes.appendSlice(a, ctx.app.tok.tokenBytes(@intCast(n)));
        }
        var text: std.ArrayList(u8) = .empty;
        try tk.appendLossyUtf8(a, &text, bytes.items);
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(a, "{\"prompt\":");
        try json.writeString(a, &out, text.items);
        try out.append(a, '}');
        return ctx.sendJson(out.items);
    }

    // ---- generation ------------------------------------------------------

    /// A request in flight on the engine. `deinit` cancels it if it is still
    /// running and waits until the engine has let go of it.
    const Generation = struct {
        ctx: *Context,
        request: api.Request,
        stream: api.Stream,
        submitted: bool = false,
        finish: ?api.Finish = null,
        consumed: u32 = 0,
        top_buf: [api.max_top_logprobs]api.TokenLogprob = undefined,

        fn start(g: *Generation) HandlerError!void {
            const app = g.ctx.app;
            app.engine.submit(&g.request, &g.stream) catch |err| switch (err) {
                error.Overloaded => return g.ctx.fail(503, null, "the server is overloaded, try again later", .{}),
                error.ShuttingDown => return g.ctx.fail(503, null, "the server is shutting down", .{}),
                error.OutOfMemory => return error.OutOfMemory,
            };
            g.submitted = true;
            Metrics.add(&app.metrics.requests_running, 1);
            Metrics.add(&app.metrics.prompt_tokens_total, g.request.prompt.len);
        }

        fn deinit(g: *Generation) void {
            const app = g.ctx.app;
            if (g.submitted) {
                if (g.finish == null) {
                    g.stream.cancel();
                    g.stream.waitFinished();
                    Metrics.add(&app.metrics.requests_cancelled_total, 1);
                }
                _ = app.metrics.requests_running.fetchSub(1, .monotonic);
                Metrics.add(&app.metrics.generation_tokens_total, g.consumed);
            }
            g.stream.deinit();
        }

        /// Next token, or null when the engine has finished (then
        /// `g.finish` is set). Fails when the client has gone away.
        fn next(g: *Generation) HandlerError!?api.Token {
            while (true) {
                const item = g.stream.next(poll_interval_ms, &g.top_buf) orelse {
                    if (g.ctx.response.clientGone()) return error.ClientDisconnected;
                    continue;
                };
                switch (item) {
                    .token => |t| {
                        g.consumed += 1;
                        // Tokens may arrive without pause; still notice a
                        // client that has left.
                        if (g.consumed % 32 == 0 and g.ctx.response.clientGone()) return error.ClientDisconnected;
                        return t;
                    },
                    .finished => |f| {
                        g.finish = f;
                        if (f.reason == .failed) return g.ctx.fail(500, null, "generation failed: {s}", .{f.message});
                        return null;
                    },
                }
            }
        }

        /// Stops generation early (stop string, foreign role token).
        fn stopEarly(g: *Generation) void {
            if (g.finish != null) return;
            g.stream.cancel();
            g.stream.waitFinished();
            g.finish = .{ .reason = .stop };
        }

        fn usage(g: *const Generation) api.Usage {
            return .{ .prompt_tokens = @intCast(g.request.prompt.len), .completion_tokens = g.consumed };
        }
    };

    fn logToken(ctx: *Context, list: *std.ArrayList(LoggedToken), t: api.Token) HandlerError!void {
        try list.append(ctx.arena, .{ .id = t.id, .logprob = t.logprob, .top = try ctx.arena.dupe(api.TokenLogprob, t.top) });
    }

    fn chatCompletions(ctx: *Context) HandlerError!void {
        const app = ctx.app;
        const a = ctx.arena;
        Metrics.add(&app.metrics.chat_requests_total, 1);
        const body = try ctx.parseBody();
        try ctx.checkModel(body);
        const o = try ctx.generationOptions(body, true);
        const prompt = try ctx.renderPrompt(body);

        // tool_choice "none" with tools present: tool blocks are ignored.
        const has_tools = if (body.getNonNull("tools")) |t| t == .array and t.array.len != 0 else false;
        const choice_none = if (body.getNonNull("tool_choice")) |c| c == .string and std.mem.eql(u8, c.string, "none") else false;

        var seed_bytes: [8]u8 = undefined;
        app.io.random(&seed_bytes);
        const inputs = try ctx.templateInputs(body);
        const parser = try app.format.createParser(app.gpa, app.tok, .{
            .stop = o.stop,
            .suppress_tool_calls = has_tools and choice_none,
            .id_seed = std.mem.readInt(u64, &seed_bytes, .little),
            .tools = body.getNonNull("tools"),
            .reasoning_effort = inputs.effort,
            .chat_template_kwargs = inputs.kwargs,
            .stream = o.stream,
        });
        defer parser.destroy();

        var gen: Generation = .{ .ctx = ctx, .request = try ctx.engineRequest(prompt, o, app.format.chatStopTokens()), .stream = .init(app.gpa, app.io) };
        defer gen.deinit();
        try gen.start();

        const id = try ctx.randomId("chatcmpl-");
        const created = ctx.now();
        var logged: std.ArrayList(LoggedToken) = .empty;
        var token_ids: std.ArrayList(TokenId) = .empty;
        var saw_tool_call = false;

        if (o.stream) {
            try ctx.response.startStream(200, "text/event-stream; charset=utf-8");
            var chunk: std.ArrayList(u8) = .empty;
            try chatChunkHead(ctx, &chunk, id, created);
            try chunk.appendSlice(a, "\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}]}\n\n");
            try ctx.response.writeChunk(chunk.items);

            var finished = false;
            while (!finished) {
                const delta = if (try gen.next()) |t| blk: {
                    if (o.logprobs) try ctx.logToken(&logged, t);
                    break :blk try parser.feed(t.id);
                } else blk: {
                    finished = true;
                    break :blk try parser.finish();
                };
                if (delta.tool_calls.len != 0) saw_tool_call = true;
                if (!delta.isEmpty()) {
                    chunk.clearRetainingCapacity();
                    try chatChunkHead(ctx, &chunk, id, created);
                    try chunk.appendSlice(a, "\"delta\":");
                    try writeDelta(a, &chunk, delta);
                    try chunk.appendSlice(a, ",\"logprobs\":");
                    try ctx.writeChatLogprobs(&chunk, o, logged.items);
                    logged.clearRetainingCapacity();
                    try chunk.appendSlice(a, ",\"finish_reason\":null}]}\n\n");
                    try ctx.response.writeChunk(chunk.items);
                }
                if (!finished and parser.done()) {
                    gen.stopEarly();
                    const tail = try parser.finish();
                    if (tail.tool_calls.len != 0) saw_tool_call = true;
                    if (!tail.isEmpty()) {
                        chunk.clearRetainingCapacity();
                        try chatChunkHead(ctx, &chunk, id, created);
                        try chunk.appendSlice(a, "\"delta\":");
                        try writeDelta(a, &chunk, tail);
                        try chunk.appendSlice(a, ",\"logprobs\":null,\"finish_reason\":null}]}\n\n");
                        try ctx.response.writeChunk(chunk.items);
                    }
                    finished = true;
                }
            }

            const reason = ctx.finishReason(&gen, saw_tool_call);
            chunk.clearRetainingCapacity();
            try chatChunkHead(ctx, &chunk, id, created);
            try chunk.appendSlice(a, "\"delta\":{},\"logprobs\":");
            // Tokens that produced no visible delta still report their logprobs.
            try ctx.writeChatLogprobs(&chunk, o, logged.items);
            try chunk.print(a, ",\"finish_reason\":\"{t}\",\"stop_reason\":null}}]}}\n\n", .{reason});
            if (o.include_usage) {
                try chunk.appendSlice(a, "data: {\"id\":");
                try json.writeString(a, &chunk, id);
                try chunk.print(a, ",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
                try json.writeString(a, &chunk, app.config.model_name);
                try chunk.appendSlice(a, ",\"choices\":[],\"usage\":");
                try writeUsage(a, &chunk, gen.usage(), parser.reasoningTokens());
                try chunk.appendSlice(a, "}\n\n");
            }
            try chunk.appendSlice(a, "data: [DONE]\n\n");
            try ctx.response.writeChunk(chunk.items);
            return ctx.response.endStream();
        }

        var acc = parse.Accumulator.init(a);
        while (try gen.next()) |t| {
            if (o.logprobs) try ctx.logToken(&logged, t);
            if (o.return_token_ids) try token_ids.append(a, t.id);
            try acc.add(try parser.feed(t.id));
            if (parser.done()) {
                gen.stopEarly();
                break;
            }
        }
        try acc.add(try parser.finish());
        const calls = try acc.toolCalls();
        const reason = ctx.finishReason(&gen, calls.len != 0);

        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(a, "{\"id\":");
        try json.writeString(a, &out, id);
        try out.print(a, ",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{created});
        try json.writeString(a, &out, app.config.model_name);
        try out.appendSlice(a, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        try writeStringOrNull(a, &out, acc.content.items);
        try out.appendSlice(a, ",\"refusal\":null,\"reasoning_content\":");
        try writeStringOrNull(a, &out, acc.reasoning.items);
        try out.appendSlice(a, ",\"reasoning\":");
        try writeStringOrNull(a, &out, acc.reasoning.items);
        try out.appendSlice(a, ",\"tool_calls\":[");
        for (calls, 0..) |c, i| {
            if (i != 0) try out.append(a, ',');
            try out.appendSlice(a, "{\"id\":");
            try json.writeString(a, &out, c.id);
            try out.appendSlice(a, ",\"type\":\"function\",\"function\":{\"name\":");
            try json.writeString(a, &out, c.name);
            try out.appendSlice(a, ",\"arguments\":");
            try json.writeString(a, &out, c.arguments);
            try out.appendSlice(a, "}}");
        }
        try out.appendSlice(a, "]},\"logprobs\":");
        try ctx.writeChatLogprobs(&out, o, logged.items);
        try out.print(a, ",\"finish_reason\":\"{t}\",\"stop_reason\":null", .{reason});
        if (o.return_token_ids) {
            try out.appendSlice(a, ",\"token_ids\":");
            try writeIds(a, &out, token_ids.items);
        }
        try out.appendSlice(a, "}],\"usage\":");
        try writeUsage(a, &out, gen.usage(), parser.reasoningTokens());
        if (o.return_token_ids) {
            try out.appendSlice(a, ",\"prompt_token_ids\":");
            try writeIds(a, &out, prompt);
        }
        try out.append(a, '}');
        return ctx.sendJson(out.items);
    }

    fn finishReason(ctx: *Context, gen: *const Generation, has_tool_calls: bool) FinishReason {
        const m = &ctx.app.metrics;
        const engine_reason = if (gen.finish) |f| f.reason else .stop;
        // A cut-off response reports "length" even if it contains tool calls.
        if (engine_reason == .length) {
            Metrics.add(&m.finished_length_total, 1);
            return .length;
        }
        if (has_tool_calls) {
            Metrics.add(&m.finished_tool_calls_total, 1);
            return .tool_calls;
        }
        Metrics.add(&m.finished_stop_total, 1);
        return .stop;
    }

    /// `data: {"id":…,"object":"chat.completion.chunk",…,"choices":[{"index":0,`
    fn chatChunkHead(ctx: *Context, out: *std.ArrayList(u8), id: []const u8, created: i64) HandlerError!void {
        const a = ctx.arena;
        try out.appendSlice(a, "data: {\"id\":");
        try json.writeString(a, out, id);
        try out.print(a, ",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
        try json.writeString(a, out, ctx.app.config.model_name);
        try out.appendSlice(a, ",\"choices\":[{\"index\":0,");
    }

    /// `null`, or `{"content":[{token, logprob, bytes, top_logprobs}, …]}`.
    fn writeChatLogprobs(ctx: *Context, out: *std.ArrayList(u8), o: GenerationOptions, tokens: []const LoggedToken) HandlerError!void {
        const a = ctx.arena;
        if (!o.logprobs or tokens.len == 0) return out.appendSlice(a, "null");
        try out.appendSlice(a, "{\"content\":[");
        for (tokens, 0..) |t, i| {
            if (i != 0) try out.append(a, ',');
            try out.append(a, '{');
            try ctx.writeLogprobEntry(out, o, t.id, t.logprob);
            try out.appendSlice(a, ",\"top_logprobs\":[");
            for (t.top, 0..) |alt, k| {
                if (k != 0) try out.append(a, ',');
                try out.append(a, '{');
                try ctx.writeLogprobEntry(out, o, alt.id, alt.logprob);
                try out.append(a, '}');
            }
            try out.appendSlice(a, "]}");
        }
        try out.appendSlice(a, "]}");
    }

    /// `"token":…,"logprob":…,"bytes":[…]` for one token.
    fn writeLogprobEntry(ctx: *Context, out: *std.ArrayList(u8), o: GenerationOptions, id: TokenId, logprob: f32) HandlerError!void {
        const a = ctx.arena;
        const bytes = ctx.app.tok.tokenBytes(id);
        try out.appendSlice(a, "\"token\":");
        try ctx.writeTokenName(out, o, id);
        try out.print(a, ",\"logprob\":{d},\"bytes\":[", .{finiteLogprob(logprob)});
        for (bytes, 0..) |b, i| try out.print(a, "{s}{d}", .{ if (i == 0) "" else ",", b });
        try out.append(a, ']');
    }

    /// A token as the API names it: its text, or `token_id:N` on request.
    fn writeTokenName(ctx: *Context, out: *std.ArrayList(u8), o: GenerationOptions, id: TokenId) HandlerError!void {
        const a = ctx.arena;
        if (o.tokens_as_ids) return out.print(a, "\"token_id:{d}\"", .{id});
        var text: std.ArrayList(u8) = .empty;
        try tk.appendLossyUtf8(a, &text, ctx.app.tok.tokenBytes(id));
        try json.writeString(a, out, text.items);
    }

    fn completions(ctx: *Context) HandlerError!void {
        const app = ctx.app;
        const a = ctx.arena;
        Metrics.add(&app.metrics.completion_requests_total, 1);
        const body = try ctx.parseBody();
        try ctx.checkModel(body);
        const o = try ctx.generationOptions(body, false);

        var prompt: std.ArrayList(TokenId) = .empty;
        const p = body.getNonNull("prompt") orelse return ctx.fail(400, "prompt", "prompt is required", .{});
        switch (p) {
            .string => |s| try app.tok.encodeWithSpecials(a, s, &prompt),
            .array => |items| {
                if (items.len == 1 and items[0] == .string) {
                    try app.tok.encodeWithSpecials(a, items[0].string, &prompt);
                } else for (items) |item| {
                    const n = item.asInt() orelse return ctx.fail(400, "prompt", "prompt must be a string, a list with one string, or a list of token ids", .{});
                    if (n < 0 or n >= app.tok.vocabSize()) return ctx.fail(400, "prompt", "prompt contains an invalid token id", .{});
                    try prompt.append(a, @intCast(n));
                }
            },
            else => return ctx.fail(400, "prompt", "prompt must be a string, a list with one string, or a list of token ids", .{}),
        }

        var gen: Generation = .{ .ctx = ctx, .request = try ctx.engineRequest(prompt.items, o, app.format.completionStopTokens()), .stream = .init(app.gpa, app.io) };
        defer gen.deinit();
        try gen.start();

        const id = try ctx.randomId("cmpl-");
        const created = ctx.now();
        var decoder = tk.StreamDecoder.init(app.tok);
        var stop_filter = tk.StopFilter.init(app.gpa, o.stop);
        defer stop_filter.deinit();
        var logged: std.ArrayList(LoggedToken) = .empty;
        var token_ids: std.ArrayList(TokenId) = .empty;
        var text: std.ArrayList(u8) = .empty;
        var piece: std.ArrayList(u8) = .empty;
        var released: std.ArrayList(u8) = .empty;
        var chunk: std.ArrayList(u8) = .empty;
        // Byte offset of the text reported so far, for legacy logprobs.
        var text_offset: usize = 0;

        if (o.stream) try ctx.response.startStream(200, "text/event-stream; charset=utf-8");
        var finished = false;
        while (!finished) {
            piece.clearRetainingCapacity();
            released.clearRetainingCapacity();
            var stopped = false;
            if (try gen.next()) |t| {
                if (o.logprobs) try ctx.logToken(&logged, t);
                if (o.return_token_ids) try token_ids.append(a, t.id);
                if (!(o.skip_special_tokens and app.tok.isSpecial(t.id))) try decoder.feed(a, t.id, &piece);
                stopped = try stop_filter.feed(a, piece.items, &released);
            } else {
                finished = true;
                try decoder.flush(a, &piece);
                stopped = try stop_filter.feed(a, piece.items, &released);
                if (!stopped) try stop_filter.flush(a, &released);
            }
            if (stopped) {
                gen.stopEarly();
                finished = true;
            }
            if (o.stream) {
                if (released.items.len != 0 or (o.logprobs and logged.items.len != 0 and finished)) {
                    chunk.clearRetainingCapacity();
                    try ctx.completionChunkHead(&chunk, id, created);
                    try json.writeString(a, &chunk, released.items);
                    try chunk.appendSlice(a, ",\"logprobs\":");
                    try ctx.writeLegacyLogprobs(&chunk, o, logged.items, &text_offset);
                    logged.clearRetainingCapacity();
                    try chunk.appendSlice(a, ",\"finish_reason\":null}]}\n\n");
                    try ctx.response.writeChunk(chunk.items);
                }
            } else try text.appendSlice(a, released.items);
        }
        const reason = ctx.finishReason(&gen, false);

        if (o.stream) {
            chunk.clearRetainingCapacity();
            try ctx.completionChunkHead(&chunk, id, created);
            try chunk.print(a, "\"\",\"logprobs\":null,\"finish_reason\":\"{t}\",\"stop_reason\":null}}]}}\n\n", .{reason});
            if (o.include_usage) {
                try chunk.appendSlice(a, "data: {\"id\":");
                try json.writeString(a, &chunk, id);
                try chunk.print(a, ",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created});
                try json.writeString(a, &chunk, app.config.model_name);
                try chunk.appendSlice(a, ",\"choices\":[],\"usage\":");
                try writeUsage(a, &chunk, gen.usage(), null);
                try chunk.appendSlice(a, "}\n\n");
            }
            try chunk.appendSlice(a, "data: [DONE]\n\n");
            try ctx.response.writeChunk(chunk.items);
            return ctx.response.endStream();
        }

        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(a, "{\"id\":");
        try json.writeString(a, &out, id);
        try out.print(a, ",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created});
        try json.writeString(a, &out, app.config.model_name);
        try out.appendSlice(a, ",\"choices\":[{\"index\":0,\"text\":");
        try json.writeString(a, &out, text.items);
        try out.appendSlice(a, ",\"logprobs\":");
        try ctx.writeLegacyLogprobs(&out, o, logged.items, &text_offset);
        try out.print(a, ",\"finish_reason\":\"{t}\",\"stop_reason\":null", .{reason});
        if (o.return_token_ids) {
            try out.appendSlice(a, ",\"token_ids\":");
            try writeIds(a, &out, token_ids.items);
            try out.appendSlice(a, ",\"prompt_token_ids\":");
            try writeIds(a, &out, prompt.items);
        }
        try out.appendSlice(a, "}],\"usage\":");
        try writeUsage(a, &out, gen.usage(), null);
        try out.append(a, '}');
        return ctx.sendJson(out.items);
    }

    /// `data: {…,"object":"text_completion",…,"choices":[{"index":0,"text":`
    fn completionChunkHead(ctx: *Context, out: *std.ArrayList(u8), id: []const u8, created: i64) HandlerError!void {
        const a = ctx.arena;
        try out.appendSlice(a, "data: {\"id\":");
        try json.writeString(a, out, id);
        try out.print(a, ",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created});
        try json.writeString(a, out, ctx.app.config.model_name);
        try out.appendSlice(a, ",\"choices\":[{\"index\":0,\"text\":");
    }

    /// Legacy completions logprobs: parallel arrays `tokens`,
    /// `token_logprobs`, `top_logprobs` (one object per token) and
    /// `text_offset`.
    fn writeLegacyLogprobs(ctx: *Context, out: *std.ArrayList(u8), o: GenerationOptions, tokens: []const LoggedToken, text_offset: *usize) HandlerError!void {
        const a = ctx.arena;
        if (!o.logprobs or tokens.len == 0) return out.appendSlice(a, "null");
        try out.appendSlice(a, "{\"tokens\":[");
        for (tokens, 0..) |t, i| {
            if (i != 0) try out.append(a, ',');
            try ctx.writeTokenName(out, o, t.id);
        }
        try out.appendSlice(a, "],\"token_logprobs\":[");
        for (tokens, 0..) |t, i| try out.print(a, "{s}{d}", .{ if (i == 0) "" else ",", finiteLogprob(t.logprob) });
        try out.appendSlice(a, "],\"top_logprobs\":[");
        for (tokens, 0..) |t, i| {
            if (i != 0) try out.append(a, ',');
            try out.append(a, '{');
            for (t.top, 0..) |alt, k| {
                if (k != 0) try out.append(a, ',');
                try ctx.writeTokenName(out, o, alt.id);
                try out.print(a, ":{d}", .{finiteLogprob(alt.logprob)});
            }
            try out.append(a, '}');
        }
        try out.appendSlice(a, "],\"text_offset\":[");
        for (tokens, 0..) |t, i| {
            try out.print(a, "{s}{d}", .{ if (i == 0) "" else ",", text_offset.* });
            if (!(o.skip_special_tokens and ctx.app.tok.isSpecial(t.id))) text_offset.* += ctx.app.tok.tokenBytes(t.id).len;
        }
        try out.appendSlice(a, "]}");
    }
};

/// JSON has no infinities; an impossible token is reported as very unlikely.
fn finiteLogprob(lp: f32) f64 {
    if (std.math.isNan(lp)) return -9999.0;
    return @max(@as(f64, lp), -9999.0);
}

fn writeStringOrNull(a: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    if (s.len == 0) return out.appendSlice(a, "null");
    return json.writeString(a, out, s);
}

fn writeIds(a: Allocator, out: *std.ArrayList(u8), ids: []const TokenId) Allocator.Error!void {
    try out.append(a, '[');
    for (ids, 0..) |id, i| try out.print(a, "{s}{d}", .{ if (i == 0) "" else ",", id });
    try out.append(a, ']');
}

fn writeUsage(a: Allocator, out: *std.ArrayList(u8), usage: api.Usage, reasoning_tokens: ?usize) Allocator.Error!void {
    try out.print(a, "{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}", .{
        usage.prompt_tokens, usage.completion_tokens, usage.prompt_tokens + usage.completion_tokens,
    });
    if (reasoning_tokens) |n| try out.print(a, ",\"completion_tokens_details\":{{\"reasoning_tokens\":{d}}}", .{n});
    try out.append(a, '}');
}

/// A chat delta object. Reasoning is sent under both names clients look for.
fn writeDelta(a: Allocator, out: *std.ArrayList(u8), d: parse.Delta) Allocator.Error!void {
    try out.append(a, '{');
    var first = true;
    if (d.reasoning.len != 0) {
        try out.appendSlice(a, "\"reasoning_content\":");
        try json.writeString(a, out, d.reasoning);
        try out.appendSlice(a, ",\"reasoning\":");
        try json.writeString(a, out, d.reasoning);
        first = false;
    }
    if (d.content.len != 0) {
        if (!first) try out.append(a, ',');
        try out.appendSlice(a, "\"content\":");
        try json.writeString(a, out, d.content);
        first = false;
    }
    if (d.tool_calls.len != 0) {
        if (!first) try out.append(a, ',');
        try out.appendSlice(a, "\"tool_calls\":[");
        for (d.tool_calls, 0..) |tc, i| {
            if (i != 0) try out.append(a, ',');
            try out.print(a, "{{\"index\":{d}", .{tc.index});
            if (tc.id) |id| {
                try out.appendSlice(a, ",\"id\":");
                try json.writeString(a, out, id);
                try out.appendSlice(a, ",\"type\":\"function\"");
            }
            try out.appendSlice(a, ",\"function\":{");
            if (tc.name) |name| {
                try out.appendSlice(a, "\"name\":");
                try json.writeString(a, out, name);
                try out.append(a, ',');
            }
            try out.appendSlice(a, "\"arguments\":");
            try json.writeString(a, out, tc.arguments);
            try out.appendSlice(a, "}}");
        }
        try out.append(a, ']');
    }
    try out.append(a, '}');
}

/// The token as a byte-level BPE vocabulary string, the way the reference's
/// `token_strs` spell it: printable Latin-1 bytes stand for themselves, every
/// other byte is shifted into U+0100 and above (space becomes "Ġ").
fn appendTokenString(a: Allocator, out: *std.ArrayList(u8), tok: *const Tokenizer, id: TokenId) Allocator.Error!void {
    const bytes = tok.tokenBytes(id);
    if (tok.isSpecial(id)) return out.appendSlice(a, bytes);
    for (bytes) |b| {
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(byte_level_alphabet[b], &buf) catch unreachable;
        try out.appendSlice(a, buf[0..n]);
    }
}

const byte_level_alphabet: [256]u21 = blk: {
    var table: [256]u21 = undefined;
    var shifted: u21 = 0;
    for (&table, 0..) |*cp, b| {
        const printable = (b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE and b <= 0xFF);
        if (printable) {
            cp.* = b;
        } else {
            cp.* = 256 + shifted;
            shifted += 1;
        }
    }
    break :blk table;
};

// ---------------------------------------------------------------------------
// Tests: the whole stack in one process, with the fake engine replaying
// outputs recorded from the reference server.

const support = @import("test_support.zig");
const fake_scripts = @import("fake_scripts.zig");

const TestServer = struct {
    fake: *api.FakeEngine,
    app: *App,
    server: *http.Server,
    thread: std.Thread,

    fn start(options: api.FakeEngine.Options) !TestServer {
        const gpa = std.testing.allocator;
        const io = std.testing.io;
        const tok = try support.tokenizer();
        const fake = try api.FakeEngine.create(gpa, io, options);
        errdefer fake.destroy();
        const app = try gpa.create(App);
        errdefer gpa.destroy(app);
        app.* = .{ .gpa = gpa, .io = io, .tok = tok, .engine = fake.engine(), .config = .{} };
        const server = try http.Server.listen(gpa, io, .{ .ip4 = .loopback(0) }, app.handler(), .{});
        const thread = try std.Thread.spawn(.{}, http.Server.serve, .{server});
        return .{ .fake = fake, .app = app, .server = server, .thread = thread };
    }

    fn stop(t: *TestServer) void {
        t.server.stop();
        t.thread.join();
        t.server.destroy();
        t.fake.destroy();
        std.testing.allocator.destroy(t.app);
    }

    /// Sends one request on a fresh connection and returns the raw response
    /// (status line, headers, body), allocated from `arena`.
    fn exchange(t: *TestServer, arena: Allocator, method: []const u8, path: []const u8, body: []const u8) ![]const u8 {
        const io = std.testing.io;
        var address: Io.net.IpAddress = .{ .ip4 = .loopback(t.server.port()) };
        const stream = try address.connect(io, .{ .mode = .stream });
        defer stream.close(io);
        var wbuf: [1024]u8 = undefined;
        var w = stream.writer(io, &wbuf);
        try w.interface.print("{s} {s} HTTP/1.1\r\nHost: test\r\nConnection: close\r\nContent-Length: {d}\r\n\r\n", .{ method, path, body.len });
        try w.interface.writeAll(body);
        try w.interface.flush();
        var rbuf: [4096]u8 = undefined;
        var r = stream.reader(io, &rbuf);
        return r.interface.allocRemaining(arena, .limited(16 << 20));
    }

    /// POSTs JSON and returns the parsed JSON body of the response.
    fn postJson(t: *TestServer, arena: Allocator, path: []const u8, body: []const u8, expected_status: []const u8) !Value {
        const raw = try t.exchange(arena, "POST", path, body);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 "));
        try std.testing.expectEqualStrings(expected_status, raw[9..12]);
        const body_at = std.mem.indexOf(u8, raw, "\r\n\r\n").? + 4;
        return json.parse(arena, raw[body_at..]);
    }
};

test "chat completions against the fake engine" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var t = try TestServer.start(.{ .scripts = &fake_scripts.all });
    defer t.stop();

    // Reasoning followed by text.
    {
        const r = try t.postJson(arena, "/v1/chat/completions", "{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 * 3?\"}]}", "200");
        const choice = r.get("choices").?.array[0];
        const message = choice.get("message").?;
        try std.testing.expectEqualStrings("51", message.get("content").?.string);
        try std.testing.expectEqualStrings("The user wants just the number. 17*3 = 51. Need answer only. Ensure no extra text.", message.get("reasoning_content").?.string);
        try std.testing.expectEqualStrings(message.get("reasoning_content").?.string, message.get("reasoning").?.string);
        try std.testing.expectEqualStrings("stop", choice.get("finish_reason").?.string);
        const usage = r.get("usage").?;
        try std.testing.expectEqual(@as(i64, 32), usage.get("completion_tokens").?.asInt().?);
        try std.testing.expectEqual(@as(i64, 24), usage.get("completion_tokens_details").?.get("reasoning_tokens").?.asInt().?);
        try std.testing.expectEqual(usage.get("total_tokens").?.asInt().?, usage.get("prompt_tokens").?.asInt().? + 32);
    }
    // Tool call (script 1).
    {
        const r = try t.postJson(arena, "/v1/chat/completions", "{\"seed\":1,\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]}", "200");
        const choice = r.get("choices").?.array[0];
        const call = choice.get("message").?.get("tool_calls").?.array[0];
        try std.testing.expectEqualStrings("tool_calls", choice.get("finish_reason").?.string);
        try std.testing.expectEqualStrings("get_weather", call.get("function").?.get("name").?.string);
        try std.testing.expectEqualStrings("{\"city\":\"Paris\",\"unit\":\"celsius\"}", call.get("function").?.get("arguments").?.string);
        try std.testing.expect(std.mem.startsWith(u8, call.get("id").?.string, "chatcmpl-tool-"));
        try std.testing.expectEqual(@as(usize, 30), call.get("id").?.string.len);
        try std.testing.expect(choice.get("message").?.get("content").? == .null);
    }
    // Streaming: chunk format, both reasoning names, usage chunk, terminator.
    {
        const raw = try t.exchange(arena, "POST", "/v1/chat/completions", "{\"seed\":2,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}");
        try std.testing.expect(std.mem.indexOf(u8, raw, "Content-Type: text/event-stream") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"object\":\"chat.completion.chunk\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"delta\":{\"role\":\"assistant\",\"content\":\"\"}") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"delta\":{\"reasoning_content\":\"The\",\"reasoning\":\"The\"}") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"delta\":{\"content\":\"Sch\"}") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"delta\":{},\"logprobs\":null,\"finish_reason\":\"stop\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":75,\"total_tokens\":91,\"completion_tokens_details\":{\"reasoning_tokens\":61}}") != null);
        try std.testing.expect(std.mem.endsWith(u8, raw, "data: [DONE]\n\n\r\n0\r\n\r\n"));
    }
    // max_tokens, logprobs.
    {
        const r = try t.postJson(arena, "/v1/chat/completions", "{\"max_tokens\":4,\"logprobs\":true,\"top_logprobs\":2,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", "200");
        const choice = r.get("choices").?.array[0];
        try std.testing.expectEqualStrings("length", choice.get("finish_reason").?.string);
        const entries = choice.get("logprobs").?.get("content").?.array;
        try std.testing.expectEqual(@as(usize, 4), entries.len);
        try std.testing.expectEqualStrings("<|message_model|>", entries[0].get("token").?.string);
        try std.testing.expectEqual(@as(usize, 2), entries[0].get("top_logprobs").?.array.len);
    }
    // Rejections.
    for ([_][2][]const u8{
        .{ "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"n\":2}", "400" },
        .{ "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"response_format\":{\"type\":\"json_object\"}}", "400" },
        .{ "{\"model\":\"other\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", "404" },
        .{ "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:,\"}}]}]}", "400" },
        .{ "{\"messages\":\"nope\"}", "400" },
        .{ "not json", "400" },
    }) |case| {
        const r = try t.postJson(arena, "/v1/chat/completions", case[0], case[1]);
        const err = r.get("error").?;
        try std.testing.expect(err.get("message").?.string.len != 0);
        try std.testing.expectEqualStrings(case[1], err.get("code").?.int);
    }
}

test "completions, tokenize, detokenize, models, metrics" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var t = try TestServer.start(.{ .scripts = &fake_scripts.all });
    defer t.stop();

    var r = try t.postJson(arena, "/v1/completions", "{\"prompt\":\"<|message_user|><|content_text|>Hi<|end_message|>\",\"stop\":[\" Need\"]}", "200");
    try std.testing.expectEqualStrings("The user wants just the number. 17*3 = 51.", r.get("choices").?.array[0].get("text").?.string);
    try std.testing.expectEqualStrings("stop", r.get("choices").?.array[0].get("finish_reason").?.string);
    try std.testing.expectEqual(@as(i64, 4), r.get("usage").?.get("prompt_tokens").?.asInt().?);

    r = try t.postJson(arena, "/tokenize", "{\"prompt\":\"Hi <|end_message|> there\",\"return_token_strs\":true}", "200");
    try std.testing.expectEqual(@as(i64, 4), r.get("count").?.asInt().?);
    try std.testing.expectEqualStrings("200010", r.get("tokens").?.array[2].int);
    try std.testing.expectEqualStrings("Ġthere", r.get("token_strs").?.array[3].string);

    r = try t.postJson(arena, "/tokenize", "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}}", "200");
    try std.testing.expectEqual(@as(i64, 16), r.get("count").?.asInt().?);

    r = try t.postJson(arena, "/detokenize", "{\"tokens\":[4896,220,200010,150102]}", "200");
    try std.testing.expectEqualStrings("Hi <|end_message|> there", r.get("prompt").?.string);

    var raw = try t.exchange(arena, "GET", "/v1/models", "");
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"id\":\"inkling-2-mini\"") != null);
    raw = try t.exchange(arena, "GET", "/health", "");
    try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200 "));
    raw = try t.exchange(arena, "GET", "/metrics", "");
    try std.testing.expect(std.mem.indexOf(u8, raw, "inkling_completion_requests_total 1\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, raw, "inkling_requests_running 0\n") != null);
    raw = try t.exchange(arena, "GET", "/v1/chat/completions", "");
    try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 405 "));
}

test "a client that disconnects cancels its engine request" {
    const io = std.testing.io;
    // An endless script: only cancellation ends the request.
    const script = [_]TokenId{ special.message_model, special.content_text, 4896, 220 };
    var t = try TestServer.start(.{ .scripts = &.{&script}, .delay_ms = 2, .loop = true });
    defer t.stop();

    for ([_][]const u8{ "true", "false" }) |streaming| {
        var address: Io.net.IpAddress = .{ .ip4 = .loopback(t.server.port()) };
        const stream = try address.connect(io, .{ .mode = .stream });
        var body_buf: [200]u8 = undefined;
        const body = try std.fmt.bufPrint(&body_buf, "{{\"stream\":{s},\"max_tokens\":200000,\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}]}}", .{streaming});
        var wbuf: [512]u8 = undefined;
        var w = stream.writer(io, &wbuf);
        try w.interface.print("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        try w.interface.flush();

        // Wait until the request is running on the engine, then hang up.
        var waited: u32 = 0;
        while (t.app.metrics.requests_running.load(.monotonic) == 0) : (waited += 1) {
            try std.testing.expect(waited < 2000);
            try io.sleep(.fromMilliseconds(2), .awake);
        }
        stream.close(io);
        waited = 0;
        while (t.app.metrics.requests_running.load(.monotonic) != 0) : (waited += 1) {
            try std.testing.expect(waited < 2000);
            try io.sleep(.fromMilliseconds(2), .awake);
        }
    }
    try std.testing.expectEqual(@as(u64, 2), t.app.metrics.requests_cancelled_total.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 2), t.fake.cancelled.load(.monotonic));
}
