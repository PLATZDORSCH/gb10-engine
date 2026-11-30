//! Chat rendering: OpenAI-style messages and tools to Inkling-2 prompt token
//! ids. Mirrors the reference renderer (`render_inkling2_messages`): the
//! prompt is a sequence of blocks
//!
//!   role_token [author] kind_token text <|end_message|>
//!
//! where author and text are encoded as plain text (special-token literals in
//! them never become special tokens). No generation prompt is appended; the
//! model opens its own turn.
const std = @import("std");
const Allocator = std.mem.Allocator;
const json = @import("../json_canon.zig");
const Value = json.Value;
const tk = @import("../tokenizer/tokenizer.zig");
const Tokenizer = tk.Tokenizer;
const TokenId = tk.TokenId;
const special = tk.special;

pub const Error = error{ InvalidRequest, OutOfMemory };

pub const Options = struct {
    /// The request's `tools` array, if any.
    tools: ?Value = null,
    /// The request's `tool_choice` (string or object), if any.
    tool_choice: ?Value = null,
    parallel_tool_calls: bool = true,
    /// The request's reasoning effort: a name, a number, a numeric string,
    /// or null for the default.
    reasoning_effort: ?Value = null,
};

/// Receives a human-readable reason when rendering fails with
/// `error.InvalidRequest`.
pub const Diagnostic = struct {
    message: []const u8 = "invalid request",
};

pub const default_reasoning_effort: f64 = 0.9;
const max_reasoning_effort: f64 = 0.99;

const Kind = enum { text, thinking, tool_error, xml, invoke_tool_json };

fn kindToken(kind: Kind) TokenId {
    return switch (kind) {
        .text => special.content_text,
        .thinking => special.content_thinking,
        .tool_error => special.content_tool_error,
        .xml => special.content_xml,
        .invoke_tool_json => special.content_invoke_tool_json,
    };
}

const Role = enum { user, assistant, system, tool };

fn roleToken(role: Role) TokenId {
    return switch (role) {
        .user => special.message_user,
        .assistant => special.message_model,
        .system => special.message_system,
        .tool => special.message_tool,
    };
}

const Block = struct { kind: Kind, text: []const u8, author: ?[]const u8 = null };

const ToolChoice = union(enum) {
    auto,
    none,
    required,
    /// A string the reference does not know: tools are declared, no instruction.
    other,
    named: []const u8,
};

const Renderer = struct {
    arena: Allocator,
    tok: *const Tokenizer,
    out: *std.ArrayList(TokenId),
    diag: *Diagnostic,
    /// Tool call id to function name, filled while assistant turns are rendered.
    call_names: std.StringHashMapUnmanaged([]const u8) = .empty,

    fn fail(r: *Renderer, comptime fmt: []const u8, args: anytype) Error {
        r.diag.message = std.fmt.allocPrint(r.arena, fmt, args) catch "invalid request";
        return error.InvalidRequest;
    }

    fn appendBlock(r: *Renderer, role: Role, kind: Kind, text: []const u8, author: ?[]const u8) Error!void {
        try r.out.append(r.arena, roleToken(role));
        if (author) |a| {
            if (a.len != 0) try r.tok.encodeText(r.arena, a, r.out);
        }
        try r.out.append(r.arena, kindToken(kind));
        try r.tok.encodeText(r.arena, text, r.out);
        try r.out.append(r.arena, special.end_message);
    }

    /// `value or ""` for a part's text field: falsy values are the empty
    /// string, anything else must be a string.
    fn textOrEmpty(r: *Renderer, value: ?Value) Error![]const u8 {
        const v = value orelse return "";
        if (!v.truthy()) return "";
        return v.asString() orelse r.fail("content part text must be a string", .{});
    }

    /// One block per content part.
    fn contentBlocks(r: *Renderer, content: ?Value, blocks: *std.ArrayList(Block)) Error!void {
        const c = content orelse return;
        switch (c) {
            .null => return,
            .string => |s| try blocks.append(r.arena, .{ .kind = .text, .text = s }),
            .array => |parts| for (parts) |part| {
                switch (part) {
                    .string => |s| try blocks.append(r.arena, .{ .kind = .text, .text = s }),
                    .object => {
                        const ptype: ?[]const u8 = if (part.getNonNull("type")) |t|
                            (t.asString() orelse return r.fail("unsupported Inkling2 content part type", .{}))
                        else
                            null;
                        if (ptype == null or eql(ptype.?, "text")) {
                            try blocks.append(r.arena, .{ .kind = .text, .text = try r.textOrEmpty(part.get("text")) });
                        } else if (eql(ptype.?, "thinking")) {
                            try blocks.append(r.arena, .{ .kind = .thinking, .text = try r.textOrEmpty(part.get("thinking")) });
                        } else if (eql(ptype.?, "tool_error")) {
                            try blocks.append(r.arena, .{ .kind = .tool_error, .text = try r.textOrEmpty(part.get("text")) });
                        } else if (eql(ptype.?, "image") or eql(ptype.?, "input_image") or eql(ptype.?, "image_url")) {
                            return r.fail("image content parts are not supported by this server", .{});
                        } else {
                            return r.fail("unsupported Inkling2 content part type: '{s}'", .{ptype.?});
                        }
                    },
                    else => return r.fail("content part must be a string or an object", .{}),
                }
            },
            else => return r.fail("message content must be a string or a sequence of parts", .{}),
        }
    }

    /// Blocks of an assistant turn: reasoning, content parts, tool calls.
    fn assistantBlocks(r: *Renderer, message: Value, content_in: ?Value, blocks: *std.ArrayList(Block)) Error!void {
        var reasoning = message.getNonNull("reasoning");
        if (reasoning == null) reasoning = message.getNonNull("reasoning_content");
        if (reasoning) |v| {
            if (v != .string) return r.fail("assistant reasoning_content must be a string", .{});
        }
        const reasoning_text: []const u8 = if (reasoning) |v| v.string else "";

        const tool_calls: []const Value = blk: {
            const v = message.get("tool_calls") orelse break :blk &.{};
            if (!v.truthy()) break :blk &.{};
            if (v != .array) return r.fail("tool_calls must be an array", .{});
            break :blk v.array;
        };

        var content = content_in;
        if (content) |c| {
            // An empty string next to tool calls or reasoning is no block at all.
            if (c == .string and c.string.len == 0 and (tool_calls.len != 0 or reasoning_text.len != 0)) content = null;
        }

        if (reasoning_text.len != 0) try blocks.append(r.arena, .{ .kind = .thinking, .text = reasoning_text });
        try r.contentBlocks(content, blocks);

        for (tool_calls) |call| {
            if (call != .object) return r.fail("tool call must be an object", .{});
            const function: Value = call.get("function") orelse .{ .object = &.{} };
            if (function != .object) return r.fail("tool call function must be an object", .{});
            const name = function.getOrNull("name").asString() orelse
                return r.fail("tool call function name must be a string", .{});

            var args: Value = .{ .object = &.{} };
            if (function.get("arguments")) |raw| {
                if (raw.truthy()) {
                    if (raw == .string) {
                        if (std.mem.trim(u8, raw.string, &std.ascii.whitespace).len != 0) {
                            args = json.parse(r.arena, raw.string) catch |err| switch (err) {
                                error.OutOfMemory => return error.OutOfMemory,
                                error.InvalidJson => return r.fail("tool call function arguments are not valid JSON", .{}),
                            };
                        }
                    } else args = raw;
                }
            }
            if (args != .object) return r.fail("tool call function arguments must decode to an object", .{});

            if (call.get("id")) |id| {
                if (id.truthy()) try r.call_names.put(r.arena, try r.scalarText(id), name);
            }

            // Top-level argument keys are sorted; nested objects keep their order.
            const members = try r.arena.dupe(json.Member, args.object);
            std.mem.sort(json.Member, members, {}, json.memberLess);
            var text: std.ArrayList(u8) = .empty;
            try text.appendSlice(r.arena, "{\"name\":");
            try json.writeString(r.arena, &text, name);
            try text.appendSlice(r.arena, ",\"args\":");
            json.writeCanonical(r.arena, &text, .{ .object = members }, .{ .sort_keys = false, .legacy_floats = true }) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.NonFiniteNumber => return r.fail("JSON number out of range", .{}),
            };
            try text.append(r.arena, '}');
            try blocks.append(r.arena, .{ .kind = .invoke_tool_json, .text = text.items, .author = name });
        }
    }

    /// `str(value)` for the scalar types an id or a name can reasonably have.
    fn scalarText(r: *Renderer, v: Value) Error![]const u8 {
        return switch (v) {
            .string => |s| s,
            .int, .float => |lexeme| lexeme,
            else => r.fail("expected a string", .{}),
        };
    }

    fn toolDeclaration(r: *Renderer, tools: []const Value) Error![]const u8 {
        var text: std.ArrayList(u8) = .empty;
        try text.append(r.arena, '[');
        for (tools, 0..) |tool, i| {
            if (i != 0) try text.append(r.arena, ',');
            if (tool != .object) return r.fail("tool must be an object", .{});
            const function: Value = tool.get("function") orelse .{ .object = &.{} };
            if (function != .object) return r.fail("tool function must be an object", .{});
            const name = function.getNonNull("name") orelse return r.fail("tool function is missing its name", .{});
            const parameters: Value = function.getNonNull("parameters") orelse .{ .object = &.{} };
            if (parameters != .object) return r.fail("tool parameters must be a JSON object", .{});
            const description: Value = function.getNonNull("description") orelse .{ .string = "" };
            var tool_type: Value = .{ .string = "function" };
            if (tool.get("type")) |t| {
                if (t.truthy()) tool_type = t;
            }
            const spec = [_]json.Member{
                .{ .key = "description", .value = description },
                .{ .key = "name", .value = name },
                .{ .key = "parameters", .value = parameters },
                .{ .key = "type", .value = tool_type },
            };
            json.writeCanonical(r.arena, &text, .{ .object = @constCast(&spec) }, .{ .sort_keys = true, .legacy_floats = false }) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.NonFiniteNumber => return r.fail("JSON number out of range", .{}),
            };
        }
        try text.append(r.arena, ']');
        return text.items;
    }
};

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn parseRole(text: []const u8) ?Role {
    if (eql(text, "user")) return .user;
    if (eql(text, "assistant")) return .assistant;
    if (eql(text, "system") or eql(text, "developer")) return .system;
    if (eql(text, "tool")) return .tool;
    return null;
}

fn isSystemMessage(message: Value) bool {
    const role = (message.get("role") orelse return false).asString() orelse return false;
    return eql(role, "system") or eql(role, "developer");
}

fn functionName(tool: Value) ?[]const u8 {
    const function = tool.get("function") orelse return null;
    return (function.get("name") orelse return null).asString();
}

const named_efforts = [_]struct { name: []const u8, value: f64 }{
    .{ .name = "none", .value = 0.0 },
    .{ .name = "minimal", .value = 0.1 },
    .{ .name = "low", .value = 0.2 },
    .{ .name = "medium", .value = 0.7 },
    .{ .name = "high", .value = 0.9 },
    .{ .name = "xhigh", .value = 0.99 },
    .{ .name = "max", .value = 0.99 },
};

/// Resolves a request's reasoning effort to a number in [0, 0.99]; null for
/// a value the reference rejects.
pub fn resolveEffort(value: ?Value) ?f64 {
    const v = value orelse return default_reasoning_effort;
    const effort: f64 = switch (v) {
        .null => default_reasoning_effort,
        .string => |s| blk: {
            for (named_efforts) |e| if (eql(e.name, s)) break :blk e.value;
            break :blk std.fmt.parseFloat(f64, std.mem.trim(u8, s, &std.ascii.whitespace)) catch return null;
        },
        .int, .float => v.asFloat() orelse return null,
        else => return null,
    };
    if (!(effort >= 0.0 and effort <= max_reasoning_effort)) return null;
    return effort;
}

/// Round half to even, like Python's `round`.
fn roundHalfEven(x: f64) f64 {
    const floor = @floor(x);
    const diff = x - floor;
    if (diff < 0.5) return floor;
    if (diff > 0.5) return floor + 1;
    return if (@mod(floor, 2) == 0) floor else floor + 1;
}

/// "Thinking effort level: N" with the effort quantised to milli-effort and
/// printed with at most two decimals.
fn effortText(arena: Allocator, effort: f64) Allocator.Error![]const u8 {
    const milli = roundHalfEven(effort * 1000.0);
    const centi: u32 = @intFromFloat(roundHalfEven((milli / 1000.0) * 100.0));
    if (centi == 0) return "Thinking effort level: 0";
    if (centi % 10 == 0) return std.fmt.allocPrint(arena, "Thinking effort level: 0.{d}", .{centi / 10});
    return std.fmt.allocPrint(arena, "Thinking effort level: 0.{d:0>2}", .{centi});
}

/// Prompt instruction that stands in for tool_choice / parallel_tool_calls.
fn toolChoiceInstruction(arena: Allocator, choice: ToolChoice, parallel: bool) Allocator.Error!?[]const u8 {
    switch (choice) {
        .named => |name| {
            var text: std.ArrayList(u8) = .empty;
            try text.appendSlice(arena, "Call the function named ");
            try writePythonAsciiJsonString(arena, &text, name);
            if (!parallel) try text.appendSlice(arena, " exactly once");
            try text.appendSlice(arena, " in your next response.");
            return text.items;
        },
        .required => return if (parallel)
            "Call at least one of the provided functions in your next response."
        else
            "Call exactly one of the provided functions in your next response.",
        .auto => return if (parallel) null else "If you call a function, call at most one function in your next response.",
        .none, .other => return null,
    }
}

/// `json.dumps(s)` with Python's default `ensure_ascii=True`: non-ASCII
/// characters become \uXXXX escapes (surrogate pairs above the BMP).
fn writePythonAsciiJsonString(arena: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    var plain: std.ArrayList(u8) = .empty;
    try json.writeString(arena, &plain, s);
    var view = std.unicode.Utf8View.initUnchecked(plain.items);
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        if (cp < 0x80) {
            try out.append(arena, @intCast(cp));
        } else if (cp < 0x10000) {
            try out.print(arena, "\\u{x:0>4}", .{cp});
        } else {
            const v = cp - 0x10000;
            try out.print(arena, "\\u{x:0>4}\\u{x:0>4}", .{ 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF) });
        }
    }
}

/// Renders `messages` (the request's JSON array) to prompt token ids appended
/// to `out`. All allocations, including `out`'s, come from `arena`. On
/// `error.InvalidRequest`, `diag.message` says why.
pub fn render(
    arena: Allocator,
    tok: *const Tokenizer,
    messages_value: Value,
    opts: Options,
    out: *std.ArrayList(TokenId),
    diag: *Diagnostic,
) Error!void {
    var r: Renderer = .{ .arena = arena, .tok = tok, .out = out, .diag = diag };
    if (messages_value != .array) return r.fail("messages must be an array", .{});
    const messages = messages_value.array;
    for (messages) |m| if (m != .object) return r.fail("each message must be an object", .{});

    const choice: ToolChoice = blk: {
        const v = opts.tool_choice orelse break :blk .auto;
        switch (v) {
            .null => break :blk .auto,
            .string => |s| {
                if (eql(s, "auto")) break :blk .auto;
                if (eql(s, "none")) break :blk .none;
                if (eql(s, "required")) break :blk .required;
                break :blk .other;
            },
            .object => {
                const ctype = v.getOrNull("type").asString() orelse "";
                if (!eql(ctype, "function")) return r.fail("unsupported tool_choice", .{});
                const holder: Value = if (v.get("function")) |f| (if (f.truthy()) f else v) else v;
                const name = holder.getOrNull("name").asString() orelse
                    return r.fail("tool_choice is missing the function name", .{});
                break :blk .{ .named = name };
            },
            else => return r.fail("unsupported tool_choice", .{}),
        }
    };

    // Request-level tools plus tools attached to developer messages, declared
    // in one leading system block.
    var declared: std.ArrayList(Value) = .empty;
    if (choice != .none) {
        if (opts.tools) |t| switch (t) {
            .null => {},
            .array => |items| try declared.appendSlice(arena, items),
            else => return r.fail("tools must be an array", .{}),
        };
    }
    for (messages) |m| {
        const role = (m.get("role") orelse continue).asString() orelse continue;
        if (!eql(role, "developer")) continue;
        const t = m.get("tools") orelse continue;
        if (t == .array) try declared.appendSlice(arena, t.array);
    }
    if (choice == .named) {
        var kept: usize = 0;
        for (declared.items) |tool| {
            const name = functionName(tool) orelse continue;
            if (eql(name, choice.named)) {
                declared.items[kept] = tool;
                kept += 1;
            }
        }
        declared.shrinkRetainingCapacity(kept);
    }
    if (declared.items.len != 0) {
        try r.appendBlock(.system, .xml, try r.toolDeclaration(declared.items), "tool_declare");
    }

    const effort = resolveEffort(opts.reasoning_effort) orelse
        return r.fail("invalid Inkling reasoning_effort (expected none, minimal, low, medium, high, xhigh, max or a number in [0.0, 0.99])", .{});
    var effort_text: ?[]const u8 = try effortText(arena, effort);

    // The tool-choice instruction is appended to a leading system message, or
    // to the effort block when there is none.
    var first_content_override: ?Value = null;
    if (declared.items.len != 0) {
        if (try toolChoiceInstruction(arena, choice, opts.parallel_tool_calls)) |instruction| {
            if (messages.len != 0 and isSystemMessage(messages[0])) {
                const content: Value = messages[0].get("content") orelse .null;
                if (content == .string and content.string.len != 0) {
                    first_content_override = .{ .string = try std.fmt.allocPrint(arena, "{s}\n\n{s}", .{ content.string, instruction }) };
                } else if (!content.truthy()) {
                    first_content_override = .{ .string = instruction };
                } else if (content == .array) {
                    const parts = try arena.alloc(Value, content.array.len + 1);
                    @memcpy(parts[0..content.array.len], content.array);
                    const members = try arena.alloc(json.Member, 2);
                    members[0] = .{ .key = "type", .value = .{ .string = "text" } };
                    members[1] = .{ .key = "text", .value = .{ .string = instruction } };
                    parts[content.array.len] = .{ .object = members };
                    first_content_override = .{ .array = parts };
                } else return r.fail("message content must be a string or a sequence of parts", .{});
            } else {
                effort_text = try std.fmt.allocPrint(arena, "{s}\n\n{s}", .{ effort_text.?, instruction });
            }
        }
    }

    var blocks: std.ArrayList(Block) = .empty;
    for (messages, 0..) |message, index| {
        const role_text = message.getOrNull("role").asString() orelse
            return r.fail("message role must be a string", .{});
        const role = parseRole(role_text) orelse
            return r.fail("unsupported Inkling message role '{s}'; expected one of assistant, developer, system, tool, user", .{role_text});

        if (effort_text != null and role != .system) {
            try r.appendBlock(.system, .text, effort_text.?, null);
            effort_text = null;
        }

        var author: ?[]const u8 = null;
        if (role == .tool) {
            const name = message.getOrNull("name");
            if (name.truthy()) {
                author = try r.scalarText(name);
            } else {
                const id = message.getOrNull("tool_call_id");
                author = r.call_names.get(if (id.truthy()) try r.scalarText(id) else "");
            }
        }

        const content: ?Value = if (index == 0 and first_content_override != null) first_content_override else message.get("content");
        // The reference's request validation (ahead of its renderer) refuses
        // these two shapes.
        if (content) |c| {
            if (c == .null and role != .assistant) return r.fail("message content must not be null for role '{s}'", .{role_text});
            if (c == .array and c.array.len == 0) return r.fail("message content must be a string or a sequence of parts", .{});
        }
        blocks.clearRetainingCapacity();
        if (role == .assistant) {
            try r.assistantBlocks(message, content, &blocks);
        } else {
            try r.contentBlocks(content, &blocks);
        }
        for (blocks.items) |b| try r.appendBlock(role, b.kind, b.text, b.author orelse author);
        if (role == .assistant and blocks.items.len != 0) try out.append(arena, special.content_model_end_sampling);
    }

    if (effort_text) |text| try r.appendBlock(.system, .text, text, null);
}

const support = @import("../test_support.zig");

/// Renders one fixture request (the JSON body sent to the reference) and
/// returns the ids, or null when rendering is rejected.
fn renderFixture(arena: Allocator, tok: *const Tokenizer, request: Value) !?[]const TokenId {
    // The top-level field takes precedence over chat_template_kwargs.
    var effort = request.getNonNull("reasoning_effort");
    if (effort == null) {
        if (request.get("chat_template_kwargs")) |kwargs| effort = kwargs.get("reasoning_effort");
    }
    var out: std.ArrayList(TokenId) = .empty;
    var diag: Diagnostic = .{};
    render(arena, tok, request.get("messages") orelse .null, .{
        .tools = request.get("tools"),
        .tool_choice = request.get("tool_choice"),
        .parallel_tool_calls = if (request.get("parallel_tool_calls")) |p| p != .bool or p.bool else true,
        .reasoning_effort = effort,
    }, &out, &diag) catch |err| switch (err) {
        error.InvalidRequest => return null,
        else => return err,
    };
    return out.items;
}

test "chat fixtures match the reference id for id" {
    const gpa = std.testing.allocator;
    const tok = try support.tokenizer();
    const data = try support.readGolden(gpa, "chat_fixtures.jsonl");
    defer gpa.free(data);

    var checked: usize = 0;
    var mismatched: usize = 0;
    var lines = std.mem.tokenizeScalar(u8, data, '\n');
    while (lines.next()) |line| {
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const fixture = try json.parse(arena, line);
        const name = fixture.get("name").?.string;
        const actual = try renderFixture(arena, tok, fixture.get("request").?);
        checked += 1;

        if (fixture.get("tokens")) |tokens| {
            const expected = try arena.alloc(TokenId, tokens.array.len);
            for (tokens.array, expected) |t, *e| e.* = @intCast(t.asInt().?);
            if (actual == null or !std.mem.eql(TokenId, expected, actual.?)) {
                mismatched += 1;
                std.debug.print("fixture {s}: token mismatch\n", .{name});
                if (actual) |a| {
                    var text: std.ArrayList(u8) = .empty;
                    try tok.decode(arena, a, false, &text);
                    std.debug.print("  rendered: {s}\n", .{text.items});
                    text.clearRetainingCapacity();
                    try tok.decode(arena, expected, false, &text);
                    std.debug.print("  expected: {s}\n", .{text.items});
                } else std.debug.print("  rendering was rejected\n", .{});
            }
        } else if (actual != null) {
            // The reference rejected this request.
            mismatched += 1;
            std.debug.print("fixture {s}: expected an error, rendering succeeded\n", .{name});
        }
    }
    try std.testing.expect(checked >= 100);
    try std.testing.expectEqual(@as(usize, 0), mismatched);
}

test "effort text" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try std.testing.expectEqualStrings("Thinking effort level: 0", try effortText(arena, 0.0));
    try std.testing.expectEqualStrings("Thinking effort level: 0.9", try effortText(arena, 0.9));
    try std.testing.expectEqualStrings("Thinking effort level: 0.12", try effortText(arena, 0.125));
    try std.testing.expectEqualStrings("Thinking effort level: 0.05", try effortText(arena, 0.05));
    try std.testing.expectEqualStrings("Thinking effort level: 0.99", try effortText(arena, 0.99));
    try std.testing.expect(resolveEffort(.{ .string = "bogus" }) == null);
    try std.testing.expect(resolveEffort(.{ .float = "1.5" }) == null);
    try std.testing.expect(resolveEffort(.{ .bool = true }) == null);
}
