//! Chat rendering for Qwen3.5: OpenAI-style messages and tools to prompt token
//! ids. The prompt text is what the model's `chat_template.jinja` produces
//! (the rendering below follows that template statement by statement); it is
//! tokenized with special-token literals recognised, as the reference does
//! when it tokenizes the rendered template.
//!
//! Before the template runs, messages go through the same normalization the
//! reference server applies: `developer` messages become `system` messages
//! (merged into one leading message when they are not already), assistant
//! tool-call arguments given as a JSON string are decoded (invalid or
//! non-object ones become `{}`), empty `tool_calls` lists are dropped and a
//! tool message whose content is a list of text parts becomes the parts
//! joined by newlines.
const std = @import("std");
const Allocator = std.mem.Allocator;
const json = @import("../json_canon.zig");
const Value = json.Value;
const tk = @import("../tokenizer/tokenizer.zig");
const Tokenizer = tk.Tokenizer;
const TokenId = tk.TokenId;
const render = @import("../chat/render.zig");

pub const parser = @import("parser.zig");

pub const Error = render.Error;
pub const Diagnostic = render.Diagnostic;

/// Which chat template the renderer reproduces.
///   .qwen35: Qwen3.5 (thinking off by default in this deployment);
///   .qwen38: Qwen3.8 as shipped with Bonsai 2 (reasoning-effort instructions
///            in the system block, `preserve_thinking` on by default, string
///            tool arguments as given). Thinking is on by default with the
///            template's default effort "xhigh", as the release's llama.cpp
///            server renders it.
pub const Variant = enum { qwen35, qwen38 };

pub const Options = struct {
    variant: Variant = .qwen35,
    /// The request's `tools` array, if any.
    tools: ?Value = null,
    /// The request's `chat_template_kwargs`; only `enable_thinking` is read.
    chat_template_kwargs: ?Value = null,
    /// The request's `reasoning_effort`; "none" turns thinking off.
    reasoning_effort: ?Value = null,
    /// Present each tool as the reference server's request model does:
    /// `{"type", "function": {"name", "description", "parameters"}}` with
    /// missing fields as null and unknown fields dropped. Without it the
    /// tools are rendered exactly as given.
    normalize_tools: bool = false,
    add_generation_prompt: bool = true,
};

/// How a request asks for thinking. The prompt and the response parser read
/// the same setting differently: the template thinks unless the value is the
/// boolean false, the parser unless the value is falsy.
pub const Thinking = struct {
    template: bool,
    parser: bool,
};

/// Resolves `chat_template_kwargs.enable_thinking` and `reasoning_effort`.
/// The deployment default is thinking off (qwen35) or on (qwen38); "none" as
/// the effort forces it off.
pub fn resolveThinking(kwargs: ?Value, effort: ?Value) Thinking {
    return resolveThinkingFor(.qwen35, kwargs, effort);
}

pub fn resolveThinkingFor(variant: Variant, kwargs: ?Value, effort: ?Value) Thinking {
    var value: Value = .{ .bool = variant == .qwen38 };
    if (kwargs) |k| {
        if (k.get("enable_thinking")) |v| value = v;
    }
    if (effort) |e| {
        if (e.asString()) |s| {
            if (std.mem.eql(u8, s, "none")) value = .{ .bool = false };
        }
    }
    return .{
        .template = !(value == .bool and !value.bool),
        .parser = value.truthy(),
    };
}

/// The qwen38 template's reasoning instructions for a request (empty for
/// effort "medium" and when thinking is off). The effort comes from the
/// request field, else `chat_template_kwargs.reasoning_effort`, default
/// "xhigh" (the template's); "high" is taken as "xhigh".
fn reasoningInstructions(r: *Renderer, opts: Options, thinking: bool) Error![]const u8 {
    if (!thinking) return "";
    var effort: []const u8 = "xhigh";
    if (opts.chat_template_kwargs) |k| {
        if (k.get("reasoning_effort")) |v| if (v.asString()) |s| {
            effort = s;
        };
    }
    if (opts.reasoning_effort) |v| if (v.asString()) |s| {
        effort = s;
    };
    if (eql(effort, "xhigh") or eql(effort, "high"))
        return "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
    if (eql(effort, "low"))
        return "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
    if (eql(effort, "medium") or eql(effort, "none")) return "";
    return r.fail("Unexpected reasoning effort {s}. Supported types are xhigh (default), medium, and low.", .{effort});
}

const Renderer = struct {
    arena: Allocator,
    diag: *Diagnostic,
    out: std.ArrayList(u8) = .empty,

    fn fail(r: *Renderer, comptime fmt: []const u8, args: anytype) Error {
        r.diag.message = std.fmt.allocPrint(r.arena, fmt, args) catch "invalid request";
        return error.InvalidRequest;
    }

    fn put(r: *Renderer, s: []const u8) Allocator.Error!void {
        try r.out.appendSlice(r.arena, s);
    }

    /// `value | tojson` of the reference environment: `json.dumps` with
    /// ensure_ascii off and the default separators.
    fn putToJson(r: *Renderer, v: Value) Error!void {
        json.writePythonDefault(r.arena, &r.out, v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NonFiniteNumber => return r.fail("JSON number out of range", .{}),
        };
    }

    /// `{{ value }}` for a scalar, as Python's `str` spells it.
    fn scalarText(r: *Renderer, v: Value) Error![]const u8 {
        return switch (v) {
            .string => |s| s,
            .null => "None",
            .bool => |b| if (b) "True" else "False",
            .int => |lexeme| if (std.mem.eql(u8, lexeme, "-0")) "0" else lexeme,
            .float => |lexeme| blk: {
                var text: std.ArrayList(u8) = .empty;
                const f = std.fmt.parseFloat(f64, lexeme) catch return r.fail("JSON number out of range", .{});
                json.writeFloat(r.arena, &text, f, .python) catch return r.fail("JSON number out of range", .{});
                break :blk text.items;
            },
            else => r.fail("expected a scalar value", .{}),
        };
    }

    /// The template's `render_content` macro followed by nothing else (the
    /// caller trims). Images and videos are refused: this server has no
    /// vision input.
    fn content(r: *Renderer, value: ?Value, is_system: bool) Error![]const u8 {
        _ = is_system;
        const c = value orelse return "";
        switch (c) {
            .null => return "",
            .string => |s| return s,
            .array => |items| {
                var text: std.ArrayList(u8) = .empty;
                for (items) |item| {
                    switch (item) {
                        .object => {
                            const item_type: ?[]const u8 = if (item.get("type")) |t| t.asString() else null;
                            const is_image = item.get("image") != null or item.get("image_url") != null or
                                (item_type != null and std.mem.eql(u8, item_type.?, "image"));
                            const is_video = item.get("video") != null or (item_type != null and std.mem.eql(u8, item_type.?, "video"));
                            if (is_image or is_video) return r.fail("image and video content parts are not supported by this server", .{});
                            const t = item.get("text") orelse return r.fail("Unexpected item type in content.", .{});
                            try text.appendSlice(r.arena, try r.scalarText(t));
                        },
                        .string => |s| {
                            // `'image' in item` is a substring test on a string item.
                            if (std.mem.indexOf(u8, s, "image") != null or std.mem.indexOf(u8, s, "video") != null) {
                                return r.fail("image and video content parts are not supported by this server", .{});
                            }
                            // `item.text` of a string is undefined and renders as nothing.
                            if (std.mem.indexOf(u8, s, "text") == null) return r.fail("Unexpected item type in content.", .{});
                        },
                        else => return r.fail("Unexpected item type in content.", .{}),
                    }
                }
                return text.items;
            },
            else => return r.fail("Unexpected content type.", .{}),
        }
    }
};

/// Whitespace as Python's `str.strip` defines it.
fn isPySpace(cp: u21) bool {
    return switch (cp) {
        0x09...0x0D, 0x1C...0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

fn trimEnd(s: []const u8) []const u8 {
    var end = s.len;
    while (end > 0) {
        var start = end - 1;
        while (start > 0 and s[start] & 0xC0 == 0x80) start -= 1;
        const cp = std.unicode.utf8Decode(s[start..end]) catch return s[0..end];
        if (!isPySpace(cp)) break;
        end = start;
    }
    return s[0..end];
}

fn trimStart(s: []const u8) []const u8 {
    var start: usize = 0;
    while (start < s.len) {
        const n = std.unicode.utf8ByteSequenceLength(s[start]) catch break;
        if (start + n > s.len) break;
        const cp = std.unicode.utf8Decode(s[start .. start + n]) catch break;
        if (!isPySpace(cp)) break;
        start += n;
    }
    return s[start..];
}

/// `str.strip()` (the template's `|trim`).
fn pyTrim(s: []const u8) []const u8 {
    return trimStart(trimEnd(s));
}

fn trimNewlinesEnd(s: []const u8) []const u8 {
    return std.mem.trimEnd(u8, s, "\n");
}

fn trimNewlinesStart(s: []const u8) []const u8 {
    return std.mem.trimStart(u8, s, "\n");
}

/// A message after normalization.
const Message = struct {
    role: []const u8,
    content: ?Value,
    /// `reasoning_content` when the message carries a string.
    reasoning: ?[]const u8 = null,
    tool_calls: []const ToolCall = &.{},
};

const ToolCall = struct {
    name: []const u8,
    /// Always an object.
    arguments: []const json.Member,
};

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

/// The text of a system message's content for consolidation (the reference
/// joins list parts with newlines).
fn consolidatedSystemText(r: *Renderer, content: ?Value) Error![]const u8 {
    const c = content orelse return "";
    switch (c) {
        .string => |s| return s,
        .array => |items| {
            var parts: std.ArrayList([]const u8) = .empty;
            for (items) |item| {
                switch (item) {
                    .object => if (item.get("text")) |t| {
                        try parts.append(r.arena, t.asString() orelse return r.fail("content part text must be a string", .{}));
                    },
                    .string => |s| try parts.append(r.arena, s),
                    else => {},
                }
            }
            return std.mem.join(r.arena, "\n", parts.items);
        },
        else => return "",
    }
}

fn normalizeToolCalls(r: *Renderer, message: Value) Error![]const ToolCall {
    const raw = message.get("tool_calls") orelse return &.{};
    if (raw == .null) return &.{};
    if (raw != .array) return r.fail("tool_calls must be an array", .{});
    var calls: std.ArrayList(ToolCall) = .empty;
    for (raw.array) |call| {
        if (call != .object) return r.fail("assistant tool_calls entries must be objects.", .{});
        const function = call.getOrNull("function");
        const call_type: Value = call.get("type") orelse .{ .string = "function" };
        if (function != .object or !(call_type == .string and eql(call_type.string, "function"))) {
            return r.fail("chat completions only support assistant tool_calls of type 'function'.", .{});
        }
        const name = function.getOrNull("name").asString() orelse return r.fail("tool call function name must be a string", .{});
        var arguments: []const json.Member = &.{};
        if (function.get("arguments")) |raw_args| {
            if (raw_args.truthy()) {
                var parsed: Value = .null;
                switch (raw_args) {
                    .object => parsed = raw_args,
                    .string => |s| parsed = json.parse(r.arena, s) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.InvalidJson => .null,
                    },
                    else => parsed = raw_args,
                }
                if (parsed == .object) arguments = parsed.object;
            }
        }
        try calls.append(r.arena, .{ .name = name, .arguments = arguments });
    }
    return calls.items;
}

fn normalizeMessages(r: *Renderer, messages_value: Value) Error![]Message {
    if (messages_value != .array) return r.fail("messages must be an array", .{});
    var list: std.ArrayList(Message) = .empty;
    var has_developer = false;
    for (messages_value.array) |m| {
        if (m != .object) return r.fail("each message must be an object", .{});
        const role = m.getOrNull("role").asString() orelse return r.fail("message role must be a string", .{});
        if (eql(role, "developer")) has_developer = true;
        var msg: Message = .{ .role = if (eql(role, "developer")) "system" else role, .content = m.get("content") };
        if (eql(role, "assistant")) {
            var reasoning = m.getNonNull("reasoning");
            if (reasoning == null) reasoning = m.getNonNull("reasoning_content");
            if (reasoning) |v| {
                if (v == .string) msg.reasoning = v.string;
            }
            msg.tool_calls = try normalizeToolCalls(r, m);
        } else if (eql(role, "tool")) {
            // A list of text parts becomes one string, joined by newlines.
            if (msg.content) |c| {
                if (c == .array) {
                    var all_text = true;
                    for (c.array) |item| {
                        const t: ?[]const u8 = if (item == .object) (if (item.get("type")) |tv| tv.asString() else null) else null;
                        if (t == null or !eql(t.?, "text")) all_text = false;
                    }
                    if (all_text) {
                        var texts: std.ArrayList([]const u8) = .empty;
                        for (c.array) |item| {
                            const tv: Value = item.get("text") orelse .{ .string = "" };
                            try texts.append(r.arena, tv.asString() orelse return r.fail("content part text must be a string", .{}));
                        }
                        msg.content = .{ .string = try std.mem.join(r.arena, "\n", texts.items) };
                    }
                }
            }
        }
        try list.append(r.arena, msg);
    }

    if (has_developer) {
        // Merge the system messages into one at the front when any of them
        // is out of place or there are several.
        var needs_merge = false;
        var seen_system = false;
        for (list.items, 0..) |m, i| {
            if (!eql(m.role, "system")) continue;
            if (i > 0 or seen_system) needs_merge = true;
            seen_system = true;
        }
        if (needs_merge) {
            var texts: std.ArrayList([]const u8) = .empty;
            var rest: std.ArrayList(Message) = .empty;
            for (list.items) |m| {
                if (eql(m.role, "system")) {
                    const t = try consolidatedSystemText(r, m.content);
                    if (t.len != 0) try texts.append(r.arena, t);
                } else try rest.append(r.arena, m);
            }
            var merged: std.ArrayList(Message) = .empty;
            try merged.append(r.arena, .{ .role = "system", .content = .{ .string = try std.mem.join(r.arena, "\n\n", texts.items) } });
            try merged.appendSlice(r.arena, rest.items);
            return merged.items;
        }
    }
    return list.items;
}

/// A tool as the reference server's request model dumps it.
fn normalizeTool(r: *Renderer, tool: Value) Error!Value {
    if (tool != .object) return r.fail("each tool must be an object", .{});
    const tool_type: Value = tool.get("type") orelse .{ .string = "function" };
    if (!(tool_type == .string and eql(tool_type.string, "function"))) return r.fail("tool type must be 'function'", .{});
    const function = tool.get("function") orelse return r.fail("tool is missing its function", .{});
    if (function != .object) return r.fail("tool function must be an object", .{});
    const name = function.get("name") orelse return r.fail("tool function is missing its name", .{});
    if (name != .string) return r.fail("tool function name must be a string", .{});
    const description: Value = function.get("description") orelse .null;
    if (description != .null and description != .string) return r.fail("tool function description must be a string", .{});
    const parameters: Value = function.get("parameters") orelse .null;
    if (parameters != .null and parameters != .object) return r.fail("tool parameters must be a JSON object", .{});

    var members: std.ArrayList(json.Member) = .empty;
    try members.append(r.arena, .{ .key = "name", .value = name });
    try members.append(r.arena, .{ .key = "description", .value = description });
    try members.append(r.arena, .{ .key = "parameters", .value = parameters });
    for ([_][]const u8{ "strict", "defer_loading" }) |key| {
        if (function.getNonNull(key)) |v| {
            if (v != .bool) return r.fail("tool function {s} must be a boolean", .{key});
            try members.append(r.arena, .{ .key = key, .value = v });
        }
    }
    var top: std.ArrayList(json.Member) = .empty;
    try top.append(r.arena, .{ .key = "type", .value = tool_type });
    try top.append(r.arena, .{ .key = "function", .value = .{ .object = members.items } });
    if (tool.getNonNull("defer_loading")) |v| {
        if (v != .bool) return r.fail("tool defer_loading must be a boolean", .{});
        try top.append(r.arena, .{ .key = "defer_loading", .value = v });
    }
    return .{ .object = top.items };
}

/// Renders the prompt text of the chat template.
pub fn renderText(arena: Allocator, messages_value: Value, opts: Options, diag: *Diagnostic) Error![]const u8 {
    var r: Renderer = .{ .arena = arena, .diag = diag };
    const messages = try normalizeMessages(&r, messages_value);
    if (messages.len == 0) return r.fail("No messages provided.", .{});
    const v38 = opts.variant == .qwen38;
    const thinking = resolveThinkingFor(opts.variant, opts.chat_template_kwargs, opts.reasoning_effort);
    // The instructions need `enable_thinking` unset or exactly true (Jinja
    // `is true`); other truthy values still think, without them.
    var strict_thinking = thinking.template;
    if (opts.chat_template_kwargs) |k| if (k.get("enable_thinking")) |v| {
        if (!(v == .bool and v.bool)) strict_thinking = false;
    };
    const instructions = if (v38) try reasoningInstructions(&r, opts, strict_thinking) else "";
    var preserve_thinking = v38;
    if (v38) if (opts.chat_template_kwargs) |k| if (k.get("preserve_thinking")) |v| {
        preserve_thinking = !(v == .bool and !v.bool);
    };

    // Tools block (and the system message folded into it).
    var tools: []const Value = &.{};
    if (opts.tools) |t| switch (t) {
        .null => {},
        .array => |items| tools = items,
        else => return r.fail("tools must be an array", .{}),
    };
    if (tools.len != 0) {
        try r.put("<|im_start|>system\n");
        if (instructions.len != 0) {
            try r.put(instructions);
            try r.put("\n\n");
        }
        try r.put("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (tools) |tool| {
            try r.put("\n");
            try r.putToJson(if (opts.normalize_tools) try normalizeTool(&r, tool) else tool);
        }
        try r.put("\n</tools>");
        try r.put("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        if (eql(messages[0].role, "system")) {
            const text = pyTrim(try r.content(messages[0].content, true));
            if (text.len != 0) {
                try r.put("\n\n");
                try r.put(text);
            }
        }
        try r.put("<|im_end|>\n");
    } else if (v38) {
        // A system block only with content or instructions.
        const text = if (eql(messages[0].role, "system")) pyTrim(try r.content(messages[0].content, true)) else "";
        if (text.len != 0 or instructions.len != 0) {
            try r.put("<|im_start|>system\n");
            try r.put(instructions);
            if (text.len != 0 and instructions.len != 0) try r.put("\n\n");
            try r.put(text);
            try r.put("<|im_end|>\n");
        }
    } else if (eql(messages[0].role, "system")) {
        const text = pyTrim(try r.content(messages[0].content, true));
        try r.put("<|im_start|>system\n");
        try r.put(text);
        try r.put("<|im_end|>\n");
    }

    // Index of the last real user query: the final user message that is not
    // itself a tool response.
    var last_query: ?usize = null;
    {
        var i = messages.len;
        while (i > 0) {
            i -= 1;
            if (!eql(messages[i].role, "user")) continue;
            const text = pyTrim(try r.content(messages[i].content, false));
            if (std.mem.startsWith(u8, text, "<tool_response>") and std.mem.endsWith(u8, text, "</tool_response>")) continue;
            last_query = i;
            break;
        }
    }
    if (last_query == null) return r.fail("No user query found in messages.", .{});

    for (messages, 0..) |message, index| {
        var text = pyTrim(try r.content(message.content, true));
        if (eql(message.role, "system")) {
            if (index != 0) return r.fail("System message must be at the beginning.", .{});
        } else if (eql(message.role, "user")) {
            try r.put("<|im_start|>user\n");
            try r.put(text);
            try r.put("<|im_end|>\n");
        } else if (eql(message.role, "assistant")) {
            var reasoning: []const u8 = "";
            if (message.reasoning) |given| {
                reasoning = given;
            } else if (!v38 and std.mem.indexOf(u8, text, "</think>") != null) {
                const before = text[0..std.mem.indexOf(u8, text, "</think>").?];
                const think_at = std.mem.lastIndexOf(u8, trimNewlinesEnd(before), "<think>");
                const body = trimNewlinesEnd(before);
                reasoning = trimNewlinesStart(if (think_at) |p| body[p + "<think>".len ..] else body);
                text = trimNewlinesStart(text[std.mem.lastIndexOf(u8, text, "</think>").? + "</think>".len ..]);
            }
            reasoning = pyTrim(reasoning);
            if (preserve_thinking or index > last_query.?) {
                try r.put("<|im_start|>assistant\n<think>\n");
                try r.put(reasoning);
                try r.put("\n</think>\n\n");
                try r.put(text);
            } else {
                try r.put("<|im_start|>assistant\n");
                try r.put(text);
            }
            for (message.tool_calls, 0..) |call, k| {
                if (k == 0) {
                    if (pyTrim(text).len != 0) try r.put("\n\n");
                } else try r.put("\n");
                try r.put("<tool_call>\n<function=");
                try r.put(call.name);
                try r.put(">\n");
                for (call.arguments) |arg| {
                    try r.put("<parameter=");
                    try r.put(arg.key);
                    try r.put(">\n");
                    if (v38) {
                        // `value | string if value is string else value | tojson`
                        switch (arg.value) {
                            .string => |s| try r.put(s),
                            else => try r.putToJson(arg.value),
                        }
                    } else switch (arg.value) {
                        .object, .array => try r.putToJson(arg.value),
                        else => try r.put(try r.scalarText(arg.value)),
                    }
                    try r.put("\n</parameter>\n");
                }
                try r.put("</function>\n</tool_call>");
            }
            try r.put("<|im_end|>\n");
        } else if (eql(message.role, "tool")) {
            if (index > 0 and !eql(messages[index - 1].role, "tool")) try r.put("<|im_start|>user");
            try r.put("\n<tool_response>\n");
            try r.put(text);
            try r.put("\n</tool_response>");
            const last = index + 1 == messages.len;
            if (last or !eql(messages[index + 1].role, "tool")) try r.put("<|im_end|>\n");
        } else return r.fail("Unexpected message role.", .{});
    }

    if (opts.add_generation_prompt) {
        try r.put("<|im_start|>assistant\n");
        try r.put(if (thinking.template) "<think>\n" else "<think>\n\n</think>\n\n");
    }
    return r.out.items;
}

/// Renders `messages` to prompt token ids appended to `out`. All allocations,
/// including `out`'s, come from `arena`.
pub fn renderIds(
    arena: Allocator,
    tok: *const Tokenizer,
    messages: Value,
    opts: Options,
    out: *std.ArrayList(TokenId),
    diag: *Diagnostic,
) Error!void {
    const text = try renderText(arena, messages, opts, diag);
    try tok.encodeWithSpecials(arena, text, out);
}

test {
    _ = parser;
}

const support = @import("../test_support.zig");

test "chat fixtures match the reference id for id" {
    try checkFixtures(.qwen35, "qwen_chat/fixtures.jsonl");
}

test "Qwen3.8 (Bonsai) chat fixtures match the reference id for id" {
    try checkFixtures(.qwen38, "qwen_chat/fixtures_qwen38.jsonl");
}

fn checkFixtures(variant: Variant, golden: []const u8) !void {
    const gpa = std.testing.allocator;
    const tok = try support.qwenTokenizer();
    const data = try support.readGolden(gpa, golden);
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
        const request = fixture.get("request").?;
        var diag: Diagnostic = .{};
        const rendered: ?[]const u8 = renderText(arena, request.get("messages").?, .{
            .variant = variant,
            .tools = request.get("tools"),
            .chat_template_kwargs = request.get("chat_template_kwargs"),
            .reasoning_effort = request.get("reasoning_effort"),
            .normalize_tools = request.get("normalize_tools") != null,
        }, &diag) catch |err| switch (err) {
            error.InvalidRequest => null,
            else => return err,
        };
        checked += 1;
        if (fixture.get("tokens")) |tokens| {
            const expected_text = fixture.get("text").?.string;
            if (rendered == null or !std.mem.eql(u8, rendered.?, expected_text)) {
                mismatched += 1;
                std.debug.print("fixture {s}: text mismatch\n  rendered: {?s}\n  expected: {s}\n", .{ name, rendered, expected_text });
                continue;
            }
            var ids: std.ArrayList(TokenId) = .empty;
            try tok.encodeWithSpecials(arena, rendered.?, &ids);
            const expected = try arena.alloc(TokenId, tokens.array.len);
            for (tokens.array, expected) |t, *e| e.* = @intCast(t.asInt().?);
            if (!std.mem.eql(TokenId, expected, ids.items)) {
                mismatched += 1;
                std.debug.print("fixture {s}: token mismatch\n", .{name});
            }
        } else if (rendered != null) {
            mismatched += 1;
            std.debug.print("fixture {s}: expected an error, rendering succeeded\n", .{name});
        }
    }
    try std.testing.expect(checked >= 60);
    try std.testing.expectEqual(@as(usize, 0), mismatched);
}

test "image parts are refused" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const messages = try json.parse(arena, "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:,\"}}]}]");
    var diag: Diagnostic = .{};
    try std.testing.expectError(error.InvalidRequest, renderText(arena, messages, .{}, &diag));
}
