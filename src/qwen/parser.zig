//! Streaming response parser for Qwen3.5: turns generated token ids into
//! reasoning, content and tool-call deltas the way the reference server's
//! `qwen3` reasoning parser and `qwen3_coder` tool parser do (both are one
//! parser engine there).
//!
//! The model writes
//!
//!   reasoning</think>content
//!   <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>
//!
//! When thinking is on, the prompt already opened the `<think>` block, so the
//! output starts in the reasoning state; a model that writes its own
//! `<think>` is tolerated. The pipeline is the engine's:
//!
//!   token ids -> terminals (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`
//!   by token id; `<function=`, `</function>`, `<parameter=`, `</parameter>`, `>`
//!   by text) -> state machine -> events -> deltas
//!
//! A tool call's arguments are rebuilt from the raw `<parameter=...>` text on
//! every step as a JSON object of strings, values are typed against the
//! tool's JSON schema, and only the stable prefix of that JSON is streamed.
//! Without streaming (`Options.stream` unset) all events are collected and
//! turned into the message at `finish`, which is how the reference parses a
//! complete output (it additionally strips content around tool calls).
const std = @import("std");
const Allocator = std.mem.Allocator;
const tk = @import("../tokenizer/tokenizer.zig");
const Tokenizer = tk.Tokenizer;
const TokenId = tk.TokenId;
const json = @import("../json_canon.zig");
const Value = json.Value;
const parse = @import("../chat/parse.zig");

pub const Delta = parse.Delta;
pub const ToolCallDelta = parse.ToolCallDelta;
pub const Accumulator = parse.Accumulator;

pub const Options = struct {
    /// Stop strings; generation is cut right before the first match.
    stop: []const []const u8 = &.{},
    /// Ignore tool calls entirely (tool_choice "none" with tools).
    suppress_tool_calls: bool = false,
    /// Seed for the random part of tool call ids.
    id_seed: u64 = 0,
    /// Thinking is on: the output starts inside the reasoning block.
    thinking: bool = false,
    /// The request's `tools` array, for typing argument values.
    tools: ?Value = null,
    /// Emit deltas as tokens arrive; otherwise one message at `finish`.
    stream: bool = true,
};

/// Token ids the parser treats as terminals by id.
const think_start = tk.qwen_special.think;
const think_end = tk.qwen_special.think_end;
const tool_start = tk.qwen_special.tool_call;
const tool_end = tk.qwen_special.tool_call_end;

/// The reference tokenizer's `all_special_tokens` (the end-of-text pair and
/// the audio and vision markers): dropped from the output, as text or id.
const dropped_ids = [_]TokenId{ 248046, 248044, 248070, 248071, 248076, 248056, 248057, 248053, 248054 };
const dropped_literals = [_][]const u8{ "<|im_end|>", "<|endoftext|>", "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>", "<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>" };

const Term = enum { think_start, think_end, tool_start, tool_end, func_prefix, func_end, param_start, param_end, close_angle, drop };

const Literal = struct { text: []const u8, term: Term };

const literals = [_]Literal{
    .{ .text = "<think>", .term = .think_start },
    .{ .text = "</think>", .term = .think_end },
    .{ .text = "<tool_call>", .term = .tool_start },
    .{ .text = "</tool_call>", .term = .tool_end },
    .{ .text = "<function=", .term = .func_prefix },
    .{ .text = "</function>", .term = .func_end },
    .{ .text = "<parameter=", .term = .param_start },
    .{ .text = "</parameter>", .term = .param_end },
    .{ .text = ">", .term = .close_angle },
} ++ blk: {
    var d: [dropped_literals.len]Literal = undefined;
    for (dropped_literals, 0..) |t, i| d[i] = .{ .text = t, .term = .drop };
    break :blk d;
};

const State = enum { content, reasoning, tool_preamble, tool_name, tool_args, tool_between };

const EventKind = enum { text, reasoning, reasoning_end, tool_start, tool_name, arg, tool_end };

const Event = struct {
    kind: EventKind,
    value: []const u8 = "",
    tool_index: usize = 0,
    count: u32 = 0,
};

const Slot = struct {
    name: std.ArrayList(u8) = .empty,
    args: std.ArrayList(u8) = .empty,
    id: [30]u8 = undefined,
    has_id: bool = false,
    name_sent: bool = false,
    /// Keys whose string values may stream before they are closed; null when
    /// the tool has no schema.
    string_keys: ?[]const []const u8 = null,
    streamed: std.ArrayList(u8) = .empty,
    index: usize = 0,
};

// ---------------------------------------------------------------------------
// Python-flavoured helpers

fn isPySpace(cp: u21) bool {
    return switch (cp) {
        0x09...0x0D, 0x1C...0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

/// Length of the whitespace character at `i`, or 0.
fn spaceLenAt(s: []const u8, i: usize) usize {
    if (i >= s.len) return 0;
    const b = s[i];
    if (b < 0x80) return if (isPySpace(b)) 1 else 0;
    const n = std.unicode.utf8ByteSequenceLength(b) catch return 0;
    if (i + n > s.len) return 0;
    const cp = std.unicode.utf8Decode(s[i .. i + n]) catch return 0;
    return if (isPySpace(cp)) n else 0;
}

fn skipSpaces(s: []const u8, from: usize) usize {
    var i = from;
    while (true) {
        const n = spaceLenAt(s, i);
        if (n == 0) return i;
        i += n;
    }
}

fn trimEndLen(s: []const u8) usize {
    var end = s.len;
    while (end > 0) {
        var start = end - 1;
        while (start > 0 and s[start] & 0xC0 == 0x80) start -= 1;
        const cp = std.unicode.utf8Decode(s[start..end]) catch return end;
        if (!isPySpace(cp)) return end;
        end = start;
    }
    return 0;
}

fn pyStrip(s: []const u8) []const u8 {
    const end = trimEndLen(s);
    return s[skipSpaces(s[0..end], 0)..end];
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

// ---------------------------------------------------------------------------
// Argument conversion (`_qwen3_arg_converter`)

/// Matches `<\s*parameter\s*=\s*` at `i`; returns the position after it.
fn matchParamOpen(s: []const u8, i: usize) ?usize {
    if (i >= s.len or s[i] != '<') return null;
    var p = skipSpaces(s, i + 1);
    if (!std.mem.startsWith(u8, s[p..], "parameter")) return null;
    p = skipSpaces(s, p + "parameter".len);
    if (p >= s.len or s[p] != '=') return null;
    return skipSpaces(s, p + 1);
}

/// Matches `<\s*/\s*parameter\s*>` at `i`; returns the position after it.
fn matchParamClose(s: []const u8, i: usize) ?usize {
    if (i >= s.len or s[i] != '<') return null;
    var p = skipSpaces(s, i + 1);
    if (p >= s.len or s[p] != '/') return null;
    p = skipSpaces(s, p + 1);
    if (!std.mem.startsWith(u8, s[p..], "parameter")) return null;
    p = skipSpaces(s, p + "parameter".len);
    if (p >= s.len or s[p] != '>') return null;
    return p + 1;
}

const Param = struct { name: []const u8, value: []const u8 };

/// One `_PARAM_RE` match starting exactly at `i`, with its end.
fn matchParam(s: []const u8, i: usize) ?struct { param: Param, end: usize } {
    const name_start = matchParamOpen(s, i) orelse return null;
    const gt = std.mem.indexOfScalarPos(u8, s, name_start, '>') orelse return null;
    const value_start = gt + 1;
    var p = value_start;
    while (p <= s.len) : (p += 1) {
        if (matchParamClose(s, p)) |end| return .{ .param = .{ .name = s[name_start..gt], .value = s[value_start..p] }, .end = end };
        if (matchParamOpen(s, p) != null) return .{ .param = .{ .name = s[name_start..gt], .value = s[value_start..p] }, .end = p };
    }
    return null;
}

/// Strips one leading and one trailing newline.
fn trimWrappingNewlines(v: []const u8) []const u8 {
    var s = v;
    if (std.mem.startsWith(u8, s, "\n")) s = s[1..];
    if (std.mem.endsWith(u8, s, "\n")) s = s[0 .. s.len - 1];
    return s;
}

const ParamList = std.ArrayList(Param);

fn setParam(arena: Allocator, list: *ParamList, name: []const u8, value: []const u8) Allocator.Error!void {
    for (list.items) |*p| {
        if (eql(p.name, name)) {
            p.value = value;
            return;
        }
    }
    try list.append(arena, .{ .name = name, .value = value });
}

/// Parameters of the raw argument text; with `partial`, also the one that is
/// still open.
fn collectParams(arena: Allocator, raw: []const u8, partial: bool) Allocator.Error!ParamList {
    var list: ParamList = .empty;
    var matched: std.ArrayList(bool) = .empty;
    try matched.appendNTimes(arena, false, raw.len);
    var i: usize = 0;
    while (i < raw.len) {
        if (matchParam(raw, i)) |m| {
            try setParam(arena, &list, m.param.name, trimWrappingNewlines(m.param.value));
            @memset(matched.items[i..m.end], true);
            i = if (m.end > i) m.end else i + 1;
        } else i += 1;
    }
    if (partial) {
        // The text left after removing the matches: an open parameter.
        var rest: std.ArrayList(u8) = .empty;
        for (raw, 0..) |ch, k| if (!matched.items[k]) try rest.append(arena, ch);
        var k: usize = 0;
        while (k < rest.items.len) : (k += 1) {
            const name_start = matchParamOpen(rest.items, k) orelse continue;
            const gt = std.mem.indexOfScalarPos(u8, rest.items, name_start, '>') orelse continue;
            if (gt == name_start) continue;
            const name = rest.items[name_start..gt];
            try setParam(arena, &list, name, trimWrappingNewlines(rest.items[gt + 1 ..]));
            break;
        }
    }
    return list;
}

fn writeParamsJson(arena: Allocator, out: *std.ArrayList(u8), list: []const Param) Allocator.Error!void {
    try out.append(arena, '{');
    for (list, 0..) |p, i| {
        if (i != 0) try out.appendSlice(arena, ", ");
        try json.writeString(arena, out, p.name);
        try out.appendSlice(arena, ": ");
        try json.writeString(arena, out, p.value);
    }
    try out.append(arena, '}');
}

// ---------------------------------------------------------------------------
// Schema typing (`extract_types_from_schema`, `coerce_to_schema_type`)

fn extractTypes(arena: Allocator, schema: ?Value, out: *std.ArrayList([]const u8)) Allocator.Error!void {
    const sch = schema orelse return;
    if (sch != .object) return;
    if (sch.get("type")) |t| switch (t) {
        .string => |s| try out.append(arena, s),
        .array => |items| for (items) |item| if (item == .string) try out.append(arena, item.string),
        else => {},
    };
    if (sch.get("enum")) |e| if (e == .array and e.array.len != 0) {
        for (e.array) |v| try out.append(arena, switch (v) {
            .null => "null",
            .bool => "boolean",
            .int => "integer",
            .float => "number",
            .string => "string",
            .array => "array",
            .object => "object",
        });
    };
    for ([_][]const u8{ "anyOf", "oneOf", "allOf" }) |field| {
        if (sch.get(field)) |choices| if (choices == .array) {
            for (choices.array) |choice| {
                var sub: std.ArrayList([]const u8) = .empty;
                try extractTypes(arena, choice, &sub);
                if (sub.items.len == 0) sub.appendAssumeCapacity("string");
                try out.appendSlice(arena, sub.items);
            }
        };
    }
}

/// The schema's types; `["string"]` when it names none.
fn schemaTypes(arena: Allocator, schema: ?Value) Allocator.Error![]const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    if (schema == null or schema.? != .object) {
        try list.append(arena, "string");
        return list.items;
    }
    try extractTypes(arena, schema, &list);
    if (list.items.len == 0) try list.append(arena, "string");
    return list.items;
}

const type_aliases = [_][2][]const u8{
    .{ "str", "string" },     .{ "text", "string" },    .{ "varchar", "string" }, .{ "char", "string" },    .{ "enum", "string" },
    .{ "int", "integer" },    .{ "int32", "integer" },  .{ "int64", "integer" },  .{ "uint", "integer" },   .{ "uint32", "integer" },
    .{ "uint64", "integer" }, .{ "long", "integer" },   .{ "short", "integer" },  .{ "unsigned", "integer" }, .{ "float", "number" },
    .{ "float32", "number" }, .{ "float64", "number" }, .{ "double", "number" },  .{ "bool", "boolean" },    .{ "dict", "object" },
    .{ "arr", "array" },      .{ "list", "array" },     .{ "sequence", "array" },
};

fn hasType(arena: Allocator, types: []const []const u8, want: []const u8) Allocator.Error!bool {
    for (types) |t| {
        const lower = try std.ascii.allocLowerString(arena, std.mem.trim(u8, t, " \t\n\r"));
        var norm: []const u8 = lower;
        for (type_aliases) |a| {
            if (eql(a[0], lower)) norm = a[1];
        }
        if (eql(norm, want)) return true;
    }
    return false;
}

/// Python's `int(text)` for ASCII input, as a canonical decimal lexeme.
fn pyInt(arena: Allocator, text: []const u8) Allocator.Error!?[]const u8 {
    const s = pyStrip(text);
    if (s.len == 0) return null;
    var i: usize = 0;
    var negative = false;
    if (s[0] == '+' or s[0] == '-') {
        negative = s[0] == '-';
        i = 1;
    }
    var digits: std.ArrayList(u8) = .empty;
    var prev_digit = false;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (ch >= '0' and ch <= '9') {
            try digits.append(arena, ch);
            prev_digit = true;
        } else if (ch == '_' and prev_digit and i + 1 < s.len and s[i + 1] >= '0' and s[i + 1] <= '9') {
            prev_digit = false;
        } else return null;
    }
    if (digits.items.len == 0) return null;
    var start: usize = 0;
    while (start + 1 < digits.items.len and digits.items[start] == '0') start += 1;
    const body = digits.items[start..];
    if (eql(body, "0")) return "0";
    if (negative) return try std.fmt.allocPrint(arena, "-{s}", .{body});
    return body;
}

/// Python's `float(text)` for the finite values it accepts.
fn pyFloat(arena: Allocator, text: []const u8) Allocator.Error!?f64 {
    const s = pyStrip(text);
    if (s.len == 0) return null;
    var clean: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    if (s[0] == '+' or s[0] == '-') {
        try clean.append(arena, s[0]);
        i = 1;
    }
    var digits_before: usize = 0;
    var digits_after: usize = 0;
    var seen_dot = false;
    var seen_exp = false;
    var prev_digit = false;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (ch >= '0' and ch <= '9') {
            if (seen_dot) digits_after += 1 else digits_before += 1;
            prev_digit = true;
            try clean.append(arena, ch);
        } else if (ch == '_' and prev_digit and i + 1 < s.len and s[i + 1] >= '0' and s[i + 1] <= '9') {
            prev_digit = false;
        } else if (ch == '.' and !seen_dot and !seen_exp) {
            seen_dot = true;
            prev_digit = false;
            try clean.append(arena, ch);
        } else if ((ch == 'e' or ch == 'E') and !seen_exp and digits_before + digits_after > 0) {
            seen_exp = true;
            prev_digit = false;
            try clean.append(arena, 'e');
            if (i + 1 < s.len and (s[i + 1] == '+' or s[i + 1] == '-')) {
                i += 1;
                try clean.append(arena, s[i]);
            }
            if (i + 1 >= s.len) return null;
        } else return null;
    }
    if (digits_before + digits_after == 0) return null;
    if (clean.items[clean.items.len - 1] == 'e' or clean.items[clean.items.len - 1] == '+' or clean.items[clean.items.len - 1] == '-') {
        if (seen_exp) return null;
    }
    const f = std.fmt.parseFloat(f64, clean.items) catch return null;
    if (!std.math.isFinite(f)) return null;
    return f;
}

const Coerced = union(enum) { same, value: Value };

fn lowerEql(arena: Allocator, s: []const u8, want: []const u8) Allocator.Error!bool {
    return eql(try std.ascii.allocLowerString(arena, s), want);
}

/// `coerce_to_schema_type`: a string value typed by the schema's types.
fn coerce(arena: Allocator, value: []const u8, types: []const []const u8) Allocator.Error!Coerced {
    const order = [_][]const u8{ "null", "integer", "number", "boolean", "object", "array", "string" };
    for (order) |candidate| {
        if (!try hasType(arena, types, candidate)) continue;
        if (eql(candidate, "null")) {
            if (try lowerEql(arena, value, "null")) return .{ .value = .null };
            continue;
        }
        if (eql(candidate, "string")) return .same;
        if (eql(candidate, "integer")) {
            if (try pyInt(arena, value)) |lexeme| return .{ .value = .{ .int = lexeme } };
            continue;
        }
        if (eql(candidate, "number")) {
            const f = (try pyFloat(arena, value)) orelse continue;
            if (f == @floor(f)) {
                const text = if (@abs(f) < 1e15)
                    try std.fmt.allocPrint(arena, "{d}", .{@as(i64, @intFromFloat(f))})
                else
                    try std.fmt.allocPrint(arena, "{d:.0}", .{f});
                return .{ .value = .{ .int = text } };
            }
            var text: std.ArrayList(u8) = .empty;
            json.writeFloat(arena, &text, f, .python) catch continue;
            return .{ .value = .{ .float = text.items } };
        }
        if (eql(candidate, "boolean")) {
            const lower = try std.ascii.allocLowerString(arena, pyStrip(value));
            if (eql(lower, "true") or eql(lower, "1")) return .{ .value = .{ .bool = true } };
            if (eql(lower, "false") or eql(lower, "0")) return .{ .value = .{ .bool = false } };
            continue;
        }
        // object, array
        const parsed = json.parse(arena, value) catch continue;
        return .{ .value = parsed };
    }
    const parsed = json.parse(arena, value) catch return .same;
    return .{ .value = parsed };
}

/// The `properties` of the named tool's parameter schema, or null.
fn toolProperties(tools: ?Value, name: []const u8) ?Value {
    const list = tools orelse return null;
    if (list != .array) return null;
    for (list.array) |tool| {
        const function = tool.get("function") orelse continue;
        const n = (function.get("name") orelse continue).asString() orelse continue;
        if (!eql(n, name)) continue;
        const params = function.get("parameters") orelse return null;
        const props = params.get("properties") orelse return null;
        if (props != .object or props.object.len == 0) return null;
        return props;
    }
    return null;
}

/// `_fix_arg_types`: types the string values of `args_json` by the tool's
/// schema; the input text itself when nothing changes.
fn fixArgTypes(arena: Allocator, tools: ?Value, args_json: []const u8, name: []const u8) Allocator.Error![]const u8 {
    if (tools == null or name.len == 0) return args_json;
    const props = toolProperties(tools, name) orelse return args_json;
    const parsed = json.parse(arena, args_json) catch return args_json;
    if (parsed != .object) return args_json;
    const members = parsed.object;
    var changed = false;
    for (members) |*m| {
        if (m.value != .string) continue;
        const prop = props.get(m.key) orelse continue;
        if (prop != .object) continue;
        const types = try schemaTypes(arena, prop);
        switch (try coerce(arena, m.value.string, types)) {
            .same => {},
            .value => |v| {
                m.value = v;
                changed = true;
            },
        }
    }
    if (!changed) return args_json;
    var out: std.ArrayList(u8) = .empty;
    json.writePythonDefault(arena, &out, parsed) catch return args_json;
    return out.items;
}

/// `_streamable_string_keys`: keys whose schema allows only strings; null
/// without a schema.
fn streamableKeys(arena: Allocator, tools: ?Value, name: []const u8) Allocator.Error!?[]const []const u8 {
    const props = toolProperties(tools, name) orelse return null;
    var keys: std.ArrayList([]const u8) = .empty;
    for (props.object) |m| {
        const types = try schemaTypes(arena, m.value);
        var only_string = true;
        for (types) |t| if (!eql(t, "string")) {
            only_string = false;
        };
        if (only_string) try keys.append(arena, m.key);
    }
    return keys.items;
}

/// `_safe_arg_prefix`: the prefix of `s` up to the last top-level value that
/// cannot still change.
fn safeArgPrefix(s: []const u8, string_keys: ?[]const []const u8) []const u8 {
    var last_colon: ?usize = null;
    var last_key: ?[]const u8 = null;
    var pending_key: ?[]const u8 = null;
    var in_string = false;
    var escape = false;
    var string_start: usize = 0;
    var depth: i32 = 0;
    for (s, 0..) |c, i| {
        if (escape) {
            escape = false;
            continue;
        }
        if (in_string) {
            if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
                if (depth == 1) pending_key = s[string_start + 1 .. i];
            }
            continue;
        }
        switch (c) {
            '"' => {
                in_string = true;
                string_start = i;
            },
            '{', '[' => depth += 1,
            '}', ']' => depth -= 1,
            ':' => if (depth == 1) {
                last_colon = i;
                last_key = pending_key;
                pending_key = null;
            },
            else => {},
        }
    }
    const colon = last_colon orelse return "";
    var end = colon + 1;
    while (end < s.len and (s[end] == ' ' or s[end] == '\t' or s[end] == '\n' or s[end] == '\r')) end += 1;
    if (end >= s.len or s[end] != '"') return s[0..end];
    if (string_keys) |keys| {
        var found = false;
        if (last_key) |k| for (keys) |key| {
            if (eql(key, k)) found = true;
        };
        if (!found) return s[0..end];
    }
    escape = false;
    var i = end + 1;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (escape) {
            escape = false;
            continue;
        }
        if (c == '\\') {
            escape = true;
            continue;
        }
        if (c == '"') return s[0..i];
    }
    return s;
}

// ---------------------------------------------------------------------------

pub const Parser = struct {
    gpa: Allocator,
    tok: *const Tokenizer,
    opts: Options,
    state: State,
    decoder: tk.StreamDecoder,
    stop_filter: tk.StopFilter,
    prng: std.Random.DefaultPrng,

    ended: bool = false,
    stop_matched: bool = false,

    /// Text waiting in the lexer (it may be the start of a terminal), and
    /// the number of tokens that began at each of its bytes.
    lex_buf: std.ArrayList(u8) = .empty,
    lex_counts: std.ArrayList(u32) = .empty,
    /// Tokens whose text has not arrived yet (held back by the decoder).
    pending_tokens: u32 = 0,

    tool_index: i32 = -1,
    slots: std.ArrayList(Slot) = .empty,
    deferred_content: std.ArrayList(u8) = .empty,
    content_has_nonws: bool = false,
    events: std.ArrayList(Event) = .empty,
    reasoning_tokens: usize = 0,

    /// Strings and the events of the current call (reset each call when
    /// streaming), and what lives until the parser does.
    scratch: std.heap.ArenaAllocator,
    persist: std.heap.ArenaAllocator,

    pub fn init(gpa: Allocator, tok: *const Tokenizer, opts: Options) Parser {
        return .{
            .gpa = gpa,
            .tok = tok,
            .opts = opts,
            .state = if (opts.thinking) .reasoning else .content,
            .decoder = .init(tok),
            .stop_filter = .init(gpa, opts.stop),
            .prng = .init(opts.id_seed),
            .scratch = .init(gpa),
            .persist = .init(gpa),
        };
    }

    pub fn deinit(p: *Parser) void {
        p.stop_filter.deinit();
        p.lex_buf.deinit(p.gpa);
        p.lex_counts.deinit(p.gpa);
        for (p.slots.items) |*s| {
            s.name.deinit(p.gpa);
            s.args.deinit(p.gpa);
            s.streamed.deinit(p.gpa);
        }
        p.slots.deinit(p.gpa);
        p.deferred_content.deinit(p.gpa);
        p.events.deinit(p.gpa);
        p.scratch.deinit();
        p.persist.deinit();
    }

    pub fn done(p: *const Parser) bool {
        return p.ended or p.stop_matched;
    }

    fn evAlloc(p: *Parser) Allocator {
        return if (p.opts.stream) p.scratch.allocator() else p.persist.allocator();
    }

    fn beginCall(p: *Parser) void {
        if (p.opts.stream) {
            _ = p.scratch.reset(.retain_capacity);
            p.events.clearRetainingCapacity();
        }
    }

    fn isDropped(id: TokenId) bool {
        for (dropped_ids) |d| if (d == id) return true;
        return false;
    }

    /// Feeds one generated token id.
    pub fn feed(p: *Parser, id: TokenId) Allocator.Error!Delta {
        p.beginCall();
        if (p.done()) return .{};
        const term: ?Term = switch (id) {
            think_start => .think_start,
            think_end => .think_end,
            tool_start => .tool_start,
            tool_end => .tool_end,
            else => if (isDropped(id)) .drop else null,
        };
        if (term) |t| {
            try p.flushText();
            if (!p.stop_matched) {
                try p.lexFlush();
                if (id == tk.qwen_special.im_end or id == tk.qwen_special.endoftext) p.ended = true;
                try p.onTerminal(t, p.tok.tokenBytes(id), 0);
            }
        } else {
            p.pending_tokens += 1;
            const a = p.scratch.allocator();
            var text: std.ArrayList(u8) = .empty;
            try p.decoder.feed(a, id, &text);
            try p.onDecoded(text.items);
        }
        return p.streamDelta(false);
    }

    /// Ends the response.
    pub fn finish(p: *Parser) Allocator.Error!Delta {
        p.beginCall();
        try p.flushText();
        if (!p.stop_matched) try p.lexFlush();
        // Events for what the engine still holds.
        switch (p.state) {
            .tool_preamble, .tool_args, .tool_name, .tool_between => {
                if (p.tool_index >= 0) try p.addEvent(.{ .kind = .tool_end, .tool_index = @intCast(p.tool_index) });
                p.state = .content;
            },
            .reasoning => {
                try p.addEvent(.{ .kind = .reasoning_end });
                p.state = .content;
            },
            .content => {},
        }
        return p.streamDelta(true);
    }

    fn streamDelta(p: *Parser, finished: bool) Allocator.Error!Delta {
        if (p.opts.stream) return p.eventsToDelta(p.events.items, finished);
        if (!finished) return .{};
        return p.singlePass();
    }

    // ---- text path -------------------------------------------------------

    fn onDecoded(p: *Parser, text: []const u8) Allocator.Error!void {
        if (text.len == 0) return;
        var released: std.ArrayList(u8) = .empty;
        if (try p.stop_filter.feed(p.scratch.allocator(), text, &released)) p.stop_matched = true;
        try p.lexFeed(released.items);
    }

    /// Releases text held back by the detokenizer and the stop filter.
    fn flushText(p: *Parser) Allocator.Error!void {
        const a = p.scratch.allocator();
        var tail: std.ArrayList(u8) = .empty;
        try p.decoder.flush(a, &tail);
        try p.onDecoded(tail.items);
        if (p.stop_matched) return;
        var released: std.ArrayList(u8) = .empty;
        try p.stop_filter.flush(a, &released);
        try p.lexFeed(released.items);
    }

    fn lexFeed(p: *Parser, text: []const u8) Allocator.Error!void {
        if (text.len == 0) return;
        try p.lex_buf.appendSlice(p.gpa, text);
        try p.lex_counts.appendNTimes(p.gpa, 0, text.len);
        // The tokens that produced this text begin at its first byte.
        p.lex_counts.items[p.lex_buf.items.len - text.len] += p.pending_tokens;
        p.pending_tokens = 0;
        try p.lexDrain(false);
    }

    fn lexFlush(p: *Parser) Allocator.Error!void {
        try p.lexDrain(true);
        if (p.lex_buf.items.len != 0) try p.lexEmitContent(p.lex_buf.items.len);
    }

    fn consume(p: *Parser, n: usize) void {
        std.mem.copyForwards(u8, p.lex_buf.items, p.lex_buf.items[n..]);
        std.mem.copyForwards(u32, p.lex_counts.items, p.lex_counts.items[n..]);
        p.lex_buf.shrinkRetainingCapacity(p.lex_buf.items.len - n);
        p.lex_counts.shrinkRetainingCapacity(p.lex_counts.items.len - n);
    }

    fn countOf(p: *Parser, n: usize) u32 {
        var total: u32 = 0;
        for (p.lex_counts.items[0..n]) |c| total += c;
        return total;
    }

    fn lexEmitContent(p: *Parser, n: usize) Allocator.Error!void {
        const a = p.evAlloc();
        const text = try a.dupe(u8, p.lex_buf.items[0..n]);
        const count = p.countOf(n);
        p.consume(n);
        try p.emitForState(text, count);
    }

    fn isProperPrefix(buf: []const u8) bool {
        for (literals) |l| {
            if (l.text.len > buf.len and std.mem.startsWith(u8, l.text, buf)) return true;
        }
        return false;
    }

    fn contentBoundary(buf: []const u8) usize {
        for (1..buf.len) |i| {
            if (buf[i] != '<' and buf[i] != '>') continue;
            const rest = buf[i..];
            for (literals) |l| {
                const n = @min(rest.len, l.text.len);
                if (std.mem.eql(u8, rest[0..n], l.text[0..n])) return i;
            }
        }
        return buf.len;
    }

    fn lexDrain(p: *Parser, final: bool) Allocator.Error!void {
        while (p.lex_buf.items.len != 0) {
            const buf = p.lex_buf.items;
            if (std.mem.indexOfAny(u8, buf, "<>") == null) return p.lexEmitContent(buf.len);
            if (!final and isProperPrefix(buf)) return;
            var best: ?Literal = null;
            for (literals) |l| {
                if (std.mem.startsWith(u8, buf, l.text) and (best == null or l.text.len > best.?.text.len)) best = l;
            }
            if (best) |l| {
                const text = try p.evAlloc().dupe(u8, l.text);
                const count = p.countOf(l.text.len);
                p.consume(l.text.len);
                // Terminals that are matched by token id are plain text when
                // they come out of the lexer.
                switch (l.term) {
                    .think_start, .think_end, .tool_start, .tool_end => try p.emitForState(text, count),
                    else => try p.onTerminal(l.term, text, count),
                }
            } else try p.lexEmitContent(contentBoundary(buf));
        }
    }

    // ---- state machine ---------------------------------------------------

    fn addEvent(p: *Parser, ev: Event) Allocator.Error!void {
        try p.events.append(p.gpa, ev);
        if (ev.kind == .reasoning) p.reasoning_tokens += ev.count;
    }

    fn emitForState(p: *Parser, text: []const u8, count: u32) Allocator.Error!void {
        const kind: EventKind = switch (p.state) {
            .content => .text,
            .reasoning => .reasoning,
            .tool_name => .tool_name,
            .tool_args => .arg,
            .tool_preamble, .tool_between => return,
        };
        try p.addEvent(.{ .kind = kind, .value = text, .tool_index = if (p.tool_index >= 0) @intCast(p.tool_index) else 0, .count = count });
    }

    const Transition = struct { next: State, events: []const EventKind = &.{} };

    fn transition(state: State, term: Term) ?Transition {
        return switch (state) {
            .reasoning => switch (term) {
                .think_start => .{ .next = .reasoning },
                .think_end => .{ .next = .content, .events = &.{.reasoning_end} },
                .tool_start => .{ .next = .tool_preamble, .events = &.{ .reasoning_end, .tool_start } },
                else => null,
            },
            .content => switch (term) {
                .think_end => .{ .next = .content },
                .tool_start => .{ .next = .tool_preamble, .events = &.{ .reasoning_end, .tool_start } },
                .func_prefix => .{ .next = .tool_name, .events = &.{.tool_start} },
                else => null,
            },
            .tool_preamble => switch (term) {
                .tool_end => .{ .next = .content, .events = &.{.tool_end} },
                .func_prefix => .{ .next = .tool_name },
                else => null,
            },
            .tool_name => switch (term) {
                .close_angle => .{ .next = .tool_args },
                .func_end => .{ .next = .tool_between, .events = &.{.tool_end} },
                else => null,
            },
            .tool_args => switch (term) {
                .func_end => .{ .next = .tool_between, .events = &.{.tool_end} },
                .param_start, .param_end => .{ .next = .tool_args, .events = &.{.arg} },
                else => null,
            },
            .tool_between => switch (term) {
                .tool_end => .{ .next = .content },
                .tool_start => .{ .next = .tool_preamble, .events = &.{.tool_start} },
                .func_prefix => .{ .next = .tool_name, .events = &.{.tool_start} },
                else => null,
            },
        };
    }

    fn onTerminal(p: *Parser, term: Term, value: []const u8, count: u32) Allocator.Error!void {
        const t = transition(p.state, term) orelse {
            if (term == .drop) return;
            return p.emitForState(try p.evAlloc().dupe(u8, value), count);
        };
        p.state = t.next;
        for (t.events) |kind| {
            if (kind == .tool_start) p.tool_index += 1;
            try p.addEvent(.{
                .kind = kind,
                .value = if (kind == .arg) try p.evAlloc().dupe(u8, value) else "",
                .tool_index = if (p.tool_index >= 0) @intCast(p.tool_index) else 0,
                .count = if (kind == .arg) count else 0,
            });
        }
    }

    // ---- events to deltas ------------------------------------------------

    fn ensureSlot(p: *Parser, idx: usize) Allocator.Error!void {
        while (p.slots.items.len <= idx) try p.slots.append(p.gpa, .{ .index = p.slots.items.len });
    }

    fn ensureId(p: *Parser, slot: *Slot) void {
        if (slot.has_id) return;
        var random: [8]u8 = undefined;
        p.prng.random().bytes(&random);
        _ = std.fmt.bufPrint(&slot.id, "chatcmpl-tool-{x}", .{&random}) catch unreachable;
        slot.has_id = true;
    }

    fn acceptName(name: []const u8) bool {
        return name.len != 0;
    }

    /// `_qwen3_arg_converter` followed by typing: the JSON of the arguments
    /// so far (`partial`) or in the end.
    fn argsJson(_: *Parser, a: Allocator, slot: *Slot, partial: bool) Allocator.Error![]const u8 {
        var params = try collectParams(a, slot.args.items, partial);
        var out: std.ArrayList(u8) = .empty;
        try writeParamsJson(a, &out, params.items);
        params.deinit(a);
        return out.items;
    }

    fn emitNameDelta(p: *Parser, a: Allocator, slot: *Slot, name: ?[]const u8, deltas: *std.ArrayList(ToolCallDelta)) Allocator.Error!void {
        const n = name orelse return;
        if (!acceptName(n)) return;
        slot.name.clearRetainingCapacity();
        try slot.name.appendSlice(p.gpa, n);
        slot.name_sent = true;
        slot.string_keys = try streamableKeys(p.persist.allocator(), p.opts.tools, n);
        p.ensureId(slot);
        try deltas.append(a, .{ .index = slot.index, .id = try a.dupe(u8, &slot.id), .name = try a.dupe(u8, n) });
    }

    fn computeArgDelta(p: *Parser, a: Allocator, slot: *Slot) Allocator.Error!?[]const u8 {
        var current = try p.argsJson(a, slot, true);
        if (slot.name.items.len != 0) current = try fixArgTypes(a, p.opts.tools, current, slot.name.items);
        const safe = safeArgPrefix(current, slot.string_keys);
        if (safe.len == 0 or eql(safe, slot.streamed.items)) return null;
        var diff: []const u8 = safe;
        if (slot.streamed.items.len != 0) {
            if (!std.mem.startsWith(u8, safe, slot.streamed.items)) return null;
            diff = safe[slot.streamed.items.len..];
        }
        if (diff.len == 0) return null;
        slot.streamed.clearRetainingCapacity();
        try slot.streamed.appendSlice(p.gpa, safe);
        return diff;
    }

    fn flushArgs(p: *Parser, a: Allocator, slot: *Slot) Allocator.Error!?[]const u8 {
        var final = try p.argsJson(a, slot, false);
        if (final.len != 0) final = try fixArgTypes(a, p.opts.tools, final, slot.name.items);
        const prev = slot.streamed.items;
        if (final.len > prev.len) {
            if (prev.len != 0 and !std.mem.startsWith(u8, final, prev)) return null;
            const diff = final[prev.len..];
            slot.streamed.clearRetainingCapacity();
            try slot.streamed.appendSlice(p.gpa, final);
            return diff;
        }
        return null;
    }

    fn handleArg(p: *Parser, a: Allocator, ev: Event, deltas: *std.ArrayList(ToolCallDelta)) Allocator.Error!void {
        const slot = &p.slots.items[ev.tool_index];
        if (ev.value.len != 0) try slot.args.appendSlice(p.gpa, ev.value);
        if (!slot.name_sent) {
            if (slot.name.items.len != 0) {
                try p.emitNameDelta(a, slot, try a.dupe(u8, slot.name.items), deltas);
            } else if (ev.value.len != 0) {
                try p.emitNameDelta(a, slot, parse.findToolName(slot.args.items), deltas);
            }
        } else if (ev.value.len != 0) {
            if (try p.computeArgDelta(a, slot)) |diff| try deltas.append(a, .{ .index = slot.index, .arguments = diff });
        }
    }

    fn handleToolEnd(p: *Parser, a: Allocator, ev: Event, deltas: *std.ArrayList(ToolCallDelta)) Allocator.Error!void {
        if (ev.tool_index >= p.slots.items.len) return;
        const slot = &p.slots.items[ev.tool_index];
        var remaining = try p.flushArgs(a, slot);
        if (!slot.name_sent) {
            var name: []const u8 = try a.dupe(u8, slot.name.items);
            if (name.len == 0) name = parse.findToolName(slot.args.items) orelse "";
            if (acceptName(name)) {
                try slot.name.resize(p.gpa, 0);
                try slot.name.appendSlice(p.gpa, name);
                slot.name_sent = true;
                slot.string_keys = try streamableKeys(p.persist.allocator(), p.opts.tools, name);
                p.ensureId(slot);
                try deltas.append(a, .{ .index = slot.index, .id = try a.dupe(u8, &slot.id), .name = try a.dupe(u8, name), .arguments = remaining orelse "" });
                remaining = null;
            }
        }
        if (remaining) |r| {
            if (r.len != 0 and slot.name_sent) try deltas.append(a, .{ .index = slot.index, .arguments = r });
        }
    }

    /// Merges the entries that share a tool index.
    fn coalesce(a: Allocator, deltas: []const ToolCallDelta) Allocator.Error![]const ToolCallDelta {
        var out: std.ArrayList(ToolCallDelta) = .empty;
        for (deltas) |d| {
            var found = false;
            for (out.items) |*o| {
                if (o.index != d.index) continue;
                found = true;
                if (o.id == null) o.id = d.id;
                if (o.name == null) o.name = d.name;
                if (d.arguments.len != 0) o.arguments = try std.mem.concat(a, u8, &.{ o.arguments, d.arguments });
            }
            if (!found) try out.append(a, d);
        }
        return out.items;
    }

    /// `ParserEngine._events_to_delta`.
    fn eventsToDelta(p: *Parser, events: []const Event, finished: bool) Allocator.Error!Delta {
        if (events.len == 0 and p.deferred_content.items.len == 0) return .{};
        const a = p.scratch.allocator();
        var tool_deltas: std.ArrayList(ToolCallDelta) = .empty;
        var content_parts: std.ArrayList(u8) = .empty;
        var reasoning: std.ArrayList(u8) = .empty;
        const carried_len = p.deferred_content.items.len;
        var seen_tool_event = false;
        const suppress = p.opts.suppress_tool_calls;
        for (events) |ev| switch (ev.kind) {
            .text => if (seen_tool_event) {
                try p.deferred_content.appendSlice(p.gpa, ev.value);
            } else try content_parts.appendSlice(a, ev.value),
            .reasoning => try reasoning.appendSlice(a, ev.value),
            .reasoning_end => {},
            .tool_start => if (!suppress) {
                seen_tool_event = true;
                try p.ensureSlot(ev.tool_index);
            },
            .tool_name => if (!suppress) {
                seen_tool_event = true;
                try p.ensureSlot(ev.tool_index);
                try p.slots.items[ev.tool_index].name.appendSlice(p.gpa, ev.value);
            },
            .arg => if (!suppress) {
                seen_tool_event = true;
                try p.ensureSlot(ev.tool_index);
                try p.handleArg(a, ev, &tool_deltas);
            },
            .tool_end => if (!suppress) {
                seen_tool_event = true;
                try p.ensureSlot(ev.tool_index);
                try p.handleToolEnd(a, ev, &tool_deltas);
            },
        };
        var calls: []const ToolCallDelta = tool_deltas.items;
        if (calls.len > 1) calls = try coalesce(a, calls);

        if (p.deferred_content.items.len != 0 and (!seen_tool_event or calls.len == 0)) {
            var joined: std.ArrayList(u8) = .empty;
            try joined.appendSlice(a, p.deferred_content.items[0..carried_len]);
            try joined.appendSlice(a, content_parts.items);
            try joined.appendSlice(a, p.deferred_content.items[carried_len..]);
            content_parts = joined;
            p.deferred_content.clearRetainingCapacity();
        }

        var content: []const u8 = content_parts.items;
        if (!p.content_has_nonws and content.len != 0) {
            if (pyStrip(content).len != 0) {
                p.content_has_nonws = true;
            } else if (p.slots.items.len != 0) {
                content = "";
            } else if (!finished) {
                try p.deferred_content.appendSlice(p.gpa, content);
                content = "";
            }
        }
        return .{ .reasoning = reasoning.items, .content = content, .tool_calls = calls };
    }

    /// The whole output as one message (`_single_pass_parse`).
    fn singlePass(p: *Parser) Allocator.Error!Delta {
        const a = p.scratch.allocator();
        var delta = try p.eventsToDelta(p.events.items, true);

        // Tool calls come from the final state of the slots.
        var calls: std.ArrayList(ToolCallDelta) = .empty;
        for (p.slots.items) |*slot| {
            if (slot.name.items.len == 0 and slot.args.items.len == 0) continue;
            var name = pyStrip(slot.name.items);
            const raw = slot.args.items;
            var args: []const u8 = "{}";
            if (name.len == 0 and pyStrip(raw).len != 0) {
                const na = try extractNameAndArgs(a, raw);
                name = na.name;
                args = na.args;
            } else if (pyStrip(raw).len != 0) {
                args = try p.argsJson(a, slot, false);
            }
            if (!acceptName(name)) continue;
            p.ensureId(slot);
            args = try fixArgTypes(a, p.opts.tools, args, name);
            try calls.append(a, .{ .index = calls.items.len, .id = try a.dupe(u8, &slot.id), .name = try a.dupe(u8, name), .arguments = args });
        }
        delta.tool_calls = calls.items;
        if (calls.items.len != 0) delta.content = pyStrip(delta.content);
        return delta;
    }
};

/// `_extract_name_and_args` for a body that carries no function name.
fn extractNameAndArgs(a: Allocator, raw: []const u8) Allocator.Error!struct { name: []const u8, args: []const u8 } {
    const body = pyStrip(raw);
    const parsed = json.parse(a, body) catch return .{ .name = "", .args = body };
    if (parsed != .object) return .{ .name = "", .args = body };
    const name: []const u8 = if (parsed.get("name")) |n| (n.asString() orelse "") else "";
    for ([_][]const u8{ "arguments", "parameters" }) |key| {
        if (parsed.get(key)) |v| {
            if (v == .string) return .{ .name = name, .args = v.string };
            var out: std.ArrayList(u8) = .empty;
            json.writePythonDefault(a, &out, v) catch return .{ .name = name, .args = body };
            return .{ .name = name, .args = out.items };
        }
    }
    var rest: std.ArrayList(json.Member) = .empty;
    for (parsed.object) |m| if (!eql(m.key, "name")) try rest.append(a, m);
    var out: std.ArrayList(u8) = .empty;
    json.writePythonDefault(a, &out, .{ .object = rest.items }) catch return .{ .name = name, .args = body };
    return .{ .name = name, .args = out.items };
}

// ---------------------------------------------------------------------------
// Tests

const support = @import("../test_support.zig");

const Parsed = struct {
    reasoning: []const u8,
    content: []const u8,
    calls: []parse.ToolCall,
    reasoning_tokens: usize,
    ended: bool,
};

fn parseIds(arena: Allocator, tok: *const Tokenizer, ids: []const TokenId, opts: Options) !Parsed {
    var p = Parser.init(std.testing.allocator, tok, opts);
    defer p.deinit();
    var acc = Accumulator.init(arena);
    for (ids) |id| {
        if (p.done()) break;
        try acc.add(try p.feed(id));
    }
    try acc.add(try p.finish());
    return .{
        .reasoning = acc.reasoning.items,
        .content = acc.content.items,
        .calls = try acc.toolCalls(),
        .reasoning_tokens = p.reasoning_tokens,
        .ended = p.ended,
    };
}

fn parseText(arena: Allocator, tok: *const Tokenizer, text: []const u8, opts: Options) !Parsed {
    var ids: std.ArrayList(TokenId) = .empty;
    try tok.encodeWithSpecials(arena, text, &ids);
    return parseIds(arena, tok, ids.items, opts);
}

const weather_tools =
    \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
    \\"city":{"type":"string"},"days":{"type":"integer"},"ratio":{"type":"number"},"metric":{"type":"boolean"},
    \\"tags":{"type":"array","items":{"type":"string"}},"opts":{"type":"object"},"note":{"type":["string","null"]}}}}}]
;

test "reasoning, content and a tool call, thinking on" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tok = try support.qwenTokenizer();
    const tools = try json.parse(arena, weather_tools);
    const text = "Let me think.\n</think>\n\nChecking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n" ++
        "<parameter=days>\n3\n</parameter>\n<parameter=ratio>\n2.50\n</parameter>\n<parameter=metric>\nTrue\n</parameter>\n" ++
        "<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call><|im_end|>";
    for ([_]bool{ true, false }) |stream| {
        const r = try parseText(arena, tok, text, .{ .thinking = true, .tools = tools, .stream = stream });
        try std.testing.expectEqualStrings("Let me think.\n", r.reasoning);
        // The reference strips the content only when the whole output is parsed at once.
        try std.testing.expectEqualStrings(if (stream) "\n\nChecking.\n\n" else "Checking.", r.content);
        try std.testing.expectEqual(@as(usize, 1), r.calls.len);
        try std.testing.expectEqualStrings("get_weather", r.calls[0].name);
        try std.testing.expectEqualStrings("{\"city\": \"Paris\", \"days\": 3, \"ratio\": 2.5, \"metric\": true, \"tags\": [\"a\", \"b\"]}", r.calls[0].arguments);
        try std.testing.expect(std.mem.startsWith(u8, r.calls[0].id, "chatcmpl-tool-") and r.calls[0].id.len == 30);
        try std.testing.expect(r.ended);
    }
}

test "thinking off: plain content, multiple calls, untyped without schema" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tok = try support.qwenTokenizer();
    const text = "Hello <b>there</b> a > b\n\n<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n" ++
        "<tool_call>\n<function=g>\n</function>\n</tool_call><|im_end|>";
    for ([_]bool{ true, false }) |stream| {
        const r = try parseText(arena, tok, text, .{ .stream = stream });
        try std.testing.expectEqualStrings("", r.reasoning);
        // The newline between the two calls is text after a tool event: kept when streaming.
        try std.testing.expectEqualStrings(if (stream) "Hello <b>there</b> a > b\n\n\n" else "Hello <b>there</b> a > b", r.content);
        try std.testing.expectEqual(@as(usize, 2), r.calls.len);
        try std.testing.expectEqualStrings("{\"x\": \"1\"}", r.calls[0].arguments);
        try std.testing.expectEqualStrings("g", r.calls[1].name);
        try std.testing.expectEqualStrings("{}", r.calls[1].arguments);
    }
}

test "a model that omits or repeats think tags" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tok = try support.qwenTokenizer();
    // Thinking on, no opening tag: the output starts in the reasoning state.
    var r = try parseText(arena, tok, "reasoning only", .{ .thinking = true });
    try std.testing.expectEqualStrings("reasoning only", r.reasoning);
    try std.testing.expectEqualStrings("", r.content);
    // An explicit <think> is absorbed; a repeated </think> too.
    r = try parseText(arena, tok, "<think>\nr</think>c</think>d", .{ .thinking = true });
    try std.testing.expectEqualStrings("\nr", r.reasoning);
    try std.testing.expectEqualStrings("cd", r.content);
    // Thinking off: tags that the model writes are content ("<think>") or absorbed ("</think>").
    r = try parseText(arena, tok, "<think>\n\n</think>\n\nanswer", .{});
    try std.testing.expectEqualStrings("<think>\n\n\n\nanswer", r.content);
    // A tool call ends the reasoning implicitly.
    r = try parseText(arena, tok, "thinking<tool_call><function=f></function></tool_call>", .{ .thinking = true });
    try std.testing.expectEqualStrings("thinking", r.reasoning);
    try std.testing.expectEqual(@as(usize, 1), r.calls.len);
}

test "unterminated tool calls at the end of the output" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tok = try support.qwenTokenizer();
    const tools = try json.parse(arena, weather_tools);
    var r = try parseText(arena, tok, "x<tool_call>\n<function=get_weather>\n<parameter=city>\nPar", .{ .tools = tools });
    try std.testing.expectEqual(@as(usize, 1), r.calls.len);
    // The text of the open parameter streams (strings only) but is never closed.
    try std.testing.expectEqualStrings("{\"city\": \"Par", r.calls[0].arguments);
    // Complete parsing only knows closed parameters.
    r = try parseText(arena, tok, "<tool_call>\n<function=get_weather>\n<parameter=days>\n12", .{ .tools = tools, .stream = false });
    try std.testing.expectEqualStrings("{}", r.calls[0].arguments);
    // A call cut off before it has a name is no call.
    r = try parseText(arena, tok, "text<tool_call>\n<func", .{});
    try std.testing.expectEqual(@as(usize, 0), r.calls.len);
    // Suppressed tool calls vanish.
    r = try parseText(arena, tok, "a<tool_call>\n<function=f>\n</function>\n</tool_call>b", .{ .suppress_tool_calls = true });
    try std.testing.expectEqual(@as(usize, 0), r.calls.len);
    try std.testing.expectEqualStrings("ab", r.content);
}

test "argument typing helpers" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const int_t = [_][]const u8{"integer"};
    switch (try coerce(a, " +007 ", &int_t)) {
        .value => |v| try std.testing.expectEqualStrings("7", v.int),
        .same => return error.TestUnexpectedResult,
    }
    try std.testing.expect((try coerce(a, "abc", &int_t)) == .same);
    const num_t = [_][]const u8{"float"};
    switch (try coerce(a, "3.0", &num_t)) {
        .value => |v| try std.testing.expectEqualStrings("3", v.int),
        .same => return error.TestUnexpectedResult,
    }
    try std.testing.expect((try coerce(a, "inf", &num_t)) == .same);
    const both = [_][]const u8{ "null", "string" };
    switch (try coerce(a, "NULL", &both)) {
        .value => |v| try std.testing.expect(v == .null),
        .same => return error.TestUnexpectedResult,
    }
    try std.testing.expectEqualStrings("{\"a\": \"x\"", safeArgPrefix("{\"a\": \"x\", \"b\": 3}", null)[0..9]);
    try std.testing.expectEqualStrings("{\"a\": \"x\", \"b\": ", safeArgPrefix("{\"a\": \"x\", \"b\": 3}", &.{"a"}));
    try std.testing.expectEqualStrings("{\"a\": \"par", safeArgPrefix("{\"a\": \"par", &.{"a"}));
}

test "replay of recorded generations" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tok = try support.qwenTokenizer();
    var checked: usize = 0;
    for ([_][]const u8{ "short_fact", "short_de", "code", "medium_600", "long_2500" }) |name| {
        const data = try support.readGolden(arena, try std.fmt.allocPrint(arena, "qwen_vllm/{s}.json", .{name}));
        const rec = try json.parse(arena, data);
        const gen = rec.get("gen_ids").?.array;
        const ids = try arena.alloc(TokenId, gen.len);
        for (gen, ids) |v, *id| id.* = @intCast(v.asInt().?);
        var raw: std.ArrayList(u8) = .empty;
        const stopped = ids.len != 0 and ids[ids.len - 1] == tk.qwen_special.im_end;
        try tok.decode(arena, if (stopped) ids[0 .. ids.len - 1] else ids, false, &raw);
        var text: std.ArrayList(u8) = .empty;
        try tk.appendLossyUtf8(arena, &text, raw.items);
        // Thinking was off: everything the model said is content, delivered
        // whole (leading whitespace is kept once visible text follows).
        for ([_]bool{ true, false }) |stream| {
            const r = try parseIds(arena, tok, ids, .{ .stream = stream });
            try std.testing.expectEqualStrings(text.items, r.content);
            try std.testing.expectEqualStrings("", r.reasoning);
            try std.testing.expectEqual(@as(usize, 0), r.calls.len);
            try std.testing.expectEqual(stopped, r.ended);
        }
        checked += 1;
    }
    try std.testing.expectEqual(@as(usize, 5), checked);
}

test "deltas do not depend on token boundaries" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tok = try support.qwenTokenizer();
    const text = "思考中… 🤔\n</think>\n\nGrüße 🌍!\n<tool_call>\n<function=t>\n<parameter=s>\nä\"}{\\ 😀\n</parameter>\n</function>\n</tool_call>";
    var ids: std.ArrayList(TokenId) = .empty;
    try tok.encodeWithSpecials(arena, text, &ids);
    var p = Parser.init(std.testing.allocator, tok, .{ .thinking = true });
    defer p.deinit();
    var acc = Accumulator.init(arena);
    for (ids.items) |id| {
        const d = try p.feed(id);
        try std.testing.expect(std.unicode.utf8ValidateSlice(d.content));
        try std.testing.expect(std.unicode.utf8ValidateSlice(d.reasoning));
        for (d.tool_calls) |tc| try std.testing.expect(std.unicode.utf8ValidateSlice(tc.arguments));
        try acc.add(d);
    }
    try acc.add(try p.finish());
    try std.testing.expectEqualStrings("思考中… 🤔\n", acc.reasoning.items);
    try std.testing.expectEqualStrings("\n\nGrüße 🌍!\n", acc.content.items);
    const calls = try acc.toolCalls();
    try std.testing.expectEqualStrings("{\"s\": \"ä\\\"}{\\\\ 😀\"}", calls[0].arguments);
}
