//! Streaming response parser: turns generated token ids into OpenAI-style
//! deltas (reasoning, content, tool calls). Mirrors the reference's Inkling
//! parser configuration (`inkling_config` and the engine that runs it).
//!
//! The model writes typed blocks, every marker a special token:
//!
//!   <|message_model|><|content_thinking|>reasoning<|end_message|>
//!   <|message_model|><|content_text|>visible text<|end_message|>
//!   <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
//!   <|content_model_end_sampling|>
//!
//! States: header (after <|message_model|>, and initially), content,
//! reasoning, tool arguments.
const std = @import("std");
const Allocator = std.mem.Allocator;
const tk = @import("../tokenizer/tokenizer.zig");
const Tokenizer = tk.Tokenizer;
const TokenId = tk.TokenId;
const special = tk.special;
const json = @import("../json_canon.zig");

pub const ToolCallDelta = struct {
    /// Position of the call among the calls of this response.
    index: usize,
    /// Present on the first delta of a call only.
    id: ?[]const u8 = null,
    name: ?[]const u8 = null,
    /// Next piece of the call's JSON arguments text.
    arguments: []const u8 = "",
};

/// What one step of parsing produced. The slices are only valid until the
/// next call into the parser.
pub const Delta = struct {
    reasoning: []const u8 = "",
    content: []const u8 = "",
    tool_calls: []const ToolCallDelta = &.{},

    pub fn isEmpty(d: Delta) bool {
        return d.reasoning.len == 0 and d.content.len == 0 and d.tool_calls.len == 0;
    }
};

pub const Options = struct {
    /// Stop strings; generation is cut right before the first match.
    stop: []const []const u8 = &.{},
    /// Ignore tool-call blocks entirely (tool_choice "none" with tools).
    suppress_tool_calls: bool = false,
    /// Seed for the random part of tool call ids.
    id_seed: u64 = 0,
};

const State = enum { header, content, reasoning, tool_args };

/// Whitespace as Python's `str.strip` defines it.
fn isPySpace(cp: u21) bool {
    return switch (cp) {
        0x09...0x0D, 0x1C...0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

/// Length of `s` without its trailing whitespace. `s` must be valid UTF-8.
fn trimmedEndLen(s: []const u8) usize {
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

fn isAllSpace(s: []const u8) bool {
    return trimmedEndLen(s) == 0;
}

fn trimSpace(s: []const u8) []const u8 {
    const end = trimmedEndLen(s);
    var start: usize = 0;
    while (start < end) {
        const n = std.unicode.utf8ByteSequenceLength(s[start]) catch break;
        if (start + n > end) break;
        const cp = std.unicode.utf8Decode(s[start .. start + n]) catch break;
        if (!isPySpace(cp)) break;
        start += n;
    }
    return s[start..end];
}

/// Finds the tool name in the raw tool-call JSON the way the reference does:
/// the first match of `"name"\s*:\s*"([^"]*)"`, taken verbatim. Returns null
/// while there is no complete match.
pub fn findToolName(raw: []const u8) ?[]const u8 {
    const needle = "\"name\"";
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, raw, from, needle)) |at| {
        from = at + 1;
        var i = at + needle.len;
        while (i < raw.len and isPySpace(raw[i])) i += 1;
        if (i >= raw.len or raw[i] != ':') continue;
        i += 1;
        while (i < raw.len and isPySpace(raw[i])) i += 1;
        if (i >= raw.len or raw[i] != '"') continue;
        const close = std.mem.indexOfScalarPos(u8, raw, i + 1, '"') orelse continue;
        return raw[i + 1 .. close];
    }
    return null;
}

/// Incremental version of the reference's `extract_json_member_object(raw,
/// "args")`: finds the top-level `args` member of the tool-call wrapper and
/// passes its object value through verbatim, byte by byte, as it arrives.
const ArgsScanner = struct {
    phase: Phase = .seeking,
    depth: i32 = 0,
    in_string: bool = false,
    escape: bool = false,
    /// Start (after the quote) of the string being read while seeking.
    string_start: usize = 0,
    /// Whether the last string closed at depth 1 was `args`.
    last_is_args: bool = false,
    /// Number of bytes consumed so far.
    offset: usize = 0,

    const Phase = enum {
        /// Looking for `"args":` at depth 1.
        seeking,
        /// After the colon, skipping whitespace before the value.
        before_value,
        /// Inside the object value.
        in_value,
        /// The value closed; the rest of the wrapper is ignored.
        done,
        /// The member exists but its value is not an object.
        not_an_object,
    };

    /// Consumes `bytes` (the continuation of `raw_so_far`, which already
    /// includes them) and appends the argument text they contribute to `out`.
    fn feed(s: *ArgsScanner, gpa: Allocator, raw_so_far: []const u8, bytes: []const u8, out: *std.ArrayList(u8)) Allocator.Error!void {
        for (bytes) |ch| {
            const i = s.offset;
            s.offset += 1;
            switch (s.phase) {
                .seeking => {
                    if (s.escape) {
                        s.escape = false;
                    } else if (s.in_string) {
                        if (ch == '\\') {
                            s.escape = true;
                        } else if (ch == '"') {
                            s.in_string = false;
                            if (s.depth == 1) s.last_is_args = std.mem.eql(u8, raw_so_far[s.string_start..i], "args");
                        }
                    } else switch (ch) {
                        '"' => {
                            s.in_string = true;
                            s.string_start = i + 1;
                        },
                        ':' => if (s.depth == 1 and s.last_is_args) {
                            s.phase = .before_value;
                        },
                        '{', '[' => s.depth += 1,
                        '}', ']' => s.depth -= 1,
                        else => {},
                    }
                },
                .before_value => switch (ch) {
                    ' ', '\t', '\r', '\n' => {},
                    '{' => {
                        s.phase = .in_value;
                        s.depth = 1;
                        s.in_string = false;
                        s.escape = false;
                        try out.append(gpa, ch);
                    },
                    else => s.phase = .not_an_object,
                },
                .in_value => {
                    try out.append(gpa, ch);
                    if (s.escape) {
                        s.escape = false;
                    } else if (s.in_string) {
                        if (ch == '\\') s.escape = true else if (ch == '"') s.in_string = false;
                    } else switch (ch) {
                        '"' => s.in_string = true,
                        '{' => s.depth += 1,
                        '}' => {
                            s.depth -= 1;
                            if (s.depth == 0) s.phase = .done;
                        },
                        else => {},
                    }
                },
                .done, .not_an_object => {},
            }
        }
    }
};

const ToolSlot = struct {
    /// Raw text of the tool block.
    raw: std.ArrayList(u8) = .empty,
    scanner: ArgsScanner = .{},
    /// Argument text produced by the scanner but not yet handed out.
    pending_args: std.ArrayList(u8) = .empty,
    /// Text of the message header the block was opened under.
    header: []u8 = &.{},
    name: ?[]u8 = null,
    id: [30]u8 = undefined,
    /// Index among the emitted calls, set once the call has been announced.
    index: ?usize = null,

    fn deinit(s: *ToolSlot, gpa: Allocator) void {
        s.raw.deinit(gpa);
        s.pending_args.deinit(gpa);
        gpa.free(s.header);
        if (s.name) |n| gpa.free(n);
    }
};

pub const Parser = struct {
    gpa: Allocator,
    tok: *const Tokenizer,
    opts: Options,
    state: State = .header,
    decoder: tk.StreamDecoder,
    stop_filter: tk.StopFilter,
    prng: std.Random.DefaultPrng,

    /// The model closed its turn, or produced a token that must not be continued past.
    ended: bool = false,
    /// A stop string matched; `stop_filter.matched` says which.
    stop_matched: bool = false,

    header: std.ArrayList(u8) = .empty,
    /// Whitespace-only content waiting for something visible to follow.
    deferred_content: std.ArrayList(u8) = .empty,
    content_has_visible: bool = false,
    /// Trailing whitespace of the reasoning so far, emitted only if more
    /// reasoning text follows.
    deferred_reasoning: std.ArrayList(u8) = .empty,

    slot: ?ToolSlot = null,
    /// A tool block has been opened (even if it did not yield a call).
    any_tool_block: bool = false,
    /// Number of tool calls announced so far.
    tool_calls_emitted: usize = 0,

    in_reasoning_count: bool = false,
    /// Tokens inside thinking blocks, as usage reports them.
    reasoning_tokens: usize = 0,

    /// Backing storage of the delta handed out by the current call.
    scratch: std.heap.ArenaAllocator,
    out_reasoning: std.ArrayList(u8) = .empty,
    out_content: std.ArrayList(u8) = .empty,
    out_tools: std.ArrayList(ToolCallDelta) = .empty,

    pub fn init(gpa: Allocator, tok: *const Tokenizer, opts: Options) Parser {
        return .{
            .gpa = gpa,
            .tok = tok,
            .opts = opts,
            .decoder = .init(tok),
            .stop_filter = .init(gpa, opts.stop),
            .prng = .init(opts.id_seed),
            .scratch = .init(gpa),
        };
    }

    pub fn deinit(p: *Parser) void {
        p.header.deinit(p.gpa);
        p.deferred_content.deinit(p.gpa);
        p.deferred_reasoning.deinit(p.gpa);
        p.stop_filter.deinit();
        if (p.slot) |*s| s.deinit(p.gpa);
        p.scratch.deinit();
    }

    /// True once no further tokens should be fed.
    pub fn done(p: *const Parser) bool {
        return p.ended or p.stop_matched;
    }

    fn beginCall(p: *Parser) void {
        _ = p.scratch.reset(.retain_capacity);
        p.out_reasoning = .empty;
        p.out_content = .empty;
        p.out_tools = .empty;
    }

    fn delta(p: *Parser) Delta {
        return .{ .reasoning = p.out_reasoning.items, .content = p.out_content.items, .tool_calls = p.out_tools.items };
    }

    /// Feeds one generated token id.
    pub fn feed(p: *Parser, id: TokenId) Allocator.Error!Delta {
        p.beginCall();
        if (p.done()) return .{};
        p.countReasoningToken(id);
        if (p.tok.isSpecial(id)) {
            try p.flushText();
            if (!p.stop_matched) try p.onSpecial(id);
        } else {
            const a = p.scratch.allocator();
            var text: std.ArrayList(u8) = .empty;
            try p.decoder.feed(a, id, &text);
            try p.onDecoded(text.items);
        }
        return p.delta();
    }

    /// Ends the response: flushes held-back text and closes an open block.
    pub fn finish(p: *Parser) Allocator.Error!Delta {
        p.beginCall();
        try p.flushText();
        switch (p.state) {
            .tool_args => try p.endToolCall(false),
            .header => {
                try p.emitContent(p.header.items);
                p.header.clearRetainingCapacity();
            },
            .content, .reasoning => {},
        }
        p.state = .content;
        // Whitespace-only content is kept only when no tool block was opened.
        if (p.deferred_content.items.len != 0 and !p.any_tool_block) {
            try p.out_content.appendSlice(p.scratch.allocator(), p.deferred_content.items);
        }
        p.deferred_content.clearRetainingCapacity();
        p.deferred_reasoning.clearRetainingCapacity();
        return p.delta();
    }

    /// Reasoning tokens are those between <|content_thinking|> and the next
    /// block or turn end.
    fn countReasoningToken(p: *Parser, id: TokenId) void {
        if (id == special.content_thinking) {
            p.in_reasoning_count = true;
        } else if (id == special.end_message or id == special.content_model_end_sampling) {
            p.in_reasoning_count = false;
        } else if (p.in_reasoning_count) {
            p.reasoning_tokens += 1;
        }
    }

    /// Runs decoded text through the stop filter and into the current state.
    fn onDecoded(p: *Parser, text: []const u8) Allocator.Error!void {
        if (text.len == 0) return;
        var released: std.ArrayList(u8) = .empty;
        if (try p.stop_filter.feed(p.scratch.allocator(), text, &released)) p.stop_matched = true;
        try p.onText(released.items);
    }

    /// Releases text held back by the detokenizer and the stop filter. Stop
    /// strings do not match across block markers.
    fn flushText(p: *Parser) Allocator.Error!void {
        const a = p.scratch.allocator();
        var tail: std.ArrayList(u8) = .empty;
        try p.decoder.flush(a, &tail);
        try p.onDecoded(tail.items);
        if (p.stop_matched) return;
        var released: std.ArrayList(u8) = .empty;
        try p.stop_filter.flush(a, &released);
        try p.onText(released.items);
    }

    fn onText(p: *Parser, text: []const u8) Allocator.Error!void {
        if (text.len == 0) return;
        switch (p.state) {
            .header => try p.header.appendSlice(p.gpa, text),
            .content => try p.emitContent(text),
            .reasoning => try p.emitReasoning(text),
            .tool_args => try p.onToolText(text),
        }
    }

    fn emitContent(p: *Parser, text: []const u8) Allocator.Error!void {
        if (text.len == 0) return;
        const a = p.scratch.allocator();
        if (p.content_has_visible) return p.out_content.appendSlice(a, text);
        if (isAllSpace(text)) {
            // Leading whitespace waits; next to tool calls it is dropped.
            if (p.any_tool_block) {
                p.deferred_content.clearRetainingCapacity();
            } else {
                try p.deferred_content.appendSlice(p.gpa, text);
            }
            return;
        }
        p.content_has_visible = true;
        try p.out_content.appendSlice(a, p.deferred_content.items);
        p.deferred_content.clearRetainingCapacity();
        try p.out_content.appendSlice(a, text);
    }

    fn emitReasoning(p: *Parser, text: []const u8) Allocator.Error!void {
        try p.deferred_reasoning.appendSlice(p.gpa, text);
        const all = p.deferred_reasoning.items;
        const keep_from = trimmedEndLen(all);
        try p.out_reasoning.appendSlice(p.scratch.allocator(), all[0..keep_from]);
        std.mem.copyForwards(u8, all[0 .. all.len - keep_from], all[keep_from..]);
        p.deferred_reasoning.shrinkRetainingCapacity(all.len - keep_from);
    }

    fn onSpecial(p: *Parser, id: TokenId) Allocator.Error!void {
        switch (id) {
            special.message_model => switch (p.state) {
                .content, .header => {
                    p.header.clearRetainingCapacity();
                    p.state = .header;
                },
                .reasoning, .tool_args => try p.onText(p.tok.tokenBytes(id)),
            },
            special.content_text, special.content_invoke_tool_text, special.content_tool_error => switch (p.state) {
                .content, .header => {
                    p.header.clearRetainingCapacity();
                    p.state = .content;
                },
                .reasoning, .tool_args => try p.onText(p.tok.tokenBytes(id)),
            },
            special.content_thinking => switch (p.state) {
                .content, .header => {
                    p.header.clearRetainingCapacity();
                    p.state = .reasoning;
                },
                .reasoning => {},
                .tool_args => try p.onText(p.tok.tokenBytes(id)),
            },
            special.content_invoke_tool_json => switch (p.state) {
                .content, .header, .reasoning => {
                    try p.startToolCall();
                    p.header.clearRetainingCapacity();
                    p.state = .tool_args;
                },
                .tool_args => try p.onText(p.tok.tokenBytes(id)),
            },
            special.end_message, special.content_model_end_sampling => {
                switch (p.state) {
                    .content, .reasoning => {},
                    .tool_args => try p.endToolCall(true),
                    // A header that is closed without a content kind is text.
                    .header => {
                        try p.emitContent(p.header.items);
                        p.header.clearRetainingCapacity();
                    },
                }
                p.state = .content;
                if (id == special.content_model_end_sampling) p.ended = true;
            },
            // The model must not speak for another role; treat it as the end
            // of the turn.
            special.message_user, special.message_system, special.message_tool, special.endoftext => p.ended = true,
            // Every other special token carries no meaning in a response.
            else => {},
        }
    }

    fn startToolCall(p: *Parser) Allocator.Error!void {
        if (p.opts.suppress_tool_calls) return;
        p.any_tool_block = true;
        var slot: ToolSlot = .{};
        slot.header = try p.gpa.dupe(u8, if (p.state == .header) p.header.items else "");
        p.slot = slot;
    }

    fn onToolText(p: *Parser, text: []const u8) Allocator.Error!void {
        const slot = if (p.slot) |*s| s else return;
        try slot.raw.appendSlice(p.gpa, text);
        try slot.scanner.feed(p.gpa, slot.raw.items, text, &slot.pending_args);
        if (slot.name == null) {
            const name = findToolName(slot.raw.items) orelse return;
            const trimmed = trimSpace(name);
            if (trimmed.len == 0) return;
            slot.name = try p.gpa.dupe(u8, trimmed);
        }
        try p.emitToolDelta(slot);
    }

    /// Announces the call if that has not happened yet and hands out the
    /// pending argument text. Requires `slot.name`.
    fn emitToolDelta(p: *Parser, slot: *ToolSlot) Allocator.Error!void {
        const a = p.scratch.allocator();
        const first = slot.index == null;
        if (first) {
            slot.index = p.tool_calls_emitted;
            p.tool_calls_emitted += 1;
            var random: [8]u8 = undefined;
            p.prng.random().bytes(&random);
            _ = std.fmt.bufPrint(&slot.id, "chatcmpl-tool-{x}", .{&random}) catch unreachable;
        } else if (slot.pending_args.items.len == 0) return;
        try p.out_tools.append(a, .{
            .index = slot.index.?,
            .id = if (first) try a.dupe(u8, &slot.id) else null,
            .name = if (first) try a.dupe(u8, slot.name.?) else null,
            .arguments = try a.dupe(u8, slot.pending_args.items),
        });
        slot.pending_args.clearRetainingCapacity();
    }

    /// Closes the open tool block. `closed` tells whether the model ended
    /// the block itself (as opposed to the output being cut off).
    fn endToolCall(p: *Parser, closed: bool) Allocator.Error!void {
        var slot = p.slot orelse return;
        p.slot = null;
        defer slot.deinit(p.gpa);

        if (slot.name == null) {
            // No usable "name" member. A complete block falls back to its
            // header; a block cut off before its name is no call at all.
            const header = trimSpace(slot.header);
            if (!closed or header.len == 0) return;
            slot.name = try p.gpa.dupe(u8, header);
        }
        switch (slot.scanner.phase) {
            .seeking, .before_value => try slot.pending_args.appendSlice(p.gpa, "{}"),
            .in_value, .done => {},
            .not_an_object => {
                slot.pending_args.clearRetainingCapacity();
                try fallbackArguments(p.gpa, slot.raw.items, &slot.pending_args);
            },
        }
        try p.emitToolDelta(&slot);
    }
};

/// Arguments for a tool block whose `args` member is not an object, as the
/// reference derives them: the member's value if it is a string, otherwise
/// the value re-serialised; the raw text if the block is not a JSON object.
fn fallbackArguments(gpa: Allocator, raw: []const u8, out: *std.ArrayList(u8)) Allocator.Error!void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const text = trimSpace(raw);
    const parsed = json.parse(arena, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidJson => return out.appendSlice(gpa, text),
    };
    if (parsed != .object) return out.appendSlice(gpa, text);
    const value = parsed.get("args") orelse return out.appendSlice(gpa, "{}");
    if (value == .string) return out.appendSlice(gpa, value.string);
    json.writePythonDefault(gpa, out, value) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NonFiniteNumber => return out.appendSlice(gpa, text),
    };
}

pub const ToolCall = struct { id: []const u8, name: []const u8, arguments: []const u8 };

/// Collects deltas into a complete message (for non-streaming responses).
pub const Accumulator = struct {
    arena: Allocator,
    reasoning: std.ArrayList(u8) = .empty,
    content: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(Call) = .empty,

    const Call = struct { id: []const u8, name: []const u8, arguments: std.ArrayList(u8) };

    /// Everything is allocated from `arena` and lives as long as it does.
    pub fn init(arena: Allocator) Accumulator {
        return .{ .arena = arena };
    }

    pub fn add(acc: *Accumulator, d: Delta) Allocator.Error!void {
        try acc.reasoning.appendSlice(acc.arena, d.reasoning);
        try acc.content.appendSlice(acc.arena, d.content);
        for (d.tool_calls) |tc| {
            if (tc.index == acc.calls.items.len) {
                try acc.calls.append(acc.arena, .{
                    .id = try acc.arena.dupe(u8, tc.id orelse ""),
                    .name = try acc.arena.dupe(u8, tc.name orelse ""),
                    .arguments = .empty,
                });
            }
            try acc.calls.items[tc.index].arguments.appendSlice(acc.arena, tc.arguments);
        }
    }

    pub fn toolCalls(acc: *const Accumulator) Allocator.Error![]ToolCall {
        const out = try acc.arena.alloc(ToolCall, acc.calls.items.len);
        for (acc.calls.items, out) |c, *o| o.* = .{ .id = c.id, .name = c.name, .arguments = c.arguments.items };
        return out;
    }
};

// ---------------------------------------------------------------------------
// Tests

const support = @import("../test_support.zig");

const Parsed = struct {
    reasoning: []const u8,
    content: []const u8,
    calls: []ToolCall,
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

test "blocks: reasoning, text, tool call" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tok = try support.tokenizer();

    const r = try parseText(arena, tok, "<|message_model|><|content_thinking|>Let me think.\n\n<|end_message|>" ++
        "<|message_model|><|content_text|>Checking the weather.<|end_message|>" ++
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Zürich\",\"n\":{\"a\":[1,\"}\"]}}}<|end_message|>" ++
        "<|message_model|>noargs<|content_invoke_tool_json|>{\"name\":\"noargs\"}<|end_message|>" ++
        "<|content_model_end_sampling|>ignored", .{});
    try std.testing.expectEqualStrings("Let me think.", r.reasoning);
    try std.testing.expectEqualStrings("Checking the weather.", r.content);
    try std.testing.expectEqual(@as(usize, 2), r.calls.len);
    try std.testing.expectEqualStrings("get_weather", r.calls[0].name);
    try std.testing.expectEqualStrings("{\"city\":\"Zürich\",\"n\":{\"a\":[1,\"}\"]}}", r.calls[0].arguments);
    try std.testing.expect(std.mem.startsWith(u8, r.calls[0].id, "chatcmpl-tool-"));
    try std.testing.expectEqual(@as(usize, 30), r.calls[0].id.len);
    try std.testing.expectEqualStrings("noargs", r.calls[1].name);
    try std.testing.expectEqualStrings("{}", r.calls[1].arguments);
    try std.testing.expect(r.ended);
}

test "whitespace rules" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tok = try support.tokenizer();

    // Whitespace-only content next to a tool call is dropped.
    var r = try parseText(arena, tok, "<|message_model|><|content_text|>\n\n<|end_message|><|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}<|end_message|><|content_model_end_sampling|>", .{});
    try std.testing.expectEqualStrings("", r.content);
    try std.testing.expectEqual(@as(usize, 1), r.calls.len);

    // Without a tool call it is kept, and inner/trailing whitespace is content.
    r = try parseText(arena, tok, "<|message_model|><|content_text|>\n\n<|end_message|><|content_model_end_sampling|>", .{});
    try std.testing.expectEqualStrings("\n\n", r.content);
    r = try parseText(arena, tok, "<|message_model|><|content_text|>  a  \n<|end_message|><|message_model|><|content_text|> b <|end_message|>", .{});
    try std.testing.expectEqualStrings("  a  \n b ", r.content);

    // Reasoning loses its trailing whitespace only; blocks concatenate.
    r = try parseText(arena, tok, "<|message_model|><|content_thinking|> a \n<|end_message|><|message_model|><|content_thinking|>b\n \n<|end_message|><|message_model|><|content_text|>x", .{});
    try std.testing.expectEqualStrings(" a \nb", r.reasoning);
    try std.testing.expectEqualStrings("x", r.content);
}

test "headers, stray tokens and role tokens" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tok = try support.tokenizer();

    // Header text before a content kind is metadata, not content.
    var r = try parseText(arena, tok, "<|message_model|>some_name<|content_text|>hello<|end_message|>", .{});
    try std.testing.expectEqualStrings("hello", r.content);
    // A header closed without a content kind is text.
    r = try parseText(arena, tok, "<|message_model|>loose text<|end_message|>", .{});
    try std.testing.expectEqualStrings("loose text", r.content);
    // The tool name falls back to the header when the JSON has none.
    r = try parseText(arena, tok, "<|message_model|>from_header<|content_invoke_tool_json|>{\"args\":{\"a\":1}}<|end_message|>", .{});
    try std.testing.expectEqualStrings("from_header", r.calls[0].name);
    try std.testing.expectEqualStrings("{\"a\":1}", r.calls[0].arguments);
    // Unused special tokens vanish; a foreign role token ends the turn.
    r = try parseText(arena, tok, "<|message_model|><|content_text|>a<|unused_200050|>b<|end_message|><|message_user|><|content_text|>not mine", .{});
    try std.testing.expectEqualStrings("ab", r.content);
    try std.testing.expect(r.ended);
    // Tool calls can be suppressed.
    r = try parseText(arena, tok, "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}<|end_message|><|message_model|><|content_text|>t<|end_message|>", .{ .suppress_tool_calls = true });
    try std.testing.expectEqual(@as(usize, 0), r.calls.len);
    try std.testing.expectEqualStrings("t", r.content);
    // Truncated mid-arguments: the partial object text is what was produced.
    r = try parseText(arena, tok, "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"q\":\"unfinis", .{});
    try std.testing.expectEqualStrings("{\"q\":\"unfinis", r.calls[0].arguments);
    // args that is not an object.
    r = try parseText(arena, tok, "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":[1,2]}<|end_message|>", .{});
    try std.testing.expectEqualStrings("[1, 2]", r.calls[0].arguments);
}

test "stop strings cut the output" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tok = try support.tokenizer();
    const r = try parseText(arena, tok, "<|message_model|><|content_text|>one two three four<|end_message|>", .{ .stop = &.{"three"} });
    try std.testing.expectEqualStrings("one two ", r.content);
}

test "recorded reference outputs replay to the same message" {
    const gpa = std.testing.allocator;
    const tok = try support.tokenizer();
    const data = try support.readGolden(gpa, "parse_recordings.jsonl");
    defer gpa.free(data);

    var checked: usize = 0;
    var lines = std.mem.tokenizeScalar(u8, data, '\n');
    while (lines.next()) |line| {
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const rec = try json.parse(arena, line);
        const name = rec.get("name").?.string;
        const id_values = rec.get("token_ids").?.array;
        const ids = try arena.alloc(TokenId, id_values.len);
        for (id_values, ids) |v, *id| id.* = @intCast(v.asInt().?);
        const suppress = if (rec.get("suppress_tool_calls")) |s| s.bool else false;

        const r = try parseIds(arena, tok, ids, .{ .suppress_tool_calls = suppress });
        errdefer std.debug.print("recording {s} failed\n", .{name});
        const truncated = std.mem.eql(u8, rec.get("finish_reason").?.string, "length");
        // A non-streaming record carries the parsed message; a streaming
        // record the accumulated stream deltas. In a truncated stream the
        // reference withholds the unfinished tail of the arguments, so tool
        // calls are compared for complete streams only.
        const is_stream = rec.get("stream_message") != null;
        const msg = rec.get(if (is_stream) "stream_message" else "message").?;
        try std.testing.expectEqualStrings(if (msg.getNonNull("content")) |c| c.string else "", r.content);
        try std.testing.expectEqualStrings(if (msg.getNonNull("reasoning")) |c| c.string else "", r.reasoning);
        if (!(is_stream and truncated)) {
            const expected_calls: []const json.Value = if (msg.getNonNull("tool_calls")) |c| c.array else &.{};
            try std.testing.expectEqual(expected_calls.len, r.calls.len);
            for (expected_calls, r.calls) |e, a| {
                const f = e.get("function").?;
                try std.testing.expectEqualStrings(f.get("name").?.string, a.name);
                try std.testing.expectEqualStrings(f.get("arguments").?.string, a.arguments);
            }
        }
        try std.testing.expectEqual(@as(usize, @intCast(rec.get("reasoning_tokens").?.asInt().?)), r.reasoning_tokens);
        checked += 1;
    }
    try std.testing.expect(checked >= 5);
}

test "deltas are independent of where the token stream is cut" {
    // Feeding token by token (what the server does) must give the same
    // message as the accumulated text, including when multi-byte characters
    // and JSON structure are split across tokens.
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tok = try support.tokenizer();
    const text = "<|message_model|><|content_thinking|>思考中… 🤔\n<|end_message|>" ++
        "<|message_model|><|content_text|>Grüße 🌍!\n<|end_message|>" ++
        "<|message_model|>t<|content_invoke_tool_json|>{ \"name\" : \"t\" , \"args\" : {\"s\":\"a\\\"}{\\\\\",\"e\":\"😀\"} }<|end_message|><|content_model_end_sampling|>";
    var ids: std.ArrayList(TokenId) = .empty;
    try tok.encodeWithSpecials(arena, text, &ids);

    var p = Parser.init(std.testing.allocator, tok, .{});
    defer p.deinit();
    var acc = Accumulator.init(arena);
    var arg_deltas: usize = 0;
    for (ids.items) |id| {
        const d = try p.feed(id);
        try std.testing.expect(std.unicode.utf8ValidateSlice(d.content));
        try std.testing.expect(std.unicode.utf8ValidateSlice(d.reasoning));
        for (d.tool_calls) |tc| {
            try std.testing.expect(std.unicode.utf8ValidateSlice(tc.arguments));
            arg_deltas += 1;
        }
        try acc.add(d);
    }
    try acc.add(try p.finish());
    try std.testing.expectEqualStrings("思考中… 🤔", acc.reasoning.items);
    try std.testing.expectEqualStrings("Grüße 🌍!\n", acc.content.items);
    const calls = try acc.toolCalls();
    try std.testing.expectEqualStrings("{\"s\":\"a\\\"}{\\\\\",\"e\":\"😀\"}", calls[0].arguments);
    try std.testing.expect(arg_deltas > 2);
}
