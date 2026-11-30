//! Checks the tokenizer against golden files produced by
//! tools/gen_tokenizer_golden.py and tools/gen_qwen_tokenizer_golden.py (see
//! those scripts for the file formats). Version 2 files additionally record,
//! per encoded string, the text the reference decodes the ids to when that
//! differs from the input (normalization changes it).
const std = @import("std");
const Allocator = std.mem.Allocator;
const tk = @import("tokenizer.zig");
const Tokenizer = tk.Tokenizer;
const TokenId = tk.TokenId;

pub const Result = struct {
    /// Number of strings encoded and compared.
    checked: usize = 0,
    mismatched: usize = 0,
    /// Number of strings whose decoded ids did not reproduce the input.
    round_trip_failed: usize = 0,
};

const Cursor = struct {
    data: []const u8,
    pos: usize = 0,

    fn done(c: *const Cursor) bool {
        return c.pos >= c.data.len;
    }

    fn varint(c: *Cursor) !u32 {
        var value: u32 = 0;
        var shift: u5 = 0;
        while (true) {
            if (c.pos >= c.data.len) return error.TruncatedGolden;
            const b = c.data[c.pos];
            c.pos += 1;
            value |= @as(u32, b & 0x7F) << shift;
            if (b & 0x80 == 0) return value;
            shift += 7;
        }
    }

    fn bytes(c: *Cursor, n: usize) ![]const u8 {
        if (c.pos + n > c.data.len) return error.TruncatedGolden;
        defer c.pos += n;
        return c.data[c.pos .. c.pos + n];
    }

    /// Version 2 records: the reference's decoded text when it differs from
    /// the input, else null. (Count 0 means "same", otherwise length + 1.)
    fn decodedText(c: *Cursor) !?[]const u8 {
        const n = try c.varint();
        if (n == 0) return null;
        return try c.bytes(n - 1);
    }

    fn ids(c: *Cursor, gpa: Allocator, out: *std.ArrayList(TokenId)) !void {
        out.clearRetainingCapacity();
        const n = try c.varint();
        try out.ensureTotalCapacity(gpa, n);
        for (0..n) |_| out.appendAssumeCapacity(try c.varint());
    }
};

/// How many mismatches are printed in detail before only counting.
const max_reported = 10;

fn report(kind: []const u8, text: []const u8, expected: []const TokenId, actual: []const TokenId) void {
    std.debug.print("{s} mismatch for \"{f}\"\n  expected {any}\n  actual   {any}\n", .{
        kind, std.zig.fmtString(text[0..@min(text.len, 200)]), expected[0..@min(expected.len, 40)], actual[0..@min(actual.len, 40)],
    });
}

/// Checks a "TKG1" cases file: every text is encoded in its recorded mode and
/// compared with the reference ids; the ids are also decoded back and
/// compared with the text.
pub fn checkCases(gpa: Allocator, tok: *const Tokenizer, data: []const u8) !Result {
    var c: Cursor = .{ .data = data };
    const magic = try c.bytes(4);
    if (!std.mem.eql(u8, magic, "TKG1") and !std.mem.eql(u8, magic, "TKG2")) return error.BadGoldenMagic;
    const v2 = magic[3] == '2';
    var result: Result = .{};
    var expected: std.ArrayList(TokenId) = .empty;
    defer expected.deinit(gpa);
    var actual: std.ArrayList(TokenId) = .empty;
    defer actual.deinit(gpa);
    var decoded: std.ArrayList(u8) = .empty;
    defer decoded.deinit(gpa);

    while (!c.done()) {
        const mode = (try c.bytes(1))[0];
        const text = try c.bytes(try c.varint());
        try c.ids(gpa, &expected);
        const want_text = if (v2) (try c.decodedText()) orelse text else text;
        actual.clearRetainingCapacity();
        if (mode == 0) {
            try tok.encodeText(gpa, text, &actual);
        } else {
            try tok.encodeWithSpecials(gpa, text, &actual);
        }
        result.checked += 1;
        if (!std.mem.eql(TokenId, expected.items, actual.items)) {
            result.mismatched += 1;
            if (result.mismatched <= max_reported) report(if (mode == 0) "plain" else "with-specials", text, expected.items, actual.items);
        }
        decoded.clearRetainingCapacity();
        try tok.decode(gpa, expected.items, false, &decoded);
        if (!std.mem.eql(u8, decoded.items, want_text)) result.round_trip_failed += 1;
    }
    return result;
}

/// Checks a "TKS1" sweep file: each listed code point is encoded inside every
/// context of the file.
pub fn checkSweep(gpa: Allocator, tok: *const Tokenizer, data: []const u8) !Result {
    var c: Cursor = .{ .data = data };
    const magic = try c.bytes(4);
    if (!std.mem.eql(u8, magic, "TKS1") and !std.mem.eql(u8, magic, "TKS2")) return error.BadGoldenMagic;
    const v2 = magic[3] == '2';
    const Context = struct { prefix: []const u8, suffix: []const u8 };
    var contexts: [16]Context = undefined;
    const n_ctx = try c.varint();
    if (n_ctx > contexts.len) return error.BadGolden;
    for (contexts[0..n_ctx]) |*ctx| {
        ctx.prefix = try c.bytes(try c.varint());
        ctx.suffix = try c.bytes(try c.varint());
    }

    var result: Result = .{};
    var expected: std.ArrayList(TokenId) = .empty;
    defer expected.deinit(gpa);
    var actual: std.ArrayList(TokenId) = .empty;
    defer actual.deinit(gpa);
    var decoded: std.ArrayList(u8) = .empty;
    defer decoded.deinit(gpa);
    var text_buf: [64]u8 = undefined;

    while (!c.done()) {
        const cp: u21 = @intCast(try c.varint());
        for (contexts[0..n_ctx]) |ctx| {
            var w: std.Io.Writer = .fixed(&text_buf);
            try w.writeAll(ctx.prefix);
            var enc: [4]u8 = undefined;
            const n = try std.unicode.utf8Encode(cp, &enc);
            try w.writeAll(enc[0..n]);
            try w.writeAll(ctx.suffix);
            const text = w.buffered();

            try c.ids(gpa, &expected);
            const want_text = if (v2) (try c.decodedText()) orelse text else text;
            actual.clearRetainingCapacity();
            try tok.encodeText(gpa, text, &actual);
            result.checked += 1;
            if (!std.mem.eql(TokenId, expected.items, actual.items)) {
                result.mismatched += 1;
                if (result.mismatched <= max_reported) report("sweep", text, expected.items, actual.items);
            }
            decoded.clearRetainingCapacity();
            try tok.decode(gpa, expected.items, false, &decoded);
            if (!std.mem.eql(u8, decoded.items, want_text)) result.round_trip_failed += 1;
        }
    }
    return result;
}

/// Checks a golden file of either kind, selected by its magic.
pub fn checkFile(gpa: Allocator, tok: *const Tokenizer, data: []const u8) !Result {
    if (std.mem.startsWith(u8, data, "TKS")) return checkSweep(gpa, tok, data);
    return checkCases(gpa, tok, data);
}

const support = @import("../test_support.zig");

fn expectClean(name: []const u8) !void {
    const gpa = std.testing.allocator;
    const tok = try support.tokenizer();
    const data = try support.readGolden(gpa, name);
    defer gpa.free(data);
    const r = try checkFile(gpa, tok, data);
    try std.testing.expect(r.checked > 1000);
    try std.testing.expectEqual(@as(usize, 0), r.mismatched);
    try std.testing.expectEqual(@as(usize, 0), r.round_trip_failed);
}

test "golden cases: torture, README, fuzz" {
    try expectClean("tok_cases.bin");
}

test "golden sweep subset" {
    try expectClean("tok_sweep.bin");
}

test "long pieces: heap merge equals quadratic merge" {
    // Pieces around the size threshold exercise both merge loops; the golden
    // cases cover long runs, this checks the two agree on arbitrary input.
    const gpa = std.testing.allocator;
    const tok = try support.tokenizer();
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();
    var a: std.ArrayList(TokenId) = .empty;
    defer a.deinit(gpa);
    var b: std.ArrayList(TokenId) = .empty;
    defer b.deinit(gpa);
    var buf: [90]u8 = undefined;
    for (0..2000) |_| {
        const n = rand.intRangeAtMost(usize, 2, buf.len);
        for (buf[0..n]) |*ch| ch.* = "abcdeXYZ01-_ \xc3\xa9"[rand.uintLessThan(usize, 15)];
        a.clearRetainingCapacity();
        b.clearRetainingCapacity();
        try tok.mergeSmall(gpa, buf[0..n], &a);
        try tok.mergeLarge(gpa, buf[0..n], &b);
        try std.testing.expectEqualSlices(TokenId, a.items, b.items);
    }
}

test "stream decoder emits only complete sequences" {
    const gpa = std.testing.allocator;
    const tok = try support.tokenizer();
    const text = "Grüße, 世界! 👨‍👩‍👧‍👦 naïve — fin";
    var ids: std.ArrayList(TokenId) = .empty;
    defer ids.deinit(gpa);
    try tok.encodeText(gpa, text, &ids);
    var dec = tk.StreamDecoder.init(tok);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    for (ids.items) |id| {
        try dec.feed(gpa, id, &out);
        try std.testing.expect(std.unicode.utf8ValidateSlice(out.items));
    }
    try dec.flush(gpa, &out);
    try std.testing.expectEqualStrings(text, out.items);

    // Feeding the raw bytes one at a time must behave the same way.
    var dec2 = tk.StreamDecoder.init(tok);
    out.clearRetainingCapacity();
    for (text) |byte| {
        try dec2.feedBytes(gpa, &.{byte}, &out);
        try std.testing.expect(std.unicode.utf8ValidateSlice(out.items));
    }
    try std.testing.expectEqualStrings(text, out.items);
}

fn expectCleanQwen(name: []const u8) !void {
    const gpa = std.testing.allocator;
    const tok = try support.qwenTokenizer();
    const data = try support.readGolden(gpa, name);
    defer gpa.free(data);
    const r = try checkFile(gpa, tok, data);
    try std.testing.expect(r.checked > 1000);
    try std.testing.expectEqual(@as(usize, 0), r.mismatched);
    try std.testing.expectEqual(@as(usize, 0), r.round_trip_failed);
}

test "qwen golden cases: torture, README, fuzz" {
    try expectCleanQwen("qwen_tok/tok_cases.bin");
}

test "qwen golden sweep subset" {
    try expectCleanQwen("qwen_tok/tok_sweep.bin");
}

test "qwen: long pieces, heap merge equals quadratic merge" {
    const gpa = std.testing.allocator;
    const tok = try support.qwenTokenizer();
    var prng = std.Random.DefaultPrng.init(43);
    const rand = prng.random();
    var a: std.ArrayList(TokenId) = .empty;
    defer a.deinit(gpa);
    var b: std.ArrayList(TokenId) = .empty;
    defer b.deinit(gpa);
    var buf: [90]u8 = undefined;
    for (0..2000) |_| {
        const n = rand.intRangeAtMost(usize, 2, buf.len);
        for (buf[0..n]) |*ch| ch.* = "abcdeXYZ01-_ \xc3\xa9"[rand.uintLessThan(usize, 15)];
        a.clearRetainingCapacity();
        b.clearRetainingCapacity();
        try tok.bpeSmall(gpa, buf[0..n], &a);
        try tok.bpeLarge(gpa, buf[0..n], &b);
        try std.testing.expectEqualSlices(TokenId, a.items, b.items);
    }
}

test "qwen: recorded prompts decode and re-encode to the same ids" {
    const gpa = std.testing.allocator;
    const tok = try support.qwenTokenizer();
    const json = @import("../json_canon.zig");
    var checked: usize = 0;
    for ([_][]const u8{ "short_fact", "short_de", "code", "medium_600", "long_2500" }) |name| {
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const path = try std.fmt.allocPrint(arena, "qwen_vllm/{s}.json", .{name});
        const data = try support.readGolden(arena, path);
        const rec = try json.parse(arena, data);
        const ids = try arena.alloc(TokenId, rec.get("prompt_ids").?.array.len);
        for (rec.get("prompt_ids").?.array, ids) |v, *id| id.* = @intCast(v.asInt().?);
        var text: std.ArrayList(u8) = .empty;
        try tok.decode(arena, ids, false, &text);
        var again: std.ArrayList(TokenId) = .empty;
        try tok.encodeWithSpecials(arena, text.items, &again);
        try std.testing.expectEqualSlices(TokenId, ids, again.items);
        // Generated text re-encodes to itself modulo the sampler's own token
        // choices, so only the decode is checked: it is valid UTF-8.
        const gen = rec.get("gen_ids").?.array;
        var gen_text: std.ArrayList(u8) = .empty;
        for (gen) |v| try tok.decode(arena, &.{@intCast(v.asInt().?)}, false, &gen_text);
        try std.testing.expect(std.unicode.utf8ValidateSlice(gen_text.items));
        checked += 1;
    }
    try std.testing.expectEqual(@as(usize, 5), checked);
}

test "qwen: added tokens, specials and decode" {
    const gpa = std.testing.allocator;
    const tok = try support.qwenTokenizer();
    var ids: std.ArrayList(TokenId) = .empty;
    defer ids.deinit(gpa);
    try tok.encodeWithSpecials(gpa, "<|im_start|>x<think></think><|im_end|>", &ids);
    try std.testing.expectEqualSlices(TokenId, &.{ 248045, 87, 248068, 248069, 248046 }, ids.items);
    // Plain mode recognises only the added tokens that are not flagged special.
    ids.clearRetainingCapacity();
    try tok.encodeText(gpa, "<|im_end|><think>", &ids);
    try std.testing.expect(ids.items.len > 2 and ids.items[ids.items.len - 1] == 248068);
    try std.testing.expect(tok.isSpecial(248046) and !tok.isSpecial(248068) and tok.isSpecial(248076) and !tok.isSpecial(1000));
    try std.testing.expectEqual(@as(u32, 248077), tok.vocabSize());
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    try tok.decode(gpa, &.{ 248045, 248068, 87, 248046 }, true, &text);
    try std.testing.expectEqualStrings("<think>x", text.items);
}
