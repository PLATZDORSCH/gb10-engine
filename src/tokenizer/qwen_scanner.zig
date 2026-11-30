//! Pre-tokenizer for Qwen3.5: splits text into the pieces that are BPE-encoded
//! independently. It is a hand-written matcher for the pattern
//!
//!   1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
//!   2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//!   3. \p{N}
//!   4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//!   5. \s*[\r\n]+
//!   6. \s+(?!\S)
//!   7. \s+
//!
//! with the semantics of a backtracking engine: at each position the
//! alternatives are tried in order and the first one that matches wins; inside
//! an alternative every quantifier is greedy and gives characters back only as
//! far as needed for the rest to match.
const std = @import("std");
const classes = @import("unicode_classes.zig");

/// Per-code-point properties, as bit flags.
const F = struct {
    /// \p{L}
    const letter: u8 = 1;
    /// \p{M}
    const mark: u8 = 2;
    /// \p{N}
    const number: u8 = 4;
    /// \s
    const space: u8 = 8;
    /// \r or \n
    const newline: u8 = 16;
};

const table_len = 0x110000;
var table: [table_len]u8 = undefined;
var table_ready = std.atomic.Value(bool).init(false);

/// Builds the code-point property table. Idempotent; concurrent calls write
/// identical bytes.
pub fn init() void {
    if (table_ready.load(.acquire)) return;
    @memset(&table, 0);
    for (classes.ranges) |r| {
        const flags: u8 = switch (r.class) {
            .other => 0,
            .lu, .ll, .lt, .lm, .lo => F.letter,
            .m => F.mark,
            .n => F.number,
        };
        @memset(table[r.first .. @as(usize, r.last) + 1], flags);
    }
    for (classes.whitespace) |cp| table[cp] |= F.space;
    table['\r'] |= F.newline;
    table['\n'] |= F.newline;
    table_ready.store(true, .release);
}

const Char = struct {
    flags: u8,
    /// Encoded length in bytes (1 for a byte that is not valid UTF-8).
    len: u8,

    /// A member of [\p{L}\p{M}].
    fn isWord(c: Char) bool {
        return c.flags & (F.letter | F.mark) != 0;
    }
};

/// Decodes the character starting at `i` (which must be in range). Bytes that
/// do not start a well-formed UTF-8 sequence are treated as one character
/// without any property.
inline fn charAt(text: []const u8, i: usize) Char {
    const b0 = text[i];
    if (b0 < 0x80) return .{ .flags = table[b0], .len = 1 };
    const n: usize = if (b0 >= 0xF0) 4 else if (b0 >= 0xE0) 3 else if (b0 >= 0xC0) 2 else return .{ .flags = 0, .len = 1 };
    if (i + n > text.len) return .{ .flags = 0, .len = 1 };
    var cp: u32 = switch (n) {
        2 => b0 & 0x1F,
        3 => b0 & 0x0F,
        else => b0 & 0x07,
    };
    for (text[i + 1 .. i + n]) |b| {
        if (b & 0xC0 != 0x80) return .{ .flags = 0, .len = 1 };
        cp = (cp << 6) | (b & 0x3F);
    }
    if (cp >= table_len) return .{ .flags = 0, .len = 1 };
    return .{ .flags = table[cp], .len = @intCast(n) };
}

/// Alternative 1 at `i`: `(?i:'s|'t|'re|'ve|'m|'ll|'d)`. Returns the end of
/// the contraction, or null. Case-insensitive matching also accepts U+017F
/// (long s) for `s`.
fn contraction(text: []const u8, i: usize) ?usize {
    if (i + 1 >= text.len or text[i] != '\'') return null;
    const b1 = text[i + 1];
    const c1 = b1 | 0x20;
    const c2: u8 = if (i + 2 < text.len) text[i + 2] | 0x20 else 0;
    switch (c1) {
        's', 't', 'm', 'd' => if (b1 < 0x80) return i + 2,
        'r', 'v' => if (b1 < 0x80 and c2 == 'e' and text[i + 2] < 0x80) return i + 3,
        'l' => if (b1 < 0x80 and c2 == 'l' and text[i + 2] < 0x80) return i + 3,
        else => {},
    }
    if (i + 2 < text.len and b1 == 0xC5 and text[i + 2] == 0xBF) return i + 3;
    return null;
}

/// End of the run of [\p{L}\p{M}] characters starting at `i`.
fn wordRunEnd(text: []const u8, start: usize) usize {
    var i = start;
    while (i < text.len) {
        const c = charAt(text, i);
        if (!c.isWord()) break;
        i += c.len;
    }
    return i;
}

/// Returns the end of the piece that starts at `pos`. `text` is the whole
/// segment being split: the end of `text` is what the pattern sees as the end
/// of input. `pos` must be less than `text.len`.
pub fn pieceEnd(text: []const u8, pos: usize) usize {
    if (contraction(text, pos)) |e| return e;

    const c0 = charAt(text, pos);

    // Alternative 2: an optional prefix character, then letters and marks.
    // The prefix is taken when a word follows it; otherwise the word may
    // start at `pos` itself.
    if (c0.flags & (F.newline | F.letter | F.number) == 0) {
        const after = pos + c0.len;
        if (after < text.len and charAt(text, after).isWord()) return wordRunEnd(text, after);
    }
    if (c0.isWord()) return wordRunEnd(text, pos);

    // Alternative 3: a single digit.
    if (c0.flags & F.number != 0) return pos + c0.len;

    // Alternative 4: optional space, a run of characters that are neither
    // whitespace nor letters, marks or digits, then any newlines. The space is
    // part of the match only if a run follows it.
    {
        const stop = F.space | F.letter | F.mark | F.number;
        var run_start: ?usize = null;
        if (text[pos] == ' ' and pos + 1 < text.len and charAt(text, pos + 1).flags & stop == 0) {
            run_start = pos + 1;
        } else if (c0.flags & stop == 0) {
            run_start = pos;
        }
        if (run_start) |start| {
            var i = start;
            while (i < text.len) {
                const c = charAt(text, i);
                if (c.flags & stop != 0) break;
                i += c.len;
            }
            while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
            return i;
        }
    }

    // Alternatives 5 to 7: whitespace.
    if (c0.flags & F.space != 0) {
        var i = pos;
        var after_last_newline: usize = 0;
        var last_start = pos;
        var count: usize = 0;
        while (i < text.len) {
            const c = charAt(text, i);
            if (c.flags & F.space == 0) break;
            last_start = i;
            i += c.len;
            count += 1;
            if (c.flags & F.newline != 0) after_last_newline = i;
        }
        if (after_last_newline != 0) return after_last_newline;
        if (i == text.len) return i;
        if (count >= 2) return last_start;
        return i;
    }

    // Every character is covered by one of the alternatives above; this is
    // only reached for a character class the pattern does not know.
    return pos + c0.len;
}

fn expectPieces(text: []const u8, expected: []const []const u8) !void {
    init();
    var pos: usize = 0;
    var n: usize = 0;
    while (pos < text.len) : (n += 1) {
        const end = pieceEnd(text, pos);
        try std.testing.expect(end > pos);
        try std.testing.expect(n < expected.len);
        try std.testing.expectEqualStrings(expected[n], text[pos..end]);
        pos = end;
    }
    try std.testing.expectEqual(expected.len, n);
}

test "split pattern basics" {
    try expectPieces("Hello world", &.{ "Hello", " world" });
    try expectPieces("don't DON'T", &.{ "don", "'t", " DON", "'T" });
    try expectPieces("a'S x'\u{17F}z", &.{ "a", "'S", " x", "'\u{17F}", "z" });
    try expectPieces("12345 6", &.{ "1", "2", "3", "4", "5", " ", "6" });
    try expectPieces("a  b", &.{ "a", " ", " b" });
    try expectPieces("a \n\n b", &.{ "a", " \n\n", " b" });
    try expectPieces("x   ", &.{ "x", "   " });
    try expectPieces("foo // bar\n", &.{ "foo", " //", " bar", "\n" });
    try expectPieces("HTTPServer", &.{"HTTPServer"});
    try expectPieces("!!!\n\nok", &.{ "!!!\n\n", "ok" });
    try expectPieces("e\u{301}x \u{301}y", &.{ "e\u{301}x", " \u{301}y" });
    try expectPieces("$abc 'x", &.{ "$abc", " '", "x" });
}
