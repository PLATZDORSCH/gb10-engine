//! Pre-tokenizer: splits text into the pieces that are BPE-encoded
//! independently. It is a hand-written matcher for the o200k split pattern
//!
//!   1. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//!   2. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//!   3. \p{N}{1,3}
//!   4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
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
    /// \p{N}
    const number: u8 = 2;
    /// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}], the "upper" set of the pattern.
    const upper: u8 = 4;
    /// [\p{Ll}\p{Lm}\p{Lo}\p{M}], the "lower" set of the pattern.
    const lower: u8 = 8;
    /// \s
    const space: u8 = 16;
    /// \r or \n
    const newline: u8 = 32;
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
            .lu, .lt => F.letter | F.upper,
            .ll => F.letter | F.lower,
            .lm, .lo => F.letter | F.upper | F.lower,
            .m => F.upper | F.lower,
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

/// The optional contraction suffix `(?i:'s|'t|'re|'ve|'m|'ll|'d)?`. Returns
/// the position after it, or `i` when there is none. Case-insensitive
/// matching also accepts U+017F (long s) for `s`.
fn contraction(text: []const u8, i: usize) usize {
    if (i + 1 >= text.len or text[i] != '\'') return i;
    const c1 = text[i + 1] | 0x20;
    const c2: u8 = if (i + 2 < text.len) text[i + 2] | 0x20 else 0;
    switch (c1) {
        's', 't', 'm', 'd' => if (text[i + 1] < 0x80) return i + 2,
        'r', 'v' => if (text[i + 1] < 0x80 and c2 == 'e' and text[i + 2] < 0x80) return i + 3,
        'l' => if (text[i + 1] < 0x80 and c2 == 'l' and text[i + 2] < 0x80) return i + 3,
        else => {},
    }
    if (i + 2 < text.len and text[i + 1] == 0xC5 and text[i + 2] == 0xBF) return i + 3;
    return i;
}

/// `U*W+suffix?` starting at `p` (alternative 1 without its optional prefix).
fn lowerWord(text: []const u8, p: usize) ?usize {
    var i = p;
    // Start of the last character of the U-run that is also in W: the place
    // the U-run backs off to when it is not followed by a W character.
    var last_both: ?usize = null;
    while (i < text.len) {
        const c = charAt(text, i);
        if (c.flags & F.upper == 0) break;
        if (c.flags & F.lower != 0) last_both = i;
        i += c.len;
    }
    var j: usize = undefined;
    if (i < text.len and charAt(text, i).flags & F.lower != 0) {
        j = i;
    } else if (last_both) |b| {
        j = b;
    } else return null;
    while (j < text.len) {
        const c = charAt(text, j);
        if (c.flags & F.lower == 0) break;
        j += c.len;
    }
    return contraction(text, j);
}

/// `U+W*suffix?` starting at `p` (alternative 2 without its optional prefix).
fn upperWord(text: []const u8, p: usize) ?usize {
    var i = p;
    while (i < text.len) {
        const c = charAt(text, i);
        if (c.flags & F.upper == 0) break;
        i += c.len;
    }
    if (i == p) return null;
    while (i < text.len) {
        const c = charAt(text, i);
        if (c.flags & F.lower == 0) break;
        i += c.len;
    }
    return contraction(text, i);
}

/// Returns the end of the piece that starts at `pos`. `text` is the whole
/// segment being split: the end of `text` is what the pattern sees as the end
/// of input. `pos` must be less than `text.len`.
pub fn pieceEnd(text: []const u8, pos: usize) usize {
    const c0 = charAt(text, pos);

    // Alternatives 1 and 2, each first with and then without the prefix.
    const can_prefix = c0.flags & (F.letter | F.number | F.newline) == 0;
    const wordish = c0.flags & (F.upper | F.lower) != 0;
    if (can_prefix or wordish) {
        const after = pos + c0.len;
        if (can_prefix and after < text.len) {
            if (lowerWord(text, after)) |e| return e;
        }
        if (wordish) {
            if (lowerWord(text, pos)) |e| return e;
        }
        if (can_prefix and after < text.len) {
            if (upperWord(text, after)) |e| return e;
        }
        if (wordish) {
            if (upperWord(text, pos)) |e| return e;
        }
    }

    // Alternative 3: up to three digits.
    if (c0.flags & F.number != 0) {
        var i = pos + c0.len;
        var n: usize = 1;
        while (n < 3 and i < text.len) : (n += 1) {
            const c = charAt(text, i);
            if (c.flags & F.number == 0) break;
            i += c.len;
        }
        return i;
    }

    // Alternative 4: optional space, a run of non-space non-alphanumerics,
    // then any newlines and slashes.
    {
        var i = pos;
        if (text[i] == ' ') i += 1;
        const start = i;
        while (i < text.len) {
            const c = charAt(text, i);
            if (c.flags & (F.space | F.letter | F.number) != 0) break;
            i += c.len;
        }
        if (i > start) {
            while (i < text.len and (text[i] == '\r' or text[i] == '\n' or text[i] == '/')) i += 1;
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
    // only reached for a letter-like class the pattern does not know.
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
    try expectPieces("don't DON'T", &.{ "don't", " DON'T" });
    try expectPieces("a'S x'\u{17F}z", &.{ "a'S", " x'\u{17F}", "z" });
    try expectPieces("12345 6", &.{ "123", "45", " ", "6" });
    try expectPieces("a  b", &.{ "a", " ", " b" });
    try expectPieces("a \n\n b", &.{ "a", " \n\n", " b" });
    try expectPieces("x   ", &.{ "x", "   " });
    try expectPieces("foo // bar\n", &.{ "foo", " //", " bar", "\n" });
    try expectPieces("HTTPServer", &.{"HTTPServer"});
    try expectPieces("fooBar", &.{ "foo", "Bar" });
    try expectPieces("!!!\n\nok", &.{ "!!!\n\n", "ok" });
}
