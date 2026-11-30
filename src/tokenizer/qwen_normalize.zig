//! Unicode NFC, the normalizer Qwen3.5's tokenizer applies to every stretch of
//! text before pre-tokenization. The data comes from `qwen_unicode.zig`.
//!
//! NFC is canonical decomposition, canonical reordering of combining marks by
//! their combining class, and canonical composition. Text in which no code
//! point can take part in any of the three passes (the common case) is
//! returned unchanged without being decoded into a scratch buffer.
const std = @import("std");
const Allocator = std.mem.Allocator;
const data = @import("qwen_unicode.zig");

const s_base: u21 = 0xAC00;
const l_base: u21 = 0x1100;
const v_base: u21 = 0x1161;
const t_base: u21 = 0x11A7;
const l_count = 19;
const v_count = 21;
const t_count = 28;
const n_count = v_count * t_count;
const s_count = l_count * n_count;

/// Whether `cp` can change under NFC or influence a neighbour's change.
fn mayChange(cp: u21) bool {
    if (cp < 0x300) return false;
    const ranges = &data.may_change;
    var lo: usize = 0;
    var hi: usize = ranges.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const r = ranges[mid];
        if (cp < r.first) {
            hi = mid;
        } else if (cp > r.last) {
            lo = mid + 1;
        } else return true;
    }
    return false;
}

fn combiningClass(cp: u21) u8 {
    if (cp < 0x300) return 0;
    const ranges = &data.combining;
    var lo: usize = 0;
    var hi: usize = ranges.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const r = ranges[mid];
        if (cp < r.first) {
            hi = mid;
        } else if (cp > r.last) {
            lo = mid + 1;
        } else return r.class;
    }
    return 0;
}

fn decomposition(cp: u21) ?[]const u21 {
    const table = &data.decompositions;
    var lo: usize = 0;
    var hi: usize = table.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const e = table[mid];
        if (cp < e.cp) {
            hi = mid;
        } else if (cp > e.cp) {
            lo = mid + 1;
        } else return data.decomposition_pool[e.offset .. e.offset + e.len];
    }
    return null;
}

fn composePair(first: u21, second: u21) ?u21 {
    // Hangul: leading consonant + vowel, then syllable + trailing consonant.
    if (first >= l_base and first < l_base + l_count and second >= v_base and second < v_base + v_count) {
        return s_base + ((first - l_base) * v_count + (second - v_base)) * t_count;
    }
    if (first >= s_base and first < s_base + s_count and (first - s_base) % t_count == 0 and second > t_base and second < t_base + t_count) {
        return first + (second - t_base);
    }
    const table = &data.compositions;
    var lo: usize = 0;
    var hi: usize = table.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const e = table[mid];
        if (first < e.first or (first == e.first and second < e.second)) {
            hi = mid;
        } else if (first > e.first or second > e.second) {
            lo = mid + 1;
        } else return e.composed;
    }
    return null;
}

/// True when `text` is valid UTF-8 and NFC could not change it. Invalid
/// UTF-8 is also reported as "nothing to do": the normalizer only handles
/// valid text.
pub fn isUnchanged(text: []const u8) bool {
    var i: usize = 0;
    while (i < text.len) {
        const b = text[i];
        if (b < 0xCC) {
            // ASCII and every lead byte below U+0300 (0xCC 0x80).
            i += 1;
            continue;
        }
        const n = std.unicode.utf8ByteSequenceLength(b) catch return true;
        if (i + n > text.len) return true;
        const cp = std.unicode.utf8Decode(text[i .. i + n]) catch return true;
        if (mayChange(cp)) return false;
        i += n;
    }
    return true;
}

/// Appends the NFC form of `text` to `out`.
pub fn nfc(gpa: Allocator, text: []const u8, out: *std.ArrayList(u8)) Allocator.Error!void {
    if (isUnchanged(text) or !std.unicode.utf8ValidateSlice(text)) return out.appendSlice(gpa, text);

    var cps: std.ArrayList(u21) = .empty;
    defer cps.deinit(gpa);
    try cps.ensureTotalCapacity(gpa, text.len);
    var view = std.unicode.Utf8View.initUnchecked(text);
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        if (cp >= s_base and cp < s_base + s_count) {
            const s = cp - s_base;
            try cps.append(gpa, l_base + s / n_count);
            try cps.append(gpa, v_base + (s % n_count) / t_count);
            if (s % t_count != 0) try cps.append(gpa, t_base + s % t_count);
        } else if (decomposition(cp)) |d| {
            try cps.appendSlice(gpa, d);
        } else try cps.append(gpa, cp);
    }

    // Canonical ordering: a stable sort of every run of non-starters.
    const items = cps.items;
    var i: usize = 1;
    while (i < items.len) : (i += 1) {
        const cc = combiningClass(items[i]);
        if (cc == 0) continue;
        var j = i;
        while (j > 0) : (j -= 1) {
            const prev = combiningClass(items[j - 1]);
            if (prev <= cc) break;
            std.mem.swap(u21, &items[j - 1], &items[j]);
        }
    }

    // Canonical composition.
    var write: usize = 0;
    var starter: ?usize = null;
    var last_cc: u8 = 0; // class of the last character kept after the starter
    for (items) |c| {
        const cc = combiningClass(c);
        if (starter) |s| {
            const adjacent = write == s + 1;
            if (adjacent or (cc != 0 and last_cc < cc)) {
                if (composePair(items[s], c)) |composed| {
                    items[s] = composed;
                    continue;
                }
            }
        }
        if (cc == 0) {
            starter = write;
            last_cc = 0;
        } else last_cc = cc;
        items[write] = c;
        write += 1;
    }

    try out.ensureUnusedCapacity(gpa, write * 3);
    for (items[0..write]) |c| {
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(c, &buf) catch unreachable;
        out.appendSliceAssumeCapacity(buf[0..n]);
    }
}

test "nfc composes, reorders and handles Hangul" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    const cases = [_][2][]const u8{
        .{ "e\u{301}", "\u{E9}" },
        .{ "a\u{323}\u{302}", "\u{1EAD}" },
        .{ "a\u{302}\u{323}", "\u{1EAD}" },
        .{ "\u{212B}", "\u{C5}" },
        .{ "\u{1100}\u{1161}\u{11A8}", "\u{AC01}" },
        .{ "\u{AC00}\u{11A8}", "\u{AC01}" },
        .{ "q\u{307}\u{323}", "q\u{323}\u{307}" },
        .{ "plain ascii", "plain ascii" },
        .{ "\u{958}", "\u{915}\u{93C}" },
        .{ "\u{B47}\u{B3E}", "\u{B4B}" },
        .{ "e\u{301}\u{301}", "\u{E9}\u{301}" },
    };
    for (cases) |c| {
        out.clearRetainingCapacity();
        try nfc(gpa, c[0], &out);
        try std.testing.expectEqualStrings(c[1], out.items);
    }
}
