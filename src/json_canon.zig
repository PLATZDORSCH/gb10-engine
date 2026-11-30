//! JSON for the frontend: a parser that keeps number lexemes and member
//! order, and writers that reproduce the reference's spellings (Python's
//! `json.dumps` string escaping and the Inkling-2 canonical float format).
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Member = struct { key: []const u8, value: Value };

pub const Value = union(enum) {
    null,
    bool: bool,
    /// Lexeme of a number without fraction or exponent.
    int: []const u8,
    /// Lexeme of a number with a fraction or an exponent.
    float: []const u8,
    /// Decoded string contents (valid UTF-8).
    string: []const u8,
    array: []Value,
    /// Members in source order. A repeated key keeps its first position and
    /// takes the last value, like a Python dict.
    object: []Member,

    /// Member `key` of an object; null for a missing key or a non-object.
    pub fn get(self: Value, key: []const u8) ?Value {
        if (self != .object) return null;
        for (self.object) |m| if (std.mem.eql(u8, m.key, key)) return m.value;
        return null;
    }

    /// Member `key`, or a JSON null when it is missing.
    pub fn getOrNull(self: Value, key: []const u8) Value {
        return self.get(key) orelse .null;
    }

    /// Like `get`, but a JSON null counts as missing.
    pub fn getNonNull(self: Value, key: []const u8) ?Value {
        const v = self.get(key) orelse return null;
        return if (v == .null) null else v;
    }

    pub fn asString(self: Value) ?[]const u8 {
        return if (self == .string) self.string else null;
    }

    /// Numeric value of an int or float lexeme.
    pub fn asFloat(self: Value) ?f64 {
        return switch (self) {
            .int, .float => |lexeme| std.fmt.parseFloat(f64, lexeme) catch null,
            else => null,
        };
    }

    /// Value of an int lexeme that fits in an i64.
    pub fn asInt(self: Value) ?i64 {
        return switch (self) {
            .int => |lexeme| std.fmt.parseInt(i64, lexeme, 10) catch null,
            else => null,
        };
    }

    /// Python truthiness: false for null, false, zero, and empty
    /// strings/arrays/objects.
    pub fn truthy(self: Value) bool {
        return switch (self) {
            .null => false,
            .bool => |b| b,
            .int, .float => (self.asFloat() orelse 1) != 0,
            .string => |s| s.len != 0,
            .array => |a| a.len != 0,
            .object => |o| o.len != 0,
        };
    }
};

pub const ParseError = error{ InvalidJson, OutOfMemory };

/// Nesting deeper than this is rejected (the parser is recursive).
const max_depth = 256;

/// Parses a complete JSON document. All memory comes from `arena`; string
/// values may point into `text`, which must outlive the result.
pub fn parse(arena: Allocator, text: []const u8) ParseError!Value {
    var p: Parser = .{ .arena = arena, .text = text };
    p.skipWs();
    const v = try p.value(0);
    p.skipWs();
    if (p.pos != text.len) return error.InvalidJson;
    return v;
}

const Parser = struct {
    arena: Allocator,
    text: []const u8,
    pos: usize = 0,

    fn skipWs(p: *Parser) void {
        while (p.pos < p.text.len) : (p.pos += 1) {
            switch (p.text[p.pos]) {
                ' ', '\t', '\n', '\r' => {},
                else => return,
            }
        }
    }

    fn literal(p: *Parser, word: []const u8) bool {
        if (!std.mem.startsWith(u8, p.text[p.pos..], word)) return false;
        p.pos += word.len;
        return true;
    }

    fn value(p: *Parser, depth: usize) ParseError!Value {
        if (depth > max_depth or p.pos >= p.text.len) return error.InvalidJson;
        switch (p.text[p.pos]) {
            '{' => return p.object(depth),
            '[' => return p.array(depth),
            '"' => return .{ .string = try p.string() },
            't' => return if (p.literal("true")) .{ .bool = true } else error.InvalidJson,
            'f' => return if (p.literal("false")) .{ .bool = false } else error.InvalidJson,
            'n' => return if (p.literal("null")) .null else error.InvalidJson,
            '-', '0'...'9' => return p.number(),
            else => return error.InvalidJson,
        }
    }

    fn number(p: *Parser) ParseError!Value {
        const t = p.text;
        const start = p.pos;
        var i = start;
        if (i < t.len and t[i] == '-') i += 1;
        if (i >= t.len) return error.InvalidJson;
        if (t[i] == '0') {
            i += 1;
        } else if (t[i] >= '1' and t[i] <= '9') {
            while (i < t.len and std.ascii.isDigit(t[i])) i += 1;
        } else return error.InvalidJson;
        var is_float = false;
        if (i < t.len and t[i] == '.') {
            is_float = true;
            i += 1;
            const frac = i;
            while (i < t.len and std.ascii.isDigit(t[i])) i += 1;
            if (i == frac) return error.InvalidJson;
        }
        if (i < t.len and (t[i] == 'e' or t[i] == 'E')) {
            is_float = true;
            i += 1;
            if (i < t.len and (t[i] == '+' or t[i] == '-')) i += 1;
            const exp = i;
            while (i < t.len and std.ascii.isDigit(t[i])) i += 1;
            if (i == exp) return error.InvalidJson;
        }
        p.pos = i;
        return if (is_float) .{ .float = t[start..i] } else .{ .int = t[start..i] };
    }

    fn hex4(p: *Parser) ParseError!u16 {
        if (p.pos + 4 > p.text.len) return error.InvalidJson;
        const v = std.fmt.parseInt(u16, p.text[p.pos .. p.pos + 4], 16) catch return error.InvalidJson;
        // parseInt accepts a sign and underscores; JSON does not.
        for (p.text[p.pos .. p.pos + 4]) |ch| if (!std.ascii.isHex(ch)) return error.InvalidJson;
        p.pos += 4;
        return v;
    }

    fn string(p: *Parser) ParseError![]const u8 {
        const t = p.text;
        p.pos += 1;
        const start = p.pos;
        // Fast path: no escapes, the value is a slice of the input.
        while (p.pos < t.len) : (p.pos += 1) {
            const ch = t[p.pos];
            if (ch == '"') {
                const s = t[start..p.pos];
                p.pos += 1;
                if (!std.unicode.utf8ValidateSlice(s)) return error.InvalidJson;
                return s;
            }
            if (ch == '\\') break;
            if (ch < 0x20) return error.InvalidJson;
        }
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(p.arena, t[start..p.pos]);
        while (p.pos < t.len) {
            const ch = t[p.pos];
            p.pos += 1;
            switch (ch) {
                '"' => {
                    if (!std.unicode.utf8ValidateSlice(out.items)) return error.InvalidJson;
                    return out.items;
                },
                '\\' => {
                    if (p.pos >= t.len) return error.InvalidJson;
                    const esc = t[p.pos];
                    p.pos += 1;
                    switch (esc) {
                        '"', '\\', '/' => try out.append(p.arena, esc),
                        'b' => try out.append(p.arena, 0x08),
                        'f' => try out.append(p.arena, 0x0C),
                        'n' => try out.append(p.arena, '\n'),
                        'r' => try out.append(p.arena, '\r'),
                        't' => try out.append(p.arena, '\t'),
                        'u' => {
                            var cp: u21 = try p.hex4();
                            if (cp >= 0xD800 and cp <= 0xDBFF) {
                                if (!p.literal("\\u")) return error.InvalidJson;
                                const low = try p.hex4();
                                if (low < 0xDC00 or low > 0xDFFF) return error.InvalidJson;
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                            } else if (cp >= 0xDC00 and cp <= 0xDFFF) return error.InvalidJson;
                            var buf: [4]u8 = undefined;
                            const n = std.unicode.utf8Encode(cp, &buf) catch return error.InvalidJson;
                            try out.appendSlice(p.arena, buf[0..n]);
                        },
                        else => return error.InvalidJson,
                    }
                },
                else => {
                    if (ch < 0x20) return error.InvalidJson;
                    try out.append(p.arena, ch);
                },
            }
        }
        return error.InvalidJson;
    }

    fn array(p: *Parser, depth: usize) ParseError!Value {
        p.pos += 1;
        var items: std.ArrayList(Value) = .empty;
        p.skipWs();
        if (p.pos < p.text.len and p.text[p.pos] == ']') {
            p.pos += 1;
            return .{ .array = items.items };
        }
        while (true) {
            p.skipWs();
            try items.append(p.arena, try p.value(depth + 1));
            p.skipWs();
            if (p.pos >= p.text.len) return error.InvalidJson;
            const ch = p.text[p.pos];
            p.pos += 1;
            if (ch == ']') return .{ .array = items.items };
            if (ch != ',') return error.InvalidJson;
        }
    }

    fn object(p: *Parser, depth: usize) ParseError!Value {
        p.pos += 1;
        var members: std.ArrayList(Member) = .empty;
        p.skipWs();
        if (p.pos < p.text.len and p.text[p.pos] == '}') {
            p.pos += 1;
            return .{ .object = members.items };
        }
        while (true) {
            p.skipWs();
            if (p.pos >= p.text.len or p.text[p.pos] != '"') return error.InvalidJson;
            const key = try p.string();
            p.skipWs();
            if (p.pos >= p.text.len or p.text[p.pos] != ':') return error.InvalidJson;
            p.pos += 1;
            p.skipWs();
            const v = try p.value(depth + 1);
            const existing = for (members.items) |*m| {
                if (std.mem.eql(u8, m.key, key)) break m;
            } else null;
            if (existing) |m| m.value = v else try members.append(p.arena, .{ .key = key, .value = v });
            p.skipWs();
            if (p.pos >= p.text.len) return error.InvalidJson;
            const ch = p.text[p.pos];
            p.pos += 1;
            if (ch == '}') return .{ .object = members.items };
            if (ch != ',') return error.InvalidJson;
        }
    }
};

/// Appends `s` as a JSON string literal, escaped like Python's
/// `json.dumps(ensure_ascii=False)`: only `"`, `\` and control characters
/// below U+0020 are escaped.
pub fn writeString(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    try out.ensureUnusedCapacity(gpa, s.len + 2);
    out.appendAssumeCapacity('"');
    var run: usize = 0;
    for (s, 0..) |ch, i| {
        const esc: []const u8 = switch (ch) {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            0x08 => "\\b",
            0x0C => "\\f",
            else => if (ch < 0x20) "" else continue,
        };
        try out.appendSlice(gpa, s[run..i]);
        run = i + 1;
        if (esc.len != 0) {
            try out.appendSlice(gpa, esc);
        } else {
            const hex = "0123456789abcdef";
            try out.appendSlice(gpa, &.{ '\\', 'u', '0', '0', hex[ch >> 4], hex[ch & 15] });
        }
    }
    try out.appendSlice(gpa, s[run..]);
    try out.append(gpa, '"');
}

pub const WriteError = error{ NonFiniteNumber, OutOfMemory };

pub const CanonOptions = struct {
    /// Sort object members by key (code-point order) at every level.
    sort_keys: bool = true,
    /// Exponent spelling for floats outside the positional range: `1e22`
    /// when set, `1e+22` otherwise.
    legacy_floats: bool = true,

    fn floatStyle(o: CanonOptions) FloatStyle {
        return if (o.legacy_floats) .inkling_legacy else .inkling;
    }
};

pub const FloatStyle = enum {
    /// Positional for decimal exponents in [-5, 16), else `1e22` / `1e-7`.
    inkling_legacy,
    /// Like `inkling_legacy` but with an explicit plus sign: `1e+22`.
    inkling,
    /// Python's `repr`: positional for exponents in [-4, 16), else `1e+22` / `1e-05`.
    python,
};

/// Appends the Inkling-2 canonical JSON form of `v`: compact separators,
/// non-ASCII unescaped, numbers normalised the way the reference's
/// parse-and-dump round trip does.
pub fn writeCanonical(gpa: Allocator, out: *std.ArrayList(u8), v: Value, opts: CanonOptions) WriteError!void {
    switch (v) {
        .null => try out.appendSlice(gpa, "null"),
        .bool => |b| try out.appendSlice(gpa, if (b) "true" else "false"),
        .int => |lexeme| try writeInt(gpa, out, lexeme, opts.floatStyle()),
        .float => |lexeme| {
            const f = std.fmt.parseFloat(f64, lexeme) catch return error.NonFiniteNumber;
            try writeFloat(gpa, out, f, opts.floatStyle());
        },
        .string => |s| try writeString(gpa, out, s),
        .array => |items| {
            try out.append(gpa, '[');
            for (items, 0..) |item, i| {
                if (i != 0) try out.append(gpa, ',');
                try writeCanonical(gpa, out, item, opts);
            }
            try out.append(gpa, ']');
        },
        .object => |members| {
            var order: []const Member = members;
            var sorted: ?[]Member = null;
            defer if (sorted) |s| gpa.free(s);
            if (opts.sort_keys) {
                sorted = try gpa.dupe(Member, members);
                std.mem.sort(Member, sorted.?, {}, memberLess);
                order = sorted.?;
            }
            try out.append(gpa, '{');
            for (order, 0..) |m, i| {
                if (i != 0) try out.append(gpa, ',');
                try writeString(gpa, out, m.key);
                try out.append(gpa, ':');
                try writeCanonical(gpa, out, m.value, opts);
            }
            try out.append(gpa, '}');
        },
    }
}

/// Byte order of UTF-8 equals code-point order, which is how the reference
/// sorts keys.
pub fn memberLess(_: void, a: Member, b: Member) bool {
    return std.mem.lessThan(u8, a.key, b.key);
}

/// Integers stay integers when they fit the reference's range
/// [-2^63, 2^64); anything larger becomes a float. Negative zero is zero.
fn writeInt(gpa: Allocator, out: *std.ArrayList(u8), lexeme: []const u8, style: FloatStyle) WriteError!void {
    const negative = lexeme[0] == '-';
    const digits = if (negative) lexeme[1..] else lexeme;
    if (std.mem.eql(u8, digits, "0")) return out.append(gpa, '0');
    const fits = if (negative)
        std.meta.isError(std.fmt.parseInt(i64, lexeme, 10)) == false
    else
        std.meta.isError(std.fmt.parseInt(u64, lexeme, 10)) == false;
    if (fits) return out.appendSlice(gpa, lexeme);
    const f = std.fmt.parseFloat(f64, lexeme) catch return error.NonFiniteNumber;
    return writeFloat(gpa, out, f, style);
}

/// Appends the shortest round-trip decimal form of `f` in the given style.
/// Positional notation always has a fraction (`1.0`).
pub fn writeFloat(gpa: Allocator, out: *std.ArrayList(u8), f: f64, style: FloatStyle) WriteError!void {
    if (!std.math.isFinite(f)) return error.NonFiniteNumber;
    var buf: [std.fmt.float.min_buffer_size]u8 = undefined;
    const sci = std.fmt.float.render(&buf, f, .{ .mode = .scientific }) catch unreachable;
    // sci is [-]d[.ddd]e[-]x
    const e_at = std.mem.indexOfScalar(u8, sci, 'e').?;
    const exponent = std.fmt.parseInt(i32, sci[e_at + 1 ..], 10) catch unreachable;
    var mantissa = sci[0..e_at];
    if (mantissa[0] == '-') {
        try out.append(gpa, '-');
        mantissa = mantissa[1..];
    }
    var digit_buf: [24]u8 = undefined;
    var n_digits: usize = 0;
    for (mantissa) |ch| {
        if (ch == '.') continue;
        digit_buf[n_digits] = ch;
        n_digits += 1;
    }
    const digits = digit_buf[0..n_digits];

    const min_positional: i32 = if (style == .python) -4 else -5;
    if (exponent >= min_positional and exponent < 16) {
        const point = exponent + 1; // number of digits before the decimal point
        if (point <= 0) {
            try out.appendSlice(gpa, "0.");
            try out.appendNTimes(gpa, '0', @intCast(-point));
            try out.appendSlice(gpa, digits);
        } else if (point >= digits.len) {
            try out.appendSlice(gpa, digits);
            try out.appendNTimes(gpa, '0', @as(usize, @intCast(point)) - digits.len);
            try out.appendSlice(gpa, ".0");
        } else {
            const p: usize = @intCast(point);
            try out.appendSlice(gpa, digits[0..p]);
            try out.append(gpa, '.');
            try out.appendSlice(gpa, digits[p..]);
        }
        return;
    }
    try out.appendSlice(gpa, mantissa);
    try out.append(gpa, 'e');
    const magnitude = @abs(exponent);
    switch (style) {
        .inkling_legacy => try out.print(gpa, "{s}{d}", .{ if (exponent < 0) "-" else "", magnitude }),
        .inkling => try out.print(gpa, "{s}{d}", .{ if (exponent < 0) "-" else "+", magnitude }),
        .python => try out.print(gpa, "{s}{d:0>2}", .{ if (exponent < 0) "-" else "+", magnitude }),
    }
}

/// Appends `v` the way Python's `json.dumps(v, ensure_ascii=False)` spells
/// it: `, ` and `: ` separators, members in source order.
pub fn writePythonDefault(gpa: Allocator, out: *std.ArrayList(u8), v: Value) WriteError!void {
    switch (v) {
        .null => try out.appendSlice(gpa, "null"),
        .bool => |b| try out.appendSlice(gpa, if (b) "true" else "false"),
        .int => |lexeme| try out.appendSlice(gpa, if (std.mem.eql(u8, lexeme, "-0")) "0" else lexeme),
        .float => |lexeme| {
            const f = std.fmt.parseFloat(f64, lexeme) catch return error.NonFiniteNumber;
            try writeFloat(gpa, out, f, .python);
        },
        .string => |s| try writeString(gpa, out, s),
        .array => |items| {
            try out.append(gpa, '[');
            for (items, 0..) |item, i| {
                if (i != 0) try out.appendSlice(gpa, ", ");
                try writePythonDefault(gpa, out, item);
            }
            try out.append(gpa, ']');
        },
        .object => |members| {
            try out.append(gpa, '{');
            for (members, 0..) |m, i| {
                if (i != 0) try out.appendSlice(gpa, ", ");
                try writeString(gpa, out, m.key);
                try out.appendSlice(gpa, ": ");
                try writePythonDefault(gpa, out, m.value);
            }
            try out.append(gpa, '}');
        },
    }
}

fn expectCanon(src: []const u8, expected: []const u8, opts: CanonOptions) !void {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const v = try parse(arena, src);
    var out: std.ArrayList(u8) = .empty;
    try writeCanonical(arena, &out, v, opts);
    try std.testing.expectEqualStrings(expected, out.items);
}

test "canonical json" {
    try expectCanon(
        \\{"b": [1, 2.0, -0, 1e22, 1E5, 0.00001, 1e-6], "a": {"z": null, "é": "\u00e9\n\u2028\u0001\ud83d\ude00/"}, "b": true}
    , "{\"a\":{\"z\":null,\"é\":\"é\\n\u{2028}\\u0001😀/\"},\"b\":true}", .{});
    try expectCanon("[1, 2.0, -0, 1e22, 1E5, 0.00001, 1e-6, -0.0, 1.5e-7, 123456789012345678, 1e16, 1e15]", "[1,2.0,0,1e+22,100000.0,0.00001,1e-6,-0.0,1.5e-7,123456789012345678,1e+16,1000000000000000.0]", .{ .legacy_floats = false });
    try expectCanon("[1e22, 18446744073709551615, 18446744073709551616, -9223372036854775808, -9223372036854775809]", "[1e22,18446744073709551615,1.8446744073709552e19,-9223372036854775808,-9.223372036854776e18]", .{});
    try expectCanon("{\"b\":{\"d\":1,\"c\":2},\"a\":0}", "{\"b\":{\"d\":1,\"c\":2},\"a\":0}", .{ .sort_keys = false });
}

test "parser rejects malformed input" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for ([_][]const u8{ "", "{", "[1,]", "{\"a\":}", "01", "1.", "\"\\ud800\"", "\"a\nb\"", "nul", "[1] x", "{\"a\" 1}", "NaN", "+1", "\"\xff\"" }) |bad| {
        try std.testing.expectError(error.InvalidJson, parse(arena, bad));
    }
}
