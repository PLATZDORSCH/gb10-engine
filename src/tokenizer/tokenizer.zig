//! Byte-level BPE tokenizers for the two supported models. Encoding matches
//! the reference tokenizers id for id.
//!
//! Inkling-2 (o200k-style vocabulary with 60 special tokens): text is split
//! into pieces by `scanner`, a piece that is itself a vocabulary entry is
//! emitted directly, and every other piece is merged tiktoken-style
//! (repeatedly join the adjacent pair whose concatenation has the lowest
//! rank; the leftmost one on ties).
//!
//! Qwen3.5 (`tokenizer.json`, merge-list BPE): text is NFC-normalized, split
//! into pieces by `qwen_scanner`, and each piece is merged by the merge list:
//! repeatedly join the adjacent pair with the lowest merge index (the
//! leftmost one on ties). Added tokens are matched in the raw text first.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
pub const scanner = @import("scanner.zig");
pub const qwen_scanner = @import("qwen_scanner.zig");
const qwen_normalize = @import("qwen_normalize.zig");

pub const TokenId = u32;

/// Ids of the special tokens the engine gives meaning to.
pub const special = struct {
    pub const endoftext: TokenId = 199999;
    pub const message_user: TokenId = 200000;
    pub const message_model: TokenId = 200001;
    pub const message_system: TokenId = 200002;
    pub const message_tool: TokenId = 200003;
    pub const content_text: TokenId = 200004;
    pub const content_image: TokenId = 200005;
    pub const content_model_end_sampling: TokenId = 200006;
    pub const content_thinking: TokenId = 200008;
    pub const end_message: TokenId = 200010;
    pub const content_tool_error: TokenId = 200022;
    pub const content_xml: TokenId = 200024;
    pub const content_invoke_tool_json: TokenId = 200049;
    pub const content_invoke_tool_text: TokenId = 200057;
};

/// Ids of the Qwen3.5 tokens the engine gives meaning to.
pub const qwen_special = struct {
    pub const endoftext: TokenId = 248044;
    pub const im_start: TokenId = 248045;
    pub const im_end: TokenId = 248046;
    pub const tool_call: TokenId = 248058;
    pub const tool_call_end: TokenId = 248059;
    pub const think: TokenId = 248068;
    pub const think_end: TokenId = 248069;
};

/// First id of the special-token range in the vocabulary file.
pub const first_special_id: TokenId = 199998;

pub const Kind = enum { tiktoken, qwen };

/// A token that is matched in raw text before anything else.
const Added = struct {
    id: TokenId,
    /// Literal text; points into the tokenizer's blob.
    literal: []const u8,
    /// Recognised only when special tokens are enabled, and skipped by
    /// `decode(skip_special)`.
    special: bool,
};

/// Open-addressing slot of the Qwen merge table: the pair (left, right) of
/// token ids joins into token `id`; `rank` is the merge's index in the list.
const MergeSlot = struct {
    left: u32 = empty_id,
    right: u32 = empty_id,
    rank: u32 = 0,
    id: u32 = 0,

    const empty_id: u32 = std.math.maxInt(u32);
};

pub const Tokenizer = struct {
    gpa: Allocator,
    /// Bytes of every token, concatenated in id order.
    blob: []u8,
    /// `blob[offsets[id]..offsets[id + 1]]` are the bytes of token `id`.
    offsets: []u32,
    /// Open-addressing hash table from token bytes to id, for the ordinary
    /// (non-special) tokens only. Empty slots hold `empty_slot`.
    slots: []u32,
    slot_mask: u32,
    /// Literal text of each special token to its id.
    specials: std.StringHashMapUnmanaged(TokenId),
    kind: Kind = .tiktoken,
    /// Qwen only: the added tokens, longest literal first.
    added: []Added = &.{},
    /// Qwen only: whether each token id is special.
    special_flags: []bool = &.{},
    /// Qwen only: id of the token for each single byte.
    byte_ids: [256]TokenId = @splat(0),
    /// Qwen only: the merge table.
    merge_slots: []MergeSlot = &.{},
    merge_mask: u32 = 0,

    const empty_slot: u32 = std.math.maxInt(u32);
    /// Pieces up to this many bytes use the quadratic merge loop, which is
    /// faster for short inputs; longer ones use the heap-based loop.
    const small_piece_limit = 96;

    pub const LoadError = error{ InvalidVocabulary, OutOfMemory };

    /// Loads `<model_dir>/tiktoken/tokenizer.model` (Inkling-2), or, when
    /// that does not exist, `<model_dir>/tokenizer.json` (Qwen3.5).
    pub fn loadFromDir(gpa: Allocator, io: Io, model_dir: []const u8) !Tokenizer {
        const path = try std.fs.path.join(gpa, &.{ model_dir, "tiktoken", "tokenizer.model" });
        defer gpa.free(path);
        const data = Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch |err| switch (err) {
            error.FileNotFound => {
                var buf: [1024]u8 = undefined;
                if (try gguf.findInDir(&buf, model_dir)) |gguf_path| {
                    var file = try gguf.File.open(gpa, gguf_path);
                    defer file.close();
                    return loadQwenFromGguf(gpa, &file);
                }
                return loadQwenFromDir(gpa, io, model_dir);
            },
            else => return err,
        };
        defer gpa.free(data);
        return loadFromBytes(gpa, data);
    }

    /// Loads the Qwen tokenizer: `tokenizer.json`, plus the added tokens that
    /// only `tokenizer_config.json` lists (the reference adds them on load).
    pub fn loadQwenFromDir(gpa: Allocator, io: Io, model_dir: []const u8) !Tokenizer {
        const path = try std.fs.path.join(gpa, &.{ model_dir, "tokenizer.json" });
        defer gpa.free(path);
        const data = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(256 << 20));
        defer gpa.free(data);
        const config_path = try std.fs.path.join(gpa, &.{ model_dir, "tokenizer_config.json" });
        defer gpa.free(config_path);
        const config: ?[]u8 = Io.Dir.cwd().readFileAlloc(io, config_path, gpa, .limited(64 << 20)) catch |err| switch (err) {
            error.FileNotFound => null,
            else => return err,
        };
        defer if (config) |c| gpa.free(c);
        return loadQwenFromBytes(gpa, data, config);
    }

    /// Parses the tiktoken vocabulary format: one `base64(bytes) rank` pair
    /// per line, ranks contiguous from zero. Ranks from `first_special_id` on
    /// are special tokens.
    pub fn loadFromBytes(gpa: Allocator, data: []const u8) LoadError!Tokenizer {
        scanner.init();
        const decoder = std.base64.standard.Decoder;

        var blob: std.ArrayList(u8) = .empty;
        errdefer blob.deinit(gpa);
        var offsets: std.ArrayList(u32) = .empty;
        errdefer offsets.deinit(gpa);
        try blob.ensureTotalCapacity(gpa, data.len);

        var lines = std.mem.tokenizeScalar(u8, data, '\n');
        while (lines.next()) |line| {
            const sep = std.mem.indexOfScalar(u8, line, ' ') orelse return error.InvalidVocabulary;
            const rank = std.fmt.parseInt(u32, std.mem.trim(u8, line[sep + 1 ..], " \r"), 10) catch return error.InvalidVocabulary;
            if (rank != offsets.items.len) return error.InvalidVocabulary;
            const n = decoder.calcSizeForSlice(line[0..sep]) catch return error.InvalidVocabulary;
            try offsets.append(gpa, @intCast(blob.items.len));
            const dest = try blob.addManyAsSlice(gpa, n);
            decoder.decode(dest, line[0..sep]) catch return error.InvalidVocabulary;
        }
        try offsets.append(gpa, @intCast(blob.items.len));
        const count: u32 = @intCast(offsets.items.len - 1);
        if (count <= first_special_id) return error.InvalidVocabulary;

        var self: Tokenizer = .{
            .gpa = gpa,
            .blob = &.{},
            .offsets = &.{},
            .slots = &.{},
            .slot_mask = 0,
            .specials = .empty,
        };
        self.blob = try blob.toOwnedSlice(gpa);
        errdefer gpa.free(self.blob);
        self.offsets = try offsets.toOwnedSlice(gpa);
        errdefer gpa.free(self.offsets);

        const slot_count = std.math.ceilPowerOfTwoAssert(u32, count * 2);
        self.slots = try gpa.alloc(u32, slot_count);
        errdefer gpa.free(self.slots);
        @memset(self.slots, empty_slot);
        self.slot_mask = slot_count - 1;
        for (0..first_special_id) |id| {
            var i = hashBytes(self.tokenBytes(@intCast(id))) & self.slot_mask;
            while (self.slots[i] != empty_slot) i = (i + 1) & self.slot_mask;
            self.slots[i] = @intCast(id);
        }

        errdefer self.specials.deinit(gpa);
        for (first_special_id..count) |id| {
            try self.specials.put(gpa, self.tokenBytes(@intCast(id)), @intCast(id));
        }
        return self;
    }

    pub fn deinit(self: *Tokenizer) void {
        self.gpa.free(self.added);
        self.gpa.free(self.special_flags);
        self.gpa.free(self.merge_slots);
        self.specials.deinit(self.gpa);
        self.gpa.free(self.slots);
        self.gpa.free(self.offsets);
        self.gpa.free(self.blob);
        self.* = undefined;
    }

    pub fn vocabSize(self: *const Tokenizer) u32 {
        return @intCast(self.offsets.len - 1);
    }

    pub fn isSpecial(self: *const Tokenizer, id: TokenId) bool {
        if (self.kind == .qwen) return id < self.special_flags.len and self.special_flags[id];
        return id >= first_special_id and id < self.vocabSize();
    }

    /// Bytes of token `id`; empty for an id outside the vocabulary.
    pub fn tokenBytes(self: *const Tokenizer, id: TokenId) []const u8 {
        if (id >= self.vocabSize()) return "";
        return self.blob[self.offsets[id]..self.offsets[id + 1]];
    }

    pub fn specialId(self: *const Tokenizer, text: []const u8) ?TokenId {
        return self.specials.get(text);
    }

    inline fn hashBytes(bytes: []const u8) u32 {
        return @truncate(std.hash.Wyhash.hash(0, bytes));
    }

    /// Id of the ordinary token with exactly these bytes.
    fn lookup(self: *const Tokenizer, bytes: []const u8) ?TokenId {
        var i = hashBytes(bytes) & self.slot_mask;
        while (true) {
            const id = self.slots[i];
            if (id == empty_slot) return null;
            if (std.mem.eql(u8, self.tokenBytes(id), bytes)) return id;
            i = (i + 1) & self.slot_mask;
        }
    }

    /// Encodes plain text: special-token literals are not recognised and are
    /// tokenized like any other text.
    pub fn encodeText(self: *const Tokenizer, gpa: Allocator, text: []const u8, out: *std.ArrayList(TokenId)) Allocator.Error!void {
        if (self.kind == .qwen) return self.encodeQwen(gpa, text, false, out);
        var pos: usize = 0;
        while (pos < text.len) {
            const end = scanner.pieceEnd(text, pos);
            try self.encodePiece(gpa, text[pos..end], out);
            pos = end;
        }
    }

    /// Encodes a raw prompt: every occurrence of a special-token literal
    /// becomes that token's id, the text in between is encoded as plain text.
    pub fn encodeWithSpecials(self: *const Tokenizer, gpa: Allocator, text: []const u8, out: *std.ArrayList(TokenId)) Allocator.Error!void {
        if (self.kind == .qwen) return self.encodeQwen(gpa, text, true, out);
        var seg_start: usize = 0;
        var search: usize = 0;
        while (std.mem.indexOfPos(u8, text, search, "<|")) |open| {
            if (self.specialAt(text, open)) |hit| {
                try self.encodeText(gpa, text[seg_start..open], out);
                try out.append(gpa, hit.id);
                seg_start = open + hit.len;
                search = seg_start;
            } else {
                search = open + 1;
            }
        }
        try self.encodeText(gpa, text[seg_start..], out);
    }

    const SpecialHit = struct { id: TokenId, len: usize };

    /// The special token whose literal starts at `pos`, if any. All literals
    /// have the form `<|name|>` with no `|` inside the name.
    fn specialAt(self: *const Tokenizer, text: []const u8, pos: usize) ?SpecialHit {
        const max_literal = 48;
        const window = text[pos..@min(text.len, pos + max_literal)];
        const close = std.mem.indexOfPos(u8, window, 2, "|>") orelse return null;
        const literal = window[0 .. close + 2];
        const id = self.specials.get(literal) orelse return null;
        return .{ .id = id, .len = literal.len };
    }

    fn encodePiece(self: *const Tokenizer, gpa: Allocator, piece: []const u8, out: *std.ArrayList(TokenId)) Allocator.Error!void {
        if (self.lookup(piece)) |id| return out.append(gpa, id);
        if (piece.len <= small_piece_limit) return self.mergeSmall(gpa, piece, out);
        return self.mergeLarge(gpa, piece, out);
    }

    const no_rank: u32 = std.math.maxInt(u32);

    fn pairRank(self: *const Tokenizer, bytes: []const u8) u32 {
        return self.lookup(bytes) orelse no_rank;
    }

    /// Merge loop over a boundary array; each step scans all pairs.
    pub fn mergeSmall(self: *const Tokenizer, gpa: Allocator, piece: []const u8, out: *std.ArrayList(TokenId)) Allocator.Error!void {
        // bounds[i]..bounds[i + 1] is part i; ranks[i] is the rank of parts i and i + 1 joined.
        var bounds: [small_piece_limit + 1]u8 = undefined;
        var ranks: [small_piece_limit]u32 = undefined;
        var n = piece.len;
        for (0..n + 1) |i| bounds[i] = @intCast(i);
        for (0..n - 1) |i| ranks[i] = self.pairRank(piece[i .. i + 2]);

        while (n > 1) {
            var best: usize = 0;
            var best_rank = no_rank;
            for (ranks[0 .. n - 1], 0..) |r, i| {
                if (r < best_rank) {
                    best_rank = r;
                    best = i;
                }
            }
            if (best_rank == no_rank) break;
            // Join parts best and best + 1.
            std.mem.copyForwards(u8, bounds[best + 1 .. n], bounds[best + 2 .. n + 1]);
            std.mem.copyForwards(u32, ranks[best .. n - 2], ranks[best + 1 .. n - 1]);
            n -= 1;
            if (best > 0) ranks[best - 1] = self.pairRank(piece[bounds[best - 1]..bounds[best + 1]]);
            if (best + 1 < n) ranks[best] = self.pairRank(piece[bounds[best]..bounds[best + 2]]);
        }
        try out.ensureUnusedCapacity(gpa, n);
        for (0..n) |i| out.appendAssumeCapacity(self.lookup(piece[bounds[i]..bounds[i + 1]]).?);
    }

    const Candidate = struct {
        rank: u32,
        /// Byte offsets of the left part's start, the boundary between the
        /// two parts, and the right part's end, at the time of insertion.
        start: u32,
        mid: u32,
        end: u32,

        fn order(_: void, a: Candidate, b: Candidate) std.math.Order {
            if (a.rank != b.rank) return std.math.order(a.rank, b.rank);
            return std.math.order(a.start, b.start);
        }
    };

    /// Merge loop for long pieces: parts form a linked list indexed by their
    /// start offset and candidate pairs sit in a min-heap ordered by
    /// (rank, position). Entries made stale by an earlier merge are detected
    /// by comparing their recorded boundaries with the current ones.
    pub fn mergeLarge(self: *const Tokenizer, gpa: Allocator, piece: []const u8, out: *std.ArrayList(TokenId)) Allocator.Error!void {
        const n: u32 = @intCast(piece.len);
        // part_end[s] is the end of the part starting at s (0 when no part
        // starts there); part_prev[s] is the start of the part before it.
        const part_end = try gpa.alloc(u32, n);
        defer gpa.free(part_end);
        const part_prev = try gpa.alloc(u32, n);
        defer gpa.free(part_prev);
        for (0..n) |i| {
            part_end[i] = @intCast(i + 1);
            part_prev[i] = @intCast(i -| 1);
        }

        var heap = std.PriorityQueue(Candidate, void, Candidate.order).initContext({});
        defer heap.deinit(gpa);
        try heap.ensureTotalCapacity(gpa, n);
        for (0..n - 1) |i| {
            const r = self.pairRank(piece[i .. i + 2]);
            if (r != no_rank) try heap.push(gpa, .{ .rank = r, .start = @intCast(i), .mid = @intCast(i + 1), .end = @intCast(i + 2) });
        }

        while (heap.pop()) |c| {
            if (part_end[c.start] != c.mid or part_end[c.mid] != c.end) continue;
            part_end[c.start] = c.end;
            part_end[c.mid] = 0;
            if (c.end < n) {
                part_prev[c.end] = c.start;
                const next_end = part_end[c.end];
                const r = self.pairRank(piece[c.start..next_end]);
                if (r != no_rank) try heap.push(gpa, .{ .rank = r, .start = c.start, .mid = c.end, .end = next_end });
            }
            if (c.start > 0) {
                const prev = part_prev[c.start];
                const r = self.pairRank(piece[prev..c.end]);
                if (r != no_rank) try heap.push(gpa, .{ .rank = r, .start = prev, .mid = c.start, .end = c.end });
            }
        }

        var s: u32 = 0;
        while (s < n) {
            const e = part_end[s];
            try out.append(gpa, self.lookup(piece[s..e]).?);
            s = e;
        }
    }

    // ---- Qwen ------------------------------------------------------------

    /// The added token whose literal starts at `pos`, if any (the longest
    /// one). With `include_special` unset, special tokens are not recognised.
    fn addedAt(self: *const Tokenizer, text: []const u8, pos: usize, include_special: bool) ?Added {
        for (self.added) |a| {
            if (a.special and !include_special) continue;
            if (std.mem.startsWith(u8, text[pos..], a.literal)) return a;
        }
        return null;
    }

    /// Qwen encoding: added tokens are cut out of the raw text; every stretch
    /// in between is NFC-normalized and BPE-encoded on its own.
    fn encodeQwen(self: *const Tokenizer, gpa: Allocator, text: []const u8, include_special: bool, out: *std.ArrayList(TokenId)) Allocator.Error!void {
        var seg_start: usize = 0;
        var search: usize = 0;
        while (std.mem.indexOfScalarPos(u8, text, search, '<')) |open| {
            if (self.addedAt(text, open, include_special)) |hit| {
                try self.encodeQwenSegment(gpa, text[seg_start..open], out);
                try out.append(gpa, hit.id);
                seg_start = open + hit.literal.len;
                search = seg_start;
            } else {
                search = open + 1;
            }
        }
        try self.encodeQwenSegment(gpa, text[seg_start..], out);
    }

    fn encodeQwenSegment(self: *const Tokenizer, gpa: Allocator, segment: []const u8, out: *std.ArrayList(TokenId)) Allocator.Error!void {
        if (segment.len == 0) return;
        var normalized: std.ArrayList(u8) = .empty;
        defer normalized.deinit(gpa);
        var text = segment;
        if (!qwen_normalize.isUnchanged(segment)) {
            try qwen_normalize.nfc(gpa, segment, &normalized);
            text = normalized.items;
        }
        var pos: usize = 0;
        while (pos < text.len) {
            const end = qwen_scanner.pieceEnd(text, pos);
            const piece = text[pos..end];
            if (piece.len == 1) {
                try out.append(gpa, self.byte_ids[piece[0]]);
            } else if (piece.len <= small_piece_limit) {
                try self.bpeSmall(gpa, piece, out);
            } else try self.bpeLarge(gpa, piece, out);
            pos = end;
        }
    }

    fn findMerge(self: *const Tokenizer, left: u32, right: u32) ?MergeSlot {
        var i = mergeKeyHash(left, right) & self.merge_mask;
        while (true) : (i = (i + 1) & self.merge_mask) {
            const slot = self.merge_slots[i];
            if (slot.left == MergeSlot.empty_id) return null;
            if (slot.left == left and slot.right == right) return slot;
        }
    }

    /// Merge loop over a token array; each step scans all pairs.
    pub fn bpeSmall(self: *const Tokenizer, gpa: Allocator, piece: []const u8, out: *std.ArrayList(TokenId)) Allocator.Error!void {
        // ids[i] is part i; ranks[i] / joined[i] describe parts i and i + 1 joined.
        var ids: [small_piece_limit]u32 = undefined;
        var ranks: [small_piece_limit]u32 = undefined;
        var joined: [small_piece_limit]u32 = undefined;
        var n = piece.len;
        for (piece, 0..) |b, i| ids[i] = self.byte_ids[b];
        for (0..n - 1) |i| self.setPair(&ranks, &joined, &ids, i);

        while (n > 1) {
            var best: usize = 0;
            var best_rank = no_rank;
            for (ranks[0 .. n - 1], 0..) |r, i| {
                if (r < best_rank) {
                    best_rank = r;
                    best = i;
                }
            }
            if (best_rank == no_rank) break;
            ids[best] = joined[best];
            std.mem.copyForwards(u32, ids[best + 1 .. n - 1], ids[best + 2 .. n]);
            std.mem.copyForwards(u32, ranks[best .. n - 2], ranks[best + 1 .. n - 1]);
            std.mem.copyForwards(u32, joined[best .. n - 2], joined[best + 1 .. n - 1]);
            n -= 1;
            if (best > 0) self.setPair(&ranks, &joined, &ids, best - 1);
            if (best + 1 < n) self.setPair(&ranks, &joined, &ids, best);
        }
        try out.appendSlice(gpa, ids[0..n]);
    }

    fn setPair(self: *const Tokenizer, ranks: []u32, joined: []u32, ids: []const u32, i: usize) void {
        if (self.findMerge(ids[i], ids[i + 1])) |m| {
            ranks[i] = m.rank;
            joined[i] = m.id;
        } else {
            ranks[i] = no_rank;
        }
    }

    const QwenCandidate = struct {
        rank: u32,
        start: u32,
        mid: u32,
        end: u32,
        id: u32,

        fn order(_: void, a: QwenCandidate, b: QwenCandidate) std.math.Order {
            if (a.rank != b.rank) return std.math.order(a.rank, b.rank);
            return std.math.order(a.start, b.start);
        }
    };

    /// Merge loop for long pieces: the same procedure as `mergeLarge`, over
    /// token ids and the merge table.
    pub fn bpeLarge(self: *const Tokenizer, gpa: Allocator, piece: []const u8, out: *std.ArrayList(TokenId)) Allocator.Error!void {
        const n: u32 = @intCast(piece.len);
        // part_end[s] is the end of the part starting at s (0 when no part
        // starts there), part_id[s] its token, part_prev[s] the start of the
        // part before it.
        const part_end = try gpa.alloc(u32, n);
        defer gpa.free(part_end);
        const part_id = try gpa.alloc(u32, n);
        defer gpa.free(part_id);
        const part_prev = try gpa.alloc(u32, n);
        defer gpa.free(part_prev);
        for (0..n) |i| {
            part_end[i] = @intCast(i + 1);
            part_id[i] = self.byte_ids[piece[i]];
            part_prev[i] = @intCast(i -| 1);
        }

        var heap = std.PriorityQueue(QwenCandidate, void, QwenCandidate.order).initContext({});
        defer heap.deinit(gpa);
        try heap.ensureTotalCapacity(gpa, n);
        for (0..n - 1) |i| {
            if (self.findMerge(part_id[i], part_id[i + 1])) |m| {
                try heap.push(gpa, .{ .rank = m.rank, .start = @intCast(i), .mid = @intCast(i + 1), .end = @intCast(i + 2), .id = m.id });
            }
        }

        while (heap.pop()) |c| {
            if (part_end[c.start] != c.mid or part_end[c.mid] != c.end) continue;
            part_end[c.start] = c.end;
            part_end[c.mid] = 0;
            part_id[c.start] = c.id;
            if (c.end < n) {
                part_prev[c.end] = c.start;
                if (self.findMerge(c.id, part_id[c.end])) |m| {
                    try heap.push(gpa, .{ .rank = m.rank, .start = c.start, .mid = c.end, .end = part_end[c.end], .id = m.id });
                }
            }
            if (c.start > 0) {
                const prev = part_prev[c.start];
                if (self.findMerge(part_id[prev], c.id)) |m| {
                    try heap.push(gpa, .{ .rank = m.rank, .start = prev, .mid = c.start, .end = c.end, .id = m.id });
                }
            }
        }

        var s: u32 = 0;
        while (s < n) {
            try out.append(gpa, part_id[s]);
            s = part_end[s];
        }
    }

    /// Appends the bytes of `ids` to `out`. Special tokens are written as
    /// their literal text unless `skip_special` is set.
    pub fn decode(self: *const Tokenizer, gpa: Allocator, ids: []const TokenId, skip_special: bool, out: *std.ArrayList(u8)) Allocator.Error!void {
        for (ids) |id| {
            if (skip_special and self.isSpecial(id)) continue;
            try out.appendSlice(gpa, self.tokenBytes(id));
        }
    }
};

// ---------------------------------------------------------------------------
// Qwen3.5: tokenizer.json loading and merge-list BPE.

/// Byte-level alphabet of GPT-2 style vocabularies: printable Latin-1 bytes
/// stand for themselves, every other byte is shifted into U+0100 and above
/// (space becomes U+0120).
const byte_level_alphabet: [256]u21 = blk: {
    var t: [256]u21 = undefined;
    var shifted: u21 = 0;
    for (&t, 0..) |*cp, b| {
        const printable = (b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE and b <= 0xFF);
        if (printable) {
            cp.* = b;
        } else {
            cp.* = 256 + shifted;
            shifted += 1;
        }
    }
    break :blk t;
};

/// Minimal reader for the parts of tokenizer.json that matter. It exists
/// because the vocabulary object has a quarter of a million members, which
/// the generic parser (quadratic in the member count of an object) cannot
/// take.
const JsonReader = struct {
    text: []const u8,
    pos: usize = 0,

    const Error = error{ InvalidVocabulary, OutOfMemory };

    fn skipWs(r: *JsonReader) void {
        while (r.pos < r.text.len and (r.text[r.pos] == ' ' or r.text[r.pos] == '\n' or r.text[r.pos] == '\t' or r.text[r.pos] == '\r')) r.pos += 1;
    }

    fn peek(r: *JsonReader) ?u8 {
        r.skipWs();
        return if (r.pos < r.text.len) r.text[r.pos] else null;
    }

    fn expect(r: *JsonReader, ch: u8) Error!void {
        if (r.peek() != ch) return error.InvalidVocabulary;
        r.pos += 1;
    }

    /// Consumes `,` (returns true) or `close` (returns false).
    fn more(r: *JsonReader, close: u8) Error!bool {
        const ch = r.peek() orelse return error.InvalidVocabulary;
        r.pos += 1;
        if (ch == ',') return true;
        if (ch == close) return false;
        return error.InvalidVocabulary;
    }

    /// A string; the result is a slice of the input unless it has escapes.
    fn string(r: *JsonReader, arena: Allocator) Error![]const u8 {
        try r.expect('"');
        const start = r.pos;
        while (r.pos < r.text.len and r.text[r.pos] != '"' and r.text[r.pos] != '\\') r.pos += 1;
        if (r.pos >= r.text.len) return error.InvalidVocabulary;
        if (r.text[r.pos] == '"') {
            defer r.pos += 1;
            return r.text[start..r.pos];
        }
        // Escapes: let the generic parser decode this one string.
        r.pos = start - 1;
        const end = try r.skipString();
        const v = json.parse(arena, r.text[start - 1 .. end]) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidJson => return error.InvalidVocabulary,
        };
        return v.string;
    }

    fn skipString(r: *JsonReader) Error!usize {
        try r.expect('"');
        while (r.pos < r.text.len) : (r.pos += 1) {
            switch (r.text[r.pos]) {
                '\\' => r.pos += 1,
                '"' => {
                    r.pos += 1;
                    return r.pos;
                },
                else => {},
            }
        }
        return error.InvalidVocabulary;
    }

    fn int(r: *JsonReader) Error!u32 {
        r.skipWs();
        const start = r.pos;
        while (r.pos < r.text.len and r.text[r.pos] >= '0' and r.text[r.pos] <= '9') r.pos += 1;
        return std.fmt.parseInt(u32, r.text[start..r.pos], 10) catch error.InvalidVocabulary;
    }

    fn skipValue(r: *JsonReader) Error!void {
        const ch = r.peek() orelse return error.InvalidVocabulary;
        switch (ch) {
            '"' => _ = try r.skipString(),
            '{', '[' => {
                const close: u8 = if (ch == '{') '}' else ']';
                r.pos += 1;
                if (r.peek() == close) {
                    r.pos += 1;
                    return;
                }
                while (true) {
                    if (ch == '{') {
                        _ = try r.skipString();
                        try r.expect(':');
                    }
                    try r.skipValue();
                    if (!try r.more(close)) return;
                }
            },
            else => {
                while (r.pos < r.text.len and std.mem.indexOfScalar(u8, ",]} \n\r\t", r.text[r.pos]) == null) r.pos += 1;
            },
        }
    }
};

const AddedSource = struct { id: TokenId, content: []const u8, special: bool };

/// Inverse of `byte_level_alphabet` for code points below 0x200.
const alphabet_inverse: [0x200]i16 = blk: {
    var t: [0x200]i16 = @splat(-1);
    for (byte_level_alphabet, 0..) |cp, b| t[cp] = @intCast(b);
    break :blk t;
};

fn decodeByteLevelFast(arena: Allocator, s: []const u8) JsonReader.Error![]const u8 {
    const out = try arena.alloc(u8, s.len);
    var n: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        const len = std.unicode.utf8ByteSequenceLength(s[i]) catch return error.InvalidVocabulary;
        if (i + len > s.len) return error.InvalidVocabulary;
        const cp = std.unicode.utf8Decode(s[i .. i + len]) catch return error.InvalidVocabulary;
        if (cp >= alphabet_inverse.len or alphabet_inverse[cp] < 0) return error.InvalidVocabulary;
        out[n] = @intCast(alphabet_inverse[cp]);
        n += 1;
        i += len;
    }
    return out[0..n];
}

const TokenSource = struct { id: TokenId, bytes: []const u8 };
const MergeSource = struct { left: []const u8, right: []const u8 };

fn longerLiteralFirst(_: void, a: Added, b: Added) bool {
    return a.literal.len > b.literal.len;
}

fn mergeKeyHash(left: u32, right: u32) u32 {
    return @truncate((@as(u64, left) *% 0x9E3779B97F4A7C15 ^ @as(u64, right) *% 0xC2B2AE3D27D4EB4F) >> 24);
}

/// Parses `tokenizer.json` (model.vocab, model.merges, added_tokens) and the
/// optional `tokenizer_config.json` (added_tokens_decoder). Tokens that
/// the config adds on top of tokenizer.json are included: the reference
/// tokenizer loads them too.
pub fn loadQwenFromBytes(gpa: Allocator, tokenizer_json: []const u8, config_json: ?[]const u8) Tokenizer.LoadError!Tokenizer {
    qwen_scanner.init();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var vocab: std.ArrayList(TokenSource) = .empty;
    var merges: std.ArrayList(MergeSource) = .empty;
    var added_sources: std.ArrayList(AddedSource) = .empty;

    var r: JsonReader = .{ .text = tokenizer_json };
    try r.expect('{');
    while (true) {
        const key = try r.string(arena);
        try r.expect(':');
        if (std.mem.eql(u8, key, "added_tokens")) {
            const start = r.pos;
            try r.skipValue();
            const v = json.parse(arena, tokenizer_json[start..r.pos]) catch return error.InvalidVocabulary;
            if (v != .array) return error.InvalidVocabulary;
            for (v.array) |item| {
                const id = item.get("id").?.asInt() orelse return error.InvalidVocabulary;
                const content = (item.get("content") orelse return error.InvalidVocabulary).asString() orelse return error.InvalidVocabulary;
                const is_special = if (item.get("special")) |sp| sp == .bool and sp.bool else false;
                try added_sources.append(arena, .{ .id = @intCast(id), .content = content, .special = is_special });
            }
        } else if (std.mem.eql(u8, key, "model")) {
            try r.expect('{');
            while (true) {
                const mkey = try r.string(arena);
                try r.expect(':');
                if (std.mem.eql(u8, mkey, "vocab")) {
                    try r.expect('{');
                    while (true) {
                        const token = try r.string(arena);
                        try r.expect(':');
                        const id = try r.int();
                        try vocab.append(arena, .{ .id = id, .bytes = try decodeByteLevelFast(arena, token) });
                        if (!try r.more('}')) break;
                    }
                } else if (std.mem.eql(u8, mkey, "merges")) {
                    try r.expect('[');
                    while (true) {
                        var pair: [2][]const u8 = undefined;
                        if (r.peek() == '[') {
                            r.pos += 1;
                            pair[0] = try r.string(arena);
                            try r.expect(',');
                            pair[1] = try r.string(arena);
                            try r.expect(']');
                        } else {
                            const joined = try r.string(arena);
                            const sp = std.mem.indexOfScalar(u8, joined, ' ') orelse return error.InvalidVocabulary;
                            pair = .{ joined[0..sp], joined[sp + 1 ..] };
                        }
                        try merges.append(arena, .{ .left = try decodeByteLevelFast(arena, pair[0]), .right = try decodeByteLevelFast(arena, pair[1]) });
                        if (!try r.more(']')) break;
                    }
                } else try r.skipValue();
                if (!try r.more('}')) break;
            }
        } else try r.skipValue();
        if (!try r.more('}')) break;
    }

    if (config_json) |config| {
        const v = json.parse(arena, config) catch return error.InvalidVocabulary;
        if (v.get("added_tokens_decoder")) |decoder| {
            if (decoder != .object) return error.InvalidVocabulary;
            for (decoder.object) |m| {
                const id = std.fmt.parseInt(TokenId, m.key, 10) catch return error.InvalidVocabulary;
                var known = false;
                for (added_sources.items) |a| {
                    if (a.id == id) known = true;
                }
                if (known) continue;
                const content = (m.value.get("content") orelse return error.InvalidVocabulary).asString() orelse return error.InvalidVocabulary;
                const is_special = if (m.value.get("special")) |sp| sp == .bool and sp.bool else false;
                try added_sources.append(arena, .{ .id = id, .content = content, .special = is_special });
            }
        }
    }

    return buildQwen(gpa, arena, vocab.items, merges.items, added_sources.items);
}

/// Loads the Qwen tokenizer from the metadata of a GGUF file (llama.cpp
/// "gpt2" model with the qwen35 pre-tokenizer): tokens of type 1 are the
/// byte-level vocabulary, types 3 (control) and 4 (user-defined) the added
/// tokens, type 5 (unused padding) is left out. Control tokens are special
/// except the fill-in-the-middle and repository tokens, which Qwen's own
/// tokenizer lists as plain added tokens.
pub fn loadQwenFromGguf(gpa: Allocator, file: *const gguf.File) !Tokenizer {
    qwen_scanner.init();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    if (!std.mem.eql(u8, try file.string("tokenizer.ggml.model"), "gpt2")) return error.InvalidVocabulary;
    const pre = try file.string("tokenizer.ggml.pre");
    if (!std.mem.eql(u8, pre, "qwen35") and !std.mem.eql(u8, pre, "qwen2")) return error.InvalidVocabulary;
    const tokens = try file.stringArray("tokenizer.ggml.tokens");
    const types = try file.intArray(arena, "tokenizer.ggml.token_type");
    const merge_strs = try file.stringArray("tokenizer.ggml.merges");
    if (types.len != tokens.len) return error.InvalidVocabulary;
    var vocab: std.ArrayList(TokenSource) = .empty;
    var added: std.ArrayList(AddedSource) = .empty;
    for (tokens, types, 0..) |t, ty, i| {
        const id: TokenId = @intCast(i);
        switch (ty) {
            1 => try vocab.append(arena, .{ .id = id, .bytes = try decodeByteLevelFast(arena, t) }),
            3, 4 => {
                const plain = ty == 4 or std.mem.startsWith(u8, t, "<|fim_") or std.mem.eql(u8, t, "<|repo_name|>") or std.mem.eql(u8, t, "<|file_sep|>");
                try added.append(arena, .{ .id = id, .content = t, .special = !plain });
            },
            5 => {},
            else => return error.InvalidVocabulary,
        }
    }
    const merges = try arena.alloc(MergeSource, merge_strs.len);
    for (merge_strs, merges) |m, *dst| {
        const sp = std.mem.indexOfScalar(u8, m, ' ') orelse return error.InvalidVocabulary;
        dst.* = .{ .left = try decodeByteLevelFast(arena, m[0..sp]), .right = try decodeByteLevelFast(arena, m[sp + 1 ..]) };
    }
    return buildQwen(gpa, arena, vocab.items, merges, added.items);
}

fn buildQwen(gpa: Allocator, arena: Allocator, vocab: []const TokenSource, merges: []const MergeSource, added_sources: []const AddedSource) Tokenizer.LoadError!Tokenizer {
    // Token bytes by id.
    var count: usize = 0;
    for (vocab) |t| count = @max(count, @as(usize, t.id) + 1);
    for (added_sources) |a| count = @max(count, @as(usize, a.id) + 1);
    if (count == 0 or count > (1 << 24)) return error.InvalidVocabulary;
    const by_id = try arena.alloc(?[]const u8, count);
    @memset(by_id, null);
    const is_added = try arena.alloc(bool, count);
    @memset(is_added, false);
    for (vocab) |t| by_id[t.id] = t.bytes;
    for (added_sources) |a| {
        by_id[a.id] = a.content;
        is_added[a.id] = true;
    }

    var blob: std.ArrayList(u8) = .empty;
    errdefer blob.deinit(gpa);
    var offsets: std.ArrayList(u32) = .empty;
    errdefer offsets.deinit(gpa);
    for (by_id) |maybe| {
        const bytes = maybe orelse return error.InvalidVocabulary;
        try offsets.append(gpa, @intCast(blob.items.len));
        try blob.appendSlice(gpa, bytes);
    }
    try offsets.append(gpa, @intCast(blob.items.len));

    var self: Tokenizer = .{
        .gpa = gpa,
        .blob = &.{},
        .offsets = &.{},
        .slots = &.{},
        .slot_mask = 0,
        .specials = .empty,
        .kind = .qwen,
    };
    self.blob = try blob.toOwnedSlice(gpa);
    errdefer gpa.free(self.blob);
    self.offsets = try offsets.toOwnedSlice(gpa);
    errdefer gpa.free(self.offsets);

    // Byte-keyed lookup of the ordinary tokens (used to resolve merges).
    const slot_count = std.math.ceilPowerOfTwoAssert(u32, @intCast(count * 2));
    self.slots = try gpa.alloc(u32, slot_count);
    errdefer gpa.free(self.slots);
    @memset(self.slots, Tokenizer.empty_slot);
    self.slot_mask = slot_count - 1;
    for (0..count) |id| {
        if (is_added[id]) continue;
        var i = Tokenizer.hashBytes(self.tokenBytes(@intCast(id))) & self.slot_mask;
        while (self.slots[i] != Tokenizer.empty_slot) i = (i + 1) & self.slot_mask;
        self.slots[i] = @intCast(id);
    }

    for (0..256) |b| {
        const byte: [1]u8 = .{@intCast(b)};
        self.byte_ids[b] = self.lookup(&byte) orelse return error.InvalidVocabulary;
    }

    // The merge table, keyed by the ids of the two parts.
    const merge_count = std.math.ceilPowerOfTwoAssert(u32, @intCast(merges.len * 2 + 2));
    self.merge_slots = try gpa.alloc(MergeSlot, merge_count);
    errdefer gpa.free(self.merge_slots);
    @memset(self.merge_slots, .{});
    self.merge_mask = merge_count - 1;
    var concat: std.ArrayList(u8) = .empty;
    for (merges, 0..) |m, rank| {
        concat.clearRetainingCapacity();
        try concat.appendSlice(arena, m.left);
        try concat.appendSlice(arena, m.right);
        const left = self.lookup(m.left) orelse return error.InvalidVocabulary;
        const right = self.lookup(m.right) orelse return error.InvalidVocabulary;
        const merged = self.lookup(concat.items) orelse return error.InvalidVocabulary;
        var i = mergeKeyHash(left, right) & self.merge_mask;
        while (true) : (i = (i + 1) & self.merge_mask) {
            const slot = &self.merge_slots[i];
            if (slot.left == MergeSlot.empty_id or (slot.left == left and slot.right == right)) {
                slot.* = .{ .left = left, .right = right, .rank = @intCast(rank), .id = merged };
                break;
            }
        }
    }

    // Added tokens: matched in raw text, longest literal first.
    self.added = try gpa.alloc(Added, added_sources.len);
    errdefer gpa.free(self.added);
    self.special_flags = try gpa.alloc(bool, count);
    errdefer gpa.free(self.special_flags);
    @memset(self.special_flags, false);
    for (added_sources, self.added) |a, *dest| {
        dest.* = .{ .id = a.id, .literal = self.tokenBytes(a.id), .special = a.special };
        self.special_flags[a.id] = a.special;
    }
    std.mem.sort(Added, self.added, {}, longerLiteralFirst);
    errdefer self.specials.deinit(gpa);
    for (self.added) |a| try self.specials.put(gpa, a.literal, a.id);
    return self;
}

const json = @import("../json_canon.zig");
const gguf = @import("../gguf.zig");

/// Length of the longest prefix of `bytes` that does not end inside a UTF-8
/// sequence that more bytes could still complete. Malformed bytes count as
/// complete (they will never become valid).
pub fn completeUtf8Len(bytes: []const u8) usize {
    const n = bytes.len;
    // A sequence is at most 4 bytes, so an incomplete one starts within the last 3.
    var back: usize = 1;
    while (back <= 3 and back <= n) : (back += 1) {
        const b = bytes[n - back];
        if (b & 0xC0 == 0x80) continue;
        const need: usize = if (b >= 0xF0 and b <= 0xF4) 4 else if (b >= 0xE0) 3 else if (b >= 0xC2) 2 else 1;
        if (b >= 0x80 and need > back and b < 0xF5) return n - back;
        return n;
    }
    return n;
}

/// Appends `bytes` to `out`, replacing every malformed UTF-8 sequence with
/// U+FFFD the way a lossy decoder does (one replacement per maximal invalid
/// prefix).
pub fn appendLossyUtf8(gpa: Allocator, out: *std.ArrayList(u8), bytes: []const u8) Allocator.Error!void {
    var i: usize = 0;
    while (i < bytes.len) {
        const b = bytes[i];
        if (b < 0x80) {
            try out.append(gpa, b);
            i += 1;
            continue;
        }
        const n = validSequenceLen(bytes[i..]);
        if (n.valid) {
            try out.appendSlice(gpa, bytes[i .. i + n.len]);
        } else {
            try out.appendSlice(gpa, "\u{FFFD}");
        }
        i += n.len;
    }
}

const SeqLen = struct { len: usize, valid: bool };

/// Length of the UTF-8 sequence at the start of `bytes` (non-ASCII lead), or
/// of the maximal malformed prefix to replace.
fn validSequenceLen(bytes: []const u8) SeqLen {
    const b0 = bytes[0];
    var lo: u8 = 0x80;
    var hi: u8 = 0xBF;
    var need: usize = undefined;
    switch (b0) {
        0xC2...0xDF => need = 1,
        0xE0 => {
            need = 2;
            lo = 0xA0;
        },
        0xE1...0xEC, 0xEE...0xEF => need = 2,
        0xED => {
            need = 2;
            hi = 0x9F;
        },
        0xF0 => {
            need = 3;
            lo = 0x90;
        },
        0xF1...0xF3 => need = 3,
        0xF4 => {
            need = 3;
            hi = 0x8F;
        },
        else => return .{ .len = 1, .valid = false },
    }
    var i: usize = 1;
    while (i <= need) : (i += 1) {
        if (i >= bytes.len) return .{ .len = i, .valid = false };
        const b = bytes[i];
        if (b < lo or b > hi) return .{ .len = i, .valid = false };
        lo = 0x80;
        hi = 0xBF;
    }
    return .{ .len = need + 1, .valid = true };
}

/// Incremental detokenizer: turns token ids into text, emitting only complete
/// UTF-8 sequences and holding back a trailing partial one until the tokens
/// that complete it arrive.
pub const StreamDecoder = struct {
    tokenizer: *const Tokenizer,
    /// Bytes of a trailing incomplete UTF-8 sequence (at most 3).
    pending: [4]u8 = undefined,
    pending_len: u8 = 0,

    pub fn init(tokenizer: *const Tokenizer) StreamDecoder {
        return .{ .tokenizer = tokenizer };
    }

    /// Appends the text that becomes available with token `id` to `out`.
    pub fn feed(self: *StreamDecoder, gpa: Allocator, id: TokenId, out: *std.ArrayList(u8)) Allocator.Error!void {
        return self.feedBytes(gpa, self.tokenizer.tokenBytes(id), out);
    }

    pub fn feedBytes(self: *StreamDecoder, gpa: Allocator, bytes: []const u8, out: *std.ArrayList(u8)) Allocator.Error!void {
        if (self.pending_len == 0) {
            const done = completeUtf8Len(bytes);
            try appendLossyUtf8(gpa, out, bytes[0..done]);
            self.pending_len = @intCast(bytes.len - done);
            @memcpy(self.pending[0..self.pending_len], bytes[done..]);
            return;
        }
        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(gpa);
        try joined.appendSlice(gpa, self.pending[0..self.pending_len]);
        try joined.appendSlice(gpa, bytes);
        self.pending_len = 0;
        const done = completeUtf8Len(joined.items);
        try appendLossyUtf8(gpa, out, joined.items[0..done]);
        self.pending_len = @intCast(joined.items.len - done);
        @memcpy(self.pending[0..self.pending_len], joined.items[done..]);
    }

    /// Emits what is still held back (as U+FFFD, since it never completed).
    pub fn flush(self: *StreamDecoder, gpa: Allocator, out: *std.ArrayList(u8)) Allocator.Error!void {
        if (self.pending_len == 0) return;
        try appendLossyUtf8(gpa, out, self.pending[0..self.pending_len]);
        self.pending_len = 0;
    }
};

/// Stop-string filter for streamed text. Text goes in as it is produced; what
/// comes out is the text that can no longer turn out to be part of a stop
/// string. When a stop string completes, the text before it is released and
/// everything after is dropped.
pub const StopFilter = struct {
    /// Owns `held`.
    gpa: Allocator,
    stops: []const []const u8,
    held: std.ArrayList(u8) = .empty,
    /// Index into `stops` of the string that matched.
    matched: ?usize = null,

    pub fn init(gpa: Allocator, stops: []const []const u8) StopFilter {
        return .{ .gpa = gpa, .stops = stops };
    }

    pub fn deinit(self: *StopFilter) void {
        self.held.deinit(self.gpa);
    }

    /// Feeds `text`; appends the releasable part to `out` (allocated with
    /// `out_gpa`). Returns true once a stop string has matched (further
    /// input is ignored).
    pub fn feed(self: *StopFilter, out_gpa: Allocator, text: []const u8, out: *std.ArrayList(u8)) Allocator.Error!bool {
        if (self.matched != null) return true;
        if (self.stops.len == 0) {
            try out.appendSlice(out_gpa, text);
            return false;
        }
        try self.held.appendSlice(self.gpa, text);
        const buf = self.held.items;

        // Earliest match wins; on equal position the first listed stop string.
        var best_pos: usize = buf.len;
        for (self.stops, 0..) |stop, i| {
            if (stop.len == 0) continue;
            if (std.mem.indexOf(u8, buf, stop)) |p| {
                if (p < best_pos) {
                    best_pos = p;
                    self.matched = i;
                }
            }
        }
        if (self.matched != null) {
            try out.appendSlice(out_gpa, buf[0..best_pos]);
            self.held.clearRetainingCapacity();
            return true;
        }

        // Keep the longest suffix that is a proper prefix of some stop string.
        var keep: usize = 0;
        for (self.stops) |stop| {
            if (stop.len < 2) continue;
            var k = @min(stop.len - 1, buf.len);
            while (k > keep) : (k -= 1) {
                if (std.mem.eql(u8, buf[buf.len - k ..], stop[0..k])) {
                    keep = k;
                    break;
                }
            }
        }
        const release = buf.len - keep;
        try out.appendSlice(out_gpa, buf[0..release]);
        std.mem.copyForwards(u8, self.held.items[0..keep], buf[release..]);
        self.held.shrinkRetainingCapacity(keep);
        return false;
    }

    /// Releases the held-back text (end of the stream, or a point no stop
    /// string may span).
    pub fn flush(self: *StopFilter, out_gpa: Allocator, out: *std.ArrayList(u8)) Allocator.Error!void {
        if (self.matched != null) return;
        try out.appendSlice(out_gpa, self.held.items);
        self.held.clearRetainingCapacity();
    }
};

test "complete utf-8 prefix" {
    try std.testing.expectEqual(@as(usize, 3), completeUtf8Len("abc"));
    try std.testing.expectEqual(@as(usize, 1), completeUtf8Len("a\xE2\x82"));
    try std.testing.expectEqual(@as(usize, 4), completeUtf8Len("a\xE2\x82\xAC"));
    try std.testing.expectEqual(@as(usize, 0), completeUtf8Len("\xF0\x9F\x98"));
    try std.testing.expectEqual(@as(usize, 1), completeUtf8Len("\xFF"));
    try std.testing.expectEqual(@as(usize, 2), completeUtf8Len("\x80\x80"));
}

test "lossy utf-8" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try appendLossyUtf8(gpa, &out, "a\xFFb\xE2\x82z\xE2\x82\xAC");
    try std.testing.expectEqualStrings("a\u{FFFD}b\u{FFFD}z\u{20AC}", out.items);
}

test "stop filter holds back partial matches" {
    const gpa = std.testing.allocator;
    var f = StopFilter.init(gpa, &.{ "END", "\n\n" });
    defer f.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try std.testing.expect(!try f.feed(gpa, "abc E", &out));
    try std.testing.expectEqualStrings("abc ", out.items);
    try std.testing.expect(!try f.feed(gpa, "Nx\n", &out));
    try std.testing.expectEqualStrings("abc ENx", out.items);
    try std.testing.expect(try f.feed(gpa, "\ntail", &out));
    try std.testing.expectEqualStrings("abc ENx", out.items);
    try std.testing.expectEqual(@as(?usize, 1), f.matched);
}
