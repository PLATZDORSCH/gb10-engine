//! Prefix cache: sequences of finished requests are kept so that a later
//! prompt sharing their beginning (the next turn of a chat, a repeated system
//! prompt) resumes from there instead of recomputing it.
//!
//! The KV caches are indexed by position and valid for every prefix. The
//! DeltaNet state is only valid at the position it belongs to, so a sequence
//! carries snapshots of it at chosen points (prefill chunk ends, prompt end,
//! generation end); a new prompt resumes at the latest snapshot inside the
//! shared prefix.
const std = @import("std");
const cuda = @import("../cuda.zig");
const qwen = @import("model.zig");
const mtp_mod = @import("mtp.zig");
const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;

/// DeltaNet states and conv histories of all DeltaNet layers, then the
/// target's final-norm hidden state of the position before the snapshot.
pub fn snapshotBytes(c: qwen.Config) usize {
    return hiddenOffset(c) + c.rowBytes();
}

fn hiddenOffset(c: qwen.Config) usize {
    return c.gdnLayers() * (c.stateBytes() + c.convBytes());
}

/// Snapshots kept per sequence (the newest ones): 6, fewer when a snapshot
/// is large (at most ~600 MB of snapshots per sequence).
pub fn maxSnapshots(c: qwen.Config) usize {
    return std.math.clamp(600_000_000 / snapshotBytes(c), 2, max_snapshots);
}
pub const max_snapshots = 6;

pub const Snapshot = struct {
    /// Number of positions the state covers.
    pos: u32,
    buf: DevicePtr,
    /// Address of the hidden row inside the snapshot.
    hidden_ptr: DevicePtr,

    pub fn hidden(s: Snapshot) DevicePtr {
        return s.hidden_ptr;
    }
};

pub const Entry = struct {
    gpa: Allocator,
    gpu: *cuda.Gpu,
    cfg: qwen.Config,
    /// Tokens of positions 0 .. seq.len.
    tokens: std.ArrayList(u32) = .empty,
    seq: qwen.Sequence,
    mtp: mtp_mod.State,
    snaps: std.ArrayList(Snapshot) = .empty,
    last_used: u64 = 0,

    pub fn create(gpa: Allocator, gpu: *cuda.Gpu, cfg: qwen.Config, capacity: u32) !*Entry {
        const e = try gpa.create(Entry);
        errdefer gpa.destroy(e);
        var seq = try qwen.Sequence.init(gpu, cfg, capacity);
        errdefer seq.deinit();
        const m = try mtp_mod.State.init(gpu, cfg.kvWidth(), capacity);
        e.* = .{ .gpa = gpa, .gpu = gpu, .cfg = cfg, .seq = seq, .mtp = m };
        return e;
    }

    pub fn destroy(e: *Entry) void {
        for (e.snaps.items) |s| e.gpu.free(s.buf);
        e.snaps.deinit(e.gpa);
        e.tokens.deinit(e.gpa);
        e.seq.deinit();
        e.mtp.deinit();
        e.gpa.destroy(e);
    }

    pub fn reserve(e: *Entry, capacity: u32) !void {
        try e.seq.reserve(capacity);
        try e.mtp.reserve(capacity);
    }

    pub fn bytes(e: *const Entry) usize {
        return e.seq.bytes() + e.mtp.bytes() + e.snaps.items.len * snapshotBytes(e.cfg);
    }

    /// Saves the current DeltaNet state of `seq` (at seq.len) together with
    /// the hidden row of position seq.len - 1, dropping the oldest snapshot
    /// beyond `maxSnapshots`.
    pub fn snapshot(e: *Entry, hidden_row: DevicePtr) !void {
        const seq = &e.seq;
        if (seq.pending != 0 or seq.len == 0) return;
        return e.snapshotFrom(seq.len, &seq.state, &seq.conv, 0, hidden_row);
    }

    /// Saves a snapshot at `pos` from the given per-layer states and conv
    /// histories (conv history of layer g at conv[g] + conv_offset).
    pub fn snapshotFrom(e: *Entry, pos: u32, states: *const [qwen.max_gdn_layers]DevicePtr, conv: *const [qwen.max_gdn_layers]DevicePtr, conv_offset: u64, hidden_row: DevicePtr) !void {
        if (e.snaps.items.len > 0 and e.snaps.items[e.snaps.items.len - 1].pos >= pos) return;
        const c = e.cfg;
        var buf: DevicePtr = 0;
        if (e.snaps.items.len >= maxSnapshots(c)) {
            buf = e.snaps.orderedRemove(0).buf;
        } else {
            buf = try e.gpu.alloc(snapshotBytes(c));
        }
        errdefer e.gpu.free(buf);
        var off: u64 = 0;
        for (0..c.gdnLayers()) |g| {
            try e.gpu.copy(buf + off, states[g], c.stateBytes());
            off += c.stateBytes();
        }
        for (0..c.gdnLayers()) |g| {
            try e.gpu.copy(buf + off, conv[g] + conv_offset, c.convBytes());
            off += c.convBytes();
        }
        try e.gpu.copy(buf + off, hidden_row, c.rowBytes());
        try e.snaps.append(e.gpa, .{ .pos = pos, .buf = buf, .hidden_ptr = buf + off });
    }

    /// Rewinds the sequence to snapshot `i` and drops the later snapshots.
    pub fn restore(e: *Entry, i: usize) !void {
        const snap = e.snaps.items[i];
        const c = e.cfg;
        var off: u64 = 0;
        for (0..c.gdnLayers()) |g| {
            try e.gpu.copy(e.seq.state[g], snap.buf + off, c.stateBytes());
            off += c.stateBytes();
        }
        for (0..c.gdnLayers()) |g| {
            try e.gpu.copy(e.seq.conv[g], snap.buf + off, c.convBytes());
            off += c.convBytes();
        }
        e.seq.len = snap.pos;
        e.seq.pending = 0;
        for (e.snaps.items[i + 1 ..]) |s| e.gpu.free(s.buf);
        e.snaps.shrinkRetainingCapacity(i + 1);
        e.tokens.shrinkRetainingCapacity(snap.pos);
    }
};

pub const Cache = struct {
    gpa: Allocator,
    budget: usize,
    entries: std.ArrayList(*Entry) = .empty,
    clock: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    reused_tokens: u64 = 0,

    pub fn deinit(c: *Cache) void {
        for (c.entries.items) |e| e.destroy();
        c.entries.deinit(c.gpa);
    }

    pub const Hit = struct { entry: *Entry, snapshot: usize };

    /// Removes and returns the entry with the longest reusable prefix of
    /// `prompt`, together with the snapshot to resume from. A snapshot is
    /// usable when its position is at most prompt.len and the tokens before
    /// it equal the prompt's.
    pub fn take(c: *Cache, prompt: []const u32) ?Hit {
        var best: ?Hit = null;
        var best_pos: u32 = 0;
        var best_index: usize = 0;
        for (c.entries.items, 0..) |e, ei| {
            const common = std.mem.indexOfDiff(u32, e.tokens.items, prompt) orelse @min(e.tokens.items.len, prompt.len);
            std.log.debug("prefix cache: entry of {d} tokens, {d} shared with the prompt, snapshots at {any}", .{ e.tokens.items.len, common, snapPositions(e) });
            var si = e.snaps.items.len;
            while (si > 0) {
                si -= 1;
                const pos = e.snaps.items[si].pos;
                if (pos <= common and pos <= prompt.len) {
                    if (pos > best_pos) {
                        best = .{ .entry = e, .snapshot = si };
                        best_pos = pos;
                        best_index = ei;
                    }
                    break;
                }
            }
        }
        if (best) |h| {
            _ = c.entries.orderedRemove(best_index);
            c.hits += 1;
            c.reused_tokens += best_pos;
            return h;
        }
        c.misses += 1;
        return null;
    }

    /// Keeps `e` and evicts the least recently used entries beyond the budget.
    pub fn put(c: *Cache, e: *Entry) !void {
        c.clock += 1;
        e.last_used = c.clock;
        try c.entries.append(c.gpa, e);
        while (c.total() > c.budget and c.entries.items.len > 0) {
            var oldest: usize = 0;
            for (c.entries.items, 0..) |x, i| {
                if (x.last_used < c.entries.items[oldest].last_used) oldest = i;
            }
            c.entries.orderedRemove(oldest).destroy();
        }
    }

    fn total(c: *const Cache) usize {
        var n: usize = 0;
        for (c.entries.items) |e| n += e.bytes();
        return n;
    }
};

fn snapPositions(e: *const Entry) [max_snapshots]u32 {
    var out: [max_snapshots]u32 = @splat(0);
    for (e.snaps.items, 0..) |sn, i| out[i] = sn.pos;
    return out;
}
