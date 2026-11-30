//! CUDA graphs of the decode steps. A step (a target forward of t rows, the
//! output head over given rows, an MTP forward) is recorded once per shape
//! and replayed afterwards; the per-call inputs (token ids, first position)
//! live in device memory and are uploaded before the replay, so a graph only
//! depends on the buffers it was recorded with. Those addresses are part of
//! the key: when they change (another sequence, a reallocated cache) the
//! graph of the same shape is re-recorded and the executable updated in
//! place, which is much cheaper than instantiating a new one.
const std = @import("std");
const cuda = @import("../cuda.zig");

pub const Key = struct {
    /// Step kind and shape (rows, flags): graphs of one shape share a slot.
    shape: u64,
    /// Hash of every address the recording used that may change.
    buffers: u64,
};

pub fn shape(kind: u8, rows: u32, flags: u32) u64 {
    return @as(u64, kind) << 56 | @as(u64, flags) << 32 | rows;
}

/// Hash of a list of device addresses (and other values).
pub fn hash(values: []const u64) u64 {
    var h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
    h.update(std.mem.sliceAsBytes(values));
    return h.final();
}

pub const Cache = struct {
    const capacity = 48;

    gpu: *cuda.Gpu,
    slots: [capacity]Slot = undefined,
    n: usize = 0,
    clock: u64 = 0,
    recorded: u64 = 0,
    updated: u64 = 0,
    replayed: u64 = 0,

    const Slot = struct { key: Key, exec: cuda.GraphExec, used: u64 };

    pub fn deinit(c: *Cache) void {
        for (c.slots[0..c.n]) |s| c.gpu.destroyGraph(s.exec);
        c.n = 0;
    }

    /// Replays the graph of `key`, recording `record(ctx)` first when there
    /// is none for these buffers.
    pub fn run(c: *Cache, key: Key, ctx: anytype, comptime record: fn (@TypeOf(ctx)) anyerror!void) !void {
        c.clock += 1;
        const gpu = c.gpu;
        var same_shape: ?usize = null;
        for (c.slots[0..c.n], 0..) |*s, i| {
            if (s.key.shape != key.shape) continue;
            if (s.key.buffers == key.buffers) {
                s.used = c.clock;
                c.replayed += 1;
                return gpu.launchGraph(s.exec);
            }
            same_shape = i;
        }
        try gpu.beginCapture();
        record(ctx) catch |err| {
            // End the capture so the stream is usable again.
            if (gpu.endCapture()) |g| gpu.destroyGraphDef(g) else |_| {}
            return err;
        };
        const graph = try gpu.endCapture();
        defer gpu.destroyGraphDef(graph);
        if (same_shape) |i| {
            const s = &c.slots[i];
            if (gpu.updateExec(s.exec, graph)) {
                s.key = key;
                s.used = c.clock;
                c.updated += 1;
                return gpu.launchGraph(s.exec);
            }
            gpu.destroyGraph(s.exec);
            s.* = .{ .key = key, .exec = try gpu.instantiate(graph), .used = c.clock };
            c.recorded += 1;
            return gpu.launchGraph(s.exec);
        }
        var i = c.n;
        if (c.n == capacity) {
            i = 0;
            for (c.slots, 0..) |s, j| if (s.used < c.slots[i].used) {
                i = j;
            };
            gpu.destroyGraph(c.slots[i].exec);
        } else c.n += 1;
        c.slots[i] = .{ .key = key, .exec = try gpu.instantiate(graph), .used = c.clock };
        c.recorded += 1;
        return gpu.launchGraph(c.slots[i].exec);
    }
};
