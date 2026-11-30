//! Chip probes. They measure, on the actual GPU, the facts the kernels depend on:
//! the operand layout of the block-scaled FP4 MMA and the sequential read rate.
const std = @import("std");
const cuda = @import("cuda.zig");
const Gpu = cuda.Gpu;
const Allocator = std.mem.Allocator;

const print = std.debug.print;

fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub fn run(gpa: Allocator, gpu: *Gpu, args: []const [:0]const u8) !void {
    var name_buf: [128]u8 = undefined;
    const mem = try gpu.memInfo();
    print("device: {s}, sm_{d}{d}, {d} SMs, integrated={d}, memory free {d:.1} / {d:.1} GiB\n", .{
        gpu.name(&name_buf),
        try gpu.attribute(cuda.attr.compute_capability_major),
        try gpu.attribute(cuda.attr.compute_capability_minor),
        try gpu.attribute(cuda.attr.multiprocessor_count),
        try gpu.attribute(cuda.attr.integrated),
        gib(mem.free),
        gib(mem.total),
    });

    const all = args.len == 0;
    if (all or has(args, "saxpy")) try saxpy(gpa, gpu);
    if (all or has(args, "mma")) try mmaLayout(gpa, gpu, has(args, "dump"));
    if (all or has(args, "launch")) try launchOverhead(gpu);
    if (all or has(args, "read")) try readRate(gpa, gpu);
}

fn has(args: []const [:0]const u8, what: []const u8) bool {
    for (args) |a| if (std.mem.eql(u8, a, what)) return true;
    return false;
}

fn gib(bytes: usize) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
}

fn saxpy(gpa: Allocator, gpu: *Gpu) !void {
    const n = 1000;
    const x = try gpa.alloc(f32, n);
    defer gpa.free(x);
    const y = try gpa.alloc(f32, n);
    defer gpa.free(y);
    for (x, y, 0..) |*xv, *yv, i| {
        xv.* = @floatFromInt(i);
        yv.* = 1.0;
    }
    const dx = try gpu.allocFrom(f32, x);
    defer gpu.free(dx);
    const dy = try gpu.allocFrom(f32, y);
    defer gpu.free(dy);
    const f = try gpu.function("probe_saxpy");
    try gpu.launch(f, .{ 4, 1, 1 }, .{ 256, 1, 1 }, .{ @as(f32, 2.0), dx, dy, @as(u32, n) });
    try gpu.download(f32, y, dy);
    for (y, 0..) |v, i| {
        if (v != 2.0 * @as(f32, @floatFromInt(i)) + 1.0) return error.SaxpyMismatch;
    }
    print("saxpy: ok\n", .{});
}

/// Cost of one kernel launch when launches are queued back to back, which is
/// what a decode step with several hundred small kernels looks like.
fn launchOverhead(gpu: *Gpu) !void {
    const counter = try gpu.alloc(4);
    defer gpu.free(counter);
    try gpu.fill32(counter, 0, 1);
    const f = try gpu.function("probe_noop");
    const n = 20000;
    for ([_]u32{ 1, 48, 512 }) |blocks| {
        try gpu.sync();
        const t0 = nowNs();
        for (0..n) |_| try gpu.launch(f, .{ blocks, 1, 1 }, .{ 32, 1, 1 }, .{counter});
        const t_queued = nowNs();
        try gpu.sync();
        const t1 = nowNs();
        print("launch: {d:>3} blocks: {d:.2} us per launch end to end ({d:.2} us host side)\n", .{
            blocks,
            @as(f64, @floatFromInt(t1 - t0)) / n / 1e3,
            @as(f64, @floatFromInt(t_queued - t0)) / n / 1e3,
        });
    }
    var count: [1]u32 = undefined;
    try gpu.download(u32, &count, counter);
    if (count[0] != 3 * n) return error.LaunchCountMismatch;
}

fn readRate(gpa: Allocator, gpu: *Gpu) !void {
    const mem = try gpu.memInfo();
    // Stay well inside what is free; the buffer must be far larger than the caches.
    var bytes: usize = 4 << 30;
    while (bytes * 3 > mem.free and bytes > (256 << 20)) bytes /= 2;

    const dev = try gpu.alloc(bytes);
    defer gpu.free(dev);
    try gpu.fill32(dev, 0x01020304, bytes / 4);
    try gpu.sync();
    print("read rate, device allocation, {d:.2} GiB:\n", .{gib(bytes)});
    try readRateOf(gpa, gpu, dev, bytes);

    // Page-locked host memory written by the CPU and read in place by the GPU.
    const shared = try gpu.allocShared(bytes);
    defer gpu.freeShared(shared);
    const t0 = nowNs();
    @memset(std.mem.bytesAsSlice(u32, shared), 0x01020304);
    const fill_s = @as(f64, @floatFromInt(nowNs() - t0)) * 1e-9;
    print("read rate, shared host allocation (CPU fill {d:.1} GB/s single thread):\n", .{@as(f64, @floatFromInt(bytes)) / fill_s / 1e9});
    try readRateOf(gpa, gpu, @intFromPtr(shared.ptr), bytes);
}

fn readRateOf(gpa: Allocator, gpu: *Gpu, buf: cuda.DevicePtr, bytes: usize) !void {
    const f = try gpu.function("probe_read");
    const slice: usize = 4 << 20;
    const blocks: u32 = @intCast(bytes / slice);
    const out_host = try gpa.alloc(u64, blocks);
    defer gpa.free(out_host);
    const out = try gpu.alloc(blocks * 8);
    defer gpu.free(out);
    for ([_]u32{ 128, 256, 1024 }) |tpb| {
        var best: f64 = 0;
        for (0..4) |_| {
            const t0 = nowNs();
            try gpu.launch(f, .{ blocks, 1, 1 }, .{ tpb, 1, 1 }, .{ buf, @as(u64, slice / 8), out });
            try gpu.sync();
            const dt = @as(f64, @floatFromInt(nowNs() - t0)) * 1e-9;
            best = @max(best, @as(f64, @floatFromInt(bytes)) / dt / 1e9);
        }
        // The sums prove that every word was really read.
        try gpu.download(u64, out_host, out);
        const want = @as(u64, slice / 8) *% 0x0102030401020304;
        for (out_host) |v| if (v != want) return error.ReadChecksumMismatch;
        print("  {d:>4} threads per block: {d:.1} GB/s\n", .{ tpb, best });
    }
}

// ---------------------------------------------------------------------------
// Block-scaled FP4 MMA layout discovery
// ---------------------------------------------------------------------------

const one_nib: u32 = 0x2; // E2M1 code for 1.0
const ones_word: u32 = 0x22222222;
const one_scale: u32 = 0x38; // E4M3 byte for 1.0
const two_scale: u32 = 0x40; // E4M3 byte for 2.0
const ones_scale_word: u32 = 0x38383838;

const a_positions = 32 * 4 * 8; // lane, register, nibble
const b_positions = 32 * 2 * 8;
const scale_positions = 32 * 4; // lane, byte

/// A batch of independent single-warp MMA tests.
const Batch = struct {
    gpa: Allocator,
    n: usize,
    a: []u32,
    b: []u32,
    sfa: []u32,
    sfb: []u32,
    d: []f32,

    fn init(gpa: Allocator, n: usize) !Batch {
        const self: Batch = .{
            .gpa = gpa,
            .n = n,
            .a = try gpa.alloc(u32, n * 32 * 4),
            .b = try gpa.alloc(u32, n * 32 * 2),
            .sfa = try gpa.alloc(u32, n * 32),
            .sfb = try gpa.alloc(u32, n * 32),
            .d = try gpa.alloc(f32, n * 32 * 4),
        };
        @memset(self.a, 0);
        @memset(self.b, 0);
        @memset(self.sfa, ones_scale_word);
        @memset(self.sfb, ones_scale_word);
        return self;
    }

    fn deinit(self: *Batch) void {
        self.gpa.free(self.a);
        self.gpa.free(self.b);
        self.gpa.free(self.sfa);
        self.gpa.free(self.sfb);
        self.gpa.free(self.d);
    }

    fn aOnes(self: *Batch, t: usize) void {
        @memset(self.a[t * 128 ..][0..128], ones_word);
    }
    fn bOnes(self: *Batch, t: usize) void {
        @memset(self.b[t * 64 ..][0..64], ones_word);
    }
    /// Sets the nibble at A position `pos` (lane*32 + reg*8 + nibble) to `code`.
    fn aSet(self: *Batch, t: usize, pos: usize, code: u32) void {
        self.a[t * 128 + pos / 8] |= code << @intCast((pos % 8) * 4);
    }
    fn bSet(self: *Batch, t: usize, pos: usize, code: u32) void {
        self.b[t * 64 + pos / 8] |= code << @intCast((pos % 8) * 4);
    }
    fn scaleSet(words: []u32, t: usize, pos: usize, byte: u32) void {
        const w = &words[t * 32 + pos / 4];
        const shift: u5 = @intCast((pos % 4) * 8);
        w.* = (w.* & ~(@as(u32, 0xff) << shift)) | (byte << shift);
    }

    fn exec(self: *Batch, gpu: *Gpu, c_init: f32) !void {
        const f = try gpu.function("probe_mma");
        const da = try gpu.allocFrom(u32, self.a);
        defer gpu.free(da);
        const db = try gpu.allocFrom(u32, self.b);
        defer gpu.free(db);
        const dsa = try gpu.allocFrom(u32, self.sfa);
        defer gpu.free(dsa);
        const dsb = try gpu.allocFrom(u32, self.sfb);
        defer gpu.free(dsb);
        const dd = try gpu.alloc(self.d.len * 4);
        defer gpu.free(dd);
        try gpu.launch(f, .{ @intCast(self.n), 1, 1 }, .{ 32, 1, 1 }, .{ da, db, dsa, dsb, c_init, dd });
        try gpu.download(f32, self.d, dd);
    }

    /// Result element (row, col) of test `t`, using the standard m16n8
    /// accumulator fragment: lane L, register i holds row (L>>2) + 8*(i>>1),
    /// column 2*(L&3) + (i&1).
    fn at(self: *const Batch, t: usize, row: usize, col: usize) f32 {
        const lane = (row % 8) * 4 + col / 2;
        const reg = (row / 8) * 2 + col % 2;
        return self.d[(t * 32 + lane) * 4 + reg];
    }
};

/// Layout of the MMA operands as measured on the device.
pub const Layout = struct {
    /// Row of each A nibble position and its K index.
    a_row: [a_positions]u8,
    a_k: [a_positions]u8,
    /// Column of each B nibble position and its K index.
    b_col: [b_positions]u8,
    b_k: [b_positions]u8,
    /// For each (row, k): the A scale byte position (lane*4 + byte) that applies.
    sfa_pos: [16][64]u8,
    /// For each (col, k): the B scale byte position that applies.
    sfb_pos: [8][64]u8,
};

fn mmaLayout(gpa: Allocator, gpu: *Gpu, dump: bool) !void {
    var lay: Layout = undefined;

    // 1. Row of every A nibble: A one-hot, B all ones -> exactly one full row of 1.0.
    {
        var t = try Batch.init(gpa, a_positions);
        defer t.deinit();
        for (0..a_positions) |p| {
            t.aSet(p, p, one_nib);
            t.bOnes(p);
        }
        try t.exec(gpu, 0);
        for (0..a_positions) |p| {
            var found: ?u8 = null;
            for (0..16) |r| {
                var hits: usize = 0;
                for (0..8) |c| {
                    const v = t.at(p, r, c);
                    if (v == 1.0) hits += 1 else if (v != 0.0) return error.UnexpectedMmaValue;
                }
                if (hits == 8) {
                    if (found != null) return error.AmbiguousRow;
                    found = @intCast(r);
                } else if (hits != 0) return error.PartialRow;
            }
            lay.a_row[p] = found orelse return error.NoRow;
        }
    }

    // 2. Column of every B nibble: A all ones, B one-hot -> exactly one full column.
    {
        var t = try Batch.init(gpa, b_positions);
        defer t.deinit();
        for (0..b_positions) |p| {
            t.aOnes(p);
            t.bSet(p, p, one_nib);
        }
        try t.exec(gpu, 0);
        for (0..b_positions) |p| {
            var found: ?u8 = null;
            for (0..8) |c| {
                var hits: usize = 0;
                for (0..16) |r| {
                    if (t.at(p, r, c) == 1.0) hits += 1;
                }
                if (hits == 16) {
                    if (found != null) return error.AmbiguousCol;
                    found = @intCast(c);
                } else if (hits != 0) return error.PartialCol;
            }
            lay.b_col[p] = found orelse return error.NoCol;
        }
    }

    // The 64 B positions of column 0 and the 64 A positions of row 0 serve as
    // K references. K itself is only defined up to a consistent relabeling, so
    // B column 0 defines it: positions in ascending order get K = 0..63.
    var b0: [64]u16 = undefined;
    var a0: [64]u16 = undefined;
    {
        var n: usize = 0;
        for (0..b_positions) |p| if (lay.b_col[p] == 0) {
            if (n == 64) return error.TooManyB0;
            b0[n] = @intCast(p);
            n += 1;
        };
        if (n != 64) return error.TooFewB0;
        n = 0;
        for (0..a_positions) |p| if (lay.a_row[p] == 0) {
            if (n == 64) return error.TooManyA0;
            a0[n] = @intCast(p);
            n += 1;
        };
        if (n != 64) return error.TooFewA0;
    }

    // 3. K of every A nibble: A one-hot against each one-hot B reference.
    {
        var t = try Batch.init(gpa, a_positions * 64);
        defer t.deinit();
        for (0..a_positions) |p| for (0..64) |k| {
            t.aSet(p * 64 + k, p, one_nib);
            t.bSet(p * 64 + k, b0[k], one_nib);
        };
        try t.exec(gpu, 0);
        for (0..a_positions) |p| {
            var found: ?u8 = null;
            for (0..64) |k| {
                if (t.at(p * 64 + k, lay.a_row[p], 0) == 1.0) {
                    if (found != null) return error.AmbiguousAK;
                    found = @intCast(k);
                }
            }
            lay.a_k[p] = found orelse return error.NoAK;
        }
    }

    // 4. K of every B nibble: B one-hot against each one-hot A reference of row 0.
    {
        var t = try Batch.init(gpa, b_positions * 64);
        defer t.deinit();
        for (0..b_positions) |p| for (0..64) |i| {
            t.bSet(p * 64 + i, p, one_nib);
            t.aSet(p * 64 + i, a0[i], one_nib);
        };
        try t.exec(gpu, 0);
        for (0..b_positions) |p| {
            var found: ?u8 = null;
            for (0..64) |i| {
                if (t.at(p * 64 + i, 0, lay.b_col[p]) == 1.0) {
                    if (found != null) return error.AmbiguousBK;
                    found = lay.a_k[a0[i]];
                }
            }
            lay.b_k[p] = found orelse return error.NoBK;
        }
    }

    // 5. Scale bytes. Doubling one scale byte doubles exactly the products it covers.
    for (&lay.sfa_pos) |*r| @memset(r, 0xff);
    for (&lay.sfb_pos) |*r| @memset(r, 0xff);
    var sfa_users: [scale_positions]u16 = @splat(0);
    var sfb_users: [scale_positions]u16 = @splat(0);
    {
        var t = try Batch.init(gpa, scale_positions * 64);
        defer t.deinit();
        for (0..scale_positions) |s| for (0..64) |k| {
            const i = s * 64 + k;
            t.aOnes(i);
            t.bSet(i, b0[k], one_nib);
            Batch.scaleSet(t.sfa, i, s, two_scale);
        };
        try t.exec(gpu, 0);
        for (0..scale_positions) |s| for (0..64) |k| for (0..16) |r| {
            const v = t.at(s * 64 + k, r, 0);
            if (v == 2.0) {
                const slot = &lay.sfa_pos[r][k];
                if (slot.* != 0xff and slot.* != s) return error.AmbiguousScaleA;
                slot.* = @intCast(s);
                sfa_users[s] += 1;
            } else if (v != 1.0) return error.UnexpectedScaleValue;
        };
    }
    {
        var t = try Batch.init(gpa, scale_positions * 64);
        defer t.deinit();
        // One A reference in row 0 per K.
        var a_ref: [64]u16 = undefined;
        for (a0) |p| a_ref[lay.a_k[p]] = p;
        for (0..scale_positions) |s| for (0..64) |k| {
            const i = s * 64 + k;
            t.bOnes(i);
            t.aSet(i, a_ref[k], one_nib);
            Batch.scaleSet(t.sfb, i, s, two_scale);
        };
        try t.exec(gpu, 0);
        for (0..scale_positions) |s| for (0..64) |k| for (0..8) |c| {
            const v = t.at(s * 64 + k, 0, c);
            if (v == 2.0) {
                const slot = &lay.sfb_pos[c][k];
                if (slot.* != 0xff and slot.* != s) return error.AmbiguousScaleB;
                slot.* = @intCast(s);
                sfb_users[s] += 1;
            } else if (v != 1.0) return error.UnexpectedScaleValue;
        };
    }

    print("mma: measured operand layout of m16n8k64 mxf4nvf4\n", .{});
    if (dump) dumpLayout(&lay, &sfa_users, &sfb_users);
    try valueTables(gpa, gpu, &lay, a0, dump);
    try checkFormula(&lay);
}

fn dumpLayout(lay: *const Layout, sfa_users: []const u16, sfb_users: []const u16) void {
    print("  B: lane reg nibble -> col k   (lanes 0..4)\n", .{});
    for (0..5 * 16) |p| {
        print("    {d:>2} {d} {d} -> {d} {d:>2}\n", .{ p / 16, (p / 8) % 2, p % 8, lay.b_col[p], lay.b_k[p] });
    }
    print("  A: lane reg nibble -> row k   (lanes 0..4)\n", .{});
    for (0..5 * 32) |p| {
        print("    {d:>2} {d} {d} -> {d:>2} {d:>2}\n", .{ p / 32, (p / 8) % 4, p % 8, lay.a_row[p], lay.a_k[p] });
    }
    print("  scale A: row -> lane.byte for k = 0..63\n", .{});
    for (lay.sfa_pos, 0..) |r, row| {
        print("    row {d:>2}:", .{row});
        for (r) |s| print(" {d}.{d}", .{ s / 4, s % 4 });
        print("\n", .{});
    }
    print("  scale B: col -> lane.byte for k = 0..63\n", .{});
    for (lay.sfb_pos, 0..) |r, col| {
        print("    col {d}:", .{col});
        for (r) |s| print(" {d}.{d}", .{ s / 4, s % 4 });
        print("\n", .{});
    }
    var unused_a: usize = 0;
    var unused_b: usize = 0;
    for (sfa_users) |u| if (u == 0) {
        unused_a += 1;
    };
    for (sfb_users) |u| if (u == 0) {
        unused_b += 1;
    };
    print("  scale bytes without effect: A {d}/128, B {d}/128\n", .{ unused_a, unused_b });
}

/// Decodes all E2M1 codes and all scale bytes through the hardware.
fn valueTables(gpa: Allocator, gpu: *Gpu, lay: *const Layout, a0: [64]u16, dump: bool) !void {
    // Pair: A reference with K = 0 in row 0, B position with col 0 and K = 0.
    var a_ref: usize = 0;
    for (a0) |p| if (lay.a_k[p] == 0) {
        a_ref = p;
    };
    var b_ref: usize = 0;
    for (0..b_positions) |p| if (lay.b_col[p] == 0 and lay.b_k[p] == 0) {
        b_ref = p;
    };
    const sa = lay.sfa_pos[0][0];
    const sb = lay.sfb_pos[0][0];

    var t = try Batch.init(gpa, 16 + 16 + 256 + 256 + 1);
    defer t.deinit();
    for (0..16) |c| { // A code against 1.0
        t.aSet(c, a_ref, @intCast(c));
        t.bSet(c, b_ref, one_nib);
    }
    for (0..16) |c| { // B code against 1.0
        t.aSet(16 + c, a_ref, one_nib);
        t.bSet(16 + c, b_ref, @intCast(c));
    }
    for (0..256) |v| { // A scale byte
        t.aSet(32 + v, a_ref, one_nib);
        t.bSet(32 + v, b_ref, one_nib);
        Batch.scaleSet(t.sfa, 32 + v, sa, @intCast(v));
    }
    for (0..256) |v| { // B scale byte
        t.aSet(288 + v, a_ref, one_nib);
        t.bSet(288 + v, b_ref, one_nib);
        Batch.scaleSet(t.sfb, 288 + v, sb, @intCast(v));
    }
    // Accumulate check: full ones with c_init handled in a second run below.
    t.aOnes(544);
    t.bOnes(544);
    try t.exec(gpu, 0);

    const e2m1 = [8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    for (0..16) |c| {
        const want = if (c >= 8) -e2m1[c - 8] else e2m1[c];
        if (t.at(c, 0, 0) != want or t.at(16 + c, 0, 0) != want) {
            print("  E2M1 code {d}: A gives {d}, B gives {d}, expected {d}\n", .{ c, t.at(c, 0, 0), t.at(16 + c, 0, 0), want });
            return error.E2m1Mismatch;
        }
    }
    print("  E2M1 codes: sign in bit 3, magnitudes 0 0.5 1 1.5 2 3 4 6 (confirmed for A and B)\n", .{});

    var scale_mismatch: usize = 0;
    for (0..256) |v| {
        const got_a = t.at(32 + v, 0, 0);
        const got_b = t.at(288 + v, 0, 0);
        const want = ue4m3(@intCast(v));
        const ok = (got_a == want or (std.math.isNan(got_a) and std.math.isNan(want))) and
            (got_b == want or (std.math.isNan(got_b) and std.math.isNan(want)));
        if (!ok) {
            scale_mismatch += 1;
            if (dump) print("    scale byte 0x{x:0>2}: A {d} B {d} model {d}\n", .{ v, got_a, got_b, want });
        }
    }
    print("  scale bytes: {d}/256 differ from the E4M3 model (bit 7 ignored)\n", .{scale_mismatch});
    if (t.at(544, 0, 0) != 64.0) return error.FullDotMismatch;

    // Accumulator input.
    var acc = try Batch.init(gpa, 1);
    defer acc.deinit();
    acc.aOnes(0);
    acc.bOnes(0);
    try acc.exec(gpu, 0.25);
    if (acc.at(0, 5, 3) != 64.25) return error.AccumulateMismatch;
    print("  accumulate: D = C + A*B confirmed\n", .{});
}

/// E4M3 magnitude of a scale byte; the sign bit is not part of the unsigned format.
pub fn ue4m3(byte: u8) f32 {
    const e: i32 = (byte >> 3) & 0xf;
    const m: f32 = @floatFromInt(byte & 7);
    if (e == 0) return m / 8.0 * std.math.pow(f32, 2.0, -6.0);
    return (1.0 + m / 8.0) * std.math.pow(f32, 2.0, @floatFromInt(e - 7));
}

// Closed-form layout that the kernels use; verified here against the measurement.
pub fn aRow(lane: usize, reg: usize) usize {
    return (lane >> 2) + 8 * (reg & 1);
}
pub fn aK(lane: usize, reg: usize, nibble: usize) usize {
    return (lane & 3) * 8 + (reg >> 1) * 32 + nibble;
}
pub fn bCol(lane: usize) usize {
    return lane >> 2;
}
pub fn bK(lane: usize, reg: usize, nibble: usize) usize {
    return (lane & 3) * 8 + reg * 32 + nibble;
}

/// Lane whose scale word applies to A row `row`; lanes with (lane & 3) >= 2 are ignored.
pub fn sfaLane(row: usize) usize {
    return (row % 8) * 4 + row / 8;
}
/// Lane whose scale word applies to B column `col`; the other three lanes of the group are ignored.
pub fn sfbLane(col: usize) usize {
    return col * 4;
}

fn checkFormula(lay: *const Layout) !void {
    var bad: usize = 0;
    for (0..a_positions) |p| {
        const lane = p / 32;
        const reg = (p / 8) % 4;
        const nib = p % 8;
        if (lay.a_row[p] != aRow(lane, reg)) bad += 1;
        // K is measured relative to B column 0 in ascending position order,
        // so compare A against B through the same formula.
        _ = nib;
    }
    // K consistency: A and B positions with equal formula K must have equal measured K.
    var k_of: [64]i16 = @splat(-1);
    for (0..b_positions) |p| {
        const k = bK(p / 16, (p / 8) % 2, p % 8);
        if (lay.b_col[p] != bCol(p / 16)) bad += 1;
        if (k_of[k] == -1) k_of[k] = lay.b_k[p] else if (k_of[k] != lay.b_k[p]) bad += 1;
    }
    for (0..a_positions) |p| {
        const k = aK(p / 32, (p / 8) % 4, p % 8);
        if (k_of[k] != lay.a_k[p]) bad += 1;
    }
    // Scale bytes: byte j of a lane's scale word covers K = 16j .. 16j+15.
    for (0..64) |k| {
        const measured_k: usize = @intCast(k_of[k]);
        for (0..16) |row| {
            if (lay.sfa_pos[row][measured_k] != sfaLane(row) * 4 + k / 16) bad += 1;
        }
        for (0..8) |col| {
            if (lay.sfb_pos[col][measured_k] != sfbLane(col) * 4 + k / 16) bad += 1;
        }
    }
    if (bad != 0) {
        print("  closed-form layout: {d} mismatches against the measurement (run 'probe mma dump')\n", .{bad});
        return error.LayoutFormulaMismatch;
    }
    print("  closed-form layout matches the measurement\n", .{});
}
