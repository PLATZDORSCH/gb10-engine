//! GGUF (version 3) reader: metadata, tensor table, and the tensor data via
//! the parallel O_DIRECT reader of safetensors.zig.
//!
//! Layout: magic "GGUF", version u32, tensor count u64, metadata count u64,
//! the metadata entries (key string, value type u32, value), the tensor infos
//! (name, rank u32, dims u64[rank] innermost first, type u32, offset u64
//! relative to the data section), then the data section at the next multiple
//! of `general.alignment` (default 32).
const std = @import("std");
const cuda = @import("cuda.zig");
const safetensors = @import("safetensors.zig");
const Allocator = std.mem.Allocator;

/// ggml tensor types used by the supported models.
pub const Type = enum(u32) {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    BF16 = 30,
    /// Prism group-128 ternary: half d, 32 bytes of 2-bit codes; w = (code - 1) * d.
    PQ2_0 = 142,
    _,

    /// Elements per block and bytes per block.
    pub fn block(t: Type) ?struct { elems: u64, bytes: u64 } {
        return switch (t) {
            .F32 => .{ .elems = 1, .bytes = 4 },
            .F16, .BF16 => .{ .elems = 1, .bytes = 2 },
            .Q8_0 => .{ .elems = 32, .bytes = 34 },
            .PQ2_0 => .{ .elems = 128, .bytes = 34 },
            _ => null,
        };
    }
};

pub const Tensor = struct {
    type: Type,
    rank: u8,
    /// ne[0] is the innermost (contiguous) dimension.
    ne: [4]u64,
    /// Absolute byte range in the file.
    begin: u64,
    end: u64,

    pub fn bytes(t: Tensor) u64 {
        return t.end - t.begin;
    }
    pub fn elements(t: Tensor) u64 {
        var n: u64 = 1;
        for (t.ne[0..t.rank]) |d| n *= d;
        return n;
    }
};

pub const Value = union(enum) {
    uint: u64,
    int: i64,
    float: f64,
    boolean: bool,
    string: []const u8,
    /// Arrays keep their raw elements; see the accessors on File.
    array: Array,

    pub const Array = struct {
        elem: ValueType,
        len: u64,
        /// Raw little-endian data of numeric arrays (empty for strings).
        raw: []const u8,
        /// Elements of string arrays.
        strings: []const []const u8,
    };
};

const ValueType = enum(u32) { u8 = 0, i8 = 1, u16 = 2, i16 = 3, u32 = 4, i32 = 5, f32 = 6, bool = 7, string = 8, array = 9, u64 = 10, i64 = 11, f64 = 12, _ };

pub const File = struct {
    fd: std.c.fd_t,
    arena: std.heap.ArenaAllocator,
    metadata: std.StringArrayHashMapUnmanaged(Value),
    tensors: std.StringArrayHashMapUnmanaged(Tensor),
    /// File offset of the data section.
    data_start: u64,
    size: u64,

    pub fn open(gpa: Allocator, path: [:0]const u8) !File {
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY, .DIRECT = true, .CLOEXEC = true });
        if (fd < 0) return error.OpenFailed;
        errdefer _ = std.c.close(fd);
        var self: File = .{ .fd = fd, .arena = .init(gpa), .metadata = .empty, .tensors = .empty, .data_start = 0, .size = 0 };
        errdefer self.arena.deinit();
        const arena = self.arena.allocator();

        var r: Reader = .{ .fd = fd, .gpa = gpa };
        defer r.deinit();
        if (!std.mem.eql(u8, try r.bytes(4), "GGUF")) return error.NotGguf;
        const version = try r.int(u32);
        if (version != 3) return error.UnsupportedGgufVersion;
        const n_tensors = try r.int(u64);
        const n_kv = try r.int(u64);
        for (0..n_kv) |_| {
            const key = try arena.dupe(u8, try r.string());
            const vt: ValueType = @enumFromInt(try r.int(u32));
            try self.metadata.put(arena, key, try readValue(&r, arena, vt));
        }
        const alignment: u64 = if (self.metadata.get("general.alignment")) |v| (if (v == .uint) v.uint else 32) else 32;
        const Pending = struct { name: []const u8, t: Tensor, off: u64 };
        const pending = try gpa.alloc(Pending, n_tensors);
        defer gpa.free(pending);
        for (pending) |*p| {
            p.name = try arena.dupe(u8, try r.string());
            const rank = try r.int(u32);
            if (rank == 0 or rank > 4) return error.BadTensorRank;
            p.t = .{ .type = undefined, .rank = @intCast(rank), .ne = @splat(1), .begin = 0, .end = 0 };
            for (0..rank) |i| p.t.ne[i] = try r.int(u64);
            p.t.type = @enumFromInt(try r.int(u32));
            p.off = try r.int(u64);
        }
        self.data_start = std.mem.alignForward(u64, r.pos, alignment);
        for (pending) |p| {
            var t = p.t;
            const blk = t.type.block() orelse {
                std.log.err("gguf: tensor '{s}' has unsupported type {d}", .{ p.name, @intFromEnum(t.type) });
                return error.UnsupportedTensorType;
            };
            if (t.ne[0] % blk.elems != 0) return error.BadTensorShape;
            t.begin = self.data_start + p.off;
            t.end = t.begin + t.elements() / blk.elems * blk.bytes;
            self.size = @max(self.size, t.end);
            try self.tensors.put(arena, p.name, t);
        }
        return self;
    }

    pub fn close(self: *File) void {
        _ = std.c.close(self.fd);
        self.arena.deinit();
    }

    pub fn tensor(self: *const File, name: []const u8) !Tensor {
        return self.tensors.get(name) orelse {
            std.log.err("gguf: tensor '{s}' is missing", .{name});
            return error.MissingTensor;
        };
    }

    pub fn value(self: *const File, key: []const u8) !Value {
        return self.metadata.get(key) orelse {
            std.log.err("gguf: metadata '{s}' is missing", .{key});
            return error.MissingMetadata;
        };
    }

    pub fn uint(self: *const File, key: []const u8) !u64 {
        const v = try self.value(key);
        return switch (v) {
            .uint => |u| u,
            .int => |i| if (i >= 0) @intCast(i) else error.BadMetadata,
            else => error.BadMetadata,
        };
    }

    pub fn float(self: *const File, key: []const u8) !f64 {
        const v = try self.value(key);
        return if (v == .float) v.float else error.BadMetadata;
    }

    pub fn string(self: *const File, key: []const u8) ![]const u8 {
        const v = try self.value(key);
        return if (v == .string) v.string else error.BadMetadata;
    }

    pub fn boolean(self: *const File, key: []const u8) !bool {
        const v = try self.value(key);
        return if (v == .boolean) v.boolean else error.BadMetadata;
    }

    /// Elements of an i32 / u32 array.
    pub fn intArray(self: *const File, gpa: Allocator, key: []const u8) ![]i64 {
        const v = try self.value(key);
        if (v != .array) return error.BadMetadata;
        const a = v.array;
        const out = try gpa.alloc(i64, a.len);
        errdefer gpa.free(out);
        for (out, 0..) |*o, i| o.* = switch (a.elem) {
            .i32 => std.mem.readInt(i32, a.raw[i * 4 ..][0..4], .little),
            .u32 => std.mem.readInt(u32, a.raw[i * 4 ..][0..4], .little),
            else => return error.BadMetadata,
        };
        return out;
    }

    pub fn stringArray(self: *const File, key: []const u8) ![]const []const u8 {
        const v = try self.value(key);
        if (v != .array or v.array.elem != .string) return error.BadMetadata;
        return v.array.strings;
    }

    /// Reads the byte range [begin, end) into shared memory.
    pub fn loadRange(self: *const File, gpu: *const cuda.Gpu, begin: u64, end: u64, threads: usize) !safetensors.Region {
        return safetensors.loadFileRange(self.fd, gpu, begin, end, threads);
    }
};

fn readValue(r: *Reader, arena: Allocator, vt: ValueType) !Value {
    return switch (vt) {
        .u8 => .{ .uint = try r.int(u8) },
        .u16 => .{ .uint = try r.int(u16) },
        .u32 => .{ .uint = try r.int(u32) },
        .u64 => .{ .uint = try r.int(u64) },
        .i8 => .{ .int = try r.int(i8) },
        .i16 => .{ .int = try r.int(i16) },
        .i32 => .{ .int = try r.int(i32) },
        .i64 => .{ .int = try r.int(i64) },
        .f32 => .{ .float = @as(f32, @bitCast(try r.int(u32))) },
        .f64 => .{ .float = @as(f64, @bitCast(try r.int(u64))) },
        .bool => .{ .boolean = try r.int(u8) != 0 },
        .string => .{ .string = try arena.dupe(u8, try r.string()) },
        .array => blk: {
            const elem: ValueType = @enumFromInt(try r.int(u32));
            const len = try r.int(u64);
            var a: Value.Array = .{ .elem = elem, .len = len, .raw = &.{}, .strings = &.{} };
            if (elem == .string) {
                const strs = try arena.alloc([]const u8, len);
                for (strs) |*s| s.* = try arena.dupe(u8, try r.string());
                a.strings = strs;
            } else {
                const size: u64 = switch (elem) {
                    .u8, .i8, .bool => 1,
                    .u16, .i16 => 2,
                    .u32, .i32, .f32 => 4,
                    .u64, .i64, .f64 => 8,
                    else => return error.BadMetadata,
                };
                a.raw = try arena.dupe(u8, try r.bytes(len * size));
            }
            break :blk .{ .array = a };
        },
        _ => error.BadMetadata,
    };
}

/// Sequential reader over the O_DIRECT descriptor through an aligned window.
const Reader = struct {
    const window = 8 << 20;

    fd: std.c.fd_t,
    gpa: Allocator,
    buf: []align(safetensors.page) u8 = &.{},
    /// File offset of buf[0] and number of valid bytes in buf.
    buf_base: u64 = 0,
    buf_len: usize = 0,
    /// File offset of the next byte.
    pos: u64 = 0,

    fn deinit(r: *Reader) void {
        if (r.buf.len > 0) r.gpa.free(r.buf);
    }

    /// The next `n` bytes; valid until the next call.
    fn bytes(r: *Reader, n: u64) ![]const u8 {
        if (r.pos < r.buf_base or r.pos + n > r.buf_base + r.buf_len) try r.fill(n);
        const off: usize = @intCast(r.pos - r.buf_base);
        r.pos += n;
        return r.buf[off..][0..@intCast(n)];
    }

    fn fill(r: *Reader, n: u64) !void {
        const base = std.mem.alignBackward(u64, r.pos, safetensors.page);
        const need = std.mem.alignForward(u64, r.pos + n - base, safetensors.page);
        const size: usize = @intCast(@max(window, need));
        if (r.buf.len < size) {
            if (r.buf.len > 0) r.gpa.free(r.buf);
            r.buf = &.{};
            r.buf = try r.gpa.alignedAlloc(u8, .fromByteUnits(safetensors.page), size);
        }
        r.buf_len = try safetensors.preadFull(r.fd, r.buf[0..size], base);
        r.buf_base = base;
        if (r.pos + n > base + r.buf_len) return error.Truncated;
    }

    fn int(r: *Reader, comptime T: type) !T {
        return std.mem.readInt(T, (try r.bytes(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    fn string(r: *Reader) ![]const u8 {
        const n = try r.int(u64);
        if (n > 1 << 30) return error.BadMetadata;
        return r.bytes(n);
    }
};

/// `path` itself when it names a .gguf file, else the first non-mmproj
/// .gguf file in the directory `path`, else null.
pub fn findInDir(buf: []u8, path: []const u8) !?[:0]const u8 {
    if (std.mem.endsWith(u8, path, ".gguf")) return try std.fmt.bufPrintSentinel(buf, "{s}", .{path}, 0);
    const dir_z = try std.fmt.bufPrintSentinel(buf, "{s}", .{path}, 0);
    const dir = std.c.opendir(dir_z.ptr) orelse return null;
    defer _ = std.c.closedir(dir);
    var best: ?[]const u8 = null;
    var name_buf: [512]u8 = undefined;
    while (std.c.readdir(dir)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (!std.mem.endsWith(u8, name, ".gguf") or std.mem.indexOf(u8, name, "mmproj") != null) continue;
        // Prefer the file with the MTP head.
        if (best == null or std.mem.indexOf(u8, name, "MTP") != null) {
            @memcpy(name_buf[0..name.len], name);
            best = name_buf[0..name.len];
        }
    }
    const b = best orelse return null;
    return try std.fmt.bufPrintSentinel(buf, "{s}/{s}", .{ path, b }, 0);
}

/// Tensors of a GGUF file copied into device memory, each at a 256-byte
/// aligned address.
pub const DeviceTensors = struct {
    gpu: *const cuda.Gpu,
    arena: std.heap.ArenaAllocator,
    device: cuda.DevicePtr,
    total: u64,
    map: std.StringArrayHashMapUnmanaged(Entry),
    /// Separate allocations of repacked tensors (list in the arena).
    owned: std.ArrayList(cuda.DevicePtr) = .empty,

    /// `ptr` holds the tensor as stored, or for a repacked PQ2_0 / Q8_0 tensor
    /// its codes, with the fp16 block scales at `scales`.
    pub const Entry = struct { ptr: cuda.DevicePtr, scales: cuda.DevicePtr = 0, t: Tensor };

    /// Kernels that split quantized blocks into codes and scales (grid: rows;
    /// args: src, codes, scales, k), see kernels/bonsai.cu.
    pub const Repack = struct { pq2: cuda.Function, q8: cuda.Function };

    /// Loads every tensor for which `want(ctx, name)` holds, reading the file
    /// in pieces of about 1 GiB.
    pub fn load(gpa: Allocator, gpu: *const cuda.Gpu, file: *const File, ctx: anytype, comptime want: fn (@TypeOf(ctx), []const u8) bool, threads: usize) !DeviceTensors {
        return loadRepacked(gpa, gpu, file, ctx, want, threads, null);
    }

    /// Like `load`; with `repack`, PQ2_0 and Q8_0 tensors are stored as codes
    /// and scales (repacked straight from the file buffer).
    pub fn loadRepacked(gpa: Allocator, gpu: *const cuda.Gpu, file: *const File, ctx: anytype, comptime want: fn (@TypeOf(ctx), []const u8) bool, threads: usize, repack: ?Repack) !DeviceTensors {
        var self: DeviceTensors = .{ .gpu = gpu, .arena = .init(gpa), .device = 0, .total = 0, .map = .empty };
        errdefer self.deinit();
        const arena = self.arena.allocator();
        // Wanted tensors in file order.
        const Item = struct { name: []const u8, t: Tensor };
        var items: std.ArrayList(Item) = .empty;
        defer items.deinit(gpa);
        var it = file.tensors.iterator();
        while (it.next()) |e| {
            if (!want(ctx, e.key_ptr.*)) continue;
            try items.append(gpa, .{ .name = e.key_ptr.*, .t = e.value_ptr.* });
            if (repack == null or !isRepacked(e.value_ptr.type)) self.total += std.mem.alignForward(u64, e.value_ptr.bytes(), 256);
        }
        std.mem.sort(Item, items.items, {}, struct {
            fn lt(_: void, a: Item, b: Item) bool {
                return a.t.begin < b.t.begin;
            }
        }.lt);
        self.device = try gpu.alloc(@max(self.total, 256));
        const piece: u64 = 1 << 30;
        var off: u64 = 0;
        var i: usize = 0;
        while (i < items.items.len) {
            var j = i + 1;
            while (j < items.items.len and items.items[j].t.end - items.items[i].t.begin <= piece) j += 1;
            const region = try file.loadRange(gpu, items.items[i].t.begin, items.items[j - 1].t.end, threads);
            defer gpu.freeShared(region.mem);
            for (items.items[i..j]) |item| {
                const src = region.mem[item.t.begin - region.file_base .. item.t.end - region.file_base];
                if (repack) |rp| if (isRepacked(item.t.type)) {
                    const k = item.t.ne[0];
                    const rows: u32 = @intCast(item.t.elements() / k);
                    const group: u64 = if (item.t.type == .PQ2_0) 128 else 32;
                    const code_bytes = if (item.t.type == .PQ2_0) item.t.elements() / 4 else item.t.elements();
                    const codes = try gpu.alloc(code_bytes);
                    try self.owned.append(arena, codes);
                    const scales = try gpu.alloc(item.t.elements() / group * 2);
                    try self.owned.append(arena, scales);
                    const f = if (item.t.type == .PQ2_0) rp.pq2 else rp.q8;
                    try gpu.launch(f, .{ rows, 1, 1 }, .{ 64, 1, 1 }, .{ @as(cuda.DevicePtr, @intFromPtr(src.ptr)), codes, scales, @as(u32, @intCast(k)) });
                    try self.map.put(arena, item.name, .{ .ptr = codes, .scales = scales, .t = item.t });
                    continue;
                };
                const dst = self.device + off;
                try gpu.upload(u8, dst, src);
                try self.map.put(arena, item.name, .{ .ptr = dst, .t = item.t });
                off += std.mem.alignForward(u64, item.t.bytes(), 256);
            }
            // The repack kernels read the file buffer before it is freed.
            if (repack != null) try gpu.sync();
            i = j;
        }
        return self;
    }

    fn isRepacked(t: Type) bool {
        return t == .PQ2_0 or t == .Q8_0;
    }

    pub fn deinit(self: *DeviceTensors) void {
        if (self.device != 0) self.gpu.free(self.device);
        for (self.owned.items) |p| self.gpu.free(p);
        self.arena.deinit();
    }

    pub fn get(self: *const DeviceTensors, name: []const u8) !Entry {
        return self.map.get(name) orelse {
            std.log.err("gguf: tensor '{s}' is missing", .{name});
            return error.MissingTensor;
        };
    }

    pub fn getFmt(self: *const DeviceTensors, comptime fmt: []const u8, args: anytype) !Entry {
        var buf: [256]u8 = undefined;
        return self.get(try std.fmt.bufPrint(&buf, fmt, args));
    }
};

/// Wrapping sum of the little-endian u32 words of `bytes` (zero padded), as
/// computed by tools/gguf_sums.py.
pub fn checksum(bytes: []const u8) u64 {
    var sum: u64 = 0;
    var i: usize = 0;
    while (i + 4 <= bytes.len) : (i += 4) sum +%= std.mem.readInt(u32, bytes[i..][0..4], .little);
    if (i < bytes.len) {
        var last: [4]u8 = @splat(0);
        @memcpy(last[0 .. bytes.len - i], bytes[i..]);
        sum +%= std.mem.readInt(u32, &last, .little);
    }
    return sum;
}
