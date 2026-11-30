//! Safetensors reader. Tensor data is read with O_DIRECT straight into
//! page-locked memory that the GPU addresses in place (unified memory), so a
//! weight is touched exactly once between the SSD and the kernels.
const std = @import("std");
const cuda = @import("cuda.zig");
const Allocator = std.mem.Allocator;

pub const page = 4096;

pub const Dtype = enum {
    F32,
    BF16,
    F16,
    U8,
    I8,
    F8_E4M3,
    I32,
    I64,
    other,

    pub fn size(d: Dtype) usize {
        return switch (d) {
            .F32, .I32 => 4,
            .BF16, .F16 => 2,
            .U8, .I8, .F8_E4M3 => 1,
            .I64 => 8,
            .other => 0,
        };
    }
};

pub const Info = struct {
    dtype: Dtype,
    rank: u8,
    shape: [8]u64,
    /// Absolute byte range in the file.
    begin: u64,
    end: u64,

    pub fn bytes(i: Info) u64 {
        return i.end - i.begin;
    }
    pub fn elements(i: Info) u64 {
        var n: u64 = 1;
        for (i.shape[0..i.rank]) |d| n *= d;
        return n;
    }
};

/// A contiguous piece of the file held in shared (CPU and GPU addressable) memory.
pub const Region = struct {
    mem: []align(page) u8,
    /// File offset of mem[0]; always a multiple of the page size.
    file_base: u64,

    pub fn slice(r: Region, info: Info) []u8 {
        return r.mem[info.begin - r.file_base .. info.end - r.file_base];
    }
    /// Address of the tensor as seen by kernels.
    pub fn devicePtr(r: Region, info: Info) cuda.DevicePtr {
        return @intFromPtr(r.mem.ptr) + (info.begin - r.file_base);
    }
    pub fn contains(r: Region, info: Info) bool {
        return info.begin >= r.file_base and info.end <= r.file_base + r.mem.len;
    }
};

pub const File = struct {
    fd: std.c.fd_t,
    size: u64,
    tensors: std.StringArrayHashMapUnmanaged(Info),
    arena: std.heap.ArenaAllocator,

    pub fn open(gpa: Allocator, path: [:0]const u8) !File {
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY, .DIRECT = true, .CLOEXEC = true });
        if (fd < 0) return error.OpenFailed;
        errdefer _ = std.c.close(fd);

        var self: File = .{ .fd = fd, .size = 0, .tensors = .empty, .arena = .init(gpa) };
        errdefer self.arena.deinit();
        const arena = self.arena.allocator();

        // The 8-byte length and the JSON header sit at the start; read them
        // through an aligned buffer because the descriptor is O_DIRECT.
        var first: [page]u8 align(page) = undefined;
        if (try preadFull(fd, &first, 0) < 8) return error.Truncated;
        const header_len = std.mem.readInt(u64, first[0..8], .little);
        if (header_len > 256 << 20) return error.HeaderTooLarge;
        const data_start = 8 + header_len;
        const raw_len = std.mem.alignForward(usize, data_start, page);
        const raw = try gpa.alignedAlloc(u8, .fromByteUnits(page), raw_len);
        defer gpa.free(raw);
        if (try preadFull(fd, raw, 0) < data_start) return error.Truncated;

        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw[8..data_start], .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadHeader;
        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            const v = entry.value_ptr.*;
            if (v != .object) return error.BadHeader;
            const dtype_v = v.object.get("dtype") orelse return error.BadHeader;
            const shape_v = v.object.get("shape") orelse return error.BadHeader;
            const offs_v = v.object.get("data_offsets") orelse return error.BadHeader;
            if (dtype_v != .string or shape_v != .array or offs_v != .array) return error.BadHeader;
            if (shape_v.array.items.len > 8 or offs_v.array.items.len != 2) return error.BadHeader;
            var info: Info = .{
                .dtype = std.meta.stringToEnum(Dtype, dtype_v.string) orelse .other,
                .rank = @intCast(shape_v.array.items.len),
                .shape = @splat(1),
                .begin = data_start + try asU64(offs_v.array.items[0]),
                .end = data_start + try asU64(offs_v.array.items[1]),
            };
            for (shape_v.array.items, 0..) |d, i| info.shape[i] = try asU64(d);
            if (info.end < info.begin) return error.BadHeader;
            if (info.dtype != .other and info.elements() * info.dtype.size() != info.bytes()) return error.BadHeader;
            self.size = @max(self.size, info.end);
            try self.tensors.put(arena, try arena.dupe(u8, name), info);
        }
        return self;
    }

    pub fn close(self: *File) void {
        _ = std.c.close(self.fd);
        self.arena.deinit();
    }

    pub fn get(self: *const File, name: []const u8) ?Info {
        return self.tensors.get(name);
    }

    pub fn require(self: *const File, name: []const u8) !Info {
        return self.tensors.get(name) orelse {
            std.log.err("tensor '{s}' is missing from the checkpoint", .{name});
            return error.MissingTensor;
        };
    }

    /// Reads the byte range [begin, end) of the file into shared memory using
    /// `threads` parallel readers.
    pub fn loadRange(self: *const File, gpu: *const cuda.Gpu, begin: u64, end: u64, threads: usize) !Region {
        return loadFileRange(self.fd, gpu, begin, end, threads);
    }

    /// Loads exactly one tensor.
    pub fn loadTensor(self: *const File, gpu: *const cuda.Gpu, name: []const u8) !struct { region: Region, info: Info } {
        const info = try self.require(name);
        const region = try self.loadRange(gpu, info.begin, info.end, 8);
        return .{ .region = region, .info = info };
    }
};

/// Reads the byte range [begin, end) of an O_DIRECT descriptor into shared
/// memory using `threads` parallel readers.
pub fn loadFileRange(fd: std.c.fd_t, gpu: *const cuda.Gpu, begin: u64, end: u64, threads: usize) !Region {
    const base = std.mem.alignBackward(u64, begin, page);
    const len = std.mem.alignForward(u64, end - base, page);
    const mem = try gpu.allocShared(len);
    errdefer gpu.freeShared(mem);

    var job: ReadJob = .{ .fd = fd, .mem = mem, .file_base = base, .wanted = end - base };
    const n = @max(1, @min(threads, 64));
    var pool: [64]std.Thread = undefined;
    var spawned: usize = 0;
    while (spawned + 1 < n) : (spawned += 1) {
        pool[spawned] = std.Thread.spawn(.{}, ReadJob.run, .{&job}) catch break;
    }
    job.run();
    for (pool[0..spawned]) |t| t.join();
    if (job.failed.load(.acquire)) return error.ReadFailed;
    return .{ .mem = mem, .file_base = base };
}

const ReadJob = struct {
    const chunk = 32 << 20;

    fd: std.c.fd_t,
    mem: []align(page) u8,
    file_base: u64,
    /// Number of bytes that must be present; the tail up to mem.len is padding.
    wanted: u64,
    next: std.atomic.Value(u64) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),

    fn run(job: *ReadJob) void {
        while (!job.failed.load(.acquire)) {
            const off = job.next.fetchAdd(chunk, .monotonic);
            if (off >= job.mem.len) return;
            const n = @min(chunk, job.mem.len - off);
            const got = preadFull(job.fd, job.mem[off..][0..n], job.file_base + off) catch {
                job.failed.store(true, .release);
                return;
            };
            // A short read is only legal in the padding after the last tensor.
            if (off + got < @min(off + n, job.wanted)) {
                job.failed.store(true, .release);
                return;
            }
        }
    }
};

/// Reads until `buf` is full or the file ends; returns the number of bytes read.
pub fn preadFull(fd: std.c.fd_t, buf: []u8, offset: u64) !usize {
    var done: usize = 0;
    while (done < buf.len) {
        const r = std.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(offset + done));
        if (r < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.ReadFailed;
        }
        if (r == 0) break;
        done += @intCast(r);
    }
    return done;
}

fn asU64(v: std.json.Value) !u64 {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else error.BadHeader,
        else => error.BadHeader,
    };
}
