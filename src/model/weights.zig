//! A set of checkpoint tensors held in GPU-addressable memory.
const std = @import("std");
const cuda = @import("../cuda.zig");
const safetensors = @import("../safetensors.zig");
const Allocator = std.mem.Allocator;

pub const Tensor = struct {
    /// Address usable inside kernels.
    ptr: cuda.DevicePtr,
    /// The same memory as seen by the CPU.
    bytes: []u8,
    info: safetensors.Info,

    pub fn as(t: Tensor, comptime T: type) []align(1) T {
        return std.mem.bytesAsSlice(T, t.bytes);
    }
};

pub const Weights = struct {
    gpa: Allocator,
    gpu: *const cuda.Gpu,
    file: *const safetensors.File,
    regions: []safetensors.Region,
    /// Device-memory copy of each region, or 0. Tensor-core products read
    /// device memory about twice as fast as the page-locked host memory the
    /// file is read into (4 KiB pages), so hot weights are served from here.
    device: []cuda.DevicePtr,
    /// Set by `releaseHost`: the page-locked copies are gone and tensors
    /// are only available through their device addresses.
    host_released: bool = false,
    /// Device address of each tensor of a copied region, by file offset.
    slots: std.AutoHashMapUnmanaged(u64, cuda.DevicePtr) = .empty,

    /// Largest hole between two wanted tensors that is read anyway instead of
    /// starting a new region.
    const max_gap = 1 << 20;

    /// Loads every tensor whose name satisfies `wanted`. Tensors that are
    /// adjacent in the file share one region and are read in parallel.
    pub fn load(
        gpa: Allocator,
        gpu: *const cuda.Gpu,
        file: *const safetensors.File,
        context: anytype,
        comptime wanted: fn (@TypeOf(context), name: []const u8) bool,
        threads: usize,
    ) !Weights {
        const Span = struct { begin: u64, end: u64 };
        var spans: std.ArrayList(Span) = .empty;
        defer spans.deinit(gpa);
        var it = file.tensors.iterator();
        while (it.next()) |entry| {
            if (!wanted(context, entry.key_ptr.*)) continue;
            const info = entry.value_ptr.*;
            if (info.bytes() == 0) continue;
            try spans.append(gpa, .{ .begin = info.begin, .end = info.end });
        }
        std.mem.sort(Span, spans.items, {}, struct {
            fn lessThan(_: void, a: Span, b: Span) bool {
                return a.begin < b.begin;
            }
        }.lessThan);

        var regions: std.ArrayList(safetensors.Region) = .empty;
        errdefer {
            for (regions.items) |r| gpu.freeShared(r.mem);
            regions.deinit(gpa);
        }
        var i: usize = 0;
        while (i < spans.items.len) {
            const begin = spans.items[i].begin;
            var end = spans.items[i].end;
            i += 1;
            while (i < spans.items.len and spans.items[i].begin <= end + max_gap) : (i += 1) {
                end = @max(end, spans.items[i].end);
            }
            try regions.append(gpa, try file.loadRange(gpu, begin, end, threads));
        }
        const owned = try regions.toOwnedSlice(gpa);
        const device = try gpa.alloc(cuda.DevicePtr, owned.len);
        @memset(device, 0);
        return .{ .gpa = gpa, .gpu = gpu, .file = file, .regions = owned, .device = device };
    }

    /// Loads all tensors whose name starts with `prefix`.
    pub fn loadPrefix(gpa: Allocator, gpu: *const cuda.Gpu, file: *const safetensors.File, prefix: []const u8, threads: usize) !Weights {
        return load(gpa, gpu, file, prefix, struct {
            fn wanted(p: []const u8, name: []const u8) bool {
                return std.mem.startsWith(u8, name, p);
            }
        }.wanted, threads);
    }

    pub fn deinit(self: *Weights) void {
        if (!self.host_released) for (self.regions) |r| self.gpu.freeShared(r.mem);
        for (self.device) |d| if (d != 0) self.gpu.free(d);
        self.slots.deinit(self.gpa);
        self.gpa.free(self.regions);
        self.gpa.free(self.device);
    }

    /// Copies every region of at most `max_region_bytes` into device memory;
    /// `get` then returns device addresses for the tensors in it.
    pub fn copyToDevice(self: *Weights, max_region_bytes: u64) !void {
        // Tensor offsets in the file are not aligned to cache lines, and a
        // product over rows that start mid-line reads up to 40% slower; so
        // every tensor gets its own 256-byte aligned slot.
        for (self.regions, self.device) |r, *d| {
            if (d.* != 0 or r.mem.len > max_region_bytes) continue;
            var total: u64 = 0;
            var it = self.file.tensors.iterator();
            while (it.next()) |e| {
                if (r.contains(e.value_ptr.*)) total += std.mem.alignForward(u64, e.value_ptr.bytes(), 256);
            }
            d.* = try self.gpu.alloc(@max(total, 256));
            var off: u64 = 0;
            it = self.file.tensors.iterator();
            while (it.next()) |e| {
                const info = e.value_ptr.*;
                if (!r.contains(info)) continue;
                try self.gpu.upload(u8, d.* + off, r.slice(info));
                try self.slots.put(self.gpa, info.begin, d.* + off);
                off += std.mem.alignForward(u64, info.bytes(), 256);
            }
        }
    }

    /// Frees the page-locked copies of regions that have a device copy. The
    /// CPU view (`Tensor.bytes`) of every tensor is invalid afterwards.
    pub fn releaseHost(self: *Weights) void {
        for (self.regions, self.device) |r, d| {
            if (d == 0) return;
            _ = r;
        }
        for (self.regions) |r| self.gpu.freeShared(r.mem);
        self.host_released = true;
    }

    pub fn bytesLoaded(self: *const Weights) u64 {
        var n: u64 = 0;
        for (self.regions) |r| n += r.mem.len;
        return n;
    }

    pub fn get(self: *const Weights, name: []const u8) !Tensor {
        const info = try self.file.require(name);
        for (self.regions, self.device) |r, d| {
            if (!r.contains(info)) continue;
            const ptr = if (d != 0) self.slots.get(info.begin).? else r.devicePtr(info);
            return .{ .ptr = ptr, .bytes = if (self.host_released) &.{} else r.slice(info), .info = info };
        }
        std.log.err("tensor '{s}' exists in the checkpoint but was not loaded", .{name});
        return error.TensorNotLoaded;
    }

    /// Like `get`, with a formatted name.
    pub fn getFmt(self: *const Weights, comptime fmt: []const u8, args: anytype) !Tensor {
        var buf: [256]u8 = undefined;
        return self.get(try std.fmt.bufPrint(&buf, fmt, args));
    }

    pub fn has(self: *const Weights, name: []const u8) bool {
        return self.file.get(name) != null;
    }
};
