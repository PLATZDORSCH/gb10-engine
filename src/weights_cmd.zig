//! `weights` command: inspects a safetensors file and exercises the loader.
const std = @import("std");
const cuda = @import("cuda.zig");
const safetensors = @import("safetensors.zig");
const Weights = @import("model/weights.zig").Weights;

const print = std.debug.print;

fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub const usage =
    \\  weights <file.safetensors> [--sha <tensor>] [--prefix <p>] [--load-gib <n>] [--threads <n>]
    \\             summarize the file; print the SHA-256 of one tensor as loaded
    \\             into GPU-shared memory; time a parallel load of the first n GiB
    \\
;

pub fn run(gpa: std.mem.Allocator, gpu: *cuda.Gpu, args: []const [:0]const u8) !void {
    if (args.len < 1) {
        print("{s}", .{usage});
        return error.Usage;
    }
    var file = try safetensors.File.open(gpa, args[0]);
    defer file.close();

    var sha_name: ?[]const u8 = null;
    var prefix: ?[]const u8 = null;
    var load_gib: f64 = 0;
    var threads: usize = 16;
    var i: usize = 1;
    while (i + 1 < args.len) : (i += 2) {
        if (std.mem.eql(u8, args[i], "--sha")) sha_name = args[i + 1];
        if (std.mem.eql(u8, args[i], "--prefix")) prefix = args[i + 1];
        if (std.mem.eql(u8, args[i], "--load-gib")) load_gib = try std.fmt.parseFloat(f64, args[i + 1]);
        if (std.mem.eql(u8, args[i], "--threads")) threads = try std.fmt.parseInt(usize, args[i + 1], 10);
    }

    var by_dtype: [@typeInfo(safetensors.Dtype).@"enum".field_names.len]u64 = @splat(0);
    for (file.tensors.values()) |info| by_dtype[@intFromEnum(info.dtype)] += info.bytes();
    print("{d} tensors, {d:.2} GiB\n", .{ file.tensors.count(), gib(file.size) });
    inline for (@typeInfo(safetensors.Dtype).@"enum".field_names, 0..) |name, d| {
        if (by_dtype[d] != 0) print("  {s:<8} {d:>8.3} GiB\n", .{ name, gib(by_dtype[d]) });
    }

    if (sha_name) |name| {
        const loaded = try file.loadTensor(gpu, name);
        defer gpu.freeShared(loaded.region.mem);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(loaded.region.slice(loaded.info), &digest, .{});
        print("{s}: {s} {any} sha256 {x}\n", .{ name, @tagName(loaded.info.dtype), loaded.info.shape[0..loaded.info.rank], &digest });
    }

    if (prefix) |p| {
        const t0 = nowNs();
        var w = try Weights.loadPrefix(gpa, gpu, &file, p, threads);
        defer w.deinit();
        const dt = @as(f64, @floatFromInt(nowNs() - t0)) * 1e-9;
        print("prefix '{s}': {d:.3} GiB in {d} regions, {d:.2} s\n", .{ p, gib(w.bytesLoaded()), w.regions.len, dt });
    }

    if (load_gib > 0) {
        const want: u64 = @min(file.size, @as(u64, @intFromFloat(load_gib * 1024 * 1024 * 1024)));
        const t0 = nowNs();
        const region = try file.loadRange(gpu, 0, want, threads);
        const dt = @as(f64, @floatFromInt(nowNs() - t0)) * 1e-9;
        defer gpu.freeShared(region.mem);
        print("loaded {d:.2} GiB with {d} threads in {d:.2} s ({d:.2} GB/s)\n", .{ gib(want), threads, dt, @as(f64, @floatFromInt(want)) / dt / 1e9 });
    }
}

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
}
