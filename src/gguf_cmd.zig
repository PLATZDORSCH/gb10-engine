//! `gguf` command: prints the metadata and tensor table of a GGUF file; with
//! `--sums` loads every tensor into device memory and prints a checksum of
//! the device copy (compare with tools/gguf_sums.py).
const std = @import("std");
const cuda = @import("cuda.zig");
const gguf = @import("gguf.zig");
const util = @import("util.zig");

const print = std.debug.print;

pub fn run(gpa: std.mem.Allocator, gpu: *cuda.Gpu, args: []const [:0]const u8) !void {
    if (args.len < 1) {
        print("gguf <file.gguf> [--sums]\n", .{});
        return error.Usage;
    }
    const sums = args.len > 1 and std.mem.eql(u8, args[1], "--sums");
    var file = try gguf.File.open(gpa, args[0]);
    defer file.close();
    print("data at {d}, {d} tensors, {d} metadata entries\n", .{ file.data_start, file.tensors.count(), file.metadata.count() });
    var mit = file.metadata.iterator();
    while (mit.next()) |e| {
        switch (e.value_ptr.*) {
            .uint => |v| print("  {s} = {d}\n", .{ e.key_ptr.*, v }),
            .int => |v| print("  {s} = {d}\n", .{ e.key_ptr.*, v }),
            .float => |v| print("  {s} = {d}\n", .{ e.key_ptr.*, v }),
            .boolean => |v| print("  {s} = {}\n", .{ e.key_ptr.*, v }),
            .string => |v| print("  {s} = \"{s}\"\n", .{ e.key_ptr.*, v[0..@min(v.len, 60)] }),
            .array => |a| print("  {s} = array of {d} {s}\n", .{ e.key_ptr.*, a.len, @tagName(a.elem) }),
        }
    }
    if (!sums) {
        var it = file.tensors.iterator();
        while (it.next()) |e| {
            const t = e.value_ptr.*;
            print("{s} {s} {any} @{d} {d} bytes\n", .{ e.key_ptr.*, @tagName(t.type), t.ne[0..t.rank], t.begin, t.bytes() });
        }
        return;
    }
    const t0 = util.nowNs();
    var dev = try gguf.DeviceTensors.load(gpa, gpu, &file, {}, struct {
        fn want(_: void, _: []const u8) bool {
            return true;
        }
    }.want, 16);
    defer dev.deinit();
    print("loaded {d:.2} GiB in {d:.1} s\n", .{ @as(f64, @floatFromInt(dev.total)) / (1 << 30), @as(f64, @floatFromInt(util.nowNs() - t0)) * 1e-9 });
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(gpa);
    var it = dev.map.iterator();
    while (it.next()) |e| {
        const n: usize = @intCast(e.value_ptr.t.bytes());
        try host.resize(gpa, n);
        try gpu.download(u8, host.items, e.value_ptr.ptr);
        print("sum {s} {d}\n", .{ e.key_ptr.*, gguf.checksum(host.items) });
    }
}
