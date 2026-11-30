//! Small helpers shared by commands and tests.
const std = @import("std");

/// Reads a whole file through libc. Caller owns the result.
pub fn readFile(gpa: std.mem.Allocator, path: [:0]const u8) ![]u8 {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) {
        std.log.err("cannot open {s}", .{path});
        return error.OpenFailed;
    }
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end < 0) return error.SeekFailed;
    const size: usize = @intCast(end);
    const buf = try gpa.alloc(u8, size);
    errdefer gpa.free(buf);
    var done: usize = 0;
    while (done < size) {
        const r = std.c.pread(fd, buf.ptr + done, size - done, @intCast(done));
        if (r < 0) return error.ReadFailed;
        if (r == 0) return error.UnexpectedEof;
        done += @intCast(r);
    }
    return buf;
}

pub fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Writes `bytes` to `path`, replacing the file.
pub fn writeFile(path: [:0]const u8, bytes: []const u8) !void {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, @as(c_uint, 0o644));
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    var done: usize = 0;
    while (done < bytes.len) {
        const r = std.c.write(fd, bytes.ptr + done, bytes.len - done);
        if (r <= 0) return error.WriteFailed;
        done += @intCast(r);
    }
}
