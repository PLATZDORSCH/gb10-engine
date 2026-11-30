//! Shared fixtures for tests: the model's tokenizer (loaded once per test
//! binary) and access to the golden files under tests/golden.
const std = @import("std");
const build_options = @import("build_options");
const Tokenizer = @import("tokenizer/tokenizer.zig").Tokenizer;

pub const model_dir: []const u8 = build_options.model_dir;
pub const golden_dir: []const u8 = build_options.golden_dir;
pub const qwen_model_dir: []const u8 = build_options.qwen_model_dir;

var shared: ?Tokenizer = null;
var shared_lock: std.Io.Mutex = .init;

/// The tokenizer of the model in `model_dir`. Skips the calling test when the
/// model directory is not available. The instance lives for the whole test
/// run and is backed by the page allocator so it is not reported as a leak.
pub fn tokenizer() !*const Tokenizer {
    const io = std.testing.io;
    shared_lock.lockUncancelable(io);
    defer shared_lock.unlock(io);
    if (shared == null) {
        shared = Tokenizer.loadFromDir(std.heap.page_allocator, io, model_dir) catch |err| switch (err) {
            error.FileNotFound => return error.SkipZigTest,
            else => return err,
        };
    }
    return &shared.?;
}

var qwen_shared: ?Tokenizer = null;

/// The Qwen3.5 tokenizer, loaded like `tokenizer`; skips the calling test
/// when the model directory is not available.
pub fn qwenTokenizer() !*const Tokenizer {
    const io = std.testing.io;
    shared_lock.lockUncancelable(io);
    defer shared_lock.unlock(io);
    if (qwen_shared == null) {
        qwen_shared = Tokenizer.loadQwenFromDir(std.heap.page_allocator, io, qwen_model_dir) catch |err| switch (err) {
            error.FileNotFound => return error.SkipZigTest,
            else => return err,
        };
    }
    return &qwen_shared.?;
}

/// Reads a file from the golden directory; the caller frees the result.
pub fn readGolden(gpa: std.mem.Allocator, name: []const u8) ![]u8 {
    const path = try std.fs.path.join(gpa, &.{ golden_dir, name });
    defer gpa.free(path);
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, gpa, .limited(256 << 20));
}
