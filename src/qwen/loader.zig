//! Loads a supported Qwen3.5-family model from a path:
//!   - a directory with `model.safetensors-*` shards: Qwen3.5-9B;
//!   - a `.gguf` file (or a directory holding one): Bonsai 2 27B (ternary).
const std = @import("std");
const cuda = @import("../cuda.zig");
const gguf = @import("../gguf.zig");
const qwen = @import("model.zig");
const mtp_mod = @import("mtp.zig");
const Allocator = std.mem.Allocator;

pub const Source = union(enum) {
    safetensors: qwen.Checkpoint,
    gguf: struct { file: gguf.File, dev: gguf.DeviceTensors },
};

pub const Loaded = struct {
    source: Source,
    cfg: qwen.Config,

    pub fn load(gpa: Allocator, gpu: *cuda.Gpu, path: []const u8, threads: usize) !Loaded {
        var buf: [1024]u8 = undefined;
        if (try gguf.findInDir(&buf, path)) |file_path| {
            var file = try gguf.File.open(gpa, file_path);
            errdefer file.close();
            const arch = try file.string("general.architecture");
            if (!std.mem.eql(u8, arch, "qwen35")) {
                std.log.err("{s}: unsupported GGUF architecture '{s}'", .{ file_path, arch });
                return error.UnsupportedModel;
            }
            const repack: gguf.DeviceTensors.Repack = .{ .pq2 = try gpu.function("b27_repack_pq2"), .q8 = try gpu.function("b27_repack_q8") };
            const dev = try gguf.DeviceTensors.loadRepacked(gpa, gpu, &file, {}, struct {
                fn want(_: void, _: []const u8) bool {
                    return true;
                }
            }.want, threads, repack);
            return .{ .source = .{ .gguf = .{ .file = file, .dev = dev } }, .cfg = qwen.bonsai_27b };
        }
        return .{ .source = .{ .safetensors = try qwen.Checkpoint.load(gpa, gpu, path, threads) }, .cfg = qwen.qwen35_9b };
    }

    pub fn model(self: *const Loaded, gpa: Allocator, gpu: *cuda.Gpu, max_rows: u32, fp8: bool) !qwen.Model {
        return switch (self.source) {
            .safetensors => |*ck| qwen.Model.init(gpa, gpu, ck, self.cfg, max_rows, fp8),
            .gguf => |*g| qwen.Model.initGguf(gpa, gpu, &g.file, &g.dev, self.cfg, max_rows),
        };
    }

    pub fn mtp(self: *const Loaded, gpu: *cuda.Gpu, m: *qwen.Model, max_rows: u32) !mtp_mod.Mtp {
        return switch (self.source) {
            .safetensors => |*ck| mtp_mod.Mtp.init(gpu, m, ck, max_rows),
            .gguf => |*g| mtp_mod.Mtp.initGguf(gpu, m, &g.dev, max_rows),
        };
    }

    pub fn bytes(self: *const Loaded) u64 {
        return switch (self.source) {
            .safetensors => |*ck| ck.bytes(),
            .gguf => |*g| g.file.size - g.file.data_start,
        };
    }

    pub fn deinit(self: *Loaded) void {
        switch (self.source) {
            .safetensors => |*ck| ck.deinit(),
            .gguf => |*g| {
                g.dev.deinit();
                g.file.close();
            },
        }
    }
};
