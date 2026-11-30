//! `bonsai-test` command: checks the Bonsai-specific kernels (kernels/bonsai.cu)
//! against fp64 CPU references computed from the raw GGUF bytes, following
//! the formulas of the llama.cpp fork (dequantize_row_pq2_0, FWHT with
//! signs, Q8_0), and times the ternary decode GEMV.
//!   bonsai-test <file.gguf>
const std = @import("std");
const cuda = @import("../cuda.zig");
const gguf = @import("../gguf.zig");
const util = @import("../util.zig");
const qwen = @import("model.zig");
const loader = @import("loader.zig");
const Allocator = std.mem.Allocator;
const print = std.debug.print;

var failures: u32 = 0;
const z64: u64 = 0;
const z32: u32 = 0;

/// Ternary GEMV as the model launches it: k-split over 4 warps for long rows
/// (k > 8192), else 4 warps of 4 columns per block.
fn launchChecked(gpu: *cuda.Gpu, f: cuda.Function, n: u32, k: u32, x: cuda.DevicePtr, codes: cuda.DevicePtr, scales: cuda.DevicePtr, y: cuda.DevicePtr) !void {
    const ks: u32 = if (k > 8192) 4 else 1;
    const grid: u32 = if (ks > 1) n / 4 else (n + 15) / 16;
    try gpu.launch(f, .{ grid, 1, 1 }, .{ 128, 1, 1 }, .{ x, k, codes, scales, y, n, z64, z64, z64, z32, z64, z64, z64, z32, ks });
}

fn report(what: []const u8, max_rel: f64, limit: f64) void {
    const ok = max_rel <= limit;
    if (!ok) failures += 1;
    print("  {s:<40} max rel error {e:.2} {s}\n", .{ what, max_rel, if (ok) "ok" else "FAIL" });
}

/// Host copy of a tensor's raw bytes.
fn rawBytes(gpa: Allocator, gpu: *cuda.Gpu, e: gguf.DeviceTensors.Entry) ![]u8 {
    const host = try gpa.alloc(u8, @intCast(e.t.bytes()));
    try gpu.download(u8, host, e.ptr);
    return host;
}

fn halfAt(b: []const u8, off: usize) f64 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[off..][0..2], .little))));
}

/// Weight (row, j) of a PQ2_0 matrix with rows of k.
fn pq2(raw: []const u8, k: usize, row: usize, j: usize) f64 {
    const blk = (row * (k / 128) + j / 128) * 34;
    const jj = j % 128;
    const code = (raw[blk + 2 + jj / 4] >> @intCast(2 * (jj % 4))) & 3;
    return (@as(f64, @floatFromInt(code)) - 1.0) * halfAt(raw, blk);
}

fn q8(raw: []const u8, k: usize, row: usize, j: usize) f64 {
    const blk = (row * (k / 32) + j / 32) * 34;
    const v: i8 = @bitCast(raw[blk + 2 + j % 32]);
    return @as(f64, @floatFromInt(v)) * halfAt(raw, blk);
}

/// In-place normalized Walsh-Hadamard transform of 1024 values (matrix form).
fn hadamard(v: []f64) void {
    var out: [1024]f64 = undefined;
    for (0..1024) |i| {
        var s: f64 = 0;
        for (0..1024) |j| {
            const sign: f64 = if (@popCount(i & j) % 2 == 1) -1 else 1;
            s += sign * v[j];
        }
        out[i] = s / 32.0;
    }
    @memcpy(v[0..1024], &out);
}

pub fn run(gpa: Allocator, gpu: *cuda.Gpu, args: []const [:0]const u8) !void {
    if (args.len < 1) return error.Usage;
    if (args.len > 1 and std.mem.eql(u8, args[1], "--profile")) return profile(gpa, gpu, args[0]);
    if (args.len > 2 and std.mem.eql(u8, args[1], "--profile-prefill")) return profilePrefill(gpa, gpu, args[0], try std.fmt.parseInt(u32, args[2], 10));
    if (std.mem.eql(u8, args[0], "--bench")) return bench(gpa, gpu);
    if (args.len > 2 and std.mem.eql(u8, args[1], "--tokenizer")) return tokenizerCheck(gpa, args[0], args[2]);
    var file = try gguf.File.open(gpa, args[0]);
    defer file.close();
    const names = [_][]const u8{ "token_embd.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.ssm_alpha.weight", "blk.64.ffn_up.weight" };
    var dev = try gguf.DeviceTensors.load(gpa, gpu, &file, &names, struct {
        fn want(n: *const [names.len][]const u8, name: []const u8) bool {
            for (n) |x| if (std.mem.eql(u8, x, name)) return true;
            return false;
        }
    }.want, 16);
    defer dev.deinit();
    const widths = try file.intArray(gpa, "prism.hadamard.sign_widths");
    defer gpa.free(widths);
    const sign_vals = try file.intArray(gpa, "prism.hadamard.sign_values");
    defer gpa.free(sign_vals);
    // Sign vectors per width, as fp32 on the device and f64 on the host.
    var signs_host: [3][]f64 = undefined;
    var signs_dev: [3]cuda.DevicePtr = undefined;
    var off: usize = 0;
    for (widths, 0..) |w, i| {
        const n: usize = @intCast(w);
        signs_host[i] = try gpa.alloc(f64, n);
        const f = try gpa.alloc(f32, n);
        defer gpa.free(f);
        for (0..n) |j| {
            signs_host[i][j] = @floatFromInt(sign_vals[off + j]);
            f[j] = @floatFromInt(sign_vals[off + j]);
        }
        signs_dev[i] = try gpu.alloc(n * 4);
        try gpu.upload(f32, signs_dev[i], f);
        off += n;
    }
    defer for (0..3) |i| {
        gpa.free(signs_host[i]);
        gpu.free(signs_dev[i]);
    };
    var prng: std.Random.DefaultPrng = .init(1234);
    const rnd = prng.random();

    const repack_pq2 = try gpu.function("b27_repack_pq2");
    const repack_q8 = try gpu.function("b27_repack_q8");

    // ---- ternary GEMV on blk.0.ffn_gate (n 17408, k 5120) and ffn_down (n 5120, k 17408)
    print("ternary GEMV (fp32 activations) vs fp64:\n", .{});
    for ([_][]const u8{ "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight" }) |name| {
        const e = try dev.get(name);
        const k: u32 = @intCast(e.t.ne[0]);
        const n: u32 = @intCast(e.t.ne[1]);
        const raw = try rawBytes(gpa, gpu, e);
        defer gpa.free(raw);
        const codes = try gpu.alloc(@as(usize, n) * k / 4);
        defer gpu.free(codes);
        const scales = try gpu.alloc(@as(usize, n) * (k / 128) * 2);
        defer gpu.free(scales);
        try gpu.launch(repack_pq2, .{ n, 1, 1 }, .{ 64, 1, 1 }, .{ e.ptr, codes, scales, k });
        const m_max = 8;
        const x = try gpa.alloc(f32, m_max * @as(usize, k));
        defer gpa.free(x);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        // The kernel reads x in the lane order of b27_rotate's B27_OUT_LANES.
        const xl = try gpa.alloc(f32, x.len);
        defer gpa.free(xl);
        for (0..x.len) |g| {
            const i = g % 1024;
            xl[g - i + ((i % 32) / 4 * 32 + i / 32) * 4 + i % 4] = x[g];
        }
        const xd = try gpu.alloc(x.len * 4);
        defer gpu.free(xd);
        try gpu.upload(f32, xd, xl);
        const yd = try gpu.alloc(m_max * @as(usize, n) * 4);
        defer gpu.free(yd);
        const y = try gpa.alloc(f32, m_max * @as(usize, n));
        defer gpa.free(y);
        // Reference for a sample of columns.
        const sample = [_]u32{ 0, 1, 2, 3, 4, 777, n / 2 + 1, n - 3, n - 2, n - 1 };
        var refs: [m_max][sample.len]f64 = undefined;
        var mags: [m_max][sample.len]f64 = undefined;
        for (sample, 0..) |col, si| {
            for (0..m_max) |r| {
                var s: f64 = 0;
                var mag: f64 = 0;
                for (0..k) |j| {
                    const p = pq2(raw, k, col, j) * x[r * k + j];
                    s += p;
                    mag += @abs(p);
                }
                refs[r][si] = s;
                mags[r][si] = mag;
            }
        }
        inline for (1..9) |m| {
            const f = try gpu.function(std.fmt.comptimePrint("b27_gemv_pq2_{d}", .{m}));
            try launchChecked(gpu, f, n, k, xd, codes, scales, yd);
            try gpu.download(f32, y[0 .. m * n], yd);
            var worst: f64 = 0;
            for (sample, 0..) |col, si| {
                for (0..m) |r| worst = @max(worst, @abs(y[r * n + col] - refs[r][si]) / mags[r][si]);
            }
            var buf: [64]u8 = undefined;
            report(try std.fmt.bufPrint(&buf, "{s} m={d}", .{ name[6..], m }), worst, 1e-6);
            if (m == 1 or m == 4 or m == 8) {
                try gpu.sync();
                const t0 = util.nowNs();
                const reps = 50;
                for (0..reps) |_| try launchChecked(gpu, f, n, k, xd, codes, scales, yd);
                try gpu.sync();
                const dt = @as(f64, @floatFromInt(util.nowNs() - t0)) * 1e-9 / reps;
                const bytes = @as(f64, @floatFromInt(@as(u64, n) * k / 4 + @as(u64, n) * (k / 128) * 2));
                print("    m={d}: {d:.1} us, {d:.0} GB/s of weights\n", .{ m, dt * 1e6, bytes / dt * 1e-9 });
            }
        }
    }

    // ---- int8-activation GEMV against an exact emulation of ggml
    // (quantize_q8_1 per 32, integer dot products, fp16 scales)
    print("ternary GEMV (int8 activations) vs ggml arithmetic:\n", .{});
    {
        const e = try dev.get("blk.0.ffn_down.weight");
        const k: u32 = @intCast(e.t.ne[0]);
        const n: u32 = @intCast(e.t.ne[1]);
        const raw = try rawBytes(gpa, gpu, e);
        defer gpa.free(raw);
        const codes = try gpu.alloc(@as(usize, n) * k / 4);
        defer gpu.free(codes);
        const scales = try gpu.alloc(@as(usize, n) * (k / 128) * 2);
        defer gpu.free(scales);
        try gpu.launch(repack_pq2, .{ n, 1, 1 }, .{ 64, 1, 1 }, .{ e.ptr, codes, scales, k });
        const m_max = 4;
        const stride: usize = k + k / 16;
        const xq = try gpa.alloc(u8, m_max * stride);
        defer gpa.free(xq);
        const qv = try gpa.alloc(i8, m_max * @as(usize, k));
        defer gpa.free(qv);
        const dv = try gpa.alloc(f32, m_max * @as(usize, k / 32));
        defer gpa.free(dv);
        for (0..m_max) |r| {
            var c: usize = 0;
            while (c < k / 32) : (c += 1) {
                var xs: [32]f32 = undefined;
                var amax: f32 = 0;
                for (&xs) |*v| {
                    v.* = rnd.floatNorm(f32);
                    amax = @max(amax, @abs(v.*));
                }
                const dd = amax / 127.0;
                for (xs, 0..) |v, i| {
                    const q: i8 = if (amax == 0) 0 else @intFromFloat(@round(v / dd));
                    qv[r * k + c * 32 + i] = q;
                    xq[r * stride + c * 32 + i] = @bitCast(q);
                }
                const h: f16 = @floatCast(dd);
                dv[r * (k / 32) + c] = h;
                std.mem.writeInt(u16, xq[r * stride + k + c * 2 ..][0..2], @bitCast(h), .little);
            }
        }
        const xd = try gpu.alloc(xq.len);
        defer gpu.free(xd);
        try gpu.upload(u8, xd, xq);
        const yd = try gpu.alloc(m_max * @as(usize, n) * 4);
        defer gpu.free(yd);
        const y = try gpa.alloc(f32, m_max * @as(usize, n));
        defer gpa.free(y);
        inline for (1..m_max + 1) |m| {
            const f = try gpu.function(std.fmt.comptimePrint("b27_gemv_pq2_i8_{d}", .{m}));
            for ([_]u32{ 1, 2 }) |ks| {
                try gpu.launch(f, .{ (n * ks + 15) / 16, 1, 1 }, .{ 128, 1, 1 }, .{ xd, k, codes, scales, yd, n, z64, z64, z64, z32, z64, z64, z64, z32, ks });
                try gpu.download(f32, y[0 .. m * n], yd);
                var worst: f64 = 0;
                for ([_]u32{ 0, 3, 1000, n - 1 }) |col| for (0..m) |r| {
                    var s: f64 = 0;
                    var mag: f64 = 0;
                    var c: usize = 0;
                    while (c < k / 32) : (c += 1) {
                        var sumi: i64 = 0;
                        for (0..32) |i| {
                            const j = c * 32 + i;
                            const blk = (col * (k / 128) + j / 128) * 34;
                            const code: i64 = (raw[blk + 2 + (j % 128) / 4] >> @intCast(2 * (j % 4))) & 3;
                            sumi += (code - 1) * qv[r * k + j];
                        }
                        const dw = halfAt(raw, (col * (k / 128) + c / 4) * 34);
                        const term = dw * dv[r * (k / 32) + c] * @as(f64, @floatFromInt(sumi));
                        s += term;
                        mag += @abs(term);
                    }
                    worst = @max(worst, @abs(y[r * n + col] - s) / mag);
                };
                var buf: [64]u8 = undefined;
                report(try std.fmt.bufPrint(&buf, "gemv_pq2_i8 m={d} ksplit {d}", .{ m, ks }), worst, 1e-6);
            }
        }
    }

    // ---- tensor-core prefill GEMM against fp64, and its speed against
    // dequantization + cuBLAS
    print("ternary prefill GEMM (bf16 inputs) vs fp64:\n", .{});
    {
        const e = try dev.get("blk.0.ffn_gate.weight");
        const k: u32 = @intCast(e.t.ne[0]);
        const n: u32 = @intCast(e.t.ne[1]);
        const raw = try rawBytes(gpa, gpu, e);
        defer gpa.free(raw);
        const codes = try gpu.alloc(@as(usize, n) * k / 4);
        defer gpu.free(codes);
        const scales = try gpu.alloc(@as(usize, n) * (k / 128) * 2);
        defer gpu.free(scales);
        try gpu.launch(repack_pq2, .{ n, 1, 1 }, .{ 64, 1, 1 }, .{ e.ptr, codes, scales, k });
        const gemm = try gpu.function("b27_gemm_pq2");
        const smem: u32 = 2 * (128 * 72 * 2 + 128 * 16);
        try gpu.setMaxDynamicShared(gemm, smem);
        for ([_]u32{ 87, 300, 1024, 4096 }) |m| {
            const xh = try gpa.alloc(u16, @as(usize, m) * k);
            defer gpa.free(xh);
            for (xh) |*v| {
                const f: f32 = rnd.floatNorm(f32);
                v.* = @intCast(@as(u32, @bitCast(f)) >> 16); // bf16 (truncated)
            }
            const xd = try gpu.alloc(xh.len * 2);
            defer gpu.free(xd);
            try gpu.upload(u16, xd, xh);
            const yd = try gpu.alloc(@as(usize, m) * n * 4);
            defer gpu.free(yd);
            try gpu.launchShared(gemm, .{ n / 128, (m + 127) / 128, 1 }, .{ 256, 1, 1 }, smem, .{ xd, codes, scales, yd, m, n, k });
            const y = try gpa.alloc(f32, @as(usize, m) * n);
            defer gpa.free(y);
            try gpu.download(f32, y, yd);
            var worst: f64 = 0;
            for ([_]u32{ 0, 1, m / 2, m - 1 }) |r| for ([_]u32{ 0, 7, 129, n / 2, n - 1 }) |col| {
                var s: f64 = 0;
                var mag: f64 = 0;
                for (0..k) |j| {
                    // the kernel's weight: (c - 1) * d rounded to bf16
                    const wf: f32 = @floatCast(pq2(raw, k, col, j));
                    const wb: f32 = @bitCast(@as(u32, @bitCast(wf)) +% 0x7fff +% ((@as(u32, @bitCast(wf)) >> 16) & 1) & 0xffff0000);
                    const xf: f32 = @bitCast(@as(u32, xh[@as(usize, r) * k + j]) << 16);
                    s += @as(f64, wb) * xf;
                    mag += @abs(@as(f64, wb) * xf);
                }
                worst = @max(worst, @abs(y[@as(usize, r) * n + col] - s) / mag);
            };
            var buf: [64]u8 = undefined;
            report(try std.fmt.bufPrint(&buf, "gemm_pq2 m={d} (ffn_gate)", .{m}), worst, 1e-5);
            try gpu.sync();
            const reps = 5;
            var t0 = util.nowNs();
            for (0..reps) |_| try gpu.launchShared(gemm, .{ n / 128, (m + 127) / 128, 1 }, .{ 256, 1, 1 }, smem, .{ xd, codes, scales, yd, m, n, k });
            try gpu.sync();
            const dt = @as(f64, @floatFromInt(util.nowNs() - t0)) * 1e-9 / reps;
            // dequantization + cuBLAS, as the old prefill path
            var blas = try @import("../cublas.zig").Blas.init();
            defer blas.deinit();
            const deq = try gpu.alloc(@as(usize, n) * k * 2);
            defer gpu.free(deq);
            const dq = try gpu.function("b27_dequant_pq2");
            try gpu.sync();
            t0 = util.nowNs();
            for (0..reps) |_| {
                try gpu.launch(dq, .{ n, k / 1024, 1 }, .{ 256, 1, 1 }, .{ codes, scales, deq, k, @as(u32, 0) });
                try blas.gemm(xd, deq, yd, m, n, k, true);
            }
            try gpu.sync();
            const dt2 = @as(f64, @floatFromInt(util.nowNs() - t0)) * 1e-9 / reps;
            const flops = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
            print("    m={d}: tensor-core kernel {d:.0} us ({d:.0} TFLOPS), dequant+cuBLAS {d:.0} us\n", .{ m, dt * 1e6, flops / dt * 1e-12, dt2 * 1e6 });
        }
    }

    // ---- rotation with permutation (width 6144, as before ssm_out) and plain (17408)
    print("Hadamard rotation vs fp64 matrix:\n", .{});
    const rotate = try gpu.function("b27_rotate");
    for ([_]struct { wi: usize, rep: u32 }{ .{ .wi = 1, .rep = 3 }, .{ .wi = 2, .rep = 1 }, .{ .wi = 0, .rep = 1 } }) |c| {
        const width: usize = @intCast(widths[c.wi]);
        const rows = 2;
        const x = try gpa.alloc(f32, rows * width);
        defer gpa.free(x);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        const xd = try gpu.alloc(x.len * 4);
        defer gpu.free(xd);
        try gpu.upload(f32, xd, x);
        const od = try gpu.alloc(x.len * 4);
        defer gpu.free(od);
        try gpu.launch(rotate, .{ rows, @intCast(width / 1024), 1 }, .{ 256, 1, 1 }, .{ xd, signs_dev[c.wi], od, @as(u32, @intCast(width)), c.rep, @as(u32, 0) });
        const out = try gpa.alloc(f32, x.len);
        defer gpa.free(out);
        try gpu.download(f32, out, od);
        var worst: f64 = 0;
        const v = try gpa.alloc(f64, width);
        defer gpa.free(v);
        for (0..rows) |r| {
            const nk = width / 128 / c.rep;
            for (0..width) |g| {
                var src = g;
                if (c.rep > 1) {
                    const head = g / 128;
                    src = ((head / c.rep) + (head % c.rep) * nk) * 128 + g % 128;
                }
                v[g] = x[r * width + src] * signs_host[c.wi][g];
            }
            var b: usize = 0;
            while (b < width) : (b += 1024) hadamard(v[b..][0..1024]);
            var ss: f64 = 0;
            for (v) |y| ss += y * y;
            const rms = @sqrt(ss / @as(f64, @floatFromInt(width)));
            for (0..width) |g| worst = @max(worst, @abs(out[r * width + g] - v[g]) / rms);
        }
        var buf: [64]u8 = undefined;
        report(try std.fmt.bufPrint(&buf, "rotate width {d} perm {d} (rel. to rms)", .{ width, c.rep }), worst, 1e-5);
    }

    // ---- embedding
    print("embedding vs fp64:\n", .{});
    {
        const e = try dev.get("token_embd.weight");
        const k: u32 = 5120;
        const n: u32 = @intCast(e.t.ne[1]);
        const raw = try rawBytes(gpa, gpu, e);
        defer gpa.free(raw);
        const codes = try gpu.alloc(@as(usize, n) * k / 4);
        defer gpu.free(codes);
        const scales = try gpu.alloc(@as(usize, n) * (k / 128) * 2);
        defer gpu.free(scales);
        try gpu.launch(repack_pq2, .{ n, 1, 1 }, .{ 64, 1, 1 }, .{ e.ptr, codes, scales, k });
        const ids = [_]u32{ 0, 9419, 248045, 248319 };
        const idd = try gpu.alloc(ids.len * 4);
        defer gpu.free(idd);
        try gpu.upload(u32, idd, &ids);
        const od = try gpu.alloc(ids.len * k * 4);
        defer gpu.free(od);
        try gpu.launch(try gpu.function("b27_embed_pq2"), .{ ids.len, 5, 1 }, .{ 256, 1, 1 }, .{ idd, codes, scales, signs_dev[0], od });
        const out = try gpa.alloc(f32, ids.len * k);
        defer gpa.free(out);
        try gpu.download(f32, out, od);
        var worst: f64 = 0;
        var v: [5120]f64 = undefined;
        for (ids, 0..) |id, t| {
            for (0..k) |j| v[j] = pq2(raw, k, id, j);
            var b: usize = 0;
            while (b < k) : (b += 1024) hadamard(v[b..][0..1024]);
            for (0..k) |j| worst = @max(worst, @abs(out[t * k + j] - v[j] * signs_host[0][j]) / (@abs(v[j]) + 1e-3));
        }
        report("embed 4 rows", worst, 1e-5);
        // Dequantization to bf16 for prefill.
        const bd = try gpu.alloc(4 * @as(usize, k) * 2);
        defer gpu.free(bd);
        try gpu.launch(try gpu.function("b27_dequant_pq2"), .{ 4, k / 1024, 1 }, .{ 256, 1, 1 }, .{ codes, scales, bd, k, @as(u32, 9419) });
        const bh = try gpa.alloc(u16, 4 * k);
        defer gpa.free(bh);
        try gpu.download(u16, bh, bd);
        var dq_worst: f64 = 0;
        for (0..4) |r| for (0..k) |j| {
            const got: f32 = @bitCast(@as(u32, bh[r * k + j]) << 16);
            const want = pq2(raw, k, 9419 + r, j);
            dq_worst = @max(dq_worst, @abs(got - want) / (@abs(want) + 1e-6));
        };
        report("dequant_pq2 -> bf16 (rows 9419..)", dq_worst, 4e-3);
    }

    // ---- Q8_0 GEMV (MTP ffn_up) and bf16-weight GEMV (ssm_alpha)
    print("Q8_0 / bf16-weight GEMV vs fp64:\n", .{});
    {
        const e = try dev.get("blk.64.ffn_up.weight");
        const k: u32 = @intCast(e.t.ne[0]);
        const n: u32 = @intCast(e.t.ne[1]);
        const raw = try rawBytes(gpa, gpu, e);
        defer gpa.free(raw);
        const qd = try gpu.alloc(@as(usize, n) * k);
        defer gpu.free(qd);
        const sd = try gpu.alloc(@as(usize, n) * (k / 32) * 2);
        defer gpu.free(sd);
        try gpu.launch(repack_q8, .{ n, 1, 1 }, .{ 64, 1, 1 }, .{ e.ptr, qd, sd, k });
        const x = try gpa.alloc(f32, 3 * @as(usize, k));
        defer gpa.free(x);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        const xd = try gpu.alloc(x.len * 4);
        defer gpu.free(xd);
        try gpu.upload(f32, xd, x);
        const yd = try gpu.alloc(3 * @as(usize, n) * 4);
        defer gpu.free(yd);
        try gpu.launch(try gpu.function("b27_gemv_q8_3"), .{ (n + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, .{ xd, qd, sd, yd, n, k });
        const y = try gpa.alloc(f32, 3 * @as(usize, n));
        defer gpa.free(y);
        try gpu.download(f32, y, yd);
        var worst: f64 = 0;
        for ([_]u32{ 0, 5, 9000, n - 1 }) |col| for (0..3) |r| {
            var s: f64 = 0;
            var mag: f64 = 0;
            for (0..k) |j| {
                const p = q8(raw, k, col, j) * x[r * k + j];
                s += p;
                mag += @abs(p);
            }
            worst = @max(worst, @abs(y[r * n + col] - s) / mag);
        };
        report("gemv_q8 m=3 (blk.64.ffn_up)", worst, 1e-6);

        const a = try dev.get("blk.0.ssm_alpha.weight");
        const ka: u32 = @intCast(a.t.ne[0]);
        const na: u32 = @intCast(a.t.ne[1]);
        const araw = try rawBytes(gpa, gpu, a);
        defer gpa.free(araw);
        try gpu.launch(try gpu.function("b27_gemv_bf16_3"), .{ (na + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, .{ xd, a.ptr, yd, na, ka });
        try gpu.download(f32, y[0 .. 3 * na], yd);
        worst = 0;
        for (0..na) |col| for (0..3) |r| {
            var s: f64 = 0;
            var mag: f64 = 0;
            for (0..ka) |j| {
                const w: f32 = @bitCast(@as(u32, std.mem.readInt(u16, araw[(col * ka + j) * 2 ..][0..2], .little)) << 16);
                const p = @as(f64, w) * x[r * ka + j];
                s += p;
                mag += @abs(p);
            }
            worst = @max(worst, @abs(y[r * na + col] - s) / mag);
        };
        report("gemv_bf16 m=3 (blk.0.ssm_alpha)", worst, 1e-6);
    }
    if (failures > 0) {
        print("{d} check(s) failed\n", .{failures});
        return error.CheckFailed;
    }
    print("all checks passed\n", .{});
}

/// Times decode forwards of 1 and 3 rows by stage (synchronizing after each).
fn profile(gpa: Allocator, gpu: *cuda.Gpu, path: []const u8) !void {
    var loaded = try loader.Loaded.load(gpa, gpu, path, 16);
    defer loaded.deinit();
    var model = try loaded.model(gpa, gpu, qwen.max_verify, false);
    defer model.deinit();
    var seq = try qwen.Sequence.init(gpu, loaded.cfg, 512);
    defer seq.deinit();
    const logits = try gpu.alloc(qwen.max_verify * @as(usize, loaded.cfg.vocab) * 4);
    defer gpu.free(logits);
    const ids = [_]u32{ 9419, 11, 220, 3555 };
    {
        // Latency of the small kernels of one DeltaNet layer (t = 1),
        // 200 back-to-back launches each.
        const s = &model.s;
        const l = model.layers[0];
        const c = loaded.cfg;
        const eps = qwen.eps;
        const reps = 200;
        const Case = struct { name: []const u8 };
        _ = Case;
        inline for (.{ "norm_rot", "ab (fused)", "gemv_b", "hist_copy", "gdn_conv", "gdn_qk", "gdn_rule", "gdn_norm_rot", "silu_rot", "gemv_qkv", "gemv_gate" }) |name| {
            try gpu.sync();
            const t0 = util.nowNs();
            for (0..reps) |_| {
                if (comptime std.mem.eql(u8, name, "norm_rot")) {
                    try gpu.launch(model.norm_rot_k, .{ 1, 5, 1 }, .{ 256, 1, 1 }, .{ s.x, s.mlp, s.x2, l.in_norm, s.n, model.signs[0], s.rot, eps, @as(u32, 2) });
                } else if (comptime std.mem.eql(u8, name, "ab (fused)")) {
                    try gpu.launch(model.ab_k[0], .{ 2 * c.v_heads, 1, 1 }, .{ 256, 1, 1 }, .{ s.n, l.a, l.b, s.a, s.b, c.v_heads, c.d_model });
                } else if (comptime std.mem.eql(u8, name, "gemv_b")) {
                    try model.linear.projF32(s.n, .{ .bf16 = l.b }, s.b, 1, c.v_heads, c.d_model);
                } else if (comptime std.mem.eql(u8, name, "hist_copy")) {
                    try gpu.copy(model.hist[0], seq.conv[0], c.convBytes());
                } else if (comptime std.mem.eql(u8, name, "gdn_conv")) {
                    try gpu.launch(model.k.gdn_conv, .{ c.conv_ch / 256, 1, 1 }, .{ 256, 1, 1 }, .{ model.hist[0], l.conv, s.conv, @as(u32, 1) });
                } else if (comptime std.mem.eql(u8, name, "gdn_qk")) {
                    try gpu.launch(model.k.gdn_qk, .{ 1, c.k_heads, 1 }, .{ 128, 1, 1 }, .{ s.conv, s.qn, s.kn });
                } else if (comptime std.mem.eql(u8, name, "gdn_rule")) {
                    try gpu.launch(model.k.gdn_rule_tiled, .{ c.v_heads, 4, 1 }, .{ 256, 1, 1 }, .{ s.qn, s.kn, s.conv, s.a, s.b, l.A_log, l.dt_bias, seq.state[0], @as(u64, 0), s.o, @as(u32, 1), @as(u64, 0), @as(u32, 0) });
                } else if (comptime std.mem.eql(u8, name, "gdn_norm_rot")) {
                    try gpu.launch(model.gdn_norm_rot_k, .{ 1, c.valueDim() / 1024, 1 }, .{ 256, 1, 1 }, .{ s.o, s.z, l.norm, model.signs[1], s.rot, eps, c.v_heads, model.ssm_out_perm, @as(u32, 2) });
                } else if (comptime std.mem.eql(u8, name, "silu_rot")) {
                    try gpu.launch(model.silu_rot_k, .{ 1, c.ffn / 1024, 1 }, .{ 256, 1, 1 }, .{ s.g, s.u, model.signs[2], s.rot, c.ffn, @as(u32, 2) });
                } else if (comptime std.mem.eql(u8, name, "gemv_qkv")) {
                    try model.linear.projF32(s.rot, l.qkv, s.qkv, 1, c.conv_ch, c.d_model);
                } else if (comptime std.mem.eql(u8, name, "gemv_gate")) {
                    try model.linear.projF32(s.rot, l.gate, s.g, 1, c.ffn, c.d_model);
                }
            }
            try gpu.sync();
            print("  {s:<14} {d:7.2} us per launch\n", .{ name, @as(f64, @floatFromInt(util.nowNs() - t0)) * 1e-3 / reps });
        }
    }
    for ([_]u32{ 1, 3 }) |rows| {
        // Unprofiled timing first, then by stage.
        const reps = 20;
        try gpu.sync();
        var t0 = util.nowNs();
        for (0..reps) |_| {
            try model.forward(&seq, ids[0..rows], rows > 1);
            try model.logits(model.out.hidden, rows, logits);
            try model.accept(&seq, rows);
        }
        try gpu.sync();
        const plain = @as(f64, @floatFromInt(util.nowNs() - t0)) * 1e-6 / reps;
        {
            // CPU time to enqueue one forward (no sync inside).
            try gpu.sync();
            var enqueue: u64 = 0;
            for (0..reps) |_| {
                const a0 = util.nowNs();
                try model.forward(&seq, ids[0..rows], rows > 1);
                enqueue += util.nowNs() - a0;
                try gpu.sync();
                try model.accept(&seq, rows);
            }
            print("forward of {d} row(s): enqueue {d:.2} ms of CPU time\n", .{ rows, @as(f64, @floatFromInt(enqueue)) * 1e-6 / reps });
        }
        {
            // The same forwards on a stream with the graph cache, as the
            // engine runs them (the first forward records the graph).
            gpu.stream = try gpu.createStream();
            gpu.pdl = true;
            try model.enableGraphs();
            defer {
                if (model.graphs) |*gc| gc.deinit();
                model.graphs = null;
                gpu.pdl = false;
                gpu.destroyStream(gpu.stream);
                gpu.stream = null;
            }
            try model.forward(&seq, ids[0..rows], rows > 1);
            try model.accept(&seq, rows);
            try gpu.sync();
            t0 = util.nowNs();
            for (0..reps) |_| {
                try model.forward(&seq, ids[0..rows], rows > 1);
                try model.logits(model.out.hidden, rows, logits);
                try model.accept(&seq, rows);
            }
            try gpu.sync();
            print("forward of {d} row(s) with graphs and PDL: {d:.2} ms\n", .{ rows, @as(f64, @floatFromInt(util.nowNs() - t0)) * 1e-6 / reps });
        }
        model.profiling = true;
        model.profile = .{};
        var head_ns: u64 = 0;
        for (0..reps) |_| {
            try model.forward(&seq, ids[0..rows], rows > 1);
            try gpu.sync();
            t0 = util.nowNs();
            try model.logits(model.out.hidden, rows, logits);
            try gpu.sync();
            head_ns += util.nowNs() - t0;
            try model.accept(&seq, rows);
        }
        model.profiling = false;
        print("forward of {d} row(s): {d:.2} ms without syncs; by stage (ms per forward):\n", .{ rows, plain });
        const p = &model.profile;
        for (p.names[0..p.n], p.ns[0..p.n]) |name, ns| print("  {s:<16} {d:7.2}\n", .{ name, @as(f64, @floatFromInt(ns)) * 1e-6 / reps });
        print("  {s:<16} {d:7.2}\n", .{ "output head", @as(f64, @floatFromInt(head_ns)) * 1e-6 / reps });
    }
}

/// DRAM-bound timing of the ternary GEMV: a synthetic weight far larger
/// than the L2 cache.
fn bench(gpa: Allocator, gpu: *cuda.Gpu) !void {
    _ = gpa;
    // Real shapes (rows n of the launch, k), each over 8 separate copies so
    // that consecutive launches do not hit the L2 cache.
    print("model shapes, m=1 (8 copies, rotating):\n", .{});
    for ([_][2]u32{ .{ 2 * 17408, 5120 }, .{ 5120, 17408 }, .{ 10240 + 6144, 5120 }, .{ 5120, 6144 }, .{ 12288 + 2048, 5120 }, .{ 248320, 5120 } }) |shape| {
        const n = shape[0];
        const k = shape[1];
        const code_bytes = @as(usize, n) * k / 4;
        const scale_bytes = @as(usize, n) * (k / 128) * 2;
        var codes: [8]cuda.DevicePtr = undefined;
        var scales: [8]cuda.DevicePtr = undefined;
        for (0..8) |i| {
            codes[i] = try gpu.alloc(code_bytes);
            try gpu.fill32(codes[i], 0x5a5a5a5a, code_bytes / 4);
            scales[i] = try gpu.alloc(scale_bytes);
            try gpu.fill32(scales[i], 0x3c003c00, scale_bytes / 4);
        }
        defer for (0..8) |i| {
            gpu.free(codes[i]);
            gpu.free(scales[i]);
        };
        const x = try gpu.alloc(8 * @as(usize, k) * 4);
        defer gpu.free(x);
        try gpu.fill32(x, 0x3f800000, 8 * @as(usize, k));
        const y = try gpu.alloc(8 * @as(usize, n) * 4);
        defer gpu.free(y);
        inline for ([_]u32{ 1, 2, 3, 4 }) |m| {
        const f = try gpu.function(std.fmt.comptimePrint("b27_gemv_pq2_{d}", .{m}));
        for ([_]u32{ 1, 2, 4 }) |ks| {
            const threads: u32 = 128;
            const grid: u32 = (n * ks + 15) / 16;
            const reps = 64;
            try gpu.sync();
            const t0 = util.nowNs();
            for (0..reps) |r| try gpu.launch(f, .{ grid, 1, 1 }, .{ threads, 1, 1 }, .{ x, k, codes[r % 8], scales[r % 8], y, n, z64, z64, z64, z32, z64, z64, z64, z32, ks });
            try gpu.sync();
            const dt = @as(f64, @floatFromInt(util.nowNs() - t0)) * 1e-9 / reps;
            const bytes = @as(f64, @floatFromInt(code_bytes + scale_bytes));
            print("  ksplit {d} n {d:6} k {d:5} m={d}: {d:6.1} us, {d:3.0} GB/s, {d} blocks\n", .{ ks, n, k, m, dt * 1e6, bytes / dt * 1e-9, grid });
        }
        }
    }
    for ([_][2]u32{ .{ 17408 * 8, 5120 }, .{ 5120 * 8, 17408 } }) |shape| {
        const n = shape[0];
        const k = shape[1];
        const code_bytes = @as(usize, n) * k / 4;
        const codes = try gpu.alloc(code_bytes);
        defer gpu.free(codes);
        try gpu.fill32(codes, 0x5a5a5a5a, code_bytes / 4);
        const scales = try gpu.alloc(@as(usize, n) * (k / 128) * 2);
        defer gpu.free(scales);
        try gpu.fill32(scales, 0x3c003c00, @as(usize, n) * (k / 128) / 2);
        const x = try gpu.alloc(8 * @as(usize, k) * 4);
        defer gpu.free(x);
        try gpu.fill32(x, 0x3f800000, 8 * @as(usize, k));
        const y = try gpu.alloc(8 * @as(usize, n) * 4);
        defer gpu.free(y);
        inline for ([_]u32{ 1, 2, 3, 4, 8 }) |m| {
            const f = try gpu.function(std.fmt.comptimePrint("b27_gemv_pq2_{d}", .{m}));
            const grid: u32 = (n + 31) / 32;
            try gpu.launch(f, .{ grid, 1, 1 }, .{ 256, 1, 1 }, .{ x, k, codes, scales, y, n, z64, z64, z64, z32, z64, z64, z64, z32, @as(u32, 1) });
            try gpu.sync();
            const reps = 20;
            const t0 = util.nowNs();
            for (0..reps) |_| try gpu.launch(f, .{ grid, 1, 1 }, .{ 256, 1, 1 }, .{ x, k, codes, scales, y, n, z64, z64, z64, z32, z64, z64, z64, z32, @as(u32, 1) });
            try gpu.sync();
            const dt = @as(f64, @floatFromInt(util.nowNs() - t0)) * 1e-9 / reps;
            const bytes = @as(f64, @floatFromInt(code_bytes + @as(usize, n) * (k / 128) * 2));
            print("n {d} k {d} m={d}: {d:.0} us, {d:.0} GB/s\n", .{ n, k, m, dt * 1e6, bytes / dt * 1e-9 });
        }
    }
}

/// Compares the tokenizer built from the GGUF metadata with the Hugging Face
/// tokenizer of a Qwen3.5 model directory: token bytes, special flags, merges
/// (through encoding a mixed text) and the added-token matching.
fn tokenizerCheck(gpa: Allocator, gguf_path: [:0]const u8, hf_dir: []const u8) !void {
    const tk = @import("../tokenizer/tokenizer.zig");
    var file = try gguf.File.open(gpa, gguf_path);
    defer file.close();
    var a = try tk.loadQwenFromGguf(gpa, &file);
    defer a.deinit();
    var threaded: std.Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    var b = try tk.Tokenizer.loadQwenFromDir(gpa, threaded.io(), hf_dir);
    defer b.deinit();
    print("tokens: gguf {d}, hf {d}\n", .{ a.vocabSize(), b.vocabSize() });
    if (a.vocabSize() != b.vocabSize()) failures += 1;
    var diff_bytes: usize = 0;
    var diff_special: usize = 0;
    for (0..@min(a.vocabSize(), b.vocabSize())) |i| {
        const id: tk.TokenId = @intCast(i);
        if (!std.mem.eql(u8, a.tokenBytes(id), b.tokenBytes(id))) diff_bytes += 1;
        if (a.special_flags[i] != b.special_flags[i]) diff_special += 1;
    }
    print("token bytes differ: {d}, special flags differ: {d}\n", .{ diff_bytes, diff_special });
    if (diff_bytes + diff_special != 0) failures += 1;
    const texts = [_][]const u8{
        "Hello, world! What's the capital of France?  Answer in one word.\n",
        "<|im_start|>user\nSchreib ein Gedicht über den Herbst. Ärger, Öl, Straße – 1234567 tokens.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n\n# 中文测试 日本語 한국어 emoji 🎉🚀\n<tool_call>\n<function=f>\n</function>\n</tool_call><|fim_prefix|>x",
    };
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for (texts) |text| {
        var ia: std.ArrayList(tk.TokenId) = .empty;
        var ib: std.ArrayList(tk.TokenId) = .empty;
        try a.encodeWithSpecials(arena, text, &ia);
        try b.encodeWithSpecials(arena, text, &ib);
        const same = std.mem.eql(tk.TokenId, ia.items, ib.items);
        if (!same) failures += 1;
        print("encode {d} chars: {d} tokens, {s}\n", .{ text.len, ia.items.len, if (same) "identical" else "DIFFERENT" });
    }
    if (failures > 0) return error.CheckFailed;
    print("tokenizers identical\n", .{});
}

/// One prefill forward of `rows` rows, by stage (synchronizing after each).
fn profilePrefill(gpa: Allocator, gpu: *cuda.Gpu, path: []const u8, rows: u32) !void {
    var loaded = try loader.Loaded.load(gpa, gpu, path, 16);
    defer loaded.deinit();
    var model = try loaded.model(gpa, gpu, rows, false);
    defer model.deinit();
    var seq = try qwen.Sequence.init(gpu, loaded.cfg, 2 * rows + 16);
    defer seq.deinit();
    const ids = try gpa.alloc(u32, rows);
    defer gpa.free(ids);
    for (ids, 0..) |*v, i| v.* = @intCast(1000 + i % 5000);
    // warm-up (cuBLAS), then timed
    try model.forward(&seq, ids, false);
    try model.accept(&seq, rows);
    try gpu.sync();
    const t0 = util.nowNs();
    try model.forward(&seq, ids, false);
    try gpu.sync();
    const plain = @as(f64, @floatFromInt(util.nowNs() - t0)) * 1e-6;
    seq.pending = 0;
    seq.len = rows;
    model.profiling = true;
    model.profile = .{};
    try model.forward(&seq, ids, false);
    model.profiling = false;
    {
        // The DeltaNet kernels of layer 0 alone on this forward's buffers.
        const s = &model.s;
        const l = model.layers[0];
        const c = loaded.cfg;
        const timeIt = struct {
            fn f(g: *cuda.Gpu, comptime name: []const u8, k: cuda.Function, grid: [3]u32, block: [3]u32, args: anytype) !void {
                try g.sync();
                const a0 = util.nowNs();
                for (0..3) |_| try g.launch(k, grid, block, args);
                try g.sync();
                print("  {s:<18} {d:8.2} ms\n", .{ name, @as(f64, @floatFromInt(util.nowNs() - a0)) * 1e-6 / 3 });
            }
        }.f;
        print("DeltaNet kernels of one layer, {d} rows:\n", .{rows});
        try timeIt(gpu, "conv_qk", model.k.gdn_conv_qk, .{ rows, 2 * c.k_heads + c.v_heads, 1 }, .{ 128, 1, 1 }, .{ seq.conv[0], model.hist_big, l.conv, s.conv, s.qn, s.kn, rows });
        try timeIt(gpu, "rule (sequential)", model.k.gdn_rule_tiled, .{ c.v_heads, 4, 1 }, .{ 256, 1, 1 }, .{ s.qn, s.kn, s.conv, s.a, s.b, l.A_log, l.dt_bias, seq.state[0], @as(u64, 0), s.o, rows, @as(u64, 0), @as(u32, 0) });
        try timeIt(gpu, "gdn_norm_rot", model.gdn_norm_rot_k, .{ rows, c.valueDim() / 1024, 1 }, .{ 256, 1, 1 }, .{ s.o, s.z, l.norm, model.signs[1], s.rot, qwen.eps, c.v_heads, model.ssm_out_perm, @as(u32, 1) });
    }
    print("prefill forward of {d} rows: {d:.1} ms; by stage:\n", .{ rows, plain });
    const p = &model.profile;
    for (p.names[0..p.n], p.ns[0..p.n]) |name, ns| print("  {s:<16} {d:8.1} ms\n", .{ name, @as(f64, @floatFromInt(ns)) * 1e-6 });
}
