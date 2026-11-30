//! Qwen3.5-family text models: decoder layers, every fourth one full
//! attention and the others Gated DeltaNet, each followed by a dense SwiGLU
//! MLP. Two members are supported:
//!   - Qwen3.5-9B (safetensors, bf16 weights with optional E4M3 copies;
//!     activations rounded to bf16 like the HF reference);
//!   - Bonsai 2 27B (GGUF qwen35 with Prism ternary PQ2_0 weights; fp32
//!     activations like ggml; every ternary projection takes its input
//!     multiplied by a sign vector and Hadamard-transformed per 1024).
const std = @import("std");
const cuda = @import("../cuda.zig");
const util = @import("../util.zig");
const safetensors = @import("../safetensors.zig");
const gguf = @import("../gguf.zig");
const graphs = @import("graphs.zig");
const Weights = @import("../model/weights.zig").Weights;
const Linear = @import("../model/linear.zig").Linear;
const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;

pub const eps: f32 = 1e-6;
/// Rows a verification forward may have; its DeltaNet states can be rolled
/// back to any of them.
pub const max_verify = 8;

/// Dimensions common to every supported model (fixed in kernels/qwen.cu).
pub const head_dim = 256;
const hd = 128;
pub const gdn_state_per_head = hd * hd * 4;
/// State columns per block of gdn_rule_tiled (QW_RCOLS in kernels/qwen.cu).
const rule_cols = 32;
/// Dynamic shared memory of the attn_prefill kernel (QWA_SMEM in kernels/qwen.cu).
pub const attn_prefill_smem = (64 * 264 + 32 * 264 + 256 * 40) * 2;
/// Dynamic shared memory of attn_prefill2 (QWA2_SMEM).
pub const attn_prefill2_smem = 2 * 32 * 264 * 2;

/// Upper bounds over the supported models, for fixed-size per-layer arrays.
pub const max_layers = 64;
pub const max_attn_layers = max_layers / 4;
pub const max_gdn_layers = max_layers - max_attn_layers;

/// Dimensions of one model of the family. Each needs its own instance of
/// kernels/qwen_dims.cuh, whose kernels carry `prefix`.
pub const Config = struct {
    prefix: []const u8,
    d_model: u32,
    n_layers: u32,
    vocab: u32,
    ffn: u32,
    attn_heads: u32,
    kv_heads: u32,
    /// DeltaNet conv channels: q | k | v.
    conv_ch: u32,
    k_heads: u32,
    v_heads: u32,
    /// Bytes per activation: 2 (bf16) or 4 (fp32).
    act_bytes: u32 = 2,
    /// Ternary rotated weights (Bonsai): projections take Hadamard-rotated inputs.
    ternary: bool = false,

    pub fn qProjWidth(c: Config) u32 {
        return c.attn_heads * head_dim * 2;
    }
    pub fn kvWidth(c: Config) u32 {
        return c.kv_heads * head_dim;
    }
    pub fn rowBytes(c: Config) u32 {
        return c.d_model * c.act_bytes;
    }
    /// Width of the attention output (input of o_proj).
    pub fn attnOut(c: Config) u32 {
        return c.attn_heads * head_dim;
    }
    /// Width of the DeltaNet value / output-gate projection.
    pub fn valueDim(c: Config) u32 {
        return c.v_heads * hd;
    }
    /// Bytes of one DeltaNet layer's recurrent state.
    pub fn stateBytes(c: Config) usize {
        return @as(usize, c.v_heads) * gdn_state_per_head;
    }
    /// Bytes of one DeltaNet layer's conv history (inputs of the last 3 positions).
    pub fn convBytes(c: Config) usize {
        return 3 * @as(usize, c.conv_ch) * c.act_bytes;
    }
    pub fn attnLayers(c: Config) u32 {
        return c.n_layers / 4;
    }
    pub fn gdnLayers(c: Config) u32 {
        return c.n_layers - c.n_layers / 4;
    }
};

pub const qwen35_9b: Config = .{
    .prefix = "qwen_",
    .d_model = 4096,
    .n_layers = 32,
    .vocab = 248320,
    .ffn = 12288,
    .attn_heads = 16,
    .kv_heads = 4,
    .conv_ch = 8192,
    .k_heads = 16,
    .v_heads = 32,
};

pub const bonsai_27b: Config = .{
    .prefix = "b27_",
    .d_model = 5120,
    .n_layers = 64,
    .vocab = 248320,
    .ffn = 17408,
    .attn_heads = 24,
    .kv_heads = 4,
    .conv_ch = 10240,
    .k_heads = 16,
    .v_heads = 48,
    .act_bytes = 4,
    .ternary = true,
};

pub fn isAttention(layer: usize) bool {
    return layer % 4 == 3;
}

/// Index of a layer among the layers of its kind.
fn kindIndex(layer: usize) usize {
    return if (isAttention(layer)) layer / 4 else layer - layer / 4;
}

/// Tensors of all shards of a checkpoint, each copied into device memory at
/// a 256-byte aligned address (file offsets are arbitrary, kernels use
/// 16-byte vector loads).
pub const Checkpoint = struct {
    gpa: Allocator,
    gpu: *const cuda.Gpu,
    arena: std.heap.ArenaAllocator,
    device: DevicePtr,
    total: u64,
    tensors: std.StringHashMapUnmanaged(DevicePtr),

    /// Loads every tensor of `model_dir/model.safetensors-*` except the vision tower.
    pub fn load(gpa: Allocator, gpu: *const cuda.Gpu, model_dir: []const u8, threads: usize) !Checkpoint {
        var self: Checkpoint = .{ .gpa = gpa, .gpu = gpu, .arena = .init(gpa), .device = 0, .total = 0, .tensors = .empty };
        errdefer self.arena.deinit();
        const arena = self.arena.allocator();
        var shards: std.ArrayList([:0]u8) = .empty;
        var i: usize = 1;
        while (true) : (i += 1) {
            var found: ?[:0]u8 = null;
            for (2..9) |n| {
                const name = try std.fmt.allocPrintSentinel(arena, "{s}/model.safetensors-{d:0>5}-of-{d:0>5}.safetensors", .{ model_dir, i, n }, 0);
                if (std.c.access(name.ptr, 0) == 0) {
                    found = name;
                    break;
                }
            }
            try shards.append(arena, found orelse break);
        }
        if (shards.items.len == 0) return error.NoCheckpointShards;

        // Size the device buffer from the headers first.
        const files = try arena.alloc(safetensors.File, shards.items.len);
        for (shards.items, files) |name, *f| f.* = try safetensors.File.open(gpa, name);
        defer for (files) |*f| f.close();
        for (files) |*f| {
            var it = f.tensors.iterator();
            while (it.next()) |e| {
                if (!wanted(e.key_ptr.*)) continue;
                self.total += std.mem.alignForward(u64, e.value_ptr.bytes(), 256);
            }
        }
        self.device = try gpu.alloc(self.total);
        errdefer gpu.free(self.device);
        var off: u64 = 0;
        for (files) |*f| {
            var w = try Weights.load(gpa, gpu, f, {}, struct {
                fn want(_: void, n: []const u8) bool {
                    return wanted(n);
                }
            }.want, threads);
            defer w.deinit();
            var it = f.tensors.iterator();
            while (it.next()) |e| {
                if (!wanted(e.key_ptr.*)) continue;
                const t = try w.get(e.key_ptr.*);
                const dst = self.device + off;
                try gpu.upload(u8, dst, t.bytes);
                try self.tensors.put(arena, try arena.dupe(u8, e.key_ptr.*), dst);
                off += std.mem.alignForward(u64, t.bytes.len, 256);
            }
        }
        return self;
    }

    fn wanted(name: []const u8) bool {
        return !std.mem.startsWith(u8, name, "model.visual.");
    }

    pub fn deinit(self: *Checkpoint) void {
        self.gpu.free(self.device);
        self.arena.deinit();
    }

    pub fn get(self: *const Checkpoint, name: []const u8) !DevicePtr {
        return self.tensors.get(name) orelse {
            std.log.err("tensor '{s}' is missing from the checkpoint", .{name});
            return error.MissingTensor;
        };
    }

    pub fn getFmt(self: *const Checkpoint, comptime fmt: []const u8, args: anytype) !DevicePtr {
        var buf: [256]u8 = undefined;
        return self.get(try std.fmt.bufPrint(&buf, fmt, args));
    }

    pub fn bytes(self: *const Checkpoint) u64 {
        return self.total;
    }
};

pub const Kernels = struct {
    embed: cuda.Function,
    add_rmsnorm: cuda.Function,
    silu_mul: cuda.Function,
    attn_prep: cuda.Function,
    attn: cuda.Function,
    attn_combine: cuda.Function,
    gdn_conv: cuda.Function,
    gdn_conv_commit: cuda.Function,
    gdn_qk: cuda.Function,
    gdn_conv_qk: cuda.Function,
    gdn_rule: cuda.Function,
    gdn_rule_tiled: cuda.Function,
    attn_prefill: cuda.Function,
    attn_prefill2: cuda.Function,
    gdn_norm: cuda.Function,
    concat2: cuda.Function,
};

/// A projection weight [n, k]:
///   .bf16: bf16 at `bf16`, optionally with an E4M3 copy (q, fp32 scale per 128);
///   .pq2: ternary codes at `q` (k / 4 bytes per row), fp16 scale per 128;
///   .q8: int8 at `q`, fp16 scale per 32.
pub const Weight = struct {
    kind: Kind = .bf16,
    bf16: DevicePtr = 0,
    /// 0 when there is no E4M3 copy (.bf16).
    q: DevicePtr = 0,
    scales: DevicePtr = 0,

    pub const Kind = enum { bf16, pq2, q8 };

    fn plain(w: DevicePtr) Weight {
        return .{ .bf16 = w };
    }

    fn fromGguf(e: gguf.DeviceTensors.Entry) !Weight {
        return switch (e.t.type) {
            .BF16 => .{ .bf16 = e.ptr },
            .PQ2_0 => .{ .kind = .pq2, .q = e.ptr, .scales = e.scales },
            .Q8_0 => .{ .kind = .q8, .q = e.ptr, .scales = e.scales },
            else => error.UnsupportedWeightType,
        };
    }
};
pub const Fp8Weight = Weight;

pub const Matmul = struct {
    gpu: *cuda.Gpu,
    linear: Linear,
    blas: @import("../cublas.zig").Blas,
    gemv: [8]cuda.Function,
    gemv_fp8: [8]cuda.Function,
    quant_fp8: cuda.Function,
    // fp32-activation products (kernels/bonsai.cu)
    gemv_pq2: [8]cuda.Function,
    /// The same with int8 activations (B27_OUT_Q8), used when pq2_q8.
    gemv_pq2_i8: [8]cuda.Function,
    /// Ternary decode products take int8 activations like ggml (q8_1 per 32
    /// values) instead of fp32.
    pq2_q8: bool = false,
    gemv_q8: [8]cuda.Function,
    gemv_bf16f: [8]cuda.Function,
    dequant_pq2: cuda.Function,
    /// Tensor-core product with PQ2 weights decoded per tile (prefill).
    gemm_pq2: cuda.Function,
    dequant_q8: cuda.Function,
    to_bf16: cuda.Function,
    /// bf16 copy of one dequantized weight for products of more than 8 rows.
    deq: DevicePtr = 0,
    deq_elems: usize = 0,
    /// bf16 copy of fp32 activations for those products.
    xb: DevicePtr = 0,
    xb_elems: usize = 0,

    fn init(gpu: *cuda.Gpu) !Matmul {
        var self: Matmul = .{
            .gpu = gpu,
            .linear = try Linear.init(gpu),
            .blas = try @import("../cublas.zig").Blas.init(),
            .gemv = undefined,
            .gemv_fp8 = undefined,
            .quant_fp8 = undefined,
            .gemv_pq2 = undefined,
            .gemv_pq2_i8 = undefined,
            .gemv_q8 = undefined,
            .gemv_bf16f = undefined,
            .dequant_pq2 = try gpu.function("b27_dequant_pq2"),
            .gemm_pq2 = try gpu.function("b27_gemm_pq2"),
            .dequant_q8 = try gpu.function("b27_dequant_q8"),
            .to_bf16 = try gpu.function("b27_to_bf16"),
        };
        inline for (0..8) |i| {
            self.gemv[i] = try gpu.function(std.fmt.comptimePrint("qwen_gemv{d}", .{i + 1}));
            self.gemv_fp8[i] = try gpu.function(std.fmt.comptimePrint("qwen_gemv_fp8_{d}", .{i + 1}));
            self.gemv_pq2[i] = try gpu.function(std.fmt.comptimePrint("b27_gemv_pq2_{d}", .{i + 1}));
            self.gemv_pq2_i8[i] = try gpu.function(std.fmt.comptimePrint("b27_gemv_pq2_i8_{d}", .{i + 1}));
            self.gemv_q8[i] = try gpu.function(std.fmt.comptimePrint("b27_gemv_q8_{d}", .{i + 1}));
            self.gemv_bf16f[i] = try gpu.function(std.fmt.comptimePrint("b27_gemv_bf16_{d}", .{i + 1}));
        }
        self.quant_fp8 = try gpu.function("qwen_quant_fp8");
        try gpu.setMaxDynamicShared(self.gemm_pq2, gemm_pq2_smem);
        return self;
    }

    /// Dynamic shared memory of b27_gemm_pq2 (B27G_SMEM in kernels/bonsai.cu).
    const gemm_pq2_smem = 2 * (128 * 72 * 2 + 128 * 16);
    /// PQ2 products of more rows than this dequantize the weight for cuBLAS,
    /// which is faster at that size; fewer use b27_gemm_pq2.
    const gemm_pq2_max_rows = 3072;

    fn deinit(self: *Matmul) void {
        if (self.deq != 0) self.gpu.free(self.deq);
        if (self.xb != 0) self.gpu.free(self.xb);
    }

    /// Scratch for fp32-activation products of more than 8 rows.
    fn reserveF32(self: *Matmul, weight_elems: usize, act_elems: usize) !void {
        self.deq = try self.gpu.alloc(weight_elems * 2);
        self.deq_elems = weight_elems;
        self.xb = try self.gpu.alloc(act_elems * 2);
        self.xb_elems = act_elems;
    }

    pub const Seg = struct { w: Weight, y: DevicePtr, n: u32 };

    /// Bytes per input row of a decode product with `w`: rotated inputs of
    /// PQ2 weights are int8 rows with scales when pq2_q8, else fp32.
    fn inRowBytes(self: *const Matmul, w: Weight, k: u32) u64 {
        if (w.kind == .pq2 and self.pq2_q8) return k + k / 16;
        return @as(u64, k) * 4;
    }

    /// Products of up to three PQ2 weights with the same rotated input (fp32
    /// lane order, at most 8 rows) in one launch.
    fn projPq2(self: *Matmul, x: DevicePtr, segs: []const Seg, m: u32, k: u32) !void {
        var a: [3]Seg = @splat(.{ .w = .{}, .y = 0, .n = 0 });
        var cols: u32 = 0;
        for (segs, 0..) |sg, i| {
            if (sg.w.kind != .pq2 or sg.n % 4 != 0) return error.BadSegment;
            a[i] = sg;
            cols += sg.n;
        }
        // Blocks of 4 warps. Narrow products (down, ssm_out, o: n = 5120 with
        // long rows) split k over the 4 warps of a block so that enough warps
        // stream weights; the choice depends only on the shape, so a row's
        // result does not depend on m.
        // (k-split launches hold one weight whose columns fill whole blocks:
        // the kernel's block-wide reduction needs every warp to take part.)
        // Two warps per column group measured best over 1..4 rows.
        const want: u32 = 2;
        const ksplit: u32 = if (cols <= 8192 and segs.len == 1 and cols % (4 * 4 / want) == 0) want else 1;
        const per_block: u32 = 4 * 4 / ksplit;
        const f = if (self.pq2_q8) self.gemv_pq2_i8[m - 1] else self.gemv_pq2[m - 1];
        try self.gpu.launch(f, .{ (cols + per_block - 1) / per_block, 1, 1 }, .{ 128, 1, 1 }, .{
            x, k, a[0].w.q, a[0].w.scales, a[0].y, a[0].n, a[1].w.q, a[1].w.scales, a[1].y, a[1].n, a[2].w.q, a[2].w.scales, a[2].y, a[2].n, ksplit,
        });
    }

    /// Several products with the same input: one launch for PQ2 weights and
    /// up to 8 rows, else one product after the other.
    pub fn projF32Multi(self: *Matmul, x: DevicePtr, segs: []const Seg, m: u32, k: u32) !void {
        if (m == 0) return;
        if (m <= 8 and segs.len <= 3) {
            var all_pq2 = true;
            for (segs) |sg| all_pq2 = all_pq2 and sg.w.kind == .pq2;
            if (all_pq2) return self.projPq2(x, segs, m, k);
        }
        if (m > 8 and m <= gemv_rows) {
            var r: u32 = 0;
            while (r < m) : (r += 8) {
                const b = @min(8, m - r);
                var moved: [3]Seg = undefined;
                for (segs, 0..) |sg, i| moved[i] = .{ .w = sg.w, .y = sg.y + @as(u64, r) * sg.n * 4, .n = sg.n };
                try self.projF32Multi(x + @as(u64, r) * self.inRowBytes(segs[0].w, k), moved[0..segs.len], b, k);
            }
            return;
        }
        for (segs) |sg| try self.projF32(x, sg.w, sg.y, m, sg.n, k);
    }

    /// Products of up to this many rows run on the decode kernels.
    pub const gemv_rows = 32;

    /// y (fp32 [m, n]) = x[m, k] . w[n, k]^T for fp32-activation models.
    /// For a .pq2 weight x is the rotated input from Model.rot (fp32 in lane
    /// order for m <= gemv_rows, bf16 for more rows); otherwise plain fp32.
    pub fn projF32(self: *Matmul, x: DevicePtr, w: Weight, y: DevicePtr, m: u32, n: u32, k: u32) !void {
        if (m == 0) return;
        const gpu = self.gpu;
        const warps = 8;
        if (m > 8 and m <= gemv_rows) {
            // Below the size where dequantizing the weight pays off: the
            // decode kernel on blocks of 8 rows.
            var r: u32 = 0;
            while (r < m) : (r += 8) {
                const b = @min(8, m - r);
                try self.projF32(x + @as(u64, r) * self.inRowBytes(w, k), w, y + @as(u64, r) * n * 4, b, n, k);
            }
            return;
        }
        if (m <= 8) return switch (w.kind) {
            .pq2 => self.projPq2(x, &.{.{ .w = w, .y = y, .n = n }}, m, k),
            .q8 => gpu.launch(self.gemv_q8[m - 1], .{ (n + warps - 1) / warps, 1, 1 }, .{ warps * 32, 1, 1 }, .{ x, w.q, w.scales, y, n, k }),
            .bf16 => gpu.launch(self.gemv_bf16f[m - 1], .{ (n + warps - 1) / warps, 1, 1 }, .{ warps * 32, 1, 1 }, .{ x, w.bf16, y, n, k }),
        };
        var xin = x;
        if (w.kind != .pq2) {
            const elems = @as(usize, m) * k;
            if (elems > self.xb_elems) return error.ScratchTooSmall;
            try gpu.launch(self.to_bf16, .{ @intCast((elems + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, .{ x, self.xb, @as(u64, elems) });
            xin = self.xb;
        }
        if (w.kind == .pq2 and m <= gemm_pq2_max_rows and n % 128 == 0 and k % 128 == 0) {
            return gpu.launchShared(self.gemm_pq2, .{ n / 128, (m + 127) / 128, 1 }, .{ 256, 1, 1 }, gemm_pq2_smem, .{ x, w.q, w.scales, y, m, n, k });
        }
        var wb = w.bf16;
        if (w.kind != .bf16) {
            if (@as(usize, n) * k > self.deq_elems) return error.ScratchTooSmall;
            switch (w.kind) {
                .pq2 => try gpu.launch(self.dequant_pq2, .{ n, k / 1024, 1 }, .{ 256, 1, 1 }, .{ w.q, w.scales, self.deq, k, @as(u32, 0) }),
                .q8 => try gpu.launch(self.dequant_q8, .{ n, k / 1024, 1 }, .{ 256, 1, 1 }, .{ w.q, w.scales, self.deq, k }),
                .bf16 => unreachable,
            }
            wb = self.deq;
        }
        try self.run(xin, wb, y, m, n, k, .f32);
    }

    /// E4M3 copy of a bf16 weight [n, k] with one fp32 scale per 128 k.
    pub fn quantizeFp8(self: *const Matmul, w: DevicePtr, n: u32, k: u32) !Fp8Weight {
        const q = try self.gpu.alloc(@as(usize, n) * k);
        const sc = try self.gpu.alloc(@as(usize, n) * (k / 128) * 4);
        try self.gpu.launch(self.quant_fp8, .{ n, 1, 1 }, .{ 128, 1, 1 }, .{ w, q, sc, k });
        return .{ .bf16 = w, .q = q, .scales = sc };
    }

    /// Like `run`, with the E4M3 copy for up to 8 rows and the bf16 original otherwise.
    pub fn runFp8(self: *const Matmul, x: DevicePtr, w: Fp8Weight, y: DevicePtr, m: u32, n: u32, k: u32, out: @import("../model/linear.zig").Output) !void {
        if (m == 0) return;
        if (m > 8 or w.q == 0) return self.run(x, w.bf16, y, m, n, k, out);
        const warps = 8;
        try self.gpu.launch(self.gemv_fp8[m - 1], .{ (n + warps - 1) / warps, 1, 1 }, .{ warps * 32, 1, 1 }, .{ x, w.q, w.scales, y, n, k, @as(u32, @intFromBool(out == .f32)) });
    }

    /// y[m, n] = x[m, k] . w[n, k]^T
    pub fn run(self: *const Matmul, x: DevicePtr, w: DevicePtr, y: DevicePtr, m: u32, n: u32, k: u32, out: @import("../model/linear.zig").Output) !void {
        if (m == 0) return;
        // cuBLAS picks slow kernels for very narrow outputs.
        if (m > 8) return if (n <= 64) self.linear.run(x, w, y, m, n, k, out) else self.blas.gemm(x, w, y, m, n, k, out == .f32);
        const warps = 8;
        try self.gpu.launch(self.gemv[m - 1], .{ (n + warps - 1) / warps, 1, 1 }, .{ warps * 32, 1, 1 }, .{ x, w, y, n, k, @as(u32, @intFromBool(out == .f32)) });
    }
};

const Layer = struct {
    in_norm: DevicePtr,
    post_norm: DevicePtr,
    // Bonsai: a / b are bf16 weights with fp32 inputs (Weight form).
    gate: Fp8Weight,
    up: Fp8Weight,
    down: Fp8Weight,
    // full attention
    q: Fp8Weight = .{},
    k: Fp8Weight = .{},
    v: Fp8Weight = .{},
    o: Fp8Weight = .{},
    q_norm: DevicePtr = 0,
    k_norm: DevicePtr = 0,
    // Gated DeltaNet
    qkv: Fp8Weight = .{},
    z: Fp8Weight = .{},
    a: DevicePtr = 0,
    b: DevicePtr = 0,
    conv: DevicePtr = 0,
    A_log: DevicePtr = 0,
    dt_bias: DevicePtr = 0,
    norm: DevicePtr = 0,
    out: Fp8Weight = .{},
};

/// Per-sequence state: KV caches of the attention layers (indexed by
/// position, so valid for every prefix), and the recurrent state plus conv
/// history of the DeltaNet layers (valid only at `len`).
pub const Sequence = struct {
    gpu: *cuda.Gpu,
    cfg: Config,
    /// Committed positions.
    len: u32 = 0,
    /// Rows of the last forward that are not yet accepted.
    pending: u32 = 0,
    snapshots_taken: bool = false,
    capacity: u32,
    k_cache: [max_attn_layers]DevicePtr,
    v_cache: [max_attn_layers]DevicePtr,
    state: [max_gdn_layers]DevicePtr,
    conv: [max_gdn_layers]DevicePtr,

    pub fn init(gpu: *cuda.Gpu, cfg: Config, capacity: u32) !Sequence {
        var self: Sequence = .{ .gpu = gpu, .cfg = cfg, .capacity = 0, .k_cache = @splat(0), .v_cache = @splat(0), .state = @splat(0), .conv = @splat(0) };
        errdefer self.deinit();
        for (0..cfg.gdnLayers()) |i| {
            self.state[i] = try gpu.alloc(cfg.stateBytes());
            try gpu.fill32(self.state[i], 0, cfg.stateBytes() / 4);
            self.conv[i] = try gpu.alloc(cfg.convBytes());
            try gpu.fill32(self.conv[i], 0, cfg.convBytes() / 4);
        }
        try self.reserve(capacity);
        return self;
    }

    pub fn deinit(self: *Sequence) void {
        for (self.k_cache ++ self.v_cache ++ self.state ++ self.conv) |p| if (p != 0) self.gpu.free(p);
    }

    /// Makes room for `capacity` positions, keeping the committed KV entries.
    pub fn reserve(self: *Sequence, capacity: u32) !void {
        if (capacity <= self.capacity) return;
        const kvw = self.cfg.kvWidth();
        const size = @as(usize, capacity) * kvw * 2;
        const keep = @as(usize, self.len) * kvw * 2;
        for (0..self.cfg.attnLayers()) |i| {
            const k = try self.gpu.alloc(size);
            errdefer self.gpu.free(k);
            const v = try self.gpu.alloc(size);
            if (self.k_cache[i] != 0) {
                if (keep > 0) {
                    try self.gpu.copy(k, self.k_cache[i], keep);
                    try self.gpu.copy(v, self.v_cache[i], keep);
                }
                self.gpu.free(self.k_cache[i]);
                self.gpu.free(self.v_cache[i]);
            }
            self.k_cache[i] = k;
            self.v_cache[i] = v;
        }
        self.capacity = capacity;
    }

    /// Device bytes held by the sequence.
    pub fn bytes(self: *const Sequence) usize {
        const c = self.cfg;
        return c.gdnLayers() * (c.stateBytes() + c.convBytes()) + 2 * c.attnLayers() * @as(usize, self.capacity) * c.kvWidth() * 2;
    }
};

/// Results of the last forward, valid until the next one.
pub const Output = struct {
    /// bf16 [t, D]: final-norm output, input of the output head.
    hidden: DevicePtr,
    /// bf16 [t, D]: residual stream after the last layer (before the final norm).
    residual: DevicePtr,
};

const Scratch = struct {
    ids: DevicePtr,
    /// Device copies of the first position of a decode forward: [0] target,
    /// [1] MTP head (read by the attention kernels during graph replays).
    pos: DevicePtr,
    x: DevicePtr,
    /// Second residual row buffer (ternary models alternate between x and x2).
    x2: DevicePtr,
    n: DevicePtr,
    mix: DevicePtr,
    mlp: DevicePtr,
    hidden: DevicePtr,
    qkv: DevicePtr,
    z: DevicePtr,
    a: DevicePtr,
    b: DevicePtr,
    conv: DevicePtr,
    qn: DevicePtr,
    kn: DevicePtr,
    o: DevicePtr,
    gn: DevicePtr,
    qp: DevicePtr,
    kp: DevicePtr,
    vp: DevicePtr,
    q: DevicePtr,
    gate: DevicePtr,
    ao: DevicePtr,
    part_o: DevicePtr,
    part_ml: DevicePtr,
    g: DevicePtr,
    u: DevicePtr,
    act: DevicePtr,
    /// Rotated projection input (ternary models).
    rot: DevicePtr,
};

pub const Model = struct {
    gpa: Allocator,
    gpu: *cuda.Gpu,
    k: Kernels,
    linear: Matmul,
    max_rows: u32,
    max_parts: u32,
    cfg: Config,
    layers: [max_layers]Layer,
    embed: DevicePtr,
    final_norm: DevicePtr,
    lm_head: DevicePtr,
    /// E4M3 copy of the output head (FP8 mode), else .q == 0; the ternary
    /// head of a ternary model.
    lm_head8: Fp8Weight,
    fp8: bool,
    // ternary models
    /// Embedding table (rotated basis) and kernels of the rotation.
    embed_w: Weight = .{},
    rotate_k: cuda.Function = null,
    embed_pq2_k: cuda.Function = null,
    norm_rot_k: cuda.Function = null,
    /// DeltaNet alpha / beta projections of 1..8 rows (b27_ab_M).
    ab_k: [8]cuda.Function = @splat(null),
    silu_rot_k: cuda.Function = null,
    gdn_norm_rot_k: cuda.Function = null,
    /// Hadamard sign vectors per input width (fp32 on the device).
    sign_widths: [4]u32 = @splat(0),
    signs: [4]DevicePtr = @splat(0),
    /// Value heads per key head: the DeltaNet output is reordered from tiled
    /// to grouped before ssm_out (1: no reordering).
    ssm_out_perm: u32 = 1,
    s: Scratch,
    scratch_base: DevicePtr,
    /// Per DeltaNet layer: conv inputs of a decode / verification forward
    /// after the 3 before it, [3 + max_verify][conv_ch]. After a larger
    /// (prefill) forward, rows 0..3 hold the conv history at its end.
    hist: [max_gdn_layers]DevicePtr,
    /// Conv inputs of a prefill forward, [3 + max_rows][conv_ch], shared by
    /// the layers (they run one after the other).
    hist_big: DevicePtr = 0,
    /// Per DeltaNet layer: conv history after the first `cut_row` rows of
    /// the last forward (with cut_state).
    cut_conv: [max_gdn_layers]DevicePtr = @splat(0),
    /// Per DeltaNet layer: states after each verification row but the last.
    snap: [max_gdn_layers]DevicePtr,
    /// Per DeltaNet layer: state after the first `cut_row` rows of the last
    /// forward (when cut_row is set), for prefix-cache snapshots inside a chunk.
    cut_state: [max_gdn_layers]DevicePtr,
    /// Rows after which `forward` captures `cut_state`; 0 = none.
    cut_row: u32 = 0,
    out: Output,
    /// Debugging aid: every forward writes its per-layer tensors there.
    dump_dir: ?[]const u8 = null,
    /// Use the simple one-block-per-head DeltaNet kernel (reference for tests).
    gdn_tiled: bool = false,
    /// Debugging aid: synchronize and log after every stage.
    trace_sync: bool = false,
    /// Use the first prefill attention kernel (reference for tests).
    old_attn_prefill: bool = false,
    /// Profiling aid: synchronize after every stage and add its time to
    /// `profile` (by the name of the stage's dump point).
    profiling: bool = false,
    profile: Profile = .{},
    profile_t: u64 = 0,
    /// The token ids are already in s.ids (graph capture: no host upload).
    ids_on_device: bool = false,
    /// Decode steps replayed as CUDA graphs (see enableGraphs).
    graphs: ?graphs.Cache = null,

    fn initCommon(gpa: Allocator, gpu: *cuda.Gpu, cfg: Config, max_rows: u32) !Model {
        var self: Model = .{
            .gpa = gpa,
            .gpu = gpu,
            .k = undefined,
            .linear = try Matmul.init(gpu),
            .max_rows = max_rows,
            .max_parts = 0,
            .cfg = cfg,
            .layers = undefined,
            .embed = 0,
            .final_norm = 0,
            .lm_head = 0,
            .lm_head8 = .{},
            .fp8 = false,
            .s = undefined,
            .scratch_base = 0,
            .hist = @splat(0),
            .snap = @splat(0),
            .cut_state = @splat(0),
            .out = undefined,
        };
        self.trace_sync = std.c.getenv("QWEN_TRACE") != null;
        self.old_attn_prefill = std.c.getenv("QWEN_OLD_ATTN") != null;
        inline for (@typeInfo(Kernels).@"struct".field_names) |name| {
            var buf: [64]u8 = undefined;
            const full = try std.fmt.bufPrintSentinel(&buf, "{s}{s}", .{ cfg.prefix, name }, 0);
            @field(self.k, name) = try gpu.functionNamed(full);
        }
        try gpu.setMaxDynamicShared(self.k.attn_prefill, attn_prefill_smem);
        try gpu.setMaxDynamicShared(self.k.attn_prefill2, attn_prefill2_smem);
        return self;
    }

    /// Qwen3.5-9B from a safetensors checkpoint.
    pub fn init(gpa: Allocator, gpu: *cuda.Gpu, ck: *const Checkpoint, cfg: Config, max_rows: u32, fp8: bool) !Model {
        var self = try initCommon(gpa, gpu, cfg, max_rows);
        const d_model = cfg.d_model;
        const ffn = cfg.ffn;
        const conv_ch = cfg.conv_ch;
        const q_proj_width = cfg.qProjWidth();
        const kv_width = cfg.kvWidth();
        const p = "model.language_model.";
        self.embed = try ck.get(p ++ "embed_tokens.weight");
        self.final_norm = try ck.get(p ++ "norm.weight");
        self.lm_head = try ck.get("lm_head.weight");
        self.lm_head8 = .plain(self.lm_head);
        self.fp8 = fp8;
        for (self.layers[0..cfg.n_layers], 0..) |*l, i| {
            l.* = .{
                .in_norm = try ck.getFmt(p ++ "layers.{d}.input_layernorm.weight", .{i}),
                .post_norm = try ck.getFmt(p ++ "layers.{d}.post_attention_layernorm.weight", .{i}),
                .gate = .plain(try ck.getFmt(p ++ "layers.{d}.mlp.gate_proj.weight", .{i})),
                .up = .plain(try ck.getFmt(p ++ "layers.{d}.mlp.up_proj.weight", .{i})),
                .down = .plain(try ck.getFmt(p ++ "layers.{d}.mlp.down_proj.weight", .{i})),
            };
            if (isAttention(i)) {
                l.q = .plain(try ck.getFmt(p ++ "layers.{d}.self_attn.q_proj.weight", .{i}));
                l.k = .plain(try ck.getFmt(p ++ "layers.{d}.self_attn.k_proj.weight", .{i}));
                l.v = .plain(try ck.getFmt(p ++ "layers.{d}.self_attn.v_proj.weight", .{i}));
                l.o = .plain(try ck.getFmt(p ++ "layers.{d}.self_attn.o_proj.weight", .{i}));
                l.q_norm = try ck.getFmt(p ++ "layers.{d}.self_attn.q_norm.weight", .{i});
                l.k_norm = try ck.getFmt(p ++ "layers.{d}.self_attn.k_norm.weight", .{i});
            } else {
                l.qkv = .plain(try ck.getFmt(p ++ "layers.{d}.linear_attn.in_proj_qkv.weight", .{i}));
                l.z = .plain(try ck.getFmt(p ++ "layers.{d}.linear_attn.in_proj_z.weight", .{i}));
                l.a = try ck.getFmt(p ++ "layers.{d}.linear_attn.in_proj_a.weight", .{i});
                l.b = try ck.getFmt(p ++ "layers.{d}.linear_attn.in_proj_b.weight", .{i});
                l.conv = try ck.getFmt(p ++ "layers.{d}.linear_attn.conv1d.weight", .{i});
                l.A_log = try ck.getFmt(p ++ "layers.{d}.linear_attn.A_log", .{i});
                l.dt_bias = try ck.getFmt(p ++ "layers.{d}.linear_attn.dt_bias", .{i});
                l.norm = try ck.getFmt(p ++ "layers.{d}.linear_attn.norm.weight", .{i});
                l.out = .plain(try ck.getFmt(p ++ "layers.{d}.linear_attn.out_proj.weight", .{i}));
            }
        }

        if (fp8) {
            // E4M3 copies of every large projection for the decode path;
            // prefill keeps using the bf16 originals.
            const mm = &self.linear;
            for (self.layers[0..cfg.n_layers], 0..) |*l, i| {
                l.gate = try mm.quantizeFp8(l.gate.bf16, ffn, d_model);
                l.up = try mm.quantizeFp8(l.up.bf16, ffn, d_model);
                l.down = try mm.quantizeFp8(l.down.bf16, d_model, ffn);
                if (isAttention(i)) {
                    l.q = try mm.quantizeFp8(l.q.bf16, q_proj_width, d_model);
                    l.k = try mm.quantizeFp8(l.k.bf16, kv_width, d_model);
                    l.v = try mm.quantizeFp8(l.v.bf16, kv_width, d_model);
                    l.o = try mm.quantizeFp8(l.o.bf16, d_model, d_model);
                } else {
                    l.qkv = try mm.quantizeFp8(l.qkv.bf16, conv_ch, d_model);
                    l.z = try mm.quantizeFp8(l.z.bf16, cfg.valueDim(), d_model);
                    l.out = try mm.quantizeFp8(l.out.bf16, d_model, cfg.valueDim());
                }
            }
            self.lm_head8 = try mm.quantizeFp8(self.lm_head, cfg.vocab, d_model);
        }
        try self.allocBuffers();
        return self;
    }

    /// Bonsai 2 27B from GGUF tensors loaded with repacking (see
    /// gguf.DeviceTensors.loadRepacked); `file` provides the sign vectors.
    pub fn initGguf(gpa: Allocator, gpu: *cuda.Gpu, file: *const gguf.File, dev: *const gguf.DeviceTensors, cfg: Config, max_rows: u32) !Model {
        var self = try initCommon(gpa, gpu, cfg, max_rows);
        if (!cfg.ternary) return error.NotTernary;
        if (try file.uint("qwen35.embedding_length") != cfg.d_model or try file.uint("qwen35.block_count") != cfg.n_layers + 1 or
            try file.uint("qwen35.feed_forward_length") != cfg.ffn or try file.uint("qwen35.attention.head_count") != cfg.attn_heads or
            try file.uint("qwen35.ssm.time_step_rank") != cfg.v_heads or try file.uint("qwen35.ssm.group_count") != cfg.k_heads)
            return error.ConfigMismatch;
        if (try file.uint("prism.hadamard.block_size") != 1024) return error.UnsupportedRotation;
        self.rotate_k = try gpu.function("b27_rotate");
        self.embed_pq2_k = try gpu.function("b27_embed_pq2");
        self.norm_rot_k = try gpu.function("b27_norm_rot");
        inline for (0..8) |i| self.ab_k[i] = try gpu.function(std.fmt.comptimePrint("b27_ab_{d}", .{i + 1}));
        self.silu_rot_k = try gpu.function("b27_silu_rot");
        self.gdn_norm_rot_k = try gpu.function("b27_gdn_norm_rot");
        if (cfg.d_model != 5120) return error.ConfigMismatch; // b27_norm_rot is built for 5120
        const widths = try file.intArray(gpa, "prism.hadamard.sign_widths");
        defer gpa.free(widths);
        const values = try file.intArray(gpa, "prism.hadamard.sign_values");
        defer gpa.free(values);
        if (widths.len > self.signs.len) return error.UnsupportedRotation;
        var off: usize = 0;
        for (widths, 0..) |w, i| {
            const n: usize = @intCast(w);
            const host = try gpa.alloc(f32, n);
            defer gpa.free(host);
            for (host, values[off..][0..n]) |*h, v| h.* = @floatFromInt(v);
            self.signs[i] = try gpu.alloc(n * 4);
            try gpu.upload(f32, self.signs[i], host);
            self.sign_widths[i] = @intCast(n);
            off += n;
        }
        if (file.metadata.get("prism.hadamard.gdn_v_grouped")) |v| {
            if (v == .boolean and v.boolean) self.ssm_out_perm = cfg.v_heads / cfg.k_heads;
        }
        self.embed_w = try Weight.fromGguf(try dev.get("token_embd.weight"));
        self.final_norm = (try dev.get("output_norm.weight")).ptr;
        self.lm_head8 = try Weight.fromGguf(try dev.get("output.weight"));
        for (self.layers[0..cfg.n_layers], 0..) |*l, i| {
            l.* = .{
                .in_norm = (try dev.getFmt("blk.{d}.attn_norm.weight", .{i})).ptr,
                .post_norm = (try dev.getFmt("blk.{d}.post_attention_norm.weight", .{i})).ptr,
                .gate = try Weight.fromGguf(try dev.getFmt("blk.{d}.ffn_gate.weight", .{i})),
                .up = try Weight.fromGguf(try dev.getFmt("blk.{d}.ffn_up.weight", .{i})),
                .down = try Weight.fromGguf(try dev.getFmt("blk.{d}.ffn_down.weight", .{i})),
            };
            if (isAttention(i)) {
                l.q = try Weight.fromGguf(try dev.getFmt("blk.{d}.attn_q.weight", .{i}));
                l.k = try Weight.fromGguf(try dev.getFmt("blk.{d}.attn_k.weight", .{i}));
                l.v = try Weight.fromGguf(try dev.getFmt("blk.{d}.attn_v.weight", .{i}));
                l.o = try Weight.fromGguf(try dev.getFmt("blk.{d}.attn_output.weight", .{i}));
                l.q_norm = (try dev.getFmt("blk.{d}.attn_q_norm.weight", .{i})).ptr;
                l.k_norm = (try dev.getFmt("blk.{d}.attn_k_norm.weight", .{i})).ptr;
            } else {
                l.qkv = try Weight.fromGguf(try dev.getFmt("blk.{d}.attn_qkv.weight", .{i}));
                l.z = try Weight.fromGguf(try dev.getFmt("blk.{d}.attn_gate.weight", .{i}));
                l.a = (try dev.getFmt("blk.{d}.ssm_alpha.weight", .{i})).ptr;
                l.b = (try dev.getFmt("blk.{d}.ssm_beta.weight", .{i})).ptr;
                l.conv = (try dev.getFmt("blk.{d}.ssm_conv1d.weight", .{i})).ptr;
                // ssm_a holds -exp(A_log); the kernels read it as such (QW_GGML).
                l.A_log = (try dev.getFmt("blk.{d}.ssm_a", .{i})).ptr;
                l.dt_bias = (try dev.getFmt("blk.{d}.ssm_dt.bias", .{i})).ptr;
                l.norm = (try dev.getFmt("blk.{d}.ssm_norm.weight", .{i})).ptr;
                l.out = try Weight.fromGguf(try dev.getFmt("blk.{d}.ssm_out.weight", .{i}));
            }
        }
        if (max_rows > max_verify) {
            // Largest weight: ffn (n * k), the MTP's eh_proj is smaller.
            const widest = @max(cfg.ffn, cfg.conv_ch, cfg.qProjWidth(), 2 * cfg.d_model);
            try self.linear.reserveF32(@as(usize, cfg.ffn) * cfg.d_model, @as(usize, max_rows) * widest);
        }
        try self.allocBuffers();
        return self;
    }

    fn signsFor(self: *const Model, width: u32) !DevicePtr {
        for (self.sign_widths, self.signs) |w, p| if (w == width) return p;
        return error.NoSignVector;
    }

    /// Input of a ternary projection: `x` (fp32 [t, width]) times the sign
    /// vector, Hadamard-transformed per 1024; fp32 in the decode kernel's lane
    /// order for up to Matmul.gemv_rows rows, bf16 for cuBLAS beyond. Other
    /// models: `x`.
    pub fn rot(self: *Model, x: DevicePtr, t: u32, width: u32, perm_rep: u32) !DevicePtr {
        if (!self.cfg.ternary) return x;
        const mode = self.rotMode(t);
        try self.gpu.launch(self.rotate_k, .{ t, width / 1024, 1 }, .{ 256, 1, 1 }, .{ x, try self.signsFor(width), self.s.rot, width, perm_rep, mode });
        return self.s.rot;
    }

    /// Layout of a rotated input of t rows (B27_OUT_* in kernels/bonsai.cu):
    /// decode products take int8 (pq2_q8) or fp32 in lane order, prefill bf16.
    fn rotMode(self: *const Model, t: u32) u32 {
        if (t > Matmul.gemv_rows) return 1;
        return if (self.linear.pq2_q8) 3 else 2;
    }

    /// Residual update x += delta (when delta != 0) and s.n = RMSNorm(x) * w.
    /// Returns the projection input (s.n, or for ternary models its rotation
    /// s.rot) and the residual row buffer after the update: ternary models
    /// write the updated residual to the other of s.x / s.x2.
    fn normIn(self: *Model, x: DevicePtr, delta: DevicePtr, w: DevicePtr, t: u32) !struct { in: DevicePtr, x: DevicePtr } {
        const s = &self.s;
        if (self.cfg.ternary) {
            const next = if (delta == 0) x else if (x == s.x) s.x2 else s.x;
            // Few rows: a block per 1024-block for parallelism; many rows: a
            // block per row, which reads the row once.
            const parts: u32 = if (t <= Matmul.gemv_rows) self.cfg.d_model / 1024 else 1;
            try self.gpu.launch(self.norm_rot_k, .{ t, parts, 1 }, .{ 256, 1, 1 }, .{
                x, delta, next, w, s.n, try self.signsFor(self.cfg.d_model), s.rot, eps, self.rotMode(t),
            });
            return .{ .in = s.rot, .x = next };
        }
        try self.gpu.launch(self.k.add_rmsnorm, .{ t, 1, 1 }, .{ 256, 1, 1 }, .{ x, delta, w, s.n, eps });
        return .{ .in = s.n, .x = x };
    }

    /// Products with the same input `x`, in the order given (one launch where
    /// the kernels allow it).
    fn proj3(self: *Model, x: DevicePtr, segs: []const Matmul.Seg, m: u32, k: u32) !void {
        if (self.cfg.act_bytes == 4) return self.linear.projF32Multi(x, segs, m, k);
        for (segs) |sg| try self.linear.runFp8(x, sg.w, sg.y, m, sg.n, k, .bf16);
    }

    /// y = x . w^T in the model's activation type.
    pub fn proj(self: *Model, x: DevicePtr, w: Weight, y: DevicePtr, m: u32, n: u32, k: u32) !void {
        if (self.cfg.act_bytes == 4) return self.linear.projF32(x, w, y, m, n, k);
        return self.linear.runFp8(x, w, y, m, n, k, .bf16);
    }

    /// Embeddings of the token ids at `ids` (device, t rows) into `out`.
    pub fn embedRows(self: *Model, ids: DevicePtr, t: u32, out: DevicePtr) !void {
        if (self.cfg.ternary) {
            const w = self.embed_w;
            return self.gpu.launch(self.embed_pq2_k, .{ t, self.cfg.d_model / 1024, 1 }, .{ 256, 1, 1 }, .{ ids, w.q, w.scales, try self.signsFor(self.cfg.d_model), out });
        }
        try self.gpu.launch(self.k.embed, .{ t, 1, 1 }, .{ 256, 1, 1 }, .{ ids, self.embed, out });
    }

    fn allocBuffers(self: *Model) !void {
        const cfg = self.cfg;
        const gpu = self.gpu;
        const max_rows = self.max_rows;
        const ab: usize = cfg.act_bytes;
        const d_model = cfg.d_model;
        const ffn = cfg.ffn;
        const conv_ch = cfg.conv_ch;
        const v_heads = cfg.v_heads;
        const q_proj_width = cfg.qProjWidth();
        const kv_width = cfg.kvWidth();
        const row_bytes = cfg.rowBytes();
        const rot_width: usize = if (cfg.ternary) @max(ffn, cfg.valueDim(), d_model, cfg.attnOut()) else 0;
        // Attention partials: decode rows use up to 32 splits of 4 warps,
        // larger forwards one split.
        self.max_parts = 4 * 32;
        const t: usize = max_rows;
        const parts_rows = @max(@as(usize, self.max_parts) * max_verify, 4 * t);
        const sizes = [_]usize{
            t * 4, // ids
            8, // pos
            t * row_bytes, t * row_bytes, t * row_bytes, t * row_bytes, t * row_bytes, t * row_bytes, // x x2 n mix mlp hidden
            t * conv_ch * ab, t * cfg.valueDim() * ab, t * v_heads * ab, t * v_heads * ab, t * conv_ch * ab, // qkv z a b conv
            t * v_heads * hd * 4, t * v_heads * hd * 4, t * cfg.valueDim() * ab, t * cfg.valueDim() * ab, // qn kn o gn
            t * q_proj_width * ab, t * kv_width * ab, t * kv_width * ab, t * cfg.attnOut() * 2, t * cfg.attnOut() * ab, t * cfg.attnOut() * ab, // qp kp vp q gate ao
            parts_rows * cfg.attn_heads * head_dim * 4, parts_rows * cfg.attn_heads * 2 * 4, // part_o part_ml
            t * ffn * ab, t * ffn * ab, t * ffn * ab, // g u act
            t * rot_width * 4, // rot
        };
        var total: usize = 0;
        for (sizes) |sz| total += std.mem.alignForward(usize, sz, 256);
        self.scratch_base = try gpu.alloc(total);
        var ptrs: [sizes.len]DevicePtr = undefined;
        var off: usize = 0;
        for (sizes, 0..) |sz, i| {
            ptrs[i] = self.scratch_base + off;
            off += std.mem.alignForward(usize, sz, 256);
        }
        inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| @field(self.s, name) = ptrs[i];
        self.out = .{ .hidden = self.s.hidden, .residual = self.s.x };
        for (0..cfg.gdnLayers()) |g| {
            self.hist[g] = try gpu.alloc((3 + @as(usize, max_verify)) * conv_ch * ab);
            self.cut_conv[g] = try gpu.alloc(cfg.convBytes());
            self.snap[g] = try gpu.alloc((max_verify - 1) * cfg.stateBytes());
            self.cut_state[g] = try gpu.alloc(cfg.stateBytes());
        }
        if (max_rows > max_verify) self.hist_big = try gpu.alloc((3 + @as(usize, max_rows)) * conv_ch * ab);
        self.cut_row = 0;
    }

    /// Replays decode forwards (at most max_verify rows) and output-head
    /// products as CUDA graphs. Needs the GPU's work on a non-default stream.
    pub fn enableGraphs(self: *Model) !void {
        if (self.gpu.stream == null) return error.NeedsStream;
        self.graphs = .{ .gpu = self.gpu };
    }

    fn graphsUsable(self: *const Model, t: u32) bool {
        return self.graphs != null and t <= max_verify and !self.profiling and self.dump_dir == null and !self.trace_sync;
    }

    pub fn deinit(self: *Model) void {
        if (self.graphs) |*g| g.deinit();
        for (self.hist ++ self.snap ++ self.cut_state ++ self.cut_conv ++ self.signs) |p| if (p != 0) self.gpu.free(p);
        if (self.hist_big != 0) self.gpu.free(self.hist_big);
        self.gpu.free(self.scratch_base);
        self.linear.deinit();
    }

    /// Runs `ids` as consecutive positions seq.len.. of `seq`. The rows stay
    /// pending until `accept`. With `snapshots` (at most max_verify rows) the
    /// DeltaNet states after every row are kept, so `accept` may keep fewer
    /// rows than were run.
    pub fn forward(self: *Model, seq: *Sequence, ids: []const u32, snapshots: bool) !void {
        const t: u32 = @intCast(ids.len);
        if (t == 0 or t > self.max_rows) return error.BadTokenCount;
        if (snapshots and t > max_verify) return error.BadTokenCount;
        if (seq.pending != 0) return error.PendingRows;
        if (seq.len + t > seq.capacity) return error.ContextFull;
        const gpu = self.gpu;
        const s = &self.s;
        if (!self.ids_on_device) try gpu.upload(u32, s.ids, ids);
        if (t <= max_verify) try gpu.upload(u32, s.pos, &.{seq.len});
        if (self.graphsUsable(t) and self.cut_row == 0) {
            const flags: u32 = @as(u32, @intFromBool(snapshots and t > 1)) | @as(u32, @intFromBool(self.gdn_tiled)) << 1;
            var addrs: [2 * max_attn_layers + 2 * max_gdn_layers]u64 = undefined;
            for (seq.k_cache ++ seq.v_cache ++ seq.state ++ seq.conv, 0..) |p, i| addrs[i] = p;
            const Ctx = struct {
                m: *Model,
                seq: *Sequence,
                t: u32,
                snapshots: bool,
                fn record(x: @This()) anyerror!void {
                    return x.m.forwardCore(x.seq, x.t, x.snapshots);
                }
            };
            try self.graphs.?.run(.{ .shape = graphs.shape(1, t, flags), .buffers = graphs.hash(&addrs) }, Ctx{ .m = self, .seq = seq, .t = t, .snapshots = snapshots }, Ctx.record);
        } else try self.forwardCore(seq, t, snapshots);
        seq.pending = t;
        seq.snapshots_taken = snapshots and t > 1;
    }

    /// The work of `forward` after its inputs (s.ids, s.pos) are uploaded.
    fn forwardCore(self: *Model, seq: *Sequence, t: u32, snapshots: bool) !void {
        const gpu = self.gpu;
        const s = &self.s;
        const pos0 = seq.len;
        // Decode forwards take their first position from device memory.
        const posp: DevicePtr = if (t <= max_verify) s.pos else 0;
        const lin = &self.linear;
        const c = self.cfg;
        const d_model = c.d_model;
        const ffn = c.ffn;
        const conv_ch = c.conv_ch;
        const v_heads = c.v_heads;
        const vdim = c.valueDim();
        const q_proj_width = c.qProjWidth();
        const kv_width = c.kvWidth();
        const row_bytes = c.rowBytes();
        const ab: usize = c.act_bytes;
        if (self.profiling) {
            try gpu.sync();
            self.profile_t = util.nowNs();
        }
        try self.embedRows(s.ids, t, s.x);
        try self.dump(0, "embeds", s.x, t * row_bytes);
        // Residual stream row buffer (moves between s.x and s.x2 on ternary models).
        var x = s.x;

        for (self.layers[0..c.n_layers], 0..) |l, i| {
            const delta: DevicePtr = if (i == 0) 0 else s.mlp;
            // Normalized input (s.n) and, for ternary models, its rotation.
            const ni = try self.normIn(x, delta, l.in_norm, t);
            const xin = ni.in;
            x = ni.x;
            if (i > 0) try self.dump(i - 1, "out", x, t * row_bytes);
            try self.dump(i, "attn_norm", s.n, t * row_bytes);
            if (isAttention(i)) {
                const a = kindIndex(i);
                try self.proj3(xin, &.{ .{ .w = l.q, .y = s.qp, .n = q_proj_width }, .{ .w = l.k, .y = s.kp, .n = kv_width }, .{ .w = l.v, .y = s.vp, .n = kv_width } }, t, d_model);
                try self.dump(i, "sa_q", s.qp, t * q_proj_width * ab);
                try gpu.launch(self.k.attn_prep, .{ t, c.attn_heads + 2 * c.kv_heads, 1 }, .{ head_dim, 1, 1 }, .{
                    s.qp, s.kp, s.vp, l.q_norm, l.k_norm, s.q, s.gate, seq.k_cache[a], seq.v_cache[a], pos0, eps, posp,
                });
                try self.attention(seq.k_cache[a], seq.v_cache[a], pos0, t, posp);
                try self.dump(i, "sa_o_in", s.ao, t * c.attnOut() * ab);
                try self.proj(try self.rot(s.ao, t, c.attnOut(), 1), l.o, s.mix, t, d_model, c.attnOut());
            } else {
                const g = kindIndex(i);
                // The conv inputs go straight behind the 3 kept ones.
                const hbuf = if (t > max_verify) self.hist_big else self.hist[g];
                const qkv_out = hbuf + 3 * conv_ch * ab;
                try self.proj3(xin, &.{ .{ .w = l.qkv, .y = qkv_out, .n = conv_ch }, .{ .w = l.z, .y = s.z, .n = vdim } }, t, d_model);
                if (c.act_bytes == 4 and t <= 8) {
                    try gpu.launch(self.ab_k[t - 1], .{ 2 * v_heads, 1, 1 }, .{ 256, 1, 1 }, .{ s.n, l.a, l.b, s.a, s.b, v_heads, d_model });
                } else if (c.act_bytes == 4) {
                    try lin.projF32(s.n, .plain(l.a), s.a, t, v_heads, d_model);
                    try lin.projF32(s.n, .plain(l.b), s.b, t, v_heads, d_model);
                } else {
                    try lin.run(s.n, l.a, s.a, t, v_heads, d_model, .bf16);
                    try lin.run(s.n, l.b, s.b, t, v_heads, d_model, .bf16);
                }
                try self.dump(i, "la_qkv", qkv_out, t * conv_ch * ab);
                // History copy, conv, SiLU and q/k norms in one kernel.
                try gpu.launch(self.k.gdn_conv_qk, .{ t, 2 * c.k_heads + v_heads, 1 }, .{ hd, 1, 1 }, .{ seq.conv[g], hbuf, l.conv, s.conv, s.qn, s.kn, t });
                if (t > max_verify) {
                    // Keep what accept and a prefix-cache snapshot need.
                    try gpu.copy(self.hist[g], hbuf + @as(u64, t) * conv_ch * ab, c.convBytes());
                    if (self.cut_row > 0 and self.cut_row < t) try gpu.copy(self.cut_conv[g], hbuf + @as(u64, self.cut_row) * conv_ch * ab, c.convBytes());
                } else if (self.cut_row > 0 and self.cut_row < t) {
                    try gpu.copy(self.cut_conv[g], hbuf + @as(u64, self.cut_row) * conv_ch * ab, c.convBytes());
                }
                const snap: DevicePtr = if (snapshots and t > 1) self.snap[g] else 0;
                const rule_args = .{ s.qn, s.kn, s.conv, s.a, s.b, l.A_log, l.dt_bias, seq.state[g], snap, s.o, t };
                const cut: DevicePtr = if (self.cut_row > 0 and self.cut_row < t) self.cut_state[g] else 0;
                if (self.gdn_tiled) {
                    try gpu.launch(self.k.gdn_rule, .{ v_heads, 1, 1 }, .{ 512, 1, 1 }, rule_args);
                } else {
                    try gpu.launch(self.k.gdn_rule_tiled, .{ v_heads, hd / rule_cols, 1 }, .{ rule_cols * 8, 1, 1 }, rule_args ++ .{ cut, self.cut_row });
                }
                if (c.ternary) {
                    // Gated norm, grouped reordering and rotation in one pass.
                    try gpu.launch(self.gdn_norm_rot_k, .{ t, vdim / 1024, 1 }, .{ 256, 1, 1 }, .{
                        s.o, s.z, l.norm, try self.signsFor(vdim), s.rot, eps, v_heads, self.ssm_out_perm, self.rotMode(t),
                    });
                    try self.dump(i, "la_gated_norm", s.rot, t * vdim * 4);
                    try self.proj(s.rot, l.out, s.mix, t, d_model, vdim);
                } else {
                    try gpu.launch(self.k.gdn_norm, .{ t * v_heads, 1, 1 }, .{ hd, 1, 1 }, .{ s.o, s.z, l.norm, s.gn, eps });
                    try self.dump(i, "la_gated_norm", s.gn, t * vdim * ab);
                    try self.proj(s.gn, l.out, s.mix, t, d_model, vdim);
                }
            }
            try self.dump(i, "mixer", s.mix, t * row_bytes);
            const nm = try self.normIn(x, s.mix, l.post_norm, t);
            const xm = nm.in;
            x = nm.x;
            try self.dump(i, "mlp_norm", s.n, t * row_bytes);
            try self.proj3(xm, &.{ .{ .w = l.gate, .y = s.g, .n = ffn }, .{ .w = l.up, .y = s.u, .n = ffn } }, t, d_model);
            if (c.ternary) {
                try gpu.launch(self.silu_rot_k, .{ t, ffn / 1024, 1 }, .{ 256, 1, 1 }, .{ s.g, s.u, try self.signsFor(ffn), s.rot, ffn, self.rotMode(t) });
                try self.proj(s.rot, l.down, s.mlp, t, d_model, ffn);
            } else {
                const n_act: u64 = @as(u64, t) * ffn;
                try gpu.launch(self.k.silu_mul, .{ @intCast((n_act + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, .{ s.g, s.u, s.act, n_act });
                try self.proj(s.act, l.down, s.mlp, t, d_model, ffn);
            }
            try self.dump(i, "mlp", s.mlp, t * row_bytes);
        }
        try gpu.launch(self.k.add_rmsnorm, .{ t, 1, 1 }, .{ 256, 1, 1 }, .{ x, s.mlp, self.final_norm, s.hidden, eps });
        self.out.residual = x;
        try self.dump(c.n_layers - 1, "out", x, t * row_bytes);
        try self.dump(c.n_layers, "final_norm", s.hidden, t * row_bytes);
    }

    /// Attention core plus output gate for `t` rows at pos0.. into s.ao: split
    /// partials for decode and verification, the tensor-core kernel for more rows.
    /// With `posp` (decode rows only) the kernels read the first position
    /// from that device word and use the maximum split grid.
    pub fn attention(self: *Model, k_cache: DevicePtr, v_cache: DevicePtr, pos0: u32, t: u32, posp: DevicePtr) !void {
        const s = &self.s;
        const gpu = self.gpu;
        if (t > max_verify) {
            if (self.old_attn_prefill) {
                try gpu.launchShared(self.k.attn_prefill, .{ self.cfg.attn_heads, (t + 63) / 64, 1 }, .{ 128, 1, 1 }, attn_prefill_smem, .{ s.q, s.gate, k_cache, v_cache, s.ao, pos0, t });
            } else {
                try gpu.launchShared(self.k.attn_prefill2, .{ self.cfg.attn_heads, (t + 127) / 128, 1 }, .{ 256, 1, 1 }, attn_prefill2_smem, .{ s.q, s.gate, k_cache, v_cache, s.ao, pos0, t });
            }
            return;
        }
        const n_keys = pos0 + t;
        // qw_attn_splits in kernels/qwen.cu computes the same on the device.
        const splits: u32 = std.math.clamp((n_keys + 1023) / 1024, 1, 32);
        const grid_splits: u32 = if (posp != 0) 32 else splits;
        try gpu.launch(self.k.attn, .{ self.cfg.kv_heads, t, grid_splits }, .{ 128, 1, 1 }, .{ s.q, k_cache, v_cache, s.part_o, s.part_ml, pos0, t, @as(f32, 1.0 / 16.0), posp });
        try gpu.launch(self.k.attn_combine, .{ t, self.cfg.attn_heads, 1 }, .{ head_dim, 1, 1 }, .{ s.part_o, s.part_ml, s.gate, s.ao, t, splits * 4, posp });
    }

    /// Keeps the first `keep` rows of the last forward and drops the rest.
    pub fn accept(self: *Model, seq: *Sequence, keep: u32) !void {
        const t = seq.pending;
        if (keep == 0 or keep > t) return error.BadAccept;
        if (keep < t and !seq.snapshots_taken) return error.NoSnapshots;
        const c = self.cfg;
        const sb = c.stateBytes();
        // A prefill forward (more rows than a verification) is kept whole.
        if (t > max_verify and keep != t) return error.BadAccept;
        for (0..c.gdnLayers()) |g| {
            if (keep < t) try self.gpu.copy(seq.state[g], self.snap[g] + (keep - 1) * sb, sb);
            // The conv history after `keep` rows is hist[keep .. keep + 3)
            // (after a prefill forward it was moved to hist[0 .. 3)).
            const row: u64 = if (t > max_verify) 0 else keep;
            try self.gpu.copy(seq.conv[g], self.hist[g] + row * c.conv_ch * c.act_bytes, c.convBytes());
        }
        seq.len += keep;
        seq.pending = 0;
    }

    /// Output head: fp32 logits [rows, vocab] for `rows` rows of `hidden`.
    pub fn logits(self: *Model, hidden: DevicePtr, rows: u32, out: DevicePtr) !void {
        if (self.graphsUsable(rows)) {
            const Ctx = struct {
                m: *Model,
                hidden: DevicePtr,
                rows: u32,
                out: DevicePtr,
                fn record(x: @This()) anyerror!void {
                    return x.m.logitsCore(x.hidden, x.rows, x.out);
                }
            };
            return self.graphs.?.run(.{ .shape = graphs.shape(2, rows, 0), .buffers = graphs.hash(&.{ hidden, out }) }, Ctx{ .m = self, .hidden = hidden, .rows = rows, .out = out }, Ctx.record);
        }
        return self.logitsCore(hidden, rows, out);
    }

    fn logitsCore(self: *Model, hidden: DevicePtr, rows: u32, out: DevicePtr) !void {
        const c = self.cfg;
        if (!c.ternary) return self.linear.runFp8(hidden, self.lm_head8, out, rows, c.vocab, c.d_model, .f32);
        // The ternary head always runs on the decode kernel (8 rows at a time).
        var r: u32 = 0;
        while (r < rows) {
            const m = @min(max_verify, rows - r);
            const x = try self.rot(hidden + @as(u64, r) * c.rowBytes(), m, c.d_model, 1);
            try self.linear.projF32(x, self.lm_head8, out + @as(u64, r) * c.vocab * 4, m, c.vocab, c.d_model);
            r += m;
        }
    }

    fn trace(self: *Model, layer: usize, what: []const u8) !void {
        if (!self.trace_sync) return;
        try self.gpu.sync();
        std.log.debug("layer {d}: {s} done", .{ layer, what });
    }

    pub const Profile = struct {
        names: [16][]const u8 = undefined,
        ns: [16]u64 = @splat(0),
        n: usize = 0,

        fn add(p: *Profile, name: []const u8, ns: u64) void {
            for (p.names[0..p.n], 0..) |x, i| if (std.mem.eql(u8, x, name)) {
                p.ns[i] += ns;
                return;
            };
            if (p.n == p.names.len) return;
            p.names[p.n] = name;
            p.ns[p.n] = ns;
            p.n += 1;
        }
    };

    fn dump(self: *Model, layer: usize, name: []const u8, ptr: DevicePtr, bytes: usize) !void {
        if (self.profiling) {
            try self.gpu.sync();
            const now = util.nowNs();
            if (!std.mem.eql(u8, name, "embeds")) self.profile.add(name, now - self.profile_t);
            self.profile_t = now;
        }
        if (self.trace_sync) try self.trace(layer, name);
        const dir = self.dump_dir orelse return;
        const host = try self.gpa.alloc(u8, bytes);
        defer self.gpa.free(host);
        try self.gpu.download(u8, host, ptr);
        var buf: [512]u8 = undefined;
        const path = try std.fmt.bufPrint(&buf, "{s}/v{d:0>2}_{s}.bin\x00", .{ dir, layer, name });
        try util.writeFile(path[0 .. path.len - 1 :0], host);
    }
};
