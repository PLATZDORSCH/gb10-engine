//! Mixture-of-experts feed-forward layer: router, top-8 selection, quantized
//! expert GEMMs (NVFP4 or MXFP8), softcapped SwiGLU and the weighted sum.
//! The kernels are in kernels/moe.cu.
const std = @import("std");
const cuda = @import("../cuda.zig");
const Weights = @import("weights.zig").Weights;
const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;

pub const hidden = 2304;
pub const inter = 1152;
pub const experts = 128;
pub const topk = 8;
/// 16-row tiles of a 2304-row expert weight.
const tiles = hidden / 16;

pub const Format = enum { nvfp4, mxfp8 };
/// The steps of a forward pass, in order.
pub const Stage = enum {
    /// Router logits, expert selection, routing weights (and the fast tier's plan).
    route,
    /// Quantization of the input rows.
    quantize,
    /// Gate/up projection (w13).
    gate_up,
    /// Activation and its quantization.
    activation,
    /// Down projection (w2).
    down,
    /// Sum over each token's 8 experts.
    combine,
};
pub const Tier = enum {
    /// Tensor-core router and expert GEMMs (over the repacked weights),
    /// hardware number conversions.
    fast,
    /// Scalar code throughout, expert weights in the checkpoint layout: the
    /// engine's own oracle.
    plain,
};

const Kernels = struct {
    router: cuda.Function,
    router_plain: cuda.Function,
    select: cuda.Function,
    plan: cuda.Function,
    combine: cuda.Function,
    quant_x: [2]cuda.Function,
    act: [2]cuda.Function,
    plain_gemm: cuda.Function,
    /// One and four column groups of 8 rows per weight load.
    fast_gemm: [2]cuda.Function,
    /// The shared-memory tiled GEMMs for prefill (items of 64 and 128 rows).
    tiled_gemm: ?[2]cuda.Function,
};

pub const MoeLayer = struct {
    gpu: *cuda.Gpu,
    format: Format,
    max_tokens: u32,
    route_scale: f32 = 8.0,
    /// Blocks of 8 warps per item in the fast GEMMs; divides 144.
    blocks_per_item: u32 = 18,
    /// Prefill on the untiled kernels (for comparisons).
    untiled: bool = false,
    kernels: Kernels,

    // Checkpoint tensors in place (plain tier only).
    w13: DevicePtr,
    w13_scale: DevicePtr,
    w2: DevicePtr,
    w2_scale: DevicePtr,
    // Aligned copies of the small tensors.
    gate_weight: DevicePtr,
    gate_bias: DevicePtr,
    w13_amax: DevicePtr = 0,
    w2_amax: DevicePtr = 0,
    /// 1 / (1536 * outer scale denominator) of each projection (NVFP4).
    rcp_den13: f32 = 0,
    rcp_den2: f32 = 0,
    // Weights in MMA lane order (fast tier); see moe_repack_* in kernels/moe.cu.
    w13_packed: DevicePtr,
    w2_packed: DevicePtr,
    packed_bytes: u64,

    // Intermediates. Rows of the per-pair buffers are token * 8 + slot.
    buf: Buffers,
    plan_items: u32,

    pub const Buffers = struct {
        partials: DevicePtr = 0, // f32 [3][t][128], router sums per K group
        logits: DevicePtr = 0, // f32 [t][128]
        ids: DevicePtr = 0, // i32 [pairs]
        gammas: DevicePtr = 0, // f32 [pairs]
        plan: DevicePtr = 0, // u32, see moe_plan
        xq_values: DevicePtr = 0, // u8 [t][1152] (NVFP4) or [t][2304] (MXFP8)
        xq_scales: DevicePtr = 0, // u8 [t][144] or [t][72]
        x_amax: DevicePtr = 0, // f32 [t] (NVFP4)
        xq_bf16: DevicePtr = 0, // bf16 [t][2304], dequantized (MXFP8)
        gate_up: DevicePtr = 0, // bf16 [pairs][2304], gate_j and up_j interleaved
        aq_values: DevicePtr = 0, // u8 [pairs][576] or [pairs][1152]
        aq_scales: DevicePtr = 0, // u8 [pairs][72] or [pairs][36]
        a_amax: DevicePtr = 0, // f32 [pairs] (NVFP4)
        aq_bf16: DevicePtr = 0, // bf16 [pairs][1152], dequantized (MXFP8)
        down: DevicePtr = 0, // bf16 [pairs][2304]
    };

    /// `weights` must hold the tensors under `model.llm.layers.{layer}.mlp.`
    /// and stay loaded while the plain tier is used; the fast tier only uses
    /// copies made here.
    pub fn init(gpa: Allocator, gpu: *cuda.Gpu, weights: *const Weights, layer: u32, max_tokens: u32) !MoeLayer {
        _ = gpa;
        const w13 = try tensor(weights, layer, "experts.w13_weight");
        const w13_scale = try tensor(weights, layer, "experts.w13_weight_scale");
        const w2 = try tensor(weights, layer, "experts.w2_weight");
        const w2_scale = try tensor(weights, layer, "experts.w2_weight_scale");
        const gate_weight = try tensor(weights, layer, "gate.weight");
        const gate_bias = try tensor(weights, layer, "gate.bias");
        const format: Format = switch (w13.info.dtype) {
            .U8 => .nvfp4,
            .F8_E4M3 => .mxfp8,
            else => return error.UnsupportedExpertFormat,
        };
        // Elements per byte and per block scale.
        const pack: u64, const group: u64 = if (format == .nvfp4) .{ 2, 16 } else .{ 1, 32 };
        try expectShape(w13, &.{ experts, hidden, hidden / pack });
        try expectShape(w13_scale, &.{ experts, hidden, hidden / group });
        try expectShape(w2, &.{ experts, hidden, inter / pack });
        try expectShape(w2_scale, &.{ experts, hidden, inter / group });
        try expectShape(gate_weight, &.{ experts, hidden });
        try expectShape(gate_bias, &.{experts});

        var self: MoeLayer = .{
            .gpu = gpu,
            .format = format,
            .max_tokens = max_tokens,
            .kernels = try loadKernels(gpu, format),
            .untiled = std.c.getenv("INK_MOE_UNTILED") != null,
            .w13 = w13.ptr,
            .w13_scale = w13_scale.ptr,
            .w2 = w2.ptr,
            .w2_scale = w2_scale.ptr,
            .gate_weight = 0,
            .gate_bias = 0,
            .w13_packed = 0,
            .w2_packed = 0,
            .packed_bytes = w13.bytes.len + w13_scale.bytes.len + w2.bytes.len + w2_scale.bytes.len,
            .buf = .{},
            .plan_items = 0,
        };
        errdefer self.deinit();

        // Checkpoint tensors sit at arbitrary byte offsets; kernels that load
        // words need aligned copies.
        self.gate_weight = try gpu.allocFrom(u8, gate_weight.bytes);
        self.gate_bias = try gpu.allocFrom(u8, gate_bias.bytes);
        if (format == .nvfp4) {
            const amax13 = try tensor(weights, layer, "experts.w13_weight_amax");
            const amax2 = try tensor(weights, layer, "experts.w2_weight_amax");
            try expectShape(amax13, &.{experts});
            try expectShape(amax2, &.{experts});
            self.w13_amax = try gpu.allocFrom(u8, amax13.bytes);
            self.w2_amax = try gpu.allocFrom(u8, amax2.bytes);
            const den13 = (try tensor(weights, layer, "experts.w13_weight_outer_scale_denominator")).as(f32)[0];
            const den2 = (try tensor(weights, layer, "experts.w2_weight_outer_scale_denominator")).as(f32)[0];
            self.rcp_den13 = 1.0 / (1536.0 * den13);
            self.rcp_den2 = 1.0 / (1536.0 * den2);
        } else {
            // The in-register dequantization adds the scale exponent to the
            // exponent of an f16; the sum must stay a normal bf16 exponent.
            for ([_][]const u8{ w13_scale.bytes, w2_scale.bytes }) |scales| {
                for (scales) |e| if (e < 16 or e > 224) return error.UnsupportedBlockScale;
            }
        }

        // Repack the expert weights into MMA lane order (same size as the
        // checkpoint tensors: values plus block scales).
        self.w13_packed = try gpu.alloc(w13.bytes.len + w13_scale.bytes.len);
        self.w2_packed = try gpu.alloc(w2.bytes.len + w2_scale.bytes.len);
        const repack = switch (format) {
            .nvfp4 => try gpu.function("moe_repack_nvfp4"),
            .mxfp8 => try gpu.function("moe_repack_mxfp8"),
        };
        // K steps per tile stream: 64 K (NVFP4) or 32 K (MXFP8) each.
        const step: u32 = if (format == .nvfp4) 64 else 32;
        try gpu.launch(repack, .{ tiles, experts, 1 }, .{ 256, 1, 1 }, .{ self.w13, self.w13_scale, self.w13_packed, @as(u32, hidden / step) });
        try gpu.launch(repack, .{ tiles, experts, 1 }, .{ 256, 1, 1 }, .{ self.w2, self.w2_scale, self.w2_packed, @as(u32, inter / step) });

        const t: usize = max_tokens;
        const n = t * topk;
        // Upper bound of the plan's items for any batch up to max_tokens.
        self.plan_items = @intCast(@max(64, experts + n / 32));
        const b = &self.buf;
        b.partials = try gpu.alloc(3 * t * experts * 4);
        b.logits = try gpu.alloc(t * experts * 4);
        b.ids = try gpu.alloc(n * 4);
        b.gammas = try gpu.alloc(n * 4);
        b.plan = try gpu.alloc((8 + 3 * @as(usize, self.plan_items) + n) * 4);
        b.xq_values = try gpu.alloc(t * hidden / pack);
        b.xq_scales = try gpu.alloc(t * hidden / group);
        b.gate_up = try gpu.alloc(n * hidden * 2);
        b.aq_values = try gpu.alloc(n * inter / pack);
        b.aq_scales = try gpu.alloc(n * inter / group);
        b.down = try gpu.alloc(n * hidden * 2);
        if (format == .nvfp4) {
            b.x_amax = try gpu.alloc(t * 4);
            b.a_amax = try gpu.alloc(n * 4);
        } else {
            b.xq_bf16 = try gpu.alloc(t * hidden * 2);
            b.aq_bf16 = try gpu.alloc(n * inter * 2);
        }
        try gpu.sync();
        return self;
    }

    pub fn deinit(self: *MoeLayer) void {
        const g = self.gpu;
        g.sync() catch {};
        for ([_]DevicePtr{ self.gate_weight, self.gate_bias, self.w13_amax, self.w2_amax, self.w13_packed, self.w2_packed }) |p| {
            if (p != 0) g.free(p);
        }
        inline for (@typeInfo(Buffers).@"struct".field_names) |name| {
            if (@field(self.buf, name) != 0) g.free(@field(self.buf, name));
        }
        self.* = undefined;
    }

    /// x: bf16 [t, 2304] (the normalized MLP input); out: bf16 [t, 2304] (sum
    /// of the 8 weighted expert outputs). Kernels are queued, not awaited.
    pub fn forward(self: *MoeLayer, x: DevicePtr, t: u32, out: DevicePtr) !void {
        return self.forwardStages(x, t, out, .fast, .route, .combine);
    }

    /// The same result from the plain tier.
    pub fn forwardPlain(self: *MoeLayer, x: DevicePtr, t: u32, out: DevicePtr) !void {
        return self.forwardStages(x, t, out, .plain, .route, .combine);
    }

    /// Runs the stages `first` through `last` on the intermediates currently
    /// in `buf`, so a test can substitute the input of any stage. The fast
    /// tier's expert GEMMs need the plan that its `route` stage leaves behind.
    pub fn forwardStages(self: *MoeLayer, x: DevicePtr, t: u32, out: DevicePtr, tier: Tier, first: Stage, last: Stage) !void {
        if (t == 0 or t > self.max_tokens) return error.BadTokenCount;
        const g = self.gpu;
        const k = &self.kernels;
        const b = &self.buf;
        const n = t * topk;
        const ti = @intFromEnum(tier);
        const nvfp4 = self.format == .nvfp4;

        // Fast tier: one item per expert and up to `cap` of its rows. A decode
        // batch (up to 8 tokens) never has more than 8 rows per expert, so
        // every selected expert is read exactly once.
        // Tiled items: 128 rows once the average expert gets that many. The
        // MXFP8 tiled kernel only pays off at that size.
        const many = t * topk >= 128 * experts;
        const tiled = t > 8 and k.tiled_gemm != null and !self.untiled and (self.format == .nvfp4 or many);
        const groups: u32 = if (t <= 8) 1 else 4;
        const big = tiled and many;
        const cap_shift: u32 = if (groups == 1) 3 else if (big) 7 else if (tiled) 6 else 5;
        const cap = @as(u32, 1) << @intCast(cap_shift);
        const full = @min(experts, n);
        const fast_grid = [3]u32{ if (tiled) 144 / 8 else self.blocks_per_item, full + (n - full) / cap, 1 };
        const fast_gemm = if (tiled) k.tiled_gemm.?[@intFromBool(big)] else k.fast_gemm[if (groups == 1) 0 else 1];
        const plain_grid = [3]u32{ hidden / 256, n, 1 };
        const block = [3]u32{ 256, 1, 1 };

        var stage = first;
        while (true) : (stage = @enumFromInt(@intFromEnum(stage) + 1)) {
            switch (stage) {
                .route => {
                    if (tier == .fast) {
                        try g.launch(k.router, .{ 3 * experts / 32, (t + 15) / 16, 1 }, .{ 128, 1, 1 }, .{ x, self.gate_weight, b.partials, t });
                    } else {
                        try g.launch(k.router_plain, .{ 1, t, 1 }, .{ experts, 1, 1 }, .{ x, self.gate_weight, b.partials, t });
                    }
                    try g.launch(k.select, .{ t, 1, 1 }, .{ experts, 1, 1 }, .{ b.partials, self.gate_bias, b.logits, b.ids, b.gammas, t, self.route_scale });
                    if (tier == .fast) try g.launch(k.plan, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, .{ b.ids, n, cap_shift, self.plan_items, b.plan });
                },
                .quantize => if (nvfp4) {
                    try g.launch(k.quant_x[ti], .{ t, 1, 1 }, .{ 160, 1, 1 }, .{ x, b.xq_values, b.xq_scales, b.x_amax });
                } else {
                    try g.launch(k.quant_x[ti], .{ t, 1, 1 }, .{ 96, 1, 1 }, .{ x, b.xq_values, b.xq_scales, b.xq_bf16 });
                },
                .gate_up => switch (tier) {
                    .fast => if (nvfp4) {
                        try g.launch(fast_gemm, fast_grid, block, .{
                            self.w13_packed, b.plan,         self.plan_items, b.xq_values,           b.xq_scales, b.x_amax,
                            self.w13_amax,   self.rcp_den13, b.gate_up,       @as(u32, hidden / 64), @as(u32, 3),
                        });
                    } else {
                        try g.launch(fast_gemm, fast_grid, block, .{
                            self.w13_packed, b.plan, self.plan_items, b.xq_bf16, b.gate_up, @as(u32, hidden / 32), @as(u32, 3),
                        });
                    },
                    .plain => if (nvfp4) {
                        try g.launch(k.plain_gemm, plain_grid, block, .{
                            self.w13,    self.w13_scale, self.w13_amax, self.rcp_den13,   b.ids,       b.xq_values,
                            b.xq_scales, b.x_amax,       b.gate_up,     @as(u32, hidden), @as(u32, 3),
                        });
                    } else {
                        try g.launch(k.plain_gemm, plain_grid, block, .{
                            self.w13, self.w13_scale, b.ids, b.xq_values, b.xq_scales, b.gate_up, @as(u32, hidden), @as(u32, 3),
                        });
                    },
                },
                .activation => if (nvfp4) {
                    try g.launch(k.act[ti], .{ n, 1, 1 }, .{ 96, 1, 1 }, .{ b.gate_up, b.gammas, b.aq_values, b.aq_scales, b.a_amax });
                } else {
                    try g.launch(k.act[ti], .{ n, 1, 1 }, .{ 64, 1, 1 }, .{ b.gate_up, b.gammas, b.aq_values, b.aq_scales, b.aq_bf16 });
                },
                .down => switch (tier) {
                    .fast => if (nvfp4) {
                        try g.launch(fast_gemm, fast_grid, block, .{
                            self.w2_packed, b.plan,        self.plan_items, b.aq_values,          b.aq_scales, b.a_amax,
                            self.w2_amax,   self.rcp_den2, b.down,          @as(u32, inter / 64), @as(u32, 0),
                        });
                    } else {
                        try g.launch(fast_gemm, fast_grid, block, .{
                            self.w2_packed, b.plan, self.plan_items, b.aq_bf16, b.down, @as(u32, inter / 32), @as(u32, 0),
                        });
                    },
                    .plain => if (nvfp4) {
                        try g.launch(k.plain_gemm, plain_grid, block, .{
                            self.w2,     self.w2_scale, self.w2_amax, self.rcp_den2,   b.ids,       b.aq_values,
                            b.aq_scales, b.a_amax,      b.down,       @as(u32, inter), @as(u32, 0),
                        });
                    } else {
                        try g.launch(k.plain_gemm, plain_grid, block, .{
                            self.w2, self.w2_scale, b.ids, b.aq_values, b.aq_scales, b.down, @as(u32, inter), @as(u32, 0),
                        });
                    },
                },
                .combine => try g.launch(k.combine, .{ hidden / 256, t, 1 }, block, .{ b.down, out }),
            }
            if (stage == last) break;
        }
    }

    /// Overwrites every intermediate buffer with NaN patterns (for tests).
    pub fn poison(self: *MoeLayer) !void {
        const t: usize = self.max_tokens;
        const n = t * topk;
        const pack: usize, const group: usize = if (self.format == .nvfp4) .{ 2, 16 } else .{ 1, 32 };
        const b = &self.buf;
        const g = self.gpu;
        try g.fill32(b.logits, 0x7fc00000, t * experts);
        try g.fill32(b.ids, 0x7fffffff, n);
        try g.fill32(b.gammas, 0x7fc00000, n);
        try g.fill32(b.xq_values, 0x7f7f7f7f, t * hidden / pack / 4);
        try g.fill32(b.xq_scales, 0x7f7f7f7f, t * hidden / group / 4);
        try g.fill32(b.gate_up, 0x7fc07fc0, n * hidden / 2);
        try g.fill32(b.aq_values, 0x7f7f7f7f, n * inter / pack / 4);
        try g.fill32(b.aq_scales, 0x7f7f7f7f, n * inter / group / 4);
        try g.fill32(b.down, 0x7fc07fc0, n * hidden / 2);
    }

    /// Packed weight bytes (values and block scales, both projections) of one expert.
    pub fn bytesPerExpert(self: *const MoeLayer) u64 {
        return self.packed_bytes / experts;
    }

    /// Number of items the last fast forward processed (waits for the GPU).
    /// For batches of up to 8 tokens this is the number of distinct experts.
    pub fn lastItemCount(self: *MoeLayer) !u32 {
        try self.gpu.sync();
        var count: [1]u32 = undefined;
        try self.gpu.download(u32, &count, self.buf.plan);
        return count[0];
    }
};

fn loadKernels(gpu: *cuda.Gpu, format: Format) !Kernels {
    return .{
        .router = try gpu.function("moe_router"),
        .router_plain = try gpu.function("moe_router_plain"),
        .select = try gpu.function("moe_select"),
        .plan = try gpu.function("moe_plan"),
        .combine = try gpu.function("moe_combine"),
        .quant_x = switch (format) {
            .nvfp4 => .{ try gpu.function("moe_quant_x_nvfp4_fast"), try gpu.function("moe_quant_x_nvfp4_plain") },
            .mxfp8 => .{ try gpu.function("moe_quant_x_mxfp8_fast"), try gpu.function("moe_quant_x_mxfp8_plain") },
        },
        .act = switch (format) {
            .nvfp4 => .{ try gpu.function("moe_act_nvfp4_fast"), try gpu.function("moe_act_nvfp4_plain") },
            .mxfp8 => .{ try gpu.function("moe_act_mxfp8_fast"), try gpu.function("moe_act_mxfp8_plain") },
        },
        .plain_gemm = switch (format) {
            .nvfp4 => try gpu.function("moe_plain_gemm_nvfp4"),
            .mxfp8 => try gpu.function("moe_plain_gemm_mxfp8"),
        },
        .fast_gemm = switch (format) {
            .nvfp4 => .{ try gpu.function("moe_fast_gemm_nvfp4_g1"), try gpu.function("moe_fast_gemm_nvfp4_g4") },
            .mxfp8 => .{ try gpu.function("moe_fast_gemm_mxfp8_g1"), try gpu.function("moe_fast_gemm_mxfp8_g4") },
        },
        .tiled_gemm = switch (format) {
            .nvfp4 => .{ try gpu.function("moe_tiled_nvfp4_r64"), try gpu.function("moe_tiled_nvfp4_r128") },
            .mxfp8 => .{ try gpu.function("moe_tiled_mxfp8_r64"), try gpu.function("moe_tiled_mxfp8_r128") },
        },
    };
}

fn tensor(weights: *const Weights, layer: u32, comptime name: []const u8) !@import("weights.zig").Tensor {
    return weights.getFmt("model.llm.layers.{d}.mlp." ++ name, .{layer});
}

fn expectShape(t: @import("weights.zig").Tensor, shape: []const u64) !void {
    if (t.info.rank != shape.len or !std.mem.eql(u64, t.info.shape[0..t.info.rank], shape)) {
        std.log.err("unexpected MoE tensor shape {any}, wanted {any}", .{ t.info.shape[0..t.info.rank], shape });
        return error.UnexpectedShape;
    }
}
