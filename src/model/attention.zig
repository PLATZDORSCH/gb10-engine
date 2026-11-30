//! Attention sublayer of Inkling-2: from the normalized inputs xq / xk / xv
//! to the wo_ud projection of the gated attention output.
//!
//! `AttnLayer` holds the weights of one decoder layer, `AttnState` the KV
//! cache and K/V conv state of one (layer, pass) of one sequence. Scratch
//! buffers are shared by all layers (one launch stream, layers run one after
//! the other), so the module is not safe for concurrent forwards.
const std = @import("std");
const cuda = @import("../cuda.zig");
const Weights = @import("weights.zig").Weights;
const Tensor = @import("weights.zig").Tensor;
const linear_mod = @import("linear.zig");
const Linear = linear_mod.Linear;
const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;

pub const hidden = 2304;
pub const heads = 24;
pub const kv_heads = 8;
pub const head_dim = 128;
pub const d_rel = 16;
pub const rel_extent = 1024;
pub const window = 1024;
pub const q_width = heads * head_dim; // 3072
pub const r_width = heads * d_rel; // 384
pub const kv_width = kv_heads * head_dim; // 1024
pub const dyn_width = kv_heads * 4; // per-token conv taps of a global layer

/// Positions per page of a global KV cache.
pub const page_bits_global = 10;
/// Ring capacity of a local KV cache: the window plus the deepest rollback.
pub const page_bits_local = 11;
/// Bytes of KV cache per position (K and V, 8 heads x 128 bf16 each).
pub const kv_bytes_per_position = 2 * kv_width * 2;
/// Positions kept by the conv-state ring (ATTN_CONV_CAP in the kernels).
pub const conv_capacity = 1088;
pub const conv_bytes = conv_capacity * 2 * kv_width * 2;
/// `truncate` may go back at most this far below the highest position ever
/// written: local KV rings and the conv ring keep that much history intact.
pub const max_rollback = 1024;

/// Key-block splits of a global layer's attention core: split s runs one
/// online softmax over the key blocks s, s + n, s + 2n, ... The reference
/// uses num_sms / 8, which is 6 on the GB10; with the same count the engine
/// reproduces the reference's decode results. The KV read of a long context
/// is bound by memory bandwidth at this count already (measured: 64 splits
/// are 3% faster at 256k positions), so there is no reason to deviate.
pub const default_global_splits = 6;

/// Tokens per attention-core launch are bounded by the partial buffer
/// (tokens x slots) and the relative-logit buffer (tokens).
const partial_token_slots = 8192;
/// Dynamic shared memory of attn_prefill (ATTN_PF_SMEM in the kernels).
const prefill_smem: u32 = 2 * (64 * 256 + 32 * 544);
/// Rows of a launch from which attention runs on attn_prefill (unless the
/// layer is set to the reference's split kernels).
const prefill_rows = 9;
const rel_tokens = 512;

const qk_clip: f32 = 22.627416997969522;
const rel_clip: f32 = 8.0;
const rms_eps: f32 = 1e-6;
const softmax_scale: f32 = 0.08838834764831845; // 128^-0.5
const log2e: f32 = 1.4426950408889634;
const tau_inv_floor: f32 = 1.0 / 8192.0;
const tau_alpha: f32 = 0.1;
const static_conv_scale: f32 = 0.4472135954999579; // (4 + 1)^-0.5
const dynamic_conv_scale: f32 = 0.3333333333333333; // (2 * 4 + 1)^-0.5

pub const Tier = enum {
    /// Tensor-core kernels in the reference's summation order.
    fast,
    /// Scalar transcription of the math; the engine's own oracle.
    plain,
};

/// Scratch buffers of a forward call, shared by all layers.
pub const Workspace = struct {
    max_tokens: u32,
    q: DevicePtr, // bf16 [T, 3072] query projection
    r: DevicePtr, // bf16 [T, 384]
    gate: DevicePtr, // bf16 [T, 3072]
    sink: DevicePtr, // bf16 [T, 24]
    k: DevicePtr, // bf16 [T, 1024] conv inputs
    v: DevicePtr, // bf16 [T, 1024]
    dk: DevicePtr, // bf16 [T, 32]
    dv: DevicePtr, // bf16 [T, 32]
    y: DevicePtr, // bf16 [T, 3072] gated attention output
    qc: DevicePtr, // bf16 [rel_tokens, 3072] clipped queries of the current launch
    rel: DevicePtr, // bf16 [rel_tokens, 24, 1024] relative logits by distance
    po: DevicePtr, // fp32 [tokens, 24, slots, 128] slot partials, tokens x slots <= partial_token_slots
    pl: DevicePtr, // fp32 [tokens, 24, slots] log2-sum-exp of each slot

    fn init(gpu: *const cuda.Gpu, max_tokens: u32) !Workspace {
        const t: usize = max_tokens;
        var ws: Workspace = undefined;
        ws.max_tokens = max_tokens;
        var done: usize = 0;
        const sizes = [_]usize{
            t * q_width * 2,
            t * r_width * 2,
            t * q_width * 2,
            t * heads * 2,
            t * kv_width * 2,
            t * kv_width * 2,
            t * dyn_width * 2,
            t * dyn_width * 2,
            t * q_width * 2,
            rel_tokens * q_width * 2,
            rel_tokens * heads * rel_extent * 2,
            partial_token_slots * heads * head_dim * 4,
            partial_token_slots * heads * 4,
        };
        const fields = [_]*DevicePtr{ &ws.q, &ws.r, &ws.gate, &ws.sink, &ws.k, &ws.v, &ws.dk, &ws.dv, &ws.y, &ws.qc, &ws.rel, &ws.po, &ws.pl };
        errdefer for (fields[0..done]) |f| gpu.free(f.*);
        for (fields, sizes) |f, size| {
            f.* = try gpu.alloc(size);
            done += 1;
        }
        return ws;
    }

    fn deinit(ws: *Workspace, gpu: *const cuda.Gpu) void {
        for ([_]DevicePtr{ ws.q, ws.r, ws.gate, ws.sink, ws.k, ws.v, ws.dk, ws.dv, ws.y, ws.qc, ws.rel, ws.po, ws.pl }) |p| gpu.free(p);
    }

    pub fn bytes(ws: *const Workspace) usize {
        const t: usize = ws.max_tokens;
        return t * (3 * q_width + r_width + heads + 2 * kv_width + 2 * dyn_width) * 2 +
            rel_tokens * (q_width + heads * rel_extent) * 2 + partial_token_slots * heads * (head_dim + 1) * 4;
    }
};

var shared_workspace: ?Workspace = null;
var shared_workspace_users: u32 = 0;

/// The scratch buffers of the most recent forward call (for tests).
pub fn workspace() *const Workspace {
    return &shared_workspace.?;
}

fn acquireWorkspace(gpu: *const cuda.Gpu, max_tokens: u32) !void {
    if (shared_workspace) |*ws| {
        if (ws.max_tokens < max_tokens) {
            const bigger = try Workspace.init(gpu, max_tokens);
            ws.deinit(gpu);
            ws.* = bigger;
        }
    } else {
        shared_workspace = try Workspace.init(gpu, max_tokens);
    }
    shared_workspace_users += 1;
}

fn releaseWorkspace(gpu: *const cuda.Gpu) void {
    shared_workspace_users -= 1;
    if (shared_workspace_users == 0) {
        shared_workspace.?.deinit(gpu);
        shared_workspace = null;
    }
}

const Kernels = struct {
    qr: cuda.Function,
    qr_plain: cuda.Function,
    kv_conv: cuda.Function,
    kv_conv_plain: cuda.Function,
    core: cuda.Function,
    combine: cuda.Function,
    core_plain: cuda.Function,
    read_kv: cuda.Function,
    prefill: cuda.Function,

    fn init(gpu: *const cuda.Gpu) !Kernels {
        return .{
            .qr = try gpu.function("attn_qr"),
            .qr_plain = try gpu.function("attn_qr_plain"),
            .kv_conv = try gpu.function("attn_kv_conv"),
            .kv_conv_plain = try gpu.function("attn_kv_conv_plain"),
            .core = try gpu.function("attn_core"),
            .combine = try gpu.function("attn_combine"),
            .core_plain = try gpu.function("attn_core_plain"),
            .read_kv = try gpu.function("attn_read_kv"),
            .prefill = blk: {
                const f = try gpu.function("attn_prefill");
                try gpu.setMaxDynamicShared(f, prefill_smem);
                break :blk f;
            },
        };
    }
};

/// Wall time per stage of forward calls, filled when `AttnLayer.profile` is
/// set. Profiling synchronizes after every stage, so the sum exceeds the
/// time of an unprofiled call.
pub const Profile = struct {
    pub const Stage = enum { project_q, project_kv, kv_conv, qr, core, combine, project_out };
    pub const stage_count = @typeInfo(Stage).@"enum".field_names.len;
    ns: [stage_count]u64 = @splat(0),
    last: u64 = 0,
};

pub const ForwardOptions = struct {
    /// Only project K/V and append them (and the conv inputs) to the state;
    /// `out` is not written. For filling a cache whose outputs are not needed.
    cache_only: bool = false,
};

/// Weights of one layer, shared by all visits and sequences.
pub const AttnLayer = struct {
    gpu: *cuda.Gpu,
    layer: u32,
    is_local: bool,
    max_tokens: u32,
    tier: Tier = .fast,
    /// Key-block splits of the attention core on a global layer (1..64).
    global_splits: u32 = default_global_splits,
    /// Prefill rows on the split kernels (attn_core + attn_combine) like
    /// decode rows, as the reference does, instead of attn_prefill.
    split_prefill: bool = false,

    wq: DevicePtr, // [3072, 2304]
    wr: DevicePtr, // [384, 2304]
    wgate: DevicePtr, // [3072, 2304]
    wsink: DevicePtr, // [24, 2304]
    wk: DevicePtr, // [1024, 2304]
    wv: DevicePtr, // [1024, 2304]
    wo: DevicePtr, // [2304, 3072]
    q_scale: DevicePtr, // [24, 128]
    r_scale: DevicePtr, // [24, 16]
    /// rel_logits_proj transposed to [1024 distances][16].
    rel_proj_t: DevicePtr,
    /// Static conv taps: [1024][4] oldest first (local) or [4][1024] newest first (global).
    k_conv: DevicePtr,
    v_conv: DevicePtr,
    /// Global layers: projections [32, 2304] of the per-token tap deltas.
    k_conv_proj: DevicePtr = 0,
    v_conv_proj: DevicePtr = 0,

    /// Device copies of tensors whose file offset was not 4-byte aligned.
    owned: [16]DevicePtr = @splat(0),
    owned_len: usize = 0,
    profile: ?*Profile = null,
    linear: Linear,
    kernels: Kernels,

    pub fn init(gpa: Allocator, gpu: *cuda.Gpu, weights: *const Weights, layer: u32, max_tokens: u32) !AttnLayer {
        var name_buf: [128]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.", .{layer});
        var probe_buf: [192]u8 = undefined;
        const is_local = weights.has(try std.fmt.bufPrint(&probe_buf, "{s}k_sconv.weight", .{prefix}));

        var self: AttnLayer = .{
            .gpu = gpu,
            .layer = layer,
            .is_local = is_local,
            .max_tokens = max_tokens,
            .wq = 0,
            .wr = 0,
            .wgate = 0,
            .wsink = 0,
            .wk = 0,
            .wv = 0,
            .wo = 0,
            .q_scale = 0,
            .r_scale = 0,
            .rel_proj_t = 0,
            .k_conv = 0,
            .v_conv = 0,
            .linear = try Linear.init(gpu),
            .kernels = try Kernels.init(gpu),
            .split_prefill = std.c.getenv("INK_SPLIT_PREFILL") != null,
        };
        errdefer for (self.owned[0..self.owned_len]) |p| gpu.free(p);

        self.wq = try self.tensor(weights, prefix, "wq_du.weight", &.{ q_width, hidden });
        self.wr = try self.tensor(weights, prefix, "wr_du.weight", &.{ r_width, hidden });
        self.wgate = try self.tensor(weights, prefix, "gate_attn.weight", &.{ q_width, hidden });
        self.wsink = try self.tensor(weights, prefix, "attn_sink_proj.weight", &.{ heads, hidden });
        self.wk = try self.tensor(weights, prefix, "wk_dv.weight", &.{ kv_width, hidden });
        self.wv = try self.tensor(weights, prefix, "wv_dv.weight", &.{ kv_width, hidden });
        self.wo = try self.tensor(weights, prefix, "wo_ud.weight", &.{ hidden, q_width });
        self.q_scale = try self.tensor(weights, prefix, "q_l2_clip.scale", &.{ heads, head_dim });
        self.r_scale = try self.tensor(weights, prefix, "rel_l2_clip.scale", &.{ heads, d_rel });
        if (is_local) {
            self.k_conv = try self.tensor(weights, prefix, "k_sconv.weight", &.{ kv_width, 1, 4 });
            self.v_conv = try self.tensor(weights, prefix, "v_sconv.weight", &.{ kv_width, 1, 4 });
        } else {
            self.k_conv = try self.tensor(weights, prefix, "k_sconv.static_w", &.{ 4, kv_width });
            self.v_conv = try self.tensor(weights, prefix, "v_sconv.static_w", &.{ 4, kv_width });
            self.k_conv_proj = try self.tensor(weights, prefix, "k_sconv.weight_proj", &.{ dyn_width, hidden });
            self.v_conv_proj = try self.tensor(weights, prefix, "v_sconv.weight_proj", &.{ dyn_width, hidden });
        }

        // The relative-logit kernel reads the projection one distance at a time.
        {
            const t = try weights.getFmt("{s}rel_logits_proj.proj", .{prefix});
            try expectShape(t, &.{ d_rel, rel_extent });
            const src = t.as(u16);
            const transposed = try gpa.alloc(u16, d_rel * rel_extent);
            defer gpa.free(transposed);
            for (0..rel_extent) |dist| {
                for (0..d_rel) |k| transposed[dist * d_rel + k] = src[k * rel_extent + dist];
            }
            self.rel_proj_t = try gpu.allocFrom(u16, transposed);
            self.own(self.rel_proj_t);
        }

        try acquireWorkspace(gpu, max_tokens);
        return self;
    }

    pub fn deinit(self: *AttnLayer) void {
        for (self.owned[0..self.owned_len]) |p| self.gpu.free(p);
        self.owned_len = 0;
        releaseWorkspace(self.gpu);
    }

    fn own(self: *AttnLayer, p: DevicePtr) void {
        self.owned[self.owned_len] = p;
        self.owned_len += 1;
    }

    /// Kernel address of a bf16 tensor, copied to device memory if the file
    /// placed it at an address the 32-bit operand loads cannot use.
    fn tensor(self: *AttnLayer, weights: *const Weights, prefix: []const u8, name: []const u8, shape: []const u64) !DevicePtr {
        const t = try weights.getFmt("{s}{s}", .{ prefix, name });
        try expectShape(t, shape);
        if (t.ptr % 4 == 0) return t.ptr;
        const copy = try self.gpu.allocFrom(u8, t.bytes);
        self.own(copy);
        return copy;
    }

    /// Rows are `t` consecutive positions of one sequence starting at state.len.
    /// xq, xk, xv: bf16 [t, 2304] (the same pointer three times on local layers).
    /// out: bf16 [t, 2304]. Appends K/V and conv inputs for these positions to `state`.
    /// The launches are queued; results are valid after the caller synchronizes.
    pub fn forward(self: *AttnLayer, state: *AttnState, xq: DevicePtr, xk: DevicePtr, xv: DevicePtr, t: u32, out: DevicePtr) !void {
        return self.forwardOpts(state, xq, xk, xv, t, out, .{});
    }

    pub fn forwardOpts(
        self: *AttnLayer,
        state: *AttnState,
        xq: DevicePtr,
        xk: DevicePtr,
        xv: DevicePtr,
        t: u32,
        out: DevicePtr,
        opts: ForwardOptions,
    ) !void {
        if (state.is_local != self.is_local) return error.StateKindMismatch;
        if (t == 0 or t > self.max_tokens) return error.TokenCountOutOfRange;
        const gpu = self.gpu;
        const ws = &shared_workspace.?;
        const kn = &self.kernels;
        const fast = self.tier == .fast;
        const pos0 = state.len;
        try state.reserve(pos0 + t);

        // Projections. Each weight matrix is a separate launch; together they
        // read every weight byte once for up to 16 rows.
        const full = !opts.cache_only;
        try self.mark(null);
        // Decode-sized forwards run the projections that share an input (or
        // just run side by side) as one launch each.
        const multi = fast and t <= 8;
        if (full) {
            if (multi) {
                try self.linear.runMulti(&.{
                    .{ .x = xq, .w = self.wq, .y = ws.q, .n = q_width },
                    .{ .x = xq, .w = self.wr, .y = ws.r, .n = r_width },
                    .{ .x = xq, .w = self.wgate, .y = ws.gate, .n = q_width },
                    .{ .x = xq, .w = self.wsink, .y = ws.sink, .n = heads },
                }, t, hidden, .bf16);
            } else {
                try self.project(xq, self.wq, ws.q, t, q_width, hidden);
                try self.project(xq, self.wr, ws.r, t, r_width, hidden);
                try self.project(xq, self.wgate, ws.gate, t, q_width, hidden);
                try self.project(xq, self.wsink, ws.sink, t, heads, hidden);
            }
            try self.mark(.project_q);
        }
        if (multi and !self.is_local) {
            try self.linear.runMulti(&.{
                .{ .x = xk, .w = self.wk, .y = ws.k, .n = kv_width },
                .{ .x = xv, .w = self.wv, .y = ws.v, .n = kv_width },
                .{ .x = xk, .w = self.k_conv_proj, .y = ws.dk, .n = dyn_width },
                .{ .x = xv, .w = self.v_conv_proj, .y = ws.dv, .n = dyn_width },
            }, t, hidden, .bf16);
        } else if (multi) {
            try self.linear.runMulti(&.{
                .{ .x = xk, .w = self.wk, .y = ws.k, .n = kv_width },
                .{ .x = xv, .w = self.wv, .y = ws.v, .n = kv_width },
            }, t, hidden, .bf16);
        } else {
            try self.project(xk, self.wk, ws.k, t, kv_width, hidden);
            try self.project(xv, self.wv, ws.v, t, kv_width, hidden);
            if (!self.is_local) {
                try self.project(xk, self.k_conv_proj, ws.dk, t, dyn_width, hidden);
                try self.project(xv, self.v_conv_proj, ws.dv, t, dyn_width, hidden);
            }
        }
        try self.mark(.project_kv);

        const pages = state.pageTable();
        const pos_mask: u32 = state.posMask();
        const page_bits: u32 = state.pageBits();
        const win: u32 = if (self.is_local) window else 0;
        const nsplit: u32 = if (self.is_local) 1 else self.global_splits;
        if (nsplit < 1 or nsplit > 64) return error.SplitCountOutOfRange;
        // Local rows use at most 9 key blocks; the slot count is a power of two.
        const nslot: u32 = if (self.is_local) 16 else @max(4, std.math.ceilPowerOfTwo(u32, nsplit) catch unreachable);
        // A global launch reads the whole KV cache once per block of 8 warps
        // (40 tokens); a local one only its window.
        const batch_tokens: u32 = rel_tokens;
        const batch: u32 = @min(batch_tokens, partial_token_slots / nslot);

        // The K/V rows of a batch enter the cache before the batch attends, and
        // a local ring only keeps the window intact, so batches run in order.
        var row: u32 = 0;
        while (row < t) {
            const n = @min(batch, t - row);
            const pos = pos0 + row;
            try gpu.launch(if (fast) kn.kv_conv else kn.kv_conv_plain, .{ n, 2 * kv_heads, 1 }, .{ head_dim, 1, 1 }, .{
                ws.k,                                   ws.v,                                                         self.k_conv, self.v_conv,
                ws.dk,                                  ws.dv,                                                        state.conv,  pages,
                pos_mask,                               page_bits,                                                    pos0,        row,
                @as(u32, @intFromBool(!self.is_local)), if (self.is_local) static_conv_scale else dynamic_conv_scale, qk_clip,     rms_eps,
            });
            try self.mark(.kv_conv);
            if (full) {
                try gpu.launch(if (fast) kn.qr else kn.qr_plain, .{ n, 1, 1 }, .{ if (fast) 32 * heads else 32, 1, 1 }, .{
                    ws.q + @as(u64, row) * q_width * 2,
                    ws.r + @as(u64, row) * r_width * 2,
                    self.q_scale,
                    self.r_scale,
                    self.rel_proj_t,
                    ws.qc,
                    ws.rel,
                    pos,
                    @as(u32, @intFromBool(!self.is_local)),
                    tau_inv_floor,
                    tau_alpha,
                    qk_clip,
                    rel_clip,
                });
                try self.mark(.qr);
                const gate = ws.gate + @as(u64, row) * q_width * 2;
                const sink = ws.sink + @as(u64, row) * heads * 2;
                const y = ws.y + @as(u64, row) * q_width * 2;
                if (fast and n >= prefill_rows and !self.split_prefill) {
                    try gpu.launchShared(kn.prefill, .{ (n + 63) / 64, kv_heads, 1 }, .{ 384, 1, 1 }, prefill_smem, .{
                        ws.qc, ws.rel, pages, pos_mask, page_bits, pos, n, win, gate, sink, y, softmax_scale * log2e,
                    });
                    try self.mark(.core);
                } else if (fast) {
                    const slots_x: u32 = if (self.is_local)
                        ((pos + n - 1) >> 7) - firstBlock(pos) + 1
                    else
                        @min(nsplit, ((pos + n - 1) >> 7) + 1);
                    // 5 tokens per warp; 8 warps fill the register file of an SM.
                    const warps: u32 = @min(8, (n + 4) / 5);
                    const groups: u32 = (n + 5 * warps - 1) / (5 * warps);
                    try gpu.launch(kn.core, .{ slots_x, kv_heads, groups }, .{ 32 * warps, 1, 1 }, .{
                        ws.qc, ws.rel, pages, pos_mask, page_bits, pos, n, win, nsplit, nslot, ws.po, ws.pl, softmax_scale * log2e,
                    });
                    try self.mark(.core);
                    try gpu.launch(kn.combine, .{ n, heads, 1 }, .{ head_dim, 1, 1 }, .{ ws.po, ws.pl, gate, sink, y, pos, win, nsplit, nslot });
                } else {
                    try gpu.launch(kn.core_plain, .{ (n * heads + 63) / 64, 1, 1 }, .{ 64, 1, 1 }, .{
                        ws.qc, ws.rel, pages, pos_mask, page_bits, pos, n, win, gate, sink, y, softmax_scale,
                    });
                }
            }
            if (full) try self.mark(.combine);
            row += n;
        }
        if (full) {
            try self.project(ws.y, self.wo, out, t, hidden, q_width);
            try self.mark(.project_out);
        }
        state.len = pos0 + t;
        state.high_water = @max(state.high_water, state.len);
    }

    /// Attributes the time since the previous mark to `stage`.
    fn mark(self: *AttnLayer, stage: ?Profile.Stage) !void {
        const p = self.profile orelse return;
        try self.gpu.sync();
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        const now = @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
        if (stage) |st| p.ns[@backingInt(st)] += now - p.last;
        p.last = now;
    }

    /// y[m, n] = x[m, k] · w[n, k]^T in bf16.
    fn project(self: *AttnLayer, x: DevicePtr, w: DevicePtr, y: DevicePtr, m: u32, n: u32, k: u32) !void {
        if (self.tier == .fast) {
            try self.linear.run(x, w, y, m, n, k, .bf16);
        } else {
            try self.linear.runPlain(x, w, y, m, n, k, .bf16);
        }
    }
};

/// First 128-key block inside the window of a local query at `pos`.
fn firstBlock(pos: u32) u32 {
    return if (pos + 1 > window) (pos + 1 - window) >> 7 else 0;
}

fn expectShape(t: Tensor, shape: []const u64) !void {
    if (t.info.dtype != .BF16 or t.info.rank != shape.len or !std.mem.eql(u64, t.info.shape[0..shape.len], shape)) {
        std.log.err("attention tensor has shape {any} ({s}), expected {any}", .{ t.info.shape[0..t.info.rank], @tagName(t.info.dtype), shape });
        return error.UnexpectedTensorShape;
    }
}

/// KV cache + K/V conv state of one (layer, pass) of one sequence.
///
/// Local layers keep a ring of 2048 positions (the 1024-key window plus
/// `max_rollback`), global layers one 4 MiB page per 1024 positions,
/// allocated as the sequence grows. The conv state is a ring of the K and V
/// conv inputs of the last `conv_capacity` positions. Nothing is copied or
/// cleared on `truncate`: rows above `len` are never read before the forward
/// call that rewrites them.
pub const AttnState = struct {
    gpu: *cuda.Gpu,
    is_local: bool,
    /// Number of committed positions.
    len: u32 = 0,
    /// Highest length ever reached; bounds how far `truncate` may go back.
    high_water: u32 = 0,
    max_context: u32,
    /// Page addresses as read by the kernels (u64 each), in shared memory.
    table: []align(4096) u8,
    pages_allocated: u32 = 0,
    /// bf16 [conv_capacity][2][1024].
    conv: DevicePtr,

    pub fn init(gpu: *cuda.Gpu, is_local: bool, max_context: u32) !AttnState {
        const n_pages: usize = if (is_local) 1 else (@as(usize, max_context) + (1 << page_bits_global) - 1) >> page_bits_global;
        const table = try gpu.allocShared(std.mem.alignForward(usize, @max(n_pages, 1) * 8, 4096));
        errdefer gpu.freeShared(table);
        @memset(table, 0);
        const conv = try gpu.alloc(conv_bytes);
        errdefer gpu.free(conv);
        try gpu.fill32(conv, 0, conv_bytes / 4);
        var self: AttnState = .{ .gpu = gpu, .is_local = is_local, .max_context = max_context, .table = table, .conv = conv };
        if (is_local) try self.addPage();
        return self;
    }

    pub fn deinit(self: *AttnState) void {
        const entries = std.mem.bytesAsSlice(u64, self.table);
        for (entries[0..self.pages_allocated]) |p| self.gpu.free(p);
        self.gpu.free(self.conv);
        self.gpu.freeShared(self.table);
    }

    /// Drops positions >= new_len (speculative rows that were rejected).
    /// A following forward gives exactly the results it would have given had
    /// the dropped rows never been run, provided new_len is at most
    /// `max_rollback` below the highest length the state ever had.
    pub fn truncate(self: *AttnState, new_len: u32) void {
        std.debug.assert(new_len <= self.len);
        std.debug.assert(self.high_water - new_len <= max_rollback);
        self.len = new_len;
    }

    /// Bytes of device memory currently held by the state.
    pub fn bytes(self: *const AttnState) usize {
        return @as(usize, self.pages_allocated) * self.pageBytes() + conv_bytes + self.table.len;
    }

    pub fn pageTable(self: *const AttnState) DevicePtr {
        return @intFromPtr(self.table.ptr);
    }

    pub fn pageBits(self: *const AttnState) u32 {
        return if (self.is_local) page_bits_local else page_bits_global;
    }

    pub fn posMask(self: *const AttnState) u32 {
        return if (self.is_local) (1 << page_bits_local) - 1 else 0xffff_ffff;
    }

    fn pageBytes(self: *const AttnState) usize {
        return (@as(usize, 1) << @intCast(self.pageBits())) * kv_bytes_per_position;
    }

    /// Pages are zeroed so that keys the masks exclude are finite: an
    /// excluded key has probability 0, which must not meet an Inf or NaN.
    fn addPage(self: *AttnState) !void {
        const p = try self.gpu.alloc(self.pageBytes());
        errdefer self.gpu.free(p);
        try self.gpu.fill32(p, 0, self.pageBytes() / 4);
        std.mem.bytesAsSlice(u64, self.table)[self.pages_allocated] = p;
        self.pages_allocated += 1;
    }

    /// Makes room for positions below `len`.
    pub fn reserve(self: *AttnState, len: u32) !void {
        if (self.is_local) return;
        if (len > self.max_context) return error.ContextTooLong;
        const need = (len + (1 << page_bits_global) - 1) >> page_bits_global;
        while (self.pages_allocated < need) try self.addPage();
    }

    /// Copies the cached K and V of positions [pos, pos + n) to bf16
    /// [n, 8, 128] device buffers (for tests).
    pub fn readKv(self: *const AttnState, pos: u32, n: u32, k_out: DevicePtr, v_out: DevicePtr) !void {
        const f = try self.gpu.function("attn_read_kv");
        try self.gpu.launch(f, .{ n, 1, 1 }, .{ head_dim, 1, 1 }, .{ self.pageTable(), self.posMask(), self.pageBits(), pos, k_out, v_out });
    }

    /// Pretends `len` positions were written: the pages they need exist and
    /// hold the constant bf16 pattern `value` (for benchmarks).
    pub fn fillSynthetic(self: *AttnState, len: u32, value: u16) !void {
        try self.reserve(len);
        const word = @as(u32, value) | (@as(u32, value) << 16);
        const entries = std.mem.bytesAsSlice(u64, self.table);
        for (entries[0..self.pages_allocated]) |p| try self.gpu.fill32(p, word, self.pageBytes() / 4);
        try self.gpu.fill32(self.conv, word, conv_bytes / 4);
        self.len = len;
        self.high_water = len;
    }
};
