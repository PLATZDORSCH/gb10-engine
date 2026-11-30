//! DSpark speculative drafter of Inkling-2 (`mtp.safetensors`).
//!
//! For every committed position the drafter keeps, per draft layer, a context
//! key/value computed from four target-model feature taps. A draft cycle runs
//! an 8-row block [anchor, 7 masks] at positions P..P+7 (P = number of
//! committed positions = position of the anchor) through three dense
//! transformer layers that attend to the context and to the block itself,
//! then a recurrent Markov head turns mask row j into the distribution of the
//! token at position P+j, conditioned on the token drafted for P+j-1.
//!
//! Kernels: kernels/dspark.cu. Two tiers produce the same quantities: `.fast`
//! (tensor-core products, the default) and `.plain` (scalar transcription of
//! the reference math, for cross-checks).
const std = @import("std");
const cuda = @import("cuda.zig");
const Weights = @import("model/weights.zig").Weights;
const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;

pub const d_model = 2304;
pub const head_dim = 128;
pub const n_heads = 24;
pub const n_kv_heads = 8;
pub const n_layers = 3;
pub const block_rows = 8;
/// Tokens one block can draft.
pub const max_draft = block_rows - 1;
pub const markov_rank = 256;
pub const intermediate = 9216;
pub const window = 1024;
pub const rope_theta: f32 = 1e6;
pub const norm_eps: f32 = 1e-6;
/// Real vocabulary rows; logits cover exactly these.
pub const vocab = 200058;
/// Rows of the output head the tensor-core kernels touch (a multiple of 16).
const vocab16 = 200064;
const q_width = n_heads * head_dim;
const kv_width = n_kv_heads * head_dim;
const qkv_width = q_width + 2 * kv_width;
const row_bytes = d_model * 2;
const rnn_out = 3 * markov_rank;

/// Local layers (0 and 2) see the 1024 positions before the block plus the
/// block; their caches are rings. The extra slots allow `truncate` to drop up
/// to `max_rollback` positions without losing window contents.
pub const max_rollback = 40;
pub const ring_slots = window + block_rows + max_rollback;
const f_rnn_slots = 64;
/// Bytes of context state per position in the global layer (bf16 keys and
/// values of 8 KV heads); local layers use a fixed `ring_slots` of them.
pub const kv_bytes_per_position = 2 * kv_width * 2;

const commit_chunk = 256;
const max_attn_blocks = 16;
const attn_warps = 4;
const max_attn_splits = max_attn_blocks * attn_warps;

comptime {
    std.debug.assert(ring_slots % 16 == 0);
    std.debug.assert(max_rollback < f_rnn_slots);
}

pub fn isLocal(layer: usize) bool {
    return layer != 1;
}

pub const Tier = enum { plain, fast };

pub const DraftSampling = struct {
    /// 0 drafts greedily; otherwise tokens are drawn from softmax(q / temperature).
    temperature: f32 = 0,
    /// Request seed. Draft draws use their own noise stream of this seed (see
    /// kernels/dspark.cu), independent of verification and target sampling.
    seed: u64 = 0,
};

/// Points of a draft cycle at which `Drafter.trace` is called (tests).
pub const Stage = enum { embed, h_in, qkv_raw, qkv, attn, o, h_post, act, mlp, h_final, residual, base, rnn_context, rnn_raw, rnn_state, rnn_latent };

pub const Trace = struct {
    ctx: *anyopaque,
    func: *const fn (ctx: *anyopaque, stage: Stage, index: u32, ptr: DevicePtr, bytes: usize) void,
};

const Kernels = struct {
    fold: cuda.Function,
    rmsnorm: cuda.Function,
    add_rmsnorm: cuda.Function,
    embed_block: cuda.Function,
    mix: cuda.Function,
    qk_norm_rope: cuda.Function,
    ctx_k_norm_rope: cuda.Function,
    store_kv: cuda.Function,
    load_kv: cuda.Function,
    linear_plain: cuda.Function,
    gate_up_plain: cuda.Function,
    attn_plain: cuda.Function,
    gemm8: cuda.Function,
    gate_up8: cuda.Function,
    attn_fast: cuda.Function,
    attn_merge: cuda.Function,
    rnn_context: cuda.Function,
    rnn_context_fast: cuda.Function,
    rnn_step: cuda.Function,
    rnn_step_plain: cuda.Function,
    vocab_step_plain: cuda.Function,
    vocab_step: cuda.Function,
    pick: cuda.Function,
};

const Layer = struct {
    dflare_norm: DevicePtr,
    input_norm: DevicePtr,
    post_norm: DevicePtr,
    q_proj: DevicePtr,
    k_proj: DevicePtr,
    v_proj: DevicePtr,
    o_proj: DevicePtr,
    k_proj_ctx: DevicePtr,
    v_proj_ctx: DevicePtr,
    q_norm: DevicePtr,
    k_norm: DevicePtr,
    k_norm_ctx: DevicePtr,
    gate_proj: DevicePtr,
    up_proj: DevicePtr,
    down_proj: DevicePtr,
};

/// Host-visible words shared with the kernels.
const Shared = extern struct {
    fuse_alpha: [4][4]f32,
    anchor: u32,
    tokens: [block_rows]u32,
    /// [cos(64) | sin(64)] of the block positions, then of a commit chunk.
    block_cs: [block_rows][head_dim]f32,
    commit_cs: [commit_chunk][head_dim]f32,
};

pub const Drafter = struct {
    gpa: Allocator,
    gpu: *cuda.Gpu,
    k: Kernels,
    tier: Tier = .fast,
    trace: ?Trace = null,

    layers: [n_layers]Layer,
    final_norm: DevicePtr,
    mask_embed: DevicePtr,
    markov_dflare_norm: DevicePtr,
    markov_w1: DevicePtr,
    rnn_weight: DevicePtr,
    rnn_bias: DevicePtr,
    embed: DevicePtr,
    embed_norm: DevicePtr,
    unembed: DevicePtr,

    shared_mem: []align(4096) u8,
    shared: *Shared,
    inv_freq: [head_dim / 2]f32,

    /// Device allocation holding the drafter's own tensors.
    weights_dev: DevicePtr,
    /// Device copy of the output head made by `useDeviceOutputHead`, or 0.
    own_unembed: DevicePtr,

    /// Derived at load: unembed . hidden_out.weight (bf16 [vocab16, 256]) and
    /// unembed . hidden_out.bias (bf16 [vocab16]).
    fold_weight: DevicePtr,
    fold_bias: DevicePtr,

    // Block scratch, bf16 unless noted.
    res: DevicePtr, // [8, D] residual stream
    h: DevicePtr, // [8, D] sublayer input/output
    qkv: DevicePtr, // [8, 5120]
    attn: DevicePtr, // [8, 3072]
    act: DevicePtr, // [8, 9216]
    base: DevicePtr, // [8, vocab16] base logits
    rnn_ctx: DevicePtr, // f32 [7, 768]
    rnn_in: DevicePtr, // [2][512]: state and markov_w1 row, alternating per step
    rnn_latent: DevicePtr, // [256]
    rnn_raw: DevicePtr, // f32 [768]
    part_key: DevicePtr, // f32 [vocab16 / 64]
    part_id: DevicePtr, // u32 [vocab16 / 64]
    part_o: DevicePtr, // f32 attention partials
    part_ml: DevicePtr,
    /// fp32 [7, vocab]: soft-capped draft logits before temperature of the
    /// latest `draft` call, row s for drafted token s.
    q_logits: DevicePtr,

    // Commit scratch.
    mixed: DevicePtr, // [chunk, D]
    k_ctx: DevicePtr, // [chunk, 1024]
    v_ctx: DevicePtr, // [chunk, 1024]

    /// Builds the drafter from the tensors of `mtp.safetensors` (`w`, loaded
    /// with an empty prefix) and the target model's embedding table, embedding
    /// norm and output head (bf16 [201024, 2304]; rows < 200064 are read).
    /// Precomputes softmax(fuse_weight), the folded Markov output projection
    /// and the RoPE frequencies. The drafter's own tensors are copied to
    /// device memory, so `w` may be released afterwards; the three borrowed
    /// tensors must stay alive.
    pub fn init(gpa: Allocator, gpu: *cuda.Gpu, w: *const Weights, embed: DevicePtr, embed_norm: DevicePtr, unembed: DevicePtr) !Drafter {
        var self: Drafter = undefined;
        self.gpa = gpa;
        self.gpu = gpu;
        self.tier = .fast;
        self.trace = null;
        self.k = .{
            .fold = try gpu.function("dspark_fold"),
            .rmsnorm = try gpu.function("dspark_rmsnorm"),
            .add_rmsnorm = try gpu.function("dspark_add_rmsnorm"),
            .embed_block = try gpu.function("dspark_embed_block"),
            .mix = try gpu.function("dspark_mix"),
            .qk_norm_rope = try gpu.function("dspark_qk_norm_rope"),
            .ctx_k_norm_rope = try gpu.function("dspark_ctx_k_norm_rope"),
            .store_kv = try gpu.function("dspark_store_kv"),
            .load_kv = try gpu.function("dspark_load_kv"),
            .linear_plain = try gpu.function("dspark_linear_plain"),
            .gate_up_plain = try gpu.function("dspark_gate_up_plain"),
            .attn_plain = try gpu.function("dspark_attn_plain"),
            .gemm8 = try gpu.function("dspark_gemm8"),
            .gate_up8 = try gpu.function("dspark_gate_up8"),
            .attn_fast = try gpu.function("dspark_attn_fast"),
            .attn_merge = try gpu.function("dspark_attn_merge"),
            .rnn_context = try gpu.function("dspark_rnn_context"),
            .rnn_context_fast = try gpu.function("dspark_rnn_context_fast"),
            .rnn_step = try gpu.function("dspark_rnn_step"),
            .rnn_step_plain = try gpu.function("dspark_rnn_step_plain"),
            .vocab_step_plain = try gpu.function("dspark_vocab_step_plain"),
            .vocab_step = try gpu.function("dspark_vocab_step"),
            .pick = try gpu.function("dspark_pick"),
        };
        // The drafter's tensors move into one device allocation; `w` is not
        // referenced after init returns.
        var copy: WeightCopy = .{ .gpu = gpu, .base = 0, .capacity = w.bytesLoaded() + 64 * 64 };
        copy.base = try gpu.alloc(copy.capacity);
        errdefer gpu.free(copy.base);
        self.weights_dev = copy.base;
        self.own_unembed = 0;
        for (&self.layers, 0..) |*l, i| {
            l.* = .{
                .dflare_norm = try copy.layer(w, i, "dflare_norm.weight"),
                .input_norm = try copy.layer(w, i, "input_layernorm.weight"),
                .post_norm = try copy.layer(w, i, "post_attention_layernorm.weight"),
                .q_proj = try copy.layer(w, i, "self_attn.q_proj.weight"),
                .k_proj = try copy.layer(w, i, "self_attn.k_proj.weight"),
                .v_proj = try copy.layer(w, i, "self_attn.v_proj.weight"),
                .o_proj = try copy.layer(w, i, "self_attn.o_proj.weight"),
                .k_proj_ctx = try copy.layer(w, i, "self_attn.k_proj_ctx.weight"),
                .v_proj_ctx = try copy.layer(w, i, "self_attn.v_proj_ctx.weight"),
                .q_norm = try copy.layer(w, i, "self_attn.q_norm.weight"),
                .k_norm = try copy.layer(w, i, "self_attn.k_norm.weight"),
                .k_norm_ctx = try copy.layer(w, i, "self_attn.k_norm_ctx.weight"),
                .gate_proj = try copy.layer(w, i, "mlp.gate_proj.weight"),
                .up_proj = try copy.layer(w, i, "mlp.up_proj.weight"),
                .down_proj = try copy.layer(w, i, "mlp.down_proj.weight"),
            };
        }
        self.final_norm = try copy.put(w, "norm.weight");
        self.mask_embed = try copy.put(w, "mask_embed");
        self.markov_dflare_norm = try copy.put(w, "markov_head.dflare_norm.weight");
        self.markov_w1 = try copy.put(w, "markov_head.markov_w1.weight");
        self.rnn_weight = try copy.put(w, "markov_head.rnn_proj.weight");
        self.rnn_bias = try copy.put(w, "markov_head.rnn_proj.bias");
        if (unembed % 8 != 0) return error.MisalignedWeights;
        self.embed = embed;
        self.embed_norm = embed_norm;
        self.unembed = unembed;

        self.shared_mem = try gpu.allocShared(@sizeOf(Shared));
        errdefer gpu.freeShared(self.shared_mem);
        self.shared = @ptrCast(self.shared_mem.ptr);

        // softmax(fuse_weight) per row, fp32.
        const fuse = (try w.get("fuse_weight")).as(u16);
        for (0..4) |r| {
            var row: [4]f32 = undefined;
            var mx: f32 = -std.math.inf(f32);
            for (0..4) |t| {
                row[t] = bf16ToF32(fuse[r * 4 + t]);
                mx = @max(mx, row[t]);
            }
            var sum: f32 = 0;
            for (&row) |*v| {
                v.* = @exp(v.* - mx);
                sum += v.*;
            }
            for (0..4) |t| self.shared.fuse_alpha[r][t] = row[t] / sum;
        }
        // inv_freq[i] = theta^(-2i / 128), fp32 as the reference table builds it.
        for (&self.inv_freq, 0..) |*f, i| {
            const exponent = @as(f32, @floatFromInt(2 * i)) / @as(f32, head_dim);
            const power: f32 = @floatCast(std.math.pow(f64, rope_theta, exponent));
            f.* = 1.0 / power;
        }

        var allocs: std.ArrayList(DevicePtr) = .empty;
        defer allocs.deinit(gpa);
        errdefer for (allocs.items) |p| gpu.free(p);
        const A = struct {
            fn get(g: *cuda.Gpu, list: *std.ArrayList(DevicePtr), a: Allocator, bytes: usize) !DevicePtr {
                const p = try g.alloc(bytes);
                errdefer g.free(p);
                try list.append(a, p);
                return p;
            }
        };
        self.fold_weight = try A.get(gpu, &allocs, gpa, vocab16 * markov_rank * 2);
        self.fold_bias = try A.get(gpu, &allocs, gpa, vocab16 * 2);
        self.res = try A.get(gpu, &allocs, gpa, block_rows * row_bytes);
        self.h = try A.get(gpu, &allocs, gpa, block_rows * row_bytes);
        self.qkv = try A.get(gpu, &allocs, gpa, block_rows * qkv_width * 2);
        self.attn = try A.get(gpu, &allocs, gpa, block_rows * q_width * 2);
        self.act = try A.get(gpu, &allocs, gpa, block_rows * intermediate * 2);
        self.base = try A.get(gpu, &allocs, gpa, block_rows * vocab16 * 2);
        self.rnn_ctx = try A.get(gpu, &allocs, gpa, max_draft * rnn_out * 4);
        self.rnn_in = try A.get(gpu, &allocs, gpa, 2 * 2 * markov_rank * 2);
        self.rnn_latent = try A.get(gpu, &allocs, gpa, markov_rank * 2);
        self.rnn_raw = try A.get(gpu, &allocs, gpa, rnn_out * 4);
        self.part_key = try A.get(gpu, &allocs, gpa, (vocab16 / 64) * 4);
        self.part_id = try A.get(gpu, &allocs, gpa, (vocab16 / 64) * 4);
        self.part_o = try A.get(gpu, &allocs, gpa, max_attn_splits * n_heads * block_rows * head_dim * 4);
        self.part_ml = try A.get(gpu, &allocs, gpa, max_attn_splits * n_heads * block_rows * 2 * 4);
        self.q_logits = try A.get(gpu, &allocs, gpa, max_draft * vocab * 4);
        self.mixed = try A.get(gpu, &allocs, gpa, commit_chunk * row_bytes);
        self.k_ctx = try A.get(gpu, &allocs, gpa, commit_chunk * kv_width * 2);
        self.v_ctx = try A.get(gpu, &allocs, gpa, commit_chunk * kv_width * 2);

        try gpu.launch(self.k.fold, .{ vocab16, 1, 1 }, .{ markov_rank, 1, 1 }, .{
            unembed,                                        (try w.get("markov_head.hidden_out.weight")).ptr,
            (try w.get("markov_head.hidden_out.bias")).ptr, self.fold_weight,
            self.fold_bias,
        });
        try gpu.sync();
        return self;
    }

    pub fn deinit(self: *Drafter) void {
        const g = self.gpu;
        for ([_]DevicePtr{
            self.fold_weight, self.fold_bias, self.res,      self.h,          self.qkv,     self.attn,     self.act,
            self.base,        self.rnn_ctx,   self.rnn_in,   self.rnn_latent, self.rnn_raw, self.part_key, self.part_id,
            self.part_o,      self.part_ml,   self.q_logits, self.mixed,      self.k_ctx,   self.v_ctx,
        }) |p| g.free(p);
        g.free(self.weights_dev);
        if (self.own_unembed != 0) g.free(self.own_unembed);
        g.freeShared(self.shared_mem);
    }

    /// Copies the output-head rows the drafter reads into a device
    /// allocation (0.92 GB) and uses that copy from now on; the base-logit
    /// product then runs at about twice the rate it has on host-shared
    /// memory. `self.unembed` afterwards points at the copy, which other
    /// users of the head may share.
    pub fn useDeviceOutputHead(self: *Drafter) !void {
        if (self.own_unembed != 0) return;
        const bytes: usize = vocab16 * row_bytes;
        const p = try self.gpu.alloc(bytes);
        errdefer self.gpu.free(p);
        try self.gpu.copy(p, self.unembed, bytes);
        try self.gpu.sync();
        self.own_unembed = p;
        self.unembed = p;
    }

    /// Stores context K/V for `t` newly committed positions starting at
    /// state.len from the four taps (bf16 [t, 2304] each: the partial blocks
    /// entering target visits 5, 23, 41 and the final-norm output) and
    /// refreshes f_rnn, the Markov head's view of the last committed position.
    pub fn commit(self: *Drafter, state: *DraftState, taps: [4]DevicePtr, t: u32) !void {
        if (t == 0) return;
        const gpu = self.gpu;
        if (state.len + t + block_rows > state.capacity) return error.ContextFull;
        const alpha = self.sharedPtr(&self.shared.fuse_alpha);
        const cs = self.sharedPtr(&self.shared.commit_cs);
        var done: u32 = 0;
        while (done < t) {
            const n = @min(commit_chunk, t - done);
            const pos0 = state.len + done;
            for (0..n) |r| self.fillRope(&self.shared.commit_cs[r], pos0 + @as(u32, @intCast(r)));
            var src: [4]DevicePtr = undefined;
            for (taps, 0..) |p, i| src[i] = p + @as(u64, done) * row_bytes;
            for (&self.layers, 0..) |*l, i| {
                try gpu.launch(self.k.mix, .{ n, 1, 1 }, .{ 256, 1, 1 }, .{
                    src[0], src[1], src[2], src[3], alpha + i * 16, l.dflare_norm, self.mixed, norm_eps, @as(u32, 0), @as(u32, 0),
                });
                try self.linear(self.mixed, l.k_proj_ctx, self.k_ctx, kv_width, d_model, n, kv_width);
                try self.linear(self.mixed, l.v_proj_ctx, self.v_ctx, kv_width, d_model, n, kv_width);
                try gpu.launch(self.k.ctx_k_norm_rope, .{ n_kv_heads, n, 1 }, .{ 64, 1, 1 }, .{ self.k_ctx, l.k_norm_ctx, cs, norm_eps });
                try gpu.launch(self.k.store_kv, .{ n, 1, 1 }, .{ kv_width, 1, 1 }, .{
                    self.k_ctx, self.v_ctx, @as(u32, kv_width), @as(u32, kv_width), state.k[i], state.v[i], pos0, state.ring(i),
                });
            }
            // f_rnn of the positions a later truncate may make the last one.
            const tail = @min(t, max_rollback + 1);
            if (done + n > t - tail) {
                const first = @max(done, t - tail);
                const skip: u64 = first - done;
                try gpu.launch(self.k.mix, .{ done + n - first, 1, 1 }, .{ 256, 1, 1 }, .{
                    src[0] + skip * row_bytes, src[1] + skip * row_bytes, src[2] + skip * row_bytes, src[3] + skip * row_bytes,
                    alpha + 3 * 16,            self.markov_dflare_norm,   state.f_rnn,               norm_eps,
                    state.len + first,         @as(u32, f_rnn_slots),
                });
            }
            // The next chunk reuses the scratch and the position table.
            try gpu.sync();
            done += n;
        }
        state.len += t;
        state.high_water = @max(state.high_water, state.len);
    }

    /// Runs one draft block for the anchor token at position state.len and
    /// returns n <= 7 drafted token ids (valid until the next call). The
    /// draft distributions stay on the device in `q_logits` (fp32
    /// [n, 200058], soft-capped, before temperature) for verification.
    pub fn draft(self: *Drafter, state: *DraftState, anchor: u32, n: u32, sampling: DraftSampling) ![]const u32 {
        if (n == 0) return self.shared.tokens[0..0];
        if (n > max_draft) return error.DraftTooLong;
        if (state.len == 0) return error.NoContext;
        const gpu = self.gpu;
        const p0 = state.len;
        if (p0 + block_rows > state.capacity) return error.ContextFull;
        const rows = block_rows;

        self.shared.anchor = anchor;
        for (0..rows) |r| self.fillRope(&self.shared.block_cs[r], p0 + @as(u32, @intCast(r)));
        const cs = self.sharedPtr(&self.shared.block_cs);

        try gpu.launch(self.k.embed_block, .{ rows, 1, 1 }, .{ 256, 1, 1 }, .{
            self.embed, self.embed_norm, self.mask_embed, self.sharedPtr(&self.shared.anchor), self.res, norm_eps,
        });
        try self.emit(.embed, 0, self.res, rows * row_bytes);
        for (&self.layers, 0..) |*l, i| {
            const li: u32 = @intCast(i);
            if (i == 0) {
                try gpu.launch(self.k.rmsnorm, .{ rows, 1, 1 }, .{ d_model / 8, 1, 1 }, .{ self.res, l.input_norm, self.h, norm_eps });
            } else {
                try gpu.launch(self.k.add_rmsnorm, .{ rows, 1, 1 }, .{ d_model / 8, 1, 1 }, .{ self.h, self.res, l.input_norm, norm_eps });
            }
            try self.emit(.h_in, li, self.h, rows * row_bytes);
            try self.linear(self.h, l.q_proj, self.qkv, q_width, d_model, rows, qkv_width);
            try self.linear(self.h, l.k_proj, self.qkv + q_width * 2, kv_width, d_model, rows, qkv_width);
            try self.linear(self.h, l.v_proj, self.qkv + (q_width + kv_width) * 2, kv_width, d_model, rows, qkv_width);
            try self.emit(.qkv_raw, li, self.qkv, rows * qkv_width * 2);
            try gpu.launch(self.k.qk_norm_rope, .{ n_heads + n_kv_heads, rows, 1 }, .{ 64, 1, 1 }, .{ self.qkv, l.q_norm, l.k_norm, cs, norm_eps });
            try self.emit(.qkv, li, self.qkv, rows * qkv_width * 2);
            // The block's own keys and values join the cache at P..P+7.
            try gpu.launch(self.k.store_kv, .{ rows, 1, 1 }, .{ kv_width, 1, 1 }, .{
                self.qkv + q_width * 2, self.qkv + (q_width + kv_width) * 2, @as(u32, qkv_width), @as(u32, qkv_width),
                state.k[i],             state.v[i],                          p0,                  state.ring(i),
            });
            try self.attention(state, i, p0);
            try self.emit(.attn, li, self.attn, rows * q_width * 2);
            try self.linear(self.attn, l.o_proj, self.h, d_model, q_width, rows, d_model);
            try self.emit(.o, li, self.h, rows * row_bytes);
            try gpu.launch(self.k.add_rmsnorm, .{ rows, 1, 1 }, .{ d_model / 8, 1, 1 }, .{ self.h, self.res, l.post_norm, norm_eps });
            try self.emit(.h_post, li, self.h, rows * row_bytes);
            switch (self.tier) {
                .fast => try gpu.launch(self.k.gate_up8, .{ intermediate / 64, 1, 1 }, .{ 128, 1, 1 }, .{
                    self.h, l.gate_proj, l.up_proj, self.act, @as(u32, intermediate), @as(u32, d_model), @as(u32, rows),
                }),
                .plain => try gpu.launch(self.k.gate_up_plain, .{ intermediate / 256, rows, 1 }, .{ 256, 1, 1 }, .{
                    self.h, l.gate_proj, l.up_proj, self.act, @as(u32, intermediate), @as(u32, d_model),
                }),
            }
            try self.emit(.act, li, self.act, rows * intermediate * 2);
            try self.linear(self.act, l.down_proj, self.h, d_model, intermediate, rows, d_model);
            try self.emit(.mlp, li, self.h, rows * row_bytes);
        }
        try gpu.launch(self.k.add_rmsnorm, .{ rows, 1, 1 }, .{ d_model / 8, 1, 1 }, .{ self.h, self.res, self.final_norm, norm_eps });
        try self.emit(.h_final, 0, self.h, rows * row_bytes);
        try self.emit(.residual, 0, self.res, rows * row_bytes);

        // Base logits of all rows against the output head (row 0, the anchor,
        // is not sampled), then the sequential Markov head.
        try self.linear(self.h, self.unembed, self.base, vocab16, d_model, rows, vocab16);
        try self.emit(.base, 0, self.base, rows * vocab16 * 2);
        const f_rnn = state.f_rnn + @as(u64, (p0 - 1) % f_rnn_slots) * row_bytes;
        switch (self.tier) {
            .fast => try gpu.launch(self.k.rnn_context_fast, .{ rnn_out / 16, 1, 1 }, .{ 128, 1, 1 }, .{ self.h + row_bytes, f_rnn, self.rnn_weight, self.rnn_bias, self.rnn_ctx }),
            .plain => try gpu.launch(self.k.rnn_context, .{ 1, 1, 1 }, .{ rnn_out, 1, 1 }, .{ self.h + row_bytes, f_rnn, self.rnn_weight, self.rnn_bias, self.rnn_ctx }),
        }
        try self.emit(.rnn_context, 0, self.rnn_ctx, max_draft * rnn_out * 4);
        // rnn_in[step % 2] = [state | markov_w1[previous token]]; a step reads
        // one buffer and writes the state half of the other.
        const in_bytes = 2 * markov_rank * 2;
        try gpu.fill32(self.rnn_in, 0, markov_rank / 2);
        try gpu.copy(self.rnn_in + markov_rank * 2, self.markov_w1 + @as(u64, anchor) * markov_rank * 2, markov_rank * 2);
        const tokens = self.sharedPtr(&self.shared.tokens);
        const seed_lo: u32 = @truncate(sampling.seed);
        const seed_hi: u32 = @truncate(sampling.seed >> 32);
        for (0..n) |step| {
            const s: u32 = @intCast(step);
            const in = self.rnn_in + (step % 2) * in_bytes;
            const next = self.rnn_in + ((step + 1) % 2) * in_bytes;
            const step_args = .{ self.rnn_ctx + @as(u64, s) * rnn_out * 4, in, next, self.rnn_weight, self.rnn_latent, self.rnn_raw };
            switch (self.tier) {
                .fast => try gpu.launch(self.k.rnn_step, .{ markov_rank / 16, 1, 1 }, .{ 96, 1, 1 }, step_args),
                .plain => try gpu.launch(self.k.rnn_step_plain, .{ 1, 1, 1 }, .{ rnn_out, 1, 1 }, step_args),
            }
            try self.emit(.rnn_raw, s, self.rnn_raw, rnn_out * 4);
            try self.emit(.rnn_state, s, next, markov_rank * 2);
            try self.emit(.rnn_latent, s, self.rnn_latent, markov_rank * 2);
            // Draft noise stream: the step in the high seed word, the position
            // before the sampled token offset by 2^30.
            const pos: u32 = (p0 + s) +% (1 << 30);
            const args = .{
                self.base + @as(u64, s + 1) * vocab16 * 2, self.fold_weight, self.fold_bias, self.rnn_latent,
                self.q_logits + @as(u64, s) * vocab * 4,   self.part_key,    self.part_id,   @as(u32, vocab),
                seed_lo,                                   seed_hi ^ s,      pos,            sampling.temperature,
            };
            var parts: u32 = undefined;
            switch (self.tier) {
                .fast => {
                    parts = vocab16 / 64;
                    try gpu.launch(self.k.vocab_step, .{ parts, 1, 1 }, .{ 128, 1, 1 }, args);
                },
                .plain => {
                    parts = (vocab + 255) / 256;
                    try gpu.launch(self.k.vocab_step_plain, .{ parts, 1, 1 }, .{ 256, 1, 1 }, args);
                },
            }
            try gpu.launch(self.k.pick, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, .{ self.part_key, self.part_id, parts, tokens + @as(u64, s) * 4, self.markov_w1, next });
        }
        try gpu.sync();
        return self.shared.tokens[0..n];
    }

    /// Copies the context keys and values of `count` positions of one layer
    /// into `k_out` / `v_out` (bf16 [count, 8, 128] each; tests).
    pub fn readContext(self: *Drafter, state: *const DraftState, layer: usize, pos0: u32, count: u32, k_out: DevicePtr, v_out: DevicePtr) !void {
        try self.gpu.launch(self.k.load_kv, .{ count, 1, 1 }, .{ kv_width, 1, 1 }, .{ k_out, v_out, state.k[layer], state.v[layer], pos0, state.ring(layer) });
        try self.gpu.sync();
    }

    /// y[m] = bf16(x[m] . w^T) for m < rows; w is bf16 [n, k].
    fn linear(self: *Drafter, x: DevicePtr, w: DevicePtr, y: DevicePtr, n: u32, k: u32, rows: u32, y_stride: u32) !void {
        switch (self.tier) {
            .fast => {
                // Few weight rows: split K across the warps of a block.
                const split: u32 = if (n <= 4096) 1 else 0;
                const blocks = if (split != 0) n / 16 else (n + 63) / 64;
                try self.gpu.launch(self.k.gemm8, .{ blocks, (rows + 7) / 8, 1 }, .{ 128, 1, 1 }, .{ x, w, y, n, k, rows, y_stride, split });
            },
            .plain => try self.gpu.launch(self.k.linear_plain, .{ (n + 255) / 256, rows, 1 }, .{ 256, 1, 1 }, .{ x, w, y, n, k, y_stride }),
        }
    }

    fn attention(self: *Drafter, state: *const DraftState, layer: usize, p0: u32) !void {
        const gpu = self.gpu;
        const hi = p0 + block_rows;
        const local = isLocal(layer);
        const lo: u32 = if (local) p0 -| window else 0;
        const n_slots: u32 = if (local) ring_slots else std.mem.alignForward(u32, hi, 16);
        switch (self.tier) {
            .plain => try gpu.launch(self.k.attn_plain, .{ n_heads, block_rows, 1 }, .{ head_dim, 1, 1 }, .{
                self.qkv, state.k[layer], state.v[layer], self.attn, lo, hi, state.ring(layer), n_slots,
            }),
            .fast => {
                const groups = n_slots / 16;
                const blocks = std.math.clamp((groups + attn_warps * 24 - 1) / (attn_warps * 24), 1, max_attn_blocks);
                const splits = blocks * attn_warps;
                const per_warp = (groups + splits - 1) / splits;
                try gpu.launch(self.k.attn_fast, .{ blocks, n_kv_heads, 1 }, .{ attn_warps * 32, 1, 1 }, .{
                    self.qkv, state.k[layer], state.v[layer], self.part_o, self.part_ml, lo, hi, state.ring(layer), groups, per_warp,
                });
                try gpu.launch(self.k.attn_merge, .{ n_heads, block_rows, 1 }, .{ head_dim, 1, 1 }, .{ self.part_o, self.part_ml, self.attn, splits });
            },
        }
    }

    fn emit(self: *Drafter, stage: Stage, index: u32, ptr: DevicePtr, bytes: usize) !void {
        const t = self.trace orelse return;
        try self.gpu.sync();
        t.func(t.ctx, stage, index, ptr, bytes);
    }

    /// Device address of a field of the shared words.
    fn sharedPtr(self: *const Drafter, field: anytype) DevicePtr {
        _ = self;
        return @intFromPtr(field);
    }

    /// [cos | sin] of position * inv_freq, the angle formed in fp32.
    pub fn fillRope(self: *const Drafter, row: *[head_dim]f32, pos: u32) void {
        const p: f32 = @floatFromInt(pos);
        for (self.inv_freq, 0..) |f, i| {
            const angle: f64 = p * f;
            row[i] = @floatCast(@cos(angle));
            row[i + head_dim / 2] = @floatCast(@sin(angle));
        }
    }
};

/// Per-sequence drafter state: the context keys/values of the three draft
/// layers for the committed positions and f_rnn.
///
/// Memory: the global layer (1) holds 4096 bytes per position (8 KV heads x
/// 128 x bf16, keys and values); the local layers (0, 2) hold a fixed ring of
/// `ring_slots` positions (4.39 MB each) regardless of the context length.
pub const DraftState = struct {
    gpu: *cuda.Gpu,
    /// Committed positions; the next anchor sits at position `len`.
    len: u32 = 0,
    /// Largest `len` since the cache contents were last known to be intact.
    high_water: u32 = 0,
    /// Positions the global layer can hold, block included.
    capacity: u32,
    /// Keys [slot][8][128] and values [slot / 2][8][128][2] per layer, bf16.
    k: [n_layers]DevicePtr,
    v: [n_layers]DevicePtr,
    /// bf16 [f_rnn_slots][D]: mix row 3 of position p at index p % f_rnn_slots.
    f_rnn: DevicePtr,

    pub fn init(gpu: *cuda.Gpu, max_context: u32) !DraftState {
        var self: DraftState = .{
            .gpu = gpu,
            .capacity = std.mem.alignForward(u32, max_context + block_rows, 16),
            .k = @splat(0),
            .v = @splat(0),
            .f_rnn = 0,
        };
        errdefer self.deinit();
        for (0..n_layers) |i| {
            const slots: usize = if (isLocal(i)) ring_slots else self.capacity;
            const size = slots * kv_width * 2;
            self.k[i] = try gpu.alloc(size);
            self.v[i] = try gpu.alloc(size);
            // Masked slots still enter the tensor-core products with weight
            // zero, so they must hold finite values.
            try gpu.fill32(self.k[i], 0, size / 4);
            try gpu.fill32(self.v[i], 0, size / 4);
        }
        self.f_rnn = try gpu.alloc(f_rnn_slots * row_bytes);
        return self;
    }

    pub fn deinit(self: *DraftState) void {
        for (self.k) |p| if (p != 0) self.gpu.free(p);
        for (self.v) |p| if (p != 0) self.gpu.free(p);
        if (self.f_rnn != 0) self.gpu.free(self.f_rnn);
    }

    /// Drops the committed positions >= new_len in O(1). At most
    /// `max_rollback` positions below the highest length reached may be
    /// dropped; the ring caches and f_rnn keep exactly that much history.
    pub fn truncate(self: *DraftState, new_len: u32) void {
        std.debug.assert(new_len <= self.len);
        std.debug.assert(self.high_water - new_len <= max_rollback);
        self.len = new_len;
    }

    /// Bytes of device memory held by this state.
    pub fn bytes(self: *const DraftState) usize {
        return (2 * ring_slots + @as(usize, self.capacity)) * kv_bytes_per_position + f_rnn_slots * row_bytes;
    }

    fn ring(self: *const DraftState, layer: usize) u32 {
        _ = self;
        return if (isLocal(layer)) ring_slots else 0;
    }
};

/// Copies checkpoint tensors into one device allocation.
///
/// The tensor-core products walk 16 weight rows at a time. On the 4 KiB
/// pages of host-shared memory that pattern ran at about half the rate it
/// reaches on a device allocation (measured on the output head: 97 against
/// 201 GB/s), so the drafter keeps its own weights in device memory.
const WeightCopy = struct {
    gpu: *cuda.Gpu,
    base: DevicePtr,
    capacity: usize,
    used: usize = 0,

    fn put(self: *WeightCopy, w: *const Weights, name: []const u8) !DevicePtr {
        const t = try w.get(name);
        const size = std.mem.alignForward(usize, t.bytes.len, 64);
        if (self.used + size > self.capacity) return error.WeightCopyOverflow;
        const p = self.base + self.used;
        try self.gpu.upload(u8, p, t.bytes);
        self.used += size;
        return p;
    }

    fn layer(self: *WeightCopy, w: *const Weights, index: usize, comptime name: []const u8) !DevicePtr {
        var buf: [128]u8 = undefined;
        return self.put(w, try std.fmt.bufPrint(&buf, "layers.{d}.{s}", .{ index, name }));
    }
};

fn bf16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}
