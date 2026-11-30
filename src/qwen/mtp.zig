//! Qwen3.5 multi-token-prediction head used as the drafter.
//!
//! Row p of an MTP forward combines the target model's final-norm hidden
//! state at position p with the embedding of the token at position p + 1:
//!   x = fc([rms(embed(token)), rms(hidden)])
//! then runs one full-attention decoder layer (its own KV cache, rotary
//! position p) and the MTP norm; the shared output head turns the result into
//! the distribution of the token at position p + 2. Further drafts feed the
//! MTP output back in place of the target hidden state.
const std = @import("std");
const cuda = @import("../cuda.zig");
const qwen = @import("model.zig");
const gguf = @import("../gguf.zig");
const graphs = @import("graphs.zig");
const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;


pub const Mtp = struct {
    gpu: *cuda.Gpu,
    model: *qwen.Model,
    cfg: qwen.Config,
    max_rows: u32,
    // weights
    pre_fc_norm_embedding: DevicePtr,
    pre_fc_norm_hidden: DevicePtr,
    fc: qwen.Fp8Weight,
    in_norm: DevicePtr,
    post_norm: DevicePtr,
    q: qwen.Fp8Weight,
    k: qwen.Fp8Weight,
    v: qwen.Fp8Weight,
    o: qwen.Fp8Weight,
    q_norm: DevicePtr,
    k_norm: DevicePtr,
    gate: qwen.Fp8Weight,
    up: qwen.Fp8Weight,
    down: qwen.Fp8Weight,
    norm: DevicePtr,
    /// E4M3 copy of the shared output head, used for draft distributions.
    lm_head: qwen.Fp8Weight,
    owns_head: bool,
    /// The projections were quantized here (else they belong to the loader).
    owns_weights: bool = true,
    // buffers
    base: DevicePtr,
    ids: DevicePtr,
    /// bf16 [rows, D]: hidden-state inputs of the next forward.
    hidden_in: DevicePtr,
    emb: DevicePtr,
    e_norm: DevicePtr,
    h_norm: DevicePtr,
    cat: DevicePtr,
    x: DevicePtr,
    /// bf16 [rows, D]: MTP output after its final norm.
    out: DevicePtr,

    pub fn init(gpu: *cuda.Gpu, model: *qwen.Model, ck: *const qwen.Checkpoint, max_rows: u32) !Mtp {
        var self: Mtp = .{ .gpu = gpu, .model = model, .cfg = model.cfg, .max_rows = max_rows, .pre_fc_norm_embedding = 0, .pre_fc_norm_hidden = 0, .fc = .{}, .in_norm = 0, .post_norm = 0, .q = .{}, .k = .{}, .v = .{}, .o = .{}, .q_norm = 0, .k_norm = 0, .gate = .{}, .up = .{}, .down = .{}, .norm = 0, .lm_head = .{}, .owns_head = false, .base = 0, .ids = 0, .hidden_in = 0, .emb = 0, .e_norm = 0, .h_norm = 0, .cat = 0, .x = 0, .out = 0 };
        self.gpu = gpu;
        self.model = model;
        self.cfg = model.cfg;
        self.max_rows = max_rows;
        const c = model.cfg;
        const D = c.d_model;
        const l = "mtp.layers.0.";
        self.pre_fc_norm_embedding = try ck.get("mtp.pre_fc_norm_embedding.weight");
        self.pre_fc_norm_hidden = try ck.get("mtp.pre_fc_norm_hidden.weight");
        const mm = &model.linear;
        self.fc = try mm.quantizeFp8(try ck.get("mtp.fc.weight"), D, 2 * D);
        self.norm = try ck.get("mtp.norm.weight");
        self.in_norm = try ck.get(l ++ "input_layernorm.weight");
        self.post_norm = try ck.get(l ++ "post_attention_layernorm.weight");
        self.q = try mm.quantizeFp8(try ck.get(l ++ "self_attn.q_proj.weight"), c.qProjWidth(), D);
        self.k = try mm.quantizeFp8(try ck.get(l ++ "self_attn.k_proj.weight"), c.kvWidth(), D);
        self.v = try mm.quantizeFp8(try ck.get(l ++ "self_attn.v_proj.weight"), c.kvWidth(), D);
        self.o = try mm.quantizeFp8(try ck.get(l ++ "self_attn.o_proj.weight"), D, c.attn_heads * qwen.head_dim);
        self.q_norm = try ck.get(l ++ "self_attn.q_norm.weight");
        self.k_norm = try ck.get(l ++ "self_attn.k_norm.weight");
        self.gate = try mm.quantizeFp8(try ck.get(l ++ "mlp.gate_proj.weight"), c.ffn, D);
        self.up = try mm.quantizeFp8(try ck.get(l ++ "mlp.up_proj.weight"), c.ffn, D);
        self.down = try mm.quantizeFp8(try ck.get(l ++ "mlp.down_proj.weight"), D, c.ffn);
        // The target's E4M3 head serves the drafter too when it exists.
        self.owns_head = model.lm_head8.q == 0;
        self.lm_head = if (self.owns_head) try mm.quantizeFp8(model.lm_head, c.vocab, D) else model.lm_head8;
        try self.allocBuffers();
        return self;
    }

    /// Bonsai: the MTP layer (Q8_0) stored as block n_layers of the GGUF;
    /// draft logits come from the target's ternary head.
    pub fn initGguf(gpu: *cuda.Gpu, model: *qwen.Model, dev: *const gguf.DeviceTensors, max_rows: u32) !Mtp {
        var self: Mtp = undefined;
        self.gpu = gpu;
        self.model = model;
        self.cfg = model.cfg;
        self.max_rows = max_rows;
        self.owns_weights = false;
        self.owns_head = false;
        self.lm_head = model.lm_head8;
        const L = model.cfg.n_layers;
        const ptr = struct {
            fn f(dv: *const gguf.DeviceTensors, comptime name: []const u8, l: u32) !cuda.DevicePtr {
                return (try dv.getFmt("blk.{d}." ++ name, .{l})).ptr;
            }
        }.f;
        const weight = struct {
            fn f(dv: *const gguf.DeviceTensors, comptime name: []const u8, l: u32) !qwen.Weight {
                const e = try dv.getFmt("blk.{d}." ++ name, .{l});
                if (e.t.type != .Q8_0) return error.UnsupportedWeightType;
                return .{ .kind = .q8, .q = e.ptr, .scales = e.scales };
            }
        }.f;
        self.pre_fc_norm_embedding = try ptr(dev, "nextn.enorm.weight", L);
        self.pre_fc_norm_hidden = try ptr(dev, "nextn.hnorm.weight", L);
        self.fc = try weight(dev, "nextn.eh_proj.weight", L);
        self.norm = try ptr(dev, "nextn.shared_head_norm.weight", L);
        self.in_norm = try ptr(dev, "attn_norm.weight", L);
        self.post_norm = try ptr(dev, "post_attention_norm.weight", L);
        self.q = try weight(dev, "attn_q.weight", L);
        self.k = try weight(dev, "attn_k.weight", L);
        self.v = try weight(dev, "attn_v.weight", L);
        self.o = try weight(dev, "attn_output.weight", L);
        self.q_norm = try ptr(dev, "attn_q_norm.weight", L);
        self.k_norm = try ptr(dev, "attn_k_norm.weight", L);
        self.gate = try weight(dev, "ffn_gate.weight", L);
        self.up = try weight(dev, "ffn_up.weight", L);
        self.down = try weight(dev, "ffn_down.weight", L);
        try self.allocBuffers();
        return self;
    }

    fn allocBuffers(self: *Mtp) !void {
        const gpu = self.gpu;
        const c = self.cfg;
        const r: usize = self.max_rows;
        const row = c.rowBytes();
        const sizes = [_]usize{ r * 4, r * row, r * row, r * row, r * row, r * 2 * row, r * row, r * row };
        var total: usize = 0;
        for (sizes) |s| total += std.mem.alignForward(usize, s, 256);
        self.base = try gpu.alloc(total);
        var ptrs: [sizes.len]DevicePtr = undefined;
        var off: usize = 0;
        for (sizes, 0..) |s, i| {
            ptrs[i] = self.base + off;
            off += std.mem.alignForward(usize, s, 256);
        }
        self.ids = ptrs[0];
        self.hidden_in = ptrs[1];
        self.emb = ptrs[2];
        self.e_norm = ptrs[3];
        self.h_norm = ptrs[4];
        self.cat = ptrs[5];
        self.x = ptrs[6];
        self.out = ptrs[7];
    }

    /// Draft logits (fp32 [rows, vocab]) from rows of `out`, with the E4M3 head.
    pub fn logits(self: *Mtp, rows_ptr: DevicePtr, rows: u32, dst: DevicePtr) !void {
        if (self.cfg.ternary) return self.model.logits(rows_ptr, rows, dst);
        try self.model.linear.runFp8(rows_ptr, self.lm_head, dst, rows, self.cfg.vocab, self.cfg.d_model, .f32);
    }

    pub fn deinit(self: *Mtp) void {
        if (self.owns_weights) {
            inline for (.{ "fc", "q", "k", "v", "o", "gate", "up", "down" }) |f| {
                self.gpu.free(@field(self, f).q);
                self.gpu.free(@field(self, f).scales);
            }
        }
        if (self.owns_head) {
            self.gpu.free(self.lm_head.q);
            self.gpu.free(self.lm_head.scales);
        }
        self.gpu.free(self.base);
    }

    /// Runs `tokens.len` rows at positions pos0.. with hidden states from
    /// `hidden_in` (bf16 [rows, D]); writes the MTP KV cache at those
    /// positions and the outputs to `out`. Uses the target model's scratch,
    /// so the target's outputs must be consumed before calling this.
    pub fn forward(self: *Mtp, state: *State, pos0: u32, tokens: []const u32) !void {
        const t: u32 = @intCast(tokens.len);
        if (t == 0 or t > self.max_rows) return error.BadTokenCount;
        if (pos0 + t > state.capacity) return error.ContextFull;
        const m = self.model;
        const gpu = self.gpu;
        try gpu.upload(u32, self.ids, tokens);
        if (t <= qwen.max_verify) try gpu.upload(u32, m.s.pos + 4, &.{pos0});
        if (m.graphs != null and t <= qwen.max_verify and !m.profiling and m.dump_dir == null and !m.trace_sync) {
            const Ctx = struct {
                h: *Mtp,
                state: *State,
                pos0: u32,
                t: u32,
                fn record(x: @This()) anyerror!void {
                    return x.h.forwardCore(x.state, x.pos0, x.t);
                }
            };
            return m.graphs.?.run(.{ .shape = graphs.shape(3, t, 0), .buffers = graphs.hash(&.{ state.k_cache, state.v_cache }) }, Ctx{ .h = self, .state = state, .pos0 = pos0, .t = t }, Ctx.record);
        }
        return self.forwardCore(state, pos0, t);
    }

    /// The work of `forward` after the token ids and position are uploaded.
    fn forwardCore(self: *Mtp, state: *State, pos0: u32, t: u32) !void {
        const m = self.model;
        const gpu = self.gpu;
        const posp: DevicePtr = if (t <= qwen.max_verify) m.s.pos + 4 else 0;
        const c = self.cfg;
        const D = c.d_model;
        const k = &m.k;
        const s = &m.s;

        const grid_rows = .{ t, 1, 1 };
        const block = .{ 256, 1, 1 };
        const zero: DevicePtr = 0;
        try m.embedRows(self.ids, t, self.emb);
        try gpu.launch(k.add_rmsnorm, grid_rows, block, .{ self.emb, zero, self.pre_fc_norm_embedding, self.e_norm, qwen.eps });
        try gpu.launch(k.add_rmsnorm, grid_rows, block, .{ self.hidden_in, zero, self.pre_fc_norm_hidden, self.h_norm, qwen.eps });
        try gpu.launch(k.concat2, grid_rows, block, .{ self.e_norm, self.h_norm, self.cat });
        try m.proj(self.cat, self.fc, self.x, t, D, 2 * D);

        // One full-attention decoder layer.
        try gpu.launch(k.add_rmsnorm, grid_rows, block, .{ self.x, zero, self.in_norm, s.n, qwen.eps });
        try m.proj(s.n, self.q, s.qp, t, c.qProjWidth(), D);
        try m.proj(s.n, self.k, s.kp, t, c.kvWidth(), D);
        try m.proj(s.n, self.v, s.vp, t, c.kvWidth(), D);
        try gpu.launch(k.attn_prep, .{ t, c.attn_heads + 2 * c.kv_heads, 1 }, .{ qwen.head_dim, 1, 1 }, .{
            s.qp, s.kp, s.vp, self.q_norm, self.k_norm, s.q, s.gate, state.k_cache, state.v_cache, pos0, qwen.eps, posp,
        });
        try m.attention(state.k_cache, state.v_cache, pos0, t, posp);
        try m.proj(s.ao, self.o, s.mix, t, D, c.attn_heads * qwen.head_dim);
        try gpu.launch(k.add_rmsnorm, grid_rows, block, .{ self.x, s.mix, self.post_norm, s.n, qwen.eps });
        try m.proj(s.n, self.gate, s.g, t, c.ffn, D);
        try m.proj(s.n, self.up, s.u, t, c.ffn, D);
        const n_act: u64 = @as(u64, t) * c.ffn;
        try gpu.launch(k.silu_mul, .{ @intCast((n_act + 255) / 256), 1, 1 }, block, .{ s.g, s.u, s.act, n_act });
        try m.proj(s.act, self.down, s.mlp, t, D, c.ffn);
        try gpu.launch(k.add_rmsnorm, grid_rows, block, .{ self.x, s.mlp, self.norm, self.out, qwen.eps });
    }
};

/// KV cache of the MTP layer for one sequence, indexed by position.
pub const State = struct {
    gpu: *cuda.Gpu,
    kv_width: u32,
    capacity: u32,
    k_cache: DevicePtr,
    v_cache: DevicePtr,

    /// `kv_width`: Config.kvWidth() of the model.
    pub fn init(gpu: *cuda.Gpu, kv_width: u32, capacity: u32) !State {
        const size = @as(usize, capacity) * kv_width * 2;
        const kc = try gpu.alloc(size);
        errdefer gpu.free(kc);
        const vc = try gpu.alloc(size);
        return .{ .gpu = gpu, .kv_width = kv_width, .capacity = capacity, .k_cache = kc, .v_cache = vc };
    }

    pub fn deinit(self: *State) void {
        self.gpu.free(self.k_cache);
        self.gpu.free(self.v_cache);
    }

    /// Makes room for `capacity` positions, keeping every existing entry.
    pub fn reserve(self: *State, capacity: u32) !void {
        if (capacity <= self.capacity) return;
        const next = try State.init(self.gpu, self.kv_width, capacity);
        const keep = @as(usize, self.capacity) * self.kv_width * 2;
        try self.gpu.copy(next.k_cache, self.k_cache, keep);
        try self.gpu.copy(next.v_cache, self.v_cache, keep);
        self.deinit();
        self.* = next;
    }

    pub fn bytes(self: *const State) usize {
        return 2 * @as(usize, self.capacity) * self.kv_width * 2;
    }
};
