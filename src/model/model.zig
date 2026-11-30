//! Inkling-2 target model: the 48-visit schedule that ties attention and MoE
//! sublayers together with block attention residuals and loop controllers.
//!
//! 24 stored layers are visited 48 times per token: layers 0..5 once (prelude),
//! layers 6..17 three times with shared weights (core passes), layers 18..23
//! once (coda). There is no single residual stream. The hidden state is a
//! stack of completed 6-layer blocks plus the running partial block; every
//! sublayer input is a learned softmax mix over them.
const std = @import("std");
const cuda = @import("../cuda.zig");
const Weights = @import("weights.zig").Weights;
const attention = @import("attention.zig");
const moe = @import("moe.zig");
const Linear = @import("linear.zig").Linear;
const util = @import("../util.zig");
const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;

pub const d_model = 2304;
pub const n_layers = 24;
pub const core_start = 6;
pub const core_end = 18;
pub const n_passes = 3;
pub const block_layers = 6;
pub const n_visits = core_start + n_passes * (core_end - core_start) + (n_layers - core_end);
/// Vocabulary rows that are real tokens; the embedding tables are padded beyond.
pub const vocab = 200058;
pub const logit_softcap: f32 = 30.0;
pub const norm_eps: f32 = 1e-6;
const mix_eps: f32 = 1e-6;
const sconv_scale: f32 = 0.4472135954999579; // 5^-0.5
const sconv_ring = 16;
const loop_streams = 4; // attention q input, k input, v input, MLP input
const loop_rank = 64;
/// down [rank, 2D] + gain [D, rank] + forget [D, rank], bf16.
const controller_bytes = loop_rank * 2 * row_bytes + 2 * d_model * loop_rank * 2;
const trunk_threads = 256;
const row_bytes = d_model * 2; // one bf16 row
/// Visits whose input (the running partial block) the drafter reads, in
/// addition to the final-norm output.
pub const tap_visits = [3]u8{ 5, 23, 41 };

pub const Visit = struct { layer: u8, pass: u8 };

pub const visits: [n_visits]Visit = blk: {
    var v: [n_visits]Visit = undefined;
    var n: usize = 0;
    for (0..core_start) |i| {
        v[n] = .{ .layer = i, .pass = 0 };
        n += 1;
    }
    for (0..n_passes) |p| for (core_start..core_end) |i| {
        v[n] = .{ .layer = i, .pass = p };
        n += 1;
    };
    for (core_end..n_layers) |i| {
        v[n] = .{ .layer = i, .pass = 0 };
        n += 1;
    }
    break :blk v;
};

pub fn isLocal(layer: usize) bool {
    return layer % block_layers != block_layers - 1;
}

const Kernels = struct {
    embed_norm: cuda.Function,
    rms_norm: cuda.Function,
    attn_res: cuda.Function,
    blend_pair: cuda.Function,
    blend_final: cuda.Function,
    sconv: cuda.Function,
    ring_store: cuda.Function,
    unembed: cuda.Function,
    softcap: cuda.Function,
};

const Layer = struct {
    attn: attention.AttnLayer,
    mlp: moe.MoeLayer,
    local: bool,
    /// bf16 [1 or 3, D]: attn_norm on local layers; q/k/v input norms on global ones.
    attn_norm: DevicePtr,
    mlp_norm: DevicePtr,
    attn_sconv: DevicePtr,
    mlp_sconv: DevicePtr,
    /// Loop controllers of core layers, indexed by stream.
    down: [loop_streams]DevicePtr = @splat(0),
    gain: [loop_streams]DevicePtr = @splat(0),
    forget: [loop_streams]DevicePtr = @splat(0),

    fn attnInputs(l: *const Layer) u32 {
        return if (l.local) 1 else 3;
    }
};

/// Per-sequence state: one KV cache and two hidden-stream conv rings per visit.
pub const Sequence = struct {
    gpu: *cuda.Gpu,
    len: u32 = 0,
    attn: [n_visits]attention.AttnState,
    /// bf16 [n_visits][2][sconv_ring][D]: conv inputs of the attention-output
    /// and MLP-output streams at index (position % sconv_ring).
    rings: DevicePtr,

    pub fn init(gpu: *cuda.Gpu, max_context: u32) !Sequence {
        var self: Sequence = .{ .gpu = gpu, .attn = undefined, .rings = 0 };
        var made: usize = 0;
        errdefer for (self.attn[0..made]) |*s| s.deinit();
        for (visits, 0..) |v, i| {
            self.attn[i] = try attention.AttnState.init(gpu, isLocal(v.layer), max_context);
            made = i + 1;
        }
        self.rings = try gpu.alloc(n_visits * 2 * sconv_ring * row_bytes);
        return self;
    }

    pub fn deinit(self: *Sequence) void {
        for (&self.attn) |*s| s.deinit();
        self.gpu.free(self.rings);
    }

    /// Drops positions >= new_len, e.g. rejected speculative rows. At most
    /// sconv_ring - 3 rows of the latest forward may be dropped this way.
    pub fn truncate(self: *Sequence, new_len: u32) void {
        std.debug.assert(new_len <= self.len);
        self.len = new_len;
        for (&self.attn) |*s| s.truncate(new_len);
    }

    fn ring(self: *const Sequence, visit: usize, stream: usize) DevicePtr {
        return self.rings + (visit * 2 + stream) * sconv_ring * row_bytes;
    }
};

/// Scratch buffers for one forward of up to `max_tokens` rows.
const Scratch = struct {
    stack: [5]DevicePtr, // bf16 [T, D] each: completed blocks, then the partial
    prelude_partial: DevicePtr,
    bank: [2]DevicePtr,
    in_bf16: DevicePtr, // bf16 [3, T, D]: normalized attention inputs
    in_f32: DevicePtr, // f32 [3, T, D]: unnormalized mixes awaiting a blend
    prelude_dests: DevicePtr, // f32 [1, T, D]
    messages: DevicePtr, // f32 [4, T, D]
    attn_in: DevicePtr, // bf16 [3, T, D]: blended attention inputs
    attn_partial: DevicePtr,
    attn_out: DevicePtr,
    mlp_in: DevicePtr, // bf16 [T, D]
    mlp_in_f32: DevicePtr, // f32 [T, D]
    moe_out: DevicePtr,
    ids: DevicePtr, // u32 [T]
    pair: DevicePtr, // bf16 [T, 2D]: controller input
    hidden: DevicePtr, // bf16 [T, rank]
    gain: DevicePtr, // f32 [T, D]
    forget: DevicePtr, // f32 [T, D]
};

/// Wall time per stage of the forward pass, measured with a device
/// synchronization after each stage (which itself slows the forward down).
pub const Profile = struct {
    pub const Stage = enum { embed, inputs, attention, attn_conv, mlp_mix, moe, mlp_conv, next_mix, copies };
    ns: [@typeInfo(Stage).@"enum".field_names.len]u64 = @splat(0),
    last: u64 = 0,

    fn start(p: *Profile) void {
        p.last = util.nowNs();
    }
    fn mark(p: *Profile, gpu: *cuda.Gpu, stage: Stage) void {
        gpu.sync() catch {};
        const now = util.nowNs();
        p.ns[@intFromEnum(stage)] += now - p.last;
        p.last = now;
    }
    pub fn report(p: *const Profile, forwards: u64) void {
        var total: u64 = 0;
        for (p.ns) |n| total += n;
        std.debug.print("  forward profile ({d} forwards, {d:.2} ms each):", .{ forwards, @as(f64, @floatFromInt(total)) / 1e6 / @as(f64, @floatFromInt(@max(forwards, 1))) });
        inline for (@typeInfo(Stage).@"enum".field_names, 0..) |name, i| {
            std.debug.print(" {s} {d:.2}", .{ name, @as(f64, @floatFromInt(p.ns[i])) / 1e6 / @as(f64, @floatFromInt(@max(forwards, 1))) });
        }
        std.debug.print(" ms\n", .{});
    }
};

pub const Output = struct {
    /// bf16 [t, D]: final-norm output, the input of the output head.
    hidden: DevicePtr,
    /// bf16 [t, D] each: the partial block entering visits 5, 23 and 41.
    taps: [3]DevicePtr,
};

pub const Model = struct {
    gpa: Allocator,
    gpu: *cuda.Gpu,
    max_tokens: u32,
    k: Kernels,
    linear: Linear,
    /// Use the scalar output head instead of the tensor-core one.
    plain_head: bool = false,
    /// Debugging aid: when set, every forward writes its per-visit tensors
    /// there as raw files named v<visit>_<name>.bin.
    dump_dir: ?[]const u8 = null,
    /// Debugging aid: directory with the reference's per-visit dumps. After a
    /// stage's own result is dumped it is replaced by the reference's, so
    /// every stage is measured on reference inputs.
    force_dir: ?[]const u8 = null,
    profile: ?*Profile = null,
    layers: []Layer,
    embed: DevicePtr,
    unembed: DevicePtr,
    embed_norm: DevicePtr,
    final_norm: DevicePtr,
    /// f32 queries, pre-scaled by D^-0.5.
    attn_queries: [n_layers]DevicePtr, // index i: query set for the inputs of layer i (unused for i = 0)
    mlp_queries: DevicePtr, // [n_layers, D]
    output_query: DevicePtr, // [1, D]
    message_queries: DevicePtr, // [core layers, 4, D]
    derived: []align(4096) u8,
    controllers: DevicePtr,
    s: Scratch,
    out: Output,

    pub fn init(gpa: Allocator, gpu: *cuda.Gpu, w: *const Weights, max_tokens: u32) !Model {
        var self: Model = undefined;
        self.gpa = gpa;
        self.gpu = gpu;
        self.max_tokens = max_tokens;
        self.plain_head = false;
        self.dump_dir = null;
        self.force_dir = null;
        self.profile = null;
        self.linear = try Linear.init(gpu);
        self.k = .{
            .embed_norm = try gpu.function("trunk_embed_norm"),
            .rms_norm = try gpu.function("trunk_rms_norm"),
            .attn_res = try gpu.function("trunk_attn_res"),
            .blend_pair = try gpu.function("trunk_blend_pair"),
            .blend_final = try gpu.function("trunk_blend_final"),
            .sconv = try gpu.function("trunk_sconv"),
            .ring_store = try gpu.function("trunk_ring_store"),
            .unembed = try gpu.function("trunk_unembed"),
            .softcap = try gpu.function("trunk_softcap"),
        };
        self.embed = (try w.get("model.llm.embed.weight")).ptr;
        self.unembed = (try w.get("model.llm.unembed.weight")).ptr;
        self.embed_norm = (try w.get("model.llm.embed_norm.weight")).ptr;
        self.final_norm = (try w.get("model.llm.norm.weight")).ptr;

        // Derived tensors live in one shared allocation filled by the CPU:
        // scaled queries and the stacked input norms of global layers.
        const q_rows = queryRows();
        const norm_rows = 3 * (n_layers / block_layers);
        self.derived = try gpu.allocShared(q_rows * d_model * 4 + norm_rows * row_bytes);
        errdefer gpu.freeShared(self.derived);
        const q_all = std.mem.bytesAsSlice(f32, self.derived[0 .. q_rows * d_model * 4]);
        const scale: f32 = 1.0 / @sqrt(@as(f32, d_model));
        var q_next: usize = 0;
        self.attn_queries[0] = 0;
        for (1..n_layers) |i| {
            const src = try w.getFmt("model.llm.attn_res.attn_queries.{d}", .{i - 1});
            const rows: usize = if (isLocal(i)) 1 else 3;
            if (src.info.elements() != rows * d_model) return error.UnexpectedQueryShape;
            self.attn_queries[i] = putScaled(q_all, &q_next, src.as(f32), scale);
        }
        self.mlp_queries = @intFromPtr(q_all.ptr) + q_next * 4;
        for (0..n_layers) |i| {
            const src = try w.getFmt("model.llm.attn_res.mlp_queries.{d}", .{i});
            _ = putScaled(q_all, &q_next, src.as(f32), scale);
        }
        self.output_query = putScaled(q_all, &q_next, (try w.get("model.llm.attn_res.output_query")).as(f32), scale);
        // Message queries per core layer in stream order (attn, k, v, mlp):
        // the checkpoint stores (attn, mlp) and (k, v) pairs per layer.
        {
            const am = (try w.get("model.llm.middle_cycle_cross_pass_queries")).as(f32);
            const kv = (try w.get("model.llm.middle_cycle_cross_pass_kv_queries")).as(f32);
            self.message_queries = @intFromPtr(q_all.ptr) + q_next * 4;
            for (0..core_end - core_start) |c| {
                const pair = c * 2 * d_model;
                _ = putScaled(q_all, &q_next, am[pair..][0..d_model], scale);
                _ = putScaled(q_all, &q_next, kv[pair..][0..d_model], scale);
                _ = putScaled(q_all, &q_next, kv[pair + d_model ..][0..d_model], scale);
                _ = putScaled(q_all, &q_next, am[pair + d_model ..][0..d_model], scale);
            }
        }
        std.debug.assert(q_next == q_rows * d_model);
        const norms = self.derived[q_rows * d_model * 4 ..];
        var norm_next: usize = 0;

        self.controllers = try gpu.alloc((core_end - core_start) * loop_streams * controller_bytes);
        self.layers = try gpa.alloc(Layer, n_layers);
        var made: usize = 0;
        errdefer {
            for (self.layers[0..made]) |*l| {
                l.attn.deinit();
                l.mlp.deinit();
            }
            gpa.free(self.layers);
        }
        for (0..n_layers) |i| {
            const local = isLocal(i);
            var attn_norm: DevicePtr = undefined;
            if (local) {
                attn_norm = (try w.getFmt("model.llm.layers.{d}.attn_norm.weight", .{i})).ptr;
            } else {
                attn_norm = @intFromPtr(norms.ptr) + norm_next;
                for ([_][]const u8{ "q", "k", "v" }) |which| {
                    const src = try w.getFmt("model.llm.layers.{d}.{s}_input_norm.weight", .{ i, which });
                    @memcpy(norms[norm_next..][0..row_bytes], src.bytes);
                    norm_next += row_bytes;
                }
            }
            var attn = try attention.AttnLayer.init(gpa, gpu, w, @intCast(i), max_tokens);
            errdefer attn.deinit();
            const mlp = try moe.MoeLayer.init(gpa, gpu, w, @intCast(i), max_tokens);
            self.layers[i] = .{
                .attn = attn,
                .mlp = mlp,
                .local = local,
                .attn_norm = attn_norm,
                .mlp_norm = (try w.getFmt("model.llm.layers.{d}.mlp_norm.weight", .{i})).ptr,
                .attn_sconv = (try w.getFmt("model.llm.layers.{d}.attn_sconv.weight", .{i})).ptr,
                .mlp_sconv = (try w.getFmt("model.llm.layers.{d}.mlp_sconv.weight", .{i})).ptr,
            };
            made = i + 1;
            if (i >= core_start and i < core_end) {
                for ([_][]const u8{ "attn", "k", "v", "mlp" }, 0..) |stream, s| {
                    const l = &self.layers[i];
                    // The controller weights go into device memory: the
                    // tensor-core product needs 4-byte aligned operands.
                    const slot = self.controllers + ((i - core_start) * loop_streams + s) * controller_bytes;
                    l.down[s] = slot;
                    l.gain[s] = slot + loop_rank * 2 * row_bytes;
                    l.forget[s] = l.gain[s] + d_model * loop_rank * 2;
                    try gpu.upload(u8, l.down[s], (try w.getFmt("model.llm.layers.{d}.controllers.{s}.down_weight", .{ i, stream })).bytes);
                    try gpu.upload(u8, l.gain[s], (try w.getFmt("model.llm.layers.{d}.controllers.{s}.gain_weight", .{ i, stream })).bytes);
                    try gpu.upload(u8, l.forget[s], (try w.getFmt("model.llm.layers.{d}.controllers.{s}.forget_weight", .{ i, stream })).bytes);
                }
            }
        }

        const t: usize = max_tokens;
        const rows = t * row_bytes;
        const frows = t * d_model * 4;
        // One allocation for all scratch rows keeps this simple; sizes in bytes.
        const sizes = [_]usize{
            rows, rows, rows, rows, rows, // stack
            rows, // prelude_partial
            rows, rows, // bank
            3 * rows, 3 * frows, frows, 4 * frows, 3 * rows, // in_bf16, in_f32, prelude_dests, messages, attn_in
            rows, rows, rows, frows, rows, // attn_partial, attn_out, mlp_in, mlp_in_f32, moe_out
            t * 4, // ids
            rows, rows, rows, rows, // hidden, taps
            2 * rows, t * loop_rank * 2, frows, frows, // controller pair, hidden, gain, forget
        };
        var total: usize = 0;
        for (sizes) |sz| total += std.mem.alignForward(usize, sz, 256);
        const base = try gpu.alloc(total);
        var ptrs: [sizes.len]DevicePtr = undefined;
        var off: usize = 0;
        for (sizes, 0..) |sz, i| {
            ptrs[i] = base + off;
            off += std.mem.alignForward(usize, sz, 256);
        }
        self.s = .{
            .stack = ptrs[0..5].*,
            .prelude_partial = ptrs[5],
            .bank = ptrs[6..8].*,
            .in_bf16 = ptrs[8],
            .in_f32 = ptrs[9],
            .prelude_dests = ptrs[10],
            .messages = ptrs[11],
            .attn_in = ptrs[12],
            .attn_partial = ptrs[13],
            .attn_out = ptrs[14],
            .mlp_in = ptrs[15],
            .mlp_in_f32 = ptrs[16],
            .moe_out = ptrs[17],
            .ids = ptrs[18],
            .pair = ptrs[23],
            .hidden = ptrs[24],
            .gain = ptrs[25],
            .forget = ptrs[26],
        };
        self.out = .{ .hidden = ptrs[19], .taps = ptrs[20..23].* };
        return self;
    }

    pub fn deinit(self: *Model) void {
        for (self.layers) |*l| {
            l.attn.deinit();
            l.mlp.deinit();
        }
        self.gpa.free(self.layers);
        self.gpu.free(self.s.stack[0]);
        self.gpu.free(self.controllers);
        self.gpu.freeShared(self.derived);
    }

    fn queryRows() usize {
        var rows: usize = 0;
        for (1..n_layers) |i| rows += if (isLocal(i)) 1 else 3;
        return rows + n_layers + 1 + (core_end - core_start) * loop_streams;
    }

    fn putScaled(dst: []align(1) f32, next: *usize, src: []align(1) const f32, scale: f32) DevicePtr {
        const out = dst[next.*..][0..src.len];
        for (out, src) |*o, v| o.* = v * scale;
        next.* += src.len;
        return @intFromPtr(out.ptr);
    }

    /// Runs `ids.len` consecutive tokens of `seq` (appended at seq.len) through
    /// the model. Results are in `self.out` until the next call.
    pub fn forward(self: *Model, seq: *Sequence, ids: []const u32) !void {
        const t: u32 = @intCast(ids.len);
        if (t == 0 or t > self.max_tokens) return error.BadTokenCount;
        const gpu = self.gpu;
        const s = &self.s;
        const pos0 = seq.len;
        if (self.profile) |p| p.start();
        try gpu.upload(u32, s.ids, ids);
        try gpu.launch(self.k.embed_norm, .{ t, 1, 1 }, .{ trunk_threads, 1, 1 }, .{ s.ids, self.embed, self.embed_norm, s.stack[0], norm_eps });

        try self.dump(0, "embeds", s.stack[0], t * row_bytes);
        if (self.profile) |p| p.mark(gpu, .embed);
        var nb: u32 = 0; // completed blocks; stack[nb] is the running partial block
        var prelude_blocks: u32 = 0;
        var have_prelude_dests = false;
        // Where the current layer's attention inputs are: bf16 normalized rows,
        // fp32 mixes that still need a blend (loop passes after the first), or
        // nothing yet (layer 0 normalizes the embeddings itself).
        var inputs: enum { none, normed, mixes } = .none;
        var mixes_src: DevicePtr = s.in_f32;

        for (visits, 0..) |visit, v| {
            const i: usize = visit.layer;
            const looped = visit.pass > 0;
            const layer = &self.layers[i];
            if (i == core_start and !looped) {
                prelude_blocks = nb;
                try gpu.copy(s.prelude_partial, s.stack[nb], t * row_bytes);
            } else if (i == core_start) {
                // Every pass restarts from the prelude state; the previous pass's
                // block and partial become the bank the messages are read from.
                std.debug.assert(nb == prelude_blocks + 2);
                try gpu.copy(s.bank[0], s.stack[prelude_blocks + 1], t * row_bytes);
                try gpu.copy(s.bank[1], s.stack[prelude_blocks + 2], t * row_bytes);
                nb = prelude_blocks;
                try gpu.copy(s.stack[nb], s.prelude_partial, t * row_bytes);
                if (!have_prelude_dests) {
                    try self.mix(s.stack[0..nb], s.prelude_partial, 0, self.attn_queries[i], 1, 0, s.prelude_dests, t);
                    have_prelude_dests = true;
                }
                inputs = .mixes;
                mixes_src = s.prelude_dests;
            }
            for (tap_visits, 0..) |tv, n| {
                if (tv == v) try gpu.copy(self.out.taps[n], s.stack[nb], t * row_bytes);
            }

            if (self.profile) |p| p.mark(gpu, .copies);
            // ---- attention inputs
            const n_in = layer.attnInputs();
            var x: [3]DevicePtr = undefined;
            switch (inputs) {
                .none => {
                    std.debug.assert(n_in == 1);
                    try gpu.launch(self.k.rms_norm, .{ t, 1, 1 }, .{ trunk_threads, 1, 1 }, .{ s.stack[nb], layer.attn_norm, s.in_bf16, norm_eps });
                    x = @splat(s.in_bf16);
                },
                .normed => for (0..3) |j| {
                    x[j] = s.in_bf16 + (if (n_in == 1) 0 else j) * t * row_bytes;
                },
                .mixes => {
                    // All four streams' messages: a mix of the bank's two blocks.
                    try self.mix(s.bank[0..1], s.bank[1], 0, self.message_queries + (i - core_start) * loop_streams * d_model * 4, loop_streams, 0, s.messages, t);
                    for (0..3) |j| {
                        const dest = mixes_src + (if (n_in == 1) 0 else j) * t * d_model * 4;
                        const normw = layer.attn_norm + (if (n_in == 1) 0 else j) * row_bytes;
                        x[j] = s.attn_in + j * t * row_bytes;
                        try self.blend(layer, j, dest, s.messages + j * t * d_model * 4, normw, x[j], t);
                    }
                },
            }
            if (self.profile) |p| p.mark(gpu, .inputs);
            var shape_buf: [64]u8 = undefined;
            const rows_shape = try std.fmt.bufPrint(&shape_buf, "bf16.{d}x{d}", .{ t, d_model });
            if (inputs == .mixes) try self.dump(v, "messages", s.messages, 4 * t * d_model * 4);
            {
                // The reference stores all attention inputs of a visit stacked;
                // looped visits always have three.
                const n_ref: usize = if (inputs == .mixes) 3 else n_in;
                var in_shape: [64]u8 = undefined;
                const stacked = try std.fmt.bufPrint(&in_shape, "bf16.{d}x{d}x{d}", .{ n_ref, t, d_model });
                for (0..n_ref) |j| {
                    var nm: [16]u8 = undefined;
                    try self.dumpForce(v, try std.fmt.bufPrint(&nm, "attn_in{d}", .{j}), x[j], t * row_bytes, "attn_in", stacked, j * t * row_bytes);
                }
            }
            try layer.attn.forward(&seq.attn[v], x[0], x[1], x[2], t, s.attn_partial);
            try self.dumpForce(v, "attn_partial", s.attn_partial, t * row_bytes, "attn_partial", rows_shape, 0);

            if (self.profile) |p| p.mark(gpu, .attention);
            // ---- attention output -> MLP input
            const first = i % block_layers == 0;
            const partial = s.stack[nb];
            try self.sconv(s.attn_partial, seq.ring(v, 0), layer.attn_sconv, 0, 0, s.attn_out, pos0, t);
            try self.dumpForce(v, "attn_out", s.attn_out, t * row_bytes, "attn_out", rows_shape, 0);
            if (self.profile) |p| p.mark(gpu, .attn_conv);
            {
                const n_stack = nb + @intFromBool(first);
                const last = if (first) s.attn_out else partial;
                const addend: DevicePtr = if (first) 0 else s.attn_out;
                if (looped) {
                    try self.mix(s.stack[0..n_stack], last, addend, self.mlp_queries + i * d_model * 4, 1, 0, s.mlp_in_f32, t);
                    try self.dump(v, "mlp_dest", s.mlp_in_f32, t * d_model * 4);
                    try self.blend(layer, 3, s.mlp_in_f32, s.messages + 3 * t * d_model * 4, layer.mlp_norm, s.mlp_in, t);
                } else {
                    try self.mix(s.stack[0..n_stack], last, addend, self.mlp_queries + i * d_model * 4, 1, layer.mlp_norm, s.mlp_in, t);
                }
            }
            if (self.profile) |p| p.mark(gpu, .mlp_mix);
            {
                var one_shape: [64]u8 = undefined;
                const one = try std.fmt.bufPrint(&one_shape, "bf16.1x{d}x{d}", .{ t, d_model });
                try self.dumpForce(v, "mlp_in", s.mlp_in, t * row_bytes, "mlp_in", one, 0);
            }
            try layer.mlp.forward(s.mlp_in, t, s.moe_out);
            try self.dumpForce(v, "moe", s.moe_out, t * row_bytes, "moe", rows_shape, 0);

            if (self.profile) |p| p.mark(gpu, .moe);
            // ---- MLP output -> new partial block. A block's first layer starts
            // a new partial; the others add to the running one.
            const residual: DevicePtr = if (first) 0 else partial;
            if (first) nb += 1;
            try self.sconv(s.moe_out, seq.ring(v, 1), layer.mlp_sconv, residual, s.attn_out, s.stack[nb], pos0, t);

            try self.dumpForce(v, "partial", s.stack[nb], t * row_bytes, "partial", rows_shape, 0);

            if (self.profile) |p| p.mark(gpu, .mlp_conv);
            // ---- inputs of the next visit
            if (v + 1 == n_visits) {
                try self.mix(s.stack[0..nb], s.stack[nb], 0, self.output_query, 1, self.final_norm, self.out.hidden, t);
            } else {
                const next = visits[v + 1];
                const nl = &self.layers[next.layer];
                if (next.layer == core_start and next.pass > 0) {
                    // A pass restart replaces these inputs with the prelude mix.
                    continue;
                }
                const q = self.attn_queries[next.layer];
                if (next.pass > 0) {
                    try self.mix(s.stack[0..nb], s.stack[nb], 0, q, nl.attnInputs(), 0, s.in_f32, t);
                    inputs = .mixes;
                    mixes_src = s.in_f32;
                } else {
                    try self.mix(s.stack[0..nb], s.stack[nb], 0, q, nl.attnInputs(), nl.attn_norm, s.in_bf16, t);
                    inputs = .normed;
                }
            }
            if (self.profile) |p| p.mark(gpu, .next_mix);
        }
        if (self.profile) |p| p.mark(gpu, .next_mix);
        try self.dump(48, "out", self.out.hidden, t * row_bytes);
        seq.len = pos0 + t;
    }

    /// Output head for `rows` rows of `hidden` (bf16 [rows, D]): softcapped
    /// logits over the real vocabulary, fp32 [rows, vocab].
    pub fn logits(self: *Model, hidden: DevicePtr, rows: u32, out: DevicePtr) !void {
        const threads = 256;
        if (self.plain_head) {
            try self.gpu.launch(self.k.unembed, .{ (vocab + threads - 1) / threads, rows, 1 }, .{ threads, 1, 1 }, .{ hidden, self.unembed, out, @as(u32, vocab), logit_softcap });
            return;
        }
        try self.linear.run(hidden, self.unembed, out, rows, vocab, d_model, .f32);
        const n: u64 = @as(u64, rows) * vocab;
        try self.gpu.launch(self.k.softcap, .{ @intCast((n + threads - 1) / threads), 1, 1 }, .{ threads, 1, 1 }, .{ out, n, logit_softcap });
    }

    fn dump(self: *Model, visit: usize, name: []const u8, ptr: DevicePtr, bytes: usize) !void {
        return self.dumpForce(visit, name, ptr, bytes, name, "", 0);
    }

    /// Dumps `bytes` at `ptr`, then (with force_dir) overwrites them with the
    /// reference file v<visit>_<ref_name>.<ref_shape>.bin starting at `ref_offset`.
    fn dumpForce(self: *Model, visit: usize, name: []const u8, ptr: DevicePtr, bytes: usize, ref_name: []const u8, ref_shape: []const u8, ref_offset: usize) !void {
        var buf: [512]u8 = undefined;
        if (self.dump_dir) |dir| {
            const host = try self.gpa.alloc(u8, bytes);
            defer self.gpa.free(host);
            try self.gpu.download(u8, host, ptr);
            const path = try std.fmt.bufPrint(&buf, "{s}/v{d:0>2}_{s}.bin\x00", .{ dir, visit, name });
            try util.writeFile(path[0 .. path.len - 1 :0], host);
        }
        if (ref_shape.len == 0) return;
        const dir = self.force_dir orelse return;
        const path = try std.fmt.bufPrint(&buf, "{s}/v{d:0>2}_{s}.{s}.bin\x00", .{ dir, visit, ref_name, ref_shape });
        const ref = try util.readFile(self.gpa, path[0 .. path.len - 1 :0]);
        defer self.gpa.free(ref);
        try self.gpu.upload(u8, ptr, ref[ref_offset..][0..bytes]);
    }

    fn mix(self: *Model, stack: []const DevicePtr, last: DevicePtr, addend: DevicePtr, queries: DevicePtr, n_queries: u32, normw: DevicePtr, out: DevicePtr, t: u32) !void {
        var src: [4]DevicePtr = @splat(0);
        for (stack, 0..) |p, n| src[n] = p;
        try self.gpu.launch(self.k.attn_res, .{ n_queries, t, 1 }, .{ trunk_threads, 1, 1 }, .{
            src[0],                       src[1],  src[2], src[3], @as(u32, @intCast(stack.len)),
            last,                         addend,  queries, normw, out,
            t,                            mix_eps, norm_eps,
        });
    }

    fn blend(self: *Model, layer: *const Layer, stream: usize, dest: DevicePtr, message: DevicePtr, normw: DevicePtr, out: DevicePtr, t: u32) !void {
        const s = &self.s;
        const grid = .{ t, 1, 1 };
        const block = .{ trunk_threads, 1, 1 };
        try self.gpu.launch(self.k.blend_pair, grid, block, .{ dest, message, s.pair, mix_eps });
        try self.linear.run(s.pair, layer.down[stream], s.hidden, t, loop_rank, 2 * d_model, .bf16);
        if (t <= 8) {
            try self.linear.runMulti(&.{
                .{ .x = s.hidden, .w = layer.gain[stream], .y = s.gain, .n = d_model },
                .{ .x = s.hidden, .w = layer.forget[stream], .y = s.forget, .n = d_model },
            }, t, loop_rank, .f32);
        } else {
            try self.linear.run(s.hidden, layer.gain[stream], s.gain, t, d_model, loop_rank, .f32);
            try self.linear.run(s.hidden, layer.forget[stream], s.forget, t, d_model, loop_rank, .f32);
        }
        try self.gpu.launch(self.k.blend_final, grid, block, .{ dest, message, s.gain, s.forget, normw, out, norm_eps });
    }

    /// Hidden-stream short conv of `x` into `out` (with the residual update
    /// when `addend` is given), then appends `x` to the conv ring.
    fn sconv(self: *Model, x: DevicePtr, ring: DevicePtr, w: DevicePtr, res: DevicePtr, addend: DevicePtr, out: DevicePtr, pos0: u32, t: u32) !void {
        try self.gpu.launch(self.k.sconv, .{ t, d_model / trunk_threads, 1 }, .{ trunk_threads, 1, 1 }, .{ x, ring, w, res, addend, out, pos0, sconv_scale });
        try self.gpu.launch(self.k.ring_store, .{ @min(t, sconv_ring), 1, 1 }, .{ trunk_threads, 1, 1 }, .{ x, ring, pos0, t, @as(u32, sconv_ring) });
    }
};

test "visit schedule" {
    try std.testing.expectEqual(48, n_visits);
    try std.testing.expectEqual(Visit{ .layer = 5, .pass = 0 }, visits[5]);
    try std.testing.expectEqual(Visit{ .layer = 11, .pass = 1 }, visits[23]);
    try std.testing.expectEqual(Visit{ .layer = 17, .pass = 2 }, visits[41]);
    try std.testing.expectEqual(Visit{ .layer = 18, .pass = 0 }, visits[42]);
    try std.testing.expect(!isLocal(5) and !isLocal(23) and isLocal(0) and isLocal(22));
}
