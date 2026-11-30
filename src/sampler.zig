//! Token sampling and speculative verification on fp32 logit rows that live
//! on the device. All vocabulary-wide work runs in kernels (kernels/dspark.cu,
//! `dspark_sample_*` and `dspark_verify_*`); only token ids, counts and the
//! requested log-probabilities cross to the CPU.
//!
//! With 0 < top_k <= `fast_top_k` at temperature > 0 the chain runs as a
//! candidate list: the process kernel reads each logit row once and keeps
//! only the tokens that survive top_k, min_p and top_p (a few dozen), and the
//! draw and the verification kernels work on that list. The result equals the
//! full-vocabulary path (`process`), which handles every other parameter set.
//!
//! Chain order (as the reference sampler): penalties -> temperature -> min_p
//! -> top_k -> top_p, then a Gumbel-max draw. Random numbers are a hash of
//! (seed, position, token), so a draw does not depend on batching:
//!   target stream      Gumbel noise at (seed, position): plain sampling, and
//!                      the residual / bonus sample of a verification;
//!   draft stream       Gumbel noise at (seed ^ step << 32, position + 2^30),
//!                      used by the drafter;
//!   acceptance stream  one uniform per position from a separate hash domain.
//! `position` is the position of the token whose successor is sampled.
const std = @import("std");
const cuda = @import("cuda.zig");
const DevicePtr = cuda.DevicePtr;

pub const max_rows = 8;
pub const max_logprobs = 32;
/// Largest top_k served by the candidate-list path.
pub const fast_top_k = 64;
/// Candidates kept per row; a row with more (ties at the top-k threshold)
/// falls back to the full path inside the kernel.
const cand_cap = 1024;
/// Candidate-list scratch of the slice kernel: 8192 tokens per slice, at most
/// `slice_max` slices per row, `slice_cap` candidates per slice.
const slice_elems = 8192;
const slice_max = 64;
const slice_cap = 256;
const scratch_words = max_rows * slice_max * (2 * slice_cap + 3);
const cand_overflow = std.math.maxInt(u32);

pub const Params = struct {
    /// 0 selects greedy decoding (argmax after penalties).
    temperature: f32 = 1.0,
    /// 0 or >= vocabulary size disables top-k.
    top_k: u32 = 0,
    top_p: f32 = 1.0,
    min_p: f32 = 0.0,
    repetition_penalty: f32 = 1.0,
    frequency_penalty: f32 = 0.0,
    presence_penalty: f32 = 0.0,
    seed: u64 = 0,

    fn penalized(p: Params) bool {
        return p.repetition_penalty != 1.0 or p.frequency_penalty != 0.0 or p.presence_penalty != 0.0;
    }
};

/// Token statistics of one sequence for the penalties: which tokens occur in
/// the prompt and how often each token was generated. The memory is shared
/// with the kernels, so updates are plain CPU writes.
pub const History = struct {
    gpu: *cuda.Gpu,
    mem: []align(4096) u8,
    prompt_mask: []u32,
    output_counts: []i32,

    pub fn init(gpu: *cuda.Gpu, vocab: u32) !History {
        const words = (vocab + 31) / 32;
        const mem = try gpu.allocShared((@as(usize, words) + vocab) * 4);
        @memset(mem, 0);
        const all = std.mem.bytesAsSlice(u32, mem);
        return .{ .gpu = gpu, .mem = mem, .prompt_mask = all[0..words], .output_counts = @ptrCast(all[words..][0..vocab]) };
    }

    pub fn deinit(self: *History) void {
        self.gpu.freeShared(self.mem);
    }

    pub fn reset(self: *History) void {
        @memset(self.mem, 0);
    }

    pub fn addPrompt(self: *History, ids: []const u32) void {
        for (ids) |id| self.prompt_mask[id >> 5] |= @as(u32, 1) << @intCast(id & 31);
    }

    pub fn addOutput(self: *History, ids: []const u32) void {
        for (ids) |id| self.output_counts[id] += 1;
    }

    /// Undoes `addOutput` for tokens that were rolled back.
    pub fn removeOutput(self: *History, ids: []const u32) void {
        for (ids) |id| self.output_counts[id] -= 1;
    }
};

pub const Verdict = struct {
    /// Number of leading draft tokens that were accepted.
    accepted: u32,
    /// The token emitted after them: the correction at the first rejected
    /// position, or the bonus token if every draft was accepted.
    token: u32,
};

pub const TopLogprobs = struct {
    ids: []const u32,
    logprobs: []const f32,
    /// Log-probability and 1-based rank of the queried token.
    token_logprob: f32,
    token_rank: u32,
};

const Kernels = struct {
    process: cuda.Function,
    stats: cuda.Function,
    slices: cuda.Function,
    draw: cuda.Function,
    topn: cuda.Function,
    decide: cuda.Function,
    emit: cuda.Function,
};

const Shared = extern struct {
    row_tokens: [max_rows]u32,
    out: [max_rows]u32,
    result: [2]u32,
    cand_n: [max_rows]u32,
    t_stats: [max_rows][4]f32,
    q_stats: [max_rows][4]f32,
    top_ids: [max_logprobs]u32,
    top_logprobs: [max_logprobs + 1]f32,
    rank: u32,
};

pub const Sampler = struct {
    gpu: *cuda.Gpu,
    vocab: u32,
    k: Kernels,
    shared_mem: []align(4096) u8,
    shared: *Shared,
    /// fp32 [max_rows, vocab]: rows after the sampler chain.
    processed: DevicePtr,
    /// Candidate lists of the top-k path: u32 ids [max_rows, cand_cap] followed
    /// by fp32 processed logits [max_rows, cand_cap].
    cands: DevicePtr,
    /// Per-slice candidate lists of the slice kernel.
    scratch: DevicePtr,
    /// Set to false to run every request through the full-vocabulary path.
    fast_path: bool = true,

    pub fn init(gpu: *cuda.Gpu, vocab: u32) !Sampler {
        const shared_mem = try gpu.allocShared(@sizeOf(Shared));
        errdefer gpu.freeShared(shared_mem);
        @memset(shared_mem, 0);
        const processed = try gpu.alloc(@as(usize, max_rows) * vocab * 4);
        errdefer gpu.free(processed);
        const cands = try gpu.alloc(@as(usize, max_rows) * cand_cap * 8);
        errdefer gpu.free(cands);
        const scratch = try gpu.alloc(@as(usize, scratch_words) * 4);
        return .{
            .gpu = gpu,
            .vocab = vocab,
            .k = .{
                .process = try gpu.function("dspark_sample_process"),
                .stats = try gpu.function("dspark_sample_stats"),
                .slices = try gpu.function("dspark_sample_slices"),
                .draw = try gpu.function("dspark_sample_draw"),
                .topn = try gpu.function("dspark_sample_topn"),
                .decide = try gpu.function("dspark_verify_decide"),
                .emit = try gpu.function("dspark_verify_emit"),
            },
            .shared_mem = shared_mem,
            .shared = @ptrCast(shared_mem.ptr),
            .processed = processed,
            .cands = cands,
            .scratch = scratch,
        };
    }

    pub fn deinit(self: *Sampler) void {
        self.gpu.free(self.scratch);
        self.gpu.free(self.cands);
        self.gpu.free(self.processed);
        self.gpu.freeShared(self.shared_mem);
    }

    /// Applies the sampler chain to `rows` rows of `logits` (fp32
    /// [rows, vocab]) and leaves the result in `self.processed`; the input is
    /// not modified. `row_tokens[i]` is the token that follows row i's input
    /// (the draft tokens during verification): row r counts row_tokens[0..r)
    /// as generated for the penalties.
    pub fn process(self: *Sampler, logits: DevicePtr, rows: u32, params: Params, history: ?*const History, row_tokens: []const u32) !void {
        try self.processRows(logits, rows, params, history, row_tokens, false, null);
    }

    /// True when the candidate-list path serves `params`.
    pub fn usesFastPath(self: *const Sampler, params: Params) bool {
        return self.fast_path and params.temperature > 0 and params.top_k > 0 and params.top_k <= fast_top_k and params.top_k < self.vocab and
            (self.vocab + slice_elems - 1) / slice_elems <= slice_max;
    }

    fn candPtrs(self: *const Sampler, fast: bool) [4]DevicePtr {
        if (!fast) return .{ 0, 0, 0, 0 };
        return .{ self.at(&self.shared.cand_n), self.cands, self.cands + @as(usize, max_rows) * cand_cap * 4, self.scratch };
    }

    /// Runs the chain on `rows` rows. On the candidate path `draft_rows`
    /// also computes the statistics of the draft rows alongside (as the
    /// stats kernel would).
    fn processRows(self: *Sampler, logits: DevicePtr, rows: u32, params: Params, history: ?*const History, row_tokens: []const u32, fast: bool, draft_rows: ?struct { logits: DevicePtr, n: u32 }) !void {
        std.debug.assert(rows <= max_rows and row_tokens.len <= max_rows);
        @memcpy(self.shared.row_tokens[0..row_tokens.len], row_tokens);
        for (self.shared.row_tokens[row_tokens.len..]) |*t| t.* = std.math.maxInt(u32);
        const mask: DevicePtr = if (history) |h| @intFromPtr(h.prompt_mask.ptr) else 0;
        const counts: DevicePtr = if (history) |h| @intFromPtr(h.output_counts.ptr) else 0;
        const cand = self.candPtrs(fast);
        if (fast) {
            const q_logits: DevicePtr = if (draft_rows) |d| d.logits else 0;
            const n_q: u32 = if (draft_rows) |d| d.n else 0;
            try self.gpu.launch(self.k.slices, .{ (self.vocab + slice_elems - 1) / slice_elems, n_q + rows, 1 }, .{ 1024, 1, 1 }, .{
                logits,                           self.vocab,                 mask,                      counts,
                self.at(&self.shared.row_tokens), params.repetition_penalty, params.frequency_penalty, params.presence_penalty,
                params.temperature,               params.top_k,               self.scratch,              q_logits,
                n_q,                              self.at(&self.shared.q_stats),
            });
        }
        try self.gpu.launch(self.k.process, .{ rows, 1, 1 }, .{ 1024, 1, 1 }, .{
            logits,                  self.processed,                   self.vocab,                mask,
            counts,                  self.at(&self.shared.row_tokens), params.repetition_penalty, params.frequency_penalty,
            params.presence_penalty, params.temperature,               params.min_p,              params.top_k,
            params.top_p,            self.at(&self.shared.t_stats), cand[0],                    cand[1],
            cand[2],                 cand[3],
        });
    }

    /// Samples one token per row. Row r draws from the target stream of
    /// position pos0 + r.
    pub fn sample(self: *Sampler, logits: DevicePtr, rows: u32, params: Params, pos0: u32, history: ?*const History) ![]const u32 {
        const fast = self.usesFastPath(params);
        try self.processRows(logits, rows, params, history, &.{}, fast, null);
        const cand = self.candPtrs(fast);
        try self.gpu.launch(self.k.draw, .{ rows, 1, 1 }, .{ 1024, 1, 1 }, .{
            self.processed, self.vocab, params.temperature, lo(params.seed), hi(params.seed), pos0, self.at(&self.shared.out),
            cand[0],        cand[1],    cand[2],
        });
        try self.gpu.sync();
        return self.shared.out[0..rows];
    }

    /// The `n` most likely tokens of one fp32 logit row with their
    /// log-probabilities, plus log-probability and rank of `token`.
    pub fn topLogprobs(self: *Sampler, row: DevicePtr, n: u32, token: u32) !TopLogprobs {
        std.debug.assert(n <= max_logprobs);
        try self.gpu.launch(self.k.topn, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, .{
            row, self.vocab, n, token, self.at(&self.shared.top_ids), self.at(&self.shared.top_logprobs), self.at(&self.shared.rank),
        });
        try self.gpu.sync();
        return .{
            .ids = self.shared.top_ids[0..n],
            .logprobs = self.shared.top_logprobs[0..n],
            .token_logprob = self.shared.top_logprobs[n],
            .token_rank = self.shared.rank,
        };
    }

    /// Verifies `draft.len` = n drafted tokens. `target` holds n + 1 raw
    /// fp32 logit rows of the target model run on [anchor, d_1..d_n] (row i
    /// predicts the token after d_i; row 0 the one after the anchor);
    /// `q_logits` holds the n draft rows before temperature. `pos0` is the
    /// anchor's position.
    ///
    /// Temperature 0: draft i is accepted while it equals the argmax of row
    /// i; the emitted token is the argmax of the first mismatching row, or of
    /// row n. Temperature > 0: draft i is accepted with probability
    /// min(1, p_i(d) / q_i(d)); on rejection the emitted token is drawn from
    /// normalize(max(p_i - q_i, 0)), after n acceptances from p_n. Each
    /// emitted token is distributed exactly as the processed target row.
    pub fn verify(self: *Sampler, target: DevicePtr, q_logits: DevicePtr, draft: []const u32, params: Params, pos0: u32, history: ?*const History) !Verdict {
        const n: u32 = @intCast(draft.len);
        std.debug.assert(n < max_rows);
        const fast = self.usesFastPath(params);
        const fused = fast and n > 0;
        try self.processRows(target, n + 1, params, history, draft, fast, if (fused) .{ .logits = q_logits, .n = n } else null);
        const cand = self.candPtrs(fast);
        const t_stats = self.at(&self.shared.t_stats);
        const q_stats = self.at(&self.shared.q_stats);
        const result = self.at(&self.shared.result);
        if (params.temperature != 0 and n > 0 and !fused) {
            try self.gpu.launch(self.k.stats, .{ n, 1, 1 }, .{ 1024, 1, 1 }, .{ q_logits, self.vocab, params.temperature, q_stats });
        }
        try self.gpu.launch(self.k.decide, .{ 1, 1, 1 }, .{ 32, 1, 1 }, .{
            self.processed, q_logits,           self.vocab,      self.at(&self.shared.row_tokens), n,       t_stats,
            q_stats,        params.temperature, lo(params.seed), hi(params.seed),                  pos0,    result,
            cand[0],        cand[1],            cand[2],
        });
        try self.gpu.launch(self.k.emit, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, .{
            self.processed, q_logits, self.vocab, n, t_stats, q_stats, params.temperature, lo(params.seed), hi(params.seed), pos0, result,
            cand[0],        cand[1],  cand[2],
        });
        try self.gpu.sync();
        return .{ .accepted = self.shared.result[0], .token = self.shared.result[1] };
    }

    fn at(self: *const Sampler, field: anytype) DevicePtr {
        _ = self;
        return @intFromPtr(field);
    }
};

fn lo(seed: u64) u32 {
    return @truncate(seed);
}

fn hi(seed: u64) u32 {
    return @truncate(seed >> 32);
}
