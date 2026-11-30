//! Inference engine for Qwen3.5: one thread that owns the CUDA context, the
//! target model, the MTP drafter and the sampler, and serves queued requests
//! one after the other.
//!
//! Per request the prompt runs through the target in chunks, then tokens are
//! produced in draft/verify cycles: the MTP head drafts up to `draft_tokens`
//! tokens after the last emitted one (the anchor), the target runs once over
//! [anchor, drafts] and keeps an accepted prefix plus one token sampled from
//! its own distribution, so the output is distributed exactly as without
//! drafting. Rejected rows are rolled back (KV by length, DeltaNet states from
//! per-row snapshots).
const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const api = @import("../engine_api.zig");
const cuda = @import("../cuda.zig");
const util = @import("../util.zig");
const sampler_mod = @import("../sampler.zig");
const qwen = @import("model.zig");
const mtp_mod = @import("mtp.zig");
const prefix_cache = @import("prefix_cache.zig");
const loader = @import("loader.zig");

pub const Options = struct {
    model_dir: []const u8,
    /// Dimensions of the model; set from the files when it loads (both
    /// supported models share the vocabulary reported before that).
    config: qwen.Config = qwen.qwen35_9b,
    cubin: []const u8,
    max_context_tokens: u32 = 262144,
    /// Rows per target forward during prefill.
    prefill_chunk: u32 = 1024,
    /// Most draft tokens per cycle; 0 disables drafting.
    draft_tokens: u32 = 3,
    /// Pick the draft length per cycle from measured acceptance and timing.
    adaptive_draft: bool = true,
    max_queued: u32 = 64,
    load_threads: u32 = 16,
    /// Decode with E4M3 copies of the target's weights (about twice as fast,
    /// slightly different outputs). Prefill stays bf16.
    weights_fp8: bool = false,
    /// Device memory for sequences kept for prefix reuse; 0 disables it.
    prefix_cache_mib: u32 = 16 * 1024,
    /// Replay decode steps as CUDA graphs.
    cuda_graphs: bool = true,
    /// Ternary models (Bonsai): int8 activations for the decode products like
    /// the llama.cpp fork (false: fp32).
    activations_int8: bool = true,
};

pub const max_draft = qwen.max_verify - 1;
/// `<|im_start|>`: every chat message begins with it. The prefill keeps a
/// state snapshot just before the prompt's last message start, the point up
/// to which the next turn's prompt (which re-renders this turn's answer
/// differently) still matches.
const message_start: u32 = 248045;
/// Draft draws use their own noise stream, offset from the target's positions.
const draft_stream: u32 = 1 << 30;

pub const Stats = struct {
    requests: u64 = 0,
    prompt_tokens: u64 = 0,
    generated_tokens: u64 = 0,
    cycles: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,
    draft_ns: u64 = 0,
    target_ns: u64 = 0,
    verify_ns: u64 = 0,
};

/// Chooses the draft length per cycle from the measured acceptance of each
/// draft position (given the earlier ones were accepted) and the measured
/// duration of cycles of each length, maximizing expected tokens per second.
const DraftPolicy = struct {
    accept: [max_draft]f32 = @splat(0.6),
    cycle_ms: [max_draft + 1]f32 = @splat(0),
    /// Lengths with at least one measured cycle; the others are estimated
    /// from the measured ones (each draft adding 15 % of a plain cycle).
    measured: [max_draft + 1]bool = @splat(false),
    cycles: u64 = 0,

    const rate: f32 = 0.05;
    /// Every this many cycles the full length is used so that the later
    /// positions keep getting measured.
    const explore_every = 24;

    fn choose(p: *const DraftPolicy, max_n: u32) u32 {
        if (max_n == 0) return 0;
        if (p.cycles % explore_every == explore_every - 1) return max_n;
        var best_n: u32 = 0;
        var best: f32 = 1.0 / p.ms(0);
        var tokens: f32 = 1;
        var chain: f32 = 1;
        for (1..max_n + 1) |n| {
            chain *= p.accept[n - 1];
            tokens += chain;
            const value = tokens / p.ms(@intCast(n));
            if (value > best) {
                best = value;
                best_n = @intCast(n);
            }
        }
        return best_n;
    }

    /// Measured or estimated duration of a cycle with `n` drafts.
    fn ms(p: *const DraftPolicy, n: u32) f32 {
        if (p.measured[n]) return p.cycle_ms[n];
        // Plain-cycle time implied by the nearest measured length.
        var base: f32 = 50;
        var best_dist: u32 = std.math.maxInt(u32);
        for (p.measured, 0..) |m, i| {
            if (!m) continue;
            const dist: u32 = @intCast(if (i > n) i - n else n - i);
            if (dist < best_dist) {
                best_dist = dist;
                base = p.cycle_ms[i] / (1 + 0.15 * @as(f32, @floatFromInt(i)));
            }
        }
        return base * (1 + 0.15 * @as(f32, @floatFromInt(n)));
    }

    fn update(p: *DraftPolicy, n: u32, accepted: u32, cycle: f32) void {
        p.cycles += 1;
        if (p.measured[n]) {
            p.cycle_ms[n] += rate * (cycle - p.cycle_ms[n]);
        } else {
            p.cycle_ms[n] = cycle;
            p.measured[n] = true;
        }
        for (0..accepted) |j| p.accept[j] += rate * (1 - p.accept[j]);
        if (accepted < n) p.accept[accepted] += rate * (0 - p.accept[accepted]);
    }
};

const Job = struct {
    request: *const api.Request,
    stream: *api.Stream,
};

pub const Engine = struct {
    gpa: Allocator,
    io: Io,
    options: Options,
    mutex: Io.Mutex = .init,
    work: Io.Condition = .init,
    ready: Io.Condition = .init,
    queue: std.ArrayList(Job) = .empty,
    shutting_down: bool = false,
    state: enum { loading, ready, failed } = .loading,
    thread: ?std.Thread = null,
    stats: Stats = .{},

    /// Starts the engine thread and blocks until the model is loaded.
    pub fn create(gpa: Allocator, io: Io, options: Options) !*Engine {
        if (options.draft_tokens > max_draft) return error.InvalidOptions;
        const self = try gpa.create(Engine);
        errdefer gpa.destroy(self);
        self.* = .{ .gpa = gpa, .io = io, .options = options };
        self.thread = try std.Thread.spawn(.{}, run, .{self});
        self.mutex.lockUncancelable(io);
        while (self.state == .loading) self.ready.waitUncancelable(io, &self.mutex);
        const ok = self.state == .ready;
        self.mutex.unlock(io);
        if (!ok) {
            self.thread.?.join();
            return error.EngineStartFailed;
        }
        return self;
    }

    pub fn destroy(self: *Engine) void {
        self.mutex.lockUncancelable(self.io);
        self.shutting_down = true;
        self.work.broadcast(self.io);
        self.mutex.unlock(self.io);
        if (self.thread) |t| t.join();
        self.queue.deinit(self.gpa);
        self.gpa.destroy(self);
    }

    pub fn engine(self: *Engine) api.Engine {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: api.Engine.VTable = .{ .submit = submit, .info = info };

    fn submit(ptr: *anyopaque, request: *const api.Request, stream: *api.Stream) api.SubmitError!void {
        const self: *Engine = @ptrCast(@alignCast(ptr));
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.shutting_down) return error.ShuttingDown;
        if (self.queue.items.len >= self.options.max_queued) return error.Overloaded;
        try self.queue.append(self.gpa, .{ .request = request, .stream = stream });
        self.work.signal(self.io);
    }

    fn info(ptr: *anyopaque) api.Info {
        const self: *Engine = @ptrCast(@alignCast(ptr));
        return .{ .max_concurrent = 1, .max_context_tokens = self.options.max_context_tokens, .vocab_size = self.options.config.vocab };
    }

    fn setState(self: *Engine, state: @TypeOf(self.state)) void {
        self.mutex.lockUncancelable(self.io);
        self.state = state;
        self.ready.broadcast(self.io);
        self.mutex.unlock(self.io);
    }

    fn run(self: *Engine) void {
        const core = self.gpa.create(Core) catch {
            self.setState(.failed);
            return;
        };
        defer self.gpa.destroy(core);
        core.init(self) catch |err| {
            std.log.err("engine failed to start: {s}", .{@errorName(err)});
            self.setState(.failed);
            return;
        };
        defer core.deinit();
        self.setState(.ready);

        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (self.queue.items.len == 0 and !self.shutting_down) self.work.waitUncancelable(self.io, &self.mutex);
            if (self.shutting_down) {
                for (self.queue.items) |job| job.stream.finish(.{ .reason = .cancelled });
                self.queue.clearRetainingCapacity();
                self.mutex.unlock(self.io);
                return;
            }
            const job = self.queue.orderedRemove(0);
            self.mutex.unlock(self.io);

            var produced: u32 = 0;
            const reason = core.generate(job, &produced) catch |err| blk: {
                std.log.err("request failed: {s}", .{@errorName(err)});
                break :blk api.FinishReason.failed;
            };
            core.logRequest(job, produced, reason);
            job.stream.finish(.{
                .reason = reason,
                .usage = .{ .prompt_tokens = @intCast(job.request.prompt.len), .completion_tokens = produced },
                .message = if (reason == .failed) "engine error" else "",
            });
        }
    }
};

/// Everything the engine thread owns; the CUDA context is bound to it.
/// Heap-allocated because the model and drafter keep pointers into it.
const Core = struct {
    e: *Engine,
    gpu: cuda.Gpu,
    weights: loader.Loaded,
    model: qwen.Model,
    mtp: mtp_mod.Mtp,
    sampler: sampler_mod.Sampler,
    history: sampler_mod.History,
    /// fp32 [max_verify, vocab]: target logits of one cycle.
    logits: cuda.DevicePtr,
    /// fp32 [max_draft, vocab]: draft logits of one cycle.
    q_logits: cuda.DevicePtr,
    policy: DraftPolicy,
    before: Stats,
    cache: prefix_cache.Cache,

    fn init(self: *Core, e: *Engine) !void {
        const gpa = e.gpa;
        self.e = e;
        self.policy = .{};
        self.cache = .{ .gpa = e.gpa, .budget = @as(usize, e.options.prefix_cache_mib) << 20 };
        self.before = .{};
        const t0 = util.nowNs();
        self.gpu = try cuda.Gpu.init(e.options.cubin);
        const gpu = &self.gpu;
        if (e.options.cuda_graphs) {
            gpu.stream = try gpu.createStream();
            gpu.pdl = std.c.getenv("QWEN_NO_PDL") == null;
        }
        self.weights = try loader.Loaded.load(gpa, gpu, e.options.model_dir, e.options.load_threads);
        e.options.config = self.weights.cfg;
        const t1 = util.nowNs();
        const rows = @max(e.options.prefill_chunk, qwen.max_verify);
        const cfg = e.options.config;
        self.model = try self.weights.model(gpa, gpu, rows, e.options.weights_fp8);
        self.mtp = try self.weights.mtp(gpu, &self.model, rows);
        if (self.model.cfg.ternary) self.model.linear.pq2_q8 = e.options.activations_int8;
        if (e.options.cuda_graphs) try self.model.enableGraphs();
        self.sampler = try sampler_mod.Sampler.init(gpu, cfg.vocab);
        self.history = try sampler_mod.History.init(gpu, cfg.vocab);
        self.logits = try gpu.alloc(qwen.max_verify * @as(usize, cfg.vocab) * 4);
        self.q_logits = try gpu.alloc(max_draft * @as(usize, cfg.vocab) * 4);
        std.log.debug("weights loaded, warming up", .{});
        try self.warmUp(rows);
        try gpu.sync();
        std.log.info("engine ready: weights {d:.2} GiB in {d:.1} s, setup {d:.1} s", .{
            @as(f64, @floatFromInt(self.weights.bytes())) / (1 << 30), secs(t1 - t0), secs(util.nowNs() - t1),
        });
    }

    /// Runs throwaway forwards of the row counts a prefill uses, so that cuBLAS
    /// loads its kernels now and not during the first request.
    fn warmUp(self: *Core, max_rows: u32) !void {
        const sizes = [_]u32{ 9, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048 };
        var total: u32 = 0;
        for (sizes) |n| if (n <= max_rows) {
            total += n;
        };
        const cfg = self.model.cfg;
        var seq = try qwen.Sequence.init(&self.gpu, cfg, total + 16);
        defer seq.deinit();
        var mstate = try mtp_mod.State.init(&self.gpu, cfg.kvWidth(), total + 16);
        defer mstate.deinit();
        const ids = try self.e.gpa.alloc(u32, max_rows);
        defer self.e.gpa.free(ids);
        @memset(ids, 0);
        for (sizes) |n| {
            if (n > max_rows) continue;
            const pos = seq.len;
            std.log.debug("warm-up forward of {d} rows", .{n});
            try self.model.forward(&seq, ids[0..n], false);
            try self.gpu.sync();
            std.log.debug("warm-up forward of {d} rows: target done", .{n});
            try self.model.accept(&seq, n);
            try self.gpu.copy(self.mtp.hidden_in, self.model.out.hidden, n * cfg.rowBytes());
            try self.mtp.forward(&mstate, pos, ids[0..n]);
            try self.gpu.sync();
            std.log.debug("warm-up forward of {d} rows: drafter done", .{n});
        }
        try self.gpu.sync();
    }

    fn deinit(self: *Core) void {
        self.cache.deinit();
        self.gpu.free(self.q_logits);
        self.gpu.free(self.logits);
        self.history.deinit();
        self.sampler.deinit();
        self.mtp.deinit();
        self.model.deinit();
        self.weights.deinit();
        self.gpu.deinit();
    }

    fn generate(self: *Core, job: Job, produced: *u32) !api.FinishReason {
        return self.generateWith(job, produced);
    }

    fn generateWith(self: *Core, job: Job, produced: *u32) !api.FinishReason {
        const gpa = self.e.gpa;
        const req = job.request;
        const stream = job.stream;
        const gpu = &self.gpu;
        const stats = &self.e.stats;
        const prompt = req.prompt;
        if (prompt.len == 0) return .failed;
        const limit = self.e.options.max_context_tokens;
        if (prompt.len >= limit) return .length;
        const max_tokens: u32 = @intCast(@min(@as(u64, req.max_tokens), limit - prompt.len));
        if (max_tokens == 0) return .length;
        const capacity: u32 = @intCast(prompt.len + max_tokens + qwen.max_verify + 1);
        const chunk = self.e.options.prefill_chunk;
        const cfg = self.model.cfg;

        // Resume from the cached sequence sharing the longest prefix, if any.
        var start: u32 = 0;
        var entry: *prefix_cache.Entry = undefined;
        if (self.cache.take(prompt)) |hit| {
            entry = hit.entry;
            try entry.restore(hit.snapshot);
            start = entry.seq.len;
            try gpu.copy(self.mtp.hidden_in, entry.snaps.items[hit.snapshot].hidden(), cfg.rowBytes());
        } else {
            entry = try prefix_cache.Entry.create(gpa, gpu, cfg, capacity);
        }
        var keep_entry = false;
        defer if (!keep_entry) entry.destroy();
        try entry.reserve(capacity);
        const seq = &entry.seq;
        const mstate = &entry.mtp;
        self.history.reset();
        self.history.addPrompt(prompt);
        // All tokens of the sequence: prompt, then every emitted token.
        var ctx: std.ArrayList(u32) = .empty;
        defer ctx.deinit(gpa);
        try ctx.ensureTotalCapacity(gpa, capacity);
        ctx.appendSliceAssumeCapacity(prompt);

        const params: sampler_mod.Params = .{
            .temperature = req.sampling.temperature,
            .top_k = req.sampling.top_k,
            .top_p = req.sampling.top_p,
            .min_p = req.sampling.min_p,
            .repetition_penalty = req.sampling.repetition_penalty,
            .frequency_penalty = req.sampling.frequency_penalty,
            .presence_penalty = req.sampling.presence_penalty,
            .seed = req.sampling.seed orelse util.nowNs(),
        };
        // Drafts are drawn from the temperature-scaled draft distribution only;
        // verification compares against exactly that distribution.
        const draft_params: sampler_mod.Params = .{ .temperature = params.temperature, .seed = params.seed };
        const row_bytes: u64 = cfg.rowBytes();
        stats.requests += 1;
        stats.prompt_tokens += prompt.len;

        var pending: u32 = 0;
        const reason: api.FinishReason = gen: {
            // ---- prefill. The MTP head processes every position whose next token
            // is known; the last prompt position waits for the first sampled token.
            const t_prefill = util.nowNs();
            var done: u32 = start;
            // Rows at the start of mtp.hidden_in not yet run through the MTP head;
            // a resumed sequence brings the hidden row of its last position.
            pending = if (start > 0) 1 else 0;
            if (start > 0 and start < prompt.len) {
                try self.mtp.forward(mstate, start - 1, prompt[start..][0..1]);
                pending = 0;
            }
            if (start == prompt.len) try self.model.logits(self.mtp.hidden_in, 1, self.logits);
            const split: u32 = if (std.mem.lastIndexOfScalar(u32, prompt, message_start)) |i| @intCast(i) else 0;
            while (done < prompt.len) {
                if (stream.isCancelled()) break :gen .cancelled;
                const n: u32 = @intCast(@min(chunk, prompt.len - done));
                // Capture the state at the last message start when it falls inside this chunk.
                const cut: u32 = if (split > done and split < done + n) split - done else 0;
                self.model.cut_row = cut;
                defer self.model.cut_row = 0;
                try self.model.forward(seq, prompt[done..][0..n], false);
                try self.model.accept(seq, n);
                const last_chunk = done + n == prompt.len;
                if (last_chunk) try self.model.logits(self.model.out.hidden + (n - 1) * row_bytes, 1, self.logits);
                try gpu.copy(self.mtp.hidden_in, self.model.out.hidden, n * row_bytes);
                const known = if (last_chunk) n - 1 else n;
                if (known > 0) try self.mtp.forward(mstate, done, ctx.items[done + 1 ..][0..known]);
                if (last_chunk and n > 1) try gpu.copy(self.mtp.hidden_in, self.mtp.hidden_in + (n - 1) * row_bytes, row_bytes);
                pending = 1;
                done += n;
                if (cut > 0) try entry.snapshotFrom(done - n + cut, &self.model.cut_state, &self.model.cut_conv, 0, self.model.out.hidden + (cut - 1) * row_bytes);
            try entry.snapshot(self.model.out.hidden + (n - 1) * row_bytes);
            }
            var anchor = (try self.sampler.sample(self.logits, 1, params, @intCast(prompt.len - 1), &self.history))[0];
            try gpu.sync();
            stats.prefill_ns += util.nowNs() - t_prefill;
            if (try self.emit(job, anchor, self.logits, produced)) |reason| break :gen reason;
            ctx.appendAssumeCapacity(anchor);

            // ---- decode
            const t_decode = util.nowNs();
            defer stats.decode_ns += util.nowNs() - t_decode;
            var rows: [qwen.max_verify]u32 = undefined;
            while (true) {
                if (stream.isCancelled()) break :gen .cancelled;
                if (produced.* >= max_tokens) break :gen .length;
                const L = seq.len; // position of the anchor
                const max_n: u32 = @min(self.e.options.draft_tokens, max_tokens - produced.* - 1);
                const n: u32 = if (self.e.options.adaptive_draft) self.policy.choose(max_n) else max_n;

                const t0 = util.nowNs();
                // MTP over the newly committed positions L - pending .. L - 1; its
                // last row predicts the token after the anchor.
                const first = L - pending;
                try self.mtp.forward(mstate, first, ctx.items[first + 1 ..][0..pending]);
                pending = 0;
                for (0..n) |j| {
                    if (j > 0) {
                        try gpu.copy(self.mtp.hidden_in, self.mtp.out, row_bytes);
                        try self.mtp.forward(mstate, L + @as(u32, @intCast(j)) - 1, rows[j..][0..1]);
                    }
                    const out_row = if (j == 0) self.mtp.out + (L - first - 1) * row_bytes else self.mtp.out;
                    const q_row = self.q_logits + j * @as(u64, cfg.vocab) * 4;
                    try self.mtp.logits(out_row, 1, q_row);
                    const d = (try self.sampler.sample(q_row, 1, draft_params, draft_stream + L + @as(u32, @intCast(j)), null))[0];
                    rows[j + 1] = d;
                }
                rows[0] = anchor;
                const t1 = util.nowNs();
                try self.model.forward(seq, rows[0 .. n + 1], n > 0);
                try self.model.logits(self.model.out.hidden, n + 1, self.logits);
                try gpu.sync();
                const t2 = util.nowNs();
                const verdict = try self.sampler.verify(self.logits, self.q_logits, rows[1..][0..n], params, L, &self.history);
                const t3 = util.nowNs();
                stats.draft_ns += t1 - t0;
                stats.target_ns += t2 - t1;
                stats.verify_ns += t3 - t2;
                stats.cycles += 1;
                stats.drafted += n;
                stats.accepted += verdict.accepted;
                self.policy.update(n, verdict.accepted, @as(f32, @floatFromInt(t3 - t0)) * 1e-6);

                const keep = verdict.accepted + 1;
                try self.model.accept(seq, keep);
                try gpu.copy(self.mtp.hidden_in, self.model.out.hidden, keep * row_bytes);
                pending = keep;
                for (0..keep) |i| {
                    const token = if (i < verdict.accepted) rows[1 + i] else verdict.token;
                    ctx.appendAssumeCapacity(token);
                    const row = self.logits + i * @as(u64, cfg.vocab) * 4;
                    if (try self.emit(job, token, row, produced)) |reason| break :gen reason;
                    if (produced.* >= max_tokens) break :gen .length;
                }
                anchor = verdict.token;
            }
        };
        // Keep the sequence for later prompts that share its beginning. The MTP
        // head first catches up on the committed positions it has not seen;
        // their next tokens are all known by now.
        if (seq.pending == 0 and seq.len > 0) {
            const L_end = seq.len;
            if (pending > 0 and ctx.items.len > L_end) {
                try self.mtp.forward(mstate, L_end - pending, ctx.items[L_end - pending + 1 ..][0..pending]);
            }
            if (pending > 0) try entry.snapshot(self.mtp.hidden_in + (pending - 1) * row_bytes);
            entry.tokens.clearRetainingCapacity();
            try entry.tokens.appendSlice(gpa, ctx.items[0..L_end]);
            try self.cache.put(entry);
            keep_entry = true;
        }
        return reason;
    }

    /// Pushes one generated token to the client; `row` holds the raw target
    /// logits it was sampled from. Returns the finish reason when the token
    /// ends the request.
    fn emit(self: *Core, job: Job, token: u32, row: cuda.DevicePtr, produced: *u32) !?api.FinishReason {
        const req = job.request;
        var top_buf: [api.max_top_logprobs]api.TokenLogprob = undefined;
        var top: []const api.TokenLogprob = &.{};
        var logprob: f32 = 0;
        if (req.logprobs) {
            const n: u32 = @min(req.top_logprobs, api.max_top_logprobs);
            const t = try self.sampler.topLogprobs(row, n, token);
            logprob = t.token_logprob;
            for (top_buf[0..n], t.ids, t.logprobs) |*dst, id, lp| dst.* = .{ .id = id, .logprob = lp };
            top = top_buf[0..n];
        }
        const one = [1]u32{token};
        self.history.addOutput(&one);
        try job.stream.push(token, logprob, top);
        produced.* += 1;
        self.e.stats.generated_tokens += 1;
        if (std.mem.indexOfScalar(api.TokenId, req.stop_token_ids, token) != null) return .stop;
        return null;
    }

    fn logRequest(self: *Core, job: Job, produced: u32, reason: api.FinishReason) void {
        const s = &self.e.stats;
        var d = s.*;
        inline for (@typeInfo(Stats).@"struct".field_names) |name| @field(d, name) -= @field(self.before, name);
        self.before = s.*;
        const cycles: f64 = @floatFromInt(@max(d.cycles, 1));
        std.log.info("prefix cache: {d} hits, {d} misses, {d} tokens reused, {d} sequences kept", .{ self.cache.hits, self.cache.misses, self.cache.reused_tokens, self.cache.entries.items.len });
        std.log.info("request: prompt {d}, generated {d} ({s}); prefill {d:.2} s; decode {d:.2} s = {d:.1} tok/s; {d} cycles, {d:.2} accepted of {d:.2} drafted per cycle; per cycle draft {d:.1} ms, target {d:.1} ms, verify {d:.1} ms", .{
            job.request.prompt.len,                                    produced,                                       @tagName(reason),
            secs(d.prefill_ns),                                        secs(d.decode_ns),
            @as(f64, @floatFromInt(produced)) / @max(secs(d.decode_ns), 1e-9), d.cycles,
            @as(f64, @floatFromInt(d.accepted)) / cycles,              @as(f64, @floatFromInt(d.drafted)) / cycles,
            secs(d.draft_ns) * 1e3 / cycles,                           secs(d.target_ns) * 1e3 / cycles,               secs(d.verify_ns) * 1e3 / cycles,
        });
    }
};

fn secs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) * 1e-9;
}
