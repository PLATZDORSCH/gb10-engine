//! The inference engine behind the server: one thread that owns the CUDA
//! context, the target model, the DSpark drafter and the sampler, and serves
//! queued requests one after the other.
//!
//! Per request: the prompt is run through the target in chunks (prefill),
//! then tokens are produced in draft/verify cycles. A cycle drafts up to 7
//! tokens after the last emitted one (the anchor), runs the target once over
//! [anchor, drafts], accepts a prefix of the drafts and emits one more token
//! from the target's own distribution, so the output is distributed exactly
//! as without drafting.
const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const api = @import("engine_api.zig");
const cuda = @import("cuda.zig");
const util = @import("util.zig");
const safetensors = @import("safetensors.zig");
const Weights = @import("model/weights.zig").Weights;
const model_mod = @import("model/model.zig");
const dspark = @import("dspark.zig");
const sampler_mod = @import("sampler.zig");

pub const Options = struct {
    model_dir: []const u8,
    cubin: []const u8,
    max_context_tokens: u32 = 262144,
    /// Rows per target forward during prefill.
    prefill_chunk: u32 = 512,
    /// Most draft tokens per cycle; 0 disables the drafter.
    draft_tokens: u32 = 7,
    /// Pick the draft length per cycle from measured acceptance and timing
    /// instead of always drafting `draft_tokens`.
    adaptive_draft: bool = true,
    max_queued: u32 = 64,
    load_threads: u32 = 16,
};

/// Counters for /metrics and benchmarks; written by the engine thread only.
pub const Stats = struct {
    requests: u64 = 0,
    prompt_tokens: u64 = 0,
    generated_tokens: u64 = 0,
    cycles: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    /// accepted_at[i]: cycles in which draft i was accepted.
    accepted_at: [dspark.max_draft]u64 = @splat(0),
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,
    draft_ns: u64 = 0,
    target_ns: u64 = 0,
    verify_ns: u64 = 0,
};

/// Chooses how many tokens to draft per cycle from what was measured so far:
/// the acceptance rate of each draft position given that the previous ones
/// were accepted, and the duration of a whole cycle for each draft length.
/// The choice maximizes expected tokens per second.
const DraftPolicy = struct {
    accept: [dspark.max_draft]f32 = @splat(0.6),
    /// Cycle time as a line over the draft length, ms = a + b * n, fitted
    /// to all cycles with exponential forgetting: every cycle updates the
    /// model, so a disturbed measurement fades out instead of sticking to
    /// the length it was taken at.
    w: f64 = 0,
    sn: f64 = 0,
    snn: f64 = 0,
    sy: f64 = 0,
    sny: f64 = 0,
    cycles: u64 = 0,

    const rate: f32 = 0.05;
    const forget: f64 = 0.98;
    /// Every this many cycles the full length is used so that the later
    /// positions and the slope keep getting measured.
    const explore_every = 24;

    fn choose(p: *const DraftPolicy, max_n: u32) u32 {
        if (max_n == 0) return 0;
        if (p.cycles % explore_every == explore_every - 1) return max_n;
        const line = p.fit();
        var best_n: u32 = 0;
        var best: f32 = 1.0 / line[0];
        var tokens: f32 = 1;
        var chain: f32 = 1;
        for (1..max_n + 1) |n| {
            chain *= p.accept[n - 1];
            tokens += chain;
            const value = tokens / (line[0] + line[1] * @as(f32, @floatFromInt(n)));
            if (value > best) {
                best = value;
                best_n = @intCast(n);
            }
        }
        return best_n;
    }

    /// Intercept and slope of the cycle time in ms; before there is enough
    /// spread in the lengths, the slope is 15 % of the intercept per draft.
    fn fit(p: *const DraftPolicy) [2]f32 {
        if (p.w < 1e-6) return .{ 50, 7.5 };
        const mn = p.sn / p.w;
        const my = p.sy / p.w;
        const var_n = p.snn / p.w - mn * mn;
        if (var_n < 0.25) {
            const a = my / (1 + 0.15 * mn);
            return .{ @floatCast(a), @floatCast(0.15 * a) };
        }
        const b = @max((p.sny / p.w - mn * my) / var_n, 0.0);
        return .{ @floatCast(@max(my - b * mn, 1.0)), @floatCast(b) };
    }

    fn update(p: *DraftPolicy, n: u32, accepted: u32, cycle: f32) void {
        p.cycles += 1;
        const x: f64 = @floatFromInt(n);
        const y: f64 = cycle;
        p.w = p.w * forget + 1;
        p.sn = p.sn * forget + x;
        p.snn = p.snn * forget + x * x;
        p.sy = p.sy * forget + y;
        p.sny = p.sny * forget + x * y;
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
        return .{ .max_concurrent = 1, .max_context_tokens = self.options.max_context_tokens, .vocab_size = model_mod.vocab };
    }

    fn setState(self: *Engine, state: @TypeOf(self.state)) void {
        self.mutex.lockUncancelable(self.io);
        self.state = state;
        self.ready.broadcast(self.io);
        self.mutex.unlock(self.io);
    }

    fn run(self: *Engine) void {
        // Built in place: the model and the drafter keep pointers into it.
        var core: Core = undefined;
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

/// Everything the engine thread owns. The CUDA context is bound to the
/// thread that creates it, so this is built and used on that thread only.
const Core = struct {
    e: *Engine,
    gpu: cuda.Gpu,
    file: safetensors.File,
    weights: Weights,
    model: model_mod.Model,
    draft_file: safetensors.File,
    drafter: dspark.Drafter,
    sampler: sampler_mod.Sampler,
    history: sampler_mod.History,
    /// fp32 [max_draft + 1, vocab]: target logits of one cycle.
    logits: cuda.DevicePtr,
    /// Statistics at the end of the previous request.
    before: Stats,
    before_at: [dspark.max_draft]u64,
    policy: DraftPolicy,

    fn init(self: *Core, e: *Engine) !void {
        const gpa = e.gpa;
        self.e = e;
        self.before = .{};
        self.before_at = @splat(0);
        self.policy = .{};
        const t0 = util.nowNs();
        self.gpu = try cuda.Gpu.init(e.options.cubin);
        const gpu = &self.gpu;
        // A blocking stream of our own (ordered with the synchronous copies)
        // lets the kernels overlap their launch with the previous one (PDL).
        gpu.stream = try gpu.createStream();
        gpu.pdl = std.c.getenv("INK_NO_PDL") == null;

        var buf: [1024]u8 = undefined;
        const ckpt = try std.fmt.bufPrint(&buf, "{s}/model-00001-of-00001.safetensors\x00", .{e.options.model_dir});
        self.file = try safetensors.File.open(gpa, ckpt[0 .. ckpt.len - 1 :0]);
        self.weights = try Weights.loadPrefix(gpa, gpu, &self.file, "model.llm.", e.options.load_threads);
        // Everything except the expert weights (which the MoE layers repack
        // into device memory themselves) is served from a device copy.
        try self.weights.copyToDevice(4 << 30);
        const t1 = util.nowNs();
        const max_rows = @max(e.options.prefill_chunk, dspark.max_draft + 1);
        self.model = try model_mod.Model.init(gpa, gpu, &self.weights, max_rows);
        const t2 = util.nowNs();

        const mtp = try std.fmt.bufPrint(&buf, "{s}/mtp.safetensors\x00", .{e.options.model_dir});
        self.draft_file = try safetensors.File.open(gpa, mtp[0 .. mtp.len - 1 :0]);
        {
            // The drafter copies its tensors into device memory during init.
            var draft_weights = try Weights.loadPrefix(gpa, gpu, &self.draft_file, "", e.options.load_threads);
            defer draft_weights.deinit();
            self.drafter = try dspark.Drafter.init(gpa, gpu, &draft_weights, self.model.embed, self.model.embed_norm, self.model.unembed);
        }

        self.sampler = try sampler_mod.Sampler.init(gpu, model_mod.vocab);
        self.history = try sampler_mod.History.init(gpu, model_mod.vocab);
        self.logits = try gpu.alloc((dspark.max_draft + 1) * @as(usize, model_mod.vocab) * 4);
        try gpu.sync();
        const t3 = util.nowNs();
        std.log.info("engine ready: weights {d:.1} s, model {d:.1} s, drafter {d:.1} s", .{ secs(t1 - t0), secs(t2 - t1), secs(t3 - t2) });
    }

    fn deinit(self: *Core) void {
        self.gpu.free(self.logits);
        self.history.deinit();
        self.sampler.deinit();
        self.drafter.deinit();
        self.draft_file.close();
        self.model.deinit();
        self.weights.deinit();
        self.file.close();
        self.gpu.deinit();
    }

    /// Runs one request to completion; `produced` counts the tokens pushed.
    fn generate(self: *Core, job: Job, produced: *u32) !api.FinishReason {
        const req = job.request;
        const stream = job.stream;
        const gpu = &self.gpu;
        const stats = &self.e.stats;
        const prompt = req.prompt;
        if (prompt.len == 0) return .failed;
        const limit = self.e.options.max_context_tokens;
        if (prompt.len >= limit) return .length;
        const max_tokens: u32 = @intCast(@min(@as(u64, req.max_tokens), limit - prompt.len));
        const context: u32 = @intCast(prompt.len + max_tokens + dspark.max_draft + 1);

        var seq = try model_mod.Sequence.init(gpu, context);
        defer seq.deinit();
        var dstate = try dspark.DraftState.init(gpu, context);
        defer dstate.deinit();
        self.history.reset();
        self.history.addPrompt(prompt);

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
        const row_bytes: u64 = model_mod.d_model * 2;
        stats.requests += 1;
        stats.prompt_tokens += prompt.len;

        // ---- prefill
        const t_prefill = util.nowNs();
        var done: usize = 0;
        var last_rows: u32 = 0;
        while (done < prompt.len) {
            if (stream.isCancelled()) return .cancelled;
            const n: u32 = @intCast(@min(self.e.options.prefill_chunk, prompt.len - done));
            try self.model.forward(&seq, prompt[done..][0..n]);
            try self.drafter.commit(&dstate, self.taps(), n);
            done += n;
            last_rows = n;
        }
        if (max_tokens == 0) return .length;
        // First token: from the distribution after the last prompt token.
        try self.model.logits(self.model.out.hidden + (last_rows - 1) * row_bytes, 1, self.logits);
        var anchor = (try self.sampler.sample(self.logits, 1, params, seq.len - 1, &self.history))[0];
        try gpu.sync();
        stats.prefill_ns += util.nowNs() - t_prefill;
        if (try self.emit(job, anchor, self.logits, produced)) |reason| return reason;

        // ---- decode
        const t_decode = util.nowNs();
        defer stats.decode_ns += util.nowNs() - t_decode;
        var rows: [dspark.max_draft + 1]u32 = undefined;
        while (true) {
            if (stream.isCancelled()) return .cancelled;
            if (produced.* >= max_tokens) return .length;
            // A cycle emits up to n + 1 tokens; never draft past the token budget.
            const max_n: u32 = @min(self.e.options.draft_tokens, max_tokens - produced.* - 1);
            const n: u32 = if (self.e.options.adaptive_draft) self.policy.choose(max_n) else max_n;
            const pos = seq.len;

            const t0 = util.nowNs();
            const drafts = try self.drafter.draft(&dstate, anchor, n, .{ .temperature = params.temperature, .seed = params.seed });
            rows[0] = anchor;
            @memcpy(rows[1..][0..n], drafts);
            const t1 = util.nowNs();
            try self.model.forward(&seq, rows[0 .. n + 1]);
            try self.model.logits(self.model.out.hidden, n + 1, self.logits);
            try gpu.sync();
            const t2 = util.nowNs();
            const verdict = try self.sampler.verify(self.logits, self.drafter.q_logits, rows[1..][0..n], params, pos, &self.history);
            const t3 = util.nowNs();
            stats.draft_ns += t1 - t0;
            stats.target_ns += t2 - t1;
            stats.verify_ns += t3 - t2;
            self.policy.update(n, verdict.accepted, @as(f32, @floatFromInt(t3 - t0)) * 1e-6);
            stats.cycles += 1;
            stats.drafted += n;
            stats.accepted += verdict.accepted;
            for (0..verdict.accepted) |i| stats.accepted_at[i] += 1;

            // Keep the anchor and the accepted drafts; drop the rejected rows.
            const keep = verdict.accepted + 1;
            seq.truncate(pos + keep);
            try self.drafter.commit(&dstate, self.taps(), keep);

            for (0..keep) |i| {
                const token = if (i < verdict.accepted) rows[1 + i] else verdict.token;
                const row = self.logits + i * @as(u64, model_mod.vocab) * 4;
                if (try self.emit(job, token, row, produced)) |reason| return reason;
                if (produced.* >= max_tokens) return .length;
            }
            anchor = verdict.token;
        }
    }

    /// One line per request: sizes, rates and how the drafter did.
    fn logRequest(self: *Core, job: Job, produced: u32, reason: api.FinishReason) void {
        const s = &self.e.stats;
        const d = diff(s.*, self.before);
        self.before = s.*;
        const cycles: f64 = @floatFromInt(@max(d.cycles, 1));
        std.log.info("request: prompt {d}, generated {d} ({s}); prefill {d:.2} s; decode {d:.2} s = {d:.1} tok/s; {d} cycles, {d:.2} accepted of {d:.2} drafted per cycle; per cycle draft {d:.1} ms, target {d:.1} ms, verify {d:.1} ms", .{
            job.request.prompt.len,                                   produced,                                       @tagName(reason),
            secs(d.prefill_ns),                                       secs(d.decode_ns),
            @as(f64, @floatFromInt(produced)) / @max(secs(d.decode_ns), 1e-9), d.cycles,
            @as(f64, @floatFromInt(d.accepted)) / cycles,             @as(f64, @floatFromInt(d.drafted)) / cycles,
            secs(d.draft_ns) * 1e3 / cycles,                          secs(d.target_ns) * 1e3 / cycles,               secs(d.verify_ns) * 1e3 / cycles,
        });
        var buf: [256]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        for (0..dspark.max_draft) |i| w.print(" {d:.3}", .{@as(f64, @floatFromInt(d.accepted_at[i] -| self.before_at[i])) / cycles}) catch {};
        self.before_at = s.accepted_at;
        std.log.info("per-position acceptance:{s}", .{w.buffered()});
    }

    fn diff(now: Stats, then: Stats) Stats {
        var d = now;
        inline for (@typeInfo(Stats).@"struct".field_names) |name| {
            if (@TypeOf(@field(d, name)) == u64) @field(d, name) -= @field(then, name);
        }
        return d;
    }

    fn taps(self: *const Core) [4]cuda.DevicePtr {
        const o = &self.model.out;
        return .{ o.taps[0], o.taps[1], o.taps[2], o.hidden };
    }

    /// Pushes one generated token to the client. `row` holds the raw target
    /// logits the token was sampled from. Returns the finish reason when the
    /// token ends the request.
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
};

fn secs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) * 1e-9;
}
