//! The boundary between the HTTP frontend and the inference engine.
//!
//! The frontend turns an API request into a `Request` (prompt token ids plus
//! sampling parameters), creates a `Stream` for the results and hands both to
//! `Engine.submit`. The engine, running on its own thread, pushes generated
//! tokens into the stream and finally calls `Stream.finish` exactly once.
//! The frontend consumes the stream with `Stream.next` and may call
//! `Stream.cancel` from any thread.
//!
//! Contract for an engine implementation:
//!  * `submit` must not block on generation; it only enqueues. It may be
//!    called from several threads at once.
//!  * `request` and `stream` stay valid until the engine has called
//!    `stream.finish`; after that call the engine must not touch either.
//!  * Every accepted request is finished exactly once, also on cancellation
//!    (reason `.cancelled`) and on failure (reason `.failed`). A request for
//!    which `submit` returned an error is never finished.
//!  * The engine checks `stream.isCancelled()` at least once per decode step
//!    and finishes a cancelled request promptly.
//!  * Generation ends with `.stop` when a token from `stop_token_ids` is
//!    sampled (that token is still pushed and counted) and with `.length`
//!    after `max_tokens` tokens or when the context window is exhausted.
//!  * Up to `Info.max_concurrent` requests are decoded together; further
//!    submissions wait in the engine's queue or are refused with
//!    `error.Overloaded`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const TokenId = u32;

/// Largest number of alternatives per token a request may ask for.
pub const max_top_logprobs = 20;

pub const SamplingParams = struct {
    /// 0 selects greedy decoding.
    temperature: f32 = 1.0,
    /// Nucleus sampling mass in (0, 1]; 1 disables it.
    top_p: f32 = 1.0,
    /// Keep only the k most likely tokens; 0 disables it.
    top_k: u32 = 0,
    /// Drop tokens less likely than min_p times the most likely one; 0 disables it.
    min_p: f32 = 0.0,
    /// OpenAI-style additive penalties in [-2, 2].
    presence_penalty: f32 = 0.0,
    frequency_penalty: f32 = 0.0,
    /// Multiplicative penalty on tokens already present (prompt included); 1 disables it.
    repetition_penalty: f32 = 1.0,
    /// Fixed seed for reproducible sampling; null picks one per request.
    seed: ?u64 = null,
};

pub const Request = struct {
    /// Prompt token ids. Never empty.
    prompt: []const TokenId,
    /// Upper bound on generated tokens (at least 1).
    max_tokens: u32,
    sampling: SamplingParams = .{},
    /// Sampling any of these ends the request with `.stop`.
    stop_token_ids: []const TokenId = &.{},
    /// Report the log-probability of each sampled token.
    logprobs: bool = false,
    /// Additionally report this many most likely alternatives per token
    /// (0 to `max_top_logprobs`). Only meaningful with `logprobs`.
    top_logprobs: u8 = 0,
};

pub const FinishReason = enum {
    /// A stop token was sampled.
    stop,
    /// `max_tokens` or the context window was reached.
    length,
    /// The frontend cancelled the request.
    cancelled,
    /// The engine could not complete the request; see `Finish.message`.
    failed,
};

pub const Usage = struct {
    prompt_tokens: u32 = 0,
    /// Every token pushed to the stream, the stop token included.
    completion_tokens: u32 = 0,
};

pub const Finish = struct {
    reason: FinishReason,
    usage: Usage = .{},
    /// Human-readable cause for `.failed`; must have static lifetime.
    message: []const u8 = "",
};

pub const TokenLogprob = struct { id: TokenId, logprob: f32 };

pub const Token = struct {
    id: TokenId,
    /// Log-probability of `id` under the sampling distribution's source
    /// (the model's distribution before temperature); 0 when not requested.
    logprob: f32 = 0,
    /// The most likely alternatives, best first; empty when not requested.
    top: []const TokenLogprob = &.{},
};

pub const Item = union(enum) {
    token: Token,
    finished: Finish,
};

/// Result channel of one request: a queue written by the engine thread and
/// read by the frontend thread that owns the request.
pub const Stream = struct {
    gpa: Allocator,
    io: Io,
    mutex: Io.Mutex = .init,
    ready: Io.Condition = .init,
    tokens: std.ArrayList(Queued) = .empty,
    tops: std.ArrayList(TokenLogprob) = .empty,
    /// Read positions into `tokens` and `tops`.
    token_read: usize = 0,
    top_read: usize = 0,
    finish_item: ?Finish = null,
    finish_delivered: bool = false,
    cancelled: std.atomic.Value(bool) = .init(false),

    const Queued = struct { id: TokenId, logprob: f32, top_count: u8 };

    /// `gpa` must be thread-safe: both sides allocate through it.
    pub fn init(gpa: Allocator, io: Io) Stream {
        return .{ .gpa = gpa, .io = io };
    }

    /// Only after the engine has finished the request (or never accepted it).
    pub fn deinit(s: *Stream) void {
        s.tokens.deinit(s.gpa);
        s.tops.deinit(s.gpa);
    }

    // ---- engine side -----------------------------------------------------

    /// Appends one generated token. `top` is copied.
    pub fn push(s: *Stream, id: TokenId, logprob: f32, top: []const TokenLogprob) Allocator.Error!void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        std.debug.assert(s.finish_item == null);
        const n: u8 = @intCast(@min(top.len, max_top_logprobs));
        try s.tokens.append(s.gpa, .{ .id = id, .logprob = logprob, .top_count = n });
        try s.tops.appendSlice(s.gpa, top[0..n]);
        s.ready.signal(s.io);
    }

    /// Ends the request. Must be the engine's last use of the stream.
    pub fn finish(s: *Stream, result: Finish) void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        std.debug.assert(s.finish_item == null);
        s.finish_item = result;
        s.ready.broadcast(s.io);
    }

    pub fn isCancelled(s: *const Stream) bool {
        return s.cancelled.load(.acquire);
    }

    // ---- frontend side ---------------------------------------------------

    /// Asks the engine to stop. The stream still ends with a `finished` item.
    pub fn cancel(s: *Stream) void {
        s.cancelled.store(true, .release);
    }

    /// Next item in order, waiting up to `timeout_ms` for one; null on
    /// timeout. A token's `top` is copied into `top_buf` (which must hold
    /// `max_top_logprobs` entries). After the `finished` item has been
    /// returned, further calls return null.
    pub fn next(s: *Stream, timeout_ms: u32, top_buf: []TokenLogprob) ?Item {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        if (s.token_read == s.tokens.items.len and s.finish_item == null) {
            s.ready.waitTimeout(s.io, &s.mutex, .{ .duration = .{
                .raw = .fromMilliseconds(timeout_ms),
                .clock = .awake,
            } }) catch {};
        }
        if (s.token_read < s.tokens.items.len) {
            const q = s.tokens.items[s.token_read];
            s.token_read += 1;
            const top = top_buf[0..q.top_count];
            @memcpy(top, s.tops.items[s.top_read .. s.top_read + q.top_count]);
            s.top_read += q.top_count;
            if (s.token_read == s.tokens.items.len) {
                s.tokens.clearRetainingCapacity();
                s.tops.clearRetainingCapacity();
                s.token_read = 0;
                s.top_read = 0;
            }
            return .{ .token = .{ .id = q.id, .logprob = q.logprob, .top = top } };
        }
        if (s.finish_item) |f| {
            if (s.finish_delivered) return null;
            s.finish_delivered = true;
            return .{ .finished = f };
        }
        return null;
    }

    /// Blocks until the engine has finished the request, discarding whatever
    /// is still queued. Used on teardown paths after `cancel`.
    pub fn waitFinished(s: *Stream) void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        while (s.finish_item == null) s.ready.waitUncancelable(s.io, &s.mutex);
    }
};

pub const Info = struct {
    /// Requests decoded concurrently.
    max_concurrent: u32,
    /// Context window: prompt plus generated tokens.
    max_context_tokens: u32,
    vocab_size: u32,
};

pub const SubmitError = error{
    /// The engine's queue is full.
    Overloaded,
    /// The engine is shutting down.
    ShuttingDown,
    OutOfMemory,
};

/// Type-erased handle to an engine implementation.
pub const Engine = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        submit: *const fn (ptr: *anyopaque, request: *const Request, stream: *Stream) SubmitError!void,
        info: *const fn (ptr: *anyopaque) Info,
    };

    /// Enqueues a request; see the contract at the top of this file.
    pub fn submit(e: Engine, request: *const Request, stream: *Stream) SubmitError!void {
        return e.vtable.submit(e.ptr, request, stream);
    }

    pub fn info(e: Engine) Info {
        return e.vtable.info(e.ptr);
    }
};

/// Engine stand-in that replays scripted token sequences, for tests and for
/// running the server without a GPU. It follows the same contract as the
/// real engine: its own thread, up to `max_concurrent` requests advanced in
/// lock step, one token per request per step.
pub const FakeEngine = struct {
    gpa: Allocator,
    io: Io,
    options: Options,
    mutex: Io.Mutex = .init,
    work: Io.Condition = .init,
    queue: std.ArrayList(Job) = .empty,
    shutting_down: bool = false,
    thread: ?std.Thread = null,
    /// Requests accepted so far.
    submitted: std.atomic.Value(u64) = .init(0),
    /// Requests that ended with `.cancelled`.
    cancelled: std.atomic.Value(u64) = .init(0),

    pub const Options = struct {
        /// Token sequences to replay. A request with a seed replays
        /// `scripts[seed % scripts.len]`, one without replays `scripts[0]`.
        /// The slices must outlive the engine.
        scripts: []const []const TokenId,
        /// Pause between decode steps.
        delay_ms: u32 = 0,
        max_concurrent: u32 = 4,
        max_queued: u32 = 64,
        max_context_tokens: u32 = 262144,
        vocab_size: u32 = 200058,
        /// When the script is exhausted before a stop token: start over
        /// (true) or finish with `.length` (false).
        loop: bool = false,
    };

    const Job = struct {
        request: *const Request,
        stream: *Stream,
        script: []const TokenId,
        produced: u32 = 0,
    };

    /// The engine is heap-allocated because its thread keeps a pointer to it.
    pub fn create(gpa: Allocator, io: Io, options: Options) !*FakeEngine {
        std.debug.assert(options.scripts.len != 0);
        const self = try gpa.create(FakeEngine);
        errdefer gpa.destroy(self);
        self.* = .{ .gpa = gpa, .io = io, .options = options };
        self.thread = try std.Thread.spawn(.{}, run, .{self});
        return self;
    }

    /// Stops the thread; requests still queued or running end as `.cancelled`.
    pub fn destroy(self: *FakeEngine) void {
        self.mutex.lockUncancelable(self.io);
        self.shutting_down = true;
        self.work.broadcast(self.io);
        self.mutex.unlock(self.io);
        if (self.thread) |t| t.join();
        self.queue.deinit(self.gpa);
        self.gpa.destroy(self);
    }

    pub fn engine(self: *FakeEngine) Engine {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: Engine.VTable = .{ .submit = submit, .info = info };

    fn submit(ptr: *anyopaque, request: *const Request, stream: *Stream) SubmitError!void {
        const self: *FakeEngine = @ptrCast(@alignCast(ptr));
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.shutting_down) return error.ShuttingDown;
        if (self.queue.items.len >= self.options.max_concurrent + self.options.max_queued) return error.Overloaded;
        const scripts = self.options.scripts;
        const script = if (request.sampling.seed) |seed| scripts[@intCast(seed % scripts.len)] else scripts[0];
        try self.queue.append(self.gpa, .{ .request = request, .stream = stream, .script = script });
        _ = self.submitted.fetchAdd(1, .monotonic);
        self.work.signal(self.io);
    }

    fn info(ptr: *anyopaque) Info {
        const self: *FakeEngine = @ptrCast(@alignCast(ptr));
        return .{
            .max_concurrent = self.options.max_concurrent,
            .max_context_tokens = self.options.max_context_tokens,
            .vocab_size = self.options.vocab_size,
        };
    }

    fn run(self: *FakeEngine) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (self.queue.items.len == 0 and !self.shutting_down) self.work.waitUncancelable(self.io, &self.mutex);
            if (self.shutting_down) {
                for (self.queue.items) |job| self.finishJob(job, .cancelled);
                self.queue.clearRetainingCapacity();
                self.mutex.unlock(self.io);
                return;
            }
            // One decode step for the first max_concurrent jobs; the rest
            // wait, but a cancelled job leaves the queue right away.
            var i: usize = 0;
            var active: usize = 0;
            while (i < self.queue.items.len) {
                const job = &self.queue.items[i];
                var outcome: ?FinishReason = null;
                if (job.stream.isCancelled()) {
                    outcome = .cancelled;
                } else if (active < self.options.max_concurrent) {
                    active += 1;
                    outcome = self.step(job);
                }
                if (outcome) |reason| {
                    self.finishJob(job.*, reason);
                    _ = self.queue.orderedRemove(i);
                } else i += 1;
            }
            self.mutex.unlock(self.io);
            if (self.options.delay_ms != 0) {
                self.io.sleep(.fromMilliseconds(self.options.delay_ms), .awake) catch {};
            }
        }
    }

    fn finishJob(self: *FakeEngine, job: Job, reason: FinishReason) void {
        if (reason == .cancelled) _ = self.cancelled.fetchAdd(1, .monotonic);
        job.stream.finish(.{
            .reason = reason,
            .usage = .{ .prompt_tokens = @intCast(job.request.prompt.len), .completion_tokens = job.produced },
            .message = if (reason == .failed) "fake engine failure" else "",
        });
    }

    /// Produces the job's next token; returns the finish reason when the job is over.
    fn step(self: *FakeEngine, job: *Job) ?FinishReason {
        const req = job.request;
        if (job.stream.isCancelled()) return .cancelled;
        if (job.produced >= req.max_tokens) return .length;
        if (req.prompt.len + job.produced >= self.options.max_context_tokens) return .length;
        if (job.script.len == 0) return .length;
        if (job.produced >= job.script.len and !self.options.loop) return .length;
        const id = job.script[job.produced % job.script.len];

        // Made-up but well-formed log-probabilities: the sampled token first,
        // then neighbouring ids with decreasing likelihood.
        var top_buf: [max_top_logprobs]TokenLogprob = undefined;
        var top: []const TokenLogprob = &.{};
        var logprob: f32 = 0;
        if (req.logprobs) {
            logprob = -0.125;
            const n = @min(req.top_logprobs, max_top_logprobs);
            for (top_buf[0..n], 0..) |*t, k| {
                t.* = .{ .id = (id + @as(TokenId, @intCast(k))) % self.options.vocab_size, .logprob = -0.125 - 2.0 * @as(f32, @floatFromInt(k)) };
            }
            top = top_buf[0..n];
        }
        job.stream.push(id, logprob, top) catch return .failed;
        job.produced += 1;
        if (std.mem.indexOfScalar(TokenId, req.stop_token_ids, id) != null) return .stop;
        return null;
    }
};

test "fake engine replays a script, honours max_tokens, stop tokens and cancellation" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const script = [_]TokenId{ 10, 11, 12, 13, 99, 14 };
    const fake = try FakeEngine.create(gpa, io, .{ .scripts = &.{&script}, .delay_ms = 1 });
    defer fake.destroy();
    const eng = fake.engine();
    var top_buf: [max_top_logprobs]TokenLogprob = undefined;

    // Stop token ends the request; the stop token itself is delivered.
    {
        const req: Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 100, .stop_token_ids = &.{99}, .logprobs = true, .top_logprobs = 3 };
        var stream = Stream.init(gpa, io);
        defer stream.deinit();
        try eng.submit(&req, &stream);
        var got: std.ArrayList(TokenId) = .empty;
        defer got.deinit(gpa);
        const fin = while (true) {
            const item = stream.next(1000, &top_buf) orelse return error.TestTimeout;
            switch (item) {
                .token => |t| {
                    try std.testing.expectEqual(@as(usize, 3), t.top.len);
                    try std.testing.expectEqual(t.id, t.top[0].id);
                    try got.append(gpa, t.id);
                },
                .finished => |f| break f,
            }
        };
        try std.testing.expectEqualSlices(TokenId, &.{ 10, 11, 12, 13, 99 }, got.items);
        try std.testing.expectEqual(FinishReason.stop, fin.reason);
        try std.testing.expectEqual(@as(u32, 3), fin.usage.prompt_tokens);
        try std.testing.expectEqual(@as(u32, 5), fin.usage.completion_tokens);
        try std.testing.expect(stream.next(1, &top_buf) == null);
    }

    // max_tokens ends it with .length.
    {
        const req: Request = .{ .prompt = &.{1}, .max_tokens = 2 };
        var stream = Stream.init(gpa, io);
        defer stream.deinit();
        try eng.submit(&req, &stream);
        var n: u32 = 0;
        const fin = while (true) {
            switch (stream.next(1000, &top_buf) orelse return error.TestTimeout) {
                .token => n += 1,
                .finished => |f| break f,
            }
        };
        try std.testing.expectEqual(@as(u32, 2), n);
        try std.testing.expectEqual(FinishReason.length, fin.reason);
    }

    // Cancellation from another thread, with several requests in flight.
    {
        const looping = try FakeEngine.create(gpa, io, .{ .scripts = &.{&script}, .delay_ms = 1, .loop = true });
        defer looping.destroy();
        const req: Request = .{ .prompt = &.{1}, .max_tokens = 1_000_000 };
        var streams: [6]Stream = undefined;
        for (&streams) |*s| {
            s.* = Stream.init(gpa, io);
            try looping.engine().submit(&req, s);
        }
        defer for (&streams) |*s| s.deinit();
        _ = streams[0].next(1000, &top_buf) orelse return error.TestTimeout;
        for (&streams) |*s| s.cancel();
        for (&streams) |*s| s.waitFinished();
        try std.testing.expectEqual(@as(u64, 6), looping.cancelled.load(.monotonic));
    }
}
