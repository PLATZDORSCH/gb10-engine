//! Minimal HTTP/1.1 server: enough for a JSON API with server-sent events.
//! One thread per connection, keep-alive, `Content-Length` request bodies,
//! fixed-length or chunked responses.
//!
//! The rest of the frontend only sees `Request`, `Response` and `Handler`,
//! so this layer can be replaced without touching the API code.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const net = Io.net;

pub const Method = enum { GET, POST, HEAD, OPTIONS, PUT, DELETE, PATCH, other };

pub const Request = struct {
    method: Method,
    /// Path without the query string.
    path: []const u8,
    query: []const u8,
    body: []const u8,
    content_type: []const u8,
};

/// Response side of one request. Exactly one of `send` or
/// `startStream`…`endStream` is used per request.
pub const Response = struct {
    writer: *Io.Writer,
    socket: net.Socket.Handle,
    /// Whether the request was HEAD (headers only).
    head_only: bool,
    started: bool = false,
    streaming: bool = false,
    /// Set when writing failed; the connection is closed afterwards.
    failed: bool = false,

    pub const Error = error{ClientDisconnected};

    /// Sends a complete response.
    pub fn send(r: *Response, status: u16, content_type: []const u8, body: []const u8) Error!void {
        std.debug.assert(!r.started);
        r.started = true;
        r.sendRaw(status, content_type, body) catch return r.fail();
    }

    fn sendRaw(r: *Response, status: u16, content_type: []const u8, body: []const u8) Io.Writer.Error!void {
        const w = r.writer;
        try w.print("HTTP/1.1 {d} {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\n\r\n", .{ status, statusText(status), content_type, body.len });
        if (!r.head_only) try w.writeAll(body);
        try w.flush();
    }

    /// Starts a chunked response whose body is produced incrementally.
    pub fn startStream(r: *Response, status: u16, content_type: []const u8) Error!void {
        std.debug.assert(!r.started);
        r.started = true;
        r.streaming = true;
        r.startStreamRaw(status, content_type) catch return r.fail();
    }

    fn startStreamRaw(r: *Response, status: u16, content_type: []const u8) Io.Writer.Error!void {
        const w = r.writer;
        try w.print("HTTP/1.1 {d} {s}\r\nContent-Type: {s}\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n", .{ status, statusText(status), content_type });
        try w.flush();
    }

    /// Sends one piece of a streamed body immediately.
    pub fn writeChunk(r: *Response, data: []const u8) Error!void {
        std.debug.assert(r.streaming);
        if (r.failed) return error.ClientDisconnected;
        if (data.len == 0) return;
        r.writeChunkRaw(data) catch return r.fail();
    }

    fn writeChunkRaw(r: *Response, data: []const u8) Io.Writer.Error!void {
        const w = r.writer;
        try w.print("{x}\r\n", .{data.len});
        try w.writeAll(data);
        try w.writeAll("\r\n");
        try w.flush();
    }

    pub fn endStream(r: *Response) Error!void {
        std.debug.assert(r.streaming);
        if (r.failed) return error.ClientDisconnected;
        r.endStreamRaw() catch return r.fail();
    }

    fn endStreamRaw(r: *Response) Io.Writer.Error!void {
        try r.writer.writeAll("0\r\n\r\n");
        try r.writer.flush();
    }

    fn fail(r: *Response) Error {
        r.failed = true;
        return error.ClientDisconnected;
    }

    /// Whether the peer has closed the connection (or its sending half).
    /// Does not consume input.
    pub fn clientGone(r: *Response) bool {
        if (r.failed) return true;
        const linux = std.os.linux;
        // POLLRDHUP: the peer closed its end or shut down writing.
        const rdhup: i16 = 0x2000;
        var fds = [_]linux.pollfd{.{ .fd = r.socket, .events = rdhup, .revents = 0 }};
        const rc = linux.poll(&fds, 1, 0);
        if (linux.errno(rc) != .SUCCESS) return false;
        return fds[0].revents & (rdhup | linux.POLL.HUP | linux.POLL.ERR) != 0;
    }
};

pub fn statusText(status: u16) []const u8 {
    return switch (status) {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        else => "Status",
    };
}

/// Application callback. `arena` is reset after every request.
pub const Handler = struct {
    ptr: *anyopaque,
    handle: *const fn (ptr: *anyopaque, arena: Allocator, request: *const Request, response: *Response) void,
};

pub const Options = struct {
    /// Requests with a larger body are refused with 413.
    max_body_bytes: usize = 64 << 20,
};

pub const Server = struct {
    gpa: Allocator,
    io: Io,
    listener: net.Server,
    address: net.IpAddress,
    handler: Handler,
    options: Options,
    stopping: std.atomic.Value(bool) = .init(false),
    mutex: Io.Mutex = .init,
    idle: Io.Condition = .init,
    /// Sockets of live connections, so `stop` can unblock their threads.
    connections: std.ArrayList(net.Socket.Handle) = .empty,

    const header_buffer_bytes = 32 * 1024;

    /// Binds and listens. `address` may use port 0 to let the system choose;
    /// `port()` reports the result.
    pub fn listen(gpa: Allocator, io: Io, address: net.IpAddress, handler: Handler, options: Options) !*Server {
        const self = try gpa.create(Server);
        errdefer gpa.destroy(self);
        var listener = try address.listen(io, .{ .reuse_address = true });
        errdefer listener.deinit(io);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .listener = listener,
            .address = listener.socket.address,
            .handler = handler,
            .options = options,
        };
        return self;
    }

    pub fn port(self: *const Server) u16 {
        return self.address.getPort();
    }

    /// Accepts connections until `stop` is called. Each connection is served
    /// on its own thread.
    pub fn serve(self: *Server) void {
        while (!self.stopping.load(.acquire)) {
            const stream = self.listener.accept(self.io) catch |err| {
                if (self.stopping.load(.acquire)) break;
                std.log.warn("accept failed: {t}", .{err});
                self.io.sleep(.fromMilliseconds(50), .awake) catch {};
                continue;
            };
            if (self.stopping.load(.acquire)) {
                stream.close(self.io);
                break;
            }
            self.track(stream.socket.handle) catch {
                stream.close(self.io);
                continue;
            };
            const thread = std.Thread.spawn(.{}, connectionMain, .{ self, stream }) catch |err| {
                std.log.warn("cannot start connection thread: {t}", .{err});
                self.untrack(stream.socket.handle);
                stream.close(self.io);
                continue;
            };
            thread.detach();
        }
    }

    /// Makes `serve` return, closes idle connections and waits for requests
    /// in flight to finish. Callable from any thread.
    pub fn stop(self: *Server) void {
        self.stopping.store(true, .release);
        // Wake the accept call with a throwaway connection.
        var wake_address = self.address;
        if (wake_address.connect(self.io, .{ .mode = .stream })) |s| s.close(self.io) else |_| {}

        self.mutex.lockUncancelable(self.io);
        // Shutting down the receive side makes blocked reads return; a
        // response being written still goes out.
        for (self.connections.items) |fd| _ = std.os.linux.shutdown(fd, std.os.linux.SHUT.RD);
        while (self.connections.items.len != 0) self.idle.waitUncancelable(self.io, &self.mutex);
        self.mutex.unlock(self.io);
    }

    /// After `serve` has returned and `stop` has completed.
    pub fn destroy(self: *Server) void {
        self.listener.deinit(self.io);
        self.connections.deinit(self.gpa);
        self.gpa.destroy(self);
    }

    fn track(self: *Server, fd: net.Socket.Handle) !void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        try self.connections.append(self.gpa, fd);
    }

    fn untrack(self: *Server, fd: net.Socket.Handle) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (std.mem.indexOfScalar(net.Socket.Handle, self.connections.items, fd)) |i| _ = self.connections.swapRemove(i);
        self.idle.broadcast(self.io);
    }

    fn connectionMain(self: *Server, stream: net.Stream) void {
        defer {
            // Untrack before closing so `stop` never touches a reused descriptor.
            self.untrack(stream.socket.handle);
            stream.close(self.io);
        }
        self.serveConnection(stream) catch {};
    }

    const ParseError = error{ BadRequest, HeadersTooLarge, BodyTooLarge, Closed, OutOfMemory };

    fn serveConnection(self: *Server, stream: net.Stream) !void {
        const in_buf = try self.gpa.alloc(u8, header_buffer_bytes);
        defer self.gpa.free(in_buf);
        const out_buf = try self.gpa.alloc(u8, 16 * 1024);
        defer self.gpa.free(out_buf);
        var reader = stream.reader(self.io, in_buf);
        var writer = stream.writer(self.io, out_buf);
        var arena_state = std.heap.ArenaAllocator.init(self.gpa);
        defer arena_state.deinit();

        while (!self.stopping.load(.acquire)) {
            _ = arena_state.reset(.{ .retain_with_limit = 1 << 20 });
            const arena = arena_state.allocator();
            var keep_alive = true;
            var head_only = false;
            const request = readRequest(arena, &reader.interface, &writer.interface, self.options, &keep_alive, &head_only) catch |err| {
                const status: u16 = switch (err) {
                    error.Closed => return,
                    error.BadRequest => 400,
                    error.HeadersTooLarge => 431,
                    error.BodyTooLarge => 413,
                    error.OutOfMemory => 500,
                };
                var response: Response = .{ .writer = &writer.interface, .socket = stream.socket.handle, .head_only = false };
                var body: [160]u8 = undefined;
                const text = std.fmt.bufPrint(&body, "{{\"error\":{{\"message\":\"{s}\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":{d}}}}}", .{ statusText(status), status }) catch unreachable;
                response.send(status, "application/json", text) catch {};
                return;
            };

            var response: Response = .{ .writer = &writer.interface, .socket = stream.socket.handle, .head_only = head_only };
            self.handler.handle(self.handler.ptr, arena, &request, &response);
            if (!response.started) response.send(500, "text/plain", "handler produced no response\n") catch {};
            if (response.failed or !keep_alive) return;
        }
    }

    fn readLine(reader: *Io.Reader) ParseError![]const u8 {
        const line = reader.takeDelimiterInclusive('\n') catch |err| switch (err) {
            error.StreamTooLong => return error.HeadersTooLarge,
            error.EndOfStream, error.ReadFailed => return error.Closed,
        };
        return std.mem.trimEnd(u8, line, "\r\n");
    }

    fn readRequest(
        arena: Allocator,
        reader: *Io.Reader,
        writer: *Io.Writer,
        options: Options,
        keep_alive: *bool,
        head_only: *bool,
    ) ParseError!Request {
        // Tolerate blank lines between pipelined requests.
        var line = try readLine(reader);
        while (line.len == 0) line = try readLine(reader);

        var parts = std.mem.splitScalar(u8, line, ' ');
        const method_text = parts.next() orelse return error.BadRequest;
        const target_text = parts.next() orelse return error.BadRequest;
        const version = parts.next() orelse return error.BadRequest;
        if (!std.mem.startsWith(u8, version, "HTTP/1.")) return error.BadRequest;
        keep_alive.* = !std.mem.eql(u8, version, "HTTP/1.0");
        const method = std.meta.stringToEnum(Method, method_text) orelse .other;
        head_only.* = method == .HEAD;
        // The line buffer is reused by the next read, so copy what is kept.
        const target = try arena.dupe(u8, target_text);

        var content_length: ?usize = null;
        var content_type: []const u8 = "";
        var expect_continue = false;
        var chunked = false;
        while (true) {
            const header = try readLine(reader);
            if (header.len == 0) break;
            const colon = std.mem.indexOfScalar(u8, header, ':') orelse return error.BadRequest;
            const name = header[0..colon];
            const value = std.mem.trim(u8, header[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(name, "content-length")) {
                content_length = std.fmt.parseInt(usize, value, 10) catch return error.BadRequest;
            } else if (std.ascii.eqlIgnoreCase(name, "content-type")) {
                content_type = try arena.dupe(u8, value);
            } else if (std.ascii.eqlIgnoreCase(name, "connection")) {
                if (std.ascii.findIgnoreCase(value, "close") != null) keep_alive.* = false;
                if (std.ascii.findIgnoreCase(value, "keep-alive") != null) keep_alive.* = true;
            } else if (std.ascii.eqlIgnoreCase(name, "expect")) {
                expect_continue = std.ascii.findIgnoreCase(value, "100-continue") != null;
            } else if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
                chunked = std.ascii.findIgnoreCase(value, "chunked") != null;
            }
        }

        var body: []u8 = &.{};
        if (chunked) {
            if (expect_continue) {
                writer.writeAll("HTTP/1.1 100 Continue\r\n\r\n") catch return error.Closed;
                writer.flush() catch return error.Closed;
            }
            var list: std.ArrayList(u8) = .empty;
            while (true) {
                const size_line = try readLine(reader);
                const size_text = if (std.mem.indexOfScalar(u8, size_line, ';')) |i| size_line[0..i] else size_line;
                const size = std.fmt.parseInt(usize, std.mem.trim(u8, size_text, " \t"), 16) catch return error.BadRequest;
                if (size == 0) {
                    // Trailer section, then the terminating blank line.
                    while ((try readLine(reader)).len != 0) {}
                    break;
                }
                if (list.items.len + size > options.max_body_bytes) return error.BodyTooLarge;
                const dest = try list.addManyAsSlice(arena, size);
                reader.readSliceAll(dest) catch return error.Closed;
                if ((try readLine(reader)).len != 0) return error.BadRequest;
            }
            body = list.items;
        } else if (content_length) |n| {
            if (n > options.max_body_bytes) return error.BodyTooLarge;
            if (expect_continue and n != 0) {
                writer.writeAll("HTTP/1.1 100 Continue\r\n\r\n") catch return error.Closed;
                writer.flush() catch return error.Closed;
            }
            body = try arena.alloc(u8, n);
            reader.readSliceAll(body) catch return error.Closed;
        }

        const q = std.mem.indexOfScalar(u8, target, '?');
        return .{
            .method = method,
            .path = if (q) |i| target[0..i] else target,
            .query = if (q) |i| target[i + 1 ..] else "",
            .body = body,
            .content_type = content_type,
        };
    }
};

// ---------------------------------------------------------------------------
// Tests

const TestHandler = struct {
    fn handle(_: *anyopaque, arena: Allocator, request: *const Request, response: *Response) void {
        if (std.mem.eql(u8, request.path, "/stream")) {
            response.startStream(200, "text/event-stream") catch return;
            response.writeChunk("data: one\n\n") catch return;
            response.writeChunk("data: two\n\n") catch return;
            response.endStream() catch return;
            return;
        }
        const text = std.fmt.allocPrint(arena, "{t} {s} [{s}] {d}:{s}", .{ request.method, request.path, request.query, request.body.len, request.body }) catch return;
        response.send(200, "text/plain", text) catch {};
    }
};

fn testExchange(io: Io, port: u16, request_bytes: []const u8, out: []u8) ![]u8 {
    var address: net.IpAddress = .{ .ip4 = .loopback(port) };
    const stream = try address.connect(io, .{ .mode = .stream });
    defer stream.close(io);
    var wbuf: [256]u8 = undefined;
    var w = stream.writer(io, &wbuf);
    try w.interface.writeAll(request_bytes);
    try w.interface.flush();
    var rbuf: [256]u8 = undefined;
    var r = stream.reader(io, &rbuf);
    const n = try r.interface.readSliceShort(out);
    return out[0..n];
}

test "http server: requests, keep-alive, chunked streaming" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var dummy: u8 = 0;
    const server = try Server.listen(gpa, io, .{ .ip4 = .loopback(0) }, .{ .ptr = &dummy, .handle = TestHandler.handle }, .{});
    const thread = try std.Thread.spawn(.{}, Server.serve, .{server});
    defer {
        server.stop();
        thread.join();
        server.destroy();
    }

    var buf: [2048]u8 = undefined;
    // Two pipelined requests on one connection; the second closes it.
    const reply = try testExchange(io, server.port(), "POST /echo?x=1 HTTP/1.1\r\nHost: t\r\nContent-Length: 5\r\n\r\nhello" ++
        "GET /second HTTP/1.1\r\nConnection: close\r\n\r\n", &buf);
    try std.testing.expect(std.mem.indexOf(u8, reply, "POST /echo [x=1] 5:hello") != null);
    try std.testing.expect(std.mem.indexOf(u8, reply, "GET /second [] 0:") != null);

    const streamed = try testExchange(io, server.port(), "GET /stream HTTP/1.1\r\nConnection: close\r\n\r\n", &buf);
    try std.testing.expect(std.mem.indexOf(u8, streamed, "Transfer-Encoding: chunked") != null);
    try std.testing.expect(std.mem.endsWith(u8, streamed, "b\r\ndata: one\n\n\r\nb\r\ndata: two\n\n\r\n0\r\n\r\n"));

    const chunked_in = try testExchange(io, server.port(), "POST /c HTTP/1.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n", &buf);
    try std.testing.expect(std.mem.indexOf(u8, chunked_in, "POST /c [] 5:abcde") != null);

    const bad = try testExchange(io, server.port(), "garbage\r\n\r\n", &buf);
    try std.testing.expect(std.mem.startsWith(u8, bad, "HTTP/1.1 400 "));
}
