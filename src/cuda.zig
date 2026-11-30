//! Minimal hand-written binding to the CUDA driver API (libcuda).
//! Only what the engine uses is declared; names follow cuda.h of CUDA 13.0,
//! including its versioned symbol suffixes.
const std = @import("std");

pub const Device = c_int;
pub const Context = ?*opaque {};
pub const Module = ?*opaque {};
pub const Function = ?*opaque {};
pub const Stream = ?*opaque {};
pub const Graph = ?*opaque {};
pub const GraphExec = ?*opaque {};
const GraphExecUpdateInfo = extern struct { result: c_int, error_node: ?*anyopaque, error_from_node: ?*anyopaque };
pub const DevicePtr = u64;
pub const Result = c_int;

extern fn cuInit(flags: c_uint) Result;
extern fn cuDeviceGet(device: *Device, ordinal: c_int) Result;
extern fn cuDeviceGetName(name: [*]u8, len: c_int, dev: Device) Result;
extern fn cuDeviceGetAttribute(pi: *c_int, attrib: c_int, dev: Device) Result;
extern fn cuCtxCreate_v4(pctx: *Context, params: ?*anyopaque, flags: c_uint, dev: Device) Result;
extern fn cuCtxDestroy_v2(ctx: Context) Result;
extern fn cuCtxSynchronize() Result;
extern fn cuMemGetInfo_v2(free: *usize, total: *usize) Result;
extern fn cuModuleLoadData(module: *Module, image: *const anyopaque) Result;
extern fn cuModuleGetFunction(hfunc: *Function, hmod: Module, name: [*:0]const u8) Result;
extern fn cuMemAlloc_v2(dptr: *DevicePtr, bytesize: usize) Result;
extern fn cuMemFree_v2(dptr: DevicePtr) Result;
extern fn cuMemAllocHost_v2(pp: *?*anyopaque, bytesize: usize) Result;
extern fn cuMemFreeHost(p: ?*anyopaque) Result;
extern fn cuMemcpyHtoD_v2(dst: DevicePtr, src: *const anyopaque, bytes: usize) Result;
extern fn cuMemcpyDtoH_v2(dst: *anyopaque, src: DevicePtr, bytes: usize) Result;
extern fn cuMemcpyDtoD_v2(dst: DevicePtr, src: DevicePtr, bytes: usize) Result;
extern fn cuMemsetD32_v2(dst: DevicePtr, value: c_uint, n: usize) Result;
extern fn cuLaunchKernel(
    f: Function,
    grid_x: c_uint,
    grid_y: c_uint,
    grid_z: c_uint,
    block_x: c_uint,
    block_y: c_uint,
    block_z: c_uint,
    shared_mem_bytes: c_uint,
    stream: Stream,
    kernel_params: ?[*]?*anyopaque,
    extra: ?[*]?*anyopaque,
) Result;
extern fn cuMemcpyDtoDAsync_v2(dst: DevicePtr, src: DevicePtr, bytes: usize, stream: Stream) Result;
extern fn cuMemsetD32Async(dst: DevicePtr, value: c_uint, n: usize, stream: Stream) Result;
extern fn cuStreamCreate(stream: *Stream, flags: c_uint) Result;
extern fn cuStreamDestroy_v2(stream: Stream) Result;
extern fn cuStreamSynchronize(stream: Stream) Result;
extern fn cuStreamBeginCapture_v2(stream: Stream, mode: c_int) Result;
extern fn cuStreamEndCapture(stream: Stream, graph: *Graph) Result;
extern fn cuGraphInstantiateWithFlags(exec: *GraphExec, graph: Graph, flags: c_ulonglong) Result;
extern fn cuGraphLaunch(exec: GraphExec, stream: Stream) Result;
extern fn cuGraphExecDestroy(exec: GraphExec) Result;
extern fn cuGraphDestroy(graph: Graph) Result;
extern fn cuGraphExecUpdate_v2(exec: GraphExec, graph: Graph, info: *GraphExecUpdateInfo) Result;
const LaunchAttribute = extern struct { id: u32, pad: u32 = 0, value: [64]u8 align(8) };
const LaunchConfig = extern struct {
    grid_x: c_uint,
    grid_y: c_uint,
    grid_z: c_uint,
    block_x: c_uint,
    block_y: c_uint,
    block_z: c_uint,
    shared_bytes: c_uint,
    stream: Stream,
    attrs: [*]const LaunchAttribute,
    n_attrs: c_uint,
};
extern fn cuLaunchKernelEx(config: *const LaunchConfig, f: Function, params: ?*anyopaque, extra: ?*anyopaque) Result;
extern fn cuFuncSetAttribute(f: Function, attrib: c_int, value: c_int) Result;
extern fn cuGetErrorString(err: Result, str: *?[*:0]const u8) Result;

pub const Error = error{Cuda};

fn check(r: Result, comptime what: []const u8) Error!void {
    if (r == 0) return;
    var msg: ?[*:0]const u8 = null;
    _ = cuGetErrorString(r, &msg);
    std.log.err("CUDA: {s} failed with {d} ({s})", .{ what, r, if (msg) |m| std.mem.span(m) else "?" });
    return error.Cuda;
}

pub const Gpu = struct {
    device: Device,
    context: Context,
    module: Module,
    /// Stream of every launch, copy and fill (null: the default stream).
    stream: Stream = null,
    /// Launch kernels with programmatic dependent launch (see PDL_ENTRY in
    /// kernels/common.cuh): each may start while its predecessor finishes.
    pdl: bool = false,

    /// Initializes the driver, creates a context on GPU 0 and loads the kernel image.
    pub fn init(cubin: []const u8) Error!Gpu {
        try check(cuInit(0), "cuInit");
        var dev: Device = 0;
        try check(cuDeviceGet(&dev, 0), "cuDeviceGet");
        var ctx: Context = null;
        try check(cuCtxCreate_v4(&ctx, null, 0, dev), "cuCtxCreate");
        var mod: Module = null;
        try check(cuModuleLoadData(&mod, cubin.ptr), "cuModuleLoadData");
        return .{ .device = dev, .context = ctx, .module = mod };
    }

    pub fn deinit(g: *Gpu) void {
        if (g.stream != null) _ = cuStreamDestroy_v2(g.stream);
        _ = cuCtxDestroy_v2(g.context);
    }

    pub fn name(g: *const Gpu, buf: []u8) []const u8 {
        if (cuDeviceGetName(buf.ptr, @intCast(buf.len), g.device) != 0) return "?";
        return std.mem.sliceTo(buf, 0);
    }

    pub fn attribute(g: *const Gpu, attrib: c_int) Error!c_int {
        var v: c_int = 0;
        try check(cuDeviceGetAttribute(&v, attrib, g.device), "cuDeviceGetAttribute");
        return v;
    }

    pub fn memInfo(_: *const Gpu) Error!struct { free: usize, total: usize } {
        var free_bytes: usize = 0;
        var total_bytes: usize = 0;
        try check(cuMemGetInfo_v2(&free_bytes, &total_bytes), "cuMemGetInfo");
        return .{ .free = free_bytes, .total = total_bytes };
    }

    pub fn function(g: *const Gpu, comptime kernel_name: [:0]const u8) Error!Function {
        var f: Function = null;
        try check(cuModuleGetFunction(&f, g.module, kernel_name.ptr), "cuModuleGetFunction(" ++ kernel_name ++ ")");
        return f;
    }

    /// Like `function` for a name only known at run time.
    pub fn functionNamed(g: *const Gpu, kernel_name: [:0]const u8) Error!Function {
        var f: Function = null;
        const r = cuModuleGetFunction(&f, g.module, kernel_name.ptr);
        if (r != 0) std.log.err("kernel '{s}' not found in the module", .{kernel_name});
        try check(r, "cuModuleGetFunction");
        return f;
    }

    pub fn alloc(_: *const Gpu, bytes: usize) Error!DevicePtr {
        var p: DevicePtr = 0;
        try check(cuMemAlloc_v2(&p, bytes), "cuMemAlloc");
        return p;
    }

    pub fn free(_: *const Gpu, p: DevicePtr) void {
        _ = cuMemFree_v2(p);
    }

    /// Page-locked host memory. On this integrated GPU the same address is
    /// valid inside kernels, so the slice can be filled by the CPU (file
    /// reads) and consumed by the GPU without a copy.
    pub fn allocShared(_: *const Gpu, bytes: usize) Error![]align(4096) u8 {
        // cuMemAllocHost only guarantees page alignment for large blocks, so
        // allocate a page more and keep the original pointer just below the
        // aligned start.
        var p: ?*anyopaque = null;
        try check(cuMemAllocHost_v2(&p, bytes + 4096), "cuMemAllocHost");
        const raw = @intFromPtr(p.?);
        const aligned = std.mem.alignForward(usize, raw + @sizeOf(usize), 4096);
        @as(*usize, @ptrFromInt(aligned - @sizeOf(usize))).* = raw;
        const base: [*]align(4096) u8 = @ptrFromInt(aligned);
        return base[0..bytes];
    }

    pub fn freeShared(_: *const Gpu, mem: []align(4096) u8) void {
        const raw = @as(*const usize, @ptrFromInt(@intFromPtr(mem.ptr) - @sizeOf(usize))).*;
        _ = cuMemFreeHost(@ptrFromInt(raw));
    }

    pub fn upload(_: *const Gpu, comptime T: type, dst: DevicePtr, src: []const T) Error!void {
        try check(cuMemcpyHtoD_v2(dst, src.ptr, src.len * @sizeOf(T)), "cuMemcpyHtoD");
    }

    pub fn download(_: *const Gpu, comptime T: type, dst: []T, src: DevicePtr) Error!void {
        try check(cuMemcpyDtoH_v2(dst.ptr, src, dst.len * @sizeOf(T)), "cuMemcpyDtoH");
    }

    /// Allocates device memory and fills it from `src`.
    pub fn allocFrom(g: *const Gpu, comptime T: type, src: []const T) Error!DevicePtr {
        const p = try g.alloc(src.len * @sizeOf(T));
        errdefer g.free(p);
        try g.upload(T, p, src);
        return p;
    }

    /// Device-to-device copy.
    /// Device-to-device copy, ordered with the launches of `stream`.
    pub fn copy(g: *const Gpu, dst: DevicePtr, src: DevicePtr, bytes: usize) Error!void {
        try check(cuMemcpyDtoDAsync_v2(dst, src, bytes, g.stream), "cuMemcpyDtoDAsync");
    }

    pub fn fill32(g: *const Gpu, dst: DevicePtr, value: u32, count: usize) Error!void {
        try check(cuMemsetD32Async(dst, value, count, g.stream), "cuMemsetD32Async");
    }

    /// A stream that, like the default stream's users, is ordered with the
    /// legacy default stream (so cuBLAS and the synchronous copies stay in
    /// order with its work), but can be captured into graphs.
    pub fn createStream(_: *const Gpu) Error!Stream {
        var s: Stream = null;
        try check(cuStreamCreate(&s, 0), "cuStreamCreate");
        return s;
    }

    pub fn destroyStream(_: *const Gpu, s: Stream) void {
        _ = cuStreamDestroy_v2(s);
    }

    /// Records the work issued on `stream` (which must not be the default
    /// stream) until `endCapture` into a graph instead of running it.
    pub fn beginCapture(g: *const Gpu) Error!void {
        // Mode 2: thread-local, other threads may keep using CUDA.
        try check(cuStreamBeginCapture_v2(g.stream, 2), "cuStreamBeginCapture");
    }

    /// Ends the capture; returns the recorded graph (free with destroyGraphDef).
    pub fn endCapture(g: *const Gpu) Error!Graph {
        var graph: Graph = null;
        try check(cuStreamEndCapture(g.stream, &graph), "cuStreamEndCapture");
        return graph;
    }

    pub fn instantiate(_: *const Gpu, graph: Graph) Error!GraphExec {
        var exec: GraphExec = null;
        try check(cuGraphInstantiateWithFlags(&exec, graph, 0), "cuGraphInstantiate");
        return exec;
    }

    /// Makes `exec` run `graph` instead; false when their shapes differ.
    pub fn updateExec(_: *const Gpu, exec: GraphExec, graph: Graph) bool {
        var info: GraphExecUpdateInfo = undefined;
        return cuGraphExecUpdate_v2(exec, graph, &info) == 0;
    }

    pub fn destroyGraphDef(_: *const Gpu, graph: Graph) void {
        _ = cuGraphDestroy(graph);
    }

    pub fn launchGraph(g: *const Gpu, exec: GraphExec) Error!void {
        try check(cuGraphLaunch(exec, g.stream), "cuGraphLaunch");
    }

    pub fn destroyGraph(_: *const Gpu, exec: GraphExec) void {
        _ = cuGraphExecDestroy(exec);
    }

    pub fn sync(_: *const Gpu) Error!void {
        try check(cuCtxSynchronize(), "cuCtxSynchronize");
    }

    /// Launches `f` on the default stream. `args` is a tuple whose fields
    /// match the kernel's parameter list by position, size and alignment.
    pub fn launch(g: *const Gpu, f: Function, grid: [3]u32, block: [3]u32, args: anytype) Error!void {
        return g.launchShared(f, grid, block, 0, args);
    }

    /// Allows `f` to use up to `bytes` of dynamic shared memory per block.
    pub fn setMaxDynamicShared(_: *const Gpu, f: Function, bytes: u32) Error!void {
        try check(cuFuncSetAttribute(f, 8, @intCast(bytes)), "cuFuncSetAttribute");
    }

    /// Like `launch`, with `shared_bytes` of dynamic shared memory.
    pub fn launchShared(g: *const Gpu, f: Function, grid: [3]u32, block: [3]u32, shared_bytes: u32, args: anytype) Error!void {
        // Every argument is copied into its own 8-byte slot so the driver can
        // read it through a pointer regardless of how the tuple is laid out.
        const names = @typeInfo(@TypeOf(args)).@"struct".field_names;
        var slots: [names.len]u64 = undefined;
        var ptrs: [names.len]?*anyopaque = undefined;
        inline for (names, 0..) |field_name, i| {
            const value = @field(args, field_name);
            comptime std.debug.assert(@sizeOf(@TypeOf(value)) <= 8);
            slots[i] = 0;
            @memcpy(std.mem.asBytes(&slots[i])[0..@sizeOf(@TypeOf(value))], std.mem.asBytes(&value));
            ptrs[i] = @ptrCast(&slots[i]);
        }
        if (g.pdl) {
            var attr_val: LaunchAttribute = .{ .id = 6, .value = @splat(0) }; // PROGRAMMATIC_STREAM_SERIALIZATION
            attr_val.value[0] = 1;
            const cfg: LaunchConfig = .{
                .grid_x = grid[0],
                .grid_y = grid[1],
                .grid_z = grid[2],
                .block_x = block[0],
                .block_y = block[1],
                .block_z = block[2],
                .shared_bytes = shared_bytes,
                .stream = g.stream,
                .attrs = @ptrCast(&attr_val),
                .n_attrs = 1,
            };
            return check(cuLaunchKernelEx(&cfg, f, @ptrCast(&ptrs), null), "cuLaunchKernelEx");
        }
        try check(cuLaunchKernel(f, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared_bytes, g.stream, &ptrs, null), "cuLaunchKernel");
    }
};

pub const attr = struct {
    pub const multiprocessor_count: c_int = 16;
    pub const integrated: c_int = 18;
    pub const compute_capability_major: c_int = 75;
    pub const compute_capability_minor: c_int = 76;
};
