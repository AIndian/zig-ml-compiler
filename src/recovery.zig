//! One worker per process. Either inject a completion error or destroy a
//! private CUDA context in this worker. Never reset the GPU or a primary context.
const std = @import("std");
const ml = @import("ml");
const cuda = ml.cuda;
const clock = std.Io.Clock.awake;
const Model = ml.compile(.{ .rows = 2, .cols = 2 }, &.{
    .{ .matmul = .{ .rows = 2, .cols = 3 } },
    .{ .bias = 3 },
    .relu,
    .{ .matmul = .{ .rows = 3, .cols = 1 } },
    .{ .bias = 1 },
});
const context_destroyed = 709; // CUDA_ERROR_CONTEXT_IS_DESTROYED and cudaErrorContextIsDestroyed
const device_uninitialized = 201; // cudaErrorDeviceUninitialized
const Mode = enum { explicit_cuda, cuda_disabled, inject_context_loss, destroy_context };

const Loss = struct {
    stream_owner_verified: bool = false,
    drained: bool = false,
    destroy_status: ?c_int = null,
    driver_sync_status: ?c_int = null,
};

const Report = struct {
    backend: enum { cpu, cuda },
    selection: Mode,
    setup_ns: u64 = 0,
    request_ns: u64 = 0,
    verified: bool = false,
    device_bytes: usize = 0,
    failure: ?[]const u8 = null,
    diagnostic: ?cuda.Diagnostic = null,
    fault_ns: ?u64 = null,
    failed_request_isolated: bool = false,
    private_context: ?Loss = null,
};

fn elapsed(io: std.Io, start: std.Io.Timestamp) u64 {
    return @intCast(start.durationTo(clock.now(io)).toNanoseconds());
}

// The CUDA ABI has no user-data parameter. Forward the wait first, so a
// genuine async GPU error can never count as a successful injection.
threadlocal var original_api: *const cuda.Api = undefined;
threadlocal var injected = false;

fn loseContext(event: ?*anyopaque) callconv(.c) c_int {
    const status = original_api.cudaEventSynchronize(event);
    if (status != 0) return status;
    injected = true;
    return context_destroyed;
}

// Bind only in this disposable test process, using the libraries already
// selected by cuda.Api.open. Production inference never needs these symbols.
const Handle = ?*anyopaque;
const Synchronize = *const fn () callconv(.c) c_int;
const ContextApi = struct {
    cuInit: *const fn (c_uint) callconv(.c) c_int,
    cuDeviceGet: *const fn (*c_int, c_int) callconv(.c) c_int,
    cuCtxCreate_v4: *const fn (*Handle, Handle, c_uint, c_int) callconv(.c) c_int,
    cuCtxDestroy_v2: *const fn (Handle) callconv(.c) c_int,
    cuCtxGetCurrent: *const fn (*Handle) callconv(.c) c_int,
    cuStreamGetCtx: *const fn (Handle, *Handle) callconv(.c) c_int,
    cuCtxSynchronize: Synchronize,
    cudaDeviceSynchronize: Synchronize,

    extern "kernel32" fn GetProcAddress(*anyopaque, [*:0]const u8) callconv(.winapi) Handle;

    fn load(api: *cuda.Api) !ContextApi {
        var ctx: ContextApi = undefined;
        const fields = @typeInfo(ContextApi).@"struct";
        inline for (fields.field_names, fields.field_types) |name, T| {
            const lib = if (comptime std.mem.startsWith(u8, name, "cuda")) &api.runtime else &api.driver;
            @field(ctx, name) = if (@import("builtin").os.tag == .windows)
                @ptrCast(GetProcAddress(lib.module, name) orelse return error.CudaSymbolMissing)
            else
                lib.lookup(T, name) orelse return error.CudaSymbolMissing;
        }
        return ctx;
    }
};

const PrivateContext = struct {
    api: ContextApi,
    owned: Handle = null,

    fn create(api: *cuda.Api, d: *cuda.Diagnostic) !PrivateContext {
        var ctx: PrivateContext = .{ .api = try ContextApi.load(api) };
        d.operation = "cuInit";
        try d.driver(ctx.api.cuInit(0));
        d.operation = "cuDeviceGet";
        var device: c_int = -1;
        try d.driver(ctx.api.cuDeviceGet(&device, 0));
        d.operation = "cuCtxCreate";
        try d.driver(ctx.api.cuCtxCreate_v4(&ctx.owned, null, 0, device));
        if (ctx.owned == null) return error.MissingPrivateContext;
        return ctx;
    }

    fn destroy(ctx: *PrivateContext, result: *?c_int) void {
        result.* = ctx.api.cuCtxDestroy_v2(ctx.owned);
    }

    fn drop(ctx: *PrivateContext, stream: Handle, loss: *Loss, d: *cuda.Diagnostic) !void {
        var current: Handle = null;
        d.operation = "cuCtxGetCurrent";
        try d.driver(ctx.api.cuCtxGetCurrent(&current));
        if (current == null or current != ctx.owned) return error.WrongCurrentContext;
        var owner: Handle = null;
        d.operation = "cuStreamGetCtx";
        try d.driver(ctx.api.cuStreamGetCtx(stream, &owner));
        if (owner == null or owner != ctx.owned) return error.WrongStreamContext;
        loss.stream_owner_verified = true;
        d.operation = "cuCtxSynchronize";
        try d.driver(ctx.api.cuCtxSynchronize());
        loss.drained = true;
        // The owner thread makes no CUDA calls during destruction. Joining
        // leaves the destroyed context current here, as specified by CUDA.
        const helper = try std.Thread.spawn(.{}, destroy, .{ ctx, &loss.destroy_status });
        helper.join();
        ctx.owned = null; // Never submit a handle from this context again.
        d.operation = "cuCtxDestroy";
        try d.driver(loss.destroy_status orelse return error.NoDestroyResult);
        d.operation = "cuCtxSynchronize";
        loss.driver_sync_status = ctx.api.cuCtxSynchronize();
        if (loss.driver_sync_status != context_destroyed) {
            try d.driver(loss.driver_sync_status.?);
            return error.ContextStillUsable;
        }
    }
};

// cudaSetDevice would switch inference to the primary context. Only this
// worker uses a private driver context, already initialized by cuCtxCreate.
fn keepCurrentDevice(device: c_int) callconv(.c) c_int {
    var current: c_int = -1;
    const rc = original_api.cudaGetDevice(&current);
    if (rc != 0) return rc;
    return if (device == current) 0 else 101; // cudaErrorInvalidDevice
}

// After destruction the original event and stream handles are invalid.
// Forward completion and abort to a handle-free runtime call. Its actual
// CUDA status goes through the normal request failure and isolation paths.
threadlocal var synchronize: Synchronize = undefined;
fn checkCompletion(_: Handle, _: Handle) callconv(.c) c_int {
    return synchronize();
}
fn checkWait(_: Handle) callconv(.c) c_int {
    return synchronize();
}

// A regression in download() must fail the drill without ever issuing
// cudaMemcpyAsync with invalidated addresses.
fn forbiddenDownload(_: Handle, _: ?*const anyopaque, _: usize, _: c_int, _: Handle) callconv(.c) c_int {
    return device_uninitialized;
}

fn exercise(io: std.Io, report: *Report) !void {
    var x = [_]f32{ 1, 2, -2, 1 };
    var params = [_]f32{ 1, -1, 1, 0, 1, 2, 1, 0, -1, 2, -1, 1, 0.5 };
    var y: [Model.output_len]f32 = @splat(std.math.nan(f32));
    std.mem.doNotOptimizeAway(&x);
    std.mem.doNotOptimizeAway(&params);
    const expected = [_]f32{ 7.5, -2.5 };
    if (report.backend == .cpu) {
        // Disable CUDA before opening any driver or runtime libraries.
        var scratch: [Model.scratch_len]f32 = undefined;
        const start = clock.now(io);
        Model.run(&x, &params, &scratch, &y);
        std.mem.doNotOptimizeAway(&y);
        report.request_ns = elapsed(io, start);
        if (!std.mem.eql(f32, &y, &expected)) return error.WrongPrediction;
        report.verified = true;
        return;
    }

    const setup = clock.now(io);
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    errdefer report.diagnostic = d;
    original_api = &api;
    var local_api = api;
    var private: ?PrivateContext = null;
    if (report.selection == .destroy_context) {
        report.private_context = .{};
        private = try PrivateContext.create(&api, &d);
        local_api.cudaSetDevice = keepCurrentDevice;
    }
    defer if (private) |ctx| {
        if (ctx.owned) |owned| _ = ctx.api.cuCtxDestroy_v2(owned);
    };
    var model = try cuda.prepare(&local_api, Model.plan, &params, .{}, &d);
    // Context destruction owns CUDA teardown. On that path never pass dead
    // resources to deinit. The worker exits immediately after its report.
    defer if (private == null or private.?.owned != null) model.deinit();
    var request = try model.request(&d);
    defer if (private == null or private.?.owned != null) request.deinit();
    report.device_bytes = model.weights_bytes + request.buffer_bytes;
    report.setup_ns = elapsed(io, setup);

    // Verify that this worker could serve a real request before the fault.
    const start = clock.now(io);
    try request.run(&x, &y);
    report.request_ns = elapsed(io, start);
    if (!std.mem.eql(f32, &y, &expected)) return error.WrongPrediction;
    report.verified = true;
    if (report.selection == .explicit_cuda) return;

    // Keep the second output resident. A failed wait must prevent its release
    // to the host, even if a previous request has returned a valid answer.
    const before = clock.now(io);
    try request.begin();
    try request.enqueue();
    d = .{ .device = model.info.device };
    if (private) |*ctx| {
        try ctx.drop(request.stream, &report.private_context.?, &d);
        synchronize = ctx.api.cudaDeviceSynchronize;
        local_api.cudaEventRecord = checkCompletion;
        local_api.cudaEventSynchronize = checkWait;
        local_api.cudaStreamSynchronize = checkWait;
        local_api.cudaMemcpyAsync = forbiddenDownload;
        d.operation = "cudaDeviceSynchronize";
    } else {
        injected = false;
        local_api.cudaEventSynchronize = loseContext;
        d.operation = "cudaEventSynchronize";
    }
    if (request.finish()) |_| {
        return error.ContextLossMissed;
    } else |err| {
        if (err != error.CudaRuntimeFailure or d.source != .runtime) return err;
        if (private != null) {
            if (d.status != device_uninitialized and d.status != context_destroyed) return err;
        } else if (!injected or d.status != context_destroyed) return err;
        report.fault_ns = elapsed(io, before);
        report.failure = @errorName(err);
        report.diagnostic = d;
    }
    @memset(&y, std.math.nan(f32));
    if (request.download(&y)) |_| return error.OutputExposed else |err| {
        if (err != error.RequestFailed) return err;
    }
    for (y) |value| if (!std.math.isNan(value)) return error.OutputExposed;
    if (request.begin()) |_| return error.RequestReused else |err| {
        if (err != error.RequestFailed) return err;
    }
    report.failed_request_isolated = true;
}

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2) return error.ExpectedRecoveryMode;
    const mode: Mode = if (std.mem.eql(u8, args[1], "--cuda"))
        .explicit_cuda
    else if (std.mem.eql(u8, args[1], "--disable-cuda"))
        .cuda_disabled
    else if (std.mem.eql(u8, args[1], "--inject-context-loss"))
        .inject_context_loss
    else if (std.mem.eql(u8, args[1], "--destroy-context"))
        .destroy_context
    else
        return error.ExpectedRecoveryMode;
    var report: Report = .{ .selection = mode, .backend = if (mode == .cuda_disabled) .cpu else .cuda };
    exercise(init.io, &report) catch |err| {
        report.failure = @errorName(err);
    };
    var buf: [2048]u8 = undefined;
    var out = std.Io.File.Writer.init(.stdout(), init.io, &buf);
    try std.json.Stringify.value(report, .{}, &out.interface);
    try out.interface.writeByte('\n');
    try out.interface.flush();
    if (report.failed_request_isolated) return if (mode == .destroy_context) 76 else 75;
    return if (report.failure != null) 1 else 0;
}
