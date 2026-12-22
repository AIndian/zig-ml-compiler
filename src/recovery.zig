//! One worker per process. The supervisor in scripts/recovery.py injects a
//! local CUDA completion error, disables CUDA, then starts a new CUDA process.
//! No device reset or modification of global CUDA state is required.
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
const context_destroyed = 709; // cudaErrorContextIsDestroyed, CUDA 13 driver_types.h
const Mode = enum { explicit_cuda, cuda_disabled, inject_context_loss };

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
    var model = try cuda.prepare(&api, Model.plan, &params, .{}, &d);
    defer model.deinit();
    var request = try model.request(&d);
    defer request.deinit();
    report.device_bytes = model.weights_bytes + request.buffer_bytes;
    report.setup_ns = elapsed(io, setup);

    // Verify that this worker could serve a real request before injection.
    const start = clock.now(io);
    try request.run(&x, &y);
    report.request_ns = elapsed(io, start);
    if (!std.mem.eql(f32, &y, &expected)) return error.WrongPrediction;
    report.verified = true;
    if (report.selection != .inject_context_loss) return;

    // Keep the second output resident. A failed wait must prevent its release
    // to the host, even if a previous request has returned a valid answer.
    var local_api = api;
    local_api.cudaEventSynchronize = loseContext;
    const before = clock.now(io);
    try request.begin();
    try request.enqueue();
    original_api = &api;
    injected = false;
    request.api = &local_api;
    defer request.api = &api;
    d = .{ .device = model.info.device, .operation = "finish" };
    if (request.finish()) |_| {
        return error.InjectionMissed;
    } else |err| {
        if (!injected or err != error.CudaRuntimeFailure or d.source != .runtime or d.status != context_destroyed)
            return err;
        d.operation = "cudaEventSynchronize";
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
    // 75 is reserved for a verified simulated failure after teardown.
    return if (report.failed_request_isolated) 75 else if (report.failure != null) 1 else 0;
}
