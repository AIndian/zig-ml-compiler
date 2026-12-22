//! ABI v1. Callers see only the opaque handle and fixed-width status codes
//! in include/zig_ml.h. Each handle has one execution slot and no global state.
const std = @import("std");
const ml = @import("ml");
const allocator = if (@import("builtin").is_test) std.testing.allocator else std.heap.page_allocator;
const has_cuda = ml.cuda != void;
const abi_version = 1;

const Status = enum(u32) {
    ok = 0,
    invalid_argument = 1,
    abi_mismatch = 2,
    bad_state = 3,
    invalid_model = 4,
    buffer_size = 5,
    backend_unavailable = 6,
    out_of_memory = 7,
    execution_error = 8,
};

const Backend = enum(u32) { cpu = 0, cuda = 1 };

const Cpu = struct {
    model: ml.onnx.Model,
    scratch: []f32,

    fn deinit(self: *Cpu) void {
        allocator.free(self.scratch);
        self.model.deinit();
    }
};

const Gpu = if (has_cuda) struct {
    const Prepared = ml.cuda.Prepared(ml.onnx.Plan);
    api: ml.cuda.Api,
    diagnostic: ml.cuda.Diagnostic,
    prepared: Prepared,
    request: @TypeOf(Prepared.request(undefined, undefined) catch unreachable),

    // Initialize in place. A request borrows the addresses of its API,
    // prepared model and diagnostics until deinit drains its stream.
    fn init(self: *@This(), model: *const ml.onnx.Model) !void {
        self.api = try ml.cuda.Api.open();
        errdefer self.api.close();
        self.diagnostic = .{};
        self.prepared = try ml.cuda.prepare(&self.api, model.plan, model.params, .{}, &self.diagnostic);
        errdefer self.prepared.deinit();
        self.request = try self.prepared.request(&self.diagnostic);
    }

    fn deinit(self: *@This()) void {
        self.request.deinit();
        self.prepared.deinit();
        self.api.close();
    }
} else void;

const Handle = struct {
    backend: Backend,
    state: enum { empty, ready, pending, failed } = .empty,
    executor: union { cpu: Cpu, cuda: Gpu } = undefined,
    input_len: usize = 0,
    output_len: usize = 0,
    message: [*:0]const u8 = "",

    fn fail(self: *Handle, status: Status, err: anyerror) Status {
        self.message = @errorName(err).ptr;
        return switch (err) {
            error.OutOfMemory, error.DeviceOutOfMemory => .out_of_memory,
            else => status,
        };
    }

    fn executionFailed(self: *Handle, err: anyerror) Status {
        self.state = .failed;
        return self.fail(.execution_error, err);
    }

    fn success(self: *Handle) Status {
        self.message = "";
        return .ok;
    }
};

export fn zml_abi_version() u32 {
    return abi_version;
}

export fn zml_create(version: u32, backend: u32, out: ?*?*Handle) Status {
    const dest = out orelse return .invalid_argument;
    dest.* = null;
    if (version != abi_version) return .abi_mismatch;
    const device: Backend = switch (backend) {
        0 => .cpu,
        1 => if (has_cuda) .cuda else return .backend_unavailable,
        else => return .invalid_argument,
    };
    const h = allocator.create(Handle) catch return .out_of_memory;
    h.* = .{ .backend = device };
    dest.* = h;
    return .ok;
}

export fn zml_prepare(handle: ?*Handle, onnx: ?[*]const u8, len: usize) Status {
    const h = handle orelse return .invalid_argument;
    if (h.state != .empty) return h.fail(.bad_state, error.AlreadyPrepared);
    const data = onnx orelse return h.fail(.invalid_argument, error.NullModel);
    if (len > ml.onnx.max_file_bytes) return h.fail(.invalid_model, error.ModelTooLarge);
    var model = ml.onnx.load(allocator, data[0..len]) catch |err| return h.fail(.invalid_model, err);
    h.input_len = model.plan.input_len;
    h.output_len = model.plan.output_len;
    switch (h.backend) {
        .cpu => {
            const scratch = allocator.alloc(f32, model.plan.scratch_len) catch |err| {
                model.deinit();
                return h.fail(.out_of_memory, err);
            };
            h.executor = .{ .cpu = .{ .model = model, .scratch = scratch } };
        },
        .cuda => if (has_cuda) {
            defer model.deinit();
            h.executor = .{ .cuda = undefined };
            h.executor.cuda.init(&model) catch |err| return h.fail(.backend_unavailable, err);
        } else unreachable,
    }
    h.state = .ready;
    return h.success();
}

export fn zml_lengths(handle: ?*Handle, input_len: ?*usize, output_len: ?*usize) Status {
    const h = handle orelse return .invalid_argument;
    if (h.state != .ready) return h.fail(.bad_state, error.NotReady);
    if (input_len == null or output_len == null or input_len == output_len)
        return h.fail(.invalid_argument, error.InvalidLengthPointers);
    input_len.?.* = h.input_len;
    output_len.?.* = h.output_len;
    return h.success();
}

export fn zml_run(handle: ?*Handle, input: ?[*]align(1) const f32, input_len: usize, output: ?[*]align(1) f32, output_len: usize) Status {
    const h = handle orelse return .invalid_argument;
    if (h.state != .ready) return h.fail(.bad_state, error.NotReady);
    const x = input orelse return h.fail(.invalid_argument, error.NullInput);
    const y = output orelse return h.fail(.invalid_argument, error.NullOutput);
    if (input_len != h.input_len or output_len != h.output_len)
        return h.fail(.buffer_size, error.BufferSizeMismatch);
    const a = @intFromPtr(x);
    const b = @intFromPtr(y);
    if ((a | b) % @alignOf(f32) != 0) return h.fail(.invalid_argument, error.MisalignedBuffer);
    if (if (a <= b) b - a < input_len * @sizeOf(f32) else a - b < output_len * @sizeOf(f32))
        return h.fail(.invalid_argument, error.OverlappingBuffers);
    const src: []const f32 = @alignCast(x[0..input_len]);
    const dst: []f32 = @alignCast(y[0..output_len]);
    switch (h.backend) {
        .cpu => {
            const cpu = &h.executor.cpu;
            cpu.model.plan.run(src, cpu.model.params, cpu.scratch, dst) catch |err| return h.executionFailed(err);
        },
        .cuda => if (has_cuda) {
            const req = &h.executor.cuda.request;
            req.begin() catch |err| return h.executionFailed(err);
            req.enqueueHost(src, dst) catch |err| return h.executionFailed(err);
        } else unreachable,
    }
    // Both backends follow the same ownership protocol, even when the CPU
    // finishes synchronously. No second writer can borrow a pending slot.
    h.state = .pending;
    return h.success();
}

export fn zml_wait(handle: ?*Handle) Status {
    const h = handle orelse return .invalid_argument;
    if (h.state != .pending) return h.fail(.bad_state, error.NoPendingRun);
    if (has_cuda and h.backend == .cuda)
        h.executor.cuda.request.finish() catch |err| return h.executionFailed(err);
    h.state = .ready;
    return h.success();
}

export fn zml_last_error(handle: ?*const Handle) [*:0]const u8 {
    return if (handle) |h| h.message else "NullHandle";
}

export fn zml_destroy(handle: ?*Handle) void {
    const h = handle orelse return;
    if (h.state != .empty) switch (h.backend) {
        .cpu => h.executor.cpu.deinit(),
        .cuda => if (has_cuda) h.executor.cuda.deinit() else unreachable,
    };
    allocator.destroy(h);
}

test "C ABI rejects wrong versions, unknown backends and null arguments" {
    const eql = std.testing.expectEqual;
    var h: ?*Handle = null;
    try eql(@as(u32, 1), zml_abi_version());
    try eql(Status.abi_mismatch, zml_create(0, 0, &h));
    try eql(Status.abi_mismatch, zml_create(2, 0, &h));
    try eql(Status.invalid_argument, zml_create(1, 2, &h));
    if (!has_cuda) try eql(Status.backend_unavailable, zml_create(1, 1, &h));
    try std.testing.expect(h == null);
    try eql(Status.invalid_argument, zml_create(1, 0, null));
    try eql(Status.invalid_argument, zml_prepare(null, null, 0));
    try eql(Status.invalid_argument, zml_lengths(null, null, null));
    try eql(Status.invalid_argument, zml_run(null, null, 0, null, 0));
    try eql(Status.invalid_argument, zml_wait(null));
    zml_destroy(null);
}

test "C ABI owns model data, accepts retry and enforces one run per wait" {
    try exerciseHandle(0);
    if (has_cuda) try exerciseHandle(1);
}

fn exerciseHandle(backend: u32) !void {
    const eql = std.testing.expectEqual;
    var h: ?*Handle = null;
    try eql(Status.ok, zml_create(1, backend, &h));
    defer zml_destroy(h);
    var nx: usize = 0;
    var ny: usize = 0;
    var x = [_]f32{ 1, 2, -2, 1 };
    var y: [2]f32 = undefined;
    try eql(Status.bad_state, zml_lengths(h, &nx, &ny));
    try eql(Status.bad_state, zml_run(h, &x, x.len, &y, y.len));
    try eql(Status.bad_state, zml_wait(h));
    try eql(Status.invalid_argument, zml_prepare(h, null, 0));
    try eql(Status.invalid_model, zml_prepare(h, "x", std.math.maxInt(usize)));
    try std.testing.expectEqualStrings("ModelTooLarge", std.mem.span(zml_last_error(h)));
    try eql(Status.invalid_model, zml_prepare(h, "x", 1));
    try std.testing.expect(std.mem.len(zml_last_error(h)) != 0);
    var bytes = @embedFile("demo").*;
    try eql(Status.ok, zml_prepare(h, &bytes, bytes.len));
    @memset(&bytes, 0);
    try eql(Status.bad_state, zml_prepare(h, &bytes, bytes.len));
    try eql(Status.invalid_argument, zml_lengths(h, null, &ny));
    try eql(Status.invalid_argument, zml_lengths(h, &nx, &nx));
    try eql(Status.ok, zml_lengths(h, &nx, &ny));
    try eql(x.len, nx);
    try eql(y.len, ny);
    try eql(Status.invalid_argument, zml_run(h, null, nx, &y, ny));
    try eql(Status.invalid_argument, zml_run(h, &x, nx, null, ny));
    try eql(Status.invalid_argument, zml_run(h, &x, nx, x[1..].ptr, ny));
    try eql(Status.invalid_argument, zml_run(h, @ptrFromInt(@intFromPtr(&x) + 1), nx, &y, ny));
    try eql(Status.buffer_size, zml_run(h, &x, nx - 1, &y, ny));
    try eql(Status.buffer_size, zml_run(h, &x, nx, &y, ny + 1));
    for (0..2) |_| {
        @memset(&y, std.math.nan(f32));
        try eql(Status.ok, zml_run(h, &x, nx, &y, ny));
        try std.testing.expectEqualStrings("", std.mem.span(zml_last_error(h)));
        try eql(Status.bad_state, zml_run(h, &x, nx, &y, ny));
        try eql(Status.ok, zml_wait(h));
        try std.testing.expectEqualSlices(f32, &.{ 7.5, -2.5 }, &y);
        try eql(Status.bad_state, zml_wait(h));
    }
    // Destruction also releases a handle whose successful run is pending.
    try eql(Status.ok, zml_run(h, &x, nx, &y, ny));
}
