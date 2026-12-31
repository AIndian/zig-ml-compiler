//! Integration tests for -Dcuda=true. Success requires an actual CUDA device.
const std = @import("std");
const ml = @import("ml");
const cuda = ml.cuda;
test {
    _ = @import("dense128.zig");
    _ = @import("tiny.zig");
    _ = @import("replay.zig");
    _ = @import("optimization.zig");
}
const equal = std.testing.expectEqual;
const same = std.testing.expectEqualSlices;

// Compute each dot independently in f64. No compiler offsets or CPU kernels.
fn checkDense(m: usize, k: usize, n: usize, x: []const f32, params: []const f32, relu: bool, y: []const f32, exact: bool) !void {
    for (0..m) |row| {
        for (0..n) |col| {
            var want: f64 = 0;
            for (0..k) |p| want += @as(f64, x[row * k + p]) * params[p * n + col];
            if (params.len > k * n) want += params[k * n + col];
            if (relu) want = @max(0, want);
            const got: f64 = y[row * n + col];
            errdefer std.debug.print("row {d}, col {d}\n", .{ row, col });
            if (exact) {
                try equal(want, got);
            } else {
                try std.testing.expectApproxEqAbs(want, got, 1e-5 + 1e-4 * @abs(want));
            }
        }
    }
}

test "3x5x7 checks the bias axis, every epilogue and separate pointwise execution" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    errdefer std.debug.print("{any}\n", .{d});
    const x = [_]f32{ 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1 };
    const parameters = [_]f32{
        1,  2,  3,  4,  5,  6,  7,
        -7, -6, -5, -4, -3, -2, -1,
        1,  1,  1,  1,  1,  1,  1,
        2,  2,  2,  2,  2,  2,  2,
        -3, -3, -3, -3, -3, -3, -3,
        -3, -2, -1, 0,  1,  2,  3,
    };
    inline for (.{ false, true }) |bias| {
        inline for (.{ false, true }) |relu| {
            const ops = [_]ml.Op{.{ .matmul = .{ .rows = 5, .cols = 7 } }} ++
                (if (bias) [_]ml.Op{.{ .bias = 7 }} else [_]ml.Op{}) ++
                (if (relu) [_]ml.Op{.relu} else [_]ml.Op{});
            const Model = ml.compile(.{ .rows = 3, .cols = 5 }, &ops);
            const params = parameters[0..Model.param_len];
            for ([_]bool{ true, false }) |fuse| {
                if (!fuse and !bias and !relu) continue;
                var model = try cuda.prepare(&api, Model.plan, params, .{ .fuse = fuse }, &d);
                defer model.deinit();
                if (!fuse) try equal(0, model.fused_count);
                var req = try model.request(&d);
                defer req.deinit();
                var y: [21]f32 = undefined;
                try req.run(&x, &y);
                try checkDense(3, 5, 7, &x, params, relu, &y, true);
            }
        }
    }
}

test "seeded FP32 inputs retain precision in a tensor-core-sized product" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    errdefer std.debug.print("{any}\n", .{d});
    const Model = ml.compile(.{ .rows = 16, .cols = 128 }, &.{
        .{ .matmul = .{ .rows = 128, .cols = 128 } }, .{ .bias = 128 }, .relu,
    });
    var rng = std.Random.DefaultPrng.init(0xC0DA_0300);
    var params: [Model.param_len]f32 = undefined;
    for (&params) |*v| v.* = rng.random().float(f32) - 0.5;
    params[0] = 1;
    params[128 * 128] = 0;
    var model = try cuda.prepare(&api, Model.plan, &params, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    var x: [Model.input_len]f32 = undefined;
    var y: [Model.output_len]f32 = undefined;
    for (0..8) |_| {
        for (&x) |*v| v.* = rng.random().float(f32) - 0.5;
        // The first dot has one nonzero product. TF32 rounding loses 2^-12.
        @memset(x[0..128], 0);
        x[0] = 1 + 0x1p-12;
        try req.run(&x, &y);
        try equal(x[0], y[0]);
        try checkDense(16, 128, 128, &x, &params, true, &y, false);
    }
}

const residual: ml.Graph = .{
    .input = .{ .rows = 2, .cols = 2 },
    .nodes = &.{
        .{ .matmul = .{ .src = 0, .weights = .{ .rows = 2, .cols = 2 } } },
        .{ .bias = .{ .src = 1, .width = 2 } },
        .{ .relu = 2 },
        .{ .add = .{ .lhs = 3, .rhs = 0 } },
    },
    .outputs = &.{4},
};
const weights = [_]f32{ 2, -1, -1, 1, 1, -2 };
const input = [_]f32{ 1, 2, -3, 4 };

test "two outstanding requests share one residual model and finish in reverse order" {
    var api = try cuda.Api.open();
    defer api.close();
    var da: cuda.Diagnostic = .{};
    var db: cuda.Diagnostic = .{};
    const plan = try ml.GraphPlan(4).init(residual, .{});
    var model = try cuda.prepare(&api, plan, &weights, .{}, &da);
    defer model.deinit();
    var a = try model.request(&da);
    defer a.deinit();
    var b = try model.request(&db);
    defer b.deinit();
    var out_a: [4]f32 = undefined;
    var out_b: [4]f32 = undefined;
    const zeros = [_]f32{ 0, 0, 0, 0 };
    try a.begin();
    try a.enqueueHost(&input, &out_a);
    try b.begin();
    try b.enqueueHost(&zeros, &out_b);
    try b.finish();
    try a.finish();
    try same(f32, &.{ 2, 2, -3, 9 }, &out_a);
    try same(f32, &.{ 1, 0, 1, 0 }, &out_b);
}

test "shared product remains intact for a fork, three outputs and input passthrough" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    const graph: ml.Graph = .{
        .input = residual.input,
        .nodes = &.{
            residual.nodes[0],                                                  residual.nodes[1],                   residual.nodes[2],
            .{ .matmul = .{ .src = 1, .weights = .{ .rows = 2, .cols = 2 } } }, .{ .add = .{ .lhs = 3, .rhs = 4 } },
        },
        .outputs = &.{ 5, 1, 0 },
    };
    const params = weights ++ [_]f32{ 1, 2, 3, -1 };
    const plan = try ml.GraphPlan(5).init(graph, .{});
    var model = try cuda.prepare(&api, plan, &params, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    var out: [12]f32 = undefined;
    try req.run(&input, &out);
    try same(f32, &.{ 4, -1, 11, -22, 0, 1, -10, 7, 1, 2, -3, 4 }, &out);
}

// Interpose only the failing call. Successful allocations and frees still
// go to the real driver, allowing the test to check cleanup at each stage.
const Fault = struct {
    const Handle = ?*anyopaque;
    var malloc: @FieldType(cuda.Api, "cudaMalloc") = undefined;
    var free: @FieldType(cuda.Api, "cudaFree") = undefined;
    var remaining: usize = 0;
    var live: usize = 0;

    fn noDevice(count: *c_int) callconv(.c) c_int {
        count.* = 0;
        return 0;
    }

    fn alloc(ptr: *Handle, bytes: usize) callconv(.c) c_int {
        if (remaining == 0) return 2; // cudaErrorMemoryAllocation
        remaining -= 1;
        const status = malloc(ptr, bytes);
        if (status == 0) live += 1;
        return status;
    }

    fn release(ptr: Handle) callconv(.c) c_int {
        const status = free(ptr);
        if (status == 0 and ptr != null) live -= 1;
        return status;
    }

    fn failDescriptor(_: *Handle, _: c_int, _: c_int) callconv(.c) c_int {
        return 3; // CUBLAS_STATUS_ALLOC_FAILED
    }

    fn rejectEpilogue(_: Handle, _: c_int, _: ?*const anyopaque, _: usize) callconv(.c) c_int {
        return 15; // CUBLAS_STATUS_NOT_SUPPORTED
    }
};

test "missing GPU and allocation failures have explicit errors and release earlier buffers" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    const plan = try ml.GraphPlan(4).init(residual, .{});
    const count = api.cudaGetDeviceCount;
    api.cudaGetDeviceCount = Fault.noDevice;
    try std.testing.expectError(error.NoCudaDevice, cuda.prepare(&api, plan, &weights, .{}, &d));
    api.cudaGetDeviceCount = count;

    Fault.malloc = api.cudaMalloc;
    Fault.free = api.cudaFree;
    api.cudaMalloc = Fault.alloc;
    api.cudaFree = Fault.release;
    Fault.remaining = 0;
    try std.testing.expectError(error.DeviceOutOfMemory, cuda.prepare(&api, plan, &weights, .{}, &d));
    try equal(0, Fault.live);

    Fault.remaining = 1;
    const desc = api.cublasLtMatmulDescCreate;
    api.cublasLtMatmulDescCreate = Fault.failDescriptor;
    try std.testing.expectError(error.DeviceOutOfMemory, cuda.prepare(&api, plan, &weights, .{}, &d));
    try equal(0, Fault.live);
    try equal(3, d.status);
    try equal(0, d.step.?);
    try equal(2, d.m);
    try equal(2, d.k);
    try equal(2, d.n);
    api.cublasLtMatmulDescCreate = desc;

    {
        Fault.remaining = 1;
        var model = try cuda.prepare(&api, plan, &weights, .{}, &d);
        defer model.deinit();
        try equal(1, Fault.live);
        Fault.remaining = 1;
        try std.testing.expectError(error.DeviceOutOfMemory, model.request(&d));
        try equal(1, Fault.live);
    }
    try equal(0, Fault.live);
}

test "unsupported fused descriptor keeps both bias and activation on device" {
    var api = try cuda.Api.open();
    defer api.close();
    api.cublasLtMatmulDescSetAttribute = Fault.rejectEpilogue;
    var d: cuda.Diagnostic = .{};
    var model = try cuda.prepare(&api, ml.compileGraph(residual, .{}).plan, &weights, .{}, &d);
    defer model.deinit();
    try equal(0, model.fused_count);
    var req = try model.request(&d);
    defer req.deinit();
    var out: [4]f32 = undefined;
    try req.run(&input, &out);
    try same(f32, &.{ 2, 2, -3, 9 }, &out);
}

test "caller-owned device buffers, completion and invalid request transitions" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    var model = try cuda.prepare(&api, ml.compileGraph(residual, .{}).plan, &weights, .{ .workspace_limit = 0 }, &d);
    defer model.deinit();
    try equal(0, model.workspace_bytes);
    var req = try model.request(&d);
    defer req.deinit();
    var y: [4]f32 = undefined;
    try std.testing.expectError(error.BufferSizeMismatch, req.run(input[0..3], &y));
    try std.testing.expectError(error.OutputNotReady, req.download(&y));
    try std.testing.expectError(error.NotRecording, req.enqueue());
    try std.testing.expectError(error.NotCompleted, req.elapsedNs());
    try req.run(&.{ 0, 0, 0, 0 }, &y);
    // The graph refers only to internal buffers. A borrowed pair must
    // still run at its own addresses after replay has been enabled.
    try req.enableReplay();
    const src = (try d.allocate(&api, @sizeOf(@TypeOf(input)))).?;
    defer _ = api.cudaFree(src);
    const dst = (try d.allocate(&api, @sizeOf(@TypeOf(y)))).?;
    defer _ = api.cudaFree(dst);
    try d.runtime(api.cudaMemcpyAsync(src, &input, input.len * 4, 1, req.stream));
    try d.runtime(api.cudaStreamSynchronize(req.stream));
    try req.begin();
    try std.testing.expectError(error.RequestBusy, req.begin());
    try std.testing.expectError(error.RequestBusy, req.upload(&input));
    try req.enqueueDevice(.{ .ptr = src, .len = input.len }, .{ .ptr = dst, .len = y.len });
    try req.finish();
    _ = try req.elapsedNs();
    try std.testing.expectError(error.OutputNotReady, req.download(&y));
    try d.runtime(api.cudaMemcpyAsync(&y, dst, y.len * 4, 2, req.stream));
    try d.runtime(api.cudaStreamSynchronize(req.stream));
    try same(f32, &.{ 2, 2, -3, 9 }, &y);
    try req.begin();
    try std.testing.expectError(error.OverlappingBuffers, req.enqueueDevice(.{ .ptr = src, .len = 4 }, .{ .ptr = src, .len = 4 }));
    try std.testing.expectError(error.RequestFailed, req.begin());
}

test "a two-layer resident run never uploads weights or intermediates again" {
    const Transfers = struct {
        var real_copy: @FieldType(cuda.Api, "cudaMemcpyAsync") = undefined;
        var bytes: [4]usize = @splat(0);
        fn copy(dst: ?*anyopaque, src: ?*const anyopaque, n: usize, direction: c_int, stream: ?*anyopaque) callconv(.c) c_int {
            bytes[@intCast(direction)] += n;
            return real_copy(dst, src, n, direction, stream);
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    Transfers.real_copy = api.cudaMemcpyAsync;
    api.cudaMemcpyAsync = Transfers.copy;
    const Model = ml.compile(residual.input, &.{
        .{ .matmul = .{ .rows = 2, .cols = 3 } }, .{ .bias = 3 }, .relu,
        .{ .matmul = .{ .rows = 3, .cols = 1 } }, .{ .bias = 1 },
    });
    var d: cuda.Diagnostic = .{};
    var params = [_]f32{ 1, -1, 1, 0, 1, 2, 1, 0, -1, 2, -1, 1, 0.5 };
    var model = try cuda.prepare(&api, Model.plan, &params, .{}, &d);
    defer model.deinit();
    @memset(&params, 0);
    try equal(52, Transfers.bytes[1]);
    var req = try model.request(&d);
    defer req.deinit();
    try req.upload(&.{ 1, 2, -2, 1 });
    try equal(68, Transfers.bytes[1]);
    for (0..4) |_| {
        try req.begin();
        try req.enqueue();
        try req.finish();
        try same(usize, &.{ 0, 68, 0, 0 }, &Transfers.bytes);
    }
    var y: [2]f32 = undefined;
    try req.download(&y);
    try same(f32, &.{ 7.5, -2.5 }, &y);
    try same(usize, &.{ 0, 68, 8, 0 }, &Transfers.bytes);
}

test "zero-capacity identity and parameter-free pointwise work across a block boundary" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    const shape: ml.Shape = .{ .rows = 1, .cols = 257 };
    var x: [257]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) - 128;
    var y: [257]f32 = undefined;
    {
        const identity = try ml.GraphPlan(0).init(.{ .input = shape, .nodes = &.{}, .outputs = &.{0} }, .{});
        var model = try cuda.prepare(&api, identity, &.{}, .{}, &d);
        defer model.deinit();
        var req = try model.request(&d);
        defer req.deinit();
        try req.run(&x, &y);
        try same(f32, &x, &y);
    }
    const plan = try ml.GraphPlan(2).init(.{
        .input = shape,
        .nodes = &.{ .{ .relu = 0 }, .{ .add = .{ .lhs = 1, .rhs = 0 } } },
        .outputs = &.{2},
    }, .{});
    var model = try cuda.prepare(&api, plan, &.{}, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    try req.run(&x, &y);
    for (x, y) |a, b| try equal(a + @max(a, 0), b);
}
