//! Exercise the narrow FP32 kernel and the boundaries of its dispatch rule.
const std = @import("std");
const ml = @import("ml");
const cuda = ml.cuda;
const expect = std.testing.expect;

const Case = struct {
    m: usize = 4,
    k: usize = 128,
    n: usize = 128,
    alpha: f32 = 1,
    variant: enum {
        dense,
        no_bias,
        no_relu,
        passthrough,
        residual,
        reversed,
        residual_passthrough,
        export_relu,
        double_relu,
    } = .dense,
    options: cuda.Options = .{},

    fn plan(s: Case) !ml.GraphPlan(4) {
        const nodes = [_]ml.Node{
            .{ .matmul = .{ .src = 0, .weights = .{ .rows = s.k, .cols = s.n }, .alpha = s.alpha } },
            if (s.variant == .no_bias) .{ .relu = 1 } else .{ .bias = .{ .src = 1, .width = s.n } },
            .{ .relu = 2 },
            .{ .add = switch (s.variant) {
                .reversed => .{ .lhs = 0, .rhs = 3 },
                .double_relu => .{ .lhs = 3, .rhs = 3 },
                else => .{ .lhs = 3, .rhs = 0 },
            } },
        };
        const count: usize = switch (s.variant) {
            .no_bias, .no_relu => 2,
            .dense, .passthrough => 3,
            else => 4,
        };
        return ml.GraphPlan(4).init(.{
            .input = .{ .rows = s.m, .cols = s.k },
            .nodes = nodes[0..count],
            .outputs = switch (s.variant) {
                .passthrough, .residual_passthrough => &.{ count, 0 },
                .export_relu => &.{ count, 3 },
                else => &.{count},
            },
        }, .{});
    }
};

test "packed dense and both residual add orders match f64 on fresh calls and changed replay inputs" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    var rng = std.Random.DefaultPrng.init(0xd128);
    var params: [128 * 128 + 128]f32 = undefined;
    for (&params) |*v| v.* = rng.random().float(f32) - 0.5;
    // Keep both edge columns above the ReLU threshold for every input.
    params[128 * 128] = 1;
    params[128 * 128 + 127] = 2;
    for (0..128) |i| {
        params[i * 128] = if (i == 0) 1 else 0;
        params[i * 128 + 127] = if (i == 127) -1 else 0;
    }
    for ([_]Case{
        .{ .m = 1 },
        .{ .m = 7 },
        .{ .m = 16 },
        .{ .m = 64, .options = .{ .residual128 = false } },
        .{ .m = 65 },
        .{ .m = 256 },
        .{ .m = 1, .variant = .residual },
        .{ .m = 7, .variant = .reversed },
        .{ .m = 16, .variant = .residual },
        .{ .m = 64, .variant = .residual },
    }) |s| {
        const residual = s.variant != .dense;
        const plan = try s.plan();
        var gpu = try cuda.prepare(&api, plan, &params, s.options, &d);
        defer gpu.deinit();
        try expect(gpu.usesDense128() and gpu.usesResidual128() == residual);
        var req = try gpu.request(&d);
        defer req.deinit();
        try expect(req.scratch == null and req.buffer_bytes == (plan.input_len + plan.output_len) * 4);
        var x: [256 * 128]f32 = undefined;
        var y: [256 * 128]f32 = undefined;
        for (0..3) |pass| {
            if (pass == 1) try req.enableReplay();
            for (x[0..plan.input_len]) |*v| v.* = rng.random().float(f32) - 0.5;
            @memset(y[0..plan.output_len], std.math.nan(f32));
            try req.run(x[0..plan.input_len], y[0..plan.output_len]);
            for (0..s.m) |row| {
                for (0..128) |col| {
                    var dot: f64 = 0;
                    for (0..128) |i| dot += @as(f64, x[row * 128 + i]) * params[i * 128 + col];
                    const skip: f64 = if (residual) x[row * 128 + col] else 0;
                    const want = @max(0, dot + params[128 * 128 + col]) + skip;
                    try std.testing.expectApproxEqAbs(want, @as(f64, y[row * 128 + col]), 1e-5 + 1e-4 * @abs(want));
                }
            }
        }
    }
}

test "mapped output observes new inputs and preserves resident replay and timing" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    const plan = try (Case{ .m = 4 }).plan();
    const params: [128 * 129]f32 = @splat(1);
    var gpu = try cuda.prepare(&api, plan, &params, .{}, &d);
    defer gpu.deinit();
    var req = try gpu.request(&d);
    defer req.deinit();
    var x: [512]f32 = @splat(1);
    var y: [512]f32 = undefined;
    try std.testing.expectError(error.GraphNotCaptured, req.enableMappedOutput(2048));
    try req.enableReplay();
    try req.enableQueuedReplay();
    try std.testing.expectError(error.MappedOutputTooLarge, req.enableMappedOutput(2047));
    try std.testing.expectError(error.MappedOutputNotEnabled, req.runMapped(&x, &y));
    try req.enableMappedOutput(2048);
    const exec = req.mapped_output.?.exec;
    try req.enableMappedOutput(2048);
    try expect(req.mapped_output.?.exec == exec);
    try expect(req.mapped_output.?.values.len == 512);
    try std.testing.expectError(error.BufferSizeMismatch, req.runMapped(x[1..], &y));
    try std.testing.expectError(error.BufferSizeMismatch, req.runMapped(&x, y[1..]));
    try req.run(&x, &y);
    for (y) |v| try expect(v == 129);
    for (0..3) |i| {
        for (&x, 0..) |*v, j| v.* = @as(f32, @floatFromInt(i + j / 128)) - 1;
        @memset(&y, std.math.nan(f32));
        @memset(req.mapped_output.?.values, std.math.nan(f32));
        try req.runMapped(&x, &y);
        try expect(try req.elapsedNs() > 0);
        for (y, x) |v, input| try expect(v == @max(0, 128 * input + 1));
        try std.testing.expectError(error.OutputNotReady, req.download(&y));
        try req.begin();
        try std.testing.expectError(error.RequestBusy, req.runMapped(&x, &y));
        try req.enqueue();
        try req.finish();
        var resident: [512]f32 = undefined;
        try req.download(&resident);
        try std.testing.expectEqualSlices(f32, &y, &resident);
    }
}

test "mapped setup is retryable and a failed wait never publishes output" {
    const Fault = struct {
        fn noMemory(_: *?*anyopaque, _: ?*anyopaque, _: c_ulonglong) callconv(.c) c_int {
            return 2;
        }
        fn reject(_: ?*anyopaque) callconv(.c) c_int {
            return 1;
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    const plan = try (Case{ .m = 1 }).plan();
    const params: [128 * 129]f32 = @splat(1);
    var gpu = try cuda.prepare(&api, plan, &params, .{}, &d);
    defer gpu.deinit();
    var req = try gpu.request(&d);
    defer req.deinit();
    try req.enableReplay();
    const mapping = api.mapping;
    api.mapping = null;
    try std.testing.expectError(error.UnsupportedMappedOutput, req.enableMappedOutput(512));
    api.mapping = mapping;
    const instantiate = api.graphs.?.cudaGraphInstantiate;
    api.graphs.?.cudaGraphInstantiate = Fault.noMemory;
    try std.testing.expectError(error.DeviceOutOfMemory, req.enableMappedOutput(512));
    try expect(req.mapped_output == null);
    var memory: ?*anyopaque = null;
    try d.runtime(api.cudaMallocHost(&memory, 1024));
    defer _ = api.cudaFreeHost(memory);
    const buffers: [*]f32 = @ptrCast(@alignCast(memory.?));
    try std.testing.expectError(error.DeviceOutOfMemory, req.bindTransfers(buffers[0..128], buffers[128..256]));
    try expect(req.bound_graph == null);
    api.graphs.?.cudaGraphInstantiate = instantiate;
    try req.bindTransfers(buffers[0..128], buffers[128..256]);
    req.unbindTransfers();
    try req.enableMappedOutput(512);
    const x: [128]f32 = @splat(1);
    var y: [128]f32 = @splat(-1);
    api.cudaEventSynchronize = Fault.reject;
    try std.testing.expectError(error.CudaRuntimeFailure, req.runMapped(&x, &y));
    for (y) |v| try expect(v == -1);
    try std.testing.expectError(error.RequestFailed, req.runMapped(&x, &y));
}

test "residual128 borrows the caller's input and output even with replay enabled" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    const plan = try (Case{ .m = 1, .variant = .residual }).plan();
    const params: [128 * 128 + 128]f32 = @splat(1);
    var gpu = try cuda.prepare(&api, plan, &params, .{}, &d);
    defer gpu.deinit();
    try expect(gpu.usesResidual128());
    var req = try gpu.request(&d);
    defer req.deinit();
    try req.enableReplay();

    // The dot is negative. The shortcut must survive the activation.
    const x: [128]f32 = @splat(-2);
    var y: [128]f32 = undefined;
    const src = (try d.allocate(&api, x.len * 4)).?;
    defer _ = api.cudaFree(src);
    const dst = (try d.allocate(&api, y.len * 4)).?;
    defer _ = api.cudaFree(dst);
    try d.runtime(api.cudaMemcpyAsync(src, &x, x.len * 4, 1, req.stream));
    try d.runtime(api.cudaMemsetAsync(dst, 0, y.len * 4, req.stream));
    try d.runtime(api.cudaStreamSynchronize(req.stream));
    try req.begin();
    try req.enqueueDevice(.{ .ptr = src, .len = x.len }, .{ .ptr = dst, .len = y.len });
    try req.finish();
    try d.runtime(api.cudaMemcpyAsync(&y, dst, y.len * 4, 2, req.stream));
    try d.runtime(api.cudaStreamSynchronize(req.stream));
    try std.testing.expectEqualSlices(f32, &x, &y);
}

test "packed replay captures 24 kernels and preserves order across all enqueue forms" {
    try checkQueuedReplay(true);
}

test "queued replay groups complete unfused cuBLASLt residual predictions in stream order" {
    try checkQueuedReplay(false);
}

fn checkQueuedReplay(use_packed: bool) !void {
    // Record calls at the CUDA boundary. Repeated resident inferences write
    // identical outputs, so an output-only check could miss omitted work.
    const Trace = struct {
        const Handle = ?*anyopaque;
        var kernel: @FieldType(cuda.Api, "cuLaunchKernel") = undefined;
        var graph: *const fn (Handle, Handle) callconv(.c) c_int = undefined;
        var event: @FieldType(cuda.Api, "cudaEventRecord") = undefined;
        var copy: @FieldType(cuda.Api, "cudaMemcpyAsync") = undefined;
        var batch: Handle = null;
        var calls: [128]u8 = undefined;
        var len: usize = 0;

        fn note(c: u8) void {
            calls[len] = c;
            len += 1;
        }
        fn check(want: []const u8) !void {
            try std.testing.expectEqualStrings(want, calls[0..len]);
            len = 0;
        }
        fn launchKernel(f: Handle, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, stream: Handle, args: ?[*]const Handle, extra: ?[*]const Handle) callconv(.c) c_int {
            note('K');
            return kernel(f, gx, gy, gz, bx, by, bz, shared, stream, args, extra);
        }
        fn launchGraph(exec: Handle, stream: Handle) callconv(.c) c_int {
            note(if (exec == batch) 'B' else '1');
            return graph(exec, stream);
        }
        fn recordEvent(e: Handle, stream: Handle) callconv(.c) c_int {
            note('E');
            return event(e, stream);
        }
        fn transfer(dst: Handle, src: ?*const anyopaque, bytes: usize, kind: c_int, stream: Handle) callconv(.c) c_int {
            note(if (kind == 1) 'U' else 'D');
            return copy(dst, src, bytes, kind, stream);
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    var other_d: cuda.Diagnostic = .{};
    const plan = try (Case{ .m = 1, .variant = .residual }).plan();
    const params: [128 * 128 + 128]f32 = @splat(1);
    var gpu = try cuda.prepare(&api, plan, &params, .{ .dense128 = use_packed, .fuse = use_packed }, &d);
    defer gpu.deinit();
    try expect(gpu.usesDense128() == use_packed);
    var req = try gpu.request(&d);
    defer req.deinit();
    var other = try gpu.request(&other_d);
    defer other.deinit();
    const x: [128]f32 = @splat(1);
    const changed: [128]f32 = @splat(-2);
    var y: [128]f32 = undefined;
    try other.upload(&x);
    try req.upload(&x);
    try req.capture();
    try std.testing.expectError(error.GraphNotCaptured, req.enableQueuedReplay());
    try req.enableReplay();
    Trace.batch = null;
    Trace.len = 0;
    Trace.kernel = api.cuLaunchKernel;
    Trace.graph = api.graphs.?.cudaGraphLaunch;
    Trace.event = api.cudaEventRecord;
    Trace.copy = api.cudaMemcpyAsync;
    api.cuLaunchKernel = Trace.launchKernel;
    api.graphs.?.cudaGraphLaunch = Trace.launchGraph;
    api.cudaEventRecord = Trace.recordEvent;
    api.cudaMemcpyAsync = Trace.transfer;

    try req.begin();
    for (0..3) |_| try req.enqueue();
    try req.finish();
    try Trace.check("E111E");
    _ = try req.elapsedNs();
    try req.enableQueuedReplay();
    Trace.batch = req.queued_exec.?;
    try req.enableQueuedReplay();
    // One packed launch or two pointwise launches after each library
    // product (bias with ReLU, then the residual add).
    try expect(req.queueWidth() == @as(u8, if (use_packed) 24 else 8));
    try Trace.check(if (use_packed) "KKKKKKKKKKKKKKKKKKKKKKKK" else "KKKKKKKKKKKKKKKK");
    try std.testing.expectError(error.NotCompleted, req.elapsedNs());
    try std.testing.expectError(error.OutputNotReady, req.download(&y));
    try req.begin();
    try std.testing.expectError(error.RequestBusy, req.enableQueuedReplay());
    try req.enqueue();
    try Trace.check("E1");
    for (0..7) |_| try req.enqueue();
    try Trace.check("");
    for (0..42) |_| try req.enqueue();
    try Trace.check(if (use_packed) "BB" else "BBBBBB");
    try req.finish();
    try Trace.check("1E");
    try req.download(&y);
    for (y) |v| try expect(v == 130);
    try Trace.check("D");

    try req.begin();
    try req.enqueue();
    try Trace.check("E1");
    for (0..2) |_| try req.enqueue();
    try req.enqueueHost(&changed, &y);
    try Trace.check("11U1D");
    for (0..2) |_| try req.enqueue();
    try req.enqueueReplay();
    try Trace.check("111");
    for (0..3) |_| try req.enqueue();
    try req.enqueueDevice(.{ .ptr = other.input.?, .len = x.len }, .{ .ptr = other.output.?, .len = y.len });
    try Trace.check(if (use_packed) "111K" else "111KK");
    for (0..req.queueWidth()) |_| try req.enqueue();
    try req.finish();
    try Trace.check("BE");
    try std.testing.expectEqualSlices(f32, &changed, &y);
    @memset(&y, 0);
    try req.download(&y);
    try std.testing.expectEqualSlices(f32, &changed, &y);
    try Trace.check("D");

    // Overwrite the immediate launch's output before any deferred work.
    // Only the grouped replay can restore the result for the new input.
    try req.upload(&x);
    try req.begin();
    try req.enqueue();
    try d.runtime(api.cudaMemsetAsync(req.output, 0, y.len * @sizeOf(f32), req.stream));
    for (0..req.queueWidth()) |_| try req.enqueue();
    try req.finish();
    try req.download(&y);
    try Trace.check("UE1BED");
    for (y) |v| try expect(v == 130);
}

test "queued replay requires FP32 and real inputs, allows capture retry and drains launch failures" {
    const Fault = struct {
        const Handle = ?*anyopaque;
        fn noMemory(_: *Handle, _: Handle, _: c_ulonglong) callconv(.c) c_int {
            return 2;
        }
        fn reject(_: Handle, _: Handle) callconv(.c) c_int {
            return 1;
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    const graphs = api.graphs.?;
    var d: cuda.Diagnostic = .{};
    const plan = try (Case{ .m = 1 }).plan();
    const params: [128 * 128 + 128]f32 = @splat(1);
    const x: [128]f32 = @splat(1);
    {
        var half = try cuda.prepare(&api, plan, &params, .{ .precision = .fp16 }, &d);
        defer half.deinit();
        var req = try half.request(&d);
        defer req.deinit();
        try req.enableReplay();
        try std.testing.expectError(error.UnsupportedQueuedReplay, req.enableQueuedReplay());
        try std.testing.expectError(error.UnsupportedMappedOutput, req.enableMappedOutput(512));
        try expect(req.queued_exec == null);
    }
    for ([_]bool{ true, false }) |use_packed| {
        var gpu = try cuda.prepare(&api, plan, &params, .{ .dense128 = use_packed }, &d);
        defer gpu.deinit();
        {
            var req = try gpu.request(&d);
            defer req.deinit();
            try req.enableReplay();
            if (!use_packed) try std.testing.expectError(error.UnsupportedMappedOutput, req.enableMappedOutput(512));
            api.graphs.?.cudaGraphInstantiate = Fault.noMemory;
            try std.testing.expectError(error.DeviceOutOfMemory, req.enableQueuedReplay());
            try expect(req.graph_exec != null and req.queued_exec == null);
            api.graphs.?.cudaGraphInstantiate = graphs.cudaGraphInstantiate;
            try req.enableQueuedReplay();
            try req.begin();
            try std.testing.expectError(error.InputNotReady, req.enqueue());
            try std.testing.expectError(error.RequestFailed, req.enableQueuedReplay());
        }
        for ([_]bool{ false, true }) |full| {
            var req = try gpu.request(&d);
            defer req.deinit();
            try req.enableReplay();
            try req.enableQueuedReplay();
            try req.upload(&x);
            try req.begin();
            try req.enqueue();
            for (0..req.queueWidth() - 1) |_| try req.enqueue();
            api.graphs.?.cudaGraphLaunch = Fault.reject;
            defer api.graphs.?.cudaGraphLaunch = graphs.cudaGraphLaunch;
            if (full) {
                try std.testing.expectError(error.CudaRuntimeFailure, req.enqueue());
            } else {
                try std.testing.expectError(error.CudaRuntimeFailure, req.finish());
            }
            try expect(req.queued_calls == 0 and req.state == .failed);
            try std.testing.expectError(error.RequestFailed, req.begin());
            try std.testing.expectError(error.NotCompleted, req.elapsedNs());
        }
    }
}

test "dense128 excludes unsupported shapes, graph forms, precision, tuning and opt-out" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    const params: [128 * 128 + 128]f32 = @splat(1);
    const x: [257 * 128]f32 = @splat(1);
    var y: [257 * 128]f32 = undefined;
    for ([_]Case{
        .{ .m = 257 },
        .{ .k = 127 },
        .{ .n = 127 },
        .{ .alpha = 0.5 },
        .{ .variant = .no_bias },
        .{ .variant = .no_relu },
        .{ .variant = .double_relu },
        .{ .variant = .passthrough },
        .{ .options = .{ .dense128 = false } },
        .{ .options = .{ .tune = true } },
        .{ .options = .{ .fuse = false } },
        .{ .options = .{ .precision = .fp16 } },
        .{ .variant = .residual_passthrough },
        .{ .variant = .export_relu },
        .{ .variant = .residual, .m = 65 },
        .{ .variant = .residual, .alpha = 0.5 },
        .{ .variant = .residual, .options = .{ .dense128 = false } },
        .{ .variant = .residual, .options = .{ .residual128 = false } },
        .{ .variant = .residual, .options = .{ .tune = true } },
        .{ .variant = .residual, .options = .{ .fuse = false } },
        .{ .variant = .residual, .options = .{ .precision = .fp16 } },
    }) |s| {
        const plan = try s.plan();
        var gpu = try cuda.prepare(&api, plan, params[0..plan.param_len], s.options, &d);
        defer gpu.deinit();
        try expect(!gpu.usesDense128() and !gpu.usesResidual128());
        var req = try gpu.request(&d);
        defer req.deinit();
        @memset(y[0..plan.output_len], std.math.nan(f32));
        try req.run(x[0..plan.input_len], y[0..plan.output_len]);
        var dense: f32 = @as(f32, @floatFromInt(s.k)) * s.alpha;
        if (s.variant != .no_bias) dense += 1;
        const want = switch (s.variant) {
            .residual, .residual_passthrough, .export_relu => dense + 1,
            .double_relu => dense + dense,
            else => dense,
        };
        for (y[0 .. s.m * s.n]) |v| try expect(v == want);
        const extra = y[s.m * s.n .. plan.output_len];
        if (s.variant == .passthrough or s.variant == .residual_passthrough)
            try std.testing.expectEqualSlices(f32, x[0..plan.input_len], extra);
        if (s.variant == .export_relu) for (extra) |v| try expect(v == dense);
    }
}

test "dense128 falls back to cuBLASLt when PTX JIT compilation is disabled" {
    const Fault = struct {
        var attempted = false;
        fn reject(_: *?*anyopaque, _: ?*const anyopaque) callconv(.c) c_int {
            attempted = true;
            return 223; // CUDA_ERROR_JIT_COMPILATION_DISABLED
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    api.cuModuleLoadData = Fault.reject;
    var d: cuda.Diagnostic = .{};
    const plan = try (Case{ .m = 16 }).plan();
    const params: [128 * 128 + 128]f32 = @splat(1);
    var gpu = try cuda.prepare(&api, plan, &params, .{}, &d);
    defer gpu.deinit();
    try expect(Fault.attempted and gpu.products[0].dense128_fn == null and gpu.products[0].op != null);
    var req = try gpu.request(&d);
    defer req.deinit();
    const x: [16 * 128]f32 = @splat(1);
    var y: [16 * 128]f32 = undefined;
    try req.run(&x, &y);
    for (y) |v| try expect(v == 129);
}

test "automatic reuse invalidates a changed kernel policy and a missing cached kernel" {
    const Fault = struct {
        fn reject(_: *?*anyopaque, _: ?*const anyopaque) callconv(.c) c_int {
            return 223;
        }
    };
    const Model = ml.compile(.{ .rows = 1, .cols = 128 }, &.{
        .{ .matmul = .{ .rows = 128, .cols = 128 } }, .{ .bias = 128 }, .relu,
    });
    const Auto = cuda.Auto(Model);
    var api = try cuda.Api.open();
    defer api.close();
    var cache: Auto.Cache = .{};
    var runner: Auto = .{};
    defer runner.deinit();
    const x: [128]f32 = @splat(1);
    const params: [Model.param_len]f32 = @splat(1);
    const options: cuda.AutoOptions = .{ .confirmation_ns = 0 };
    try runner.init(std.testing.io, &api, &params, &x, &cache, options);
    try expect(runner.decision.dense128 and cache.key != null);
    runner.deinit();
    const saved = cache;
    try runner.init(std.testing.io, &api, &params, null, &cache, .{ .confirmation_ns = 0, .dense128 = false });
    try expect(!runner.decision.cache_hit and cache.key == null);
    runner.deinit();
    cache = saved;
    cache.decision.device = .cuda;
    api.cuModuleLoadData = Fault.reject;
    try runner.init(std.testing.io, &api, &params, null, &cache, options);
    try expect(runner.cause != null and runner.cause.? == error.CachedKernelUnavailable and cache.key == null);
    try expect(runner.decision.device == .cpu and runner.request == null);
}
