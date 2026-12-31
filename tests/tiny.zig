//! Verify the optional single-block FP32 product and its dispatch boundaries.
const std = @import("std");
const ml = @import("ml");
const cuda = ml.cuda;
const expect = std.testing.expect;

const Case = struct {
    m: usize = 8,
    k: usize = 8,
    n: usize = 8,
    alpha: f32 = 1,
    variant: enum { dense, no_bias, no_relu, passthrough, residual } = .dense,
    options: cuda.Options = .{ .tiny = true },

    fn plan(s: Case) !ml.GraphPlan(4) {
        const nodes = [_]ml.Node{
            .{ .matmul = .{ .src = 0, .weights = .{ .rows = s.k, .cols = s.n }, .alpha = s.alpha } },
            if (s.variant == .no_bias) .{ .relu = 1 } else .{ .bias = .{ .src = 1, .width = s.n } },
            .{ .relu = 2 },
            .{ .add = .{ .lhs = 3, .rhs = 0 } },
        };
        const count: usize = switch (s.variant) {
            .no_bias, .no_relu => 2,
            .dense, .passthrough => 3,
            .residual => 4,
        };
        return ml.GraphPlan(4).init(.{
            .input = .{ .rows = s.m, .cols = s.k },
            .nodes = nodes[0..count],
            .outputs = if (s.variant == .passthrough) &.{ count, 0 } else &.{count},
        }, .{});
    }
};

test "tiny FP32 covers every feature tail and replays with changed inputs" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    var rng = std.Random.DefaultPrng.init(0x321616);
    var params: [17 * 16]f32 = undefined;
    var x: [32 * 16]f32 = undefined;
    var y: [32 * 16]f32 = undefined;
    for ([_]Case{
        .{ .m = 1, .k = 1, .n = 1 },
        .{ .m = 3, .k = 5, .n = 7 },
        .{ .m = 13, .k = 10, .n = 2 },
        .{ .m = 7, .k = 15, .n = 13 },
        .{},
        .{ .m = 32, .k = 16, .n = 16 },
    }) |s| {
        const plan = try s.plan();
        for (params[0..plan.param_len]) |*v| v.* = rng.random().float(f32) - 0.5;
        var gpu = try cuda.prepare(&api, plan, params[0..plan.param_len], s.options, &d);
        defer gpu.deinit();
        try expect(gpu.usesTiny() and !gpu.usesDense128() and gpu.fused_count == 1);
        try expect(gpu.lt == null and gpu.workspace_bytes == 0 and gpu.weights_bytes == 4 * plan.param_len);
        var req = try gpu.request(&d);
        defer req.deinit();
        for (0..3) |pass| {
            if (pass == 1) try req.enableReplay();
            for (x[0..plan.input_len]) |*v| v.* = rng.random().float(f32) - 0.5;
            @memset(y[0..plan.output_len], std.math.nan(f32));
            if (pass == 2) {
                try req.enableTimedReplay();
                try req.upload(x[0..plan.input_len]);
                try req.runTimedReplay();
                _ = try req.elapsedNs();
                try req.download(y[0..plan.output_len]);
            } else try req.run(x[0..plan.input_len], y[0..plan.output_len]);
            for (0..s.m) |row| {
                for (0..s.n) |col| {
                    var dot: f32 = 0;
                    for (0..s.k) |i| dot = @mulAdd(f32, x[row * s.k + i], params[i * s.n + col], dot);
                    const want = @max(0, dot + params[s.k * s.n + col]);
                    try std.testing.expectEqual(want, y[row * s.n + col]);
                }
            }
        }
    }
}

test "tiny FP32 requires opt-in, eligible dimensions and one ordinary fused product" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    const params: [18 * 17]f32 = @splat(1);
    for ([_]Case{
        .{ .options = .{} },
        .{ .m = 33 },
        .{ .k = 17 },
        .{ .n = 17 },
        .{ .alpha = 0.5 },
        .{ .variant = .no_relu },
        .{ .variant = .no_bias },
        .{ .variant = .passthrough },
        .{ .variant = .residual },
        .{ .options = .{ .tiny = true, .fuse = false } },
        .{ .options = .{ .tiny = true, .precision = .fp16 } },
        .{ .options = .{ .tiny = true, .tune = true } },
        .{ .options = .{ .tiny = true, .tune_latency = true } },
    }) |s| {
        const plan = try s.plan();
        var gpu = try cuda.prepare(&api, plan, params[0..plan.param_len], s.options, &d);
        defer gpu.deinit();
        try expect(!gpu.usesTiny() and gpu.products[0].op != null);
    }
}

test "tiny falls back on unavailable PTX but reports other driver errors" {
    const Fault = struct {
        var status: c_int = 1;
        var original: @FieldType(cuda.Api, "cuModuleLoadData") = undefined;

        fn rejectFirst(module: *?*anyopaque, source: ?*const anyopaque) callconv(.c) c_int {
            // A separate unfused epilogue may still need its own module.
            if (status == 0) return original(module, source);
            defer status = 0;
            return status;
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    Fault.original = api.cuModuleLoadData;
    api.cuModuleLoadData = Fault.rejectFirst;
    var d: cuda.Diagnostic = .{};
    const s: Case = .{};
    const plan = try s.plan();
    const params: [9 * 8]f32 = @splat(1);
    try std.testing.expectError(error.CudaDriverFailure, cuda.prepare(&api, plan, &params, s.options, &d));
    try expect(d.source == .driver and d.status == 1);
    Fault.status = 223; // CUDA_ERROR_JIT_COMPILATION_DISABLED
    var gpu = try cuda.prepare(&api, plan, &params, s.options, &d);
    defer gpu.deinit();
    try expect(Fault.status == 0 and !gpu.usesTiny() and gpu.products[0].op != null);
    var req = try gpu.request(&d);
    defer req.deinit();
    const x: [64]f32 = @splat(1);
    var y: [64]f32 = undefined;
    try req.run(&x, &y);
    for (y) |v| try expect(v == 9);
}
