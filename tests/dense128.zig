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
    variant: enum { dense, no_bias, no_relu, residual, passthrough } = .dense,
    options: cuda.Options = .{},

    fn plan(s: Case) !ml.GraphPlan(4) {
        const nodes = [_]ml.Node{
            .{ .matmul = .{ .src = 0, .weights = .{ .rows = s.k, .cols = s.n }, .alpha = s.alpha } },
            if (s.variant == .no_bias) .{ .relu = 1 } else .{ .bias = .{ .src = 1, .width = s.n } },
            .{ .relu = 2 },
            .{ .add = .{ .lhs = 3, .rhs = 0 } },
        };
        const count: usize = switch (s.variant) {
            .no_bias, .no_relu => 2,
            .residual => 4,
            else => 3,
        };
        return ml.GraphPlan(4).init(.{
            .input = .{ .rows = s.m, .cols = s.k },
            .nodes = nodes[0..count],
            .outputs = if (s.variant == .passthrough) &.{ 3, 0 } else &.{count},
        }, .{});
    }
};

test "dense128 checks every column against f64 on fresh host calls and changed replay inputs" {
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
    for ([_]usize{ 1, 7, 16, 64 }) |m| {
        const plan = try (Case{ .m = m }).plan();
        var gpu = try cuda.prepare(&api, plan, &params, .{}, &d);
        defer gpu.deinit();
        try expect(gpu.products[0].dense128_fn != null);
        var req = try gpu.request(&d);
        defer req.deinit();
        var x: [64 * 128]f32 = undefined;
        var y: [64 * 128]f32 = undefined;
        for (0..3) |pass| {
            if (pass == 1) try req.enableReplay();
            for (x[0..plan.input_len]) |*v| v.* = rng.random().float(f32) - 0.5;
            @memset(y[0..plan.output_len], std.math.nan(f32));
            try req.run(x[0..plan.input_len], y[0..plan.output_len]);
            for (0..m) |row| {
                for (0..128) |col| {
                    var dot: f64 = 0;
                    for (0..128) |i| dot += @as(f64, x[row * 128 + i]) * params[i * 128 + col];
                    const want = @max(0, dot + params[128 * 128 + col]);
                    try std.testing.expectApproxEqAbs(want, @as(f64, y[row * 128 + col]), 1e-5 + 1e-4 * @abs(want));
                }
            }
        }
    }
}

test "dense128 excludes unsupported shapes, graph forms, precision, tuning and opt-out" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    const params: [128 * 128 + 128]f32 = @splat(1);
    const x: [65 * 128]f32 = @splat(1);
    var y: [65 * 128]f32 = undefined;
    for ([_]Case{
        .{ .m = 65 },                           .{ .k = 127 },                     .{ .n = 127 },                      .{ .alpha = 0.5 },
        .{ .variant = .no_bias },               .{ .variant = .no_relu },          .{ .variant = .residual },          .{ .variant = .passthrough },
        .{ .options = .{ .dense128 = false } }, .{ .options = .{ .tune = true } }, .{ .options = .{ .fuse = false } }, .{ .options = .{ .precision = .fp16 } },
    }) |s| {
        const plan = try s.plan();
        var gpu = try cuda.prepare(&api, plan, params[0..plan.param_len], s.options, &d);
        defer gpu.deinit();
        try expect(gpu.products[0].dense128_fn == null);
        var req = try gpu.request(&d);
        defer req.deinit();
        @memset(y[0..plan.output_len], std.math.nan(f32));
        try req.run(x[0..plan.input_len], y[0..plan.output_len]);
        var want: f32 = @as(f32, @floatFromInt(s.k)) * s.alpha;
        if (s.variant != .no_bias) want += 1;
        if (s.variant == .residual) want += 1;
        for (y[0 .. s.m * s.n]) |v| try expect(v == want);
        if (s.variant == .passthrough) try std.testing.expectEqualSlices(f32, x[0..plan.input_len], y[s.m * s.n .. plan.output_len]);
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
