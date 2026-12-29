//! Compile-time and runtime entry points for row-major f32 tensor graphs.
const std = @import("std");
const planner = @import("plan.zig");
const backend = @import("backend.zig");
pub const ir = @import("ir.zig");
pub const onnx = @import("onnx.zig");
pub const cuda = if (@import("build_options").cuda) @import("cuda.zig") else void;

pub const Shape = ir.Shape;
pub const Op = planner.Op;
pub const Node = ir.Node;
pub const Graph = ir.Graph;
pub const GraphPlan = planner.GraphPlan;
pub const Options = planner.Options;
pub const Device = backend.Device;

/// Original dense-chain syntax, lowered through the graph planner.
pub fn compile(comptime shape: Shape, comptime ops: []const Op) type {
    @setEvalBranchQuota(10000 + 1000 * ops.len);
    const plan = planner.lower(shape, ops) catch |err|
        @compileError("invalid ML chain: " ++ @errorName(err));
    return backend.specialize(plan);
}

/// Specialize a fixed graph. Use GraphPlan(capacity).init for runtime input.
pub fn compileGraph(comptime graph: Graph, comptime options: Options) type {
    @setEvalBranchQuota(10000 + 1000 * graph.nodes.len + 100 * graph.nodes.len * graph.nodes.len);
    const plan = GraphPlan(graph.nodes.len).init(graph, options) catch |err|
        @compileError("invalid ML graph: " ++ @errorName(err));
    return backend.specialize(plan);
}

test "one fused layer needs no intermediate storage" {
    const Model = compile(.{ .rows = 2, .cols = 2 }, &.{
        .{ .matmul = .{ .rows = 2, .cols = 1 } },
        .{ .bias = 1 },
        .relu,
        .relu,
    });
    try std.testing.expectEqual(1, Model.kernel_count);
    try std.testing.expectEqual(0, Model.scratch_len);
    var output: [Model.output_len]f32 = undefined;
    var scratch: [Model.scratch_len]f32 = undefined;
    Model.run(&.{ 1, 2, 3, -1 }, &.{ 2, -2, 1 }, &scratch, &output);
    try std.testing.expectEqualSlices(f32, &.{ 0, 9 }, &output);
}

test "intermediates alternate between the two ends of scratch" {
    const Model = compile(.{ .rows = 1, .cols = 1 }, &.{
        .{ .matmul = .{ .rows = 1, .cols = 3 } },
        .{ .matmul = .{ .rows = 3, .cols = 1 } },
        .{ .bias = 1 },
        .{ .matmul = .{ .rows = 1, .cols = 2 } },
        .relu,
        .{ .matmul = .{ .rows = 2, .cols = 1 } },
    });
    try std.testing.expectEqual(4, Model.kernel_count);
    try std.testing.expectEqual(4, Model.scratch_len);
    try std.testing.expectEqual(11, Model.param_len);
    var scratch: [Model.scratch_len]f32 = undefined;
    var output: [Model.output_len]f32 = undefined;
    const params = [_]f32{ 1, 2, 3, 1, 1, 1, -1, -2, 3, 4, 5 };
    Model.run(&.{2}, &params, &scratch, &output);
    // [2, 4, 6] -> [11] -> [0, 33] -> [165]
    try std.testing.expectEqual(165, output[0]);
    Model.run(&.{0}, &params, &scratch, &output);
    try std.testing.expectEqual(8, output[0]);
}

test "scratch covers the largest live pair even when later layers widen" {
    const Model = compile(.{ .rows = 2, .cols = 1 }, &.{
        .{ .matmul = .{ .rows = 1, .cols = 1 } },
        .{ .matmul = .{ .rows = 1, .cols = 2 } },
        .{ .matmul = .{ .rows = 2, .cols = 3 } },
        .{ .bias = 3 },
        .relu,
        .{ .matmul = .{ .rows = 3, .cols = 1 } },
    });
    try std.testing.expectEqual(2 * (2 + 3), Model.scratch_len);
    const params = [_]f32{
        2, 1, -1, // first two matrices
        1, 2, -1, 2, 0, 2, // third matrix
        1, -1, 2, // bias
        1, 2, -1, // final projection
    };
    var scratch: [Model.scratch_len]f32 = undefined;
    var output: [Model.output_len]f32 = undefined;
    Model.run(&.{ 1, -2 }, &params, &scratch, &output);
    // The two rows after ReLU are [0, 3, 0] and [5, 0, 14].
    try std.testing.expectEqualSlices(f32, &.{ 6, -9 }, &output);
}

test "prepared CPU panels preserve feature order, parameter offsets and fused operations" {
    const Panels = @import("cpu_panels.zig").Panels;
    var rng = std.Random.DefaultPrng.init(0xf175);
    const k = 19;
    const n = 256;
    inline for (.{ 1, 4, 8, 12, 16 }) |m| {
        const Model = compileGraph(.{
            .input = .{ .rows = m, .cols = k },
            .nodes = &.{
                // This unused node still occupies the first parameter slot.
                .{ .bias = .{ .src = 0, .width = k } },
                .{ .matmul = .{ .src = 0, .weights = .{ .rows = k, .cols = n }, .alpha = -0.75 } },
                .{ .bias = .{ .src = 2, .width = n } },
                .{ .relu = 3 },
            },
            .outputs = if (m == 1) &.{2} else &.{4},
        }, .{});
        var inputs: [Model.input_len]f32 = undefined;
        var params: [Model.param_len]f32 = undefined;
        for (&params) |*v| v.* = rng.random().float(f32) - 0.5;
        const P = Panels(Model);
        try std.testing.expectEqual(k * n * @sizeOf(f32), @sizeOf(P));
        const p = try P.create(std.testing.allocator, &params);
        defer std.testing.allocator.destroy(p);
        var scratch: [Model.scratch_len]f32 = undefined;
        var reference: [Model.output_len]f32 = undefined;
        var actual: [Model.output_len]f32 = undefined;
        for (0..5) |_| {
            for (&inputs) |*v| v.* = rng.random().float(f32) - 0.5;
            Model.run(&inputs, &params, &scratch, &reference);
            p.run(&inputs, &params, &actual);
            try std.testing.expectEqualSlices(f32, &reference, &actual);
        }
    }
}

test "compact panels require exact normal binary16 weights or signed zeros, excluding the bias" {
    const Model = compile(.{ .rows = 4, .cols = 128 }, &.{
        .{ .matmul = .{ .rows = 128, .cols = 128 } }, .{ .bias = 128 },
    });
    const P = @import("cpu_panels.zig").CompactPanels(Model);
    var params: [Model.param_len]f32 = @splat(-0.0);
    params[0] = 0x1p-14;
    params[128 * 128 - 1] = -65504;
    params[128 * 128] = 0.1;
    try std.testing.expect(P.canPack(&params));
    for ([_]f32{ 0x1p-24, -0x1.ff8p-15, 65536, 0x1.000002p0, -0.1, std.math.inf(f32), std.math.nan(f32) }) |v| {
        params[128 * 128 - 1] = v;
        try std.testing.expect(!P.canPack(&params));
    }
}

test "compact panels check the last input lane even for incomplete vector groups" {
    const Model = compile(.{ .rows = 1, .cols = 144 }, &.{
        .{ .matmul = .{ .rows = 144, .cols = 128 } },
    });
    const P = @import("cpu_panels.zig").CompactPanels(Model);
    if (P == void) return;
    var weights: [Model.param_len]f32 = @splat(0);
    weights[0] = -1.5;
    weights[143 * 128] = 1.5;
    const panel = try P.create(std.testing.allocator, &weights);
    defer std.testing.allocator.destroy(panel);
    var inputs: [Model.input_len]f32 = @splat(1);
    inputs[143] = 0x1.000002p0;
    var actual: [Model.output_len]f32 = undefined;
    panel.run(&inputs, &weights, &actual);
    try std.testing.expectEqual(@as(f32, 0x1p-22), actual[0]);
}

test "compact panels match FP32 on both dispatch shapes and recheck inputs before fusing" {
    const allocator = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0x4512);
    inline for (.{ 1, 64 }, .{ 512, 128 }) |m, n| {
        const Model = compile(.{ .rows = m, .cols = n }, &.{
            .{ .matmul = .{ .rows = n, .cols = n } }, .{ .bias = n }, .relu,
        });
        const P = @import("cpu_panels.zig").CompactPanels(Model);
        try std.testing.expectEqual(2 * n * n, @sizeOf(P));
        const weights = try allocator.create([Model.param_len]f32);
        defer allocator.destroy(weights);
        for (weights, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 29)) - 14) / 64;
        weights[0] = -1.5;
        weights[n] = 1.5;
        weights[n * n] = 0;
        const panel = try P.create(allocator, weights);
        defer allocator.destroy(panel);
        var inputs: [Model.input_len]f32 = undefined;
        var scratch: [Model.scratch_len]f32 = undefined;
        var reference: [Model.output_len]f32 = undefined;
        var actual: [Model.output_len]f32 = undefined;
        for (0..4) |iteration| {
            for (&inputs, 0..) |*v, i| v.* = if (iteration == 2)
                rng.random().float(f32) - 0.5
            else
                (@as(f32, @floatFromInt(i % 17)) - 8) / 16;
            if (iteration == 1) {
                // The second multiply rounds up before cancellation. A fused
                // operation would give 1.5 * 2^-23 instead of 2^-22.
                @memset(inputs[m * n - n ..], 0);
                inputs[m * n - n] = 1;
                inputs[m * n - n + 1] = 0x1.000002p0;
            }
            Model.run(&inputs, weights, &scratch, &reference);
            panel.run(&inputs, weights, &actual);
            try std.testing.expectEqualSlices(f32, &reference, &actual);
            if (iteration == 1) try std.testing.expectEqual(@as(f32, 0x1p-22), actual[m * n - n]);
        }
    }
}

test "CPU panels leave partial tiles and exported inputs on the ordinary path" {
    const Panels = @import("cpu_panels.zig").Panels;
    inline for (.{ 3, 4, 8 }, .{ 256, 255, 256 }) |m, n| {
        const Model = compileGraph(.{
            .input = .{ .rows = m, .cols = 17 },
            .nodes = &.{.{ .matmul = .{ .src = 0, .weights = .{ .rows = 17, .cols = n } } }},
            .outputs = if (m == 8) &.{ 0, 1 } else &.{1},
        }, .{});
        try std.testing.expect(Panels(Model) == void);
    }
}
