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
