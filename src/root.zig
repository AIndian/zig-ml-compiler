//! A compile-time frontend for chains of dense f32 layers on the CPU.
const std = @import("std");
const planner = @import("plan.zig");
const cpu = @import("cpu.zig");

pub const Shape = planner.Shape;
pub const Op = planner.Op;

/// Turn a static sequence of operations into a specialized native function.
/// Supply weights and bias values at runtime in operator order.
pub fn compile(comptime shape: Shape, comptime ops: []const Op) type {
    const plan = planner.lower(shape, ops) catch |err|
        @compileError("invalid ML graph: " ++ @errorName(err));

    return struct {
        pub const kernel_count = plan.count;
        pub const output_shape: Shape = .{ .rows = shape.rows, .cols = plan.kernels[kernel_count - 1].n };
        pub const input_len = shape.rows * shape.cols;
        pub const output_len = output_shape.rows * output_shape.cols;
        pub const param_len = plan.param_len;
        pub const scratch_len = plan.scratch_len;

        fn temp(scratch: *[scratch_len]f32, comptime index: usize, comptime len: usize) *[len]f32 {
            const offset = if (index % 2 == 0) 0 else scratch_len - len;
            return scratch[offset..][0..len];
        }

        /// Scratch and output must be disjoint from each other and all inputs.
        pub fn run(
            input: *const [input_len]f32,
            params: *const [param_len]f32,
            scratch: *[scratch_len]f32,
            output: *[output_len]f32,
        ) void {
            inline for (plan.kernels[0..kernel_count], 0..) |layer, i| {
                const m = shape.rows;
                const k = layer.k;
                const n = layer.n;
                const src = if (i == 0) input else temp(scratch, i - 1, m * k);
                const dst = if (i + 1 == kernel_count) output else temp(scratch, i, m * n);
                const weights = params[layer.param_offset..][0 .. k * n];
                const bias = if (layer.bias) params[layer.param_offset + k * n ..][0..n] else {};
                cpu.matmul(m, k, n, layer.bias, layer.relu, src, weights, bias, dst);
            }
        }
    };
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
