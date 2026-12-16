//! Validate the operator sequence and fuse each dense layer into one kernel.
const std = @import("std");

pub const Shape = struct {
    rows: usize,
    cols: usize,

    fn elements(self: Shape) !usize {
        if (self.rows == 0 or self.cols == 0) return error.EmptyDimension;
        return checkedLen(try std.math.mul(usize, self.rows, self.cols));
    }
};

/// Each matmul consumes a row-major weight matrix from the parameter buffer.
/// Bias consumes one value per output column. ReLU consumes no parameters.
pub const Op = union(enum) {
    matmul: Shape,
    bias: usize,
    relu,
};

const Kernel = struct {
    k: usize,
    n: usize,
    param_offset: usize,
    bias: bool = false,
    relu: bool = false,
};

fn Plan(comptime capacity: usize) type {
    return struct {
        kernels: [capacity]Kernel = undefined,
        count: usize = 0,
        param_len: usize = 0,
        scratch_len: usize = 0,
    };
}

// A buffer must be addressable in bytes as well as in f32 elements.
fn checkedLen(len: usize) !usize {
    if (len > std.math.maxInt(usize) / @sizeOf(f32)) return error.Overflow;
    return len;
}

pub fn lower(input: Shape, comptime ops: []const Op) !Plan(ops.len) {
    var plan: Plan(ops.len) = .{};
    var shape = input;
    var size = try shape.elements();
    var previous_temp: usize = 0;

    for (ops) |op| switch (op) {
        .matmul => |weights| {
            const weight_len = try weights.elements();
            if (shape.cols != weights.rows) return error.MatmulShapeMismatch;

            // Only adjacent intermediates overlap in time. Alternate between
            // the front and back of a buffer sized for the largest live pair.
            if (plan.count > 0) {
                plan.scratch_len = @max(plan.scratch_len, try checkedLen(previous_temp + size));
                previous_temp = size;
            }
            plan.kernels[plan.count] = .{
                .k = weights.rows,
                .n = weights.cols,
                .param_offset = plan.param_len,
            };
            plan.count += 1;
            plan.param_len = try checkedLen(plan.param_len + weight_len);
            shape.cols = weights.cols;
            size = try shape.elements();
        },
        .bias => |width| {
            if (plan.count == 0) return error.ExpectedMatmul;
            const last = &plan.kernels[plan.count - 1];
            if (last.bias or last.relu) return error.BiasMustFollowMatmul;
            if (width != shape.cols) return error.BiasShapeMismatch;
            last.bias = true;
            plan.param_len = try checkedLen(plan.param_len + width);
        },
        .relu => {
            if (plan.count == 0) return error.ExpectedMatmul;
            // ReLU is idempotent, so consecutive ReLUs share one flag.
            plan.kernels[plan.count - 1].relu = true;
        },
    };
    if (plan.count == 0) return error.EmptyGraph;
    return plan;
}

test "reject invalid tensor shapes and oversized buffers" {
    const expectError = std.testing.expectError;
    const input: Shape = .{ .rows = 2, .cols = 3 };
    try expectError(error.EmptyDimension, lower(.{ .rows = 0, .cols = 1 }, &.{}));
    try expectError(error.MatmulShapeMismatch, lower(input, &.{.{ .matmul = input }}));
    try expectError(error.BiasShapeMismatch, lower(input, &.{
        .{ .matmul = .{ .rows = 3, .cols = 4 } }, .{ .bias = 3 },
    }));
    try expectError(error.Overflow, lower(.{ .rows = std.math.maxInt(usize), .cols = 2 }, &.{}));
    try expectError(error.Overflow, lower(.{ .rows = 1, .cols = std.math.maxInt(usize) }, &.{}));
}

test "reject invalid operator order instead of silently moving bias" {
    const shape: Shape = .{ .rows = 2, .cols = 2 };
    const mm: Op = .{ .matmul = shape };
    try std.testing.expectError(error.EmptyGraph, lower(shape, &.{}));
    try std.testing.expectError(error.ExpectedMatmul, lower(shape, &.{.relu}));
    try std.testing.expectError(error.ExpectedMatmul, lower(shape, &.{.{ .bias = 2 }}));
    try std.testing.expectError(error.BiasMustFollowMatmul, lower(shape, &.{ mm, .relu, .{ .bias = 2 } }));
    try std.testing.expectError(error.BiasMustFollowMatmul, lower(shape, &.{ mm, .{ .bias = 2 }, .{ .bias = 2 } }));
}

test "seeded invalid inputs fail before a kernel can run" {
    const ops = [_]Op{.{ .matmul = .{ .rows = 5, .cols = 7 } }};
    var rng = std.Random.DefaultPrng.init(0x51a9);
    for (0..128) |_| {
        const rows = 1 + rng.random().uintLessThan(usize, 128);
        const width = 6 + rng.random().uintLessThan(usize, 128);
        try std.testing.expectError(error.EmptyDimension, lower(.{ .rows = 0, .cols = width }, &ops));
        try std.testing.expectError(error.EmptyDimension, lower(.{ .rows = rows, .cols = 0 }, &ops));
        try std.testing.expectError(error.MatmulShapeMismatch, lower(.{ .rows = rows, .cols = width }, &ops));
    }
}
