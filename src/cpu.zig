const std = @import("std");
const lanes = std.simd.suggestVectorLength(f32) orelse 4;

/// Row-major f32 matrix product. The output must be disjoint from all inputs.
/// Each result is stored once, after the optional bias and ReLU.
pub fn matmul(
    comptime m: usize,
    comptime k: usize,
    comptime n: usize,
    comptime with_bias: bool,
    comptime with_relu: bool,
    a: *const [m * k]f32,
    b: *const [k * n]f32,
    bias: if (with_bias) *const [n]f32 else void,
    out: *[m * n]f32,
) void {
    multiply(m, k, n, a, b, if (with_bias) bias else null, with_relu, out);
}

/// Shared SIMD implementation. Static callers specialize dimensions and
/// epilogue flags. Runtime callers supply the same values from a checked plan.
pub inline fn multiply(
    m: usize,
    k: usize,
    n: usize,
    a: []const f32,
    b: []const f32,
    bias: ?[]const f32,
    with_relu: bool,
    out: []f32,
) void {
    const Vec = @Vector(lanes, f32);
    const full_cols = n - n % lanes;

    for (0..m) |row| {
        const lhs = a[row * k ..][0..k];
        const dst = out[row * n ..][0..n];
        // Each lane computes a separate dot product, so B loads are contiguous.
        var col: usize = 0;
        while (col < full_cols) : (col += lanes) {
            var sum: Vec = @splat(0);
            for (lhs, 0..) |x, p| {
                const weights: Vec = b[p * n + col ..][0..lanes].*;
                sum += @as(Vec, @splat(x)) * weights;
            }
            if (bias) |v| sum += @as(Vec, v[col..][0..lanes].*);
            if (with_relu) sum = @max(sum, @as(Vec, @splat(0)));
            dst[col..][0..lanes].* = sum;
        }
        while (col < n) : (col += 1) {
            var sum: f32 = 0;
            for (lhs, 0..) |x, p| sum += x * b[p * n + col];
            if (bias) |v| sum += v[col];
            if (with_relu) sum = @max(sum, 0);
            dst[col] = sum;
        }
    }
}

test "fused matmul agrees with separate scalar passes for narrow, full and partial vectors" {
    const a = [_]f32{ 2, -1, 3, 0.5, 0, -2 };
    inline for (.{ 1, lanes, 2 * lanes + 3 }) |n| {
        var b: [3 * n]f32 = undefined;
        var bias: [n]f32 = undefined;
        for (&b, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 7)) - 3;
        for (&bias, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 5)) - 2;

        inline for (.{ false, true }) |with_bias| {
            inline for (.{ false, true }) |with_relu| {
                var expected: [2 * n]f32 = @splat(0);
                for (0..2) |row| {
                    for (0..3) |p| {
                        for (0..n) |col| expected[row * n + col] += a[row * 3 + p] * b[p * n + col];
                    }
                }
                if (with_bias) {
                    for (&expected, 0..) |*x, i| x.* += bias[i % n];
                }
                if (with_relu) {
                    for (&expected) |*x| x.* = @max(x.*, 0);
                }

                var actual: [2 * n]f32 = undefined;
                matmul(2, 3, n, with_bias, with_relu, &a, &b, if (with_bias) &bias else {}, &actual);
                try std.testing.expectEqualSlices(f32, &expected, &actual);
            }
        }
    }
}

test "bias is added after cancellation in both vector and scalar columns" {
    const n = lanes + 1;
    const a = [_]f32{ 1e20, -1e20 };
    const b: [2 * n]f32 = @splat(1);
    const bias: [n]f32 = @splat(1);
    var out: [n]f32 = undefined;
    matmul(1, 2, n, true, false, &a, &b, &bias, &out);
    try std.testing.expectEqualSlices(f32, &bias, &out);
}
