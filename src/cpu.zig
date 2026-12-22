const std = @import("std");
const lanes = std.simd.suggestVectorLength(f32) orelse 4;
// Two vectors per row need 16 accumulators on AVX-512. Use eight on
// narrower targets to leave room for the broadcasts and weight vectors.
const tile_rows = if (lanes >= 16) 8 else 4;
const tile_cols = 2 * lanes;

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
    multiply(m, k, n, a, b, 1, if (with_bias) bias else null, with_relu, out);
}

/// Shared SIMD implementation. Static callers specialize dimensions and
/// epilogue flags. Runtime callers supply the same values from a checked plan.
pub inline fn multiply(
    m: usize,
    k: usize,
    n: usize,
    a: []const f32,
    b: []const f32,
    alpha: f32,
    bias: ?[]const f32,
    with_relu: bool,
    out: []f32,
) void {
    const Vec = @Vector(lanes, f32);
    const blocked_rows = m - m % tile_rows;
    const blocked_cols = n - n % tile_cols;

    // Keep a panel of B hot across row tiles. Each weight load contributes
    // to several predictions, but each dot still accumulates in K order.
    var panel: usize = 0;
    while (panel < blocked_cols and blocked_rows != 0) : (panel += tile_cols) {
        var first: usize = 0;
        while (first < blocked_rows) : (first += tile_rows) {
            var sums: [tile_rows][2]Vec = @splat(@splat(@splat(0)));
            for (0..k) |p| {
                const base = p * n + panel;
                const lo: Vec = b[base..][0..lanes].*;
                const hi: Vec = b[base + lanes ..][0..lanes].*;
                inline for (0..tile_rows) |r| {
                    const x: Vec = @splat(a[(first + r) * k + p]);
                    sums[r][0] += x * lo;
                    sums[r][1] += x * hi;
                }
            }
            inline for (0..tile_rows) |r| {
                inline for (0..2) |v| {
                    const col = panel + v * lanes;
                    var sum = sums[r][v];
                    if (alpha != 1) sum *= @as(Vec, @splat(alpha));
                    if (bias) |z| sum += @as(Vec, z[col..][0..lanes].*);
                    if (with_relu) sum = @max(sum, @as(Vec, @splat(0)));
                    out[(first + r) * n + col ..][0..lanes].* = sum;
                }
            }
        }
    }

    // Finish a possible single vector and the scalar columns. Rows below
    // the last full tile (including small batches) use the original loop.
    const full_cols = n - n % lanes;
    const first_tail_row = if (blocked_cols == n) blocked_rows else 0;
    for (first_tail_row..m) |row| {
        const lhs = a[row * k ..][0..k];
        const dst = out[row * n ..][0..n];
        // Each lane computes a separate dot product, so B loads are contiguous.
        var col: usize = if (row < blocked_rows) blocked_cols else 0;
        while (col < full_cols) : (col += lanes) {
            var sum: Vec = @splat(0);
            for (lhs, 0..) |x, p| {
                const weights: Vec = b[p * n + col ..][0..lanes].*;
                sum += @as(Vec, @splat(x)) * weights;
            }
            if (alpha != 1) sum *= @as(Vec, @splat(alpha));
            if (bias) |v| sum += @as(Vec, v[col..][0..lanes].*);
            if (with_relu) sum = @max(sum, @as(Vec, @splat(0)));
            dst[col..][0..lanes].* = sum;
        }
        while (col < n) : (col += 1) {
            var sum: f32 = 0;
            for (lhs, 0..) |x, p| sum += x * b[p * n + col];
            if (alpha != 1) sum *= alpha;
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
    const m = tile_rows + 1;
    const n = tile_cols + lanes + 1;
    var a: [m * 2]f32 = undefined;
    for (&a, 0..) |*x, i| x.* = if (i % 2 == 0) 1e20 else -1e20;
    const b: [2 * n]f32 = @splat(1);
    const bias: [n]f32 = @splat(1);
    var out: [m * n]f32 = undefined;
    matmul(m, 2, n, true, false, &a, &b, &bias, &out);
    for (out) |value| try std.testing.expectEqual(1, value);
}

test "multiple row tiles, column panels and both tails agree with scalar products" {
    const m = 2 * tile_rows + 1;
    const k = 13;
    const n = 2 * tile_cols + lanes + 3;
    var a: [m * k]f32 = undefined;
    var b: [k * n]f32 = undefined;
    var bias: [n]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x4c5055);
    // Dyadic values keep these short dots exactly representable in f32.
    for ([_][]f32{ &a, &b, &bias }) |buffer| {
        for (buffer) |*x| x.* = @as(f32, @floatFromInt(rng.random().int(i8))) / 64;
    }
    var actual: [m * n]f32 = undefined;
    for ([_]bool{ false, true }) |with_bias| {
        for ([_]bool{ false, true }) |with_relu| {
            @memset(&actual, std.math.nan(f32));
            multiply(m, k, n, &a, &b, -0.5, if (with_bias) &bias else null, with_relu, &actual);
            for (actual, 0..) |value, i| {
                var expected: f32 = 0;
                for (0..k) |p| expected += a[(i / n) * k + p] * b[p * n + i % n];
                expected *= -0.5;
                if (with_bias) expected += bias[i % n];
                if (with_relu) expected = @max(expected, 0);
                try std.testing.expectEqual(expected, value);
            }
        }
    }
}
