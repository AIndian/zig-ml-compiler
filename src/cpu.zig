const std = @import("std");
const lanes = std.simd.suggestVectorLength(f32) orelse 4;
const Vec = @Vector(lanes, f32);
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

/// Keep independent accumulators across output columns, never across K.
/// Reuse every vector of weights for all rows in the tile.
inline fn productTile(
    comptime rows: usize,
    comptime vectors: usize,
    first: usize,
    panel: usize,
    k: usize,
    n: usize,
    a: []const f32,
    b: []const f32,
    alpha: f32,
    bias: ?[]const f32,
    with_relu: bool,
    out: []f32,
) void {
    var sums: [rows][vectors]Vec = @splat(@splat(@splat(0)));
    if (vectors == 2) {
        // Keep the original two-vector inner loop for full row tiles.
        for (0..k) |p| {
            const base = p * n + panel;
            const lo: Vec = b[base..][0..lanes].*;
            const hi: Vec = b[base + lanes ..][0..lanes].*;
            inline for (0..rows) |r| {
                const x: Vec = @splat(a[(first + r) * k + p]);
                sums[r][0] += x * lo;
                sums[r][1] += x * hi;
            }
        }
    } else {
        for (0..k) |p| {
            var weights: [vectors]Vec = undefined;
            inline for (0..vectors) |v| {
                weights[v] = b[p * n + panel + v * lanes ..][0..lanes].*;
            }
            inline for (0..rows) |r| {
                const x: Vec = @splat(a[(first + r) * k + p]);
                inline for (0..vectors) |v| {
                    sums[r][v] += x * weights[v];
                }
            }
        }
    }
    inline for (0..rows) |r| {
        inline for (0..vectors) |v| {
            const col = panel + v * lanes;
            var sum = sums[r][v];
            if (alpha != 1) sum *= @as(Vec, @splat(alpha));
            if (bias) |z| sum += @as(Vec, z[col..][0..lanes].*);
            if (with_relu) sum = @max(sum, @as(Vec, @splat(0)));
            out[(first + r) * n + col ..][0..lanes].* = sum;
        }
    }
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
    const blocked_rows = m - m % tile_rows;
    const blocked_cols = n - n % tile_cols;

    // Keep a panel of B hot across row tiles. Each weight load contributes
    // to several predictions, but each dot still accumulates in K order.
    var panel: usize = 0;
    while (panel < blocked_cols and blocked_rows != 0) : (panel += tile_cols) {
        var first: usize = 0;
        while (first < blocked_rows) : (first += tile_rows) {
            productTile(tile_rows, 2, first, panel, k, n, a, b, alpha, bias, with_relu, out);
        }
    }

    // Short batches have fewer rows to reuse weights across. Cover more
    // columns in each pass so multiple independent sums can make progress.
    const single_vectors = if (lanes >= 16) 8 else 4;
    const group_cols = n - n % (4 * lanes);
    const single_cols = n - n % (single_vectors * lanes);
    var next = blocked_rows;
    inline for (.{ 4, 2, 1 }) |rows| {
        if (rows < tile_rows and m - next >= rows) {
            const vectors = if (rows == 1) single_vectors else 4;
            const end = if (rows == 1) single_cols else group_cols;
            var col: usize = 0;
            while (col < end) : (col += vectors * lanes) {
                productTile(rows, vectors, next, col, k, n, a, b, alpha, bias, with_relu, out);
            }
            next += rows;
        }
    }

    // Finish the remaining vectors and scalar columns for each tile width.
    const full_cols = n - n % lanes;
    const first_tail_row = if (blocked_cols == n) blocked_rows else 0;
    for (first_tail_row..m) |row| {
        const lhs = a[row * k ..][0..k];
        const dst = out[row * n ..][0..n];
        // Each lane computes a separate dot product, so B loads are contiguous.
        var col: usize = if (row < blocked_rows)
            blocked_cols
        else if (m % 2 == 1 and row + 1 == m)
            single_cols
        else
            group_cols;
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

test "short batches and leftover row groups match scalar dots at panel boundaries" {
    const max_rows = tile_rows + 7;
    const max_cols = 13 * lanes + 3;
    const k = 11;
    var a: [max_rows * k]f32 = undefined;
    var b: [k * max_cols]f32 = undefined;
    var bias: [max_cols]f32 = undefined;
    var out: [max_rows * max_cols + 2]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x5a07);
    for ([_][]f32{ &a, &b, &bias }) |buffer| {
        for (buffer) |*x| x.* = @as(f32, @floatFromInt(rng.random().int(i8))) / 64;
    }
    for (1..max_rows + 1) |m| {
        for ([_]usize{ 4 * lanes - 1, 4 * lanes, 4 * lanes + 1, 8 * lanes - 1, 8 * lanes, 8 * lanes + 1, max_cols }) |n| {
            @memset(&out, std.math.nan(f32));
            const dst = out[1..][0 .. m * n];
            const activate = n % 2 == 1;
            multiply(m, k, n, a[0 .. m * k], b[0 .. k * n], -0.5, bias[0..n], activate, dst);
            try std.testing.expect(std.math.isNan(out[0]) and std.math.isNan(out[m * n + 1]));
            for (dst, 0..) |value, i| {
                var sum: f32 = 0;
                for (0..k) |p| sum += a[(i / n) * k + p] * b[p * n + i % n];
                sum = sum * -0.5 + bias[i % n];
                try std.testing.expectEqual(if (activate) @max(sum, 0) else sum, value);
            }
        }
    }
}

test "static short tiles preserve dot order through cancellation and reuse their output" {
    // The middle 1 rounds away before cancellation. Splitting K across
    // accumulators and summing the partial results can produce 2 instead.
    const m = 7;
    const n = 9 * lanes + 1;
    var a: [m * 4]f32 = undefined;
    for (0..m) |row| @memcpy(a[row * 4 ..][0..4], &[_]f32{ 16777216, 1, -16777216, 1 });
    const b: [4 * n]f32 = @splat(1);
    var hidden: [m * n]f32 = undefined;
    matmul(m, 4, n, false, false, &a, &b, {}, &hidden);
    for (hidden) |value| try std.testing.expectEqual(1, value);

    const weights: [n * n]f32 = @splat(-1);
    const bias: [n]f32 = @splat(@as(f32, @floatFromInt(n)) + 2);
    var out: [m * n]f32 = undefined;
    matmul(m, n, n, true, true, &hidden, &weights, &bias, &out);
    for (out) |value| try std.testing.expectEqual(2, value);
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
