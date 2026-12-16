//! Independent oracle. Do not reuse the compiler's offsets, planner, or CPU routine.
const std = @import("std");
const ml = @import("ml");
const expect = std.testing.expect;

fn interpret(input: []const f32, params: []const f32, ops: []const ml.Op, rows: usize, buffers: [2][]f64) []const f64 {
    var active: usize = 0;
    var width = input.len / rows;
    var remaining = params;
    for (input, 0..) |v, i| buffers[0][i] = v;
    for (ops) |op| switch (op) {
        .matmul => |shape| {
            std.debug.assert(shape.rows == width);
            const next = 1 - active;
            for (0..rows) |r| {
                for (0..shape.cols) |c| {
                    var sum: f64 = 0;
                    for (0..width) |p| {
                        sum += buffers[active][r * width + p] * @as(f64, remaining[p * shape.cols + c]);
                    }
                    buffers[next][r * shape.cols + c] = sum;
                }
            }
            remaining = remaining[width * shape.cols ..];
            width = shape.cols;
            active = next;
        },
        .bias => |n| {
            std.debug.assert(n == width);
            for (buffers[active][0 .. rows * width], 0..) |*v, i| v.* += remaining[i % n];
            remaining = remaining[n..];
        },
        .relu => {
            for (buffers[active][0 .. rows * width]) |*v| v.* = @max(0, v.*);
        },
    };
    std.debug.assert(remaining.len == 0);
    return buffers[active][0 .. rows * width];
}

fn agrees(actual: f32, reference: f64) bool {
    return std.math.isFinite(actual) and std.math.isFinite(reference) and
        @abs(@as(f64, actual) - reference) <= 1e-5 + 1e-4 * @abs(reference);
}

test "3x5x7 checks 21 values with and without ReLU and detects reversed bias" {
    const x = [_]f32{
        1, 0, 0, 0, 0,
        0, 1, 0, 0, 0,
        1, 1, 1, 1, 1,
    };
    const weights = [_]f32{
        1,  2,  3,  4,  5,  6,  7,
        -7, -6, -5, -4, -3, -2, -1,
        1,  1,  1,  1,  1,  1,  1,
        2,  2,  2,  2,  2,  2,  2,
        -3, -3, -3, -3, -3, -3, -3,
    };
    const params = weights ++ [_]f32{ -3, -2, -1, 0, 1, 2, 3 };
    const reversed = weights ++ [_]f32{ 3, 2, 1, 0, -1, -2, -3 };
    const linear = [_]f32{ -2, 0, 2, 4, 6, 8, 10, -10, -8, -6, -4, -2, 0, 2, -9, -6, -3, 0, 3, 6, 9 };
    const activated = [_]f32{ 0, 0, 2, 4, 6, 8, 10, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 6, 9 };
    const ops = [_]ml.Op{ .{ .matmul = .{ .rows = 5, .cols = 7 } }, .{ .bias = 7 }, .relu };
    inline for (.{ 2, 3 }) |count| {
        const Model = ml.compile(.{ .rows = 3, .cols = 5 }, ops[0..count]);
        const expected = if (count == 2) linear else activated;
        var y: [21]f32 = undefined;
        var scratch: [0]f32 = .{};
        Model.run(&x, &params, &scratch, &y);
        try std.testing.expectEqualSlices(f32, &expected, &y);
        var a: [21]f64 = undefined;
        var b: [21]f64 = undefined;
        const ref = interpret(&x, &params, ops[0..count], 3, .{ &a, &b });
        for (ref, expected) |v, truth| try expect(v == truth);
        Model.run(&x, &reversed, &scratch, &y);
        try expect(!agrees(y[0], ref[0]));
    }
}

fn fill(values: []f32, random: std.Random) void {
    const scales = [_]f32{ 0.03125, 0.25, 1.0, 2.0 };
    for (values) |*v| v.* = (random.float(f32) * 2 - 1) * scales[random.uintLessThan(usize, scales.len)];
}

// The seed, shape and variant fully reproduce a case without serializing buffers.
fn failure(seed: u64, n: usize, variant: usize, i: usize, got: f32, want: f64) !void {
    var buf: [512]u8 = undefined;
    const line = try std.fmt.bufPrint(&buf, "seed={d} width={d} variant={d} index={d} actual={e} reference={e}\n", .{
        seed, n, variant, i, got, want,
    });
    std.debug.print("Replay with zig build test (tests/reference.zig): {s}", .{line});
    try std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = "reference-failure.txt", .data = line });
    return error.ReferenceMismatch;
}

test "1200 seeded graphs agree with unfused f64 evaluation" {
    inline for (.{ 1, 7, 17, 33 }) |n| {
        const ops = [_]ml.Op{
            .{ .matmul = .{ .rows = 5, .cols = n } }, .{ .bias = n }, .relu,
            .{ .matmul = .{ .rows = n, .cols = 3 } }, .{ .bias = 3 },
        };
        inline for (.{ 1, 3, 5 }) |variant| {
            const Model = ml.compile(.{ .rows = 3, .cols = 5 }, ops[0..variant]);
            for (0..100) |index| {
                const seed: u64 = 100000 * n + 1000 * variant + index;
                var rng = std.Random.DefaultPrng.init(seed);
                var x: [15]f32 = undefined;
                var params: [Model.param_len]f32 = undefined;
                fill(&x, rng.random());
                fill(&params, rng.random());
                if (index % 5 == 0) {
                    // Force opposite products at the start of each dot product.
                    x[1] = -x[0];
                    @memcpy(params[n .. 2 * n], params[0..n]);
                }
                var y: [Model.output_len]f32 = undefined;
                var scratch: [Model.scratch_len]f32 = undefined;
                Model.run(&x, &params, &scratch, &y);
                var a: [3 * @max(5, n)]f64 = undefined;
                var b: [a.len]f64 = undefined;
                const ref = interpret(&x, &params, ops[0..variant], 3, .{ &a, &b });
                try std.testing.expectEqual(y.len, ref.len);
                for (y, ref, 0..) |got, want, i| {
                    if (!agrees(got, want)) return failure(seed, n, variant, i, got, want);
                }
            }
        }
    }
}
