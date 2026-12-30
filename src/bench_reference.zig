const std = @import("std");

/// A missing launch must not inherit a correct answer from a warmup or
/// another mode. Run before taking the first timestamp, never inside it.
pub fn poison(req: anytype, output: []f32) !void {
    @memset(output, std.math.nan(f32));
    if (req.mapped_output) |mapped| @memset(mapped.values, std.math.nan(f32));
    if (req.staged_graph) |staged| @memset(staged.output, std.math.nan(f32));
    try req.diagnostic.runtime(req.api.cudaMemcpyAsync(req.output, output.ptr, output.len * 4, 1, req.stream));
    try req.diagnostic.runtime(req.api.cudaStreamSynchronize(req.stream));
}

// Input rows repeat after 31 rows and weights and biases after 17 columns.
// Compute one whole period in integer units of 1/1024, then check every cell.
const Period = [31][17]f32;
pub fn reference(k: usize, n: usize) Period {
    var expected: Period = undefined;
    for (&expected, 0..) |*row, r| {
        for (row, 0..) |*value, c| {
            var sum = (@as(i32, @intCast((k * n + c) % 17)) - 8) * 16;
            for (0..k) |p| {
                const x = @as(i32, @intCast((r * k + p) % 31)) - 15;
                const weight = @as(i32, @intCast((p * n + c) % 17)) - 8;
                sum += x * weight;
            }
            value.* = @as(f32, @floatFromInt(@max(sum, 0))) / 1024;
        }
    }
    return expected;
}

pub fn verify(output: []const f32, n: usize, expected: *const Period) !f64 {
    var checksum: f64 = 0;
    for (output, 0..) |value, i| {
        const target = expected[(i / n) % 31][(i % n) % 17];
        if (value != target) {
            std.debug.print("Output {d}: got {d}, expected {d}\n", .{ i, value, target });
            return error.OutputMismatch;
        }
        checksum += value;
    }
    return checksum;
}
