//! A fixed, fused dense layer can rearrange constant weights once. Store
//! all K rows of a column panel consecutively, in consumption order.
const std = @import("std");
const lanes = std.simd.suggestVectorLength(f32) orelse 4;
const Vec = @Vector(lanes, f32);

/// Plans requiring other steps, exported inputs or partial tiles keep the
/// ordinary CPU implementation. No padding, approximation or K reduction.
pub fn Panels(comptime Model: type) type {
    const plan = Model.plan;
    if (plan.kernel_count != 1 or plan.tensors[0].output_offset != null) return void;
    const step = plan.steps[0];
    if (step.kind != .matmul or step.lhs != 0 or plan.slots[step.result].place != .output) return void;
    const m = plan.tensors[0].shape.rows;
    const k = plan.tensors[0].shape.cols;
    const n = plan.tensors[step.result].shape.cols;
    const rows = if (lanes >= 16 and m % 8 == 0) 8 else if (m % 4 == 0) 4 else if (m == 1) 1 else return void;
    const vectors = if (rows == 1) (if (lanes >= 16) 8 else 4) else (if (rows == 4 and lanes >= 16) 4 else 2);
    const cols = vectors * lanes;
    if (n % cols != 0 or n == cols) return void;

    return struct {
        const Self = @This();
        const Params = [Model.param_len]f32;
        weights: [n / cols][k][vectors]Vec,

        pub fn create(allocator: std.mem.Allocator, params: *const Params) !*Self {
            const self = try allocator.create(Self);
            for (&self.weights, 0..) |*panel, tile| {
                for (panel, 0..) |*weights, feature| {
                    const offset = step.weights.? + feature * n + tile * cols;
                    for (weights, 0..) |*w, v| w.* = params[offset + v * lanes ..][0..lanes].*;
                }
            }
            return self;
        }

        pub fn run(self: *const Self, x: *const [m * k]f32, params: *const Params, out: *[m * n]f32) void {
            for (&self.weights, 0..) |*panel, tile| {
                for (0..m / rows) |group| {
                    var sums: [rows][vectors]Vec = @splat(@splat(@splat(0)));
                    for (panel, 0..) |*weights, feature| {
                        inline for (0..rows) |r| {
                            const a: Vec = @splat(x[(group * rows + r) * k + feature]);
                            inline for (0..vectors) |v| sums[r][v] += a * weights[v];
                        }
                    }
                    inline for (0..rows) |r| {
                        inline for (0..vectors) |v| {
                            const col = tile * cols + v * lanes;
                            var value = sums[r][v];
                            if (step.alpha != 1) value *= @as(Vec, @splat(step.alpha));
                            if (step.bias) |off| value += @as(Vec, params[off + col ..][0..lanes].*);
                            if (step.relu) value = @max(value, @as(Vec, @splat(0)));
                            out[(group * rows + r) * n + col ..][0..lanes].* = value;
                        }
                    }
                }
            }
        }
    };
}
