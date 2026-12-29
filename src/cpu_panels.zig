//! A fixed, fused dense layer can rearrange constant weights once. Store
//! all K rows of a column panel consecutively, in consumption order.
const std = @import("std");
const builtin = @import("builtin");
const lanes = std.simd.suggestVectorLength(f32) orelse 4;
const Vec = @Vector(lanes, f32);

// Only select compact storage on targets with the native 16-lane widening
// and fused multiply-add instructions measured by the dispatch benchmark.
pub const native_compact = builtin.cpu.arch == .x86_64 and lanes == 16 and builtin.cpu.has(.x86, .avx512f);

/// Accept signed zero or normal binary16 values, without converting them
/// first. A normal half has an unbiased exponent in [-14, 15] and at most
/// ten fractional bits. This also rejects NaNs, infinities and subnormals.
fn exactHalf(values: anytype) bool {
    const U = @Vector(lanes, u32);
    comptime std.debug.assert(values.len % lanes == 0);
    // Test eight vectors per branch on complete blocks. Odd vector counts
    // use the same test one vector at a time without reading past the array.
    const block = if (values.len % (8 * lanes) == 0) 8 else 1;
    var i: usize = 0;
    while (i < values.len) : (i += lanes * block) {
        var invalid: U = @splat(0);
        inline for (0..block) |j| {
            const bits: U = @bitCast(@as(Vec, values[i + j * lanes ..][0..lanes].*));
            const mag = bits & @as(U, @splat(0x7fffffff));
            const distance = mag -% @as(U, @splat(0x38800000)); // 2^-14
            const range = distance <= @as(U, @splat(0x477fe000 - 0x38800000)); // through 65504
            const low = mag & @as(U, @splat(0x1fff));
            invalid |= @select(u32, range, low, mag);
        }
        if (@reduce(.Or, invalid != @as(U, @splat(0)))) return false;
    }
    return true;
}

/// Plans requiring other steps, exported inputs or partial tiles keep the
/// ordinary CPU implementation. No padding, approximation or K reduction.
pub fn Panels(comptime Model: type) type {
    return Layout(Model, false);
}

pub fn CompactPanels(comptime Model: type) type {
    return Layout(Model, true);
}

fn Layout(comptime Model: type, comptime compact: bool) type {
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
    if (n % cols != 0 or (!compact and n == cols)) return void;
    if (compact and (k % lanes != 0 or k * n < 16 * 1024)) return void;
    const Stored = if (compact) @Vector(lanes, f16) else Vec;

    return struct {
        const Self = @This();
        const Params = [Model.param_len]f32;
        weights: [n / cols][k][vectors]Stored,

        pub fn canPack(params: *const Params) bool {
            return !compact or exactHalf(params[step.weights.?..][0 .. k * n]);
        }

        pub fn create(allocator: std.mem.Allocator, params: *const Params) !*Self {
            std.debug.assert(canPack(params));
            const self = try allocator.create(Self);
            for (&self.weights, 0..) |*panel, tile| {
                for (panel, 0..) |*weights, feature| {
                    const offset = step.weights.? + feature * n + tile * cols;
                    for (weights, 0..) |*w, v| {
                        const original: Vec = params[offset + v * lanes ..][0..lanes].*;
                        w.* = if (compact) @floatCast(original) else original;
                    }
                }
            }
            return self;
        }

        pub fn run(self: *const Self, x: *const [m * k]f32, params: *const Params, out: *[m * n]f32) void {
            // Two normal half operands have at most 22 product bits and
            // their product is in the normal FP32 range. The multiplication
            // is exact, so fusing the add preserves the original FP32 result.
            // Check every new input. Arbitrary f32 inputs keep both roundings.
            if (compact and exactHalf(x)) return self.multiply(x, params, out, true);
            self.multiply(x, params, out, false);
        }

        fn multiply(self: *const Self, x: *const [m * k]f32, params: *const Params, out: *[m * n]f32, comptime fuse: bool) void {
            for (&self.weights, 0..) |*panel, tile| {
                for (0..m / rows) |group| {
                    var sums: [rows][vectors]Vec = @splat(@splat(@splat(0)));
                    for (panel, 0..) |*stored, feature| {
                        var weights: [vectors]Vec = undefined;
                        inline for (0..vectors) |v| weights[v] = if (compact) @floatCast(stored[v]) else stored[v];
                        inline for (0..rows) |r| {
                            const a: Vec = @splat(x[(group * rows + r) * k + feature]);
                            inline for (0..vectors) |v| {
                                sums[r][v] = if (fuse) @mulAdd(Vec, a, weights[v], sums[r][v]) else sums[r][v] + a * weights[v];
                            }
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
