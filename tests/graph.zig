//! Compare both execution paths to independent, unfused arithmetic.
const std = @import("std");
const ml = @import("ml");
const expectEqual = std.testing.expectEqual;

// These fixtures are in dependency order. Keep every value in its own array
// so a compiler bug in fusion, parameter offsets or scratch reuse cannot leak in.
fn interpret(comptime g: ml.Graph, x: []const f32, params: []const f32, out: []f64) void {
    const capacity = comptime blk: {
        var width = g.input.cols;
        for (g.nodes) |node| {
            if (node == .matmul) width = @max(width, node.matmul.weights.cols);
        }
        break :blk width * g.input.rows;
    };
    var values: [g.nodes.len + 1][capacity]f64 = undefined;
    var lengths: [g.nodes.len + 1]usize = undefined;
    lengths[0] = x.len;
    for (x, 0..) |v, i| values[0][i] = v;
    var rest = params;
    for (g.nodes, 1..) |node, id| {
        const dst = &values[id];
        switch (node) {
            .matmul => |mm| {
                const k = mm.weights.rows;
                const n = mm.weights.cols;
                lengths[id] = g.input.rows * n;
                @memset(dst[0..lengths[id]], 0);
                for (0..g.input.rows) |r| {
                    for (0..k) |p| {
                        const a = values[mm.src][r * k + p];
                        for (0..n) |c| dst[r * n + c] += a * rest[p * n + c];
                    }
                }
                for (dst[0..lengths[id]]) |*v| v.* *= mm.alpha;
                rest = rest[k * n ..];
            },
            .bias => |b| {
                lengths[id] = lengths[b.src];
                for (0..lengths[id]) |i| dst[i] = values[b.src][i] + rest[i % b.width];
                rest = rest[b.width..];
            },
            .relu => |src| {
                lengths[id] = lengths[src];
                for (0..lengths[id]) |i| dst[i] = @max(0, values[src][i]);
            },
            .add => |a| {
                lengths[id] = lengths[a.lhs];
                for (0..lengths[id]) |i| dst[i] = values[a.lhs][i] + values[a.rhs][i];
            },
        }
    }
    std.debug.assert(rest.len == 0);
    var offset: usize = 0;
    for (g.outputs) |id| {
        @memcpy(out[offset..][0..lengths[id]], values[id][0..lengths[id]]);
        offset += lengths[id];
    }
    std.debug.assert(offset == out.len);
}

fn check(comptime g: ml.Graph, x: []const f32, params: []const f32, hand: ?[]const f64) !void {
    const Model = ml.compileGraph(g, .{});
    var expected: [Model.output_len]f64 = undefined;
    interpret(g, x, params, &expected);
    if (hand) |truth| try std.testing.expectEqualSlices(f64, truth, &expected);
    inline for (.{ true, false }) |optimize| {
        const M = ml.compileGraph(g, .{ .optimize = optimize });
        const plan = try ml.GraphPlan(g.nodes.len).init(g, .{ .optimize = optimize });
        try expectEqual(M.scratch_len, plan.scratch_len);
        inline for (.{ true, false }) |runtime| {
            const guard: f32 = -12345;
            var storage: [M.scratch_len + 2]f32 = @splat(guard);
            const scratch = storage[1..][0..M.scratch_len];
            var y: [M.output_len]f32 = @splat(guard);
            if (runtime) {
                try plan.run(x, params, scratch, &y);
            } else {
                M.run(x[0..M.input_len], params[0..M.param_len], scratch, &y);
            }
            try expectEqual(guard, storage[0]);
            try expectEqual(guard, storage[storage.len - 1]);
            for (expected, y) |want, got| try expectEqual(want, @as(f64, got));
        }
    }
}

const residual: ml.Graph = .{
    .input = .{ .rows = 2, .cols = 2 },
    .nodes = &.{
        .{ .matmul = .{ .src = 0, .weights = .{ .rows = 2, .cols = 2 } } },
        .{ .bias = .{ .src = 1, .width = 2 } },
        .{ .relu = 2 },
        .{ .add = .{ .lhs = 3, .rhs = 0 } },
    },
    .outputs = &.{4},
};

const fork: ml.Graph = .{
    .input = residual.input,
    .nodes = &.{
        residual.nodes[0],
        residual.nodes[1],
        residual.nodes[2],
        .{ .matmul = .{ .src = 1, .weights = .{ .rows = 2, .cols = 2 } } },
        .{ .add = .{ .lhs = 3, .rhs = 4 } },
    },
    .outputs = &.{5},
};

test "residual adds the original input after ReLU" {
    // ReLU(XW + b) = [[1, 0], [0, 5]]. The negative skip value survives.
    try check(residual, &.{ 1, 2, -3, 4 }, &.{ 2, -1, -1, 1, 1, -2 }, &.{ 2, 2, -3, 9 });
}

test "second branch reads the raw product even when the first adds bias and ReLU" {
    // H = [[0, 1], [-10, 7]], so HW2 = [[3, -1], [11, -27]].
    try check(fork, &.{ 1, 2, -3, 4 }, &.{ 2, -1, -1, 1, 1, -2, 1, 2, 3, -1 }, &.{ 4, -1, 11, -22 });
}

test "300 seeded residual, fork and multi-output cases across four execution modes" {
    const wide: ml.Graph = .{
        .input = .{ .rows = 3, .cols = 5 },
        .nodes = &.{
            .{ .matmul = .{ .src = 0, .weights = .{ .rows = 5, .cols = 17 } } },
            .{ .relu = 1 },
            .{ .bias = .{ .src = 1, .width = 17 } },
            .{ .add = .{ .lhs = 2, .rhs = 3 } },
            .{ .matmul = .{ .src = 4, .weights = .{ .rows = 17, .cols = 3 } } },
        },
        .outputs = &.{ 5, 2 },
    };
    inline for (.{ residual, fork, wide }) |g| {
        const Model = ml.compileGraph(g, .{});
        for (0..100) |i| {
            const seed = g.nodes.len * 1000 + g.input.cols * 100 + i;
            errdefer std.debug.print("graph seed {d}\n", .{seed});
            var rng = std.Random.DefaultPrng.init(seed);
            var x: [Model.input_len]f32 = undefined;
            var params: [Model.param_len]f32 = undefined;
            // Small multiples of 1/8 keep every intermediate exactly representable in f32.
            for ([_][]f32{ &x, &params }) |buffer| {
                for (buffer) |*v| v.* = @as(f32, @floatFromInt(rng.random().intRangeAtMost(i8, -8, 8))) / 8;
            }
            try check(g, &x, &params, null);
        }
    }
}
