//! Print the same scheduled instructions the runtime executor consumes.
const std = @import("std");
const ml = @import("ml");

const shape: ml.Shape = .{ .rows = 2, .cols = 2 };
const residual: ml.Graph = .{
    .input = shape,
    .nodes = &.{
        .{ .matmul = .{ .src = 0, .weights = shape } },
        .{ .bias = .{ .src = 1, .width = 2 } },
        .{ .relu = 2 },
        .{ .add = .{ .lhs = 3, .rhs = 0 } },
    },
    .outputs = &.{4},
};
const fork: ml.Graph = .{
    .input = shape,
    .nodes = &.{
        residual.nodes[0],
        residual.nodes[1],
        residual.nodes[2],
        .{ .matmul = .{ .src = 1, .weights = shape } },
        .{ .add = .{ .lhs = 3, .rhs = 4 } },
    },
    .outputs = &.{5},
};

pub fn main(init: std.process.Init) !void {
    var buf: [2048]u8 = undefined;
    var out: std.Io.File.Writer = .init(.stdout(), init.io, &buf);
    const w = &out.interface;
    try w.writeAll("Residual  Y = ReLU(XW + b) + X\n");
    const raw = try ml.GraphPlan(5).init(residual, .{ .optimize = false });
    try raw.dump(w);
    const optimized = try ml.GraphPlan(5).init(residual, .{});
    try optimized.dump(w);
    try w.writeAll("\nFork  H = XW, Y = ReLU(H + b) + HW2\n");
    const shared = try ml.GraphPlan(5).init(fork, .{});
    try shared.dump(w);
    try w.flush();
}
