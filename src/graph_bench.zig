//! Compare execution paths for Y = ReLU(XW + b) + X. Planning is outside timing.
const std = @import("std");
const ml = @import("ml");
const m = 16;
const n = 128;
const graph: ml.Graph = .{
    .input = .{ .rows = m, .cols = n },
    .nodes = &.{
        .{ .matmul = .{ .src = 0, .weights = .{ .rows = n, .cols = n } } },
        .{ .bias = .{ .src = 1, .width = n } },
        .{ .relu = 2 },
        .{ .add = .{ .lhs = 3, .rhs = 0 } },
    },
    .outputs = &.{4},
};
const Variant = enum { static_optimized, static_unoptimized, runtime_optimized };

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const order = [_]Variant{ .static_optimized, .static_unoptimized, .runtime_optimized };
    const start = if (args.len == 1) 0 else try std.fmt.parseInt(usize, args[1], 10) % order.len;
    var buffer: [8192]u8 = undefined;
    var out: std.Io.File.Writer = .init(.stdout(), init.io, &buffer);
    for (0..order.len) |i| switch (order[(start + i) % order.len]) {
        inline else => |variant| try measure(variant, init.io, &out.interface),
    };
    try out.interface.flush();
}

fn measure(comptime variant: Variant, io: std.Io, w: *std.Io.Writer) !void {
    const dynamic = variant == .runtime_optimized;
    const Model = ml.compileGraph(graph, .{ .optimize = variant != .static_unoptimized });
    var plan: ml.GraphPlan(graph.nodes.len) = undefined;
    if (dynamic) {
        // Hide both the descriptor and the prepared plan from constant propagation.
        var descriptor = graph;
        std.mem.doNotOptimizeAway(&descriptor);
        plan = try @TypeOf(plan).init(descriptor, .{});
        std.mem.doNotOptimizeAway(&plan);
        if (plan.scratch_len != Model.scratch_len) return error.ScratchSizeMismatch;
    }
    var input: [Model.input_len]f32 = undefined;
    var params: [Model.param_len]f32 = undefined;
    var scratch: [Model.scratch_len]f32 = undefined;
    var output: [Model.output_len]f32 = undefined;
    for (&input, 0..) |*x, i| x.* = (@as(f32, @floatFromInt(i % 31)) - 15) / 16;
    for (&params, 0..) |*x, i| x.* = (@as(f32, @floatFromInt(i % 17)) - 8) / 64;
    std.mem.doNotOptimizeAway(&params);

    const warmups = 20;
    const clock = std.Io.Clock.awake;
    var samples: [1000]i64 = undefined;
    for (0..warmups + samples.len) |i| {
        const before = clock.now(io);
        std.mem.doNotOptimizeAway(&input);
        if (dynamic) {
            try plan.run(&input, &params, &scratch, &output);
        } else {
            Model.run(&input, &params, &scratch, &output);
        }
        std.mem.doNotOptimizeAway(&output);
        const elapsed = before.durationTo(clock.now(io)).toNanoseconds();
        if (i >= warmups) samples[i - warmups] = @intCast(elapsed);
    }

    var checksum: f64 = 0;
    for (output, 0..) |actual, i| {
        if (actual != reference(i / n, i % n)) return error.ResidualMismatch;
        checksum += actual;
    }
    try std.json.Stringify.value(.{
        .name = @tagName(variant),
        .shape = [3]usize{ m, n, n },
        .lanes = std.simd.suggestVectorLength(f32) orelse 4,
        .kernel_count = if (dynamic) plan.kernel_count else Model.kernel_count,
        .scratch_len = Model.scratch_len,
        .warmups = warmups,
        .samples_ns = &samples,
        .checksum = checksum,
        .verified_elements = output.len,
    }, .{}, w);
    try w.writeByte('\n');
}

// The input denominator is 16 and the parameter denominator is 64.
// Evaluate the entire expression in integer units of 1/1024.
fn reference(row: usize, col: usize) f32 {
    var sum = (@as(i32, @intCast((n * n + col) % 17)) - 8) * 16;
    for (0..n) |p| {
        const x = @as(i32, @intCast((row * n + p) % 31)) - 15;
        const weight = @as(i32, @intCast((p * n + col) % 17)) - 8;
        sum += x * weight;
    }
    const skip = @as(i32, @intCast((row * n + col) % 31)) - 15;
    return @as(f32, @floatFromInt(@max(sum, 0) + 64 * skip)) / 1024;
}
