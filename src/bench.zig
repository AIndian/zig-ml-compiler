const std = @import("std");
const ml = @import("ml");

const Model = ml.compile(.{ .rows = 16, .cols = 128 }, &.{
    .{ .matmul = .{ .rows = 128, .cols = 128 } },
    .{ .bias = 128 },
    .relu,
});

pub fn main(init: std.process.Init) void {
    var input: [Model.input_len]f32 = undefined;
    var params: [Model.param_len]f32 = undefined;
    var scratch: [Model.scratch_len]f32 = undefined;
    var output: [Model.output_len]f32 = undefined;

    for (&input, 0..) |*x, i| x.* = (@as(f32, @floatFromInt(i % 31)) - 15) / 16;
    for (&params, 0..) |*w, i| w.* = (@as(f32, @floatFromInt(i % 17)) - 8) / 64;

    for (0..16) |_| {
        Model.run(&input, &params, &scratch, &output);
        std.mem.doNotOptimizeAway(&output);
    }

    const iterations = 1000;
    const clock = std.Io.Clock.awake;
    const start = clock.now(init.io);
    for (0..iterations) |_| {
        // Keep the optimizer from hoisting the fixed input or discarding results.
        std.mem.doNotOptimizeAway(&input);
        Model.run(&input, &params, &scratch, &output);
        std.mem.doNotOptimizeAway(&output);
    }
    const elapsed = start.durationTo(clock.now(init.io)).toNanoseconds();

    var checksum: f64 = 0;
    for (output) |x| checksum += x;
    std.debug.print("16x128 * 128x128 + bias + ReLU, {d} runs, mean {d} ns/batch, checksum {d:.4}\n", .{
        iterations, @divTrunc(elapsed, iterations), checksum,
    });
}
