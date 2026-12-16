const std = @import("std");
const ml = @import("ml");

const Model = ml.compile(.{ .rows = 2, .cols = 2 }, &.{
    .{ .matmul = .{ .rows = 2, .cols = 3 } },
    .{ .bias = 3 },
    .relu,
    .{ .matmul = .{ .rows = 3, .cols = 1 } },
    .{ .bias = 1 },
});

pub fn main(init: std.process.Init) !void {
    const input = [_]f32{ 1, 2, -2, 1 };
    const params = [_]f32{
        1, -1, 1, 0, 1, 2, // first weights (2 x 3)
        1, 0, -1, // first bias
        2, -1, 1, // second weights (3 x 1)
        0.5, // second bias
    };
    var scratch: [Model.scratch_len]f32 = undefined;
    var output: [Model.output_len]f32 = undefined;
    Model.run(&input, &params, &scratch, &output);

    var buffer: [256]u8 = undefined;
    var stdout: std.Io.File.Writer = .init(.stdout(), init.io, &buffer);
    try stdout.interface.print(
        "5 operations -> {d} CPU kernels, {d} scratch bytes\nPredictions: [{d}, {d}]\n",
        .{ Model.kernel_count, @sizeOf(@TypeOf(scratch)), output[0], output[1] },
    );
    try stdout.interface.flush();
}
