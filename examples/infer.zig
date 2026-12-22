//! Load the two-layer example from disk, then reuse its checked CPU plan.
const std = @import("std");
const ml = @import("ml");

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2) return error.ExpectedDemoModelPath;
    var model = blk: {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], allocator, .limited(ml.onnx.max_file_bytes + 1));
        defer allocator.free(bytes);
        break :blk try ml.onnx.load(allocator, bytes);
    };
    defer model.deinit();

    const input = [_]f32{ 1, 2, -2, 1 };
    const scratch = try allocator.alloc(f32, model.plan.scratch_len);
    defer allocator.free(scratch);
    const output = try allocator.alloc(f32, model.plan.output_len);
    defer allocator.free(output);
    try model.plan.run(&input, model.params, scratch, output);
    var buffer: [256]u8 = undefined;
    var out = std.Io.File.Writer.init(.stdout(), init.io, &buffer);
    try out.interface.print("Predictions: {any}\n", .{output});
    try out.interface.flush();
}
