const std = @import("std");
const builtin = @import("builtin");
const ml = @import("ml");
const clock = std.Io.Clock.awake;
const iterations = 1000;

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 1) return measure(16, 128, 128, init.io, null);
    if (args.len != 2 or !std.mem.eql(u8, args[1], "--samples")) return error.ExpectedSamplesFlag;

    var buffer: [8192]u8 = undefined;
    var out: std.Io.File.Writer = .init(.stdout(), init.io, &buffer);
    try measure(16, 128, 128, init.io, &out.interface);
    try measure(3, 5, 7, init.io, &out.interface);
    try measure(17, 127, 131, init.io, &out.interface);
    try out.interface.flush();
}

fn measure(comptime m: usize, comptime k: usize, comptime n: usize, io: std.Io, writer: ?*std.Io.Writer) !void {
    const Model = ml.compile(.{ .rows = m, .cols = k }, &.{
        .{ .matmul = .{ .rows = k, .cols = n } },
        .{ .bias = n },
        .relu,
    });
    var input: [Model.input_len]f32 = undefined;
    var params: [Model.param_len]f32 = undefined;
    var scratch: [Model.scratch_len]f32 = undefined;
    var output: [Model.output_len]f32 = undefined;
    var samples: [iterations]i64 = undefined;

    const prep_start = clock.now(io);
    for (&input, 0..) |*x, i| x.* = (@as(f32, @floatFromInt(i % 31)) - 15) / 16;
    for (&params, 0..) |*w, i| w.* = (@as(f32, @floatFromInt(i % 17)) - 8) / 64;
    std.mem.doNotOptimizeAway(&params);
    const prepared = clock.now(io);
    Model.run(&input, &params, &scratch, &output);
    std.mem.doNotOptimizeAway(&output);
    const first = prepared.durationTo(clock.now(io)).toNanoseconds();

    for (0..20) |_| {
        std.mem.doNotOptimizeAway(&input);
        Model.run(&input, &params, &scratch, &output);
        std.mem.doNotOptimizeAway(&output);
    }
    const start = clock.now(io);
    for (&samples) |*sample| {
        const before = if (writer != null) clock.now(io) else undefined;
        std.mem.doNotOptimizeAway(&input);
        Model.run(&input, &params, &scratch, &output);
        std.mem.doNotOptimizeAway(&output);
        if (writer != null) sample.* = @intCast(before.durationTo(clock.now(io)).toNanoseconds());
    }
    const elapsed = start.durationTo(clock.now(io)).toNanoseconds();

    var checksum: f64 = 0;
    for (output) |x| checksum += x;
    if (writer) |w| {
        // A tiny call can finish between two Windows clock ticks. Preserve the
        // individual observations and also time groups to amortize the clock.
        const group_size = 128;
        var groups: [if (m == 3) 100 else 0]i64 = undefined;
        for (&groups) |*sample| {
            const before = clock.now(io);
            for (0..group_size) |_| {
                std.mem.doNotOptimizeAway(&input);
                Model.run(&input, &params, &scratch, &output);
                std.mem.doNotOptimizeAway(&output);
            }
            sample.* = @intCast(before.durationTo(clock.now(io)).toNanoseconds());
        }
        // Serialize only after timing. The collector independently verifies every output.
        try std.json.Stringify.value(.{
            .shape = [3]usize{ m, k, n },
            .zig = builtin.zig_version_string,
            .mode = @tagName(builtin.mode),
            .cpu = builtin.cpu.model.name,
            .os = @tagName(builtin.os.tag),
            .lanes = std.simd.suggestVectorLength(f32) orelse 4,
            .threads = 1,
            .precision = "f32",
            .placement = "host",
            .seed = @as(u32, 0), // deterministic modular sequences, starting at index zero
            .warmups = 20,
            .buffer_bytes = (Model.input_len + Model.param_len + Model.scratch_len + Model.output_len) * @sizeOf(f32),
            .preparation_ns = prep_start.durationTo(prepared).toNanoseconds(),
            .first_ns = first,
            .samples_ns = &samples,
            .group_size = group_size,
            .groups_ns = &groups,
            .checksum = checksum,
            .output = &output,
        }, .{}, w);
        try w.writeByte('\n');
    } else {
        std.debug.print("16x128 * 128x128 + bias + ReLU, {d} runs, mean {d} ns/batch, checksum {d:.4}\n", .{
            iterations, @divTrunc(elapsed, iterations), checksum,
        });
    }
}
