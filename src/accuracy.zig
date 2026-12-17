//! Fixed validation fixture for benchmarks/accuracy.py. Stdin carries the
//! held-out examples and the trained parameters, never the expected labels.
const std = @import("std");
const builtin = @import("builtin");
const ml = @import("ml");
const cuda = ml.cuda;

const shape: ml.Shape = .{ .rows = 360, .cols = 64 };
const Linear = ml.compile(shape, &.{
    .{ .matmul = .{ .rows = 64, .cols = 10 } }, .{ .bias = 10 },
});
const Mlp = ml.compile(shape, &.{
    .{ .matmul = .{ .rows = 64, .cols = 64 } }, .{ .bias = 64 }, .relu,
    .{ .matmul = .{ .rows = 64, .cols = 10 } }, .{ .bias = 10 },
});

pub fn main(init: std.process.Init) !void {
    if (builtin.cpu.arch.endian() != .little) return error.ExpectedLittleEndian;
    var buffer: [4096]u8 = undefined;
    var in = std.Io.File.stdin().readerStreaming(init.io, &buffer);
    if (!std.mem.eql(u8, try in.interface.take(8), "DIGITS01")) return error.BadFixture;
    var x: [Linear.input_len]f32 = undefined;
    var linear: [Linear.param_len]f32 = undefined;
    var mlp: [Mlp.param_len]f32 = undefined;
    inline for (.{ &x, &linear, &mlp }) |array| {
        try in.interface.readSliceAll(std.mem.sliceAsBytes(array));
        for (array) |v| if (!std.math.isFinite(v)) return error.NonFiniteInput;
    }
    if (try in.interface.discardShort(1) != 0) return error.TrailingData;

    var api = try cuda.Api.open();
    defer api.close();
    var out = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    inline for (.{ Linear, Mlp }, .{ "logistic", "mlp" }, .{ &linear, &mlp }) |Model, name, params| {
        for ([_]cuda.Precision{ .fp32, .fp16 }) |precision| {
            var d: cuda.Diagnostic = .{};
            errdefer std.debug.print("{s} {s}: {any}\n", .{ name, @tagName(precision), d });
            var model = try cuda.prepare(&api, Model.plan, params, .{ .precision = precision }, &d);
            defer model.deinit();
            var req = try model.request(&d);
            defer req.deinit();
            var scores: [Model.output_len]f32 = undefined;
            try req.run(&x, &scores);
            for (scores) |v| if (!std.math.isFinite(v)) return error.NonFiniteScore;
            try std.json.Stringify.value(.{
                .model = name,
                .precision = model.precision,
                .gpu = model.info,
                .zig = builtin.zig_version_string,
                .logits = &scores,
            }, .{}, &out.interface);
            try out.interface.writeByte('\n');
        }
    }
    try out.interface.flush();
}
