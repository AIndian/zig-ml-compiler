//! Diagnostic only. Calibrate both Auto runners on a separate input, then
//! time the cached CPU paths on the same workload in alternating order.
const std = @import("std");
const cuda = @import("ml").cuda;
const qualification = @import("qualify.zig");
const alloc = std.heap.page_allocator;
const clock = std.Io.Clock.awake;
const warmups = 20;

fn measure(comptime s: qualification.Case, api: *const cuda.Api, io: std.Io, out: *std.Io.Writer) !void {
    const Model = s.model();
    const Auto = cuda.Auto(Model);
    const params = try alloc.create([Model.param_len]f32);
    defer alloc.destroy(params);
    var input: [Model.input_len]f32 = undefined;
    var sample: [Model.input_len]f32 = undefined;
    var output: [Model.output_len]f32 = undefined;
    var expected: [Model.output_len]f32 = undefined;
    var scratch: [Model.scratch_len]f32 = undefined;
    qualification.fixture(s, &input, params, &expected);
    for (&sample, 0..) |*x, i| x.* = (@as(f32, @floatFromInt((i + 7) % 31)) - 15) / 16;

    var runners: [2]Auto = .{ .{}, .{} };
    defer for (&runners) |*runner| runner.deinit();
    for (&runners, 0..) |*runner, side| {
        var cache: Auto.Cache = .{};
        const options: cuda.AutoOptions = .{ .compact_weights = side == 1 };
        try runner.init(io, api, params, &sample, &cache, options);
        if (runner.decision.reason != .measured or runner.decision.cache_hit) return error.CalibrationFailed;
        runner.deinit();
        try runner.init(io, api, params, null, &cache, options);
        const d = runner.decision;
        const bytes: usize = if (side == 1) s.k * s.n * @sizeOf(f16) else s.k * s.n * @sizeOf(f32);
        if (!d.cache_hit or d.reason != .measured or d.device != .cpu or runner.request != null or
            d.cpu_compact != options.compact_weights or d.cpu_packed_bytes != bytes or
            (runner.compact != null) != d.cpu_compact or (runner.panels != null) == d.cpu_compact)
            return error.WrongCpuPath;
    }

    var wall: [1000]u64 = undefined;
    for (0..20) |pair| {
        for (0..2) |position| {
            const runner = &runners[(pair + position) % 2];
            for (0..warmups + wall.len) |i| {
                if (i == warmups) @memset(&output, std.math.nan(f32));
                const start = clock.now(io);
                std.mem.doNotOptimizeAway(&input);
                try runner.run(&input, &scratch, &output);
                std.mem.doNotOptimizeAway(&output);
                const elapsed = start.durationTo(clock.now(io));
                if (i >= warmups) wall[i - warmups] = @intCast(elapsed.toNanoseconds());
            }
            if (!std.mem.eql(f32, &output, &expected)) return error.OutputMismatch;
            try std.json.Stringify.value(.{
                .case = s,
                .optimize = @tagName(@import("builtin").mode),
                .precision = "fp32",
                .pair = pair,
                .position = position,
                .decision = runner.decision,
                .warmups = warmups,
                .wall_ns = &wall,
                .checked = output.len,
            }, .{}, out);
            try out.writeByte('\n');
        }
        try out.flush();
    }
}

pub fn main(init: std.process.Init) !void {
    var api = try cuda.Api.open();
    defer api.close();
    var buf: [8192]u8 = undefined;
    var out = std.Io.File.Writer.init(.stdout(), init.io, &buf);
    try measure(.{ .kind = .sweep, .m = 1, .k = 512, .n = 512 }, &api, init.io, &out.interface);
    try measure(.{ .kind = .sweep, .m = 64, .k = 128, .n = 128 }, &api, init.io, &out.interface);
}
