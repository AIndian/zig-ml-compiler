//! One upload, a warmup, then three resident runs and a single readback.
//! The repeatable sequence makes host/device transfers easy to audit in Nsight.
const std = @import("std");
const ml = @import("ml");
const cuda = ml.cuda;
const Model = ml.compile(.{ .rows = 2, .cols = 2 }, &.{
    .{ .matmul = .{ .rows = 2, .cols = 3 } },
    .{ .bias = 3 },
    .relu,
    .{ .matmul = .{ .rows = 3, .cols = 1 } },
    .{ .bias = 1 },
});

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const replay = args.len == 2 and std.mem.eql(u8, args[1], "--profile-replay");
    const profile = replay or (args.len == 2 and std.mem.eql(u8, args[1], "--profile"));
    const bench = args.len == 3 and std.mem.eql(u8, args[1], "--bench");
    if (args.len != 1 and !profile and !bench) return error.ExpectedProfileFlag;
    var api = try cuda.Api.open();
    defer api.close();
    const x = [_]f32{ 1, 2, -2, 1 };
    const params = [_]f32{ 1, -1, 1, 0, 1, 2, 1, 0, -1, 2, -1, 1, 0.5 };
    var d: cuda.Diagnostic = .{};
    errdefer std.debug.print("CUDA failure {any}\n", .{d});
    if (profile) {
        const info = try cuda.probe(&api, &d);
        try d.runtime(api.cudaSetDevice(info.device));
        try d.driver(api.cuProfilerStart());
    }
    var model = try cuda.prepare(&api, Model.plan, &params, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    var y: [2]f32 = undefined;
    try req.upload(&x);
    if (bench) return compare(&req, init.io, try std.fmt.parseInt(usize, args[2], 10));
    if (replay) try req.capture();
    for (0..4) |_| {
        try req.begin();
        if (replay) try req.enqueueReplay() else try req.enqueue();
        try req.finish();
    }
    try req.download(&y);
    if (profile) try d.driver(api.cuProfilerStop());
    if (!std.mem.eql(f32, &y, &.{ 7.5, -2.5 })) return error.WrongPrediction;
    var buf: [512]u8 = undefined;
    var stdout: std.Io.File.Writer = .init(.stdout(), init.io, &buf);
    try stdout.interface.print("CUDA device {d} (SM {d}.{d}), cuBLASLt {d}, {d} fused products, {d} workspace bytes\nPredictions: [{d}, {d}]\n", .{ model.info.device, model.info.major, model.info.minor, model.info.cublas_lt, model.fused_count, model.workspace_bytes, y[0], y[1] });
    try stdout.interface.flush();
}

// Compare the original two-product sequence and graph launch on one stream.
fn compare(req: anytype, io: std.Io, round: usize) !void {
    const clock = std.Io.Clock.awake;
    const start = clock.now(io);
    try req.capture();
    const setup_ns: u64 = @intCast(start.durationTo(clock.now(io)).toNanoseconds());
    var stream: [2][1000]u64 = undefined;
    var wall: [2][1000]u64 = undefined;
    var output: [2]f32 = undefined;
    for (0..2) |i| {
        const replay = (i + round) % 2;
        for (0..1020) |j| {
            if (j == 20) try @import("bench_reference.zig").poison(req, &output);
            const before = clock.now(io);
            try req.begin();
            if (replay == 1) try req.enqueueReplay() else try req.enqueue();
            try req.finish();
            const ns = before.durationTo(clock.now(io)).toNanoseconds();
            if (j >= 20) {
                wall[replay][j - 20] = @intCast(ns);
                stream[replay][j - 20] = try req.elapsedNs();
            }
        }
        try req.download(&output);
        if (!std.mem.eql(f32, &output, &.{ 7.5, -2.5 })) return error.WrongPrediction;
    }
    var buf: [4096]u8 = undefined;
    var out: std.Io.File.Writer = .init(.stdout(), io, &buf);
    try std.json.Stringify.value(.{ .round = round, .capture_ns = setup_ns, .warmups = 20, .replay_first = round % 2 == 1, .ordinary_ns = &wall[0], .replay_ns = &wall[1], .ordinary_events_ns = &stream[0], .replay_events_ns = &stream[1], .output = output }, .{}, &out.interface);
    try out.interface.writeByte('\n');
    try out.interface.flush();
}
