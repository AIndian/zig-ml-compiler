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
    const profile = args.len == 2 and std.mem.eql(u8, args[1], "--profile");
    if (args.len != 1 and !profile) return error.ExpectedProfileFlag;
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
    for (0..4) |_| {
        try req.begin();
        try req.enqueue();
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
