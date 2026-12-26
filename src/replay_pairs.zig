//! Diagnostic only. Alternate which path runs first so both see the same
//! weights, host buffers and nearby load. Never substitute for qualification.
const std = @import("std");
const cuda = @import("ml").cuda;
const qualification = @import("qualify.zig");
const ref = @import("bench_reference.zig");
const clock = std.Io.Clock.awake;
const alloc = std.heap.page_allocator;
const Mode = enum { host, resident, queued };
const pairs = 20;
const warmups = 20;
const calls = 1000;

fn measure(comptime s: qualification.Case, comptime mode: Mode, dense128: bool, api: *const cuda.Api, io: std.Io, out: *std.Io.Writer) !void {
    const Model = s.model();
    const input = try alloc.create([Model.input_len]f32);
    defer alloc.destroy(input);
    const params = try alloc.create([Model.param_len]f32);
    defer alloc.destroy(params);
    const expected = try alloc.create([Model.output_len]f32);
    defer alloc.destroy(expected);
    const output = try alloc.create([Model.output_len]f32);
    defer alloc.destroy(output);
    qualification.fixture(s, input, params, expected);

    var d: cuda.Diagnostic = .{};
    errdefer std.debug.print("{any} {any}\n", .{ s, d });
    // The dispatch comparison shares a model. The kernel comparison uses
    // separate layouts for the same weights and captures both requests.
    var gpu = try cuda.prepare(api, Model.plan, params, if (dense128) .{ .dense128 = false } else .{}, &d);
    defer gpu.deinit();
    var alternate = if (dense128) try cuda.prepare(api, Model.plan, params, .{ .dense128 = true }, &d) else null;
    defer if (alternate) |*model| model.deinit();
    const second = if (alternate) |*model| model else &gpu;
    if (dense128 and (gpu.products[0].dense128_fn != null or second.products[0].dense128_fn == null))
        return error.ExpectedDense128Comparison;
    var baseline = try gpu.request(&d);
    defer baseline.deinit();
    var candidate = try second.request(&d);
    defer candidate.deinit();
    try baseline.upload(input);
    try candidate.upload(input);
    if (dense128) try baseline.enableReplay();
    try candidate.enableReplay();

    const group = if (mode == .queued) 50 else 1;
    var wall: [calls / group]u64 = undefined;
    var events: [wall.len]u64 = undefined;
    for (0..pairs) |pair| {
        for (0..2) |position| {
            const req = if ((position + pair) % 2 == 1) &candidate else &baseline;
            for (0..warmups + wall.len) |i| {
                if (i == warmups) try ref.poison(req, output);
                const submissions: usize = if (i < warmups) 1 else group;
                const start = clock.now(io);
                try req.begin();
                if (mode == .host) {
                    try req.enqueueHost(input, output);
                } else {
                    for (0..submissions) |_| try req.enqueue();
                }
                try req.finish();
                const elapsed = start.durationTo(clock.now(io));
                if (i < warmups) continue;
                wall[i - warmups] = @intCast(elapsed.toNanoseconds());
                events[i - warmups] = try req.elapsedNs();
            }
            if (mode != .host) try req.download(output);
            if (!std.mem.eql(f32, output, expected)) return error.OutputMismatch;
            try std.json.Stringify.value(.{
                .case = s,
                .mode = mode,
                .gpu = req.model.info,
                .pair = pair,
                .position = position,
                .comparison = if (dense128) @as([]const u8, "dense128") else "replay",
                .dense128 = req.model.products[0].dense128_fn != null,
                .replay = req.replay_enabled,
                .warmups = warmups,
                .calls_per_sample = group,
                .wall_ns = &wall,
                .event_ns = &events,
                .checked = output.len,
            }, .{}, out);
            try out.writeByte('\n');
        }
        try out.flush();
    }
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const dense128 = args.len == 2 and std.mem.eql(u8, args[1], "--dense128");
    if (args.len != 1 and !dense128) return error.InvalidMode;
    var api = try cuda.Api.open();
    defer api.close();
    var buf: [8192]u8 = undefined;
    var out = std.Io.File.Writer.init(.stdout(), init.io, &buf);
    const residual: qualification.Case = .{ .kind = .residual, .m = 16, .k = 128, .n = 128 };
    inline for (.{ 1, 16 }) |batch| {
        try measure(.{ .kind = .sweep, .m = batch, .k = 128, .n = 128 }, .queued, dense128, &api, init.io, &out.interface);
    }
    try measure(.{ .kind = .sweep, .m = 64, .k = 128, .n = 128 }, .host, dense128, &api, init.io, &out.interface);
    if (dense128) return;
    try measure(.{ .kind = .sweep, .m = 64, .k = 2048, .n = 2048 }, .resident, false, &api, init.io, &out.interface);
    try measure(residual, .host, false, &api, init.io, &out.interface);
    try measure(residual, .resident, false, &api, init.io, &out.interface);
}
