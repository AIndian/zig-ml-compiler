//! Out-of-sample test of whole-model selection and GPU optimizations.
//! All modes perform the same dense product, column bias and ReLU.
const std = @import("std");
const ml = @import("ml");
const cuda = ml.cuda;
const ref = @import("bench_reference.zig");
const builtin = @import("builtin");
const clock = std.Io.Clock.awake;
const iterations = 1000;
const warmups = 20;
const shapes = [_][3]usize{ .{ 64, 128, 128 }, .{ 512, 128, 128 }, .{ 192, 512, 512 } };
const Mode = enum { cpu, host, auto, resident, tuned, direct, replay, half, half_replay, tuned_zero, tuned_host, half_host };
const modes = std.enums.values(Mode);
const Result = struct {
    mode: Mode,
    samples_ns: []const u64,
    events_ns: []const u64,
    verified_elements: usize,
    checksum: f64,
};

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const round = if (args.len == 1) 0 else try std.fmt.parseInt(usize, args[1], 10);
    var buf: [8192]u8 = undefined;
    var out: std.Io.File.Writer = .init(.stdout(), init.io, &buf);
    var api = try cuda.Api.open();
    defer api.close();
    for (0..shapes.len) |i| {
        inline for (shapes, 0..) |shape, j| {
            if ((round + i) % shapes.len == j) try measure(shape, 5 * round + j, &api, init.io, &out.interface);
        }
    }
    try out.interface.flush();
}

fn elapsed(io: std.Io, start: std.Io.Timestamp) u64 {
    return @intCast(start.durationTo(clock.now(io)).toNanoseconds());
}

fn measure(comptime shape: [3]usize, shift: usize, api: *cuda.Api, io: std.Io, w: *std.Io.Writer) !void {
    const m, const k, const n = shape;
    const Model = ml.compile(.{ .rows = m, .cols = k }, &.{ .{ .matmul = .{ .rows = k, .cols = n } }, .{ .bias = n }, .relu });
    const alloc = std.heap.page_allocator;
    const x = try alloc.create([Model.input_len]f32);
    defer alloc.destroy(x);
    const params = try alloc.create([Model.param_len]f32);
    defer alloc.destroy(params);
    const output = try alloc.create([Model.output_len]f32);
    defer alloc.destroy(output);
    var scratch: [Model.scratch_len]f32 = undefined;
    for (params, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 17)) - 8) / 64;
    std.mem.doNotOptimizeAway(params);
    // Use a separate input to calibrate. The test batch remains unseen.
    for (x, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i + 7) % 31)) - 15) / 16;
    const Auto = cuda.Auto(Model);
    var cache: Auto.Cache = .{};
    var runner: Auto = .{};
    defer runner.deinit();
    const cal_start = clock.now(io);
    try runner.init(io, api, params, x, &cache, .{});
    const cal_ns = elapsed(io, cal_start);
    if (runner.decision.reason != .measured) return error.CalibrationFailed;
    runner.deinit();
    const hit_start = clock.now(io);
    try runner.init(io, api, params, null, &cache, .{});
    const hit_ns = elapsed(io, hit_start);
    if (!runner.decision.cache_hit) return error.MissingDecision;

    for (x, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 31)) - 15) / 16;
    const expected = ref.reference(k, n);
    var diag: [4]cuda.Diagnostic = @splat(.{});
    errdefer std.debug.print("GPU error {any}\n", .{diag});
    const defaults = clock.now(io);
    var plain = try cuda.prepare(api, Model.plan, params, .{}, &diag[0]);
    defer plain.deinit();
    const plain_ns = elapsed(io, defaults);
    const tune_start = clock.now(io);
    var tuned = try cuda.prepare(api, Model.plan, params, .{ .tune = true }, &diag[1]);
    defer tuned.deinit();
    const tune_ns = elapsed(io, tune_start);
    var half = try cuda.prepare(api, Model.plan, params, .{ .precision = .fp16 }, &diag[2]);
    defer half.deinit();
    var zero = try cuda.prepare(api, Model.plan, params, .{ .tune = true, .workspace_limit = 0 }, &diag[3]);
    defer zero.deinit();
    if (!tuned.products[0].fused) return error.DirectRequiresFusedProduct;
    var a = try plain.request(&diag[0]);
    defer a.deinit();
    var b = try tuned.request(&diag[1]);
    defer b.deinit();
    var c = try half.request(&diag[2]);
    defer c.deinit();
    var z = try zero.request(&diag[3]);
    defer z.deinit();
    for ([_]*@TypeOf(a){ &a, &b, &c, &z }) |req| try req.upload(x);
    const capture_start = clock.now(io);
    try a.capture();
    const capture_ns = elapsed(io, capture_start);
    try c.capture();

    var results: [modes.len]Result = undefined;
    const times = try alloc.create([modes.len][iterations]u64);
    defer alloc.destroy(times);
    const events = try alloc.create([modes.len][iterations]u64);
    defer alloc.destroy(events);
    for (&results, 0..) |*item, i| {
        const mode = modes[(i + shift) % modes.len];
        const req = switch (mode) {
            .tuned, .direct, .tuned_host => &b,
            .half, .half_replay, .half_host => &c,
            .tuned_zero => &z,
            else => &a,
        };
        const has_events = mode != .auto and mode != .cpu;
        const host = mode == .host or mode == .tuned_host or mode == .half_host;
        @memset(output, std.math.nan(f32));
        for (0..warmups + iterations) |j| {
            if (j == warmups) {
                @memset(output, std.math.nan(f32));
                if (has_events) try ref.poison(req, output);
                if (mode == .auto) {
                    if (runner.request) |*auto_req| try ref.poison(auto_req, output);
                }
            }
            const start = clock.now(io);
            if (mode == .cpu) {
                std.mem.doNotOptimizeAway(x);
                Model.run(x, params, &scratch, output);
                std.mem.doNotOptimizeAway(output);
            } else if (mode == .auto) {
                std.mem.doNotOptimizeAway(x);
                try runner.run(x, &scratch, output);
                std.mem.doNotOptimizeAway(output);
            } else {
                try req.begin();
                switch (mode) {
                    .direct => {
                        // Bypass the graph walker. Use exactly the tuned
                        // descriptor, epilogue, buffers, workspace and stream.
                        try tuned.products[0].launch(api, &diag[1], tuned.lt, b.stream, b.workspace, tuned.weights, b.input, b.output);
                        b.output_ready = true;
                    },
                    .replay, .half_replay => try req.enqueueReplay(),
                    .host, .tuned_host, .half_host => try req.enqueueHost(x, output),
                    else => try req.enqueue(),
                }
                try req.finish();
            }
            const wall = elapsed(io, start);
            if (j < warmups) continue;
            times[i][j - warmups] = wall;
            if (has_events) events[i][j - warmups] = try req.elapsedNs();
        }
        if (has_events and !host) try req.download(output);
        item.* = .{ .mode = mode, .samples_ns = &times[i], .events_ns = if (has_events) &events[i] else &.{}, .checksum = try ref.verify(output, n, &expected), .verified_elements = output.len };
    }
    try std.json.Stringify.value(.{
        .shape = shape,
        .warmups = warmups,
        .gpu = plain.info,
        .zig = builtin.zig_version_string,
        .mode = @tagName(builtin.mode),
        .decision = runner.decision,
        .calibration_ns = cal_ns,
        .cached_init_ns = hit_ns,
        .base_prepare_ns = plain_ns,
        .tuned_prepare_ns = tune_ns,
        .capture_ns = capture_ns,
        .default_id = plain.products[0].algorithm_id,
        .dense128 = plain.usesDense128(),
        .tuning = tuned.products[0].tuning,
        .zero_budget = zero.products[0].tuning,
        .workspace_bytes = tuned.workspace_bytes,
        .half_workspace_bytes = half.workspace_bytes,
        .half_cast_bytes = half.cast_bytes,
        .results = &results,
    }, .{}, w);
    try w.writeByte('\n');
}
