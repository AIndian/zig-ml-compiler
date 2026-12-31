//! Release measurements use the public FP32 APIs. Only the direct control
//! bypasses the graph walker, reusing the tuned descriptors and allocations.
const std = @import("std");
const ml = @import("ml");
const cuda = ml.cuda;
const ref = @import("bench_reference.zig");
const clock = std.Io.Clock.awake;
const alloc = std.heap.page_allocator;
const samples = 1000;
const warmups = 20;
const Kind = enum { tiny, sweep, large, demo, three_layer, residual };
pub const Case = struct {
    kind: Kind,
    m: usize,
    k: usize,
    n: usize,

    pub fn model(comptime s: Case) type {
        const input = ml.Shape{ .rows = s.m, .cols = s.k };
        const layer = [_]ml.Op{ .{ .matmul = .{ .rows = s.k, .cols = s.n } }, .{ .bias = s.n }, .relu };
        return switch (s.kind) {
            .demo => ml.compile(input, &.{
                .{ .matmul = .{ .rows = 2, .cols = 3 } }, .{ .bias = 3 }, .relu,
                .{ .matmul = .{ .rows = 3, .cols = 1 } }, .{ .bias = 1 },
            }),
            .three_layer => ml.compile(input, &(layer ++ layer ++ layer)),
            .residual => ml.compileGraph(.{ .input = input, .nodes = &.{
                .{ .matmul = .{ .src = 0, .weights = .{ .rows = s.k, .cols = s.n } } },
                .{ .bias = .{ .src = 1, .width = s.n } },
                .{ .relu = 2 },
                .{ .add = .{ .lhs = 3, .rhs = 0 } },
            }, .outputs = &.{4} }, .{}),
            else => ml.compile(input, &layer),
        };
    }
};
const cases = blk: {
    var list: [22]Case = undefined;
    list[0] = .{ .kind = .tiny, .m = 3, .k = 5, .n = 7 };
    list[1] = .{ .kind = .tiny, .m = 17, .k = 127, .n = 131 };
    var i = 2;
    for (.{ 128, 512, 2048 }) |width| {
        for (.{ 1, 4, 16, 64, 256 }) |batch| {
            list[i] = .{ .kind = .sweep, .m = batch, .k = width, .n = width };
            i += 1;
        }
    }
    list[17] = .{ .kind = .large, .m = 1024, .k = 1024, .n = 1024 };
    list[18] = .{ .kind = .large, .m = 4096, .k = 4096, .n = 4096 };
    list[19] = .{ .kind = .demo, .m = 2, .k = 2, .n = 1 };
    list[20] = .{ .kind = .three_layer, .m = 16, .k = 128, .n = 128 };
    list[21] = .{ .kind = .residual, .m = 16, .k = 128, .n = 128 };
    break :blk list;
};

fn elapsed(io: std.Io, start: std.Io.Timestamp) u64 {
    return @intCast(start.durationTo(clock.now(io)).toNanoseconds());
}

fn fill(input: []f32, offset: usize) void {
    for (input, 0..) |*x, i| x.* = (@as(f32, @floatFromInt((i + offset) % 31)) - 15) / 16;
}

// Generate exact answers outside the timer, independently of the compiler.
// Dense products use the integer periodic oracle. Three layers use small
// integer weights, so each intermediate is still exactly representable.
pub fn fixture(comptime s: Case, input: []f32, params: []f32, expected: []f32) void {
    if (s.kind == .demo) {
        @memcpy(input, &[_]f32{ 1, 2, -2, 1 });
        @memcpy(params, &[_]f32{ 1, -1, 1, 0, 1, 2, 1, 0, -1, 2, -1, 1, 0.5 });
        @memcpy(expected, &[_]f32{ 7.5, -2.5 });
        return;
    }
    fill(input, 0);
    if (s.kind == .three_layer) {
        for (params, 0..) |*p, i| p.* = @as(f32, @floatFromInt((i * 7 + i / 11) % 3)) - 1;
        var prev: [128]f64 = undefined;
        var next: [128]f64 = undefined;
        for (0..s.m) |r| {
            for (&prev, 0..) |*v, c| v.* = input[r * 128 + c];
            for (0..3) |layer| {
                const w = params[layer * (128 * 128 + 128) ..];
                for (&next, 0..) |*v, c| {
                    var y: f64 = w[128 * 128 + c];
                    for (prev, 0..) |x, j| y += x * w[j * 128 + c];
                    v.* = @max(y, 0);
                }
                prev = next;
            }
            for (prev, 0..) |v, c| expected[r * 128 + c] = @floatCast(v);
        }
        return;
    }
    for (params, 0..) |*p, i| p.* = (@as(f32, @floatFromInt(i % 17)) - 8) / 64;
    const every = ref.reference(s.k, s.n);
    for (expected, 0..) |*y, i| {
        y.* = every[(i / s.n) % 31][(i % s.n) % 17];
        if (s.kind == .residual) y.* += input[i];
    }
}

const Mode = enum { cpu, host, resident, queued, auto, direct };
const Result = struct {
    mode: Mode,
    calls_per_sample: usize,
    wall_ns: []const u64,
    event_ns: []const u64,
    checked: usize,
};

fn run(comptime s: Case, round: usize, smoke: bool, balanced: bool, api: *const cuda.Api, io: std.Io, out: *std.Io.Writer, open_ns: u64) !void {
    const Model = s.model();
    const input = try alloc.create([Model.input_len]f32);
    defer alloc.destroy(input);
    const params = try alloc.create([Model.param_len]f32);
    defer alloc.destroy(params);
    const scratch = try alloc.create([Model.scratch_len]f32);
    defer alloc.destroy(scratch);
    const y = try alloc.create([Model.output_len]f32);
    defer alloc.destroy(y);
    const expected = try alloc.create([Model.output_len]f32);
    defer alloc.destroy(expected);
    fixture(s, input, params, expected);
    std.mem.doNotOptimizeAway(params);

    const start_cpu = clock.now(io);
    Model.run(input, params, scratch, y);
    const first_cpu = elapsed(io, start_cpu);
    if (!std.mem.eql(f32, y, expected)) return error.CpuMismatch;
    var d: cuda.Diagnostic = .{};
    errdefer std.debug.print("Qualification failure {any} {any}\n", .{ s, d });
    const start_gpu = clock.now(io);
    // Spend the single-call tuning budget on compute-heavy latency cases.
    // The sustained 4096 product still optimizes grouped throughput.
    const adaptive_submission = (s.kind == .large or s.kind == .sweep) and s.m * s.k * s.n >= 1 << 29 and s.m * s.k * s.n < 1 << 32;
    const latency = adaptive_submission or (s.kind == .sweep and s.k >= 2048 and s.m >= 16 and s.m <= 64);
    var gpu = try cuda.prepare(api, Model.plan, params, .{
        .tune = s.kind == .large,
        .tune_latency = latency,
        .tiny = true,
        .workspace_limit = if (adaptive_submission) 10 << 20 else 8 << 20,
    }, &d);
    defer gpu.deinit();
    var pins: cuda.Registration = .{};
    defer pins.deinit() catch @panic("cannot release registered host pages");
    var req = try gpu.request(&d);
    defer req.deinit();
    const prepare_ns = elapsed(io, start_gpu);
    if (s.kind == .large and !gpu.products[0].fused) return error.RequiresFusedControl;
    @memset(y, std.math.nan(f32));
    const host_start = clock.now(io);
    try req.run(input, y);
    const first_host = elapsed(io, host_start);
    if (!std.mem.eql(f32, y, expected)) return error.HostMismatch;

    // Record capture independently. The first host request stays cold, and
    // the ordinary timed groups still include events, transfers and waits.
    const replay_start = clock.now(io);
    try req.enableReplay();
    // The first resident enqueue remains immediate. Each further group of
    // queueWidth() calls shares one submission, executing every full plan.
    try req.enableQueuedReplay();
    if (gpu.usesDense128() or gpu.usesTiny()) try req.enableTimedReplay();
    // Stable, page-aligned large buffers can be registered once. Smaller
    // requests keep the caller's pageable buffers and include both CPU copies.
    const host_bytes = 4 * (Model.input_len + Model.output_len);
    const registered = host_bytes > 4 << 20;
    const staged_host = !registered;
    if (registered) {
        try pins.init(api, &d, input, y, 128 << 20);
        try req.bindTransfers(input, y);
    } else if (staged_host) try req.enableStagedReplay(4 << 20);
    var resident: cuda.Resident(@TypeOf(req)) = .{};
    defer resident.deinit();
    // The trigger budgets come from the local single-call probe. They
    // choose a submitter, never which measurements are counted.
    const guard_ns: u64 = if (req.timed_exec != null) 26_500 else if (latency and !adaptive_submission) 37_000 else 0;
    const helper = adaptive_submission or guard_ns != 0;
    if (helper) try resident.initBurst(&req, io);
    const replay_prepare_ns = elapsed(io, replay_start);

    const Auto = cuda.Auto(Model);
    var runner: Auto = .{};
    defer runner.deinit();
    var calibration_ns: u64 = 0;
    var device_bytes = gpu.weights_bytes + req.buffer_bytes;
    if (s.kind == .sweep) {
        fill(input, 7);
        var cache: Auto.Cache = .{};
        const start = clock.now(io);
        try runner.init(io, api, params, input, &cache, .{});
        calibration_ns = elapsed(io, start);
        if (runner.decision.reason != .measured) return error.CalibrationFailed;
        runner.deinit();
        try runner.init(io, api, params, null, &cache, .{});
        if (!runner.decision.cache_hit) return error.MissingDecision;
        fill(input, 0);
        // Calibration creates a second default model and request even when
        // it decides to release them and reuse the CPU plan.
        device_bytes += device_bytes - gpu.workspace_bytes + runner.decision.workspace_bytes;
    }
    if (s.kind == .large or latency) {
        const report = gpu.products[0].tuning;
        if (report.count == 0) return error.MissingTuning;
        const peak = std.mem.max(usize, report.workspace_bytes[0..report.count]);
        device_bytes = @max(device_bytes, gpu.weights_bytes + req.buffer_bytes - gpu.workspace_bytes + peak);
    }

    const modes: []const Mode = switch (s.kind) {
        .sweep => &.{ .cpu, .host, .auto, .resident, .queued },
        // 4096 cubed is the sustained GPU test. Still run and validate
        // one full CPU product per process outside the warm measurements.
        .large => if (s.m == 4096) &.{ .host, .resident, .direct, .queued } else &.{ .cpu, .host, .resident, .direct, .queued },
        else => &.{ .cpu, .host, .resident, .queued },
    };
    const wall = try alloc.create([5][samples]u64);
    defer alloc.destroy(wall);
    const events = try alloc.create([5][samples]u64);
    defer alloc.destroy(events);
    var results: [5]Result = undefined;
    // Diagnostic only. Give each sweep mode every position twice, once
    // in each direction. Keep samples in execution order within each mode.
    const blocks: usize = if (balanced and s.kind == .sweep) 2 * modes.len else 1;
    var order: [50]Mode = undefined;
    for (0..blocks * modes.len) |step| {
        const block = step / modes.len;
        const slot = step % modes.len;
        const pos = if (block < modes.len) slot else modes.len - 1 - slot;
        const i = (pos + block) % modes.len;
        const mode = modes[(i + round) % modes.len];
        order[step] = mode;
        const gpu_time = mode != .cpu and mode != .auto;
        const group: usize = if (mode == .queued or (mode == .cpu and s.m <= 3 and s.k < 128)) 50 else 1;
        const count = (if (smoke) @as(usize, 50) else samples) / group / blocks;
        const offset = block * count;
        const warm: usize = if (smoke) 2 else warmups;
        for (0..count + warm) |j| {
            if (j == warm) {
                @memset(y, std.math.nan(f32));
                if (gpu_time) try ref.poison(&req, y);
                if (s.kind == .sweep and mode == .auto) {
                    if (runner.request) |*q| try ref.poison(q, y);
                    if (runner.staging) |buffers| @memset(&buffers.output, std.math.nan(f32));
                }
            }
            const start = clock.now(io);
            const calls = if (j < warm) 1 else group;
            const own_events = (helper and mode == .resident) or (staged_host and mode == .host);
            if (gpu_time and !own_events) try req.begin();
            for (0..calls) |_| {
                switch (mode) {
                    .cpu => {
                        std.mem.doNotOptimizeAway(input);
                        Model.run(input, params, scratch, y);
                        std.mem.doNotOptimizeAway(y);
                    },
                    .auto => {
                        if (s.kind != .sweep) unreachable;
                        std.mem.doNotOptimizeAway(input);
                        try runner.run(input, scratch, y);
                        std.mem.doNotOptimizeAway(y);
                    },
                    .host => if (staged_host) try req.runStaged(input, y) else try req.enqueueHost(input, y),
                    .resident => if (guard_ns != 0) try resident.runGuarded(guard_ns) else if (adaptive_submission) try resident.run() else try req.enqueue(),
                    .queued => try req.enqueue(),
                    .direct => {
                        if (s.kind != .large) unreachable;
                        try gpu.products[0].launch(api, &d, gpu.lt, req.stream, req.workspace, gpu.weights, req.input, req.output);
                        req.output_ready = true;
                    },
                }
            }
            if (gpu_time and !own_events) try req.finish();
            const ns = elapsed(io, start);
            if (j < warm) continue;
            wall[i][offset + j - warm] = ns;
            if (gpu_time) events[i][offset + j - warm] = try req.elapsedNs();
        }
        if (gpu_time and mode != .host) try req.download(y);
        if (!std.mem.eql(f32, y, expected)) return error.OutputMismatch;
        results[i] = .{ .mode = mode, .calls_per_sample = group, .wall_ns = wall[i][0 .. offset + count], .event_ns = if (gpu_time) events[i][0 .. offset + count] else &.{}, .checked = y.len };
    }

    try std.json.Stringify.value(.{
        .case = s,
        .gpu = gpu.info,
        .zig = @import("builtin").zig_version_string,
        .optimize = @tagName(@import("builtin").mode),
        .precision = "fp32",
        .threads = 1, // CPU inference stays single threaded.
        .submission_threads = if (helper) @as(u8, 2) else 1,
        .submission = if (helper) resident.stats else null,
        .guard_ns = guard_ns,
        .guard = if (guard_ns != 0) resident.guard else null,
        .warmups = if (smoke) @as(usize, 2) else warmups,
        .mode_order = order[0 .. blocks * modes.len],
        .open_ns = open_ns,
        .prepare_ns = prepare_ns,
        .replay_prepare_ns = replay_prepare_ns,
        .replay = req.replay_enabled,
        .queued_replay = req.queued_exec != null,
        .queued_width = req.queueWidth(),
        .captured_completion = if (req.staged_graph) |staged| staged.captured_done else false,
        .timed_replay = req.timed_exec != null,
        .registered_bytes = pins.bytes,
        .staged_bytes = if (req.staged_graph != null) host_bytes else 0,
        .dense128 = gpu.usesDense128(),
        .tiny = gpu.usesTiny(),
        .mapped_output_bytes = if (req.mapped_output) |mapped| mapped.values.len * 4 else 0,
        .residual128 = gpu.usesResidual128(),
        .first_cpu_ns = first_cpu,
        .first_host_ns = first_host,
        .explicit_device_bytes = device_bytes,
        .workspace_bytes = gpu.workspace_bytes,
        .tune_latency = latency,
        .extended_tuning = true,
        .tail_tuning = latency,
        .split_k_enabled = latency and (cuda.Options{}).split_k,
        .tuning = if (s.kind == .large or latency) gpu.products[0].tuning else null,
        .calibration_ns = calibration_ns,
        .decision = if (s.kind == .sweep) runner.decision else null,
        .results = results[0..modes.len],
    }, .{}, out);
    try out.writeByte('\n');
    try out.flush();
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2 or args.len > 3) return error.ExpectedRound;
    const round = try std.fmt.parseInt(usize, args[1], 10);
    const smoke = args.len == 3 and std.mem.eql(u8, args[2], "--smoke");
    const balanced = args.len == 3 and std.mem.eql(u8, args[2], "--balanced");
    if (args.len == 3 and !smoke and !balanced) return error.InvalidMode;
    var buf: [8192]u8 = undefined;
    var out = std.Io.File.Writer.init(.stdout(), init.io, &buf);
    const start = clock.now(init.io);
    var api = try cuda.Api.open();
    defer api.close();
    const open_ns = elapsed(init.io, start);
    for (0..cases.len) |i| {
        const index = (i + (round % cases.len) * 5) % cases.len;
        inline for (cases, 0..) |s, j| {
            if (index == j) try run(s, round % 20 + j, smoke, balanced, &api, init.io, &out.interface, open_ns);
        }
    }
}
