//! Diagnostic only. Alternate which path runs first so both see the same
//! weights, host buffers and nearby load. Never substitute for qualification.
const std = @import("std");
const cuda = @import("ml").cuda;
const qualification = @import("qualify.zig");
const ref = @import("bench_reference.zig");
const clock = std.Io.Clock.awake;
const alloc = std.heap.page_allocator;
const Mode = enum { host, resident, queued, direct };
const Comparison = enum { replay, dense128, residual128, latency, queue, split_k, submission, tails, width128 };
const pairs = 20;
const warmups = 20;
const calls = 1000;

fn measure(comptime s: qualification.Case, comptime modes: []const Mode, comparison: Comparison, api: *const cuda.Api, io: std.Io, out: *std.Io.Writer) !void {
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
    // The latency diagnostic keeps its original grouped or heuristic
    // baseline. The split-K comparison tunes latency on both requests and
    // allows only the candidate to consider the extra algorithm.
    // Submission compares two requests on one latency-tuned model. Tails
    // prepares independent models with the previous and new workspace caps.
    const submission = comparison == .submission;
    const tails = comparison == .tails;
    const split_k = comparison == .split_k;
    const latency = comparison == .latency or split_k or tails;
    // Small host pairs share one packed model. Only the resident pair
    // compares packed dispatch against the original cuBLASLt product.
    const wide_batch = comparison == .width128 and s.m == 256;
    const compare_kernels = comparison == .dense128 or comparison == .residual128 or wide_batch;
    var gpu = try cuda.prepare(api, Model.plan, params, .{
        .dense128 = comparison != .dense128 and !wide_batch,
        .residual128 = comparison != .residual128,
        .tune = s.kind == .large,
        .tune_latency = split_k or submission or tails,
        .split_k = submission or tails,
        .workspace_limit = 8 << 20,
    }, &d);
    defer gpu.deinit();
    var alternate = if (compare_kernels or latency) try cuda.prepare(api, Model.plan, params, .{
        .tune = s.kind == .large,
        .tune_latency = latency,
        .split_k = split_k or tails,
        .workspace_limit = if (tails) 10 << 20 else 8 << 20,
    }, &d) else null;
    defer if (alternate) |*model| model.deinit();
    const second = if (alternate) |*model| model else &gpu;
    if (compare_kernels and (gpu.usesDense128() or !second.usesDense128()))
        return error.ExpectedDense128Comparison;
    if (comparison == .residual128 and (!gpu.products[0].fused or !second.usesResidual128()))
        return error.ExpectedResidual128Comparison;
    if ((latency or submission or comparison == .width128) and (!gpu.products[0].fused or !second.products[0].fused))
        return error.RequiresFusedControl;
    if (comparison == .width128 and !second.usesDense128()) return error.ExpectedPackedKernel;
    if (comparison == .queue and (!gpu.usesDense128() or gpu.usesResidual128() != (s.kind == .residual)))
        return error.ExpectedPackedKernel;
    var baseline = try gpu.request(&d);
    defer baseline.deinit();
    var candidate = try second.request(&d);
    defer candidate.deinit();
    try baseline.upload(input);
    try candidate.upload(input);
    inline for (modes) |mode| {
        if (mode != .direct) {
            if (comparison != .replay) try baseline.enableReplay();
            try candidate.enableReplay();
            if (comparison == .width128 and mode == .host) try candidate.enableMappedOutput(2048);
            if (comparison == .queue) {
                // Only the candidate can combine submissions. Both requests
                // use the same packed model and receive 50 enqueue calls.
                try candidate.enableQueuedReplay();
                if (baseline.queued_exec != null or candidate.queued_exec == null)
                    return error.ExpectedQueuedReplay;
            }
        }
        try measureBlocks(s, mode, comparison, &baseline, &candidate, input, output, expected, io, out);
    }
}

fn measureBlocks(
    comptime s: qualification.Case,
    comptime mode: Mode,
    comparison: Comparison,
    baseline: anytype,
    candidate: @TypeOf(baseline),
    input: []const f32,
    output: []f32,
    expected: []const f32,
    io: std.Io,
    out: *std.Io.Writer,
) !void {
    const group = if (mode == .queued) 50 else 1;
    const tails = mode == .resident and comparison == .tails;
    const submission = tails or (mode == .resident and comparison == .submission);
    const Runner = cuda.Resident(@TypeOf(candidate.*));
    var original: Runner = .{};
    if (tails) try original.init(baseline, io);
    defer if (tails) original.deinit();
    var updated: Runner = .{};
    if (tails) try updated.initBurst(candidate, io) else if (submission) try updated.init(candidate, io);
    defer if (submission) updated.deinit();
    var wall: [calls / group]u64 = undefined;
    var events: [wall.len]u64 = undefined;
    for (0..pairs) |pair| {
        // Each idle condition includes both orders of the alternating pair.
        const idle_ms: u32 = if (submission and pair % 4 < 2) 10 else 0;
        for (0..2) |position| {
            const is_candidate = (position + pair) % 2 == 1;
            const use_adaptive = tails or (submission and is_candidate);
            const use_mapped = mode == .host and comparison == .width128 and is_candidate;
            const adaptive = if (is_candidate) &updated else &original;
            const req = if (is_candidate) candidate else baseline;
            const model = req.model;
            const product = &model.products[0];
            // Both sides see the same idle interval before their warmups.
            if (idle_ms != 0) try std.Io.sleep(io, .fromMilliseconds(idle_ms), .awake);
            for (0..warmups + wall.len) |i| {
                if (i == warmups) try ref.poison(req, output);
                const submissions: usize = if (i < warmups) 1 else group;
                const start = clock.now(io);
                if (use_mapped) {
                    // Include both CUDA events, the wait and the CPU copy.
                    try req.runMapped(input, output);
                } else if (use_adaptive) {
                    try adaptive.run();
                } else {
                    try req.begin();
                    if (mode == .host) {
                        try req.enqueueHost(input, output);
                    } else if (mode == .direct) {
                        if (s.kind != .large) unreachable;
                        try product.launch(req.api, req.diagnostic, model.lt, req.stream, req.workspace, model.weights, req.input, req.output);
                        req.output_ready = true;
                    } else {
                        for (0..submissions) |_| try req.enqueue();
                    }
                    try req.finish();
                }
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
                .comparison = comparison,
                .idle_ms = idle_ms,
                .mapped_output_bytes = if (req.mapped_output) |mapped| mapped.values.len * 4 else 0,
                .submission = if (use_adaptive) adaptive.stats else null,
                .tail_tuning = tails and is_candidate,
                .dense128 = req.model.usesDense128(),
                .residual128 = req.model.usesResidual128(),
                .tune = s.kind == .large,
                .tune_latency = submission or comparison == .split_k or (comparison == .latency and is_candidate),
                .split_k_enabled = submission or (comparison == .split_k and is_candidate),
                .fused = product.fused,
                .algorithm_id = product.algorithm_id,
                .workspace_bytes = model.workspace_bytes,
                .tuning = if (product.tuning.count != 0) product.tuning else null,
                .replay = req.replay_enabled,
                .queued_replay = req.queued_exec != null,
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
    const comparison: Comparison = if (args.len == 1)
        .replay
    else if (args.len == 2 and std.mem.eql(u8, args[1], "--dense128"))
        .dense128
    else if (args.len == 2 and std.mem.eql(u8, args[1], "--residual128"))
        .residual128
    else if (args.len == 2 and std.mem.eql(u8, args[1], "--latency"))
        .latency
    else if (args.len == 2 and std.mem.eql(u8, args[1], "--queue"))
        .queue
    else if (args.len == 2 and std.mem.eql(u8, args[1], "--split-k"))
        .split_k
    else if (args.len == 2 and std.mem.eql(u8, args[1], "--submission"))
        .submission
    else if (args.len == 2 and std.mem.eql(u8, args[1], "--tails"))
        .tails
    else if (args.len == 2 and std.mem.eql(u8, args[1], "--width128"))
        .width128
    else
        return error.InvalidMode;
    var api = try cuda.Api.open();
    defer api.close();
    var buf: [8192]u8 = undefined;
    var out = std.Io.File.Writer.init(.stdout(), init.io, &buf);
    if (comparison == .width128) {
        inline for (.{ 1, 4 }) |batch| {
            try measure(.{ .kind = .sweep, .m = batch, .k = 128, .n = 128 }, &.{.host}, comparison, &api, init.io, &out.interface);
        }
        try measure(.{ .kind = .sweep, .m = 256, .k = 128, .n = 128 }, &.{.resident}, comparison, &api, init.io, &out.interface);
        return;
    }
    if (comparison == .latency or comparison == .split_k or comparison == .submission or comparison == .tails) {
        if (comparison == .latency)
            try measure(.{ .kind = .large, .m = 1024, .k = 1024, .n = 1024 }, &.{ .direct, .resident }, comparison, &api, init.io, &out.interface);
        try measure(.{ .kind = .sweep, .m = 256, .k = 2048, .n = 2048 }, &.{.resident}, comparison, &api, init.io, &out.interface);
        return;
    }
    const residual: qualification.Case = .{ .kind = .residual, .m = 16, .k = 128, .n = 128 };
    if (comparison == .queue) {
        inline for (.{ 1, 4, 16, 64 }) |batch| {
            try measure(.{ .kind = .sweep, .m = batch, .k = 128, .n = 128 }, &.{.queued}, comparison, &api, init.io, &out.interface);
        }
        try measure(residual, &.{.queued}, comparison, &api, init.io, &out.interface);
        return;
    }
    if (comparison == .residual128) {
        inline for (.{ Mode.host, Mode.resident, Mode.queued }) |mode| {
            try measure(residual, &.{mode}, comparison, &api, init.io, &out.interface);
        }
        return;
    }
    inline for (.{ 1, 16 }) |batch| {
        try measure(.{ .kind = .sweep, .m = batch, .k = 128, .n = 128 }, &.{.queued}, comparison, &api, init.io, &out.interface);
    }
    try measure(.{ .kind = .sweep, .m = 64, .k = 128, .n = 128 }, &.{.host}, comparison, &api, init.io, &out.interface);
    if (comparison == .dense128) return;
    try measure(.{ .kind = .sweep, .m = 64, .k = 2048, .n = 2048 }, &.{.resident}, comparison, &api, init.io, &out.interface);
    try measure(residual, &.{.host}, comparison, &api, init.io, &out.interface);
    try measure(residual, &.{.resident}, comparison, &api, init.io, &out.interface);
}
