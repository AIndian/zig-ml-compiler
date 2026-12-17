//! One dense layer. Keep the CPU and both GPU latency measurements in the
//! same process. Queued throughput uses one synchronization per group.
const std = @import("std");
const builtin = @import("builtin");
const ml = @import("ml");
const cuda = ml.cuda;
const clock = std.Io.Clock.awake;
const warmups = 20;
const iterations = 1000;
const group_size = 50;
const shapes = [_][3]usize{
    .{ 16, 128, 128 },
    .{ 128, 128, 128 },
    .{ 1024, 128, 128 },
    .{ 256, 512, 512 },
};
const Mode = enum { cpu, resident, host_to_host, queued };
const modes = [_]Mode{ .cpu, .resident, .host_to_host, .queued };
const Result = struct {
    mode: Mode,
    calls_per_sample: usize,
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
    const start = clock.now(init.io);
    var api = try cuda.Api.open();
    defer api.close();
    const open_ns = elapsed(init.io, start);
    for (0..shapes.len) |i| {
        const index = (round % shapes.len + i) % shapes.len;
        inline for (shapes, 0..) |shape, j| {
            if (j == index) try measure(shape, round % modes.len + j, &api, open_ns, init.io, &out.interface);
        }
    }
    try out.interface.flush();
}

fn elapsed(io: std.Io, start: std.Io.Timestamp) u64 {
    return @intCast(start.durationTo(clock.now(io)).toNanoseconds());
}

fn measure(comptime shape: [3]usize, shift: usize, api: *cuda.Api, open_ns: u64, io: std.Io, w: *std.Io.Writer) !void {
    const m, const k, const n = shape;
    const Model = ml.compile(.{ .rows = m, .cols = k }, &.{
        .{ .matmul = .{ .rows = k, .cols = n } },
        .{ .bias = n },
        .relu,
    });

    // Pageable, heap-backed tensors keep the largest shapes off the stack.
    const alloc = std.heap.page_allocator;
    const input = try alloc.create([Model.input_len]f32);
    defer alloc.destroy(input);
    const params = try alloc.create([Model.param_len]f32);
    defer alloc.destroy(params);
    const output = try alloc.create([Model.output_len]f32);
    defer alloc.destroy(output);
    var scratch: [Model.scratch_len]f32 = undefined;
    for (input, 0..) |*x, i| x.* = (@as(f32, @floatFromInt(i % 31)) - 15) / 16;
    for (params, 0..) |*x, i| x.* = (@as(f32, @floatFromInt(i % 17)) - 8) / 64;
    std.mem.doNotOptimizeAway(params);
    const expected = reference(k, n);
    const cpu_start = clock.now(io);
    Model.run(input, params, &scratch, output);
    const first_cpu_ns = elapsed(io, cpu_start);
    _ = try verify(output, n, &expected);

    var diagnostic: cuda.Diagnostic = .{};
    errdefer std.debug.print("CUDA benchmark {any}: {any}\n", .{ shape, diagnostic });
    const prepare_start = clock.now(io);
    var model = try cuda.prepare(api, Model.plan, params, .{}, &diagnostic);
    defer model.deinit();
    const prepare_ns = elapsed(io, prepare_start);
    const request_start = clock.now(io);
    var req = try model.request(&diagnostic);
    defer req.deinit();
    const request_ns = elapsed(io, request_start);
    @memset(output, std.math.nan(f32));
    const gpu_start = clock.now(io);
    try req.begin();
    try req.enqueueHost(input, output);
    try req.finish();
    const first_host_ns = elapsed(io, gpu_start);
    _ = try verify(output, n, &expected);

    var wall: [modes.len][iterations]u64 = undefined;
    var events: [modes.len][iterations]u64 = undefined;
    var results: [modes.len]Result = undefined;
    for (&results, 0..) |*result, i| {
        const mode = modes[(shift + i) % modes.len];
        @memset(output, std.math.nan(f32));
        const resident = mode == .resident or mode == .queued;
        if (resident) try req.upload(input);
        const group: usize = if (mode == .queued) group_size else 1;
        const count = iterations / group;
        // Warm up with 20 calls, then measure 1,000 calls. The wall interval
        // includes event submission and completion, but excludes elapsedNs().
        for (0..warmups + count) |sample| {
            const before = clock.now(io);
            if (mode == .cpu) {
                std.mem.doNotOptimizeAway(input);
                Model.run(input, params, &scratch, output);
                std.mem.doNotOptimizeAway(output);
            } else {
                try req.begin();
                if (resident) {
                    const calls = if (sample < warmups) 1 else group;
                    for (0..calls) |_| try req.enqueue();
                } else {
                    try req.enqueueHost(input, output);
                }
                try req.finish();
            }
            const ns = elapsed(io, before);
            if (sample < warmups) continue;
            wall[i][sample - warmups] = ns;
            if (mode != .cpu) events[i][sample - warmups] = try req.elapsedNs();
        }
        if (resident) try req.download(output);
        result.* = .{
            .mode = mode,
            .calls_per_sample = group,
            .samples_ns = wall[i][0..count],
            .events_ns = if (mode == .cpu) &.{} else events[i][0..count],
            .verified_elements = output.len,
            .checksum = try verify(output, n, &expected),
        };
    }

    try std.json.Stringify.value(.{
        .shape = shape,
        .zig = builtin.zig_version_string,
        .optimize = @tagName(builtin.mode),
        .cpu = builtin.cpu.model.name,
        .os = @tagName(builtin.os.tag),
        .lanes = std.simd.suggestVectorLength(f32) orelse 4,
        .threads = 1,
        .precision = "f32",
        .seed = 0,
        .warmups = warmups,
        .host_memory = "pageable",
        .host_tensor_bytes = (input.len + output.len + params.len + scratch.len) * @sizeOf(f32),
        .gpu = model.info,
        .weights_bytes = model.weights_bytes,
        .workspace_bytes = model.workspace_bytes,
        .request_bytes = req.buffer_bytes,
        .fused_count = model.fused_count,
        .algorithm_id = model.products[0].algorithm_id,
        .open_ns = open_ns,
        .prepare_ns = prepare_ns,
        .request_ns = request_ns,
        .first_cpu_ns = first_cpu_ns,
        .first_host_ns = first_host_ns,
        .results = &results,
    }, .{}, w);
    try w.writeByte('\n');
}

// Input rows repeat after 31 rows and weights and biases after 17 columns.
// Compute one whole period in integer units of 1/1024, then check every cell.
const Period = [31][17]f32;
fn reference(k: usize, n: usize) Period {
    var expected: Period = undefined;
    for (&expected, 0..) |*row, r| {
        for (row, 0..) |*value, c| {
            var sum = (@as(i32, @intCast((k * n + c) % 17)) - 8) * 16;
            for (0..k) |p| {
                const x = @as(i32, @intCast((r * k + p) % 31)) - 15;
                const weight = @as(i32, @intCast((p * n + c) % 17)) - 8;
                sum += x * weight;
            }
            value.* = @as(f32, @floatFromInt(@max(sum, 0))) / 1024;
        }
    }
    return expected;
}

fn verify(output: []const f32, n: usize, expected: *const Period) !f64 {
    var checksum: f64 = 0;
    for (output, 0..) |value, i| {
        const target = expected[(i / n) % 31][(i % n) % 17];
        if (value != target) {
            std.debug.print("Output {d}: got {d}, expected {d}\n", .{ i, value, target });
            return error.OutputMismatch;
        }
        checksum += value;
    }
    return checksum;
}
