//! Long-running, single-host-thread stress worker. Two CUDA streams may be
//! outstanding while a third prediction runs synchronously on the CPU.
//! All model data is synthetic. Only aggregate statistics leave the process.
const std = @import("std");
const ml = @import("ml");
const cuda = ml.cuda;
const Clock = std.Io.Clock.awake;
const ns = std.time.ns_per_s;
const Plan = ml.GraphPlan(4);
const Gpu = cuda.Prepared(Plan);
const Request = @TypeOf(Gpu.request(undefined, undefined) catch unreachable);
const Handle = ?*anyopaque;
const Heap = std.heap.DebugAllocator(.{ .enable_memory_limit = true, .safety = true });
const Shape = struct { m: usize, k: usize, n: usize, residual: bool = false };
const shapes = [_]Shape{
    .{ .m = 3, .k = 5, .n = 7 },
    .{ .m = 17, .k = 127, .n = 131 },
    .{ .m = 16, .k = 128, .n = 128, .residual = true },
    .{ .m = 256, .k = 128, .n = 128, .residual = true },
    .{ .m = 64, .k = 512, .n = 512 },
    .{ .m = 1, .k = 128, .n = 128 },
    .{ .m = 16, .k = 128, .n = 128 },
    .{ .m = 64, .k = 128, .n = 128 },
};
const warmups = 20;
const limit = 128 * 1024 * 1024;

// Instrument the actual CUDA allocation calls made by this worker. A failing
// free remains outstanding even if a library deinitializer ignores its status.
const Memory = struct {
    const Block = struct { ptr: Handle, bytes: usize };
    blocks: [128]Block = undefined,
    count: usize = 0,
    live: usize = 0,
    peak: usize = 0,
    allocations: usize = 0,
    alloc_fn: @FieldType(cuda.Api, "cudaMalloc"),
    free_fn: @FieldType(cuda.Api, "cudaFree"),

    fn alloc(self: *Memory, ptr: *Handle, bytes: usize) c_int {
        if (self.count == self.blocks.len or bytes > limit - self.live) return 2;
        const rc = self.alloc_fn(ptr, bytes);
        if (rc == 0) {
            self.blocks[self.count] = .{ .ptr = ptr.*, .bytes = bytes };
            self.count += 1;
            self.live += bytes;
            self.peak = @max(self.peak, self.live);
            self.allocations += 1;
        }
        return rc;
    }

    fn free(self: *Memory, ptr: Handle) c_int {
        for (self.blocks[0..self.count], 0..) |block, i| {
            if (ptr != block.ptr) continue;
            const rc = self.free_fn(ptr);
            if (rc == 0) {
                self.live -= block.bytes;
                self.count -= 1;
                self.blocks[i] = self.blocks[self.count];
            }
            return rc;
        }
        return 1;
    }
};

var device: Memory = undefined;
var pinned: Memory = undefined;
fn allocateDevice(ptr: *Handle, bytes: usize) callconv(.c) c_int {
    return device.alloc(ptr, bytes);
}
fn freeDevice(ptr: Handle) callconv(.c) c_int {
    return device.free(ptr);
}

fn pin(count: usize) ![]f32 {
    var ptr: Handle = null;
    if (pinned.alloc(&ptr, count * 4) != 0) return error.PinFailed;
    return @as([*]f32, @ptrCast(@alignCast(ptr.?)))[0..count];
}

fn unpin(buffer: []f32) void {
    _ = pinned.free(buffer.ptr);
}

const Fixture = struct {
    input: []f32,
    expected: []f32,

    fn init(alloc: std.mem.Allocator, s: Shape, variant: usize) !Fixture {
        const input = try pin(s.m * s.k);
        errdefer unpin(input);
        const expected = try alloc.alloc(f32, s.m * s.n);
        // Keep every dot exactly representable in FP32. Compute the oracle
        // independently with integer numerators and a denominator of 1024.
        for (input, 0..) |*x, i| x.* = @as(f32, @floatFromInt(feature(i, variant))) / 16;
        for (expected, 0..) |*y, i| {
            const row = i / s.n;
            const col = i % s.n;
            var value = parameter(s.k * s.n + col) * 16;
            for (0..s.k) |j| value += feature(row * s.k + j, variant) * parameter(j * s.n + col);
            value = @max(0, value);
            if (s.residual) value += feature(i, variant) * 64;
            y.* = @as(f32, @floatFromInt(value)) / 1024;
        }
        return .{ .input = input, .expected = expected };
    }
    fn deinit(self: *Fixture, alloc: std.mem.Allocator) void {
        unpin(self.input);
        alloc.free(self.expected);
    }
};
fn feature(i: usize, variant: usize) i32 {
    return @as(i32, @intCast((i + 7 * variant) % 31)) - 15;
}
fn parameter(i: usize) i32 {
    return @as(i32, @intCast(i % 17)) - 8;
}

fn elapsed(io: std.Io, start: std.Io.Timestamp) u64 {
    return @intCast(start.durationTo(Clock.now(io)).toNanoseconds());
}

const Totals = struct {
    rounds: u64 = 0,
    replays: u64 = 0,
    cpu_ns: u64 = 0,
    cuda_event_ns: u64 = 0,
    concurrent_wall_ns: u64 = 0,
    checked: u64 = 0,
};

const Case = struct {
    plan: Plan,
    params: []f32,
    scratch: []f32,
    cpu_y: []f32,
    examples: [4]Fixture,
    gpu_y: [2][]f32,
    gpu: Gpu,
    diagnostics: [2]cuda.Diagnostic = @splat(.{}),
    requests: [2]Request,
    totals: Totals = .{},

    fn init(self: *Case, api: *cuda.Api, alloc: std.mem.Allocator, s: Shape) !void {
        const nodes = [_]ml.Node{
            .{ .matmul = .{ .src = 0, .weights = .{ .rows = s.k, .cols = s.n } } },
            .{ .bias = .{ .src = 1, .width = s.n } },
            .{ .relu = 2 },
            .{ .add = .{ .lhs = 3, .rhs = 0 } },
        };
        const n: usize = if (s.residual) 4 else 3;
        self.plan = try Plan.init(.{ .input = .{ .rows = s.m, .cols = s.k }, .nodes = nodes[0..n], .outputs = &.{n} }, .{});
        self.totals = .{};
        self.params = try alloc.alloc(f32, self.plan.param_len);
        errdefer alloc.free(self.params);
        for (self.params, 0..) |*x, i| x.* = @as(f32, @floatFromInt(parameter(i))) / 64;
        self.scratch = try alloc.alloc(f32, self.plan.scratch_len);
        errdefer alloc.free(self.scratch);
        self.cpu_y = try alloc.alloc(f32, self.plan.output_len);
        errdefer alloc.free(self.cpu_y);
        var built: usize = 0;
        errdefer for (self.examples[0..built]) |*item| item.deinit(alloc);
        for (&self.examples, 0..) |*item, i| {
            item.* = try Fixture.init(alloc, s, i);
            built += 1;
        }
        self.gpu = try cuda.prepare(api, self.plan, self.params, .{}, &self.diagnostics[0]);
        errdefer self.gpu.deinit();
        var ready: usize = 0;
        errdefer for (0..ready) |i| {
            self.requests[i].deinit();
            unpin(self.gpu_y[i]);
        };
        for (&self.requests, 0..) |*req, i| {
            self.gpu_y[i] = try pin(self.plan.output_len);
            errdefer unpin(self.gpu_y[i]);
            req.* = try self.gpu.request(&self.diagnostics[i]);
            ready += 1;
        }
        // Keep one ordinary stream as a control. Capture after both requests
        // are owned so a capture failure follows the same teardown path.
        try self.requests[1].enableReplay();
    }

    fn deinit(self: *Case, alloc: std.mem.Allocator) void {
        for (&self.requests, self.gpu_y) |*req, y| {
            req.deinit();
            unpin(y);
        }
        self.gpu.deinit();
        for (&self.examples) |*item| item.deinit(alloc);
        alloc.free(self.scratch);
        alloc.free(self.cpu_y);
        alloc.free(self.params);
    }

    fn run(self: *Case, io: std.Io) !void {
        const t = &self.totals;
        const first: usize = @intCast(t.rounds % 4);
        const cpu = self.examples[(first + 2) % 4];
        for (self.gpu_y) |y| @memset(y, std.math.nan(f32));
        @memset(self.cpu_y, std.math.nan(f32));
        const start = Clock.now(io);
        for (&self.requests, 0..) |*req, i| {
            try req.begin();
            try req.enqueueHost(self.examples[(first + i) % 4].input, self.gpu_y[i]);
        }
        const cpu_start = Clock.now(io);
        try self.plan.run(cpu.input, self.params, self.scratch, self.cpu_y);
        t.cpu_ns += elapsed(io, cpu_start);
        for (0..2) |j| try self.requests[(j + first) % 2].finish();
        t.concurrent_wall_ns += elapsed(io, start);
        if (!std.mem.eql(f32, self.cpu_y, cpu.expected)) return error.CpuMismatch;
        for (&self.requests, 0..) |*req, i| {
            if (!std.mem.eql(f32, self.gpu_y[i], self.examples[(first + i) % 4].expected)) return error.CudaMismatch;
            t.cuda_event_ns += try req.elapsedNs();
            t.replays += @intFromBool(req.replay_enabled);
        }
        t.rounds += 1;
        t.checked += self.plan.output_len * 3;
    }
};

// Exercise the fixed-model dispatcher separately from the explicit CPU/CUDA
// rounds. A CPU fallback would bypass the prepared panels under test.
fn AutoCase(comptime rows: usize, comptime width: usize) type {
    const shape = Shape{ .m = rows, .k = width, .n = width };
    const Model = ml.compile(.{ .rows = rows, .cols = width }, &.{
        .{ .matmul = .{ .rows = width, .cols = width } }, .{ .bias = width }, .relu,
    });
    const Runner = cuda.Auto(Model);
    return struct {
        const Self = @This();
        runner: Runner = .{},
        params: *[Model.param_len]f32 = undefined,
        examples: [4]Fixture = undefined,
        output: *[Model.output_len]f32 = undefined,
        scratch: [Model.scratch_len]f32 = undefined,
        variant: usize = 0,

        fn init(self: *Self, api: *cuda.Api, alloc: std.mem.Allocator, io: std.Io) !void {
            self.params = try alloc.create([Model.param_len]f32);
            errdefer alloc.destroy(self.params);
            for (self.params, 0..) |*x, i| x.* = @as(f32, @floatFromInt(parameter(i))) / 64;
            self.output = try alloc.create([Model.output_len]f32);
            errdefer alloc.destroy(self.output);
            var built: usize = 0;
            errdefer for (self.examples[0..built]) |*item| item.deinit(alloc);
            for (&self.examples, 0..) |*item, i| {
                item.* = try Fixture.init(alloc, shape, i);
                built += 1;
            }
            var cache: Runner.Cache = .{};
            try self.runner.initWithAllocator(io, api, self.params, self.examples[0].input[0..Model.input_len], &cache, .{ .pinned_limit = 0 }, alloc);
            errdefer self.runner.deinit();
            const d = self.runner.decision;
            const bytes: usize = if (d.cpu_compact) 2 else 4;
            if (d.reason != .measured or d.device != .cpu or d.cpu_packed_bytes != bytes * width * width)
                return error.AutoCpuDispatchRequired;
            for (0..warmups) |_| _ = try self.run();
        }

        fn deinit(self: *Self, alloc: std.mem.Allocator) void {
            self.runner.deinit();
            for (&self.examples) |*item| item.deinit(alloc);
            alloc.destroy(self.output);
            alloc.destroy(self.params);
        }

        fn info(self: *const Self) struct { m: usize, k: usize, n: usize, decision: @FieldType(Runner, "decision") } {
            return .{ .m = rows, .k = width, .n = width, .decision = self.runner.decision };
        }

        fn run(self: *Self) !usize {
            const example = self.examples[self.variant];
            self.variant = (self.variant + 1) % self.examples.len;
            @memset(self.output, std.math.nan(f32));
            try self.runner.run(example.input[0..Model.input_len], &self.scratch, self.output);
            if (!std.mem.eql(f32, self.output, example.expected)) return error.AutoCpuMismatch;
            return Model.output_len;
        }
    };
}

fn emit(out: *std.Io.Writer, record: anytype) !void {
    try std.json.Stringify.value(record, .{}, out);
    try out.writeByte('\n');
    try out.flush();
}

const Run = struct {
    shape_index: usize = 0,
    elapsed_ns: u64 = 0,
    rounds: u64 = 0,
    checked: u64 = 0,
    auto_cpu_requests: u64 = 0,
    auto_checked: u64 = 0,
    host_peak: usize = 0,

    fn exercise(self: *Run, io: std.Io, out: *std.Io.Writer, api: *cuda.Api, heap: *Heap, seconds: u64, interval: u64) !void {
        const alloc = heap.allocator();
        // Release transient calibration allocations before building the
        // eight persistent CUDA cases and recording the memory high-water mark.
        var single: AutoCase(1, 512) = .{};
        var batch: AutoCase(64, 128) = .{};
        const auto_cases = .{ &single, &batch };
        self.shape_index = shapes.len;
        try single.init(api, alloc, io);
        defer single.deinit(alloc);
        self.shape_index += 1;
        try batch.init(api, alloc, io);
        defer batch.deinit(alloc);
        var cases: [shapes.len]Case = undefined;
        var dense128: [shapes.len]bool = undefined;
        var residual128: [shapes.len]bool = undefined;
        var built: usize = 0;
        defer for (cases[0..built]) |*case| case.deinit(alloc);
        for (&cases, shapes, 0..) |*case, s, i| {
            self.shape_index = i;
            try case.init(api, alloc, s);
            built += 1;
            dense128[i] = case.gpu.usesDense128();
            residual128[i] = case.gpu.usesResidual128();
            for (0..warmups) |_| try case.run(io);
            case.totals = .{};
        }
        const host = heap.total_requested_bytes;
        self.host_peak = host + pinned.peak;
        if (self.host_peak > limit) return error.HostLimit;
        const allocations = device.allocations;
        const buffers = pinned.allocations;
        try emit(out, .{
            .event = "ready",
            .seconds = seconds,
            .interval = interval,
            .shapes = shapes,
            .auto_cases = .{ single.info(), batch.info() },
            .dense128 = dense128,
            .residual128 = residual128,
            .warmups = warmups,
            .gpu = cases[0].gpu.info,
            .zig = @import("builtin").zig_version_string,
            .precision = "fp32",
            .cpu_per_round = 1,
            .cuda_per_round = 2,
            .replay_per_round = 1,
            .selection = "explicit",
            .limit_per_backend = limit,
            .host_bytes = self.host_peak,
            .device_bytes = device.peak,
        });
        var next = interval * ns;
        var last = Clock.now(io);
        while (self.elapsed_ns < seconds * ns) {
            for (&cases, 0..) |*case, i| {
                self.shape_index = i;
                try case.run(io);
                self.rounds += 1;
                self.checked += case.plan.output_len * 3;
            }
            inline for (auto_cases, 0..) |item, i| {
                self.shape_index = shapes.len + i;
                self.auto_checked += try item.run();
                self.auto_cpu_requests += 1;
            }
            const now = Clock.now(io);
            const delta: u64 = @intCast(last.durationTo(now).toNanoseconds());
            // A suspended machine or hung device cannot count as a completed run.
            if (delta > 30 * ns) return error.WorkerStalled;
            self.elapsed_ns += delta;
            last = now;
            if (self.elapsed_ns >= next or self.elapsed_ns >= seconds * ns) {
                if (device.allocations != allocations or pinned.allocations != buffers or heap.total_requested_bytes != host)
                    return error.AllocationDrift;
                var totals: [shapes.len]Totals = undefined;
                for (&totals, &cases) |*t, *case| t.* = case.totals;
                try emit(out, .{
                    .event = "progress",
                    .elapsed_ns = self.elapsed_ns,
                    .rounds = self.rounds,
                    .checked = self.checked,
                    .auto_cpu_requests = self.auto_cpu_requests,
                    .auto_checked = self.auto_checked,
                    .host_bytes = host + pinned.live,
                    .device_bytes = device.live,
                    .totals = totals,
                });
                next += interval * ns;
            }
        }
    }
};

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedDurationAndIntervalSeconds;
    const seconds = try std.fmt.parseInt(u64, args[1], 10);
    const interval = try std.fmt.parseInt(u64, args[2], 10);
    if (seconds == 0 or seconds > 86400 or interval == 0 or interval > @min(300, seconds)) return error.InvalidDuration;
    var buf: [8192]u8 = undefined;
    var writer = std.Io.File.Writer.init(.stdout(), init.io, &buf);
    const out = &writer.interface;
    var api = try cuda.Api.open();
    defer api.close();
    device = .{ .alloc_fn = api.cudaMalloc, .free_fn = api.cudaFree };
    pinned = .{ .alloc_fn = api.cudaMallocHost, .free_fn = api.cudaFreeHost };
    api.cudaMalloc = allocateDevice;
    api.cudaFree = freeDevice;
    var heap: Heap = .{ .requested_memory_limit = limit };
    var run: Run = .{};
    const result = run.exercise(init.io, out, &api, &heap, seconds, interval);
    const host_live = heap.total_requested_bytes;
    const leaked = heap.deinit() != .ok;
    const failure: ?anyerror = if (result) |_|
        if (leaked or device.count != 0 or pinned.count != 0 or host_live != 0) error.AllocationLeak else null
    else |err|
        err;
    try emit(out, .{
        .event = if (failure == null) @as([]const u8, "complete") else "failed",
        .elapsed_ns = run.elapsed_ns,
        .rounds = run.rounds,
        .checked = run.checked,
        .auto_cpu_requests = run.auto_cpu_requests,
        .auto_checked = run.auto_checked,
        .error_name = if (failure) |err| @as(?[]const u8, @errorName(err)) else null,
        .shape_index = run.shape_index,
        .fallbacks = 0,
        .host_outstanding_bytes = host_live + pinned.live,
        .device_outstanding_bytes = device.live,
        .device_allocations = device.allocations,
        .pinned_allocations = pinned.allocations,
    });
    if (failure) |err| return err;
}
