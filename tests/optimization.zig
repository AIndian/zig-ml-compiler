const std = @import("std");
const ml = @import("ml");
const cuda = ml.cuda;
const expect = std.testing.expect;
const same = std.testing.expectEqualSlices;
const Model = ml.compile(.{ .rows = 2, .cols = 2 }, &.{
    .{ .matmul = .{ .rows = 2, .cols = 3 } },
    .{ .bias = 3 },
    .relu,
    .{ .matmul = .{ .rows = 3, .cols = 1 } },
    .{ .bias = 1 },
});
const x = [_]f32{ 1, 2, -2, 1 };
const params = [_]f32{ 1, -1, 1, 0, 1, 2, 1, 0, -1, 2, -1, 1, 0.5 };
const answer = [_]f32{ 7.5, -2.5 };

test "CPU panels respect the budget and cache only the choice, never old weights" {
    const Layer = ml.compile(.{ .rows = 4, .cols = 7 }, &.{
        .{ .matmul = .{ .rows = 7, .cols = 256 } }, .{ .bias = 256 }, .relu,
    });
    const bytes = 7 * 256 * @sizeOf(f32);
    const Auto = cuda.Auto(Layer);
    const io = std.testing.io;
    var api = try cuda.Api.open();
    defer api.close();
    var cache: Auto.Cache = .{};
    var runner: Auto = .{};
    defer runner.deinit();
    const input: [Layer.input_len]f32 = @splat(2);
    var weights: [Layer.param_len]f32 = @splat(1);
    var scratch: [Layer.scratch_len]f32 = undefined;
    var output: [Layer.output_len]f32 = undefined;
    const options: cuda.AutoOptions = .{ .cpu_pack_limit = bytes, .confirmation_ns = 0 };
    try runner.init(io, &api, &weights, &input, &cache, options);
    try expect(runner.decision.reason == .measured and runner.decision.cpu_packed_bytes == bytes);
    try expect((runner.panels != null) == (runner.decision.device == .cpu));
    runner.deinit();
    // Exercise both cached routes independently of which engine won.
    cache.decision.device = .cpu;
    weights[0] = 3;
    try runner.init(io, &api, &weights, null, &cache, options);
    try expect(runner.decision.cache_hit and runner.panels != null and runner.request == null);
    try runner.run(&input, &scratch, &output);
    try expect(output[0] == 19 and output[1] == 15);
    runner.deinit();
    cache.decision.device = .cuda;
    try runner.init(io, &api, &weights, null, &cache, options);
    try expect(runner.decision.cache_hit and runner.panels == null and runner.request != null);
    runner.deinit();
    try runner.init(io, &api, &weights, null, &cache, .{ .cpu_pack_limit = bytes - 1, .confirmation_ns = 0 });
    try expect(cache.key == null and runner.panels == null);
    runner.deinit();
    try runner.init(io, &api, &weights, &input, &cache, .{ .cpu_pack_limit = bytes - 1, .confirmation_ns = 0 });
    try expect(runner.decision.reason == .measured and runner.decision.cpu_packed_bytes == 0);
    runner.deinit();
    try runner.init(io, &api, &weights, &input, &cache, .{ .device_limit = 1 });
    try expect(runner.decision.reason == .memory and runner.panels == null);
    try runner.run(&input, &scratch, &output);
    try expect(output[0] == 19 and output[1] == 15);
}

test "automatic CPU dispatch keys cached decisions on lossless storage and accounts for its actual size" {
    const Layer = ml.compile(.{ .rows = 4, .cols = 128 }, &.{
        .{ .matmul = .{ .rows = 128, .cols = 128 } }, .{ .bias = 128 }, .relu,
    });
    const Auto = cuda.Auto(Layer);
    if (comptime @FieldType(Auto, "compact") == ?*void) return error.SkipZigTest;
    const bytes = 2 * 128 * 128;
    const io = std.testing.io;
    var api = try cuda.Api.open();
    defer api.close();
    var cache: Auto.Cache = .{};
    var runner: Auto = .{};
    defer runner.deinit();
    const input: [Layer.input_len]f32 = @splat(2);
    var weights: [Layer.param_len]f32 = @splat(1);
    var scratch: [Layer.scratch_len]f32 = undefined;
    var output: [Layer.output_len]f32 = undefined;
    const options: cuda.AutoOptions = .{ .cpu_pack_limit = bytes, .confirmation_ns = 0 };
    try runner.initWithAllocator(io, &api, &weights, &input, &cache, options, std.testing.allocator);
    try expect(runner.decision.reason == .measured and runner.decision.cpu_compact);
    try expect(runner.decision.cpu_packed_bytes == bytes and runner.panels == null);
    try expect((runner.compact != null) == (runner.decision.device == .cpu));
    runner.deinit();
    cache.decision.device = .cpu;
    weights[0] = 3;
    try runner.initWithAllocator(io, &api, &weights, null, &cache, options, std.testing.allocator);
    try expect(runner.decision.cache_hit and runner.compact != null);
    try runner.run(&input, &scratch, &output);
    try expect(output[0] == 261 and output[1] == 257);
    runner.deinit();
    weights[0] = 0.1;
    try runner.init(io, &api, &weights, null, &cache, options);
    try expect(cache.key == null and !runner.decision.cache_hit and runner.compact == null);
    runner.deinit();
    try runner.initWithAllocator(io, &api, &weights, &input, &cache, .{ .cpu_pack_limit = 2 * bytes, .confirmation_ns = 0 }, std.testing.allocator);
    try expect(!runner.decision.cpu_compact and runner.decision.cpu_packed_bytes == 2 * bytes);
    runner.deinit();
    weights[0] = 1;
    for ([_]cuda.AutoOptions{
        .{ .cpu_pack_limit = bytes, .compact_weights = false, .confirmation_ns = 0 },
        .{ .cpu_pack_limit = bytes - 1, .confirmation_ns = 0 },
    }) |limited| {
        try runner.init(io, &api, &weights, &input, &cache, limited);
        try expect(runner.decision.reason == .measured and runner.decision.cpu_packed_bytes == 0);
        runner.deinit();
    }
}

test "calibration rejects a bad intermediate block before it can be hidden by later predictions" {
    const Fault = struct {
        threadlocal var original: *const cuda.Api = undefined;
        threadlocal var downloads: usize = 0;
        threadlocal var corrupt: usize = 0;
        fn copy(dst: ?*anyopaque, src: ?*const anyopaque, bytes: usize, kind: c_int, stream: ?*anyopaque) callconv(.c) c_int {
            const rc = original.cudaMemcpyAsync(dst, src, bytes, kind, stream);
            if (rc != 0 or kind != 2) return rc;
            downloads += 1;
            if (downloads == corrupt) {
                const sync = original.cudaStreamSynchronize(stream);
                if (sync != 0) return sync;
                const value: *f32 = @ptrCast(@alignCast(dst.?));
                value.* = std.math.nan(f32);
            }
            return 0;
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    var local = api;
    Fault.original = &api;
    local.cudaMemcpyAsync = Fault.copy;
    const Auto = cuda.Auto(Model);
    // Inject at the last staged or direct download of the first pass.
    for ([_]usize{ 15, 30 }) |target| {
        Fault.downloads = 0;
        Fault.corrupt = target;
        var cache: Auto.Cache = .{};
        var runner: Auto = .{};
        defer runner.deinit();
        // Interpose individual downloads on the non-graph path.
        try runner.init(std.testing.io, &local, &params, &x, &cache, .{ .replay = false });
        try expect(Fault.downloads == 30);
        try expect(runner.decision.reason == .invalid_output and runner.decision.device == .cpu);
        try expect(cache.key == null and runner.request == null);
        try expect(runner.staging == null and runner.decision.pinned_bytes == 0);
        var scratch: [Model.scratch_len]f32 = undefined;
        var y: [2]f32 = undefined;
        try runner.run(&x, &scratch, &y);
        try same(f32, &answer, &y);
    }
}

test "automatic selection caches measurements, invalidates changes and falls back safely" {
    var api = try cuda.Api.open();
    defer api.close();
    const Auto = cuda.Auto(Model);
    var cache: Auto.Cache = .{};
    var runner: Auto = .{};
    defer runner.deinit();
    var scratch: [Model.scratch_len]f32 = undefined;
    var y: [2]f32 = undefined;
    const io = std.testing.io;
    try std.testing.expectError(error.NotPrepared, runner.run(&x, &scratch, &y));
    try runner.init(io, null, &params, &x, &cache, .{});
    try expect(runner.decision.reason == .unavailable and runner.decision.device == .cpu);
    try runner.run(&x, &scratch, &y);
    try same(f32, &answer, &y);
    runner.deinit();
    try runner.init(io, &api, &params, null, &cache, .{});
    try expect(runner.decision.reason == .unknown and runner.decision.device == .cpu);
    runner.deinit();
    try runner.init(io, &api, &params, &x, &cache, .{ .device_limit = 1 });
    try expect(runner.decision.reason == .memory and cache.key == null);
    runner.deinit();
    try runner.init(io, &api, &params, &x, &cache, .{});
    try expect(runner.decision.reason == .measured and !runner.decision.cache_hit);
    const chosen = runner.decision.device;
    try runner.run(&x, &scratch, &y);
    try same(f32, &answer, &y);
    runner.deinit();
    try runner.init(io, &api, &params, null, &cache, .{});
    try expect(runner.decision.cache_hit and runner.decision.device == chosen);
    runner.deinit();
    cache.key.?.info.driver += 1;
    try runner.init(io, &api, &params, null, &cache, .{});
    try expect(!runner.decision.cache_hit and cache.key == null);
    runner.deinit();
    try runner.init(io, &api, &params, &x, &cache, .{});
    runner.deinit();
    try runner.init(io, &api, &params, null, &cache, .{ .workspace_limit = 0 });
    try expect(runner.decision.reason == .unknown and cache.key == null);
}

const staged_bytes = (Model.input_len + Model.output_len) * @sizeOf(f32);

// Use a real key. Force the staged route for fault injection even on a
// machine where the tiny model favors CPU or direct CUDA transfers.
fn cachedCuda(api: *const cuda.Api) !cuda.Auto(Model).Cache {
    const Auto = cuda.Auto(Model);
    var cache: Auto.Cache = .{};
    var runner: Auto = .{};
    defer runner.deinit();
    try runner.init(std.testing.io, api, &params, &x, &cache, .{});
    try expect(cache.decision.reason == .measured and cache.decision.pinned_bytes == staged_bytes);
    try expect(cache.decision.cuda_ns == @min(cache.decision.direct_ns, cache.decision.staged_ns.?));
    cache.decision.device = .cuda;
    cache.decision.direct_ns = 2;
    cache.decision.staged_ns = 1;
    cache.decision.cuda_ns = 1;
    return cache;
}

test "confirmation is bounded, optional, and part of the decision cache key" {
    var api = try cuda.Api.open();
    defer api.close();
    const Auto = cuda.Auto(Model);
    var cache: Auto.Cache = .{};
    var runner: Auto = .{};
    defer runner.deinit();
    try runner.init(std.testing.io, &api, &params, &x, &cache, .{ .confirmation_ns = 0 });
    const pilot = runner.decision;
    try expect(pilot.cpu_samples == 27 and pilot.direct_samples == 27 and pilot.staged_samples == 27);
    try expect(pilot.cpu_ns == pilot.initial_cpu_ns and pilot.direct_ns == pilot.initial_direct_ns);
    try expect(pilot.staged_ns == pilot.initial_staged_ns);
    runner.deinit();
    try runner.init(std.testing.io, &api, &params, null, &cache, .{});
    try expect(!runner.decision.cache_hit and cache.key == null);
    runner.deinit();
    try runner.init(std.testing.io, &api, &params, &x, &cache, .{ .pinned_limit = 0 });
    const measured = runner.decision;
    try expect(measured.cpu_samples >= 27 and measured.cpu_samples <= 2047);
    try expect(measured.direct_samples >= 27 and measured.direct_samples <= 2047);
    try expect(measured.staged_samples == 0 and measured.initial_staged_ns == null);
    try expect(measured.cpu_samples > 27 or measured.direct_samples > 27);
}

test "a slower confirmed leader rechecks both stale challengers within the shared budget" {
    // Exercise the real prediction paths with a deterministic calibration
    // clock. Three rotations of 15 calls per path read the clock twice per
    // call. The CPU leads initially. Both CUDA paths then appear to beat it.
    const Timer = struct {
        reads: usize = 0,
        ns: i96 = 0,

        fn now(ctx: ?*anyopaque, _: std.Io.Clock) std.Io.Timestamp {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            const pilot = [_]i96{ 10, 20, 18 }; // CPU, staged, direct
            const block = self.reads / (15 * 2);
            self.ns += if (block < 9) pilot[(block + block / 3) % 3] else 32;
            self.reads += 1;
            return .fromNanoseconds(self.ns);
        }
    };
    var timer: Timer = .{};
    var vtable = std.testing.io.vtable.*;
    vtable.now = Timer.now;
    var api = try cuda.Api.open();
    defer api.close();
    const Auto = cuda.Auto(Model);
    var cache: Auto.Cache = .{};
    var runner: Auto = .{};
    defer runner.deinit();
    try runner.init(.{ .userdata = &timer, .vtable = &vtable }, &api, &params, &x, &cache, .{ .confirmation_ns = 32000 });
    const d = runner.decision;
    try expect(d.initial_cpu_ns == 10 and d.initial_staged_ns == 20 and d.initial_direct_ns == 18);
    try expect(d.cpu_ns == 32 and d.direct_ns == 32 and d.staged_ns == 32);
    // The reserve is 4,000 ns. Each challenger gets 2,000 ns and
    // completes 32 calls with two 32 ns clock ticks per call.
    try expect(d.direct_samples == 27 + 32 and d.staged_samples == 27 + 32);
    try expect(d.device == .cpu and d.reason == .measured);
}

test "graph support and replay policy participate in calibration cache validity" {
    var api = try cuda.Api.open();
    defer api.close();
    const Auto = cuda.Auto(Model);
    var cache: Auto.Cache = .{};
    var runner: Auto = .{};
    defer runner.deinit();
    const io = std.testing.io;
    try runner.init(io, &api, &params, &x, &cache, .{ .confirmation_ns = 0 });
    try expect(runner.decision.replay);
    runner.deinit();
    var local = api;
    local.graphs = null;
    try runner.init(io, &local, &params, null, &cache, .{ .confirmation_ns = 0 });
    try expect(!runner.decision.cache_hit and cache.key == null);
    runner.deinit();
    try runner.init(io, &local, &params, &x, &cache, .{ .confirmation_ns = 0 });
    try expect(runner.decision.reason == .measured and !runner.decision.replay);
    runner.deinit();
    try runner.init(io, &api, &params, null, &cache, .{ .confirmation_ns = 0, .replay = false });
    try expect(!runner.decision.cache_hit and cache.key == null);
    runner.deinit();
    try runner.init(io, &api, &params, &x, &cache, .{ .confirmation_ns = 0, .replay = false });
    try expect(runner.decision.reason == .measured and !runner.decision.replay);
}

test "cache hits avoid pinning for faster direct transfers and ties" {
    const Fault = struct {
        fn unexpected(_: *?*anyopaque, _: usize) callconv(.c) c_int {
            return 2;
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    var local = api;
    local.cudaMallocHost = Fault.unexpected;
    var cache = try cachedCuda(&api);
    cache.decision.direct_ns = 1;
    for ([_]u64{ 1, 2 }) |staged_ns| {
        cache.decision.staged_ns = staged_ns;
        var runner: cuda.Auto(Model) = .{};
        defer runner.deinit();
        try runner.init(std.testing.io, &local, &params, null, &cache, .{});
        try expect(runner.decision.cache_hit and !runner.decision.useStaging());
        try expect(runner.request != null and runner.staging == null);
        var scratch: [Model.scratch_len]f32 = undefined;
        var y: [Model.output_len]f32 = undefined;
        try runner.run(&x, &scratch, &y);
        try same(f32, &answer, &y);
    }
}

test "automatic dispatch respects the combined staging limit and invalidates a changed policy" {
    var api = try cuda.Api.open();
    defer api.close();
    const Auto = cuda.Auto(Model);
    var cache: Auto.Cache = .{};
    var runner: Auto = .{};
    defer runner.deinit();
    const io = std.testing.io;
    try runner.init(io, &api, &params, &x, &cache, .{ .pinned_limit = staged_bytes });
    try expect(runner.decision.pinned_bytes == staged_bytes);
    try expect((runner.staging != null) == runner.decision.useStaging());
    var cpu = runner.decision;
    cpu.device = .cpu;
    cpu.direct_ns = 2;
    cpu.staged_ns = 1;
    try expect(!cpu.useStaging());
    runner.deinit();
    try runner.init(io, &api, &params, null, &cache, .{ .pinned_limit = staged_bytes - 1 });
    try expect(!runner.decision.cache_hit and cache.key == null and runner.staging == null);
    runner.deinit();

    for ([_]usize{ staged_bytes - 1, 0 }) |limit| {
        try runner.init(io, &api, &params, &x, &cache, .{ .pinned_limit = limit });
        try expect(runner.decision.reason == .measured and runner.decision.pinned_bytes == 0);
        try expect(runner.decision.staged_ns == null and runner.decision.cuda_ns == runner.decision.direct_ns);
        runner.deinit();
        // Exercise the CUDA branch regardless of which backend won on this host.
        cache.decision.device = .cuda;
        try runner.init(io, &api, &params, null, &cache, .{ .pinned_limit = limit });
        try expect(runner.decision.cache_hit and runner.request != null and runner.staging == null);
        var scratch: [Model.scratch_len]f32 = undefined;
        var y: [Model.output_len]f32 = undefined;
        try runner.run(&x, &scratch, &y);
        try same(f32, &answer, &y);
        runner.deinit();
    }
}

test "paired GPU confirmation tolerates one stalled staged window" {
    const Layer = ml.compile(.{ .rows = 8, .cols = 128 }, &.{
        .{ .matmul = .{ .rows = 128, .cols = 128 } }, .{ .bias = 128 }, .relu,
    });
    const Timer = struct {
        reads: usize = 0,
        window: usize = 0,
        ticks: usize = 0,
        ns: i96 = 0,

        fn now(ctx: ?*anyopaque, _: std.Io.Clock) std.Io.Timestamp {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            const block = self.reads / 30;
            self.reads += 1;
            if (block < 9) {
                const pilot = [_]i96{ 100, 10, 12 };
                self.ns += pilot[(block + block / 3) % 3];
            } else {
                // Each share is 720 ns. Only the last staged window stalls.
                const costs = [_]usize{ 10, 12, 10, 12, 30, 12 };
                const cost = costs[self.window];
                self.ns += cost;
                self.ticks += 1;
                if (self.ticks == 1 + 720 / cost) {
                    self.window += 1;
                    self.ticks = 0;
                }
            }
            return .fromNanoseconds(self.ns);
        }
    };
    var timer: Timer = .{};
    var vtable = std.testing.io.vtable.*;
    vtable.now = Timer.now;
    var api = try cuda.Api.open();
    defer api.close();
    const Auto = cuda.Auto(Layer);
    var cache: Auto.Cache = .{};
    var runner: Auto = .{};
    defer runner.deinit();
    const input: [Layer.input_len]f32 = @splat(1);
    const weights: [Layer.param_len]f32 = @splat(1);
    try runner.init(.{ .userdata = &timer, .vtable = &vtable }, &api, &weights, &input, &cache, .{ .confirmation_ns = 4937 });
    const d = runner.decision;
    try expect(timer.window == 6 and d.paired_transfers and d.useStaging());
    try expect(d.direct_ns == 12 and d.staged_ns == 10);
    try expect(d.direct_samples == 27 + 90 and d.staged_samples == 27 + 84);
}

test "mapped transfer calibration, staged CUDA cache hits and fallback respect policy and current buffers" {
    const Layer = ml.compile(.{ .rows = 8, .cols = 128 }, &.{
        .{ .matmul = .{ .rows = 128, .cols = 128 } }, .{ .bias = 128 }, .relu,
    });
    const Auto = cuda.Auto(Layer);
    const bytes = (Layer.input_len + Layer.output_len) * @sizeOf(f32);
    const options: cuda.AutoOptions = .{ .pinned_limit = bytes, .confirmation_ns = 0 };
    const io = std.testing.io;
    var api = try cuda.Api.open();
    defer api.close();
    var runner: Auto = .{};
    defer runner.deinit();
    var cache: Auto.Cache = .{};
    var input: [Layer.input_len]f32 = @splat(1);
    var weights: [Layer.param_len]f32 = @splat(1);
    var scratch: [Layer.scratch_len]f32 = undefined;
    var output: [Layer.output_len]f32 = undefined;
    try runner.init(io, &api, &weights, &input, &cache, options);
    const d = runner.decision;
    try expect(d.reason == .measured and d.replay and d.kernel_transfers and d.pinned_bytes == bytes);
    try expect(d.stream_transfers);
    try expect(d.staged_samples == 27 and d.staged_ns.? > 0 and d.staged_ns == d.initial_staged_ns);
    try expect(d.cuda_ns == @min(d.direct_ns, d.staged_ns.?) and runner.staging == null);
    try expect((runner.request != null and runner.request.?.staged_graph != null) == d.useStaging());
    runner.deinit();

    // Keep the real calibration key but exercise a staged win on any host.
    cache.decision.device = .cuda;
    cache.decision.direct_ns = 2;
    cache.decision.staged_ns = 1;
    cache.decision.cuda_ns = 1;
    weights[0] = 3;
    try runner.init(io, &api, &weights, null, &cache, options);
    try expect(runner.decision.cache_hit and runner.decision.useStaging() and runner.staging == null);
    const req = &runner.request.?;
    try expect(req.staged_graph != null and req.bound_graph == null);
    try expect(req.staged_graph.?.stream_wait and !req.staged_graph.?.captured_done);
    for ([_]f32{ 2, -1, 3 }) |v| {
        @memset(&input, v);
        @memset(&output, std.math.nan(f32));
        try runner.run(&input, &scratch, &output);
        try std.testing.expectError(error.NotCompleted, req.elapsedNs());
        for (output, 0..) |actual, i| {
            const scale: f32 = if (i % 128 == 0) 130 else 128;
            try expect(actual == @max(0, v * scale + 1));
        }
    }
    runner.deinit();

    // A cache hit must not silently switch to a different transfer graph.
    var event_options = options;
    event_options.stream_transfers = false;
    var event_cache = cache;
    try runner.init(io, &api, &weights, null, &event_cache, event_options);
    try expect(!runner.decision.cache_hit and event_cache.key == null);
    runner.deinit();
    try runner.init(io, &api, &weights, &input, &event_cache, event_options);
    try expect(runner.decision.kernel_transfers and !runner.decision.stream_transfers);
    runner.deinit();
    const Fault = struct {
        fn noAlias(ptr: *?*anyopaque, _: ?*anyopaque, _: c_uint) callconv(.c) c_int {
            ptr.* = null;
            return 0;
        }
        fn unmappable(_: *?*anyopaque, _: ?*anyopaque, _: c_uint) callconv(.c) c_int {
            return 1;
        }
    };
    var unavailable = api;
    unavailable.mapping.?.cudaHostGetDevicePointer = Fault.noAlias;
    var stale = cache;
    try runner.init(io, &unavailable, &weights, null, &stale, options);
    try expect(stale.key == null and runner.request == null and runner.cause.? == error.CachedKernelUnavailable);
    runner.deinit();

    unavailable.mapping.?.cudaHostGetDevicePointer = Fault.unmappable;
    stale = cache;
    try runner.init(io, &unavailable, &weights, null, &stale, options);
    try expect(stale.key == null and runner.request == null and runner.cause.? == error.CachedKernelUnavailable);
    runner.deinit();
    try runner.init(io, &unavailable, &weights, &input, &stale, options);
    try expect(runner.decision.reason == .measured and runner.decision.pinned_bytes == bytes);
    try expect(!runner.decision.kernel_transfers and runner.decision.staged_ns != null);
    runner.deinit();
    unavailable.mapping = null;
    const Policy = struct { settings: cuda.AutoOptions, mapping: bool = true };
    for ([_]Policy{
        .{ .settings = .{ .pinned_limit = bytes - 1, .confirmation_ns = 0 } },
        .{ .settings = .{ .pinned_limit = bytes, .confirmation_ns = 0, .kernel_transfers = false } },
        .{ .settings = .{ .pinned_limit = bytes, .confirmation_ns = 0, .replay = false } },
        .{ .settings = options, .mapping = false },
    }) |case| {
        const driver = if (case.mapping) &api else &unavailable;
        const policy = case.settings;
        var entry = cache;
        try runner.init(io, driver, &weights, null, &entry, policy);
        try expect(entry.key == null and !runner.decision.cache_hit and runner.request == null);
        runner.deinit();
        try runner.init(io, driver, &weights, &input, &entry, policy);
        const fallback = runner.decision;
        try expect(fallback.reason == .measured and !fallback.kernel_transfers);
        const fits = policy.pinned_limit >= bytes;
        try expect(fallback.pinned_bytes == (if (fits) bytes else @as(usize, 0)));
        try expect((fallback.staged_ns != null) == fits);
        runner.deinit();
    }
}

test "a failed pin on a cached CUDA choice falls back to CPU and permits a clean retry" {
    const Fault = struct {
        fn fail(_: *?*anyopaque, _: usize) callconv(.c) c_int {
            return 2; // cudaErrorMemoryAllocation
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    var local = api;
    local.cudaMallocHost = Fault.fail;
    var cache = try cachedCuda(&api);
    var runner: cuda.Auto(Model) = .{};
    defer runner.deinit();
    const io = std.testing.io;
    const before = cache;
    try runner.init(io, &local, &params, null, &cache, .{});
    try expect(runner.decision.device == .cpu and runner.decision.reason == .memory);
    try expect(runner.decision.pinned_bytes == 0 and runner.staging == null and runner.request == null);
    try expect(std.meta.eql(before, cache));
    var scratch: [Model.scratch_len]f32 = undefined;
    var y: [Model.output_len]f32 = @splat(-100);
    try runner.run(&x, &scratch, &y);
    try same(f32, &answer, &y);
    runner.deinit();
    try runner.init(io, &api, &params, null, &cache, .{});
    try expect(runner.decision.cache_hit and runner.staging != null and std.meta.eql(before, cache));
    try runner.run(&.{ -2, 1, 1, 2 }, &scratch, &y);
    try same(f32, &.{ -2.5, 7.5 }, &y);
}

test "staging is reused, hides failed CUDA output and is freed after a failed request" {
    const Probe = struct {
        const Handle = ?*anyopaque;
        threadlocal var original: *const cuda.Api = undefined;
        threadlocal var allocations: usize = 0;
        threadlocal var frees: usize = 0;
        threadlocal var size: usize = 0;

        fn alloc(ptr: *Handle, bytes: usize) callconv(.c) c_int {
            const rc = original.cudaMallocHost(ptr, bytes);
            if (rc == 0) {
                allocations += 1;
                size = bytes;
            }
            return rc;
        }
        fn free(ptr: Handle) callconv(.c) c_int {
            const rc = original.cudaFreeHost(ptr);
            if (rc == 0) frees += 1;
            return rc;
        }
        fn failAfterCompletion(stream: Handle) callconv(.c) c_int {
            const rc = original.cudaStreamSynchronize(stream);
            return if (rc == 0) 709 else rc;
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    var cache = try cachedCuda(&api);
    var local = api;
    Probe.original = &api;
    Probe.allocations = 0;
    Probe.frees = 0;
    local.cudaMallocHost = Probe.alloc;
    local.cudaFreeHost = Probe.free;
    var runner: cuda.Auto(Model) = .{};
    defer runner.deinit();
    try runner.init(std.testing.io, &local, &params, null, &cache, .{});
    try expect(runner.staging != null and runner.decision.pinned_bytes == staged_bytes);
    try expect(runner.decision.replay and runner.request.?.bound_graph != null);
    try expect(Probe.allocations == 1 and Probe.size == staged_bytes);

    var scratch: [Model.scratch_len]f32 = undefined;
    var y: [Model.output_len]f32 = undefined;
    try runner.run(&x, &scratch, &y);
    try same(f32, &answer, &y);
    try runner.run(&.{ -2, 1, 1, 2 }, &scratch, &y);
    try same(f32, &.{ -2.5, 7.5 }, &y);
    // The download succeeds internally, but the caller must see no change
    // if the completion check fails or the failed request is submitted again.
    local.cudaStreamSynchronize = Probe.failAfterCompletion;
    y = @splat(-100);
    try std.testing.expectError(error.CudaRuntimeFailure, runner.run(&x, &scratch, &y));
    try same(f32, &.{ -100, -100 }, &y);
    try std.testing.expectError(error.RequestFailed, runner.run(&x, &scratch, &y));
    try same(f32, &.{ -100, -100 }, &y);
    runner.deinit();
    try expect(Probe.allocations == 1 and Probe.frees == 1);
}

test "synchronous requests skip event recording and cannot return an old timing" {
    const Probe = struct {
        fn unexpectedEvent(_: ?*anyopaque, _: ?*anyopaque) callconv(.c) c_int {
            return 709;
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    var model = try cuda.prepare(&api, Model.plan, &params, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    var y: [2]f32 = undefined;
    try req.run(&x, &y);
    try req.enableReplay();
    try req.run(&x, &y);
    _ = try req.elapsedNs();
    const record = api.cudaEventRecord;
    api.cudaEventRecord = Probe.unexpectedEvent;
    try std.testing.expectError(error.BufferSizeMismatch, req.runSync(x[0..2], &y));
    try req.runSync(&.{ -2, 1, 1, 2 }, &y);
    try same(f32, &.{ -2.5, 7.5 }, &y);
    try std.testing.expectError(error.NotCompleted, req.elapsedNs());
    api.cudaEventRecord = record;
    try req.begin();
    try std.testing.expectError(error.RequestBusy, req.runSync(&x, &y));
    try req.enqueueHost(&x, &y);
    try req.finish();
    _ = try req.elapsedNs();
    try same(f32, &answer, &y);
}

test "bounded algorithm measurements honor a zero budget and preserve both layers" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    var model = try cuda.prepare(&api, Model.plan, &params, .{ .tune = true, .workspace_limit = 0 }, &d);
    defer model.deinit();
    try expect(model.workspace_bytes == 0);
    for (model.products[0..Model.kernel_count]) |g| {
        const r = g.tuning;
        try expect(r.count > 0 and r.count <= 4 and r.selected < r.count);
        try expect(g.algorithm_id == r.ids[r.selected]);
        for (r.median_ns[0..r.count]) |t| try expect(t >= r.median_ns[r.selected]);
    }
    var req = try model.request(&d);
    defer req.deinit();
    var y: [2]f32 = undefined;
    try req.run(&x, &y);
    try same(f32, &answer, &y);
}

test "latency tuning compares single calls only within the throughput bound" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    var model = try cuda.prepare(&api, Model.plan, &params, .{ .tune_latency = true, .workspace_limit = 0 }, &d);
    defer model.deinit();
    for (model.products[0..Model.kernel_count]) |g| {
        const r = g.tuning;
        const best = std.mem.min(u64, r.median_ns[0..r.count]);
        const chosen = r.single_p95_ns[r.selected];
        try expect(chosen > 0 and g.workspace == 0);
        for (r.median_ns[0..r.count], 0..) |t, i| {
            const p95 = r.single_p95_ns[i];
            var windows = r.window_p95_ns[i];
            std.mem.sort(u64, &windows, {}, std.sort.asc(u64));
            try expect(windows[1] == p95);
            if (t * 100 > best * 105) {
                try expect(windows[2] == 0);
            } else {
                try expect(windows[0] > 0);
                try expect(p95 > chosen or (p95 == chosen and t >= r.median_ns[r.selected]));
            }
        }
    }
    var req = try model.request(&d);
    defer req.deinit();
    var y: [2]f32 = undefined;
    try req.run(&x, &y);
    try same(f32, &answer, &y);
}

test "automatic wide tuning checks the cached algorithm against new weights and the workspace limit" {
    const Layer = ml.compile(.{ .rows = 128, .cols = 1024 }, &.{
        .{ .matmul = .{ .rows = 1024, .cols = 128 } },
    });
    const Timer = struct {
        reads: usize = 0,
        ns: i96 = 0,
        fn now(ctx: ?*anyopaque, _: std.Io.Clock) std.Io.Timestamp {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            const block = self.reads / 30;
            self.reads += 1;
            const costs = [_]i96{ 100, 10, 20 };
            self.ns += costs[(block + block / 3) % 3];
            return .fromNanoseconds(self.ns);
        }
    };
    var timer: Timer = .{};
    var vtable = std.testing.io.vtable.*;
    vtable.now = Timer.now;
    var api = try cuda.Api.open();
    defer api.close();
    const Auto = cuda.Auto(Layer);
    var cache: Auto.Cache = .{};
    var runner: Auto = .{};
    defer runner.deinit();
    const alloc = std.testing.allocator;
    const sample = try alloc.create([Layer.input_len]f32);
    defer alloc.destroy(sample);
    const w = try alloc.create([Layer.param_len]f32);
    defer alloc.destroy(w);
    const y = try alloc.create([Layer.output_len]f32);
    defer alloc.destroy(y);
    var scratch: [Layer.scratch_len]f32 = undefined;
    @memset(sample, 1);
    @memset(w, 1.0 / 1024.0);
    const opts: cuda.AutoOptions = .{ .confirmation_ns = 0, .workspace_limit = Layer.output_len * 16 };
    try runner.init(.{ .userdata = &timer, .vtable = &vtable }, &api, w, sample, &cache, opts);
    try expect(runner.decision.tuned_wide and cache.selection != null and runner.decision.useStaging());
    try expect(runner.decision.workspace_bytes <= opts.workspace_limit);
    const selected = runner.gpu.?.products[0].algorithm;
    runner.deinit();
    @memset(w, 2.0 / 1024.0);
    try runner.init(std.testing.io, &api, w, null, &cache, opts);
    try expect(runner.decision.cache_hit and runner.decision.tuned_wide);
    try expect(std.meta.eql(selected, runner.gpu.?.products[0].algorithm));
    try runner.run(sample, &scratch, y);
    for (y) |v| try expect(v == 2);
    runner.deinit();
    var stale = cache;
    stale.decision.workspace_bytes += 1;
    try runner.init(std.testing.io, &api, w, null, &stale, opts);
    try expect(stale.key == null and runner.cause.? == error.CachedKernelUnavailable and runner.decision.device == .cpu);
    runner.deinit();
    var disabled = opts;
    disabled.tune_wide = false;
    try runner.init(std.testing.io, &api, w, null, &cache, disabled);
    try expect(!runner.decision.cache_hit and cache.key == null);
}

test "latency tuning probes split K within budget and replays correct FP32 results on every fallback" {
    const width = 2048;
    const Layer = ml.compile(.{ .rows = 256, .cols = width }, &.{
        .{ .matmul = .{ .rows = width, .cols = width } }, .{ .bias = width }, .relu,
    });
    const bytes = 4 * Layer.output_len * @sizeOf(f32);
    const alloc = std.testing.allocator;
    const input = try alloc.alloc(f32, Layer.input_len);
    defer alloc.free(input);
    const weights = try alloc.alloc(f32, Layer.param_len);
    defer alloc.free(weights);
    const output = try alloc.alloc(f32, Layer.output_len);
    defer alloc.free(output);

    // The periods cover all four 512-wide partitions with different signs.
    // Every partial sum is an exactly representable multiple of 1/512.
    for (input, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 29)) - 14) / 16;
    for (weights, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i % 23)) - 11) / 32;
    var reference: [29][23]f32 = undefined;
    for (&reference, 0..) |*row, r| {
        var dots: [23]f64 = @splat(0);
        for (0..width) |k| {
            const a: f64 = input[r * width + k];
            for (&dots, 0..) |*v, c| v.* += a * weights[k * width + c];
        }
        for (row, 0..) |*v, c| v.* = @floatCast(@max(0, dots[c] + weights[width * width + c]));
    }

    const Gpu = cuda.Prepared(@TypeOf(Layer.plan));
    const Gemm = @typeInfo(@FieldType(Gpu, "products")).array.child;
    const Probe = struct {
        threadlocal var original: *const cuda.Api = undefined;
        threadlocal var attempted: bool = false;
        threadlocal var reject: bool = false;

        fn configure(algo: *@FieldType(Gemm, "algorithm"), attr: c_int, value: ?*const anyopaque, size: usize) callconv(.c) c_int {
            attempted = true;
            if (reject) return 7; // CUBLAS_STATUS_INVALID_VALUE
            return original.split_k.?.cublasLtMatmulAlgoConfigSetAttribute(algo, attr, value, size);
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    Probe.original = &api;
    const Trial = enum { normal, wider, below_wider, disabled, tight_budget, missing_api, rejected };
    const five_bytes = 5 * Layer.output_len * @sizeOf(f32);
    for ([_]Trial{ .normal, .wider, .below_wider, .disabled, .tight_budget, .missing_api, .rejected }) |trial| {
        var local = api;
        var options: cuda.Options = .{ .tune_latency = true };
        Probe.attempted = false;
        Probe.reject = trial == .rejected;
        if (local.split_k) |*ext| ext.cublasLtMatmulAlgoConfigSetAttribute = Probe.configure;
        switch (trial) {
            .normal, .rejected => {},
            .wider => options.workspace_limit = five_bytes,
            .below_wider => options.workspace_limit = five_bytes - 1,
            .disabled => options.split_k = false,
            .tight_budget => options.workspace_limit = bytes - 1,
            .missing_api => local.split_k = null,
        }
        var d: cuda.Diagnostic = .{};
        var model = try cuda.prepare(&local, Layer.plan, weights, options, &d);
        defer model.deinit();
        try expect(Probe.attempted == (local.split_k != null and options.split_k and options.workspace_limit >= bytes));
        const report = model.products[0].tuning;
        try expect(report.count > 0 and report.count <= 4 and report.selected < report.count);
        if (report.split_k_index) |i| {
            try expect(trial != .rejected and Probe.attempted);
            try expect(i > 0 and i + 1 == (report.split_k_five_index orelse report.count));
            try expect(report.workspace_bytes[i] == bytes and report.median_ns[i] > 0);
        }
        if (report.split_k_five_index) |i| {
            try expect(trial == .wider and report.split_k_index != null);
            try expect(i == report.count - 1 and report.workspace_bytes[i] == five_bytes);
            try expect(report.median_ns[i] > 0);
        }
        for (report.workspace_bytes[0..report.count]) |size| try expect(size <= options.workspace_limit);
        try expect(model.workspace_bytes == report.workspace_bytes[report.selected]);

        var req = try model.request(&d);
        defer req.deinit();
        try req.enableReplay();
        try req.upload(input);
        try req.begin();
        try req.enqueue();
        try req.finish();
        try req.download(output);
        for (output, 0..) |v, i| try expect(v == reference[(i / width) % 29][(i % width) % 23]);
    }
}

test "FP16 rounds both operands but preserves FP32 outputs, biases and graph replay" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    const Tiny = ml.compile(.{ .rows = 1, .cols = 2 }, &.{ .{ .matmul = .{ .rows = 2, .cols = 2 } }, .{ .bias = 2 } });
    const a = [_]f32{ 1 + 0x1p-12, 1 };
    const weights = [_]f32{ 1, 0, 0, 1 + 0x1p-12, 0x1p-14, 0x1p-15 };
    var model = try cuda.prepare(&api, Tiny.plan, &weights, .{ .precision = .fp16, .fuse = false }, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    try req.upload(&a);
    try req.capture();
    try req.begin();
    try req.enqueueReplay();
    try req.finish();
    var out: [2]f32 = undefined;
    try req.download(&out);
    try same(f32, &.{ 1 + 0x1p-14, 1 + 0x1p-15 }, &out);
    var bad = weights;
    bad[1] = 65536;
    try std.testing.expectError(error.HalfWeightOutOfRange, cuda.prepare(&api, Tiny.plan, &bad, .{ .precision = .fp16 }, &d));
}

test "latency tuning bounds extra FP32 splits for narrow batches and square products" {
    const Plan = ml.GraphPlan(3);
    const Gemm = @typeInfo(@FieldType(cuda.Prepared(Plan), "products")).array.child;
    const Probe = struct {
        threadlocal var original: *const cuda.Api = undefined;
        threadlocal var attempted: bool = false;

        fn configure(algo: *@FieldType(Gemm, "algorithm"), attr: c_int, value: ?*const anyopaque, size: usize) callconv(.c) c_int {
            attempted = true;
            return original.split_k.?.cublasLtMatmulAlgoConfigSetAttribute(algo, attr, value, size);
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    Probe.original = &api;
    var local = api;
    if (local.split_k) |*ext| ext.cublasLtMatmulAlgoConfigSetAttribute = Probe.configure;
    const alloc = std.testing.allocator;
    for ([_]usize{ 16, 64, 1024 }, [_]usize{ 2048, 2048, 1024 }, [_]u8{ 10, 5, 2 }) |rows, width, parts| {
        const plan = try Plan.init(.{
            .input = .{ .rows = rows, .cols = width },
            .nodes = &.{
                .{ .matmul = .{ .src = 0, .weights = .{ .rows = width, .cols = width } } },
                .{ .bias = .{ .src = 1, .width = width } },
                .{ .relu = 2 },
            },
            .outputs = &.{3},
        }, .{});
        const input = try alloc.alloc(f32, plan.input_len);
        defer alloc.free(input);
        const weights = try alloc.alloc(f32, plan.param_len);
        defer alloc.free(weights);
        const output = try alloc.alloc(f32, plan.output_len);
        defer alloc.free(output);

        // X = r + sign, W = (c + sign) / K. Opposite signs in the two
        // halves cancel both cross terms, leaving r*c + 1 exactly in FP32.
        const scale: f32 = @floatFromInt(width);
        for (input, 0..) |*v, i| {
            const r = @as(f32, @floatFromInt(i / width % 7)) - 3;
            v.* = if (i % width < width / 2) r + 1 else r - 1;
        }
        const bias = weights[width * width ..];
        for (bias, 0..) |*v, j| v.* = @as(f32, @floatFromInt(j % 5)) - 2;
        for (weights[0 .. width * width], 0..) |*v, i| {
            const c = @as(f32, @floatFromInt(i % width % 11)) - 5;
            v.* = (if (i / width < width / 2) c + 1 else c - 1) / scale;
        }

        const bytes = plan.output_len * parts * @sizeOf(f32);
        for ([_]cuda.Options{
            .{ .tune_latency = true },
            .{ .tune_latency = true, .split_k = false },
            .{ .tune_latency = true, .workspace_limit = bytes - 1 },
        }) |opts| {
            Probe.attempted = false;
            var d: cuda.Diagnostic = .{};
            var model = try cuda.prepare(&local, plan, weights, opts, &d);
            defer model.deinit();
            try expect(Probe.attempted == (local.split_k != null and opts.split_k and opts.workspace_limit >= bytes));
            const report = model.products[0].tuning;
            try expect(report.count > 0 and report.count <= 4 and report.selected < report.count);
            try expect(report.split_k_index == null and report.split_k_five_index == null);
            if (report.extra_split_index) |i| {
                try expect(Probe.attempted and i > 0 and i < report.count);
                try expect(report.extra_split_parts == parts and report.workspace_bytes[i] >= bytes);
                try expect(report.median_ns[i] > 0);
            } else try expect(report.extra_split_parts == 0);
            try expect(report.selectedParts() == (if (report.extra_split_index == report.selected) parts else 0));
            for (report.workspace_bytes[0..report.count]) |size| try expect(size <= opts.workspace_limit);
            try expect(model.workspace_bytes == report.workspace_bytes[report.selected]);

            var req = try model.request(&d);
            defer req.deinit();
            @memset(output, std.math.nan(f32));
            try req.run(input, output);
            for (output, 0..) |v, i| {
                const r = @as(f32, @floatFromInt(i / width % 7)) - 3;
                const c = @as(f32, @floatFromInt(i % width % 11)) - 5;
                try expect(v == @max(0, r * c + 1 + bias[i % width]));
            }
        }
    }
}
