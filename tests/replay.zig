//! CUDA Graphs integration coverage for resident and bound host buffers.
const std = @import("std");
const ml = @import("ml");
const cuda = ml.cuda;
const same = std.testing.expectEqualSlices;
const fails = std.testing.expectError;

test "adaptive resident hands off one replay after slow starts and finishes on the caller" {
    const Probe = struct {
        const H = ?*anyopaque;
        var original: *const cuda.Api = undefined;
        var caller: std.Thread.Id = undefined;
        var starts: usize = 0;
        var ends: usize = 0;
        var launches: usize = 0;
        var remote_launches: usize = 0;
        var waits: usize = 0;
        var start_event: H = null;

        // Only one thread may access the request at a time. The two events
        // in Resident synchronize the counters as well as the request.
        fn record(event: H, stream: H) callconv(.c) c_int {
            if (event == start_event) {
                starts += 1;
                if (starts <= 2) {
                    const clock = std.Io.Clock.awake;
                    const then = clock.now(std.testing.io);
                    while (then.durationTo(clock.now(std.testing.io)).toNanoseconds() < 30_000)
                        std.atomic.spinLoopHint();
                }
            } else {
                if (std.Thread.getCurrentId() != caller) return 709;
                ends += 1;
            }
            return original.cudaEventRecord(event, stream);
        }
        fn launch(exec: H, stream: H) callconv(.c) c_int {
            launches += 1;
            if (std.Thread.getCurrentId() != caller) remote_launches += 1;
            return original.graphs.?.cudaGraphLaunch(exec, stream);
        }
        fn wait(event: H) callconv(.c) c_int {
            if (std.Thread.getCurrentId() != caller) return 709;
            waits += 1;
            return original.cudaEventSynchronize(event);
        }
    };
    const Model = ml.compile(.{ .rows = 1, .cols = 2 }, &.{.{ .matmul = .{ .rows = 2, .cols = 2 } }});
    var api = try cuda.Api.open();
    defer api.close();
    var hooks = api;
    var d: cuda.Diagnostic = .{};
    var model = try cuda.prepare(&hooks, Model.plan, &.{ 2, 0, 0, 3 }, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    var resident: cuda.Resident(@TypeOf(req)) = .{};
    try fails(error.NotInitialized, resident.run());
    try fails(error.GraphNotCaptured, resident.init(&req, std.testing.io));
    try req.enableReplay();
    try req.begin();
    try fails(error.RequestBusy, resident.init(&req, std.testing.io));
    try req.finish();

    Probe.original = &api;
    Probe.caller = std.Thread.getCurrentId();
    Probe.start_event = req.start;
    hooks.cudaEventRecord = Probe.record;
    hooks.cudaEventSynchronize = Probe.wait;
    hooks.graphs.?.cudaGraphLaunch = Probe.launch;
    try resident.init(&req, std.testing.io);
    defer resident.deinit();
    try fails(error.AlreadyInitialized, resident.init(&req, std.testing.io));
    for (1..5) |i| {
        const v: f32 = @floatFromInt(i);
        try req.upload(&.{ v, -v });
        try resident.run();
        _ = try req.elapsedNs();
        var out: [2]f32 = undefined;
        try req.download(&out);
        try same(f32, &.{ v * 2, -v * 3 }, &out);
        try std.testing.expect(Probe.starts == i and Probe.ends == i and Probe.waits == i and Probe.launches == i);
        try std.testing.expect(Probe.remote_launches == @as(usize, @intFromBool(i >= 3)));
    }
    try std.testing.expect(resident.stats.switches == 1 and resident.stats.worker_calls == 1 and resident.stats.local_calls == 3);
    resident.deinit();
    try fails(error.NotInitialized, resident.run());
}

test "burst submission caps handoffs and stops immediately on a slow helper start" {
    // Drive the detector deterministically while executing real GPU work.
    // Only the host clock is synthetic. CUDA events remain on the stream.
    const Probe = struct {
        const H = ?*anyopaque;
        var original: *const cuda.Api = undefined;
        var start: H = null;
        var starts: usize = 0;
        threadlocal var tick: i96 = 0;

        fn now(_: H, _: std.Io.Clock) std.Io.Timestamp {
            return .{ .nanoseconds = tick };
        }

        fn record(event: H, stream: H) callconv(.c) c_int {
            if (event == start) {
                starts += 1;
                tick += switch (starts) {
                    1, 2, 7, 8, 10 => @as(i96, 12_001),
                    else => 12_000,
                };
            }
            return original.cudaEventRecord(event, stream);
        }
    };
    var io = std.testing.io;
    var table = io.vtable.*;
    table.now = Probe.now;
    io.vtable = &table;
    var api = try cuda.Api.open();
    defer api.close();
    var hooks = api;
    var d: cuda.Diagnostic = .{};
    const Model = ml.compile(.{ .rows = 1, .cols = 2 }, &.{.{ .matmul = .{ .rows = 2, .cols = 2 } }});
    var model = try cuda.prepare(&hooks, Model.plan, &.{ 2, 0, 0, 3 }, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    try req.enableReplay();
    Probe.original = &api;
    Probe.start = req.start;
    hooks.cudaEventRecord = Probe.record;
    var resident: cuda.Resident(@TypeOf(req)) = .{};
    try resident.initBurst(&req, io);
    defer resident.deinit();
    // Starts 3–6 use a complete burst. Start 10 ends the second one early.
    for ([_]usize{ 0, 0, 1, 2, 3, 4, 4, 4, 5, 6, 6 }, 1..) |workers, i| {
        const v: f32 = @floatFromInt(i);
        try req.upload(&.{ v, -v });
        try resident.run();
        try std.testing.expectEqual(workers, resident.stats.worker_calls);
        try std.testing.expectEqual(i, Probe.starts);
        _ = try req.elapsedNs();
        var out: [2]f32 = undefined;
        try req.download(&out);
        try same(f32, &.{ v * 2, -v * 3 }, &out);
    }
    try std.testing.expect(resident.stats.switches == 2 and resident.stats.slow_starts == 5);
}

test "resident worker joins on initialization failure and propagates a failed replay without retry" {
    const Fault = struct {
        var calls: usize = 0;
        fn reject(_: ?*anyopaque) callconv(.c) c_int {
            return 201;
        }
        fn fail(_: ?*anyopaque, _: ?*anyopaque) callconv(.c) c_int {
            calls += 1;
            return 709;
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    var hooks = api;
    var d: cuda.Diagnostic = .{};
    const Model = ml.compile(.{ .rows = 1, .cols = 2 }, &.{.{ .matmul = .{ .rows = 2, .cols = 2 } }});
    var model = try cuda.prepare(&hooks, Model.plan, &.{ 2, 0, 0, 3 }, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    try req.upload(&.{ 1, 2 });
    try req.enableReplay();
    var resident: cuda.Resident(@TypeOf(req)) = .{};
    defer resident.deinit();
    hooks.cuCtxSetCurrent = Fault.reject;
    try fails(error.CudaDriverFailure, resident.init(&req, std.testing.io));
    try std.testing.expect(d.status == 201 and resident.thread == null);
    hooks.cuCtxSetCurrent = api.cuCtxSetCurrent;
    hooks.graphs.?.cudaGraphLaunch = Fault.fail;
    try resident.init(&req, std.testing.io);
    resident.remaining = 1;
    try fails(error.CudaRuntimeFailure, resident.run());
    try std.testing.expect(d.status == 709 and Fault.calls == 1);
    try fails(error.RequestFailed, resident.run());
    try std.testing.expect(Fault.calls == 1);
    var out: [2]f32 = undefined;
    try fails(error.RequestFailed, req.download(&out));
}

test "staged replay orders odd-length transfers around the model and retains the device result" {
    const plan = try ml.GraphPlan(1).init(.{
        .input = .{ .rows = 129, .cols = 1 },
        .nodes = &.{.{ .matmul = .{ .src = 0, .weights = .{ .rows = 1, .cols = 2 } } }},
        .outputs = &.{ 1, 0 },
    }, .{});
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    var model = try cuda.prepare(&api, plan, &.{ 2, -3 }, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    var x: [129]f32 = undefined;
    var y: [387]f32 = undefined;
    const bytes = @sizeOf(@TypeOf(x)) + @sizeOf(@TypeOf(y));
    try fails(error.GraphNotCaptured, req.enableStagedReplay(bytes));
    try req.enableReplay();
    try fails(error.StagingTooLarge, req.enableStagedReplay(bytes - 1));
    try fails(error.StagingNotEnabled, req.runStaged(&x, &y));
    try req.enableStagedReplay(bytes);
    try fails(error.BufferSizeMismatch, req.runStagedSync(x[0..128], &y));
    try fails(error.BufferSizeMismatch, req.runStaged(&x, y[0..386]));
    try req.begin();
    try fails(error.RequestBusy, req.runStaged(&x, &y));
    try req.finish();
    for (0..4) |pass| {
        for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + pass)) / 16;
        x[pass] = -0.0;
        @memset(req.staged_graph.?.output, std.math.nan(f32));
        @memset(&y, std.math.nan(f32));
        if (pass % 2 == 0) {
            try req.runStaged(&x, &y);
            _ = try req.elapsedNs();
        } else {
            try req.runStagedSync(&x, &y);
            try fails(error.NotCompleted, req.elapsedNs());
        }
        for (x, 0..) |v, i| try same(f32, &.{ v * 2, v * -3 }, y[2 * i ..][0..2]);
        // The exported input also checks the sign bit on zero.
        try same(u8, std.mem.sliceAsBytes(&x), std.mem.sliceAsBytes(y[258..]));
        @memset(req.staged_graph.?.output, std.math.nan(f32));
        var downloaded: [387]f32 = undefined;
        try req.download(&downloaded);
        try same(u8, std.mem.sliceAsBytes(&y), std.mem.sliceAsBytes(&downloaded));
    }
    req.disableStagedReplay();
    req.disableStagedReplay();
    try fails(error.StagingNotEnabled, req.runStagedSync(&x, &y));
    try req.begin();
    try req.enqueue();
    try req.finish();
    try req.download(&y);
    try same(f32, &x, y[258..]);
}

test "staged replay rolls back failed creation and keeps results private after failed waits" {
    const Fault = struct {
        const H = ?*anyopaque;
        var original: *const cuda.Api = undefined;
        var frees: usize = 0;
        var destroyed: usize = 0;
        fn destroy(exec: H) callconv(.c) c_int {
            const rc = original.graphs.?.cudaGraphExecDestroy(exec);
            if (rc == 0) destroyed += 1;
            return rc;
        }
        fn failCopy(_: H, _: ?*const anyopaque, _: usize, _: c_int, _: H) callconv(.c) c_int {
            return 1;
        }
        fn free(ptr: H) callconv(.c) c_int {
            const rc = original.cudaFreeHost(ptr);
            if (rc == 0) frees += 1;
            return rc;
        }
        fn noMemory(_: *H, _: H, _: c_ulonglong) callconv(.c) c_int {
            return 2;
        }
        fn failEvent(_: H) callconv(.c) c_int {
            return 709;
        }
        fn failAfterEvent(event: H) callconv(.c) c_int {
            _ = original.cudaEventSynchronize(event);
            return 709;
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    Fault.original = &api;
    var hooks = api;
    hooks.cudaFreeHost = Fault.free;
    var d: cuda.Diagnostic = .{};
    const identity = try ml.GraphPlan(0).init(.{ .input = .{ .rows = 1, .cols = 1 }, .nodes = &.{}, .outputs = &.{0} }, .{});
    var model = try cuda.prepare(&hooks, identity, &.{}, .{}, &d);
    defer model.deinit();
    for ([_]bool{ true, false }) |timed| {
        var req = try model.request(&d);
        defer req.deinit();
        try req.enableReplay();
        // The identity's device copy occurs between the two transfer kernels.
        hooks.cudaMemcpyAsync = Fault.failCopy;
        try fails(error.CudaRuntimeFailure, req.enableStagedReplay(8));
        hooks.cudaMemcpyAsync = api.cudaMemcpyAsync;
        hooks.graphs.?.cudaGraphInstantiate = Fault.noMemory;
        try fails(error.DeviceOutOfMemory, req.enableStagedReplay(8));
        try std.testing.expect(req.staged_graph == null);
        hooks.graphs = api.graphs;
        hooks.graphs.?.cudaGraphExecDestroy = Fault.destroy;
        if (!timed) hooks.graphs.?.cudaEventRecordWithFlags = null;
        try req.enableStagedReplay(8);
        try std.testing.expect(req.staged_graph.?.captured_done == timed);
        var y = [_]f32{-1};
        if (timed) {
            hooks.cudaEventSynchronize = Fault.failEvent;
            defer hooks.cudaEventSynchronize = api.cudaEventSynchronize;
            try fails(error.CudaRuntimeFailure, req.runStaged(&.{2}, &y));
        } else {
            hooks.cudaEventSynchronize = Fault.failAfterEvent;
            defer hooks.cudaEventSynchronize = api.cudaEventSynchronize;
            try fails(error.CudaRuntimeFailure, req.runStagedSync(&.{3}, &y));
        }
        try same(f32, &.{-1}, &y);
        try fails(error.RequestFailed, req.download(&y));
        try fails(error.RequestFailed, req.runStaged(&.{4}, &y));
    }
    try std.testing.expectEqual(6, Fault.frees);
    try std.testing.expectEqual(4, Fault.destroyed);
}

test "timed replay captures both events and waits once per prediction" {
    const Probe = struct {
        const H = ?*anyopaque;
        var original: *const cuda.Api = undefined;
        var records: usize = 0;
        var launches: usize = 0;
        var waits: usize = 0;
        fn record(event: H, stream: H, flags: c_uint) callconv(.c) c_int {
            if (flags != 1) return 1;
            records += 1;
            return original.graphs.?.cudaEventRecordWithFlags.?(event, stream, flags);
        }
        fn launch(exec: H, stream: H) callconv(.c) c_int {
            launches += 1;
            return original.graphs.?.cudaGraphLaunch(exec, stream);
        }
        fn wait(event: H) callconv(.c) c_int {
            waits += 1;
            if (waits == 4) return 709;
            return original.cudaEventSynchronize(event);
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    Probe.original = &api;
    var hooks = api;
    var d: cuda.Diagnostic = .{};
    const Layer = ml.compile(.{ .rows = 16, .cols = 128 }, &.{
        .{ .matmul = .{ .rows = 128, .cols = 128 } }, .{ .bias = 128 }, .relu,
    });
    const weights: [Layer.param_len]f32 = @splat(1);
    var model = try cuda.prepare(&hooks, Layer.plan, &weights, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    try fails(error.GraphNotCaptured, req.enableTimedReplay());
    try req.enableReplay();
    hooks.graphs.?.cudaEventRecordWithFlags = null;
    try fails(error.ExternalEventsUnavailable, req.enableTimedReplay());
    hooks.graphs.?.cudaEventRecordWithFlags = Probe.record;
    hooks.graphs.?.cudaGraphLaunch = Probe.launch;
    hooks.cudaEventSynchronize = Probe.wait;
    try req.enableTimedReplay();
    try req.enableTimedReplay();
    try fails(error.InputNotReady, req.runTimedReplay());
    var result: [Layer.output_len]f32 = undefined;
    for ([_]f32{ 1, 0, 2 }) |v| {
        const input: [Layer.input_len]f32 = @splat(v);
        try req.upload(&input);
        try req.runTimedReplay();
        _ = try req.elapsedNs();
        try req.download(&result);
        for (result) |value| try std.testing.expectEqual(v * 128 + 1, value);
    }
    try std.testing.expect(Probe.records == 2 and Probe.launches == 3 and Probe.waits == 3);
    try fails(error.CudaRuntimeFailure, req.runTimedReplay());
    try fails(error.RequestFailed, req.runTimedReplay());
    try fails(error.NotCompleted, req.elapsedNs());
}

test "registered caller pages replay new data with and without timing events" {
    const Probe = struct {
        // After capture, a matching call must replay both copies in the graph.
        fn rejectCopy(_: ?*anyopaque, _: ?*const anyopaque, _: usize, _: c_int, _: ?*anyopaque) callconv(.c) c_int {
            return 709;
        }
    };
    const words = std.heap.page_size_max / @sizeOf(f32);
    const Model = ml.compile(.{ .rows = words / 2, .cols = 2 }, &.{.{ .matmul = .{ .rows = 2, .cols = 2 } }});
    const alloc = std.heap.page_allocator;
    const x = try alloc.alloc(f32, words);
    defer alloc.free(x);
    const y = try alloc.alloc(f32, words);
    defer alloc.free(y);
    var api = try cuda.Api.open();
    defer api.close();
    var hooks = api;
    var d: cuda.Diagnostic = .{};
    var model = try cuda.prepare(&hooks, Model.plan, &.{ 2, 0, 0, 3 }, .{}, &d);
    defer model.deinit();
    const limit = 2 * words * @sizeOf(f32);
    var pins: cuda.Registration = .{};
    errdefer pins.deinit() catch @panic("CUDA host unregistration failed");
    try pins.init(&hooks, &d, x, y, limit);
    try std.testing.expectEqual(limit, pins.bytes);
    try fails(error.AlreadyInitialized, pins.init(&hooks, &d, x, y, limit));
    {
        var req = try model.request(&d);
        defer req.deinit();
        try req.enableReplay();
        try req.bindTransfers(x, y);
        hooks.cudaMemcpyAsync = Probe.rejectCopy;
        for (0..4) |pass| {
            for (x, 0..) |*value, i| value.* = @as(f32, @floatFromInt((i + pass) % 31)) - 15;
            @memset(y, std.math.nan(f32));
            if (pass % 2 == 0) {
                try req.run(x, y);
                _ = try req.elapsedNs();
            } else try req.runSync(x, y);
            for (x, y, 0..) |a, b, i| try std.testing.expectEqual(if (i % 2 == 0) a * 2 else a * 3, b);
        }
        @memset(x, 2);
        @memset(y, -1);
        try req.begin();
        try req.enqueueHost(x, y);
        req.unbindTransfers();
        try req.finish();
        for (y, 0..) |v, i| try std.testing.expectEqual(@as(f32, if (i % 2 == 0) 4 else 6), v);
    }
    try pins.deinit();
    try std.testing.expectEqual(0, pins.bytes);
    // Re-registering the same pages would fail if either registration leaked.
    try pins.init(&hooks, &d, x, y, limit);
    try pins.deinit();
}

test "registration checks both ranges before pinning and rolls back an output failure" {
    const Probe = struct {
        var calls: usize = 0;
        var releases: usize = 0;
        var released: ?*anyopaque = null;
        fn pin(_: ?*anyopaque, _: usize, _: c_uint) callconv(.c) c_int {
            calls += 1;
            return if (calls == 2) 2 else 0;
        }
        fn unpin(ptr: ?*anyopaque) callconv(.c) c_int {
            releases += 1;
            released = ptr;
            return 0;
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    var hooks = api;
    hooks.registration = null;
    var d: cuda.Diagnostic = .{};
    const page = std.heap.pageSize();
    const words = page / @sizeOf(f32);
    const alloc = std.heap.page_allocator;
    const pages = try alloc.alloc(f32, 3 * words);
    defer alloc.free(pages);
    const x = pages[0..words];
    const y = pages[words..][0..words];
    var pins: cuda.Registration = .{};
    errdefer pins.deinit() catch @panic("CUDA host unregistration failed");
    try fails(error.HostRegistrationUnavailable, pins.init(&hooks, &d, x, y, 2 * page));
    hooks.registration = .{ .cudaHostRegister = Probe.pin, .cudaHostUnregister = Probe.unpin };
    try fails(error.RegistrationLimitExceeded, pins.init(&hooks, &d, x, y, 2 * page - 1));
    try fails(error.BufferSizeMismatch, pins.init(&hooks, &d, x[0..0], y, 2 * page));
    try fails(error.MisalignedBuffer, pins.init(&hooks, &d, x, y[0 .. words - 1], 2 * page));
    try fails(error.MisalignedBuffer, pins.init(&hooks, &d, x, pages[words + 1 ..][0..words], 2 * page));
    try fails(error.OverlappingBuffers, pins.init(&hooks, &d, pages[0 .. 2 * words], y, 3 * page));
    try std.testing.expectEqual(0, Probe.calls);
    try fails(error.DeviceOutOfMemory, pins.init(&hooks, &d, x, y, 2 * page));
    try pins.deinit();
    try std.testing.expect(Probe.calls == 2 and Probe.releases == 1 and @intFromPtr(Probe.released) == @intFromPtr(x.ptr));
    try std.testing.expect(pins.bytes == 0 and d.status == 2);
    try pins.init(&hooks, &d, x, y, 2 * page);
    try pins.deinit();
    try pins.deinit();
    try std.testing.expectEqual(3, Probe.releases);
}

test "failed unregister retains only unresolved pages, including rollback after an output error" {
    const Probe = struct {
        var output: usize = 0;
        var reject_output = false;
        var fail_release: usize = 0;
        var calls = [_]usize{ 0, 0 };
        fn pin(ptr: ?*anyopaque, _: usize, _: c_uint) callconv(.c) c_int {
            return if (reject_output and @intFromPtr(ptr) == output) 2 else 0;
        }
        fn unpin(ptr: ?*anyopaque) callconv(.c) c_int {
            const address = @intFromPtr(ptr);
            calls[@intFromBool(address == output)] += 1;
            return if (address == fail_release) 709 else 0;
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    api.registration = .{ .cudaHostRegister = Probe.pin, .cudaHostUnregister = Probe.unpin };
    const page = std.heap.pageSize();
    const words = page / @sizeOf(f32);
    const pages = try std.heap.page_allocator.alloc(f32, 3 * words);
    defer std.heap.page_allocator.free(pages);
    const x = pages[0..words];
    const y = pages[words..];
    var pins: cuda.Registration = .{};
    var d: cuda.Diagnostic = .{};
    Probe.output = @intFromPtr(y.ptr);
    Probe.fail_release = Probe.output;
    try pins.init(&api, &d, x, y, 3 * page);
    try fails(error.HostUnregisterFailed, pins.deinit());
    try std.testing.expect(pins.input == null and @intFromPtr(pins.output) == Probe.output);
    try std.testing.expect(pins.bytes == 2 * page and pins.release_status == 709);
    try fails(error.AlreadyInitialized, pins.init(&api, &d, x, y, 3 * page));
    Probe.fail_release = 0;
    try pins.deinit();
    try same(usize, &.{ 1, 2 }, &Probe.calls);

    Probe.reject_output = true;
    Probe.fail_release = @intFromPtr(x.ptr);
    try fails(error.HostUnregisterFailed, pins.init(&api, &d, x, y, 3 * page));
    try std.testing.expect(pins.output == null and @intFromPtr(pins.input) == Probe.fail_release);
    try std.testing.expect(pins.bytes == page and d.status == 709);
    try same(u8, "cudaHostUnregister(input)", d.operation);
    Probe.fail_release = 0;
    try pins.deinit();
    try std.testing.expect(pins.bytes == 0 and pins.api == null and pins.release_status == 0);
    try same(usize, &.{ 3, 2 }, &Probe.calls);
}

test "automatic replay keeps warmup data private and routes only matching transfers" {
    const Model = ml.compile(.{ .rows = 1, .cols = 2 }, &.{.{ .matmul = .{ .rows = 2, .cols = 2 } }});
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    var model = try cuda.prepare(&api, Model.plan, &.{ 2, 0, 0, 3 }, .{}, &d);
    defer model.deinit();
    var memory: ?*anyopaque = null;
    try d.runtime(api.cudaMallocHost(&memory, 4 * @sizeOf(f32)));
    defer _ = api.cudaFreeHost(memory);
    const host: *[4]f32 = @ptrCast(@alignCast(memory.?));
    const x = host[0..2];
    const y = host[2..4];
    var req = try model.request(&d);
    defer req.deinit();
    try fails(error.GraphNotCaptured, req.bindTransfers(x, y));
    try req.enableReplay();
    try std.testing.expect(!req.input_ready and !req.output_ready);
    try fails(error.OutputNotReady, req.download(y));
    try fails(error.InputNotReady, req.capture());
    try fails(error.BufferSizeMismatch, req.bindTransfers(x[0..1], y));
    try fails(error.OverlappingBuffers, req.bindTransfers(x, x));
    try req.bindTransfers(x, y);
    try fails(error.AlreadyBound, req.bindTransfers(x, y));
    x.* = .{ 1, 2 };
    try req.runSync(x, y);
    try same(f32, &.{ 2, 6 }, y);
    try fails(error.NotCompleted, req.elapsedNs());
    x.* = .{ 5, -6 };
    var other: [2]f32 = undefined;
    try req.runSync(x, &other);
    try same(f32, &.{ 10, -18 }, &other);
    try same(f32, &.{ 2, 6 }, y);
    try req.runSync(&.{ 7, 8 }, y);
    try same(f32, &.{ 14, 24 }, y);
    try req.runSync(x, y);
    try same(f32, &.{ 10, -18 }, y);
    try req.begin();
    try fails(error.RequestBusy, req.enableReplay());
    try req.enqueueHost(&.{ 3, 4 }, &other);
    try req.enqueueHost(x, y);
    try req.finish();
    _ = try req.elapsedNs();
    try same(f32, &.{ 6, 12 }, &other);
    try same(f32, &.{ 10, -18 }, y);
    try req.begin();
    try req.enqueue();
    try req.finish();
    try req.download(&other);
    try same(f32, &.{ 10, -18 }, &other);
    req.unbindTransfers();
    req.unbindTransfers();
    try std.testing.expect(req.bound_graph == null);
    try req.runSync(&.{ 0, 1 }, y);
    try same(f32, &.{ 0, 3 }, y);
}

test "explicit graph launch cannot expose the preparation warmup" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    const identity = try ml.GraphPlan(0).init(.{ .input = .{ .rows = 1, .cols = 1 }, .nodes = &.{}, .outputs = &.{0} }, .{});
    var model = try cuda.prepare(&api, identity, &.{}, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    try req.enableReplay();
    try req.begin();
    try fails(error.InputNotReady, req.enqueueReplay());
    var output = [_]f32{-1};
    try fails(error.RequestFailed, req.download(&output));
    try same(f32, &.{-1}, &output);
}

test "a graph submission failure blocks both download and reuse" {
    const Fault = struct {
        fn fail(_: ?*anyopaque, _: ?*anyopaque) callconv(.c) c_int {
            return 709;
        }
    };
    const Model = ml.compile(.{ .rows = 1, .cols = 2 }, &.{.{ .matmul = .{ .rows = 2, .cols = 1 } }});
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    var model = try cuda.prepare(&api, Model.plan, &.{ 1, 3 }, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    try req.enableReplay();
    var y: [1]f32 = undefined;
    try req.run(&.{ 2, 2 }, &y);
    try same(f32, &.{8}, &y);
    api.graphs.?.cudaGraphLaunch = Fault.fail;
    try fails(error.CudaRuntimeFailure, req.run(&.{ 1, 3 }, &y));
    try std.testing.expect(d.status == 709);
    try same(u8, "replay", d.operation);
    try fails(error.RequestFailed, req.download(&y));
    try fails(error.RequestFailed, req.runSync(&.{ 1, 3 }, &y));
    try fails(error.NotCompleted, req.elapsedNs());
}

test "replay follows new uploads through a residual and input passthrough" {
    var api = try cuda.Api.open();
    defer api.close();
    var d: cuda.Diagnostic = .{};
    errdefer std.debug.print("{any}\n", .{d});
    const plan = try ml.GraphPlan(4).init(.{
        .input = .{ .rows = 2, .cols = 2 },
        .nodes = &.{
            .{ .matmul = .{ .src = 0, .weights = .{ .rows = 2, .cols = 2 } } },
            .{ .bias = .{ .src = 1, .width = 2 } },
            .{ .relu = 2 },
            .{ .add = .{ .lhs = 3, .rhs = 0 } },
        },
        .outputs = &.{ 4, 0 },
    }, .{});
    var model = try cuda.prepare(&api, plan, &.{ 2, -1, -1, 1, 1, -2 }, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    try fails(error.InputNotReady, req.capture());
    try fails(error.NotRecording, req.enqueueReplay());
    var y: [8]f32 = undefined;
    try req.upload(&.{ 1, 2, -3, 4 });
    try req.capture();
    try fails(error.OutputNotReady, req.download(&y));
    const exec = req.graph_exec;
    try req.begin();
    try fails(error.RequestBusy, req.capture());
    try req.enqueueReplay();
    try req.finish();
    try req.download(&y);
    try same(f32, &.{ 2, 2, -3, 9, 1, 2, -3, 4 }, &y);
    try req.upload(&.{ 0, 0, 0, 0 });
    try req.capture();
    try std.testing.expectEqual(exec, req.graph_exec);
    try req.begin();
    for (0..3) |_| try req.enqueueReplay();
    try req.finish();
    try req.download(&y);
    try same(f32, &.{ 1, 0, 1, 0, 0, 0, 0, 0 }, &y);
}

test "replay of two layers is local to each request" {
    var api = try cuda.Api.open();
    defer api.close();
    var da: cuda.Diagnostic = .{};
    var db: cuda.Diagnostic = .{};
    const Model = ml.compile(.{ .rows = 2, .cols = 2 }, &.{
        .{ .matmul = .{ .rows = 2, .cols = 3 } }, .{ .bias = 3 }, .relu,
        .{ .matmul = .{ .rows = 3, .cols = 1 } }, .{ .bias = 1 },
    });
    const params = [_]f32{ 1, -1, 1, 0, 1, 2, 1, 0, -1, 2, -1, 1, 0.5 };
    var model = try cuda.prepare(&api, Model.plan, &params, .{}, &da);
    defer model.deinit();
    var a = try model.request(&da);
    defer a.deinit();
    var b = try model.request(&db);
    defer b.deinit();
    try a.upload(&.{ 1, 2, -2, 1 });
    try b.upload(&.{ -2, 1, 1, 2 });
    try a.capture();
    try b.capture();
    try a.begin();
    try a.enqueueReplay();
    try b.begin();
    try b.enqueueReplay();
    try b.finish();
    try a.finish();
    var y: [2]f32 = undefined;
    try a.download(&y);
    try same(f32, &.{ 7.5, -2.5 }, &y);
    try b.download(&y);
    try same(f32, &.{ -2.5, 7.5 }, &y);
}

test "missing CUDA graph functions leave ordinary dispatch available" {
    var api = try cuda.Api.open();
    defer api.close();
    api.graphs = null;
    var d: cuda.Diagnostic = .{};
    const identity = try ml.GraphPlan(0).init(.{ .input = .{ .rows = 1, .cols = 1 }, .nodes = &.{}, .outputs = &.{0} }, .{});
    var model = try cuda.prepare(&api, identity, &.{}, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    try req.upload(&.{42});
    try fails(error.CudaGraphsUnavailable, req.capture());
    try fails(error.CudaGraphsUnavailable, req.enableReplay());
    try req.begin();
    try req.enqueue();
    try req.finish();
    var y: [1]f32 = undefined;
    try req.download(&y);
    try same(f32, &.{42}, &y);
    try req.begin();
    try fails(error.GraphNotCaptured, req.enqueueReplay());
    try fails(error.RequestFailed, req.capture());
}

test "failed capture and instantiation release the temporary graph and allow retry" {
    const Fault = struct {
        const Handle = ?*anyopaque;
        var copy: @FieldType(cuda.Api, "cudaMemcpyAsync") = undefined;
        var destroy: *const fn (Handle) callconv(.c) c_int = undefined;
        var copies: usize = 0;
        var destroyed: usize = 0;

        fn failAfterWarmup(dst: Handle, src: ?*const anyopaque, bytes: usize, kind: c_int, stream: Handle) callconv(.c) c_int {
            copies += 1;
            if (copies == 2) return 1;
            return copy(dst, src, bytes, kind, stream);
        }

        fn noMemory(_: *Handle, _: Handle, _: c_ulonglong) callconv(.c) c_int {
            return 2;
        }

        fn countDestroy(graph: Handle) callconv(.c) c_int {
            const status = destroy(graph);
            if (status == 0) destroyed += 1;
            return status;
        }
    };
    var api = try cuda.Api.open();
    defer api.close();
    const graphs = api.graphs.?;
    var d: cuda.Diagnostic = .{};
    const identity = try ml.GraphPlan(0).init(.{ .input = .{ .rows = 1, .cols = 1 }, .nodes = &.{}, .outputs = &.{0} }, .{});
    var model = try cuda.prepare(&api, identity, &.{}, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    try req.upload(&.{42});
    Fault.destroy = graphs.cudaGraphDestroy;
    api.graphs.?.cudaGraphDestroy = Fault.countDestroy;
    Fault.copy = api.cudaMemcpyAsync;
    api.cudaMemcpyAsync = Fault.failAfterWarmup;
    try fails(error.CudaRuntimeFailure, req.capture());
    try std.testing.expectEqual(1, Fault.destroyed);
    api.cudaMemcpyAsync = Fault.copy;
    api.graphs.?.cudaGraphInstantiate = Fault.noMemory;
    try fails(error.DeviceOutOfMemory, req.capture());
    try std.testing.expectEqual(2, Fault.destroyed);
    api.graphs.?.cudaGraphInstantiate = graphs.cudaGraphInstantiate;
    try req.capture();
    try std.testing.expectEqual(3, Fault.destroyed);
    try req.begin();
    try req.enqueueReplay();
    try req.finish();
    var y: [1]f32 = undefined;
    try req.download(&y);
    try same(f32, &.{42}, &y);
}

test "staged stream replay waits once, retains optional timing and never publishes a failed result" {
    const Probe = struct {
        const H = ?*anyopaque;
        var original: *const cuda.Api = undefined;
        var launches: usize = 0;
        var records: usize = 0;
        var events: usize = 0;
        var streams: usize = 0;
        var fail_next = false;

        fn rejectCapture(_: H, _: H, _: c_uint) callconv(.c) c_int {
            return 1;
        }
        fn launch(exec: H, stream: H) callconv(.c) c_int {
            launches += 1;
            return original.graphs.?.cudaGraphLaunch(exec, stream);
        }
        fn record(event: H, stream: H) callconv(.c) c_int {
            records += 1;
            return original.cudaEventRecord(event, stream);
        }
        fn waitEvent(event: H) callconv(.c) c_int {
            events += 1;
            return original.cudaEventSynchronize(event);
        }
        fn waitStream(stream: H) callconv(.c) c_int {
            streams += 1;
            const rc = original.cudaStreamSynchronize(stream);
            if (!fail_next or rc != 0) return rc;
            // Drain the real stream first. Let abort and teardown run normally.
            fail_next = false;
            return 709;
        }
    };
    const Layer = ml.compile(.{ .rows = 1, .cols = 1 }, &.{.{ .matmul = .{ .rows = 1, .cols = 2 } }});
    const bytes = (Layer.input_len + Layer.output_len) * @sizeOf(f32);
    var api = try cuda.Api.open();
    defer api.close();
    Probe.original = &api;
    var hooks = api;
    var d: cuda.Diagnostic = .{};
    var model = try cuda.prepare(&hooks, Layer.plan, &.{ 2, -3 }, .{}, &d);
    defer model.deinit();
    var req = try model.request(&d);
    defer req.deinit();
    defer hooks = api;
    try fails(error.GraphNotCaptured, req.enableStagedStreamReplay(bytes));
    try req.enableReplay();
    hooks.graphs.?.cudaEventRecordWithFlags = Probe.rejectCapture;
    try fails(error.StagingTooLarge, req.enableStagedStreamReplay(bytes - 1));
    try req.enableStagedStreamReplay(bytes);
    try req.enableStagedStreamReplay(bytes);
    try fails(error.StagingModeMismatch, req.enableStagedReplay(bytes));
    try std.testing.expect(req.staged_graph.?.stream_wait and !req.staged_graph.?.captured_done);
    hooks.graphs.?.cudaGraphLaunch = Probe.launch;
    hooks.cudaEventRecord = Probe.record;
    hooks.cudaEventSynchronize = Probe.waitEvent;
    hooks.cudaStreamSynchronize = Probe.waitStream;

    var y: [2]f32 = undefined;
    try req.runStaged(&.{2}, &y);
    _ = try req.elapsedNs();
    try same(f32, &.{ 4, -6 }, &y);
    try std.testing.expect(Probe.launches == 1 and Probe.records == 2 and Probe.events == 1 and Probe.streams == 0);
    @memset(req.staged_graph.?.output, std.math.nan(f32));
    try req.runStagedSync(&.{-3}, &y);
    try fails(error.NotCompleted, req.elapsedNs());
    try same(f32, &.{ -6, 9 }, &y);
    try std.testing.expect(Probe.launches == 2 and Probe.records == 2 and Probe.events == 1 and Probe.streams == 1);

    Probe.fail_next = true;
    try fails(error.CudaRuntimeFailure, req.runStagedSync(&.{5}, &y));
    try same(f32, &.{ 10, -15 }, req.staged_graph.?.output);
    try same(f32, &.{ -6, 9 }, &y);
    try fails(error.RequestFailed, req.runStagedSync(&.{6}, &y));
    try fails(error.RequestFailed, req.runStaged(&.{7}, &y));
    try fails(error.RequestFailed, req.download(&y));
    try std.testing.expect(Probe.launches == 3);
}

test "guarded resident uses a rolling eight-call window and returns to local replay after 64 calls" {
    const Probe = struct {
        const H = ?*anyopaque;
        var original: *const cuda.Api = undefined;
        var expected: H = null;
        var launches: usize = 0;

        fn launch(exec: H, stream: H) callconv(.c) c_int {
            if (exec != expected) return 1;
            launches += 1;
            return original.graphs.?.cudaGraphLaunch(exec, stream);
        }
    };
    const Layer = ml.compile(.{ .rows = 1, .cols = 2 }, &.{.{ .matmul = .{ .rows = 2, .cols = 2 } }});
    var api = try cuda.Api.open();
    defer api.close();
    Probe.original = &api;
    var hooks = api;
    var d: cuda.Diagnostic = .{};
    var model = try cuda.prepare(&hooks, Layer.plan, &.{ 2, 0, 0, 3 }, .{}, &d);
    defer model.deinit();
    for ([_]bool{ false, true }) |paired| {
        var req = try model.request(&d);
        defer req.deinit();
        try req.enableReplay();
        if (paired) try req.enableTimedReplay();
        var resident: cuda.Resident(@TypeOf(req)) = .{};
        try fails(error.NotInitialized, resident.runGuarded(0));
        try resident.initBurst(&req, std.testing.io);
        defer resident.deinit();
        Probe.launches = 0;
        hooks.graphs.?.cudaGraphLaunch = Probe.launch;
        defer hooks.graphs.?.cudaGraphLaunch = api.graphs.?.cudaGraphLaunch;

        // At call 9, the first slow call has aged out. Call 10 makes five
        // in the last eight. Even a zero limit during recovery cannot rearm it.
        var slow: usize = 0;
        for (1..76) |i| {
            const recovering = i > 10 and i <= 74;
            const force = i % 2 == 1 or i >= 10;
            if (force and !recovering) slow += 1;
            Probe.expected = if (paired and !recovering) req.timed_exec else req.graph_exec;
            const v: f32 = @floatFromInt(i);
            try req.upload(&.{ v, -v });
            try resident.runGuarded(if (force) 0 else std.math.maxInt(u64));
            _ = try req.elapsedNs();
            var y: [2]f32 = undefined;
            try req.download(&y);
            try same(f32, &.{ v * 2, -v * 3 }, &y);
            try std.testing.expectEqual(i, Probe.launches);
            const recovered = @min(i -| 10, 64);
            try std.testing.expect(resident.guard.local_calls == i - recovered);
            try std.testing.expect(resident.guard.slow_calls == slow);
            try std.testing.expect(resident.guard.trips == @intFromBool(i >= 10));
            try std.testing.expect(resident.guard.recovery_calls == recovered);
            try std.testing.expect(resident.guard.remaining == (if (i < 10) 0 else 64 - recovered));
            try std.testing.expect(resident.stats.local_calls + resident.stats.worker_calls == recovered);
        }
    }
}
