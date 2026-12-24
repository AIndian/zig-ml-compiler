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

test "calibration rejects a bad intermediate block before it can be hidden by later predictions" {
    const Fault = struct {
        threadlocal var original: *const cuda.Api = undefined;
        threadlocal var downloads: usize = 0;
        fn copy(dst: ?*anyopaque, src: ?*const anyopaque, bytes: usize, kind: c_int, stream: ?*anyopaque) callconv(.c) c_int {
            const rc = original.cudaMemcpyAsync(dst, src, bytes, kind, stream);
            if (rc != 0 or kind != 2) return rc;
            downloads += 1;
            if (downloads == 15) {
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
    Fault.downloads = 0;
    local.cudaMemcpyAsync = Fault.copy;
    const Auto = cuda.Auto(Model);
    var cache: Auto.Cache = .{};
    var runner: Auto = .{};
    defer runner.deinit();
    try runner.init(std.testing.io, &local, &params, &x, &cache, .{});
    try expect(Fault.downloads == 15);
    try expect(runner.decision.reason == .invalid_output and runner.decision.device == .cpu);
    try expect(cache.key == null and runner.request == null);
    var scratch: [Model.scratch_len]f32 = undefined;
    var y: [2]f32 = undefined;
    try runner.run(&x, &scratch, &y);
    try same(f32, &answer, &y);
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
