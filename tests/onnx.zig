const std = @import("std");
const ml = @import("ml");
const onnx = ml.onnx;
const expect = std.testing.expect;
const expectError = std.testing.expectError;
const demo = @embedFile("models/demo.onnx");
const residual = @embedFile("models/residual.onnx");
const gemm = @embedFile("models/gemm.onnx");

fn verify(data: []const u8, x: []const f32, expected: []const f32) !void {
    const alloc = std.testing.allocator;
    const bytes = try alloc.dupe(u8, data);
    defer alloc.free(bytes);
    var model = try onnx.load(alloc, bytes);
    defer model.deinit();
    @memset(bytes, 0);
    var scratch: [16]f32 = undefined;
    var output: [8]f32 = undefined;
    const y = output[0..expected.len];
    try model.plan.run(x, model.params, &scratch, y);
    try std.testing.expectEqualSlices(f32, expected, y);
}

test "raw parameters survive release of model bytes, and the original fusion applies" {
    try verify(demo, &.{ 1, 2, -2, 1 }, &.{ 7.5, -2.5 });
    var model = try onnx.load(std.testing.allocator, demo);
    defer model.deinit();
    try expect(model.plan.kernel_count == 2 and model.plan.scratch_len == 6);
    try expect(model.params.len == 13);
}

test "Gemm transposes constant B, scales alpha and beta, and broadcasts a packed row" {
    try verify(gemm, &.{ 1, 2, 3, -1, 0, 2 }, &.{ 1.5, -6, 3, 1, 2, -4, 4, -0.5 });
}

test "Gemm multiplies the final sum by alpha before adding bias" {
    // Pre-rounding [3, 4, 7] times 0.1 can lose cancellation by 0.0625.
    var bytes = gemm.*;
    try replace(&bytes, "alpha\x15\x00\x00\x00\xbf", "alpha\x15\xcd\xcc\xcc\x3d");
    try replace(&bytes, "\x00\x00\x80?\x00\x00\x00\x00\x00\x00\x80\xbf", "\x00\x00\x40\x40\x00\x00\x80\x40\x00\x00\xe0\x40");
    var model = try onnx.load(std.testing.allocator, &bytes);
    defer model.deinit();
    const x = [_]f32{ 1048576, 1048576, -1048576, 0, 0, 0 };
    var y: [8]f32 = undefined;
    try model.plan.run(&x, model.params, &.{}, &y);
    try expect(y[0] == 0.5);
    if (ml.cuda != void) {
        var api = try ml.cuda.Api.open();
        defer api.close();
        var d: ml.cuda.Diagnostic = .{};
        var gpu = try ml.cuda.prepare(&api, model.plan, model.params, .{}, &d);
        defer gpu.deinit();
        var req = try gpu.request(&d);
        defer req.deinit();
        @memset(&y, std.math.nan(f32));
        try req.run(&x, &y);
        try expect(y[0] == 0.5);
    }
}

test "residual Add preserves export order and accepts a constant on either side" {
    const expected = [_]f32{ 2, 2, -3, 9, 1, 0, 0, 5 };
    try verify(residual, &.{ 1, 2, -3, 4 }, &expected);
    var reversed = residual.*;
    try replace(&reversed, "\x0a\x07product\x0a\x01b", "\x0a\x01b\x0a\x07product");
    try verify(&reversed, &.{ 1, 2, -3, 4 }, &expected);
}

// Patch equal-length protobuf fragments to isolate a single semantic change.
fn replace(buf: []u8, before: []const u8, after: []const u8) !void {
    try expect(before.len == after.len);
    const i = std.mem.indexOf(u8, buf, before) orelse return error.FixtureChanged;
    @memcpy(buf[i..][0..before.len], after);
}

fn reject(data: []const u8, before: []const u8, after: []const u8, err: anyerror) !void {
    var storage: [512]u8 = undefined;
    const bytes = storage[0..data.len];
    @memcpy(bytes, data);
    try replace(bytes, before, after);
    try expectError(err, onnx.load(std.testing.allocator, bytes));
}

test "old artifacts, unsupported operations, attributes and dynamic shapes fail explicitly" {
    try reject(demo, "\x08\x09", "\x08\x08", error.UnsupportedIrVersion);
    try reject(demo, "\x10\x0d", "\x10\x0c", error.UnsupportedOpset);
    try reject(demo, "Relu", "Tanh", error.UnsupportedOperator);
    try reject(gemm, "transA\x18\x00", "transA\x18\x01", error.UnsupportedTransA);
    try reject(gemm, "transB\x18\x01", "transB\x18\x02", error.InvalidTranspose);
    try reject(gemm, "transB\x18\x01", "transA\x18\x01", error.DuplicateAttribute);
    try reject(gemm, "alpha", "gamma", error.UnsupportedAttribute);
    try reject(gemm, "alpha\x15\x00\x00\x00\xbf", "alpha\x15\x00\x00\x80\x7f", error.NonFiniteScale);
    try reject(demo, "\x0a\x02\x08\x02", "\x0a\x02\x12\x00", error.DynamicDimension);
    try reject(demo, "\x0a\x02\x08\x02", "\x0a\x02\x08\x00", error.DimensionLimit);
    try reject(demo, "\x0a\x02\x08\x01", "\x0a\x02\x08\x02", error.OutputShapeMismatch);
    try reject(demo, "\x0c\x08\x01\x12\x08", "\x0c\x08\x0a\x12\x08", error.UnsupportedType);
}

test "bad graph names, weight lengths, external data and illegal broadcasts are rejected" {
    try reject(demo, "\x12\x01z", "\x12\x01x", error.DuplicateName);
    try reject(demo, "\x0a\x01z", "\x0a\x01y", error.UnknownTensor);
    try reject(demo, "w1J\x18", "w1j\x18", error.ExternalDataDisabled);
    try reject(demo, "\x08\x02\x08\x03\x10\x01", "\x08\x02\x08\x04\x10\x01", error.TensorDataLength);
    try reject(gemm, "\x08\x01\x08\x04\x10\x01", "\x08\x02\x08\x02\x10\x01", error.UnsupportedBroadcast);
    try reject(gemm, "transB\x18\x01", "transB\x18\x00", error.MatmulShapeMismatch);
    try reject(demo, "w1J\x18\x00\x00\x80?", "w1J\x18\x00\x00\xc0\x7f", error.NonFiniteWeight);
}

test "preflight applies caller limits before allocation, including scratch and parameters" {
    var fail = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    try expectError(error.FileTooLarge, onnx.loadBounded(fail.allocator(), demo, .{ .file_bytes = demo.len - 1 }));
    try expectError(error.MemoryLimit, onnx.loadBounded(fail.allocator(), demo, .{ .tensor_bytes = 99 }));
    try expect(!fail.has_induced_failure);
    try expectError(error.OutOfMemory, onnx.loadBounded(fail.allocator(), demo, .{ .tensor_bytes = 100 }));
    try expect(fail.has_induced_failure);
}

test "bounded graph tables reject excess entries before resolving names" {
    // Take one complete node, initializer or output from the demo. A full
    // table must reject the next entry before semantic processing begins.
    const cases = [_]struct { prefix: []const u8, count: usize, err: anyerror }{
        .{ .prefix = "\x0a\x14\x0a\x01x", .count = 129, .err = error.NodeLimit },
        .{ .prefix = "\x2a\x24\x08\x02", .count = 129, .err = error.InitializerLimit },
        .{ .prefix = "\x62\x13\x0a", .count = 17, .err = error.OutputLimit },
    };
    for (cases) |case| {
        const i = std.mem.indexOf(u8, demo, case.prefix) orelse return error.FixtureChanged;
        const field = demo[i..][0 .. 2 + demo[i + 1]];
        var buffer: [8192]u8 = undefined;
        const n = case.count * field.len;
        @memcpy(buffer[0..3], "\x08\x09\x3a");
        buffer[3] = @intCast(128 + n % 128);
        buffer[4] = @intCast(n / 128);
        for (0..case.count) |j| @memcpy(buffer[5 + j * field.len ..][0..field.len], field);
        @memcpy(buffer[5 + n ..][0..4], "\x42\x02\x10\x0d");
        try expectError(case.err, onnx.load(std.testing.allocator, buffer[0 .. 9 + n]));
    }
}

test "every truncated demo prefix and invalid wire data fail without leaks" {
    const alloc = std.testing.allocator;
    for (0..demo.len) |n| {
        if (onnx.load(alloc, demo[0..n])) |m| {
            var model = m;
            model.deinit();
            return error.AcceptedTruncation;
        } else |_| {}
    }
    try expectError(error.DuplicateField, onnx.load(alloc, demo ++ "\x08\x09"));
    try expectError(error.InvalidVarint, onnx.load(alloc, "\x08" ++ "\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff"));
    try expectError(error.TruncatedField, onnx.load(alloc, "\x3a" ++ "\xff\xff\xff\xff\xff\xff\xff\xff\xff" ++ "\x01"));
    try expectError(error.InvalidTag, onnx.load(alloc, "\x00"));
    try expectError(error.UnsupportedWireType, onnx.load(alloc, "\x0b"));
    try expectError(error.WrongWireType, onnx.load(alloc, "\x0a\x00"));
}

test "4096 deterministic random strings and mutated fixtures stay inside a fixed allocator" {
    var rng = std.Random.DefaultPrng.init(0x50_13_09);
    const random = rng.random();
    var bytes: [512]u8 = undefined;
    var memory: [2048]u8 align(16) = undefined;
    var accepted: usize = 0;
    for (0..4096) |trial| {
        const len = if (trial % 2 == 0) blk: {
            const n = random.uintLessThan(usize, bytes.len + 1);
            random.bytes(bytes[0..n]);
            break :blk n;
        } else blk: {
            const fixtures = [_][]const u8{ demo, residual, gemm };
            const src = fixtures[trial % fixtures.len];
            @memcpy(bytes[0..src.len], src);
            const flips = 1 + random.uintLessThan(usize, 5);
            for (0..flips) |_| bytes[random.uintLessThan(usize, src.len)] ^= @as(u8, 1) << random.int(u3);
            break :blk src.len;
        };
        var arena = std.heap.FixedBufferAllocator.init(&memory);
        var model = onnx.loadBounded(arena.allocator(), bytes[0..len], .{
            .file_bytes = bytes.len,
            .tensor_bytes = memory.len,
        }) catch continue;
        defer model.deinit();
        accepted += 1;
        const p = &model.plan;
        try expect(4 * (p.input_len + p.output_len + p.param_len + p.scratch_len) <= memory.len);
        try expect(p.param_len == model.params.len);
    }
    // Some mutations change only a weight, and thus remain valid models.
    try expect(accepted > 0 and accepted < 2048);
}
