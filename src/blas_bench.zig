//! One-thread Linux comparison. Only this benchmark loads OpenBLAS.
//! Usage: blas-bench /absolute/path/to/libopenblas.so.0 ROUND
const std = @import("std");
const builtin = @import("builtin");
const ml = @import("ml");
const clock = std.Io.Clock.awake;
const ref = @import("bench_reference.zig");
const iterations = 1000;
const warmups = 20;
const shapes = [_][3]usize{ .{ 16, 128, 128 }, .{ 128, 128, 128 }, .{ 1024, 128, 128 }, .{ 256, 512, 512 } };
const Mode = enum { zig, openblas };
const Sgemm = *const fn (c_int, c_int, c_int, c_int, c_int, c_int, f32, [*]const f32, c_int, [*]const f32, c_int, f32, [*]f32, c_int) callconv(.c) void;
const row_major = 101;
const no_transpose = 111;

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedOpenBlasPathAndRound;
    const round = try std.fmt.parseInt(usize, args[2], 10);
    var library = try std.DynLib.open(args[1]);
    defer library.close();
    const get_config = library.lookup(*const fn () callconv(.c) [*:0]const u8, "openblas_get_config") orelse return error.MissingOpenBlasConfig;
    const config = std.mem.span(get_config());
    if (std.mem.find(u8, config, "USE64BITINT") != null) return error.ExpectedLP64;
    const set_threads = library.lookup(*const fn (c_int) callconv(.c) void, "openblas_set_num_threads") orelse return error.MissingThreadControl;
    const threads = library.lookup(*const fn () callconv(.c) c_int, "openblas_get_num_threads") orelse return error.MissingThreadCount;
    const sgemm = library.lookup(Sgemm, "cblas_sgemm") orelse return error.MissingSgemm;
    set_threads(1);
    if (threads() != 1) return error.ExpectedSingleThread;

    var buffer: [8192]u8 = undefined;
    var out: std.Io.File.Writer = .init(.stdout(), init.io, &buffer);
    for (0..shapes.len) |i| {
        const index = (round % shapes.len + i) % shapes.len;
        inline for (shapes, 0..) |shape, j| {
            if (index == j) try measure(shape, (round % 2 + j) % 2 == 0, sgemm, config, init.io, &out.interface);
        }
    }
    try out.interface.flush();
}

fn measure(comptime shape: [3]usize, zig_first: bool, sgemm: Sgemm, config: []const u8, io: std.Io, writer: *std.Io.Writer) !void {
    const m, const k, const n = shape;
    const Model = ml.compile(.{ .rows = m, .cols = k }, &.{
        .{ .matmul = .{ .rows = k, .cols = n } }, .{ .bias = n }, .relu,
    });
    const alloc = std.heap.page_allocator;
    const x = try alloc.create([Model.input_len]f32);
    defer alloc.destroy(x);
    const params = try alloc.create([Model.param_len]f32);
    defer alloc.destroy(params);
    const y = try alloc.create([Model.output_len]f32);
    defer alloc.destroy(y);
    var scratch: [Model.scratch_len]f32 = undefined;
    for (x, 0..) |*a, i| a.* = (@as(f32, @floatFromInt(i % 31)) - 15) / 16;
    for (params, 0..) |*a, i| a.* = (@as(f32, @floatFromInt(i % 17)) - 8) / 64;
    std.mem.doNotOptimizeAway(params);

    const expected = ref.reference(k, n);
    const order: [2]Mode = if (zig_first) .{ .zig, .openblas } else .{ .openblas, .zig };
    var samples: [2][iterations]u64 = undefined;
    var checksum: f64 = 0;
    for (order) |mode| switch (mode) {
        inline else => |backend| {
            @memset(y, std.math.nan(f32));
            for (0..warmups + iterations) |i| {
                const start = clock.now(io);
                std.mem.doNotOptimizeAway(x);
                if (backend == .zig) {
                    Model.run(x, params, &scratch, y);
                } else {
                    sgemm(row_major, no_transpose, no_transpose, m, n, k, 1, x, k, params, n, 0, y, n);
                    // SGEMM has no fused bias and ReLU, so include them in the timer.
                    for (y, 0..) |*v, j| v.* = @max(v.* + params[k * n + j % n], 0);
                }
                std.mem.doNotOptimizeAway(y);
                const ns = start.durationTo(clock.now(io)).toNanoseconds();
                if (i >= warmups) samples[@backingInt(backend)][i - warmups] = @intCast(ns);
            }
            checksum = try ref.verify(y, n, &expected);
        },
    };
    try std.json.Stringify.value(.{
        .shape = shape,
        .order = order,
        .zig = builtin.zig_version_string,
        .optimize = @tagName(builtin.mode),
        .lanes = std.simd.suggestVectorLength(f32) orelse 4,
        .openblas_config = config,
        .threads = 1,
        .precision = "f32",
        .warmups = warmups,
        .verified_elements = y.len,
        .checksum = checksum,
        .zig_ns = &samples[@backingInt(Mode.zig)],
        .openblas_ns = &samples[@backingInt(Mode.openblas)],
    }, .{}, writer);
    try writer.writeByte('\n');
}
