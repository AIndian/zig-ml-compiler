const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const ml = b.addModule("ml", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    const tests = b.step("test", "Run compiler, kernel and graph tests");
    tests.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ml })).step);

    for ([_][]const u8{ "tests/reference.zig", "tests/graph.zig", "tests/schedule.zig" }) |file| {
        const suite = b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path(file),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "ml", .module = ml }},
        }) });
        tests.dependOn(&b.addRunArtifact(suite).step);
    }

    const Program = struct { source: []const u8, name: []const u8, step: []const u8, help: []const u8 };
    for ([_]Program{
        .{ .source = "src/main.zig", .name = "ml-demo", .step = "run", .help = "Run the two-layer example" },
        .{ .source = "src/inspect.zig", .name = "ml-plan", .step = "plan", .help = "Print residual and branching execution plans" },
        .{ .source = "src/bench.zig", .name = "ml-bench", .step = "bench", .help = "Time a fused dense layer" },
        .{ .source = "src/graph_bench.zig", .name = "graph-bench", .step = "graph-bench", .help = "Time residual execution" },
    }) |program| {
        const exe = b.addExecutable(.{
            .name = program.name,
            .root_module = b.createModule(.{
                .root_source_file = b.path(program.source),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "ml", .module = ml }},
            }),
        });
        const run = b.addRunArtifact(exe);
        run.addPassthruArgs();
        b.step(program.step, program.help).dependOn(&run.step);
        if (std.mem.eql(u8, program.step, "run")) {
            b.installArtifact(exe);
        } else if (std.mem.endsWith(u8, program.step, "bench")) {
            b.step(b.fmt("{s}-bin", .{program.step}), "Install benchmark for repeated runs")
                .dependOn(&b.addInstallArtifact(exe, .{}).step);
        }
    }
}
