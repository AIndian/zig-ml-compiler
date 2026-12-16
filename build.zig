const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const ml = b.addModule("ml", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const tests = b.addTest(.{ .root_module = ml });
    b.step("test", "Run compiler and kernel tests").dependOn(&b.addRunArtifact(tests).step);

    const demo = b.addExecutable(.{
        .name = "ml-demo",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "ml", .module = ml }},
        }),
    });
    b.installArtifact(demo);
    b.step("run", "Run the two-layer example").dependOn(&b.addRunArtifact(demo).step);

    const bench = b.addExecutable(.{
        .name = "ml-bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "ml", .module = ml }},
        }),
    });
    b.step("bench", "Time a fused dense layer").dependOn(&b.addRunArtifact(bench).step);
}
