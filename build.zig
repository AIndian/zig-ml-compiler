const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const cuda = b.option(bool, "cuda", "Enable the optional CUDA 13 backend") orelse false;
    const config = b.addOptions();
    config.addOption(bool, "cuda", cuda);
    const ml = b.addModule("ml", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = if (cuda and target.result.os.tag == .linux) true else null,
    });
    ml.addOptions("build_options", config);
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

    const imports: []const std.Build.Module.Import = &.{.{ .name = "ml", .module = ml }};
    const onnx_tests = b.createModule(.{
        .root_source_file = b.path("tests/onnx.zig"),
        .target = target,
        .optimize = optimize,
        .imports = imports,
    });
    tests.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = onnx_tests })).step);

    const abi = b.createModule(.{
        .root_source_file = b.path("src/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = imports,
    });
    abi.addAnonymousImport("demo", .{ .root_source_file = b.path("tests/models/demo.onnx") });
    const abi_test = b.addRunArtifact(b.addTest(.{ .root_module = abi }));
    tests.dependOn(&abi_test.step);
    b.step("abi-test", "Test the versioned C interface").dependOn(&abi_test.step);
    const library = b.addLibrary(.{ .name = "zig_ml", .linkage = .dynamic, .root_module = abi });
    const install = b.step("deploy", "Install the shared library, header and inference examples");
    install.dependOn(&b.addInstallArtifact(library, .{}).step);
    install.dependOn(&b.addInstallHeaderFile(b.path("include/zig_ml.h"), "zig_ml.h").step);
    const caller = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
    caller.addIncludePath(b.path("include"));
    caller.addCSourceFile(.{ .file = b.path("examples/infer.c"), .flags = &.{"-std=c11"} });
    caller.linkLibrary(library);
    if (target.result.os.tag == .linux) caller.addRPathSpecial("$ORIGIN/../lib");
    const c_example = b.addExecutable(.{ .name = "infer", .root_module = caller });
    install.dependOn(&b.addInstallArtifact(c_example, .{}).step);
    const zig_example = b.addExecutable(.{ .name = "infer-zig", .root_module = b.createModule(.{
        .root_source_file = b.path("examples/infer.zig"),
        .target = target,
        .optimize = optimize,
        .imports = imports,
    }) });
    install.dependOn(&b.addInstallArtifact(zig_example, .{}).step);

    // CI compiles the optional code without a toolkit. Only cuda-test and
    // the CUDA executables require a driver and a real GPU at run time.
    const check = if (cuda) b.step("cuda-check", "Compile CUDA tests, demo and benchmarks without running them") else null;
    if (check) |compile_only| {
        compile_only.dependOn(&library.step);
        const suite = b.addTest(.{ .name = "cuda-tests", .root_module = b.createModule(.{
            .root_source_file = b.path("tests/cuda.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "ml", .module = ml }},
        }) });
        compile_only.dependOn(&suite.step);
        b.step("cuda-test-bin", "Install the GPU test binary for Compute Sanitizer")
            .dependOn(&b.addInstallArtifact(suite, .{ .dest_dir = .{ .override = .bin } }).step);
        const gpu_tests = b.step("cuda-test", "Run CUDA integration tests on a real device");
        gpu_tests.dependOn(&b.addRunArtifact(suite).step);
        tests.dependOn(gpu_tests);
    }
    if (target.result.os.tag == .linux) {
        const blas = b.addExecutable(.{ .name = "blas-bench", .root_module = b.createModule(.{
            .root_source_file = b.path("src/blas_bench.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "ml", .module = ml }},
        }) });
        b.step("blas-bench-bin", "Install Linux single-threaded OpenBLAS comparison")
            .dependOn(&b.addInstallArtifact(blas, .{}).step);
    }
    const Program = struct { source: []const u8, name: []const u8, step: []const u8, help: []const u8, gpu: bool = false };
    for ([_]Program{
        .{ .source = "src/main.zig", .name = "ml-demo", .step = "run", .help = "Run the two-layer example" },
        .{ .source = "src/inspect.zig", .name = "ml-plan", .step = "plan", .help = "Print residual and branching execution plans" },
        .{ .source = "src/bench.zig", .name = "ml-bench", .step = "bench", .help = "Time a fused dense layer" },
        .{ .source = "src/graph_bench.zig", .name = "graph-bench", .step = "graph-bench", .help = "Time residual execution" },
        .{ .source = "src/stress.zig", .name = "stress", .step = "stress", .help = "Run checked CPU and concurrent GPU requests for a duration", .gpu = true },
        .{ .source = "src/qualify.zig", .name = "qualify", .step = "qualify", .help = "Measure roadmap workloads and direct cuBLASLt controls", .gpu = true },
        .{ .source = "src/replay_pairs.zig", .name = "replay-pairs", .step = "replay-pairs", .help = "Compare alternating CUDA graph and ordinary dispatch blocks", .gpu = true },
        .{ .source = "src/auto_pairs.zig", .name = "auto-pairs", .step = "auto-pairs", .help = "Compare cached CPU dispatch with full and compact weights", .gpu = true },
        .{ .source = "src/recovery.zig", .name = "recovery", .step = "recovery", .help = "Check a worker during simulated device loss or recovery", .gpu = true },
        .{ .source = "src/cuda_demo.zig", .name = "cuda-demo", .step = "cuda-run", .help = "Run the two-layer CUDA example", .gpu = true },
        .{ .source = "src/cuda_bench.zig", .name = "cuda-bench", .step = "cuda-bench", .help = "Time CPU and CUDA execution", .gpu = true },
        .{ .source = "src/accuracy.zig", .name = "accuracy", .step = "accuracy", .help = "Evaluate a packed classifier fixture", .gpu = true },
        .{ .source = "src/tune_bench.zig", .name = "tune-bench", .step = "tune-bench", .help = "Compare graph replay, precision and device selection", .gpu = true },
    }) |program| {
        if (program.gpu and !cuda) continue;
        const exe = b.addExecutable(.{
            .name = program.name,
            .root_module = b.createModule(.{
                .root_source_file = b.path(program.source),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "ml", .module = ml }},
            }),
        });
        if (program.gpu) check.?.dependOn(&exe.step);
        const run = b.addRunArtifact(exe);
        run.addPassthruArgs();
        b.step(program.step, program.help).dependOn(&run.step);
        if (std.mem.eql(u8, program.step, "run")) {
            b.installArtifact(exe);
        } else if (program.gpu or std.mem.endsWith(u8, program.step, "bench")) {
            b.step(b.fmt("{s}-bin", .{program.step}), "Install benchmark for repeated runs")
                .dependOn(&b.addInstallArtifact(exe, .{}).step);
        }
    }
}
