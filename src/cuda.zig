//! Opt-in CUDA execution for a verified static or runtime GraphPlan.
//! Ownership order is Api -> prepared model -> one request per stream.
//! Keep parents alive and at stable addresses until all children are closed.
const std = @import("std");
const abi = @import("cuda/abi.zig");
const ctx = @import("cuda/context.zig");
const Gemm = @import("cuda/gemm.zig").Gemm;
const request_mod = @import("cuda/request.zig");
const Handle = abi.Handle;

pub const Api = abi.Api;
pub const Diagnostic = ctx.Diagnostic;
pub const probe = ctx.probe;
pub const DeviceBuffer = request_mod.DeviceBuffer;
pub const Registration = @import("cuda/registration.zig").Registration;
pub const Resident = @import("cuda/resident.zig").Resident;
pub const Auto = @import("cuda/auto.zig").Auto;
pub const AutoOptions = @import("cuda/auto.zig").Options;

pub const Precision = enum { fp32, fp16 };
pub const Options = struct {
    /// Measure a bounded set of cuBLASLt algorithms during preparation.
    tune: bool = false,
    /// Also compare single-call p95 for algorithms within 5% of the
    /// fastest grouped median. Implies tune and adds preparation work.
    tune_latency: bool = false,
    /// Let latency tuning try shape-specific FP32 partial products when workspace fits.
    split_k: bool = true,
    /// Only the product operands change precision. Bias and results stay f32.
    precision: Precision = .fp32,
    /// Maximum additional cuBLASLt bytes per concurrent request.
    workspace_limit: usize = 8 * 1024 * 1024,
    /// Set false to exercise separate bias and ReLU even on capable hardware.
    fuse: bool = true,
    /// Use the packed FP32 kernel through batch 256 (64 for residuals).
    dense128: bool = true,
    /// Also allow the packed kernel to add the original input after ReLU.
    residual128: bool = true,
    /// Use one FP32 block for ReLU(XW + b) with M <= 32 and K, N <= 16.
    tiny: bool = false,
};

// Keep the direct dense kernel free of extra loads, launch arguments and
// runtime branches. The PTX comments mark the residual-only instructions.
const dense128_ptx = @embedFile("cuda/dense128.ptx");
const residual128_ptx = blk: {
    @setEvalBranchQuota(50_000);
    var source = dense128_ptx.*;
    const count = std.mem.replace(u8, dense128_ptx, "//+ ", "    ", &source);
    if (count != 3) @compileError("expected a residual address, load and add in dense128.ptx");
    break :blk source;
};

// The packed layout is private to the whole model. Limit it to a single
// fused product so no other operation can interpret its weights as row-major.
fn prepareDense128(model: anytype, options: Options, d: *Diagnostic) !bool {
    const p = &model.plan;
    if (p.steps.len == 0 or p.kernel_count == 0 or p.kernel_count > 2 or !options.dense128 or options.tune or options.tune_latency or
        !options.fuse or options.precision != .fp32 or p.tensors[0].output_offset != null) return false;
    const step = p.steps[0];
    if (step.kind != .matmul or step.lhs != 0 or step.weights != 0 or step.bias != 128 * 128 or
        !step.relu or step.alpha != 1 or p.param_len != 128 * 129) return false;
    const residual = p.kernel_count == 2;
    if (residual) {
        if (p.steps.len < 2 or !options.residual128 or p.tensors[step.result].output_offset != null) return false;
        const add = p.steps[1];
        if (add.kind != .add or add.relu or add.alpha != 1 or add.bias != null or
            p.tensors[add.result].output_offset != 0) return false;
        if (!(add.lhs == step.result and add.rhs == 0) and
            !(add.lhs == 0 and add.rhs == step.result)) return false;
    }
    d.select(p, 0);
    if (d.k != 128 or d.n != 128 or d.m > 256 or (residual and d.m > 64)) return false;

    const kernel = (try loadKernel(model, d, if (residual) &residual128_ptx else dense128_ptx, "dense128")) orelse return false;
    model.products[0] = .{ .dense128_fn = kernel, .rows = @intCast(d.m), .fused = true };
    model.fused_count = 1;
    return true;
}

fn prepareTiny(model: anytype, options: Options, d: *Diagnostic) !bool {
    const p = &model.plan;
    if (p.steps.len == 0 or !options.tiny or !options.fuse or options.tune or options.tune_latency or
        options.precision != .fp32 or !p.chain or p.kernel_count != 1) return false;
    const step = p.steps[0];
    if (step.kind != .matmul or step.lhs != 0 or step.weights != 0 or step.alpha != 1 or !step.relu) return false;
    d.select(p, 0);
    // The kernel reads bias immediately after the unmodified row-major weights.
    if (d.m > 32 or d.k > 16 or d.n > 16 or step.bias != d.k * d.n or p.param_len != (d.k + 1) * d.n) return false;
    const kernel = (try loadKernel(model, d, @embedFile("cuda/tiny.ptx"), "tiny")) orelse return false;
    model.products[0] = .{
        .tiny_fn = kernel,
        .rows = @intCast(d.m),
        .inner = @intCast(d.k),
        .cols = @intCast(d.n),
        .fused = true,
    };
    model.fused_count = 1;
    return true;
}

// A system without PTX compilation can still execute a library product.
// Decide before packing. Other driver errors must reach the caller.
fn loadKernel(model: anytype, d: *Diagnostic, source: *const anyopaque, name: [*:0]const u8) !Handle {
    const api = model.api;
    var module: Handle = null;
    const rc = api.cuModuleLoadData(&module, source);
    switch (rc) {
        abi.CUDA_ERROR_NO_BINARY_FOR_GPU,
        abi.CUDA_ERROR_JIT_COMPILER_NOT_FOUND,
        abi.CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
        abi.CUDA_ERROR_JIT_COMPILATION_DISABLED,
        => return null,
        else => try d.driver(rc),
    }
    model.module = module;
    var kernel: Handle = null;
    try d.driver(api.cuModuleGetFunction(&kernel, module, name));
    return kernel orelse error.CudaDriverFailure;
}

// Output order is [feature group][column tile][lane][four adjacent features].
// The final 128 bias values in the copy remain in their original order.
fn packDense128(dst: []f32, src: []const f32) void {
    for (0..4) |group| {
        for (0..32) |tile| {
            for (0..32) |lane| {
                const k = group * 32 + (lane / 4) * 4;
                const col = tile * 4 + lane % 4;
                const base = ((group * 32 + tile) * 32 + lane) * 4;
                for (0..4) |j| dst[base + j] = src[(k + j) * 128 + col];
            }
        }
    }
}

/// Preparation snapshots the schedule and uploads parameters exactly once.
/// The caller can release both host inputs after this function returns.
pub fn prepare(api: *const Api, plan: anytype, params: []const f32, options: Options, d: *Diagnostic) !Prepared(@TypeOf(plan)) {
    d.* = .{};
    if (params.len != plan.param_len) return error.BufferSizeMismatch;
    var model: Prepared(@TypeOf(plan)) = .{
        .api = api,
        .plan = plan,
        .info = try probe(api, d),
        .weights_bytes = params.len * 4,
        .precision = options.precision,
    };
    errdefer model.deinit();
    d.operation = "prepare";
    // Initialize this device's primary context before cuBLASLt queries it.
    // cudaGetDevice and capability queries alone can leave it uninitialized.
    try d.runtime(api.cudaSetDevice(model.info.device));
    const dense128 = try prepareDense128(&model, options, d);
    const tiny = try prepareTiny(&model, options, d);
    if (!dense128 and !tiny) try d.lt(api.cublasLtCreate(&model.lt));
    model.weights = try d.allocate(api, model.weights_bytes);
    if (model.weights != null) {
        var stream: Handle = null;
        try d.runtime(api.cudaStreamCreateWithFlags(&stream, abi.cudaStreamNonBlocking));
        defer _ = api.cudaStreamDestroy(stream);
        // Preserve all original parameter offsets, including those of f32
        // biases. Each half matrix uses the first half of its original slot.
        const packed_params = if (dense128 or options.precision == .fp16) try std.heap.page_allocator.dupe(f32, params) else null;
        defer if (packed_params) |p| std.heap.page_allocator.free(p);
        if (dense128) {
            packDense128(packed_params.?, params);
        } else if (packed_params) |p| {
            for (plan.steps[0..plan.kernel_count]) |step| {
                const off = step.weights orelse continue;
                const len = plan.tensors[step.lhs].shape.cols * plan.tensors[step.result].shape.cols;
                const half: [*]f16 = @ptrCast(p[off..].ptr);
                for (params[off..][0..len], 0..) |value, j| {
                    if (!std.math.isFinite(value) or @abs(value) > 65504) return error.HalfWeightOutOfRange;
                    half[j] = @floatCast(value);
                }
            }
        }
        const upload: []const f32 = packed_params orelse params;
        try d.runtime(api.cudaMemcpyAsync(model.weights, upload.ptr, model.weights_bytes, abi.cudaMemcpyHostToDevice, stream));
        try d.runtime(api.cudaStreamSynchronize(stream));
    }
    if (dense128 or tiny or plan.steps.len == 0) return model;
    for (plan.steps[0..plan.kernel_count], 0..) |step, i| {
        d.select(&plan, i);
        if (@max(d.m, d.n, d.k) > std.math.maxInt(i32) or plan.slots[step.result].len > std.math.maxInt(u32))
            return error.UnsupportedDimensions;
        if (step.kind == .matmul) {
            if (options.precision == .fp16) {
                const elements = plan.tensors[step.lhs].len;
                if (elements > std.math.maxInt(u32)) return error.UnsupportedDimensions;
                model.cast_bytes = @max(model.cast_bytes, elements * 2);
                if (model.cast_module == null) {
                    try d.driver(api.cuModuleLoadData(&model.cast_module, @embedFile("cuda/cast.ptx")));
                    try d.driver(api.cuModuleGetFunction(&model.cast_fn, model.cast_module, "narrow"));
                }
            }
            const g = try Gemm.init(api, model.lt, d, model.weights, &plan, options);
            model.products[i] = g;
            model.workspace_bytes = @max(model.workspace_bytes, g.workspace);
            if (g.fused) model.fused_count += 1;
            if (g.fused or (step.alpha == 1 and step.bias == null and !step.relu)) continue;
        }
        if (model.module == null) {
            try d.driver(api.cuModuleLoadData(&model.module, @embedFile("cuda/pointwise.ptx")));
            try d.driver(api.cuModuleGetFunction(&model.pointwise, model.module, "pointwise"));
        }
    }
    return model;
}

pub fn Prepared(comptime Plan: type) type {
    return struct {
        const Self = @This();
        const capacity = @typeInfo(@FieldType(Plan, "steps")).array.len;
        api: *const Api,
        plan: Plan,
        info: ctx.Info,
        lt: Handle = null,
        products: [capacity]Gemm = @splat(.{}),
        weights: Handle = null,
        weights_bytes: usize,
        workspace_bytes: usize = 0,
        fused_count: usize = 0,
        precision: Precision,
        cast_bytes: usize = 0,
        cast_module: Handle = null,
        cast_fn: Handle = null,
        module: Handle = null,
        pointwise: Handle = null,

        pub fn usesDense128(self: *const Self) bool {
            return capacity != 0 and self.products[0].dense128_fn != null;
        }

        pub fn usesTiny(self: *const Self) bool {
            return capacity != 0 and self.products[0].tiny_fn != null;
        }

        pub fn usesResidual128(self: *const Self) bool {
            return self.usesDense128() and self.plan.kernel_count == 2;
        }

        /// Keep a distinct diagnostic alive for each concurrent request.
        pub fn request(self: *const Self, d: *Diagnostic) !request_mod.Request(Self) {
            return request_mod.Request(Self).init(self, d);
        }

        pub fn deinit(self: *Self) void {
            const api = self.api;
            if (self.cast_module) |p| _ = api.cuModuleUnload(p);
            if (self.module) |p| _ = api.cuModuleUnload(p);
            for (&self.products) |*g| g.deinit(api);
            if (self.weights) |p| _ = api.cudaFree(p);
            if (self.lt) |p| _ = api.cublasLtDestroy(p);
            self.* = undefined;
        }
    };
}
