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

pub const Options = struct {
    /// Maximum additional cuBLASLt bytes per concurrent request.
    workspace_limit: usize = 8 * 1024 * 1024,
    /// Set false to exercise separate bias and ReLU even on capable hardware.
    fuse: bool = true,
};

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
    };
    errdefer model.deinit();
    d.operation = "prepare";
    // Initialize this device's primary context before cuBLASLt queries it.
    // cudaGetDevice and capability queries alone can leave it uninitialized.
    try d.runtime(api.cudaSetDevice(model.info.device));
    try d.lt(api.cublasLtCreate(&model.lt));
    model.weights = try d.allocate(api, model.weights_bytes);
    if (model.weights != null) {
        var stream: Handle = null;
        try d.runtime(api.cudaStreamCreateWithFlags(&stream, abi.cudaStreamNonBlocking));
        defer _ = api.cudaStreamDestroy(stream);
        try d.runtime(api.cudaMemcpyAsync(model.weights, params.ptr, model.weights_bytes, abi.cudaMemcpyHostToDevice, stream));
        try d.runtime(api.cudaStreamSynchronize(stream));
    }
    if (plan.steps.len == 0) return model;
    for (plan.steps[0..plan.kernel_count], 0..) |step, i| {
        d.select(&plan, i);
        if (@max(d.m, d.n, d.k) > std.math.maxInt(i32) or plan.slots[step.result].len > std.math.maxInt(u32))
            return error.UnsupportedDimensions;
        if (step.kind == .matmul) {
            const g = try Gemm.init(api, model.lt, d, model.weights, &plan, options);
            model.products[i] = g;
            model.workspace_bytes = @max(model.workspace_bytes, g.workspace);
            if (g.fused) model.fused_count += 1;
            if (g.fused or (step.bias == null and !step.relu)) continue;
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
        module: Handle = null,
        pointwise: Handle = null,

        /// Keep a distinct diagnostic alive for each concurrent request.
        pub fn request(self: *const Self, d: *Diagnostic) !request_mod.Request(Self) {
            return request_mod.Request(Self).init(self, d);
        }

        pub fn deinit(self: *Self) void {
            const api = self.api;
            if (self.module) |p| _ = api.cuModuleUnload(p);
            for (&self.products) |*g| g.deinit(api);
            if (self.weights) |p| _ = api.cudaFree(p);
            if (self.lt) |p| _ = api.cublasLtDestroy(p);
            self.* = undefined;
        }
    };
}
