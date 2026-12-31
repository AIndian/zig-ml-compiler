//! cuBLASLt sees the row-major buffers as transposes. W^T (N x K) times
//! X^T (K x M) writes Y^T (N x M), so the bias vector has exactly N rows.
const abi = @import("abi.zig");
const ctx = @import("context.zig");
const tune = @import("tune.zig");
const Diagnostic = ctx.Diagnostic;
const Handle = abi.Handle;
const Api = abi.Api;
const std = @import("std");

pub const Gemm = struct {
    dense128_fn: Handle = null,
    tiny_fn: Handle = null,
    rows: u32 = 0,
    inner: u32 = 0,
    cols: u32 = 0,
    op: Handle = null,
    w: Handle = null,
    x: Handle = null,
    y: Handle = null,
    algorithm: abi.Algo = undefined,
    algorithm_id: c_int = -1,
    workspace: usize = 0,
    fused: bool = false,
    half: bool = false,
    tuning: tune.Report = .{},

    pub fn deinit(self: *Gemm, api: *const Api) void {
        for ([_]Handle{ self.w, self.x, self.y }) |layout| {
            if (layout) |p| _ = api.cublasLtMatrixLayoutDestroy(p);
        }
        if (self.op) |p| _ = api.cublasLtMatmulDescDestroy(p);
        self.* = .{};
    }

    pub fn init(api: *const Api, lt: Handle, d: *Diagnostic, weights: Handle, plan: anytype, options: anytype) !Gemm {
        var g: Gemm = .{ .half = options.precision == .fp16 };
        const operand: c_int = if (g.half) abi.CUDA_R_16F else abi.CUDA_R_32F;
        errdefer g.deinit(api);
        try d.lt(api.cublasLtMatrixLayoutCreate(&g.w, operand, d.n, d.k, @intCast(d.n)));
        try d.lt(api.cublasLtMatrixLayoutCreate(&g.x, operand, d.k, d.m, @intCast(d.k)));
        try d.lt(api.cublasLtMatrixLayoutCreate(&g.y, abi.CUDA_R_32F, d.n, d.m, @intCast(d.n)));
        var pref: Handle = null;
        try d.lt(api.cublasLtMatmulPreferenceCreate(&pref));
        defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
        const limit: u64 = options.workspace_limit;
        try d.lt(api.cublasLtMatmulPreferenceSetAttribute(pref, abi.CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, @sizeOf(u64)));

        const step = plan.steps[d.step.?];
        const dst = plan.slots[step.result].offset;
        // cudaMalloc bases are aligned. Weight, output and scratch subranges
        // may start at an odd float, including the second layer of the demo.
        const offsets = [_]usize{ step.weights.?, plan.slots[step.lhs].offset, dst, dst };
        const attrs = [_]c_int{
            abi.CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, abi.CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
            abi.CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, abi.CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
        };
        for (offsets, attrs) |off, attr| {
            const alignment: u32 = @intCast(std.math.gcd(256, off * 4));
            try d.lt(api.cublasLtMatmulPreferenceSetAttribute(pref, attr, &alignment, @sizeOf(u32)));
        }
        const tune_weights = if (options.tune or options.tune_latency) ctx.offset(weights, step.weights.?) else null;
        const policy: tune.Policy = if (!options.tune_latency) .throughput else if (options.split_k) .split_k else .latency;
        const bias = if (step.bias) |off| ctx.offset(weights, off) else null;
        // For non-unit scales apply alpha to the finished dot on the device.
        // A library algorithm may otherwise apply it before accumulation.
        if (step.alpha == 1 and options.fuse and (bias != null or step.relu)) {
            if (g.select(api, lt, pref, d, limit, tune_weights, policy, bias, step.relu)) |_| {
                g.fused = true;
                return g;
            } else |err| {
                if (err != error.UnsupportedAlgorithm) return err;
                // Recreate a plain descriptor, then run the epilogue on the
                // same stream using the pointwise kernel. Never drop it.
                if (g.op) |ptr| _ = api.cublasLtMatmulDescDestroy(ptr);
                g.op = null;
                d.status = 0;
            }
        }
        try g.select(api, lt, pref, d, limit, tune_weights, policy, null, false);
        return g;
    }

    fn select(g: *Gemm, api: *const Api, lt: Handle, pref: Handle, d: *Diagnostic, limit: usize, tune_weights: Handle, policy: tune.Policy, bias: Handle, relu: bool) !void {
        try d.lt(api.cublasLtMatmulDescCreate(&g.op, if (g.half) abi.CUBLAS_COMPUTE_32F else abi.CUBLAS_COMPUTE_32F_PEDANTIC, abi.CUDA_R_32F));
        if (bias != null or relu) {
            const epilogue: c_int = if (bias != null)
                (if (relu) abi.CUBLASLT_EPILOGUE_RELU_BIAS else abi.CUBLASLT_EPILOGUE_BIAS)
            else
                abi.CUBLASLT_EPILOGUE_RELU;
            try d.lt(api.cublasLtMatmulDescSetAttribute(g.op, abi.CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, @sizeOf(c_int)));
            if (bias != null) try d.lt(api.cublasLtMatmulDescSetAttribute(g.op, abi.CUBLASLT_MATMUL_DESC_BIAS_POINTER, @ptrCast(&bias), @sizeOf(Handle)));
        }
        var results: [8]abi.Heuristic = undefined;
        var count: c_int = 0;
        try d.lt(api.cublasLtMatmulAlgoGetHeuristic(lt, g.op, g.w, g.x, g.y, g.y, pref, results.len, &results, &count));
        const choices = results[0..@intCast(count)];
        if (tune_weights) |w| {
            try tune.choose(g, api, d, lt, w, choices, limit, policy);
            return;
        }
        for (choices) |*candidate| {
            if (candidate.state != 0 or candidate.workspaceSize > limit) continue;
            g.algorithm = candidate.algo;
            try d.lt(api.cublasLtMatmulAlgoConfigGetAttribute(&g.algorithm, abi.CUBLASLT_ALGO_CONFIG_ID, &g.algorithm_id, @sizeOf(c_int), null));
            g.workspace = candidate.workspaceSize;
            return;
        }
        return error.UnsupportedAlgorithm;
    }

    pub fn launch(g: *const Gemm, api: *const Api, d: *Diagnostic, lt: Handle, stream: Handle, workspace: Handle, w: Handle, x: Handle, y: Handle) !void {
        if (g.dense128_fn) |kernel| {
            var values = .{ x, w, y };
            const args = [_]Handle{ @ptrCast(&values[0]), @ptrCast(&values[1]), @ptrCast(&values[2]) };
            try d.driver(api.cuLaunchKernel(kernel, 8, g.rows, 1, 128, 1, 1, 0, stream, &args, null));
            return;
        }
        if (g.tiny_fn) |kernel| {
            var values = .{ x, w, y, g.inner };
            const args = [_]Handle{ @ptrCast(&values[0]), @ptrCast(&values[1]), @ptrCast(&values[2]), &values[3] };
            try d.driver(api.cuLaunchKernel(kernel, 1, 1, 1, g.cols, g.rows, 1, 0, stream, &args, null));
            return;
        }
        const alpha: f32 = 1;
        const beta: f32 = 0;
        try d.lt(api.cublasLtMatmul(lt, g.op, &alpha, w, g.w, x, g.x, &beta, y, g.y, y, g.y, &g.algorithm, workspace, g.workspace, stream));
    }
};
