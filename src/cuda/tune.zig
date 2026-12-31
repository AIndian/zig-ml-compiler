//! Bound the cost of GPU algorithm selection to preparation. The default
//! remains the first supported heuristic. Never time during inference.
const std = @import("std");
const abi = @import("abi.zig");
const ctx = @import("context.zig");
const Handle = abi.Handle;
const max_candidates = 4;
const rounds = 5;
const group = 8;
const singles = 40;
const windows = 3;
pub const Policy = enum { throughput, latency, split_k };

pub const Report = struct {
    count: usize = 0,
    ids: [max_candidates]c_int = @splat(-1),
    workspace_bytes: [max_candidates]usize = @splat(0),
    median_ns: [max_candidates]u64 = @splat(0),
    /// Zero for algorithms excluded by the throughput bound or when disabled.
    single_p95_ns: [max_candidates]u64 = @splat(0),
    window_p95_ns: [max_candidates][windows]u64 = @splat(@splat(0)),
    /// Offered candidate, even if it lost. The selected index is independent.
    split_k_index: ?usize = null,
    /// A wider reduction, only when the four-part option also passed.
    split_k_five_index: ?usize = null,
    /// Optional two-way square or narrow-tile candidate for shorter batches.
    extra_split_index: ?usize = null,
    extra_split_parts: u8 = 0,
    selected: usize = 0,

    pub fn selectedParts(self: *const Report) u8 {
        if (self.extra_split_index == self.selected) return self.extra_split_parts;
        if (self.split_k_five_index == self.selected) return 5;
        if (self.split_k_index == self.selected) return 4;
        return 0;
    }
};

fn supported(d: *ctx.Diagnostic, status: c_int) !bool {
    if (status == abi.CUBLAS_STATUS_INVALID_VALUE or status == abi.CUBLAS_STATUS_NOT_SUPPORTED) return false;
    try d.lt(status);
    return true;
}

// For a long contraction with relatively few output tiles, independent
// partial products expose more parallelism. Keep the descriptor's FP32
// compute type, bias and activation. cuBLASLt reduces before the epilogue.
pub fn canSplit(m: usize, k: usize, n: usize, limit: usize, comptime parts: usize) bool {
    return k >= 1024 and k % 4 == 0 and m % 128 == 0 and n % 128 == 0 and
        @min(m, n) <= k / 2 and m * n <= limit / (parts * @sizeOf(f32));
}

// cuBLASLt sees N by M. A 128 by 32 output tile fits a short batch.
// Aim for ten partial tiles per 128 columns, spread over one or two
// rows of blocks. A square product already has many independent blocks.
pub fn extraSplitParts(m: usize, k: usize, n: usize, limit: usize) u8 {
    if (k < 1024 or k % 128 != 0 or n % 128 != 0) return 0;
    const parts: u8 = if (m == n and n == k)
        2
    else if (m >= 16 and m <= 64 and m % 16 == 0 and k >= 2048 and n >= 1024)
        (if (m <= 32) @as(u8, 10) else 5)
    else
        return 0;
    return if (m * n <= limit / (@as(usize, parts) * @sizeOf(f32))) parts else 0;
}

fn splitCandidate(g: anytype, api: *const abi.Api, d: *ctx.Diagnostic, lt: Handle, base: abi.Algo, limit: usize, parts: u8) !?abi.Heuristic {
    const ext = api.split_k orelse return null;
    // K retains four-element alignment. cuBLASLt can handle an uneven
    // final partition when K is not divisible by five. Require AlgoCheck.
    if (g.half or parts == 0) return null;

    var algo = base;
    const narrow = d.m <= 64;
    const settings = [_]struct { attr: c_int, value: u32 }{
        .{ .attr = abi.CUBLASLT_ALGO_CONFIG_TILE_ID, .value = if (narrow) abi.CUBLASLT_MATMUL_TILE_128x32 else abi.CUBLASLT_MATMUL_TILE_128x128 },
        .{ .attr = abi.CUBLASLT_ALGO_CONFIG_SPLITK_NUM, .value = parts },
        .{ .attr = abi.CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, .value = abi.CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE },
        .{ .attr = abi.CUBLASLT_ALGO_CONFIG_STAGES_ID, .value = if (narrow) abi.CUBLASLT_MATMUL_STAGES_8x5 else abi.CUBLASLT_MATMUL_STAGES_8x4 },
    };
    for (settings) |setting| {
        const rc = ext.cublasLtMatmulAlgoConfigSetAttribute(&algo, setting.attr, &setting.value, @sizeOf(u32));
        if (!try supported(d, rc)) return null;
    }
    var checked: abi.Heuristic = undefined;
    const rc = ext.cublasLtMatmulAlgoCheck(lt, g.op, g.w, g.x, g.y, g.y, &algo, &checked);
    if (!try supported(d, rc) or !try supported(d, checked.state) or checked.workspaceSize > limit or
        checked.workspaceSize < d.m * d.n * parts * @sizeOf(f32)) return null;
    // Some configurations are implementation-specific. Only report a split
    // when all attributes survived the configuration and compatibility check.
    for (settings) |setting| {
        var value: u32 = 0;
        const status = api.cublasLtMatmulAlgoConfigGetAttribute(&algo, setting.attr, &value, @sizeOf(u32), null);
        if (!try supported(d, status) or value != setting.value) return null;
    }
    checked.algo = algo;
    return checked;
}

pub fn choose(g: anytype, api: *const abi.Api, d: *ctx.Diagnostic, lt: Handle, w: Handle, choices: []const abi.Heuristic, limit: usize, policy: Policy) !void {
    const latency = policy != .throughput;
    var selected: [max_candidates]*const abi.Heuristic = undefined;
    var report: Report = .{};
    for (choices) |*candidate| {
        if (candidate.state != 0 or candidate.workspaceSize > limit) continue;
        if (report.count < max_candidates) {
            selected[report.count] = candidate;
            report.count += 1;
        } else if (latency and candidate.workspaceSize == 0) {
            // A workspace-free product can cost less per isolated launch
            // despite a slower burst. Keep the first three heuristics.
            for (selected) |prior| {
                if (prior.workspaceSize == 0) break;
            } else selected[max_candidates - 1] = candidate;
            break;
        }
    }
    if (report.count == 0) return error.UnsupportedAlgorithm;
    // Never displace the reference or increase the four-candidate bound.
    const split = if (policy == .split_k and canSplit(d.m, d.k, d.n, limit, 4)) try splitCandidate(g, api, d, lt, selected[0].algo, limit, 4) else null;
    const wider = if (split != null and canSplit(d.m, d.k, d.n, limit, 5)) try splitCandidate(g, api, d, lt, selected[0].algo, limit, 5) else null;
    const parts = if (policy == .split_k) extraSplitParts(d.m, d.k, d.n, limit) else 0;
    const extra = if (parts != 0) try splitCandidate(g, api, d, lt, selected[0].algo, limit, parts) else null;
    if (extra) |*candidate| {
        // Keep both leading choices and the workspace-free fallback, if present.
        var i = report.count;
        if (i == max_candidates) {
            i -= 1;
            if (selected[i].workspaceSize == 0 and selected[i - 1].workspaceSize != 0) i -= 1;
        }
        selected[i] = candidate;
        report.count = @max(report.count, i + 1);
        report.extra_split_index = i;
        report.extra_split_parts = parts;
    }
    if (split) |*candidate| {
        const slots: usize = if (wider != null) 2 else 1;
        const i: usize = @min(report.count, max_candidates - slots);
        selected[i] = candidate;
        report.count = i + 1;
        report.split_k_index = i;
    }
    if (wider) |*candidate| {
        report.split_k_five_index = report.count;
        selected[report.count] = candidate;
        report.count += 1;
    }
    const candidates = selected[0..report.count];
    var max_bytes: usize = 0;
    for (candidates, 0..) |candidate, i| {
        report.workspace_bytes[i] = candidate.workspaceSize;
        try d.lt(api.cublasLtMatmulAlgoConfigGetAttribute(&candidate.algo, abi.CUBLASLT_ALGO_CONFIG_ID, &report.ids[i], @sizeOf(c_int), null));
        max_bytes = @max(max_bytes, candidate.workspaceSize);
    }
    const allocator = std.heap.page_allocator;
    const input_bytes = d.m * d.k * (if (g.half) @as(usize, 2) else 4);
    const output_elements = d.m * d.n;
    const x = try d.allocate(api, input_bytes);
    defer _ = api.cudaFree(x);
    const y = try d.allocate(api, output_elements * 4);
    defer _ = api.cudaFree(y);
    const workspace = try d.allocate(api, max_bytes);
    defer if (workspace) |ptr| {
        _ = api.cudaFree(ptr);
    };
    const input = try allocator.alloc(f32, d.m * d.k);
    defer allocator.free(input);
    const golden = try allocator.alloc(f32, output_elements);
    defer allocator.free(golden);
    const actual = try allocator.alloc(f32, output_elements);
    defer allocator.free(actual);
    for (0..input.len) |j| {
        const value = (@as(f32, @floatFromInt(j % 31)) - 15) / 16;
        if (g.half) {
            const half: [*]f16 = @ptrCast(input.ptr);
            half[j] = @floatCast(value);
        } else input[j] = value;
    }
    var stream: Handle = null;
    var start: Handle = null;
    var done: Handle = null;
    try d.runtime(api.cudaStreamCreateWithFlags(&stream, abi.cudaStreamNonBlocking));
    defer _ = api.cudaStreamDestroy(stream);
    try d.runtime(api.cudaEventCreateWithFlags(&start, abi.cudaEventDefault));
    defer _ = api.cudaEventDestroy(start);
    try d.runtime(api.cudaEventCreateWithFlags(&done, abi.cudaEventDefault));
    defer _ = api.cudaEventDestroy(done);
    errdefer _ = api.cudaStreamSynchronize(stream);
    try d.runtime(api.cudaMemcpyAsync(x, input.ptr, input_bytes, abi.cudaMemcpyHostToDevice, stream));
    var times: [max_candidates][rounds]u64 = undefined;
    // Check each algorithm against the original heuristic before comparing
    // its time. The hardware suite separately uses an independent FP64 oracle.
    for (candidates, 0..) |c, i| {
        g.algorithm = c.algo;
        g.workspace = c.workspaceSize;
        try g.launch(api, d, lt, stream, workspace, w, x, y);
        const target = if (i == 0) golden else actual;
        try d.runtime(api.cudaMemcpyAsync(target.ptr, y, output_elements * 4, abi.cudaMemcpyDeviceToHost, stream));
        try d.runtime(api.cudaStreamSynchronize(stream));
        for (target, golden) |a, b| {
            if (!std.math.isFinite(a) or @abs(a - b) > 1e-5 + 1e-4 * @abs(b)) return error.AlgorithmMismatch;
        }
    }
    for (0..rounds) |r| {
        for (0..candidates.len) |index| {
            const i = (r + index) % candidates.len;
            const c = candidates[i];
            g.algorithm = c.algo;
            g.workspace = c.workspaceSize;
            try d.runtime(api.cudaEventRecord(start, stream));
            for (0..group) |_| try g.launch(api, d, lt, stream, workspace, w, x, y);
            try d.runtime(api.cudaEventRecord(done, stream));
            try d.runtime(api.cudaEventSynchronize(done));
            var ms: f32 = undefined;
            try d.runtime(api.cudaEventElapsedTime(&ms, start, done));
            times[i][r] = @intFromFloat(@round(ms * 1e6 / group));
        }
    }
    for (0..candidates.len) |i| {
        std.mem.sort(u64, &times[i], {}, std.sort.asc(u64));
        report.median_ns[i] = times[i][rounds / 2];
        if (report.median_ns[i] < report.median_ns[report.selected]) report.selected = i;
    }
    if (latency) {
        // A burst amortizes launch gaps. Measure one product per event pair
        // as well, rotating the finalists to share any drift in GPU load.
        const best = report.median_ns[report.selected];
        var finalists: [max_candidates]usize = undefined;
        var count: usize = 0;
        for (report.median_ns[0..report.count], 0..) |ns, i| {
            if (ns - best > best / 20) continue;
            finalists[count] = i;
            count += 1;
        }
        // Retain the p95 of every window. An isolated burst of interference
        // in one window should not determine the lifetime of the model.
        for (0..windows) |window| {
            var samples: [max_candidates][singles]u64 = undefined;
            for (0..singles) |r| {
                for (0..count) |index| {
                    const i = finalists[(index + r + window) % count];
                    g.algorithm = candidates[i].algo;
                    g.workspace = candidates[i].workspaceSize;
                    try d.runtime(api.cudaEventRecord(start, stream));
                    try g.launch(api, d, lt, stream, workspace, w, x, y);
                    try d.runtime(api.cudaEventRecord(done, stream));
                    try d.runtime(api.cudaEventSynchronize(done));
                    var ms: f32 = undefined;
                    try d.runtime(api.cudaEventElapsedTime(&ms, start, done));
                    samples[i][r] = @intFromFloat(@round(ms * 1e6));
                }
            }
            for (finalists[0..count]) |i| {
                std.mem.sort(u64, &samples[i], {}, std.sort.asc(u64));
                report.window_p95_ns[i][window] = samples[i][(singles * 95 + 99) / 100 - 1];
            }
        }
        for (finalists[0..count]) |i| {
            var p95s = report.window_p95_ns[i];
            std.mem.sort(u64, &p95s, {}, std.sort.asc(u64));
            report.single_p95_ns[i] = p95s[windows / 2];
        }
        for (finalists[0..count]) |i| {
            const j = report.selected;
            const p95 = report.single_p95_ns;
            if (p95[i] < p95[j] or (p95[i] == p95[j] and report.median_ns[i] < report.median_ns[j]))
                report.selected = i;
        }
    }
    g.algorithm = candidates[report.selected].algo;
    g.workspace = candidates[report.selected].workspaceSize;
    g.algorithm_id = report.ids[report.selected];
    g.tuning = report;
}
