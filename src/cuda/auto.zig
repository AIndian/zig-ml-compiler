//! Whole-graph dispatch for fixed FP32 models with host inputs and outputs.
//! The caller explicitly supplies a calibration input outside inference.
//! Cache entries are local to one compiled model type and CUDA configuration.
const std = @import("std");
const cuda = @import("../cuda.zig");
const cpu_layout = @import("../cpu_panels.zig");
const ctx = @import("context.zig");
const abi = @import("abi.zig");
const tune = @import("tune.zig");
const clock = std.Io.Clock.awake;

pub const Options = struct {
    workspace_limit: usize = 8 * 1024 * 1024,
    /// Bound explicit model and request allocations, excluding driver state.
    device_limit: usize = std.math.maxInt(usize),
    /// Maximum page-locked host bytes for both transfers. Zero disables staging.
    pinned_limit: usize = 4 * 1024 * 1024,
    /// Allow mapped copy kernels for replay when both buffers fit.
    kernel_transfers: bool = true,
    /// Use a stream wait for mapped copies on the runner's private stream.
    stream_transfers: bool = true,
    /// Tune single wide FP32 products with enough workspace for split K.
    tune_wide: bool = true,
    /// Limit the CPU copy of weights in panel order. Zero keeps row-major weights.
    cpu_pack_limit: usize = 1024 * 1024,
    /// Allow lossless half-size storage of eligible prepared CPU weights.
    compact_weights: bool = true,
    /// Reuse a request-local CUDA graph when graph functions are available.
    replay: bool = true,
    /// Match explicit preparation's 128-wide FP32 kernel policy.
    dense128: bool = true,
    residual128: bool = true,
    /// Shared additional wall-clock budget, checked between predictions.
    /// Zero keeps just the three initial passes.
    confirmation_ns: u64 = 50 * std.time.ns_per_ms,
};

pub const Decision = struct {
    device: enum { cpu, cuda } = .cpu,
    reason: enum { unknown, unavailable, memory, measured, invalid_output } = .unknown,
    cache_hit: bool = false,
    cpu_ns: u64 = 0,
    cuda_ns: u64 = 0,
    direct_ns: u64 = 0,
    staged_ns: ?u64 = null,
    initial_cpu_ns: u64 = 0,
    initial_direct_ns: u64 = 0,
    initial_staged_ns: ?u64 = null,
    cpu_samples: usize = 0,
    direct_samples: usize = 0,
    staged_samples: usize = 0,
    /// Three interleaved windows when both GPU routes compete.
    paired_transfers: bool = false,
    /// The library algorithm was measured and retained with this choice.
    tuned_wide: bool = false,
    split_parts: u8 = 0,
    /// Host bytes used to measure the CUDA candidate, even if CPU won.
    pinned_bytes: usize = 0,
    /// The staged calibration used a pair of mapped copy kernels.
    kernel_transfers: bool = false,
    stream_transfers: bool = false,
    /// Host bytes used to prepare the CPU candidate, even when CUDA wins.
    cpu_packed_bytes: usize = 0,
    /// The CPU candidate used lossless binary16 storage, with FP32 math.
    cpu_compact: bool = false,
    /// Whether the CUDA candidate used graph dispatch during calibration.
    replay: bool = false,
    /// True only when the GPU candidate actually used the packed kernel.
    dense128: bool = false,
    workspace_bytes: usize = 0,

    pub fn useStaging(self: Decision) bool {
        return self.device == .cuda and (self.staged_ns orelse return false) < self.direct_ns;
    }
};

pub fn Auto(comptime Model: type) type {
    return struct {
        const Self = @This();
        const Gpu = cuda.Prepared(@TypeOf(Model.plan));
        const Request = @import("request.zig").Request(Gpu);
        const Input = [Model.input_len]f32;
        const Params = [Model.param_len]f32;
        const Output = [Model.output_len]f32;
        const Scratch = [Model.scratch_len]f32;
        const Staging = struct { input: Input, output: Output };
        const Panels = cpu_layout.Panels(Model);
        const Compact = if (cpu_layout.native_compact) cpu_layout.CompactPanels(Model) else void;
        const Path = enum { cpu, direct, pinned };
        const Key = struct { info: ctx.Info, options: Options, replay: bool, compact: bool, mapping: bool, external_events: bool, split_k: bool };
        const single_product = Model.plan.kernel_count == 1 and Model.plan.steps[0].kind == .matmul and
            Model.plan.steps[0].lhs == 0 and Model.plan.slots[Model.plan.steps[0].result].place == .output;
        const Selection = struct {
            algo: abi.Algo,
            id: c_int,
            fused: bool,
        };
        pub const Cache = struct {
            pub const compiled_model = Model;
            key: ?Key = null,
            decision: Decision = .{},
            selection: ?Selection = null,

            pub fn clear(self: *Cache) void {
                self.* = .{};
            }
        };

        params: *const Params = undefined,
        decision: Decision = .{},
        diagnostic: cuda.Diagnostic = .{},
        cause: ?anyerror = null,
        gpu: ?Gpu = null,
        request: ?Request = null,
        staging: ?*Staging = null,
        panels: ?*Panels = null,
        compact: ?*Compact = null,
        panel_allocator: std.mem.Allocator = std.heap.page_allocator,
        initialized: bool = false,

        /// Initialize in place: request references this object's model and
        /// diagnostic. Keep this address, the API and the weights stable.
        /// Without an input, only a matching cache entry may select CUDA.
        pub fn init(self: *Self, io: std.Io, api: ?*const cuda.Api, params: *const Params, sample: ?*const Input, cache: *Cache, options: Options) !void {
            return self.initWithAllocator(io, api, params, sample, cache, options, std.heap.page_allocator);
        }

        /// The allocator owns only persistent CPU panels and must outlive deinit.
        pub fn initWithAllocator(self: *Self, io: std.Io, api: ?*const cuda.Api, params: *const Params, sample: ?*const Input, cache: *Cache, options: Options, allocator: std.mem.Allocator) !void {
            if (self.initialized) return error.AlreadyPrepared;
            self.* = .{ .params = params, .initialized = true, .panel_allocator = allocator };
            const driver = api orelse {
                self.decision.reason = .unavailable;
                return;
            };
            self.select(io, driver, sample, cache, options) catch |err| {
                self.releaseCuda();
                self.freePanels();
                self.cause = err;
                self.decision = .{ .reason = if (err == error.DeviceOutOfMemory or err == error.OutOfMemory) .memory else .unavailable };
            };
        }

        fn restoreAlgorithm(self: *Self, api: *const cuda.Api, cache: *const Cache, limit: usize) !void {
            const gpu = &self.gpu.?;
            const g = &gpu.products[0];
            const selected = cache.selection orelse return error.CachedKernelUnavailable;
            const ext = api.split_k orelse return error.CachedKernelUnavailable;
            if (g.fused != selected.fused) return error.CachedKernelUnavailable;
            // Rebuilt descriptors point at the current caller's weights. Only
            // reuse the algorithm after checking them against the library.
            var check: abi.Heuristic = undefined;
            self.diagnostic.operation = "cublasLtMatmulAlgoCheck";
            try self.diagnostic.lt(ext.cublasLtMatmulAlgoCheck(gpu.lt, g.op, g.w, g.x, g.y, g.y, &selected.algo, &check));
            if (check.state != 0 or check.workspaceSize > limit or check.workspaceSize != cache.decision.workspace_bytes)
                return error.CachedKernelUnavailable;
            g.algorithm = selected.algo;
            g.algorithm_id = selected.id;
            g.workspace = check.workspaceSize;
            gpu.workspace_bytes = g.workspace;
        }

        fn select(self: *Self, io: std.Io, api: *const cuda.Api, sample: ?*const Input, cache: *Cache, options: Options) !void {
            const d = &self.diagnostic;
            const info = try cuda.probe(api, d);
            // Cached calibration is specific to the actual weight format.
            // Different caller weights can require a full-size CPU panel.
            const compact = Compact != void and options.compact_weights and
                @sizeOf(Compact) <= options.cpu_pack_limit and Compact.canPack(self.params);
            const key: Key = .{
                .info = info,
                .options = options,
                .replay = options.replay and api.graphs != null,
                .compact = compact,
                .mapping = api.mapping != null,
                .external_events = api.graphs != null and api.graphs.?.cudaEventRecordWithFlags != null,
                .split_k = api.split_k != null,
            };
            const hit = cache.key != null and std.meta.eql(cache.key.?, key);
            if (!hit) cache.clear();
            if (!hit and sample == null) return;
            // No weights are cached. Repack the current caller's
            // immutable weights on a CPU hit, and skip all packing on a GPU hit.
            if (!hit or cache.decision.device == .cpu) {
                if (Compact != void and compact) {
                    self.compact = try Compact.create(self.panel_allocator, self.params);
                } else if (Panels != void and @sizeOf(Panels) <= options.cpu_pack_limit) {
                    self.panels = try Panels.create(self.panel_allocator, self.params);
                }
            }
            if (hit and cache.decision.device == .cpu) {
                self.decision = cache.decision;
                self.decision.cache_hit = true;
                return;
            }

            try d.runtime(api.cudaSetDevice(info.device));
            var free: usize = 0;
            var total: usize = 0;
            try d.runtime(api.cudaMemGetInfo(&free, &total));
            const base = @as(u128, @sizeOf(Input)) + @sizeOf(Output) + @sizeOf(Scratch) + @sizeOf(Params);
            // Keep the same workspace bound on a cache hit. Lowering it
            // could change the selected algorithm and invalidate timing.
            if (base > options.device_limit) return error.DeviceOutOfMemory;
            const limit = @min(options.workspace_limit, options.device_limit - @as(usize, @intCast(base)));
            if (base + limit > free) return error.DeviceOutOfMemory;

            // Tuning allocates one input, one output and the bounded workspace
            // before the request exists. Restrict it to one full product.
            const wide = single_product and !hit and options.tune_wide and key.split_k and blk: {
                const shape = Model.plan.tensors[0].shape;
                const n = Model.plan.tensors[Model.plan.steps[0].result].shape.cols;
                break :blk tune.canSplit(shape.rows, shape.cols, n, limit, 4) or
                    tune.extraSplitParts(shape.rows, shape.cols, n, limit) != 0;
            };
            self.gpu = try cuda.prepare(api, Model.plan, self.params, .{
                .workspace_limit = limit,
                .tune_latency = wide,
                .dense128 = options.dense128 and (!hit or cache.decision.dense128),
                .residual128 = options.residual128,
            }, d);
            // A cached GPU choice must use the measured implementation even
            // if PTX compilation has become unavailable since calibration.
            if (hit and cache.decision.dense128 != self.gpu.?.usesDense128()) {
                cache.clear();
                return error.CachedKernelUnavailable;
            }
            if (single_product and hit and cache.decision.tuned_wide) {
                self.restoreAlgorithm(api, cache, limit) catch |err| {
                    cache.clear();
                    return err;
                };
            }
            self.request = try self.gpu.?.request(d);
            if (key.replay) try self.request.?.enableReplay();
            if (@sizeOf(Staging) != 0 and @sizeOf(Staging) <= options.pinned_limit and
                (!hit or cache.decision.useStaging()))
            {
                const request = &self.request.?;
                if (key.replay and key.mapping and options.kernel_transfers and @sizeOf(Staging) >= 8192 and
                    (!hit or cache.decision.kernel_transfers))
                {
                    const staging = if (options.stream_transfers)
                        request.enableStagedStreamReplay(options.pinned_limit)
                    else
                        request.enableStagedReplay(options.pinned_limit);
                    staging catch |err| {
                        if (err != error.UnsupportedTransfers) return err;
                        if (hit) {
                            cache.clear();
                            return error.CachedKernelUnavailable;
                        }
                    };
                }
                if (request.staged_graph == null) {
                    var memory: ?*anyopaque = null;
                    d.operation = "cudaMallocHost";
                    try d.runtime(api.cudaMallocHost(&memory, @sizeOf(Staging)));
                    self.staging = @ptrCast(@alignCast(memory orelse return error.DeviceOutOfMemory));
                    if (key.replay) {
                        const buffers = self.staging.?;
                        try request.bindTransfers(&buffers.input, &buffers.output);
                    }
                }
            }
            if (hit) {
                self.decision = cache.decision;
                self.decision.cache_hit = true;
                return;
            }
            self.decision = try self.calibrate(io, sample.?, options.confirmation_ns);
            if (self.decision.reason == .measured) {
                self.decision.replay = key.replay;
                self.decision.dense128 = self.gpu.?.usesDense128();
                self.decision.workspace_bytes = self.gpu.?.workspace_bytes;
            }
            if (self.decision.reason == .measured and self.panels != null)
                self.decision.cpu_packed_bytes = @sizeOf(Panels);
            if (self.decision.reason == .measured and self.compact != null) {
                self.decision.cpu_compact = true;
                self.decision.cpu_packed_bytes = @sizeOf(Compact);
            }
            if (self.decision.cpu_packed_bytes == 0 or self.decision.device != .cpu)
                self.freePanels();
            if (self.decision.reason == .measured and self.hasStaging()) {
                self.decision.pinned_bytes = @sizeOf(Staging);
                self.decision.kernel_transfers = self.request.?.staged_graph != null;
                if (self.request.?.staged_graph) |graph| self.decision.stream_transfers = graph.stream_wait;
            }
            var selection: ?Selection = null;
            if (single_product and wide and self.decision.reason == .measured) {
                const g = &self.gpu.?.products[0];
                const t = g.tuning;
                self.decision.tuned_wide = true;
                self.decision.split_parts = t.selectedParts();
                if (self.decision.device == .cuda)
                    selection = .{ .algo = g.algorithm, .id = g.algorithm_id, .fused = g.fused };
            }
            if (self.decision.device == .cpu) {
                self.releaseCuda();
            } else if (!self.decision.useStaging()) {
                self.request.?.unbindTransfers();
                self.request.?.disableStagedReplay();
                self.freeStaging();
            }
            if (self.decision.reason == .measured)
                cache.* = .{ .key = key, .decision = self.decision, .selection = selection };
        }

        fn hasStaging(self: *const Self) bool {
            return self.staging != null or self.request.?.staged_graph != null;
        }

        fn valid(expected: *const Output, output: *const Output) bool {
            for (expected, output) |a, b| {
                if (!std.math.isFinite(a) or !std.math.isFinite(b) or @abs(a - b) > 1e-5 + 1e-4 * @abs(a))
                    return false;
            }
            return true;
        }

        inline fn runCpu(self: *Self, input: *const Input, scratch: *Scratch, output: *Output) void {
            if (Compact != void) {
                if (self.compact) |panels| return panels.run(input, self.params, output);
            }
            if (Panels != void) {
                if (self.panels) |panels| return panels.run(input, self.params, output);
            }
            Model.run(input, self.params, scratch, output);
        }

        inline fn predict(self: *Self, path: Path, sample: *const Input, scratch: *Scratch, expected: *Output, output: *Output, staged: ?*Output) !void {
            switch (path) {
                .cpu => {
                    std.mem.doNotOptimizeAway(sample);
                    self.runCpu(sample, scratch, expected);
                    std.mem.doNotOptimizeAway(expected);
                },
                .direct => try self.request.?.runSync(sample, output),
                .pinned => try self.runCuda(sample, staged.?),
            }
        }

        fn calibrate(self: *Self, io: std.Io, sample: *const Input, budget: u64) !Decision {
            const alloc = std.heap.page_allocator;
            const scratch = try alloc.create(Scratch);
            defer alloc.destroy(scratch);
            const expected = try alloc.create(Output);
            defer alloc.destroy(expected);
            const output = try alloc.create(Output);
            defer alloc.destroy(output);
            const staged = if (self.hasStaging()) try alloc.create(Output) else null;
            defer if (staged) |p| alloc.destroy(p);

            // The CPU oracle must remain independent of the packed layout.
            if (self.panels != null or self.compact != null) {
                Model.run(sample, self.params, scratch, expected);
                self.runCpu(sample, scratch, output);
                if (!std.mem.eql(f32, expected, output)) return .{ .reason = .invalid_output };
            }

            // Production reuses the same backend. Alternating every call can
            // evict CPU weights and includes GPU wake-up costs on each trial.
            // Rotate the three paths so each gets the first, middle and last
            // position once. Without staging, alternate the two remaining paths.
            const blocks = 3;
            const per_block = 9;
            const warmups = 6;
            const paths: []const Path = if (staged != null) &.{ .cpu, .pinned, .direct } else &.{ .cpu, .direct };
            var timings: [3][blocks * per_block]u64 = undefined;
            for (0..blocks) |block| {
                for (0..paths.len) |j| {
                    const path = paths[(block + j) % paths.len];
                    for (0..warmups + per_block) |i| {
                        const start = clock.now(io);
                        try self.predict(path, sample, scratch, expected, output, staged);
                        const ns: u64 = @intCast(start.durationTo(clock.now(io)).toNanoseconds());
                        if (i >= warmups) timings[@backingInt(path)][block * per_block + i - warmups] = ns;
                    }
                }
                if (!valid(expected, output) or (staged != null and !valid(expected, staged.?)))
                    return .{ .reason = .invalid_output };
            }
            // A short burst can misrank sustained CPU execution and CUDA
            // transfers. Preserve its results for comparison with steady state.
            const initial = blocks * per_block;
            var medians: [3]u64 = @splat(std.math.maxInt(u64));
            var counts: [3]usize = @splat(0);
            for (timings[0..paths.len], 0..) |values, i| {
                var sorted = values;
                std.mem.sort(u64, &sorted, {}, std.sort.asc(u64));
                medians[i] = sorted[initial / 2];
                counts[i] = initial;
            }
            const pilot = medians;
            const fastest = std.mem.min(u64, &pilot);
            const cutoff = fastest +| (fastest / 2);
            var contenders: usize = 0;
            for (pilot[0..paths.len]) |ns| contenders += @intFromBool(ns <= cutoff);
            // If a fast burst slows enough to change the winner, avoid
            // comparing a stale transfer estimate to a sustained measurement.
            // Reserve at most one eighth of the same budget for that case.
            const excluded = paths.len - contenders;
            const reserve = if (excluded != 0) budget / 8 else 0;
            const shares = [_]u64{
                (budget - reserve) / contenders,
                if (excluded != 0) reserve / excluded else 0,
            };
            // A stall late in a long block can reverse the transfer choice.
            // Compare the two routes in three shorter pairs using the same
            // time and sample budgets. Keep the CPU and rechecks separate.
            const direct_i = @backingInt(Path.direct);
            const pinned_i = @backingInt(Path.pinned);
            const rounds = 3;
            const slice = shares[0] / rounds;
            const paired = self.request.?.staged_graph != null and slice != 0 and
                @max(pilot[direct_i], pilot[pinned_i]) <= @min(cutoff, slice / initial);
            if (paired) {
                var windows: [3][rounds]u64 = undefined;
                const gpu_paths = [_]Path{ .pinned, .direct };
                for (0..rounds) |round| {
                    for (gpu_paths) |path| {
                        const i = @backingInt(path);
                        var recent: [127]u64 = undefined;
                        var used: usize = 0;
                        const start = clock.now(io);
                        while (used < (2047 - initial) / rounds) {
                            const before = clock.now(io);
                            try self.predict(path, sample, scratch, expected, output, staged);
                            const end = clock.now(io);
                            recent[used % recent.len] = @intCast(before.durationTo(end).toNanoseconds());
                            used += 1;
                            if (start.durationTo(end).toNanoseconds() >= slice) break;
                        }
                        counts[i] += used;
                        const window = recent[0..@min(used, recent.len)];
                        std.mem.sort(u64, window, {}, std.sort.asc(u64));
                        windows[i][round] = window[window.len / 2];
                    }
                    if (!valid(expected, output) or !valid(expected, staged.?)) return .{ .reason = .invalid_output };
                }
                for (gpu_paths) |path| {
                    const i = @backingInt(path);
                    std.mem.sort(u64, &windows[i], {}, std.sort.asc(u64));
                    medians[i] = windows[i][rounds / 2];
                }
            }
            // Compare excluded candidates only with measured contenders.
            // A second stale pilot must never suppress a necessary recheck.
            var best_confirmed: u64 = if (paired) @min(medians[direct_i], medians[pinned_i]) else std.math.maxInt(u64);
            for (shares, 0..) |share, round| {
                if (share == 0) continue;
                const recheck = round == 1;
                var recent: [127]u64 = undefined;
                for (paths) |path| {
                    if (paired and path != .cpu) continue;
                    const i = @backingInt(path);
                    if ((pilot[i] > cutoff) != recheck or pilot[i] > share / initial) continue;
                    if (recheck and pilot[i] > best_confirmed) continue;

                    // Discard the old burst only for an excluded candidate
                    // that would now win. One new window suffices to recheck it.
                    var used: usize = if (recheck) 0 else initial;
                    if (!recheck) @memcpy(recent[0..initial], &timings[i]);
                    const start = clock.now(io);
                    while (used < (if (recheck) recent.len else @as(usize, 2047))) {
                        const before = clock.now(io);
                        try self.predict(path, sample, scratch, expected, output, staged);
                        const end = clock.now(io);
                        recent[used % recent.len] = @intCast(before.durationTo(end).toNanoseconds());
                        counts[i] += 1;
                        used += 1;
                        if (start.durationTo(end).toNanoseconds() >= share) break;
                    }
                    const window = recent[0..@min(used, recent.len)];
                    std.mem.sort(u64, window, {}, std.sort.asc(u64));
                    medians[i] = window[window.len / 2];
                    best_confirmed = @min(best_confirmed, medians[i]);
                }
                if (!valid(expected, output) or (staged != null and !valid(expected, staged.?)))
                    return .{ .reason = .invalid_output };
            }
            const cpu = medians[@backingInt(Path.cpu)];
            const direct = medians[@backingInt(Path.direct)];
            const pinned = if (staged != null) medians[@backingInt(Path.pinned)] else null;
            const gpu = @min(direct, pinned orelse direct);
            return .{
                .device = if (gpu < cpu) .cuda else .cpu,
                .reason = .measured,
                .cpu_ns = cpu,
                .cuda_ns = gpu,
                .direct_ns = direct,
                .staged_ns = pinned,
                .initial_cpu_ns = pilot[@backingInt(Path.cpu)],
                .initial_direct_ns = pilot[@backingInt(Path.direct)],
                .initial_staged_ns = if (staged != null) pilot[@backingInt(Path.pinned)] else null,
                .cpu_samples = counts[@backingInt(Path.cpu)],
                .direct_samples = counts[@backingInt(Path.direct)],
                .staged_samples = counts[@backingInt(Path.pinned)],
                .paired_transfers = paired,
            };
        }

        // Always measure the whole host-to-host operation, including both
        // CPU copies. Never publish staged bytes after a failed completion.
        fn runCuda(self: *Self, input: *const Input, output: *Output) !void {
            const request = &self.request.?;
            if (request.staged_graph != null) return request.runStagedSync(input, output);
            if (self.staging) |buffers| {
                @memcpy(&buffers.input, input);
                try request.runSync(&buffers.input, &buffers.output);
                @memcpy(output, &buffers.output);
            } else try request.runSync(input, output);
        }

        pub fn run(self: *Self, input: *const Input, scratch: *Scratch, output: *Output) !void {
            if (!self.initialized) return error.NotPrepared;
            if (self.request != null) {
                try self.runCuda(input, output);
            } else {
                self.runCpu(input, scratch, output);
            }
        }

        fn freePanels(self: *Self) void {
            if (Panels != void) {
                if (self.panels) |panels| self.panel_allocator.destroy(panels);
                self.panels = null;
            }
            if (Compact != void) {
                if (self.compact) |panels| self.panel_allocator.destroy(panels);
                self.compact = null;
            }
        }

        fn freeStaging(self: *Self) void {
            if (self.staging) |buffers| _ = self.gpu.?.api.cudaFreeHost(buffers);
            self.staging = null;
        }

        fn releaseCuda(self: *Self) void {
            if (self.request) |*req| req.deinit();
            self.freeStaging();
            if (self.gpu) |*gpu| gpu.deinit();
            self.request = null;
            self.gpu = null;
        }

        pub fn deinit(self: *Self) void {
            self.releaseCuda();
            self.freePanels();
            self.* = .{};
        }
    };
}
