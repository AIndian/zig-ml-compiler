//! Whole-graph dispatch for fixed FP32 models with host inputs and outputs.
//! The caller explicitly supplies a calibration input outside inference.
//! Cache entries are local to one compiled model type and CUDA configuration.
const std = @import("std");
const cuda = @import("../cuda.zig");
const ctx = @import("context.zig");
const clock = std.Io.Clock.awake;

pub const Options = struct {
    workspace_limit: usize = 8 * 1024 * 1024,
    /// Bound explicit model and request allocations, excluding driver state.
    device_limit: usize = std.math.maxInt(usize),
    /// Maximum page-locked host bytes for both transfers. Zero disables staging.
    pinned_limit: usize = 1024 * 1024,
};

pub const Decision = struct {
    device: enum { cpu, cuda } = .cpu,
    reason: enum { unknown, unavailable, memory, measured, invalid_output } = .unknown,
    cache_hit: bool = false,
    cpu_ns: u64 = 0,
    cuda_ns: u64 = 0,
    direct_ns: u64 = 0,
    staged_ns: ?u64 = null,
    /// Host bytes used to measure the CUDA candidate, even if CPU won.
    pinned_bytes: usize = 0,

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
        const Key = struct { info: ctx.Info, options: Options };
        pub const Cache = struct {
            pub const compiled_model = Model;
            key: ?Key = null,
            decision: Decision = .{},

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
        initialized: bool = false,

        /// Initialize in place: request references this object's model and
        /// diagnostic. Keep this address, the API and the weights stable.
        /// Without an input, only a matching cache entry may select CUDA.
        pub fn init(self: *Self, io: std.Io, api: ?*const cuda.Api, params: *const Params, sample: ?*const Input, cache: *Cache, options: Options) !void {
            if (self.initialized) return error.AlreadyPrepared;
            self.* = .{ .params = params, .initialized = true };
            const driver = api orelse {
                self.decision.reason = .unavailable;
                return;
            };
            self.select(io, driver, sample, cache, options) catch |err| {
                self.release();
                self.cause = err;
                self.decision = .{ .reason = if (err == error.DeviceOutOfMemory) .memory else .unavailable };
            };
        }

        fn select(self: *Self, io: std.Io, api: *const cuda.Api, sample: ?*const Input, cache: *Cache, options: Options) !void {
            const d = &self.diagnostic;
            const info = try cuda.probe(api, d);
            const key: Key = .{ .info = info, .options = options };
            const hit = cache.key != null and std.meta.eql(cache.key.?, key);
            if (!hit) cache.clear();
            if (hit and cache.decision.device == .cpu) {
                self.decision = cache.decision;
                self.decision.cache_hit = true;
                return;
            }
            if (!hit and sample == null) return;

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

            self.gpu = try cuda.prepare(api, Model.plan, self.params, .{ .workspace_limit = limit }, d);
            self.request = try self.gpu.?.request(d);
            if (@sizeOf(Staging) != 0 and @sizeOf(Staging) <= options.pinned_limit and
                (!hit or cache.decision.useStaging()))
            {
                var memory: ?*anyopaque = null;
                d.operation = "cudaMallocHost";
                try d.runtime(api.cudaMallocHost(&memory, @sizeOf(Staging)));
                self.staging = @ptrCast(@alignCast(memory orelse return error.DeviceOutOfMemory));
            }
            if (hit) {
                self.decision = cache.decision;
                self.decision.cache_hit = true;
                return;
            }
            self.decision = try self.calibrate(io, sample.?);
            if (self.decision.reason == .measured and self.staging != null)
                self.decision.pinned_bytes = @sizeOf(Staging);
            if (self.decision.device == .cpu) {
                self.release();
            } else if (!self.decision.useStaging()) {
                self.freeStaging();
            }
            if (self.decision.reason == .measured)
                cache.* = .{ .key = key, .decision = self.decision };
        }

        fn valid(expected: *const Output, output: *const Output) bool {
            for (expected, output) |a, b| {
                if (!std.math.isFinite(a) or !std.math.isFinite(b) or @abs(a - b) > 1e-5 + 1e-4 * @abs(a))
                    return false;
            }
            return true;
        }

        fn calibrate(self: *Self, io: std.Io, sample: *const Input) !Decision {
            const alloc = std.heap.page_allocator;
            const scratch = try alloc.create(Scratch);
            defer alloc.destroy(scratch);
            const expected = try alloc.create(Output);
            defer alloc.destroy(expected);
            const output = try alloc.create(Output);
            defer alloc.destroy(output);
            const staged = if (self.staging != null) try alloc.create(Output) else null;
            defer if (staged) |p| alloc.destroy(p);

            // Production reuses the same backend. Alternating every call can
            // evict CPU weights and includes GPU wake-up costs on each trial.
            // Rotate the three paths so each gets the first, middle and last
            // position once. Without staging, alternate the two remaining paths.
            const blocks = 3;
            const per_block = 9;
            const warmups = 6;
            const Path = enum { cpu, direct, pinned };
            const paths: []const Path = if (staged != null) &.{ .cpu, .pinned, .direct } else &.{ .cpu, .direct };
            var timings: [3][blocks * per_block]u64 = undefined;
            for (0..blocks) |block| {
                for (0..paths.len) |j| {
                    const path = paths[(block + j) % paths.len];
                    for (0..warmups + per_block) |i| {
                        const start = clock.now(io);
                        switch (path) {
                            .cpu => {
                                std.mem.doNotOptimizeAway(sample);
                                Model.run(sample, self.params, scratch, expected);
                                std.mem.doNotOptimizeAway(expected);
                            },
                            .direct => try self.request.?.run(sample, output),
                            .pinned => try self.runCuda(sample, staged.?),
                        }
                        const ns: u64 = @intCast(start.durationTo(clock.now(io)).toNanoseconds());
                        if (i >= warmups) timings[@backingInt(path)][block * per_block + i - warmups] = ns;
                    }
                }
                if (!valid(expected, output) or (staged != null and !valid(expected, staged.?)))
                    return .{ .reason = .invalid_output };
            }
            for (timings[0..paths.len]) |*values| std.mem.sort(u64, values, {}, std.sort.asc(u64));
            const middle = blocks * per_block / 2;
            const cpu = timings[@backingInt(Path.cpu)][middle];
            const direct = timings[@backingInt(Path.direct)][middle];
            const pinned = if (staged != null) timings[@backingInt(Path.pinned)][middle] else null;
            const gpu = @min(direct, pinned orelse direct);
            return .{
                .device = if (gpu < cpu) .cuda else .cpu,
                .reason = .measured,
                .cpu_ns = cpu,
                .cuda_ns = gpu,
                .direct_ns = direct,
                .staged_ns = pinned,
            };
        }

        // Always measure the whole host-to-host operation, including both
        // CPU copies. Never publish staged bytes after a failed completion.
        fn runCuda(self: *Self, input: *const Input, output: *Output) !void {
            const request = &self.request.?;
            if (self.staging) |buffers| {
                @memcpy(&buffers.input, input);
                try request.run(&buffers.input, &buffers.output);
                @memcpy(output, &buffers.output);
            } else try request.run(input, output);
        }

        pub fn run(self: *Self, input: *const Input, scratch: *Scratch, output: *Output) !void {
            if (!self.initialized) return error.NotPrepared;
            if (self.request != null) {
                try self.runCuda(input, output);
            } else {
                Model.run(input, self.params, scratch, output);
            }
        }

        fn freeStaging(self: *Self) void {
            if (self.staging) |buffers| _ = self.gpu.?.api.cudaFreeHost(buffers);
            self.staging = null;
        }

        fn release(self: *Self) void {
            if (self.request) |*req| req.deinit();
            self.freeStaging();
            if (self.gpu) |*gpu| gpu.deinit();
            self.request = null;
            self.gpu = null;
        }

        pub fn deinit(self: *Self) void {
            self.release();
            self.* = .{};
        }
    };
}
