//! A request owns one non-blocking CUDA stream. All operations in a group
//! are ordered on it. finish() waits only for this request's completion event.
const std = @import("std");
const abi = @import("abi.zig");
const ctx = @import("context.zig");
const Handle = abi.Handle;

/// Borrowed GPU allocation, measured in f32 elements. The pointer must be
/// 256-byte aligned on the current device and stay live until finish().
pub const DeviceBuffer = struct {
    ptr: *anyopaque,
    len: usize,
};

pub fn Request(comptime Model: type) type {
    return struct {
        const Self = @This();
        model: *const Model,
        api: *const abi.Api,
        diagnostic: *ctx.Diagnostic,
        stream: Handle = null,
        start: Handle = null,
        done: Handle = null,
        input: Handle = null,
        output: Handle = null,
        scratch: Handle = null,
        cast_buffer: Handle = null,
        workspace: Handle = null,
        graph_exec: Handle = null,
        buffer_bytes: usize,
        state: enum { idle, recording, completed, failed } = .idle,
        input_ready: bool = false,
        output_ready: bool = false,

        pub fn init(model: *const Model, d: *ctx.Diagnostic) !Self {
            const api = model.api;
            d.* = .{ .device = model.info.device, .operation = "request" };
            var device: c_int = -1;
            try d.runtime(api.cudaGetDevice(&device));
            if (device != model.info.device) return error.WrongDevice;
            const p = &model.plan;
            const sizes = [_]usize{ p.input_len * 4, p.output_len * 4, p.scratch_len * 4, model.workspace_bytes, model.cast_bytes };
            var total: usize = 0;
            for (sizes) |bytes| total = try std.math.add(usize, total, bytes);
            var req: Self = .{ .model = model, .api = api, .diagnostic = d, .buffer_bytes = total };
            errdefer req.deinit();
            try d.runtime(api.cudaStreamCreateWithFlags(&req.stream, abi.cudaStreamNonBlocking));
            try d.runtime(api.cudaEventCreateWithFlags(&req.start, abi.cudaEventDefault));
            try d.runtime(api.cudaEventCreateWithFlags(&req.done, abi.cudaEventDefault));
            req.input = try d.allocate(api, sizes[0]);
            req.output = try d.allocate(api, sizes[1]);
            req.scratch = try d.allocate(api, sizes[2]);
            req.workspace = try d.allocate(api, sizes[3]);
            req.cast_buffer = try d.allocate(api, sizes[4]);
            return req;
        }

        pub fn deinit(self: *Self) void {
            const api = self.api;
            if (self.stream) |s| _ = api.cudaStreamSynchronize(s);
            if (self.graph_exec) |exec| _ = api.graphs.?.cudaGraphExecDestroy(exec);
            for ([_]Handle{ self.cast_buffer, self.workspace, self.scratch, self.output, self.input }) |ptr| {
                if (ptr) |p| _ = api.cudaFree(p);
            }
            if (self.done) |e| _ = api.cudaEventDestroy(e);
            if (self.start) |e| _ = api.cudaEventDestroy(e);
            if (self.stream) |s| _ = api.cudaStreamDestroy(s);
            self.* = undefined;
        }

        fn ready(self: *const Self) !void {
            if (self.state == .recording) return error.RequestBusy;
            if (self.state == .failed) return error.RequestFailed;
        }

        // Drain outstanding copies before returning borrowed host buffers on
        // an error. Discard a failed request instead of reusing stale results.
        fn abort(self: *Self) void {
            _ = self.api.cudaStreamSynchronize(self.stream);
            self.state = .failed;
        }

        fn copy(self: *Self, dst: Handle, src: ?*const anyopaque, count: usize, kind: c_int) !void {
            try self.diagnostic.runtime(self.api.cudaMemcpyAsync(dst, src, count * 4, kind, self.stream));
        }

        pub fn upload(self: *Self, input: []const f32) !void {
            try self.ready();
            if (input.len != self.model.plan.input_len) return error.BufferSizeMismatch;
            errdefer self.abort();
            try self.copy(self.input, input.ptr, input.len, abi.cudaMemcpyHostToDevice);
            try self.diagnostic.runtime(self.api.cudaStreamSynchronize(self.stream));
            self.input_ready = true;
            self.output_ready = false;
        }

        pub fn download(self: *Self, output: []f32) !void {
            try self.ready();
            if (output.len != self.model.plan.output_len) return error.BufferSizeMismatch;
            if (!self.output_ready) return error.OutputNotReady;
            errdefer self.abort();
            try self.copy(output.ptr, self.output, output.len, abi.cudaMemcpyDeviceToHost);
            try self.diagnostic.runtime(self.api.cudaStreamSynchronize(self.stream));
        }

        pub fn begin(self: *Self) !void {
            try self.ready();
            self.diagnostic.* = .{ .device = self.model.info.device, .operation = "begin" };
            errdefer self.abort();
            try self.diagnostic.runtime(self.api.cudaEventRecord(self.start, self.stream));
            self.state = .recording;
        }

        pub fn finish(self: *Self) !void {
            if (self.state != .recording) return error.NotRecording;
            errdefer self.abort();
            try self.diagnostic.runtime(self.api.cudaEventRecord(self.done, self.stream));
            try self.diagnostic.runtime(self.api.cudaEventSynchronize(self.done));
            self.state = .completed;
        }

        pub fn elapsedNs(self: *Self) !u64 {
            if (self.state != .completed) return error.NotCompleted;
            var ms: f32 = undefined;
            try self.diagnostic.runtime(self.api.cudaEventElapsedTime(&ms, self.start, self.done));
            return @intFromFloat(@round(@as(f64, ms) * 1e6));
        }

        pub fn run(self: *Self, input: []const f32, output: []f32) !void {
            if (input.len != self.model.plan.input_len or output.len != self.model.plan.output_len)
                return error.BufferSizeMismatch;
            try self.begin();
            try self.enqueueHost(input, output);
            try self.finish();
        }

        /// Synchronous inference when the caller needs no CUDA event timing.
        /// The stream wait covers both copies. Invalidate any earlier timing.
        pub fn runSync(self: *Self, input: []const f32, output: []f32) !void {
            try self.ready();
            if (input.len != self.model.plan.input_len or output.len != self.model.plan.output_len)
                return error.BufferSizeMismatch;
            self.diagnostic.* = .{ .device = self.model.info.device, .operation = "runSync" };
            self.state = .recording;
            try self.enqueueHost(input, output); // drains on submission failure
            errdefer self.abort();
            self.diagnostic.operation = "cudaStreamSynchronize";
            try self.diagnostic.runtime(self.api.cudaStreamSynchronize(self.stream));
            self.state = .idle;
        }

        /// Host slices must remain valid and unmodified until finish().
        pub fn enqueueHost(self: *Self, input: []const f32, output: []f32) !void {
            if (self.state != .recording) return error.NotRecording;
            errdefer self.abort();
            if (input.len != self.model.plan.input_len or output.len != self.model.plan.output_len)
                return error.BufferSizeMismatch;
            try self.copy(self.input, input.ptr, input.len, abi.cudaMemcpyHostToDevice);
            self.input_ready = true;
            try self.dispatch(self.input, self.output);
            try self.copy(output.ptr, self.output, output.len, abi.cudaMemcpyDeviceToHost);
            self.output_ready = true;
        }

        /// Run against this request's persistent GPU buffers, with no host copies.
        pub fn enqueue(self: *Self) !void {
            if (self.state != .recording) return error.NotRecording;
            errdefer self.abort();
            if (!self.input_ready) return error.InputNotReady;
            try self.dispatch(self.input, self.output);
            self.output_ready = true;
        }

        /// Capture only resident operations, outside a timed group. Uploads
        /// can change values without changing the addresses in this graph.
        /// Each request owns its executable until deinit. Repeated calls reuse it.
        pub fn capture(self: *Self) !void {
            try self.ready();
            if (!self.input_ready) return error.InputNotReady;
            if (self.graph_exec != null) return;
            const graphs = self.api.graphs orelse return error.CudaGraphsUnavailable;
            const d = self.diagnostic;
            self.state = .idle;
            self.output_ready = false;
            // Force lazy library initialization to finish before capture.
            {
                errdefer self.abort();
                try self.dispatch(self.input, self.output);
                try d.runtime(self.api.cudaStreamSynchronize(self.stream));
            }

            d.* = .{ .device = self.model.info.device, .operation = "capture" };
            var graph: Handle = null;
            defer if (graph) |g| {
                _ = graphs.cudaGraphDestroy(g);
            };
            try d.runtime(graphs.cudaStreamBeginCapture(self.stream, abi.cudaStreamCaptureModeThreadLocal));
            // A failed dispatch can still produce a partial graph. Always
            // end capture before synchronizing or releasing this stream.
            self.dispatch(self.input, self.output) catch |err| {
                _ = graphs.cudaStreamEndCapture(self.stream, &graph);
                return err;
            };
            d.* = .{ .device = self.model.info.device, .operation = "capture" };
            try d.runtime(graphs.cudaStreamEndCapture(self.stream, &graph));
            if (graph == null) return error.InvalidCapture;
            var exec: Handle = null;
            errdefer if (exec) |e| {
                _ = graphs.cudaGraphExecDestroy(e);
            };
            try d.runtime(graphs.cudaGraphInstantiate(&exec, graph, 0));
            self.graph_exec = exec orelse return error.InvalidCapture;
        }

        /// Launch the captured sequence once on this request's stream.
        pub fn enqueueReplay(self: *Self) !void {
            if (self.state != .recording) return error.NotRecording;
            errdefer self.abort();
            const exec = self.graph_exec orelse return error.GraphNotCaptured;
            self.diagnostic.* = .{ .device = self.model.info.device, .operation = "replay" };
            try self.diagnostic.runtime(self.api.graphs.?.cudaGraphLaunch(exec, self.stream));
            self.output_ready = true;
        }

        /// Use caller-owned, disjoint CUDA allocations. The caller establishes
        /// readiness before begin() and may consume output after finish().
        pub fn enqueueDevice(self: *Self, input: DeviceBuffer, output: DeviceBuffer) !void {
            if (self.state != .recording) return error.NotRecording;
            errdefer self.abort();
            if (input.len != self.model.plan.input_len or output.len != self.model.plan.output_len)
                return error.BufferSizeMismatch;
            const x = @intFromPtr(input.ptr);
            const y = @intFromPtr(output.ptr);
            if ((x | y) % 256 != 0) return error.MisalignedBuffer;
            if (if (x <= y) y - x < input.len * 4 else x - y < output.len * 4)
                return error.OverlappingBuffers;
            try self.dispatch(input.ptr, output.ptr);
            self.output_ready = false;
        }

        fn tensor(self: *const Self, id: usize, x: Handle, y: Handle) Handle {
            const slot = self.model.plan.slots[id];
            const base = switch (slot.place) {
                .input => x,
                .scratch => self.scratch,
                .output => y,
                .unused => unreachable,
            };
            return ctx.offset(base, slot.offset);
        }

        fn dispatch(self: *Self, x: Handle, y: Handle) !void {
            const model = self.model;
            const p = &model.plan;
            const d = self.diagnostic;
            if (p.steps.len != 0) for (p.steps[0..p.kernel_count], 0..) |step, i| {
                d.select(p, i);
                const src = self.tensor(step.lhs, x, y);
                const dst = self.tensor(step.result, x, y);
                if (step.kind == .matmul) {
                    const g = &model.products[i];
                    if (model.precision == .fp16) {
                        var input = src;
                        var count: u32 = @intCast(p.tensors[step.lhs].len);
                        const args = [_]Handle{ @ptrCast(&input), @ptrCast(&self.cast_buffer), &count };
                        try d.driver(self.api.cuLaunchKernel(model.cast_fn, (count - 1) / 256 + 1, 1, 1, 256, 1, 1, 0, self.stream, &args, null));
                    }
                    try g.launch(self.api, d, model.lt, self.stream, self.workspace, ctx.offset(model.weights, step.weights.?), self.cast_buffer orelse src, dst);
                    if (g.fused or (step.alpha == 1 and step.bias == null and !step.relu)) continue;
                }
                const count = p.slots[step.result].len;
                const other = if (step.rhs) |rhs| self.tensor(rhs, x, y) else if (step.bias) |bias| ctx.offset(model.weights, bias) else null;
                const period = if (step.rhs != null) count else if (step.bias != null) d.n else 0;
                try self.pointwise(if (step.kind == .matmul) dst else src, other, dst, @intCast(count), @intCast(period), step.relu or step.kind == .relu, step.alpha);
            };
            if (p.tensors[0].output_offset) |off| try self.copy(ctx.offset(y, off), x, p.input_len, abi.cudaMemcpyDeviceToDevice);
        }

        fn pointwise(self: *Self, src: Handle, other: Handle, dst: Handle, count: u32, period: u32, relu: bool, alpha: f32) !void {
            var values = .{ src, other, dst, count, period, @as(u32, @intFromBool(relu)), alpha };
            const args = [_]Handle{ @ptrCast(&values[0]), @ptrCast(&values[1]), @ptrCast(&values[2]), &values[3], &values[4], &values[5], &values[6] };
            const blocks = (count - 1) / 256 + 1;
            try self.diagnostic.driver(self.api.cuLaunchKernel(self.model.pointwise, blocks, 1, 1, 256, 1, 1, 0, self.stream, &args, null));
        }
    };
}
