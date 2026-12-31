//! A request owns one non-blocking CUDA stream. All operations in a group
//! are ordered on it. finish() waits only for this request's completion event.
const std = @import("std");
const abi = @import("abi.zig");
const ctx = @import("context.zig");
const Handle = abi.Handle;
const TransferKernels = @import("transfer.zig").Transfers;

/// Borrowed GPU allocation, measured in f32 elements. The pointer must be
/// 256-byte aligned on the current device and stay live until finish().
pub const DeviceBuffer = struct {
    ptr: *anyopaque,
    len: usize,
};

pub fn Request(comptime Model: type) type {
    return struct {
        const Self = @This();
        /// Packed layers have just one node per inference. Amortize their
        /// launch cost without tripling graph size for multi-node plans.
        pub fn queueWidth(self: *const Self) u8 {
            return if (self.model.usesDense128()) 24 else 8;
        }
        const Transfers = struct {
            input: []const f32,
            output: []f32,
        };
        const Capture = union(enum) {
            resident,
            timed,
            transfers: Transfers,
            staged: struct { kernels: *const TransferKernels, capture_done: bool },
            mapped: *anyopaque,
        };
        const StagedGraph = struct {
            input: []f32,
            output: []f32,
            kernels: TransferKernels,
            captured_done: bool,
            stream_wait: bool,
            exec: *anyopaque,
        };
        const MappedOutput = struct {
            values: []f32,
            exec: *anyopaque,
        };
        const BoundGraph = struct {
            buffers: Transfers,
            exec: *anyopaque,

            fn matches(self: BoundGraph, input: []const f32, output: []f32) bool {
                // Lengths have already been checked against the model.
                return self.buffers.input.ptr == input.ptr and self.buffers.output.ptr == output.ptr;
            }
        };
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
        timed_exec: Handle = null,
        replay_enabled: bool = false,
        queued_exec: Handle = null,
        queued_calls: u8 = 0,
        first_enqueue: bool = true,
        bound_graph: ?BoundGraph = null,
        staged_graph: ?StagedGraph = null,
        mapped_output: ?MappedOutput = null,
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
            // A fused residual never materializes the plan's intermediate.
            const scratch_len = if (model.usesResidual128()) 0 else p.scratch_len;
            const sizes = [_]usize{ p.input_len * 4, p.output_len * 4, scratch_len * 4, model.workspace_bytes, model.cast_bytes };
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
            if (self.state == .recording) self.flushQueued() catch {};
            if (self.stream) |s| _ = api.cudaStreamSynchronize(s);
            self.unbindTransfers();
            self.disableStagedReplay();
            if (self.mapped_output) |mapped| {
                _ = api.graphs.?.cudaGraphExecDestroy(mapped.exec);
                _ = api.cudaFreeHost(mapped.values.ptr);
            }
            if (self.queued_exec) |exec| _ = api.graphs.?.cudaGraphExecDestroy(exec);
            if (self.timed_exec) |exec| _ = api.graphs.?.cudaGraphExecDestroy(exec);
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
            self.queued_calls = 0;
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
            self.first_enqueue = true;
            self.state = .recording;
        }

        pub fn finish(self: *Self) !void {
            if (self.state != .recording) return error.NotRecording;
            errdefer self.abort();
            try self.flushQueued();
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
            errdefer self.abort();
            try self.submitHost(input, output);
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
            try self.flushQueued();
            try self.submitHost(input, output);
        }

        fn submitHost(self: *Self, input: []const f32, output: []f32) !void {
            if (self.bound_graph) |graph| {
                if (graph.matches(input, output)) {
                    try self.launchExec(graph.exec, "replayTransfers");
                    self.input_ready = true;
                    self.output_ready = true;
                    return;
                }
            }
            try self.copy(self.input, input.ptr, input.len, abi.cudaMemcpyHostToDevice);
            self.input_ready = true;
            try self.dispatchOwned();
            try self.copy(output.ptr, self.output, output.len, abi.cudaMemcpyDeviceToHost);
            self.output_ready = true;
        }

        /// Run against this request's persistent GPU buffers, with no host copies.
        pub fn enqueue(self: *Self) !void {
            if (self.state != .recording) return error.NotRecording;
            errdefer self.abort();
            if (!self.input_ready) return error.InputNotReady;
            if (self.queued_exec) |exec| {
                if (self.first_enqueue) {
                    self.first_enqueue = false;
                    try self.launchGraph();
                } else {
                    self.queued_calls += 1;
                    if (self.queued_calls == self.queueWidth()) {
                        try self.launchExec(exec, "queuedReplay");
                        self.queued_calls = 0;
                    }
                }
            } else try self.dispatchOwned();
            self.output_ready = true;
        }

        // Preserve stream order before any copy, explicit replay, borrowed
        // dispatch or completion event. Never pad a group with extra inferences.
        fn flushQueued(self: *Self) !void {
            while (self.queued_calls != 0) : (self.queued_calls -= 1)
                try self.launchGraph();
        }

        // The resident graph only references request-owned device addresses.
        // Unbound host copies, caller-owned device buffers and events stay outside it.
        fn dispatchOwned(self: *Self) !void {
            if (self.replay_enabled) return self.launchGraph();
            try self.dispatch(self.input, self.output);
        }

        /// Opt into graph dispatch for enqueue, enqueueHost, run and runSync.
        /// Prepare once before serving requests. A fresh request may warm up
        /// with zeros, but still needs a real upload before resident execution.
        pub fn enableReplay(self: *Self) !void {
            try self.ready();
            try self.prepareGraph();
            self.replay_enabled = true;
        }

        /// Capture one inference between two external timing events. No
        /// input, output or event addresses change between launches.
        pub fn enableTimedReplay(self: *Self) !void {
            try self.ready();
            if (!self.replay_enabled) return error.GraphNotCaptured;
            if (self.timed_exec == null) self.timed_exec = try self.captureGraph(.timed, 1);
        }

        /// Execute exactly one resident call with an event pair and one
        /// completion wait. The graph records both events on this stream.
        pub fn runTimedReplay(self: *Self) !void {
            try self.ready();
            const exec = self.timed_exec orelse return error.GraphNotCaptured;
            if (!self.input_ready) return error.InputNotReady;
            self.state = .recording;
            errdefer self.abort();
            try self.launchExec(exec, "timedReplay");
            try self.diagnostic.runtime(self.api.cudaEventSynchronize(self.done));
            self.output_ready = true;
            self.state = .completed;
        }

        /// Opt into grouping resident enqueue() calls on FP32 models.
        /// Capture each complete dispatch, including all cuBLASLt products,
        /// pointwise operations and exported tensors on the same stream.
        /// Each begin/finish group submits the first call immediately, then
        /// replays queueWidth() consecutive calls. Only finish() guarantees
        /// completion. Use ordinary replay when submitting other stream work
        /// outside this request between calls.
        pub fn enableQueuedReplay(self: *Self) !void {
            try self.ready();
            if (!self.replay_enabled) return error.GraphNotCaptured;
            if (self.model.precision != .fp32) return error.UnsupportedQueuedReplay;
            if (self.queued_exec != null) return;
            self.state = .idle;
            self.output_ready = false;
            self.queued_exec = try self.captureGraph(.resident, self.queueWidth());
        }

        /// Capture a second graph whose packed kernel writes directly to a
        /// request-owned page-locked result. The ordinary device output and
        /// resident graph stay available. No caller address is captured.
        pub fn enableMappedOutput(self: *Self, byte_limit: usize) !void {
            try self.ready();
            if (!self.replay_enabled) return error.GraphNotCaptured;
            if (!self.model.usesDense128()) return error.UnsupportedMappedOutput;
            const n = self.model.plan.output_len;
            const bytes = n * @sizeOf(f32);
            if (bytes > byte_limit) return error.MappedOutputTooLarge;
            if (self.mapped_output != null) return;
            const mapping = self.api.mapping orelse return error.UnsupportedMappedOutput;
            const d = self.diagnostic;
            d.operation = "cudaHostAlloc";
            var host: Handle = null;
            try d.runtime(mapping.cudaHostAlloc(&host, bytes, abi.cudaHostAllocMapped));
            const ptr = host orelse return error.DeviceOutOfMemory;
            errdefer _ = self.api.cudaFreeHost(ptr);
            d.operation = "cudaHostGetDevicePointer";
            var device: Handle = null;
            try d.runtime(mapping.cudaHostGetDevicePointer(&device, ptr, 0));
            const values: [*]f32 = @ptrCast(@alignCast(ptr));
            // Publish only after capture succeeds. A fallible initializer
            // could otherwise leave a partial value pointing at freed memory.
            const exec = try self.captureGraph(.{ .mapped = device orelse return error.UnsupportedMappedOutput }, 1);
            self.mapped_output = .{ .values = values[0..n], .exec = exec };
        }

        /// One timed host prediction. Upload the current input, let the GPU
        /// write the mapped result, then publish it only after the event wait.
        /// The uploaded input can be replayed. No new device result exists.
        pub fn runMapped(self: *Self, input: []const f32, output: []f32) !void {
            try self.ready();
            const mapped = self.mapped_output orelse return error.MappedOutputNotEnabled;
            if (input.len != self.model.plan.input_len or output.len != mapped.values.len)
                return error.BufferSizeMismatch;
            try self.begin();
            {
                errdefer self.abort();
                try self.copy(self.input, input.ptr, input.len, abi.cudaMemcpyHostToDevice);
                self.input_ready = true;
                self.output_ready = false;
                try self.launchExec(mapped.exec, "mappedOutput");
            }
            try self.finish();
            @memcpy(output, mapped.values);
        }

        /// Prepare a request-owned pair of mapped host buffers. Two copy
        /// kernels and the complete model execute in one graph submission.
        /// The model always reads and writes its ordinary device buffers.
        pub fn enableStagedReplay(self: *Self, byte_limit: usize) !void {
            try self.prepareStaging(byte_limit, false);
        }

        /// Reserve this request's stream for synchronous host predictions.
        /// Skip completion nodes for callers that do not request event times.
        /// A timed run still records both events outside the graph.
        pub fn enableStagedStreamReplay(self: *Self, byte_limit: usize) !void {
            try self.prepareStaging(byte_limit, true);
        }

        fn prepareStaging(self: *Self, byte_limit: usize, stream_wait: bool) !void {
            try self.ready();
            if (!self.replay_enabled) return error.GraphNotCaptured;
            const n = self.model.plan.input_len;
            const m = self.model.plan.output_len;
            if (n > byte_limit / 4 or m > byte_limit / 4 - n) return error.StagingTooLarge;
            if (self.staged_graph) |s| {
                if (s.stream_wait != stream_wait) return error.StagingModeMismatch;
                return;
            }
            const mapping = self.api.mapping orelse return error.UnsupportedTransfers;
            var memory: Handle = null;
            const d = self.diagnostic;
            d.operation = "cudaHostAlloc";
            try d.runtime(mapping.cudaHostAlloc(&memory, (n + m) * 4, abi.cudaHostAllocMapped));
            const ptr = memory orelse return error.DeviceOutOfMemory;
            errdefer _ = self.api.cudaFreeHost(ptr);
            const values: [*]f32 = @ptrCast(@alignCast(ptr));
            const input = values[0..n];
            const output = values[n .. n + m];
            var kernels = try TransferKernels.init(self.api, d, input, output);
            errdefer kernels.deinit(self.api);
            const capture_done = !stream_wait and self.api.graphs.?.cudaEventRecordWithFlags != null;
            const exec = try self.captureGraph(.{ .staged = .{ .kernels = &kernels, .capture_done = capture_done } }, 1);
            self.staged_graph = .{
                .input = input,
                .output = output,
                .kernels = kernels,
                .exec = exec,
                .captured_done = capture_done,
                .stream_wait = stream_wait,
            };
        }

        /// A synchronous prediction with a timed GPU span. Both CPU copies
        /// are part of the call, outside the stream's timing events.
        pub fn runStaged(self: *Self, input: []const f32, output: []f32) !void {
            try self.predictStaged(input, output, true);
        }

        /// Wait on the completion event or the dedicated stream, as prepared.
        pub fn runStagedSync(self: *Self, input: []const f32, output: []f32) !void {
            try self.predictStaged(input, output, false);
        }

        fn predictStaged(self: *Self, input: []const f32, output: []f32, comptime timed: bool) !void {
            try self.ready();
            const staged = if (self.staged_graph) |*s| s else return error.StagingNotEnabled;
            if (input.len != staged.input.len or output.len != staged.output.len) return error.BufferSizeMismatch;
            @memcpy(staged.input, input);
            if (timed) try self.begin() else self.state = .recording;
            errdefer self.abort();
            try self.launchExec(staged.exec, "stagedReplay");
            if (!timed and staged.stream_wait) {
                self.diagnostic.operation = "cudaStreamSynchronize";
                try self.diagnostic.runtime(self.api.cudaStreamSynchronize(self.stream));
            } else {
                if (!staged.captured_done) try self.diagnostic.runtime(self.api.cudaEventRecord(self.done, self.stream));
                try self.diagnostic.runtime(self.api.cudaEventSynchronize(self.done));
            }
            self.state = if (timed) .completed else .idle;
            self.input_ready = true;
            self.output_ready = true;
            @memcpy(output, staged.output);
        }

        pub fn disableStagedReplay(self: *Self) void {
            // Staged predictions are synchronous, even on the abort path.
            if (self.staged_graph) |*staged| {
                _ = self.api.graphs.?.cudaGraphExecDestroy(staged.exec);
                staged.kernels.deinit(self.api);
                _ = self.api.cudaFreeHost(staged.input.ptr);
                self.staged_graph = null;
            }
        }

        /// Bind a disjoint pair of page-locked buffers for host calls.
        /// Keep both buffers live until the stream is drained and the binding
        /// is released. In particular, finish an enqueueHost group first.
        /// Other addresses still take the ordinary host path.
        pub fn bindTransfers(self: *Self, input: []const f32, output: []f32) !void {
            try self.ready();
            if (!self.replay_enabled) return error.GraphNotCaptured;
            if (self.bound_graph != null) return error.AlreadyBound;
            if (input.len != self.model.plan.input_len or output.len != self.model.plan.output_len)
                return error.BufferSizeMismatch;
            const x = @intFromPtr(input.ptr);
            const y = @intFromPtr(output.ptr);
            if (if (x <= y) y - x < input.len * 4 else x - y < output.len * 4)
                return error.OverlappingBuffers;
            const buffers: Transfers = .{ .input = input, .output = output };
            const exec = try self.captureGraph(.{ .transfers = buffers }, 1);
            self.bound_graph = .{ .buffers = buffers, .exec = exec };
        }

        /// An asynchronous bound launch can still own both buffers. Drain
        /// it before releasing the binding, preserving the active group.
        pub fn unbindTransfers(self: *Self) void {
            if (self.bound_graph) |graph| {
                if (self.state == .recording) {
                    self.diagnostic.operation = "unbindTransfers";
                    self.diagnostic.runtime(self.api.cudaStreamSynchronize(self.stream)) catch self.abort();
                }
                _ = self.api.graphs.?.cudaGraphExecDestroy(graph.exec);
                self.bound_graph = null;
            }
        }

        /// Capture only resident operations, outside a timed group. Uploads
        /// can change values without changing the addresses in this graph.
        /// Each request owns its executable until deinit. Repeated calls reuse it.
        pub fn capture(self: *Self) !void {
            try self.ready();
            if (!self.input_ready) return error.InputNotReady;
            try self.prepareGraph();
        }

        fn prepareGraph(self: *Self) !void {
            if (self.graph_exec != null) return;
            if (self.api.graphs == null) return error.CudaGraphsUnavailable;
            const d = self.diagnostic;
            self.state = .idle;
            self.output_ready = false;
            // Force lazy library initialization to finish before capture.
            {
                errdefer self.abort();
                if (!self.input_ready) {
                    d.* = .{ .device = self.model.info.device, .operation = "cudaMemsetAsync" };
                    try d.runtime(self.api.cudaMemsetAsync(self.input, 0, self.model.plan.input_len * 4, self.stream));
                }
                try self.dispatch(self.input, self.output);
                try d.runtime(self.api.cudaStreamSynchronize(self.stream));
            }
            self.graph_exec = try self.captureGraph(.resident, 1);
        }

        fn recordGraph(self: *Self, target: Capture, count: usize) !void {
            if (target == .timed) try self.recordExternal(self.start);
            if (target == .staged) try target.staged.kernels.upload(self.api, self.diagnostic, self.stream, self.input);
            if (target == .transfers) try self.copy(self.input, target.transfers.input.ptr, target.transfers.input.len, abi.cudaMemcpyHostToDevice);
            const output = if (target == .mapped) target.mapped else self.output;
            for (0..count) |_| try self.dispatch(self.input, output);
            if (target == .staged) try target.staged.kernels.download(self.api, self.diagnostic, self.stream, self.output);
            if (target == .transfers) try self.copy(target.transfers.output.ptr, self.output, target.transfers.output.len, abi.cudaMemcpyDeviceToHost);
            if (target == .timed or (target == .staged and target.staged.capture_done))
                try self.recordExternal(self.done);
        }

        fn recordExternal(self: *Self, event: Handle) !void {
            self.diagnostic.operation = "cudaEventRecordWithFlags";
            const record = self.api.graphs.?.cudaEventRecordWithFlags orelse return error.ExternalEventsUnavailable;
            try self.diagnostic.runtime(record(event, self.stream, abi.cudaEventRecordExternal));
        }

        fn captureGraph(self: *Self, target: Capture, count: usize) !*anyopaque {
            const graphs = self.api.graphs.?;
            const d = self.diagnostic;
            d.* = .{ .device = self.model.info.device, .operation = "capture" };
            var graph: Handle = null;
            defer if (graph) |g| {
                _ = graphs.cudaGraphDestroy(g);
            };
            try d.runtime(graphs.cudaStreamBeginCapture(self.stream, abi.cudaStreamCaptureModeThreadLocal));
            // A failed dispatch can still produce a partial graph. Always
            // end capture before synchronizing or releasing this stream.
            self.recordGraph(target, count) catch |err| {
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
            return exec orelse error.InvalidCapture;
        }

        /// Launch the captured sequence once on this request's stream.
        pub fn enqueueReplay(self: *Self) !void {
            if (self.state != .recording) return error.NotRecording;
            errdefer self.abort();
            try self.flushQueued();
            try self.launchGraph();
            self.output_ready = true;
        }

        fn launchGraph(self: *Self) !void {
            const exec = self.graph_exec orelse return error.GraphNotCaptured;
            if (!self.input_ready) return error.InputNotReady;
            try self.launchExec(exec, "replay");
        }

        fn launchExec(self: *Self, exec: *anyopaque, operation: []const u8) !void {
            self.diagnostic.* = .{ .device = self.model.info.device, .operation = operation };
            try self.diagnostic.runtime(self.api.graphs.?.cudaGraphLaunch(exec, self.stream));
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
            try self.flushQueued();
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
            // Both packed variants consume the input and write the sole output.
            // Use the supplied addresses for borrowed buffers as well as replay.
            if (p.steps.len != 0 and model.usesDense128()) {
                d.select(p, 0);
                return model.products[0].launch(self.api, d, model.lt, self.stream, self.workspace, model.weights, x, y);
            }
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
