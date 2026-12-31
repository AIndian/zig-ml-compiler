//! Opt-in synchronous submission of one resident inference at a time.
//! A burst of slow start events can follow a submitting thread. Switch
//! submitters on measured stalls, leaving placement and priority to the OS.
const std = @import("std");
const abi = @import("abi.zig");
const Io = std.Io;
const clock = Io.Clock.awake;

const Stats = struct {
    local_calls: usize = 0,
    worker_calls: usize = 0,
    slow_starts: usize = 0,
    switches: usize = 0,
};

const Guard = struct {
    local_calls: usize = 0,
    slow_calls: usize = 0,
    trips: usize = 0,
    recovery_calls: usize = 0,
    remaining: u8 = 0,
};

/// Keep both this object and the replay-enabled request at stable addresses
/// until deinit. The caller owns the request between calls. Never use it
/// concurrently. The supplied Io must support clocks and cross-thread waits.
pub fn Resident(comptime Request: type) type {
    return struct {
        const Self = @This();

        io: Io = undefined,
        req: *Request = undefined,
        thread: ?std.Thread = null,
        start: Io.Event = .unset,
        returned: Io.Event = .unset,
        stop: bool = false,
        result: anyerror!bool = false,
        handoff_limit: u8 = 1,
        remaining: u8 = 0,
        history: u8 = 0,
        stats: Stats = .{},
        guard: Guard = .{},
        local_history: u8 = 0,

        pub fn init(self: *Self, req: *Request, io: Io) !void {
            return self.initialize(req, io, 1);
        }

        /// During a burst, hand off up to four successive starts. Each
        /// inference still has its own completion wait on the caller.
        pub fn initBurst(self: *Self, req: *Request, io: Io) !void {
            return self.initialize(req, io, 4);
        }

        fn initialize(self: *Self, req: *Request, io: Io, limit: u8) !void {
            if (self.thread != null) return error.AlreadyInitialized;
            if (!req.replay_enabled) return error.GraphNotCaptured;
            if (req.state == .recording) return error.RequestBusy;
            if (req.state == .failed) return error.RequestFailed;
            var context: abi.Handle = null;
            const d = req.diagnostic;
            d.operation = "cuStreamGetCtx";
            try d.driver(req.api.cuStreamGetCtx(req.stream, &context));
            if (context == null) return error.MissingStreamContext;
            self.* = .{ .io = io, .req = req, .handoff_limit = limit };
            self.thread = try std.Thread.spawn(.{}, serve, .{ self, context });
            self.returned.waitUncancelable(io);
            self.returned.reset();
            _ = self.result catch |err| {
                self.thread.?.join();
                self.thread = null;
                return err;
            };
        }

        pub fn deinit(self: *Self) void {
            const thread = self.thread orelse return;
            self.stop = true;
            self.start.set(self.io);
            thread.join();
            self.* = .{};
        }

        fn serve(self: *Self, context: abi.Handle) void {
            // Bind the actual stream context, including a private context,
            // without changing the current device on the caller.
            const req = self.req;
            req.diagnostic.operation = "cuCtxSetCurrent";
            req.diagnostic.driver(req.api.cuCtxSetCurrent(context)) catch |err| {
                self.result = err;
                self.returned.set(self.io);
                return;
            };
            defer _ = req.api.cuCtxSetCurrent(null);
            self.returned.set(self.io);
            while (true) {
                self.start.waitUncancelable(self.io);
                self.start.reset();
                if (self.stop) return;
                self.result = self.submit();
                // Inspect the request state only while we own it. Once the
                // caller wakes it can finish and update the remaining count.
                const again = self.remaining > 1 and !(self.result catch true);
                self.returned.set(self.io);
                if (again) self.awaitNextStart();
            }
        }

        // A second wakeup can cost as much as the original stall. Stay
        // responsive for one short GPU execution, then park on the event.
        // Both bounds also apply if the caller pauses or its clock stalls.
        fn awaitNextStart(self: *Self) void {
            const start = clock.now(self.io);
            for (0..160) |_| {
                for (0..64) |_| {
                    if (self.start.isSet()) return;
                    std.atomic.spinLoopHint();
                }
                if (start.durationTo(clock.now(self.io)).toNanoseconds() >= 100_000) return;
            }
        }

        /// Prefer a single local launch. A majority of slow predictions in
        /// eight calls distinguishes a sustained stall from periodic spikes.
        /// Switch only future calls to adaptive submission for a bounded
        /// interval. Never time out, retry or drop the current prediction.
        pub fn runGuarded(self: *Self, limit_ns: u64) !void {
            if (self.thread == null) return error.NotInitialized;
            const state = &self.guard;
            if (state.remaining > 0) {
                try self.run();
                state.remaining -= 1;
                state.recovery_calls += 1;
                return;
            }
            const before = clock.now(self.io);
            if (self.req.timed_exec != null) {
                try self.req.runTimedReplay();
            } else {
                try self.req.begin();
                try self.req.enqueue();
                try self.req.finish();
            }
            const slow = before.durationTo(clock.now(self.io)).toNanoseconds() > limit_ns;
            state.local_calls += 1;
            state.slow_calls += @intFromBool(slow);
            self.local_history = (self.local_history << 1) | @as(u8, @intFromBool(slow));
            if (@popCount(self.local_history) >= 5) {
                state.trips += 1;
                state.remaining = 64;
                self.local_history = 0;
            }
        }

        fn submit(self: *Self) !bool {
            const req = self.req;
            const before = clock.now(self.io);
            try req.begin();
            const elapsed = before.durationTo(clock.now(self.io));
            try req.enqueue();
            return elapsed.toNanoseconds() > 12_000;
        }

        /// Exactly one start, inference, final event and wait. The worker
        /// returns errors to the caller without retrying a partial launch.
        pub fn run(self: *Self) !void {
            if (self.thread == null) return error.NotInitialized;
            const handed_off = self.remaining != 0;
            const slow = if (handed_off) blk: {
                // Only the receiving thread resets each signal. The caller
                // cannot touch the request again until the worker replies.
                self.start.set(self.io);
                self.returned.waitUncancelable(self.io);
                self.returned.reset();
                break :blk try self.result;
            } else try self.submit();
            // The caller always records and waits for the final event on
            // the original stream. Only start + launch can change threads.
            try self.req.finish();
            if (handed_off) self.stats.worker_calls += 1 else self.stats.local_calls += 1;
            self.stats.slow_starts += @intFromBool(slow);
            // Return to local submission immediately if the helper stalls.
            if (handed_off) {
                self.remaining = if (slow) 0 else self.remaining - 1;
                return;
            }
            // Two delayed starts in eight local calls arm a bounded handoff.
            self.history = (self.history << 1) | @as(u8, @intFromBool(slow));
            if (@popCount(self.history) >= 2) {
                self.history = 0;
                self.remaining = self.handoff_limit;
                self.stats.switches += 1;
            }
        }
    };
}
