//! Lower a validated DAG to one CPU schedule shared by both frontends.
const std = @import("std");
const ir = @import("ir.zig");
const backend = @import("backend.zig");
const Id = ir.Id;
const Shape = ir.Shape;

pub const Options = struct {
    optimize: bool = true,
    device: backend.Device = .cpu,
};

pub const Op = union(enum) { matmul: Shape, bias: usize, relu };

/// Adapt the original chain syntax, preserving its stricter operator grammar.
pub fn lower(input: Shape, comptime ops: []const Op) !GraphPlan(ops.len) {
    _ = try input.elements();
    if (ops.len == 0) return error.EmptyGraph;
    var nodes: [ops.len]ir.Node = undefined;
    for (ops, 0..) |op, i| {
        if (i == 0 and op != .matmul) return error.ExpectedMatmul;
        nodes[i] = switch (op) {
            .matmul => |weights| .{ .matmul = .{ .src = i, .weights = weights } },
            .bias => |width| blk: {
                if (ops[i - 1] != .matmul) return error.BiasMustFollowMatmul;
                break :blk .{ .bias = .{ .src = i, .width = width } };
            },
            .relu => .{ .relu = i },
        };
    }
    return GraphPlan(ops.len).init(.{ .input = input, .nodes = &nodes, .outputs = &.{ops.len} }, .{});
}

/// Bounded storage lets the same logic run at comptime and runtime. The
/// completed plan owns every field it needs, including inferred shapes.
pub fn GraphPlan(comptime capacity: usize) type {
    return struct {
        const Self = @This();
        tensors: [capacity + 1]ir.Tensor = undefined,
        slots: [capacity + 1]backend.Slot = @splat(.{}),
        steps: [capacity]backend.Step = undefined,
        node_count: usize,
        kernel_count: usize = 0,
        input_len: usize,
        param_len: usize,
        output_len: usize,
        scratch_len: usize = 0,
        chain: bool = false,
        optimized: bool,

        pub fn init(g: ir.Graph, opts: Options) !Self {
            if (opts.device != .cpu) return error.UnsupportedDevice;
            var self: Self = .{
                .node_count = g.nodes.len,
                .input_len = try g.input.elements(),
                .param_len = 0,
                .output_len = 0,
                .optimized = opts.optimize,
            };
            var order: [capacity]Id = undefined;
            const sizes = try ir.verify(g, &self.tensors, &order);
            self.param_len = sizes.params;
            self.output_len = sizes.outputs;
            self.slots[0] = .{ .place = .input, .len = self.input_len };
            if (capacity != 0) {
                self.schedule(g, order[0..g.nodes.len]);
                try self.allocate();
            }
            return self;
        }

        fn schedule(self: *Self, g: ir.Graph, order: []const Id) void {
            var needed: [capacity + 1]bool = @splat(!self.optimized);
            var uses: [capacity + 1]usize = @splat(0);
            for (g.outputs) |id| needed[id] = true;
            var i = order.len;
            while (i != 0) {
                i -= 1;
                const id = order[i];
                if (!needed[id]) continue;
                const node = g.nodes[id - 1];
                for ([_]?Id{ node.source(), node.second() }) |dep| {
                    const parent = dep orelse continue;
                    needed[parent] = true;
                    uses[parent] += 1;
                }
            }

            var producer: [capacity + 1]?usize = @splat(null);
            for (order) |id| {
                if (!needed[id]) continue;
                const node = g.nodes[id - 1];
                const src = node.source();
                const offset = self.tensors[id].param_offset;
                // A separately exported value must survive even if it only
                // has one internal consumer. Never move bias past a ReLU.
                if (self.optimized and uses[src] == 1 and self.tensors[src].output_offset == null) {
                    if (producer[src]) |index| {
                        const step = &self.steps[index];
                        if (step.fuse(node, offset)) {
                            step.result = id;
                            producer[id] = index;
                            continue;
                        }
                    }
                }
                const index = self.kernel_count;
                self.steps[index] = backend.select(node, id, offset, index);
                producer[id] = index;
                self.kernel_count += 1;
            }

            // Compute live intervals on the final schedule, after fusion.
            self.chain = g.outputs.len == 1 and self.kernel_count > 0;
            var prev: Id = 0;
            for (self.steps[0..self.kernel_count], 0..) |step, index| {
                if (step.lhs != prev or step.rhs != null) self.chain = false;
                prev = step.result;
                for ([_]?Id{ step.lhs, step.rhs }) |dep| {
                    const parent = dep orelse continue;
                    if (producer[parent]) |p| self.steps[p].last_use = index;
                }
                const value = self.tensors[step.result];
                self.slots[step.result] = .{
                    .place = if (value.output_offset != null) .output else .scratch,
                    .offset = value.output_offset orelse 0,
                    .len = value.len,
                };
            }
            self.chain = self.chain and prev == g.outputs[0];
        }

        fn allocate(self: *Self) !void {
            const steps = self.steps[0..self.kernel_count];
            if (self.chain) {
                // Only two neighboring intermediates can coexist in a chain.
                var last: usize = 0;
                for (steps) |step| {
                    const slot = self.slots[step.result];
                    if (slot.place != .scratch) continue;
                    self.scratch_len = @max(self.scratch_len, try ir.checkedLen(last + slot.len));
                    last = slot.len;
                }
                for (steps, 0..) |step, i| {
                    const slot = &self.slots[step.result];
                    if (slot.place == .scratch and i % 2 != 0) slot.offset = self.scratch_len - slot.len;
                }
                return;
            }

            // Linear scan with a sorted list of live blocks. A tensor read
            // at step i is still live when that step chooses its destination.
            var active: [capacity]usize = undefined;
            var count: usize = 0;
            for (steps, 0..) |step, i| {
                const dst = &self.slots[step.result];
                if (dst.place != .scratch) continue;
                var live: usize = 0;
                for (active[0..count]) |p| {
                    if (steps[p].last_use < i) continue;
                    active[live] = p;
                    live += 1;
                }
                var pos: usize = 0;
                while (pos < live) : (pos += 1) {
                    const block = self.slots[steps[active[pos]].result];
                    if (dst.offset + dst.len <= block.offset) break;
                    dst.offset = block.offset + block.len;
                }
                self.scratch_len = @max(self.scratch_len, try ir.checkedLen(dst.offset + dst.len));
                std.mem.copyBackwards(usize, active[pos + 1 .. live + 1], active[pos..live]);
                active[pos] = i;
                count = live + 1;
            }
        }

        /// Inputs and parameters are read-only. All writable slices must
        /// be disjoint from each other and both read-only slices.
        pub fn run(self: *const Self, input: []const f32, params: []const f32, scratch: []f32, output: []f32) !void {
            if (input.len != self.input_len or params.len != self.param_len or
                scratch.len < self.scratch_len or output.len != self.output_len) return error.BufferSizeMismatch;
            const temp = scratch[0..self.scratch_len];
            if (overlaps(input, output) or overlaps(params, output) or overlaps(temp, output) or
                overlaps(temp, input) or overlaps(temp, params)) return error.OverlappingBuffers;
            backend.execute(self, input, params, temp, output);
        }

        pub fn dump(self: *const Self, w: *std.Io.Writer) !void {
            try backend.dump(self, w);
        }
    };
}

fn overlaps(a: []const f32, b: []const f32) bool {
    if (a.len == 0 or b.len == 0) return false;
    return @intFromPtr(a.ptr) < @intFromPtr(b[b.len..].ptr) and
        @intFromPtr(b.ptr) < @intFromPtr(a[a.len..].ptr);
}

test "reject invalid tensor shapes and oversized buffers" {
    const expectError = std.testing.expectError;
    const input: Shape = .{ .rows = 2, .cols = 3 };
    try expectError(error.EmptyDimension, lower(.{ .rows = 0, .cols = 1 }, &.{}));
    try expectError(error.MatmulShapeMismatch, lower(input, &.{.{ .matmul = input }}));
    try expectError(error.BiasShapeMismatch, lower(input, &.{
        .{ .matmul = .{ .rows = 3, .cols = 4 } }, .{ .bias = 3 },
    }));
    try expectError(error.Overflow, lower(.{ .rows = std.math.maxInt(usize), .cols = 2 }, &.{}));
    try expectError(error.Overflow, lower(.{ .rows = 1, .cols = std.math.maxInt(usize) }, &.{}));
}

test "reject invalid operator order instead of silently moving bias" {
    const shape: Shape = .{ .rows = 2, .cols = 2 };
    const mm: Op = .{ .matmul = shape };
    try std.testing.expectError(error.EmptyGraph, lower(shape, &.{}));
    try std.testing.expectError(error.ExpectedMatmul, lower(shape, &.{.relu}));
    try std.testing.expectError(error.ExpectedMatmul, lower(shape, &.{.{ .bias = 2 }}));
    try std.testing.expectError(error.BiasMustFollowMatmul, lower(shape, &.{ mm, .relu, .{ .bias = 2 } }));
    try std.testing.expectError(error.BiasMustFollowMatmul, lower(shape, &.{ mm, .{ .bias = 2 }, .{ .bias = 2 } }));
}

test "seeded invalid inputs fail before a kernel can run" {
    const ops = [_]Op{.{ .matmul = .{ .rows = 5, .cols = 7 } }};
    var rng = std.Random.DefaultPrng.init(0x51a9);
    for (0..128) |_| {
        const rows = 1 + rng.random().uintLessThan(usize, 128);
        const width = 6 + rng.random().uintLessThan(usize, 128);
        try std.testing.expectError(error.EmptyDimension, lower(.{ .rows = 0, .cols = width }, &ops));
        try std.testing.expectError(error.EmptyDimension, lower(.{ .rows = rows, .cols = 0 }, &ops));
        try std.testing.expectError(error.MatmulShapeMismatch, lower(.{ .rows = rows, .cols = width }, &ops));
    }
}
