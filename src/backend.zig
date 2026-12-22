//! CPU dispatch and buffer placement. All offsets are in f32 elements.
const std = @import("std");
const ir = @import("ir.zig");
const cpu = @import("cpu.zig");

pub const Device = enum { cpu, cuda };
pub const Slot = struct {
    place: enum { unused, input, scratch, output } = .unused,
    offset: usize = 0,
    len: usize = 0,
};

pub const Step = struct {
    kind: enum { matmul, bias, relu, add },
    lhs: ir.Id,
    rhs: ?ir.Id,
    result: ir.Id,
    weights: ?usize = null,
    alpha: f32 = 1,
    bias: ?usize = null,
    relu: bool = false,
    last_use: usize,

    pub fn fuse(self: *Step, node: ir.Node, offset: usize) bool {
        if (self.kind != .matmul) return false;
        switch (node) {
            .bias => {
                if (self.bias != null or self.relu) return false;
                self.bias = offset;
            },
            .relu => self.relu = true,
            else => return false,
        }
        return true;
    }
};

pub fn select(node: ir.Node, id: ir.Id, offset: usize, index: usize) Step {
    return .{
        .kind = switch (node) {
            .matmul => .matmul,
            .relu => .relu,
            .add => .add,
            .bias => .bias,
        },
        .lhs = node.source(),
        .rhs = node.second(),
        .result = id,
        .weights = if (node == .matmul) offset else null,
        .alpha = if (node == .matmul) node.matmul.alpha else 1,
        .bias = if (node == .bias) offset else null,
        .last_use = index,
    };
}

const Buffers = struct {
    input: []const f32,
    params: []const f32,
    scratch: []f32,
    output: []f32,

    inline fn writable(b: Buffers, s: Slot) []f32 {
        const region = switch (s.place) {
            .output => b.output,
            .scratch => b.scratch,
            else => unreachable,
        };
        return region[s.offset..][0..s.len];
    }

    inline fn read(b: Buffers, s: Slot) []const f32 {
        return if (s.place == .input) b.input else b.writable(s);
    }

    inline fn apply(b: Buffers, p: anytype, step: Step) void {
        const x = b.read(p.slots[step.lhs]);
        const dst = b.writable(p.slots[step.result]);
        const shape = p.tensors[step.result].shape;
        const n = shape.cols;
        switch (step.kind) {
            .matmul => {
                const k = p.tensors[step.lhs].shape.cols;
                const w = b.params[step.weights.?..][0 .. k * n];
                const bias = if (step.bias) |off| b.params[off..][0..n] else null;
                cpu.multiply(shape.rows, k, n, x, w, step.alpha, bias, step.relu, dst);
            },
            .bias => {
                const bias = b.params[step.bias.?..][0..n];
                for (dst, x, 0..) |*v, a, i| v.* = a + bias[i % n];
            },
            .relu => for (dst, x) |*v, a| {
                v.* = @max(a, 0);
            },
            .add => for (dst, x, b.read(p.slots[step.rhs.?])) |*v, a, rhs| {
                v.* = a + rhs;
            },
        }
    }

    inline fn exportInput(b: Buffers, offset: ?usize) void {
        if (offset) |start| @memcpy(b.output[start..][0..b.input.len], b.input);
    }
};

pub fn execute(plan: anytype, input: []const f32, params: []const f32, scratch: []f32, output: []f32) void {
    const b: Buffers = .{ .input = input, .params = params, .scratch = scratch, .output = output };
    for (plan.steps[0..plan.kernel_count]) |step| b.apply(plan, step);
    b.exportInput(plan.tensors[0].output_offset);
}

pub fn specialize(comptime p: anytype) type {
    return struct {
        pub const plan = p;
        pub const kernel_count = p.kernel_count;
        pub const input_len = p.input_len;
        pub const param_len = p.param_len;
        pub const output_len = p.output_len;
        pub const scratch_len = p.scratch_len;
        /// For multiple outputs the flat buffer contains all exported values.
        pub const output_shape = blk: {
            for (p.tensors[0 .. p.node_count + 1]) |t| {
                if (t.output_offset == 0 and t.len == output_len) break :blk t.shape;
            }
            break :blk null;
        };

        pub fn run(input: *const [input_len]f32, params: *const [param_len]f32, scratch: *[scratch_len]f32, output: *[output_len]f32) void {
            const b: Buffers = .{ .input = input, .params = params, .scratch = scratch, .output = output };
            inline for (p.steps[0..kernel_count]) |step| b.apply(&p, step);
            b.exportInput(p.tensors[0].output_offset);
        }
    };
}

pub fn dump(plan: anytype, w: *std.Io.Writer) !void {
    const input = plan.tensors[0];
    try w.print("cpu f32 row_major | input t0 {d}x{d} | optimized={} chain={} | {d} kernels | params={d} scratch={d} output={d}\n", .{
        input.shape.rows, input.shape.cols, plan.optimized, plan.chain, plan.kernel_count, plan.param_len, plan.scratch_len, plan.output_len,
    });
    for (plan.steps[0..plan.kernel_count], 0..) |s, i| {
        const t = plan.tensors[s.result];
        const dst = plan.slots[s.result];
        try w.print("{d}: t{d} = {s}(t{d}", .{ i, t.id, @tagName(s.kind), s.lhs });
        if (s.rhs) |id| try w.print(", t{d}", .{id});
        if (s.weights) |off| try w.print(", weights@{d}", .{off});
        if (s.alpha != 1) try w.print(", alpha={d}", .{s.alpha});
        if (s.bias) |off| try w.print(", bias@{d}", .{off});
        if (s.relu) try w.writeAll(", relu");
        try w.print(") {d}x{d} -> {s}@{d} live_through={d}", .{ t.shape.rows, t.shape.cols, @tagName(dst.place), dst.offset, s.last_use });
        if (s.kind == .matmul) try w.print(" fused_bias={} fused_relu={}", .{ s.bias != null, s.relu });
        try w.writeByte('\n');
    }
    if (input.output_offset) |off| try w.print("copy t0 -> output@{d}\n", .{off});
}
