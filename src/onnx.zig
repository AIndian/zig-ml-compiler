//! Fixed-shape ONNX IR 9 / opset 13 import. A validated model owns the plan
//! and one parameter allocation. It never borrows its serialized input.
const std = @import("std");
const ir = @import("ir.zig");
const proto = @import("onnx/proto.zig");
const Name = []const u8;
const Shape = ir.Shape;
const capacity = proto.capacity;
pub const Plan = @import("plan.zig").GraphPlan(capacity);
pub const max_file_bytes: usize = 64 * 1024 * 1024;
pub const max_tensor_bytes: usize = 128 * 1024 * 1024;

pub const Limits = struct {
    file_bytes: usize = max_file_bytes,
    /// Sum of unpacked FP32 parameters, input, output and inference scratch.
    tensor_bytes: usize = max_tensor_bytes,
};

pub const Model = struct {
    plan: Plan,
    params: []f32,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Model) void {
        self.allocator.free(self.params);
        self.* = undefined;
    }
};

pub fn load(allocator: std.mem.Allocator, bytes: []const u8) !Model {
    return loadBounded(allocator, bytes, .{});
}

/// Callers may tighten, but never raise, the two hard ceilings.
pub fn loadBounded(allocator: std.mem.Allocator, bytes: []const u8, limits: Limits) !Model {
    if (bytes.len > @min(max_file_bytes, limits.file_bytes)) return error.FileTooLarge;
    var graph: proto.Graph = .{};
    try graph.decode(bytes);
    var lower: Lower = .{ .graph = &graph };
    const plan = try lower.compile();
    var remaining: usize = @min(max_tensor_bytes, limits.tensor_bytes) / @sizeOf(f32);
    for ([_]usize{ plan.input_len, plan.output_len, plan.scratch_len, plan.param_len }) |n| {
        if (n > remaining) return error.MemoryLimit;
        remaining -= n;
    }

    const params = try allocator.alloc(f32, plan.param_len);
    errdefer allocator.free(params);
    for (lower.copies[0..lower.copy_count]) |copy| {
        const offset = plan.tensors[copy.id].param_offset;
        try copy.write(params[offset..][0..copy.len]);
    }
    return .{ .plan = plan, .params = params, .allocator = allocator };
}

const Copy = struct {
    id: usize,
    tensor: *const proto.Tensor,
    len: usize,
    transpose: bool,
    scale: f32,

    fn write(self: Copy, dest: []f32) !void {
        const t = self.tensor;
        for (dest, 0..) |*v, j| {
            const src = if (t.data.len == 4) 0 else if (self.transpose)
                (j % t.dims[0]) * t.dims[1] + j / t.dims[0]
            else
                j;
            const value = t.get(src);
            if (!std.math.isFinite(value)) return error.NonFiniteWeight;
            v.* = value * self.scale;
            if (!std.math.isFinite(v.*)) return error.ScaleOverflow;
        }
    }
};

const Lower = struct {
    graph: *const proto.Graph,
    nodes: [capacity]ir.Node = undefined,
    node_count: usize = 0,
    // ONNX names refer to final IR values. Gemm can introduce a private
    // product followed by a named bias, so the two node indices can differ.
    results: [capacity]usize = undefined,
    result_count: usize = 0,
    shapes: [capacity + 1]Shape = undefined,
    copies: [capacity]Copy = undefined,
    copy_count: usize = 0,

    fn constant(self: *const Lower, name: Name) ?*const proto.Tensor {
        for (self.graph.constants[0..self.graph.constant_count]) |*t|
            if (std.mem.eql(u8, name, t.name)) return t;
        return null;
    }

    fn resolve(self: *const Lower, name: Name) ?usize {
        if (std.mem.eql(u8, name, self.graph.input.name)) return 0;
        for (self.graph.nodes[0..self.result_count], 0..) |node, i|
            if (std.mem.eql(u8, name, node.output)) return self.results[i];
        return null;
    }

    fn operand(self: *const Lower, name: Name) !usize {
        if (self.constant(name) != null) return error.ExpectedActivation;
        return self.resolve(name) orelse error.UnknownTensor;
    }

    fn append(self: *Lower, node: ir.Node, shape: Shape) !usize {
        if (self.node_count >= capacity) return error.NodeLimit;
        try proto.checkSize(shape);
        self.nodes[self.node_count] = node;
        self.node_count += 1;
        self.shapes[self.node_count] = shape;
        return self.node_count;
    }

    fn parameter(self: *Lower, id: usize, tensor: *const proto.Tensor, len: usize, transpose: bool, scale: f32) void {
        self.copies[self.copy_count] = .{ .id = id, .tensor = tensor, .len = len, .transpose = transpose, .scale = scale };
        self.copy_count += 1;
    }

    fn bias(self: *Lower, src: usize, t: *const proto.Tensor, scale: f32) !usize {
        const shape = self.shapes[src];
        if (t.rank == 2 and t.dims[0] != 1) return error.UnsupportedBroadcast;
        const width = t.dims[t.rank - 1];
        if (width != 1 and width != shape.cols) return error.UnsupportedBroadcast;
        const id = try self.append(.{ .bias = .{ .src = src, .width = shape.cols } }, shape);
        self.parameter(id, t, shape.cols, false, scale);
        return id;
    }

    fn lowerNode(self: *Lower, n: proto.Node) !usize {
        const a = n.inputs[0];
        const b = n.inputs[1];
        switch (n.op) {
            .Gemm, .MatMul => {
                const src = try self.operand(a);
                const t = self.constant(b) orelse return error.ExpectedConstantWeights;
                if (t.rank != 2) return error.UnsupportedRank;
                const trans = n.attrs.trans_b;
                const weights: Shape = if (trans)
                    .{ .rows = t.dims[1], .cols = t.dims[0] }
                else
                    .{ .rows = t.dims[0], .cols = t.dims[1] };
                if (self.shapes[src].cols != weights.rows) return error.MatmulShapeMismatch;
                const id = try self.append(.{ .matmul = .{ .src = src, .weights = weights, .alpha = n.attrs.alpha } }, .{
                    .rows = self.shapes[src].rows,
                    .cols = weights.cols,
                });
                self.parameter(id, t, try weights.elements(), trans, 1);
                if (n.inputs[2].len == 0) return id;
                const c = self.constant(n.inputs[2]) orelse return error.ExpectedConstantBias;
                return self.bias(id, c, n.attrs.beta);
            },
            .Add => {
                if (self.constant(a)) |t| return self.bias(try self.operand(b), t, 1);
                const lhs = try self.operand(a);
                if (self.constant(b)) |t| return self.bias(lhs, t, 1);
                const rhs = try self.operand(b);
                if (!std.meta.eql(self.shapes[lhs], self.shapes[rhs])) return error.UnsupportedBroadcast;
                return self.append(.{ .add = .{ .lhs = lhs, .rhs = rhs } }, self.shapes[lhs]);
            },
            .Relu => {
                const src = try self.operand(a);
                return self.append(.{ .relu = src }, self.shapes[src]);
            },
        }
    }

    fn compile(self: *Lower) !Plan {
        const g = self.graph;
        self.shapes[0] = g.input.shape;
        for (g.constants[0..g.constant_count], 0..) |t, i| {
            if (std.mem.eql(u8, t.name, g.input.name)) return error.InitializerOverridesInput;
            for (g.constants[0..i]) |prev|
                if (std.mem.eql(u8, t.name, prev.name)) return error.DuplicateName;
        }
        for (g.nodes[0..g.node_count]) |node| {
            if (self.resolve(node.output) != null or self.constant(node.output) != null) return error.DuplicateName;
            self.results[self.result_count] = try self.lowerNode(node);
            self.result_count += 1;
        }

        var outputs: [proto.max_outputs]usize = undefined;
        for (g.outputs[0..g.output_count], 0..) |out, i| {
            const id = try self.operand(out.name);
            if (!std.meta.eql(out.shape, self.shapes[id])) return error.OutputShapeMismatch;
            outputs[i] = id;
        }
        var described: [capacity + 1]bool = @splat(false);
        for (g.hints[0..g.hint_count]) |hint| {
            const id = try self.operand(hint.name);
            if (described[id]) return error.DuplicateName;
            described[id] = true;
            if (!std.meta.eql(hint.shape, self.shapes[id])) return error.ValueShapeMismatch;
        }
        return Plan.init(.{
            .input = g.input.shape,
            .nodes = self.nodes[0..self.node_count],
            .outputs = outputs[0..g.output_count],
        }, .{});
    }
};
