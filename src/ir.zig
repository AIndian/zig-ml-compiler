//! The value ID is stable across scheduling, fusion and storage reuse.
//! ID 0 names the input. ID i + 1 names the result of nodes[i].
const std = @import("std");

pub const Id = usize;
pub const DType = enum { float32, float16 };
pub const Layout = enum { row_major, column_major };

pub fn checkedLen(len: usize) !usize {
    if (len > std.math.maxInt(usize) / @sizeOf(f32)) return error.Overflow;
    return len;
}

pub const Shape = struct {
    rows: usize,
    cols: usize,

    pub fn elements(self: Shape) !usize {
        if (self.rows == 0 or self.cols == 0) return error.EmptyDimension;
        return checkedLen(try std.math.mul(usize, self.rows, self.cols));
    }
};

pub const Node = union(enum) {
    matmul: struct { src: Id, weights: Shape, alpha: f32 = 1 },
    bias: struct { src: Id, width: usize },
    relu: Id,
    add: struct { lhs: Id, rhs: Id },

    pub fn source(self: Node) Id {
        return switch (self) {
            .matmul => |op| op.src,
            .bias => |op| op.src,
            .relu => |id| id,
            .add => |op| op.lhs,
        };
    }

    pub fn second(self: Node) ?Id {
        return if (self == .add) self.add.rhs else null;
    }
};

pub const Graph = struct {
    input: Shape,
    nodes: []const Node,
    outputs: []const Id,
    dtype: DType = .float32,
    layout: Layout = .row_major,
};

pub const Tensor = struct {
    id: Id,
    producer: ?usize, // index into the declared node list
    dtype: DType,
    layout: Layout,
    shape: Shape = .{ .rows = 0, .cols = 0 },
    len: usize = 0, // zero only while waiting on a dependency
    param_offset: usize = 0,
    output_offset: ?usize = null,
};

pub const Sizes = struct { params: usize, outputs: usize };

/// Validate even unreachable nodes. Parameter storage follows declaration
/// order, independent of topological order or the optimizer's choices.
pub fn verify(graph: Graph, tensors: []Tensor, order: []Id) !Sizes {
    if (graph.nodes.len >= tensors.len or graph.nodes.len > order.len) return error.CapacityExceeded;
    if (graph.outputs.len == 0) return error.NoOutputs;
    if (graph.dtype != .float32) return error.UnsupportedType;
    if (graph.layout != .row_major) return error.UnsupportedLayout;
    tensors[0] = .{
        .id = 0,
        .producer = null,
        .shape = graph.input,
        .len = try graph.input.elements(),
        .dtype = graph.dtype,
        .layout = graph.layout,
    };
    var params: usize = 0;
    for (graph.nodes, 1..) |node, id| {
        if (node.source() > graph.nodes.len or (node.second() orelse 0) > graph.nodes.len)
            return error.UnknownTensor;
        tensors[id] = .{
            .id = id,
            .producer = id - 1,
            .dtype = graph.dtype,
            .layout = graph.layout,
            .param_offset = params,
        };
        const extra = switch (node) {
            .matmul => |op| try op.weights.elements(),
            .bias => |op| try checkedLen(op.width),
            else => 0,
        };
        params = try checkedLen(params + extra);
    }

    // One pass suffices for declaration-ordered graphs. Forward references
    // get additional passes without using recursion or a runtime allocator.
    var count: usize = 0;
    while (count < graph.nodes.len) {
        const previous = count;
        for (graph.nodes, 1..) |node, id| {
            if (tensors[id].len != 0) continue;
            const lhs = tensors[node.source()];
            if (lhs.len == 0 or tensors[node.second() orelse 0].len == 0) continue;
            var shape = lhs.shape;
            switch (node) {
                .matmul => |op| {
                    if (shape.cols != op.weights.rows) return error.MatmulShapeMismatch;
                    shape.cols = op.weights.cols;
                },
                .bias => |op| if (shape.cols != op.width) return error.BiasShapeMismatch,
                .relu => {},
                .add => |op| if (!std.meta.eql(shape, tensors[op.rhs].shape)) return error.AddShapeMismatch,
            }
            tensors[id].shape = shape;
            tensors[id].len = try shape.elements();
            order[count] = id;
            count += 1;
        }
        if (count == previous) return error.Cycle;
    }

    var outputs: usize = 0;
    for (graph.outputs) |id| {
        if (id > graph.nodes.len) return error.UnknownTensor;
        if (tensors[id].output_offset != null) return error.DuplicateOutput;
        tensors[id].output_offset = outputs;
        outputs = try checkedLen(outputs + tensors[id].len);
    }
    return .{ .params = params, .outputs = outputs };
}
