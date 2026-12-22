//! Schema-specific views of the protobuf input. All slices borrow model bytes
//! and all arrays have a fixed capacity. Only load() may allocate parameters.
const std = @import("std");
const ir = @import("../ir.zig");
const wire = @import("wire.zig");
const Reader = wire.Reader;
const Field = wire.Field;
const Name = []const u8;
const Shape = ir.Shape;
const eql = std.mem.eql;

pub const capacity = 128;
pub const max_outputs = 16;
pub const max_dimension = 65536;
pub const max_elements = 16 * 1024 * 1024;

fn dimension(value: u64) !usize {
    if (value == 0 or value > max_dimension) return error.DimensionLimit;
    return @intCast(value);
}

pub fn checkSize(shape: Shape) !void {
    if (shape.rows > max_elements / shape.cols) return error.TensorLimit;
}

fn checkDomain(field: Field) !void {
    if ((try field.name()).len != 0) return error.UnsupportedDomain;
}

fn checkOpset(field: Field) !void {
    var r = try field.message();
    var version: u64 = 0;
    while (try r.next(&.{})) |f| switch (f.id) {
        1 => try checkDomain(f),
        2 => version = try f.integer(),
        else => return error.UnsupportedField,
    };
    if (version != 13) return error.UnsupportedOpset;
}

fn parseShape(field: Field) !Shape {
    var r = try field.message();
    var dims: [2]usize = undefined;
    var rank: usize = 0;
    while (try r.next(&.{1})) |f| {
        if (f.id != 1) return error.UnsupportedField;
        if (rank == 2) return error.UnsupportedRank;
        var axis = try f.message();
        var size: ?usize = null;
        while (try axis.next(&.{})) |d| switch (d.id) {
            1 => size = try dimension(try d.integer()),
            2 => return error.DynamicDimension,
            3 => _ = try d.bytes(),
            else => return error.UnsupportedField,
        };
        dims[rank] = size orelse return error.DynamicDimension;
        rank += 1;
    }
    if (rank != 2) return error.UnsupportedRank;
    const shape: Shape = .{ .rows = dims[0], .cols = dims[1] };
    try checkSize(shape);
    return shape;
}

fn parseType(field: Field) !Shape {
    var typ = try field.message();
    var shape: ?Shape = null;
    var dtype: u64 = 0;
    while (try typ.next(&.{})) |t| switch (t.id) {
        1 => {
            var tensor = try t.message();
            while (try tensor.next(&.{})) |f| switch (f.id) {
                1 => dtype = try f.integer(),
                2 => shape = try parseShape(f),
                else => return error.UnsupportedField,
            };
        },
        6 => _ = try t.bytes(),
        else => return error.UnsupportedType,
    };
    if (dtype != 1) return error.UnsupportedType;
    return shape orelse error.MissingShape;
}

const Value = struct { name: Name, shape: Shape };

fn parseValue(field: Field) !Value {
    var r = try field.message();
    var name: Name = "";
    var shape: ?Shape = null;
    while (try r.next(&.{})) |f| switch (f.id) {
        1 => name = try f.name(),
        2 => shape = try parseType(f),
        3 => _ = try f.bytes(),
        else => return error.UnsupportedField,
    };
    if (name.len == 0) return error.MissingName;
    return .{ .name = name, .shape = shape orelse return error.MissingType };
}

pub const Tensor = struct {
    name: Name = "",
    dims: [2]usize = .{ 0, 0 },
    rank: usize = 0,
    data: []const u8 = &.{},

    fn addDim(self: *Tensor, size: u64) !void {
        if (self.rank >= 2) return error.UnsupportedRank;
        self.dims[self.rank] = try dimension(size);
        self.rank += 1;
    }

    pub fn get(self: Tensor, index: usize) f32 {
        return wire.readFloat(self.data[index * 4 ..][0..4]);
    }
};

fn parseTensor(field: Field) !Tensor {
    var r = try field.message();
    var tensor: Tensor = .{};
    var dtype: u64 = 0;
    var has_data = false;
    while (try r.next(&.{1})) |f| switch (f.id) {
        1 => if (f.kind == 2) {
            var packed_dims = try f.message();
            while (packed_dims.rest.len != 0) try tensor.addDim(try packed_dims.varint());
        } else try tensor.addDim(try f.integer()),
        2 => dtype = try f.integer(),
        4, 9 => {
            if (has_data) return error.ConflictingTensorData;
            tensor.data = try f.bytes();
            has_data = true;
        },
        8 => tensor.name = try f.name(),
        12 => _ = try f.bytes(),
        13 => return error.ExternalDataDisabled,
        14 => if (try f.integer() != 0) return error.ExternalDataDisabled,
        else => return error.UnsupportedTensorField,
    };
    if (dtype != 1) return error.UnsupportedType;
    if (tensor.name.len == 0) return error.MissingName;
    if (tensor.rank == 0) return error.UnsupportedRank;
    const rows = tensor.dims[0];
    const cols = if (tensor.rank == 1) 1 else tensor.dims[1];
    try checkSize(.{ .rows = rows, .cols = cols });
    if (tensor.data.len != rows * cols * 4) return error.TensorDataLength;
    return tensor;
}

const Attributes = struct {
    alpha: f32 = 1,
    beta: f32 = 1,
    trans_b: bool = false,
    seen: u4 = 0,

    fn parse(self: *Attributes, field: Field) !void {
        var r = try field.message();
        var name: Name = "";
        var kind: u64 = 0;
        var real: ?f32 = null;
        var int: ?u64 = null;
        while (try r.next(&.{})) |f| switch (f.id) {
            1 => name = try f.name(),
            2 => real = try f.float(),
            3 => int = try f.integer(),
            13 => _ = try f.bytes(),
            20 => kind = try f.integer(),
            else => return error.UnsupportedAttribute,
        };
        const bit: u4 = if (eql(u8, name, "alpha")) 1 else if (eql(u8, name, "beta")) 2 else if (eql(u8, name, "transA")) 4 else if (eql(u8, name, "transB")) 8 else return error.UnsupportedAttribute;
        if (self.seen & bit != 0) return error.DuplicateAttribute;
        self.seen |= bit;
        if (bit <= 2) {
            if (kind != 1 or int != null or real == null) return error.InvalidAttributeType;
            if (!std.math.isFinite(real.?)) return error.NonFiniteScale;
            if (bit == 1) self.alpha = real.? else self.beta = real.?;
        } else {
            if (kind != 2 or real != null or int == null) return error.InvalidAttributeType;
            if (int.? > 1) return error.InvalidTranspose;
            if (bit == 4 and int.? == 1) return error.UnsupportedTransA;
            if (bit == 8) self.trans_b = int.? == 1;
        }
    }
};

pub const Node = struct {
    op: enum { Gemm, MatMul, Relu, Add } = undefined,
    inputs: [3]Name = @splat(""),
    output: Name = "",
    attrs: Attributes = .{},
};

fn parseNode(field: Field) !Node {
    var r = try field.message();
    var op: Name = "";
    var n: Node = .{};
    var count: usize = 0;
    while (try r.next(&.{ 1, 5 })) |f| switch (f.id) {
        1 => {
            if (count == 3) return error.InvalidArity;
            n.inputs[count] = try f.name();
            count += 1;
        },
        2 => n.output = try f.name(),
        3, 6 => _ = try f.bytes(),
        4 => op = try f.name(),
        5 => try n.attrs.parse(f),
        7 => try checkDomain(f),
        else => return error.UnsupportedField,
    };
    if (n.output.len == 0) return error.MissingName;
    n.op = std.meta.stringToEnum(@TypeOf(n.op), op) orelse return error.UnsupportedOperator;
    if (n.op != .Gemm and n.attrs.seen != 0) return error.UnsupportedAttribute;
    const required: usize = if (n.op == .Relu) 1 else 2;
    if (count != required and !(n.op == .Gemm and count == 3)) return error.InvalidArity;
    for (n.inputs[0..required]) |name| if (name.len == 0) return error.MissingName;
    return n;
}

pub const Graph = struct {
    input: Value = undefined,
    nodes: [capacity]Node = undefined,
    node_count: usize = 0,
    constants: [capacity]Tensor = undefined,
    constant_count: usize = 0,
    outputs: [max_outputs]Value = undefined,
    output_count: usize = 0,
    hints: [capacity]Value = undefined,
    hint_count: usize = 0,

    pub fn decode(self: *Graph, bytes: []const u8) !void {
        var root: Reader = .{ .rest = bytes };
        var ir_version: u64 = 0;
        var graph: ?Reader = null;
        var has_opset = false;
        while (try root.next(&.{})) |f| switch (f.id) {
            1 => ir_version = try f.integer(),
            2, 3, 4, 6 => _ = try f.bytes(),
            5 => _ = try f.integer(),
            7 => graph = try f.message(),
            8 => {
                try checkOpset(f);
                has_opset = true;
            },
            else => return error.UnsupportedModelField,
        };
        if (ir_version != 9) return error.UnsupportedIrVersion;
        if (!has_opset) return error.MissingOpset;
        var r = graph orelse return error.MissingGraph;
        var input_seen = false;
        var named = false;
        while (try r.next(&.{ 1, 5, 11, 12, 13 })) |f| switch (f.id) {
            1 => {
                if (self.node_count >= capacity) return error.NodeLimit;
                self.nodes[self.node_count] = try parseNode(f);
                self.node_count += 1;
            },
            2 => named = (try f.name()).len > 0,
            5 => {
                if (self.constant_count >= capacity) return error.InitializerLimit;
                self.constants[self.constant_count] = try parseTensor(f);
                self.constant_count += 1;
            },
            10 => _ = try f.bytes(),
            11 => {
                if (input_seen) return error.MultipleInputs;
                self.input = try parseValue(f);
                input_seen = true;
            },
            12 => {
                if (self.output_count >= max_outputs) return error.OutputLimit;
                self.outputs[self.output_count] = try parseValue(f);
                self.output_count += 1;
            },
            13 => {
                if (self.hint_count >= capacity) return error.ValueInfoLimit;
                self.hints[self.hint_count] = try parseValue(f);
                self.hint_count += 1;
            },
            else => return error.UnsupportedGraphField,
        };
        if (!named) return error.MissingName;
        if (!input_seen) return error.MissingInput;
        if (self.output_count == 0) return error.NoOutputs;
    }
};
