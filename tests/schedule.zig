const std = @import("std");
const ml = @import("ml");
const expect = std.testing.expect;
const equal = std.testing.expectEqual;
const fails = std.testing.expectError;
const square: ml.Shape = .{ .rows = 2, .cols = 2 };
const product: ml.Node = .{ .matmul = .{ .src = 0, .weights = square } };

test "verification covers cycles, invalid references, dimensions, types, devices and capacity" {
    const Plan = ml.GraphPlan(4);
    var g: ml.Graph = .{ .input = square, .nodes = &.{product}, .outputs = &.{1} };
    try fails(error.CapacityExceeded, ml.GraphPlan(0).init(g, .{}));
    try fails(error.UnsupportedDevice, Plan.init(g, .{ .device = .cuda }));
    g.dtype = .float16;
    try fails(error.UnsupportedType, Plan.init(g, .{}));
    g.dtype = .float32;
    g.layout = .column_major;
    try fails(error.UnsupportedLayout, Plan.init(g, .{}));
    g.layout = .row_major;
    g.outputs = &.{};
    try fails(error.NoOutputs, Plan.init(g, .{}));
    g.outputs = &.{ 1, 1 };
    try fails(error.DuplicateOutput, Plan.init(g, .{}));
    g.outputs = &.{2};
    try fails(error.UnknownTensor, Plan.init(g, .{}));
    g.outputs = &.{1};
    g.nodes = &.{ product, .{ .add = .{ .lhs = 1, .rhs = 3 } } };
    try fails(error.UnknownTensor, Plan.init(g, .{}));
    g.nodes = &.{ product, .{ .relu = 3 }, .{ .relu = 2 } };
    try fails(error.Cycle, Plan.init(g, .{})); // even an unreachable cycle is malformed
    g.nodes = &.{.{ .relu = 1 }};
    try fails(error.Cycle, Plan.init(g, .{}));
    g.nodes = &.{
        .{ .matmul = .{ .src = 0, .weights = .{ .rows = 2, .cols = 3 } } },
        .{ .add = .{ .lhs = 1, .rhs = 0 } },
    };
    try fails(error.AddShapeMismatch, Plan.init(g, .{}));
    g.nodes = &.{.{ .relu = 0 }};
    g.input = .{ .rows = 1, .cols = std.math.maxInt(usize) / 4 };
    g.outputs = &.{ 0, 1 };
    try fails(error.Overflow, Plan.init(g, .{}));
    g.outputs = &.{1};
    g.nodes = &.{ .{ .relu = 0 }, .{ .relu = 1 }, .{ .relu = 2 } };
    g.outputs = &.{3};
    try fails(error.Overflow, Plan.init(g, .{})); // two simultaneous scratch tensors
}

test "forward references fuse across unused nodes without repacking parameters" {
    const g: ml.Graph = .{
        .input = square,
        .nodes = &.{
            .{ .bias = .{ .src = 3, .width = 2 } },
            .{ .bias = .{ .src = 0, .width = 2 } }, // unused, parameters still occupy indices 2 and 3
            product,
            .{ .relu = 1 },
        },
        .outputs = &.{4},
    };
    const M = ml.compileGraph(g, .{});
    try equal(1, M.kernel_count);
    try equal(8, M.param_len);
    try equal(4, M.plan.steps[0].weights.?);
    try equal(0, M.plan.steps[0].bias.?);
    try expect(M.plan.steps[0].relu);
    try equal(2, M.plan.tensors[3].producer.?);
    try equal(2, M.output_shape.rows);
    const x = [_]f32{ 1, 2, 3, 4 };
    const p = [_]f32{ -2, 1, 80, 90, 1, 0, 0, 1 };
    var y: [4]f32 = undefined;
    var empty: [0]f32 = .{};
    M.run(&x, &p, &empty, &y);
    try std.testing.expectEqualSlices(f32, &.{ 0, 3, 1, 5 }, &y);
    const raw = try ml.GraphPlan(8).init(g, .{ .optimize = false });
    try equal(4, raw.kernel_count);
    var scratch: [16]f32 = undefined;
    try raw.run(&x, &p, &scratch, &y);
    try std.testing.expectEqualSlices(f32, &.{ 0, 3, 1, 5 }, &y);
}

test "explicit outputs survive fusion, in requested order, including input" {
    const g: ml.Graph = .{
        .input = square,
        .nodes = &.{ product, .{ .relu = 1 } },
        .outputs = &.{ 2, 0, 1 },
    };
    const M = ml.compileGraph(g, .{});
    try equal(2, M.kernel_count);
    try equal(0, M.scratch_len);
    try expect(M.output_shape == null);
    var y: [12]f32 = undefined;
    var empty: [0]f32 = .{};
    M.run(&.{ -2, 1, 3, -4 }, &.{ 1, 0, 0, 1 }, &empty, &y);
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 3, 0, -2, 1, 3, -4, -2, 1, 3, -4 }, &y);
    const identity = try ml.GraphPlan(0).init(.{ .input = square, .nodes = &.{}, .outputs = &.{0} }, .{});
    try identity.run(&.{ 1, 2, 3, 4 }, &.{}, &empty, y[0..4]);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, y[0..4]);
}

test "runtime graph accepts changing dimensions and rejects bad buffers before writing" {
    var nodes = [_]ml.Node{ .{ .relu = 0 }, .{ .add = .{ .lhs = 0, .rhs = 1 } } };
    const g: ml.Graph = .{ .input = square, .nodes = &nodes, .outputs = &.{2} };
    const plan = try ml.GraphPlan(8).init(g, .{});
    nodes[0] = .{ .relu = 1 }; // execution no longer reads the caller's graph
    var y: [4]f32 = @splat(-1);
    var s: [4]f32 = undefined;
    const x = [_]f32{ -4, 3, -1, 2 };
    try fails(error.BufferSizeMismatch, plan.run(x[0..3], &.{}, &s, &y));
    try fails(error.BufferSizeMismatch, plan.run(&x, &.{1}, &s, &y));
    try fails(error.BufferSizeMismatch, plan.run(&x, &.{}, s[0..3], &y));
    try fails(error.BufferSizeMismatch, plan.run(&x, &.{}, &s, y[0..2]));
    try fails(error.OverlappingBuffers, plan.run(&x, &.{}, &y, &y));
    try fails(error.OverlappingBuffers, plan.run(&y, &.{}, &s, &y));
    try std.testing.expectEqualSlices(f32, &.{ -1, -1, -1, -1 }, &y);
    try plan.run(&x, &.{}, &s, &y);
    try std.testing.expectEqualSlices(f32, &.{ -4, 6, -1, 4 }, &y);
    nodes[0] = .{ .relu = 0 };
    for (1..5) |width| {
        var h = g;
        h.input = .{ .rows = 1, .cols = width };
        const shorter = try ml.GraphPlan(8).init(h, .{});
        try shorter.run(x[0..width], &.{}, &s, y[0..width]);
        try equal(width, shorter.output_len);
    }
}

test "live ranges never alias at a fork or join, retired storage is reused" {
    const graph: ml.Graph = .{
        .input = square,
        .nodes = &.{
            product,
            .{ .relu = 1 },
            .{ .bias = .{ .src = 1, .width = 2 } },
            .{ .add = .{ .lhs = 2, .rhs = 3 } },
            .{ .add = .{ .lhs = 4, .rhs = 4 } },
        },
        .outputs = &.{5},
    };
    const p = try ml.GraphPlan(5).init(graph, .{});
    try equal(5, p.kernel_count);
    try equal(12, p.scratch_len);
    try equal(2, p.steps[0].last_use);
    try equal(p.slots[1].offset, p.slots[4].offset);
    for (p.steps[0..p.kernel_count], 0..) |step, i| {
        const dst = p.slots[step.result];
        if (dst.place != .scratch) continue;
        try expect(dst.offset + dst.len <= p.scratch_len);
        for (p.steps[0..i]) |earlier| {
            const old = p.slots[earlier.result];
            if (old.place != .scratch or earlier.last_use < i) continue;
            try expect(dst.offset >= old.offset + old.len or old.offset >= dst.offset + dst.len);
        }
    }
    var buf: [1024]u8 = undefined;
    var writer = std.Io.Writer.fixed(&buf);
    try p.dump(&writer);
    try expect(std.mem.indexOf(u8, writer.buffered(), "t4 = add(t2, t3) 2x2 -> scratch@0") != null);
}

test "seeded DAGs respect every reader even with unused nodes and repeated inputs" {
    const size = 24;
    for (0..128) |seed| {
        errdefer std.debug.print("DAG seed {d}\n", .{seed});
        var rng = std.Random.DefaultPrng.init(seed);
        const random = rng.random();
        var nodes: [size]ml.Node = undefined;
        var values: [size + 1][2]f32 = undefined;
        values[0] = .{ -1, 1 };
        for (&nodes, 1..) |*node, id| {
            const a = random.uintLessThan(usize, id);
            const b = random.uintLessThan(usize, id);
            node.* = if (random.boolean()) .{ .relu = a } else .{ .add = .{ .lhs = a, .rhs = b } };
            for (0..2) |c| {
                values[id][c] = if (node.* == .relu) @max(0, values[a][c]) else values[a][c] + values[b][c];
            }
        }
        const g: ml.Graph = .{
            .input = .{ .rows = 1, .cols = 2 },
            .nodes = &nodes,
            .outputs = &.{ size, size / 2 },
        };
        for ([_]bool{ true, false }) |optimize| {
            const p = try ml.GraphPlan(size).init(g, .{ .optimize = optimize });
            var scratch: [2 * size]f32 = undefined;
            var y: [4]f32 = undefined;
            try p.run(&values[0], &.{}, &scratch, &y);
            try std.testing.expectEqualSlices(f32, &values[size], y[0..2]);
            try std.testing.expectEqualSlices(f32, &values[size / 2], y[2..]);

            // Derive intervals independently, looking forward to the last reader.
            const steps = p.steps[0..p.kernel_count];
            for (steps, 0..) |s, i| {
                const slot = p.slots[s.result];
                if (slot.place != .scratch) continue;
                var end = i;
                for (steps[i + 1 ..], i + 1..) |later, j| {
                    if (later.lhs == s.result or later.rhs == s.result) end = j;
                }
                try equal(end, s.last_use);
                for (steps[i + 1 .. end + 1]) |later| {
                    const other = p.slots[later.result];
                    if (other.place == .scratch) {
                        try expect(slot.offset + slot.len <= other.offset or other.offset + other.len <= slot.offset);
                    }
                }
            }
        }
    }
}
