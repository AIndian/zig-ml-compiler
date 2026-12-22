//! A read-only protobuf cursor for the ONNX subset. Every child is a bounded
//! slice of its parent. No recursion, allocation or external data access.
const std = @import("std");

pub const Reader = struct {
    rest: []const u8,
    depth: u8 = 0,
    seen: u64 = 0,

    fn take(self: *Reader, n: u64) ![]const u8 {
        if (n > self.rest.len) return error.TruncatedField;
        const bytes = self.rest[0..@intCast(n)];
        self.rest = self.rest[bytes.len..];
        return bytes;
    }

    pub fn varint(self: *Reader) !u64 {
        var value: u64 = 0;
        for (0..10) |i| {
            const byte = (try self.take(1))[0];
            if (i == 9 and byte > 1) return error.InvalidVarint;
            value |= @as(u64, byte & 127) << @intCast(i * 7);
            if (byte < 128) return value;
        }
        return error.InvalidVarint;
    }

    /// Reject ambiguous encodings of singular fields. The supported schema
    /// uses field numbers below 64 and only wire types 0, 2 and 5.
    pub fn next(self: *Reader, comptime repeated: []const u6) !?Field {
        if (self.rest.len == 0) return null;
        const tag = try self.varint();
        if (tag < 8 or tag >> 3 > 0x1fffffff) return error.InvalidTag;
        if (tag >> 3 >= 64) return error.UnsupportedField;
        const id: u6 = @intCast(tag >> 3);
        const bit = @as(u64, 1) << id;
        if (self.seen & bit != 0 and std.mem.indexOfScalar(u6, repeated, id) == null)
            return error.DuplicateField;
        self.seen |= bit;
        const kind: u3 = @truncate(tag);
        var field: Field = .{ .id = id, .kind = kind, .depth = self.depth };
        switch (kind) {
            0 => field.number = try self.varint(),
            2 => {
                const len = try self.varint();
                field.data = try self.take(len);
            },
            5 => field.data = try self.take(4),
            else => return error.UnsupportedWireType,
        }
        return field;
    }
};

pub const Field = struct {
    id: u6,
    kind: u3,
    depth: u8,
    number: u64 = 0,
    data: []const u8 = &.{},

    pub fn integer(self: Field) !u64 {
        if (self.kind != 0) return error.WrongWireType;
        return self.number;
    }

    pub fn float(self: Field) !f32 {
        if (self.kind != 5) return error.WrongWireType;
        return readFloat(self.data[0..4]);
    }

    pub fn bytes(self: Field) ![]const u8 {
        if (self.kind != 2) return error.WrongWireType;
        return self.data;
    }

    pub fn message(self: Field) !Reader {
        if (self.depth >= 7) return error.NestingLimit;
        return .{ .rest = try self.bytes(), .depth = self.depth + 1 };
    }

    pub fn name(self: Field) ![]const u8 {
        const s = try self.bytes();
        if (s.len > 256) return error.NameTooLong;
        if (!std.unicode.utf8ValidateSlice(s) or std.mem.indexOfScalar(u8, s, 0) != null)
            return error.InvalidName;
        return s;
    }
};

pub fn readFloat(data: *const [4]u8) f32 {
    return @bitCast(std.mem.readInt(u32, data, .little));
}
