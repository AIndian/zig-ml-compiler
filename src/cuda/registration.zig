//! Opt-in registration of existing host buffers for repeated CUDA transfers.
const std = @import("std");
const abi = @import("abi.zig");
const ctx = @import("context.zig");

/// Register caller-owned, disjoint, writable pages without allocating a copy.
/// Keep the API and buffers alive at stable addresses. Declare and defer this
/// object before the request so the stream drains and its captured graphs are
/// destroyed before deinit unregisters the pages. Never copy a live owner.
pub const Registration = struct {
    api: ?*const abi.Api = null,
    input: abi.Handle = null,
    output: abi.Handle = null,
    bytes: usize = 0,

    pub fn init(self: *Registration, api: *const abi.Api, d: *ctx.Diagnostic, input: []f32, output: []f32, byte_limit: usize) !void {
        if (self.api != null) return error.AlreadyInitialized;
        const reg = api.registration orelse return error.HostRegistrationUnavailable;
        const x = @intFromPtr(input.ptr);
        const y = @intFromPtr(output.ptr);
        const nx = try std.math.mul(usize, input.len, @sizeOf(f32));
        const ny = try std.math.mul(usize, output.len, @sizeOf(f32));
        const total = try std.math.add(usize, nx, ny);
        if (nx == 0 or ny == 0) return error.BufferSizeMismatch;
        if (total > byte_limit) return error.RegistrationLimitExceeded;
        // Avoid implicitly pinning neighboring allocations or sharing a page
        // between two separately registered ranges.
        if ((x | y | nx | ny) % std.heap.pageSize() != 0) return error.MisalignedBuffer;
        const x_end = try std.math.add(usize, x, nx);
        const y_end = try std.math.add(usize, y, ny);
        if (x < y_end and y < x_end) return error.OverlappingBuffers;

        d.operation = "cudaHostRegister(input)";
        try d.runtime(reg.cudaHostRegister(input.ptr, nx, abi.cudaHostRegisterDefault));
        errdefer _ = reg.cudaHostUnregister(input.ptr);
        d.operation = "cudaHostRegister(output)";
        try d.runtime(reg.cudaHostRegister(output.ptr, ny, abi.cudaHostRegisterDefault));
        self.* = .{ .api = api, .input = input.ptr, .output = output.ptr, .bytes = total };
    }

    pub fn deinit(self: *Registration) void {
        const api = self.api orelse return;
        const reg = api.registration.?;
        _ = reg.cudaHostUnregister(self.output);
        _ = reg.cudaHostUnregister(self.input);
        self.* = .{};
    }
};
