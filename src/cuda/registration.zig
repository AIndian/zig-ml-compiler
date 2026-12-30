//! Opt-in registration of existing host buffers for repeated CUDA transfers.
const std = @import("std");
const abi = @import("abi.zig");
const ctx = @import("context.zig");

/// Register caller-owned, disjoint, writable pages without allocating a copy.
/// Destroy requests and their graphs before calling deinit. Keep the API
/// and any unresolved buffers alive until deinit succeeds, even after a
/// failed rollback in init. Never copy a live owner.
pub const Registration = struct {
    api: ?*const abi.Api = null,
    input: abi.Handle = null,
    output: abi.Handle = null,
    input_bytes: usize = 0,
    /// Total bytes still registered, including a partially released pair.
    bytes: usize = 0,
    /// First CUDA error from the most recent unregister attempt.
    release_status: c_int = 0,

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
        self.* = .{ .api = api, .input = input.ptr, .input_bytes = nx, .bytes = nx };
        d.operation = "cudaHostRegister(output)";
        d.runtime(reg.cudaHostRegister(output.ptr, ny, abi.cudaHostRegisterDefault)) catch |err| {
            self.deinit() catch |cleanup| {
                d.operation = "cudaHostUnregister(input)";
                d.status = self.release_status;
                return cleanup;
            };
            return err;
        };
        self.output = output.ptr;
        self.bytes = total;
    }

    /// Attempt both ranges. A retry visits only the registrations whose
    /// release has not yet been confirmed by the runtime.
    pub fn deinit(self: *Registration) !void {
        const api = self.api orelse return;
        const reg = api.registration.?;
        self.release_status = 0;
        if (self.output) |ptr| {
            self.release_status = reg.cudaHostUnregister(ptr);
            if (self.release_status == 0) {
                self.output = null;
                self.bytes = self.input_bytes;
            }
        }
        if (self.input) |ptr| {
            const status = reg.cudaHostUnregister(ptr);
            if (status == 0) {
                self.input = null;
                self.bytes -= self.input_bytes;
                self.input_bytes = 0;
            } else if (self.release_status == 0) {
                self.release_status = status;
            }
        }
        if (self.release_status != 0) return error.HostUnregisterFailed;
        self.* = .{};
    }
};
