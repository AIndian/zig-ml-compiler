//! Stream-ordered copies between mapped host staging and resident buffers.
const std = @import("std");
const abi = @import("abi.zig");
const ctx = @import("context.zig");

pub const Transfers = struct {
    module: abi.Handle,
    kernel: abi.Handle,
    input: *anyopaque,
    output: *anyopaque,
    input_len: u32,
    output_len: u32,

    /// The caller owns both mapped slices and must keep them live until all
    /// work completes and any captured graph using them has been destroyed.
    pub fn init(api: *const abi.Api, d: *ctx.Diagnostic, input: []const f32, output: []f32) !Transfers {
        if (input.len == 0 or output.len == 0 or
            input.len > std.math.maxInt(u32) or output.len > std.math.maxInt(u32))
            return error.BufferSizeMismatch;
        const src = try alias(api, d, input.ptr);
        const dst = try alias(api, d, output.ptr);
        d.operation = "cuModuleLoadData";
        var module: abi.Handle = null;
        const rc = api.cuModuleLoadData(&module, @embedFile("transfer.ptx"));
        switch (rc) {
            abi.CUDA_ERROR_NO_BINARY_FOR_GPU,
            abi.CUDA_ERROR_JIT_COMPILER_NOT_FOUND,
            abi.CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
            abi.CUDA_ERROR_JIT_COMPILATION_DISABLED,
            => return error.UnsupportedTransfers,
            else => try d.driver(rc),
        }
        errdefer _ = api.cuModuleUnload(module);
        d.operation = "cuModuleGetFunction";
        var kernel: abi.Handle = null;
        try d.driver(api.cuModuleGetFunction(&kernel, module, "transferWords"));
        return .{
            .module = module,
            .kernel = kernel,
            .input = src,
            .output = dst,
            .input_len = @intCast(input.len),
            .output_len = @intCast(output.len),
        };
    }

    fn alias(api: *const abi.Api, d: *ctx.Diagnostic, host: [*]const f32) !*anyopaque {
        const mapping = api.mapping orelse return error.UnsupportedTransfers;
        d.operation = "cudaHostGetDevicePointer";
        var device: abi.Handle = null;
        // CUDA takes void* to query an address. The upload kernel only reads
        // the input slice, even when the device and host addresses differ.
        const rc = mapping.cudaHostGetDevicePointer(&device, @constCast(host), 0);
        // Valid, request-owned pinned storage can still be unmappable.
        if (rc == abi.cudaErrorInvalidValue) return error.UnsupportedTransfers;
        try d.runtime(rc);
        return device orelse error.UnsupportedTransfers;
    }

    pub fn upload(self: *const Transfers, api: *const abi.Api, d: *ctx.Diagnostic, stream: abi.Handle, device: abi.Handle) !void {
        d.operation = "mappedUpload";
        try self.copy(api, d, stream, self.input, device, self.input_len);
    }

    pub fn download(self: *const Transfers, api: *const abi.Api, d: *ctx.Diagnostic, stream: abi.Handle, device: abi.Handle) !void {
        d.operation = "mappedDownload";
        try self.copy(api, d, stream, device, self.output, self.output_len);
    }

    fn copy(self: *const Transfers, api: *const abi.Api, d: *ctx.Diagnostic, stream: abi.Handle, src: abi.Handle, dst: abi.Handle, count: u32) !void {
        const threads = 128;
        const blocks = (count - 1) / threads + 1;
        var values = .{ src, dst, count };
        const args = [_]abi.Handle{ @ptrCast(&values[0]), @ptrCast(&values[1]), &values[2] };
        try d.driver(api.cuLaunchKernel(self.kernel, blocks, 1, 1, threads, 1, 1, 0, stream, &args, null));
    }

    /// Destroy all graph executables referencing the kernel before deinit.
    pub fn deinit(self: *Transfers, api: *const abi.Api) void {
        _ = api.cuModuleUnload(self.module);
        self.* = undefined;
    }
};
