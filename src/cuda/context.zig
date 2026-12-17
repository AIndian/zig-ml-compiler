//! Translate the three CUDA status domains without losing the original code.
const abi = @import("abi.zig");
const Api = abi.Api;

pub const Diagnostic = struct {
    device: c_int = -1,
    step: ?usize = null,
    operation: []const u8 = "probe",
    m: usize = 0,
    k: usize = 0,
    n: usize = 0,
    source: enum { runtime, driver, cublas_lt } = .runtime,
    status: c_int = 0,

    pub fn select(self: *Diagnostic, plan: anytype, i: usize) void {
        const step = plan.steps[i];
        const shape = plan.tensors[step.result].shape;
        self.* = .{ .device = self.device, .step = i, .operation = @tagName(step.kind), .m = shape.rows, .k = plan.tensors[step.lhs].shape.cols, .n = shape.cols };
    }

    pub fn runtime(self: *Diagnostic, status: c_int) !void {
        if (status == 0) return;
        self.source = .runtime;
        self.status = status;
        return switch (status) {
            abi.cudaErrorMemoryAllocation => error.DeviceOutOfMemory,
            abi.cudaErrorNoDevice, abi.cudaErrorInvalidDevice => error.NoCudaDevice,
            abi.cudaErrorInsufficientDriver => error.InsufficientDriver,
            else => error.CudaRuntimeFailure,
        };
    }

    pub fn lt(self: *Diagnostic, status: c_int) !void {
        if (status == 0) return;
        self.source = .cublas_lt;
        self.status = status;
        return switch (status) {
            abi.CUBLAS_STATUS_ALLOC_FAILED => error.DeviceOutOfMemory,
            abi.CUBLAS_STATUS_NOT_SUPPORTED => error.UnsupportedAlgorithm,
            else => error.CublasLtFailure,
        };
    }

    pub fn driver(self: *Diagnostic, status: c_int) !void {
        if (status == 0) return;
        self.source = .driver;
        self.status = status;
        return error.CudaDriverFailure;
    }

    pub fn allocate(self: *Diagnostic, api: *const Api, bytes: usize) !abi.Handle {
        if (bytes == 0) return null;
        var ptr: abi.Handle = null;
        try self.runtime(api.cudaMalloc(&ptr, bytes));
        return ptr orelse error.DeviceOutOfMemory;
    }
};

pub const Info = struct {
    device: c_int,
    major: c_int,
    minor: c_int,
    driver: c_int,
    runtime: c_int,
    cublas_lt: usize,
};

/// Use the calling thread's current device. Never change the caller's selection.
pub fn probe(api: *const Api, d: *Diagnostic) !Info {
    d.* = .{};
    var count: c_int = 0;
    try d.runtime(api.cudaGetDeviceCount(&count));
    if (count <= 0) return error.NoCudaDevice;
    try d.runtime(api.cudaGetDevice(&d.device));
    var info: Info = undefined;
    info.device = d.device;
    try d.runtime(api.cudaDriverGetVersion(&info.driver));
    try d.runtime(api.cudaRuntimeGetVersion(&info.runtime));
    try d.runtime(api.cudaDeviceGetAttribute(&info.major, abi.cudaDevAttrComputeCapabilityMajor, d.device));
    try d.runtime(api.cudaDeviceGetAttribute(&info.minor, abi.cudaDevAttrComputeCapabilityMinor, d.device));
    info.cublas_lt = api.cublasLtGetVersion();
    if (info.driver < 13000) return error.InsufficientDriver;
    if (info.major < 7 or (info.major == 7 and info.minor < 5)) return error.UnsupportedCapability;
    return info;
}

pub fn offset(base: abi.Handle, elements: usize) abi.Handle {
    return @ptrFromInt(@intFromPtr(base.?) + elements * @sizeOf(f32));
}
