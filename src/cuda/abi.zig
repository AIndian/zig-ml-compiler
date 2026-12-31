//! CUDA 13 ABI subset from cuda_runtime_api.h, cuda.h and cublasLt.h.
//! Loading the libraries at run time lets the GPU build report missing CUDA.
//! A CPU build never needs the toolkit or driver.
const std = @import("std");
const builtin = @import("builtin");

// driver_types.h
pub const cudaDevAttrComputeCapabilityMajor = 75;
pub const cudaDevAttrComputeCapabilityMinor = 76;
pub const cudaErrorInvalidValue = 1;
pub const cudaErrorMemoryAllocation = 2;
pub const cudaErrorInsufficientDriver = 35;
pub const cudaErrorNoDevice = 100;
pub const cudaErrorInvalidDevice = 101;
pub const cudaMemcpyHostToDevice = 1;
pub const cudaMemcpyDeviceToHost = 2;
pub const cudaMemcpyDeviceToDevice = 3;
pub const cudaStreamNonBlocking = 1;
pub const cudaStreamCaptureModeThreadLocal = 1;
pub const cudaEventDefault = 0;
pub const cudaEventBlockingSync = 1;
pub const cudaEventDisableTiming = 2;
pub const cudaEventRecordExternal = 1;
pub const cudaHostAllocMapped = 2;
pub const cudaHostRegisterDefault = 0;

// cuda.h driver statuses when PTX cannot be compiled on this installation.
pub const CUDA_ERROR_NO_BINARY_FOR_GPU = 209;
pub const CUDA_ERROR_JIT_COMPILER_NOT_FOUND = 221;
pub const CUDA_ERROR_UNSUPPORTED_PTX_VERSION = 222;
pub const CUDA_ERROR_JIT_COMPILATION_DISABLED = 223;

// library_types.h, cublas_api.h and cublasLt.h
pub const CUDA_R_32F = 0;
pub const CUDA_R_16F = 2;
pub const CUBLAS_COMPUTE_32F = 68;
pub const CUBLAS_COMPUTE_32F_PEDANTIC = 69;
pub const CUBLAS_STATUS_ALLOC_FAILED = 3;
pub const CUBLAS_STATUS_INVALID_VALUE = 7;
pub const CUBLAS_STATUS_NOT_SUPPORTED = 15;
pub const CUBLASLT_MATMUL_DESC_EPILOGUE = 7;
pub const CUBLASLT_MATMUL_DESC_BIAS_POINTER = 8;
pub const CUBLASLT_EPILOGUE_DEFAULT = 1;
pub const CUBLASLT_EPILOGUE_RELU = 2;
pub const CUBLASLT_EPILOGUE_BIAS = 4;
pub const CUBLASLT_EPILOGUE_RELU_BIAS = 6;
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1;
pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES = 5;
pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES = 6;
pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES = 7;
pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES = 8;
pub const CUBLASLT_ALGO_CONFIG_ID = 0;
pub const CUBLASLT_ALGO_CONFIG_TILE_ID = 1;
pub const CUBLASLT_ALGO_CONFIG_SPLITK_NUM = 2;
pub const CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME = 3;
pub const CUBLASLT_ALGO_CONFIG_STAGES_ID = 6;
pub const CUBLASLT_MATMUL_TILE_128x32 = 16;
pub const CUBLASLT_MATMUL_TILE_128x128 = 20;
pub const CUBLASLT_MATMUL_STAGES_8x4 = 26;
pub const CUBLASLT_MATMUL_STAGES_8x5 = 28;
pub const CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE = 2;

pub const Handle = ?*anyopaque;
const Input = ?*const anyopaque;
pub const Algo = extern struct { data: [8]u64 };
pub const Heuristic = extern struct {
    algo: Algo,
    workspaceSize: usize,
    state: c_int,
    wavesCount: f32,
    reserved: [4]c_int,
};

const Lib = if (builtin.os.tag == .windows) WindowsLibrary else std.DynLib;

/// Older or restricted installations can still use heuristic-only tuning.
const SplitKApi = struct {
    cublasLtMatmulAlgoConfigSetAttribute: *const fn (*Algo, c_int, Input, usize) callconv(.c) c_int,
    cublasLtMatmulAlgoCheck: *const fn (Handle, Handle, Handle, Handle, Handle, Handle, *const Algo, *Heuristic) callconv(.c) c_int,

    fn load(lt: *Lib) ?SplitKApi {
        var result: SplitKApi = undefined;
        const info = @typeInfo(SplitKApi).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(result, name) = lt.lookup(T, name) orelse return null;
        }
        return result;
    }
};

// An installation without mapped host memory can still run ordinary requests.
const MappingApi = struct {
    cudaHostAlloc: *const fn (*Handle, usize, c_uint) callconv(.c) c_int,
    cudaHostGetDevicePointer: *const fn (*Handle, Handle, c_uint) callconv(.c) c_int,

    fn load(runtime: *Lib) ?MappingApi {
        return .{
            .cudaHostAlloc = runtime.lookup(@FieldType(MappingApi, "cudaHostAlloc"), "cudaHostAlloc") orelse return null,
            .cudaHostGetDevicePointer = runtime.lookup(@FieldType(MappingApi, "cudaHostGetDevicePointer"), "cudaHostGetDevicePointer") orelse return null,
        };
    }
};

// Caller-owned pages can be registered independently of mapped allocations.
const RegistrationApi = struct {
    cudaHostRegister: *const fn (Handle, usize, c_uint) callconv(.c) c_int,
    cudaHostUnregister: *const fn (Handle) callconv(.c) c_int,

    fn load(runtime: *Lib) ?RegistrationApi {
        return .{
            .cudaHostRegister = runtime.lookup(@FieldType(RegistrationApi, "cudaHostRegister"), "cudaHostRegister") orelse return null,
            .cudaHostUnregister = runtime.lookup(@FieldType(RegistrationApi, "cudaHostUnregister"), "cudaHostUnregister") orelse return null,
        };
    }
};

/// Optional as a group. A missing graph symbol leaves ordinary dispatch usable.
const GraphApi = struct {
    const Record = *const fn (Handle, Handle, c_uint) callconv(.c) c_int;
    cudaEventRecordWithFlags: ?Record,
    cudaStreamBeginCapture: *const fn (Handle, c_int) callconv(.c) c_int,
    cudaStreamEndCapture: *const fn (Handle, *Handle) callconv(.c) c_int,
    cudaGraphInstantiate: *const fn (*Handle, Handle, c_ulonglong) callconv(.c) c_int,
    cudaGraphDestroy: *const fn (Handle) callconv(.c) c_int,
    cudaGraphExecDestroy: *const fn (Handle) callconv(.c) c_int,
    cudaGraphLaunch: *const fn (Handle, Handle) callconv(.c) c_int,

    fn load(runtime: *Lib) ?GraphApi {
        var graphs: GraphApi = undefined;
        const info = @typeInfo(GraphApi).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            if (T == ?Record) {
                @field(graphs, name) = runtime.lookup(Record, name);
            } else @field(graphs, name) = runtime.lookup(T, name) orelse return null;
        }
        return graphs;
    }
};

pub const Api = struct {
    driver: Lib,
    runtime: Lib,
    lt: Lib,
    graphs: ?GraphApi,
    mapping: ?MappingApi,
    registration: ?RegistrationApi,
    split_k: ?SplitKApi,

    cudaGetDeviceCount: *const fn (*c_int) callconv(.c) c_int,
    cudaGetDevice: *const fn (*c_int) callconv(.c) c_int,
    cudaSetDevice: *const fn (c_int) callconv(.c) c_int,
    cudaDeviceGetAttribute: *const fn (*c_int, c_int, c_int) callconv(.c) c_int,
    cudaDriverGetVersion: *const fn (*c_int) callconv(.c) c_int,
    cudaRuntimeGetVersion: *const fn (*c_int) callconv(.c) c_int,
    cudaGetErrorString: *const fn (c_int) callconv(.c) [*:0]const u8,
    cudaStreamCreateWithFlags: *const fn (*Handle, c_uint) callconv(.c) c_int,
    cudaStreamSynchronize: *const fn (Handle) callconv(.c) c_int,
    cudaStreamDestroy: *const fn (Handle) callconv(.c) c_int,
    cudaEventCreateWithFlags: *const fn (*Handle, c_uint) callconv(.c) c_int,
    cudaEventRecord: *const fn (Handle, Handle) callconv(.c) c_int,
    cudaEventSynchronize: *const fn (Handle) callconv(.c) c_int,
    cudaEventElapsedTime: *const fn (*f32, Handle, Handle) callconv(.c) c_int,
    cudaEventDestroy: *const fn (Handle) callconv(.c) c_int,
    cudaMalloc: *const fn (*Handle, usize) callconv(.c) c_int,
    cudaMemGetInfo: *const fn (*usize, *usize) callconv(.c) c_int,
    cudaFree: *const fn (Handle) callconv(.c) c_int,
    cudaMallocHost: *const fn (*Handle, usize) callconv(.c) c_int,
    cudaFreeHost: *const fn (Handle) callconv(.c) c_int,
    cudaMemcpyAsync: *const fn (Handle, Input, usize, c_int, Handle) callconv(.c) c_int,
    cudaMemsetAsync: *const fn (Handle, c_int, usize, Handle) callconv(.c) c_int,

    cuStreamGetCtx: *const fn (Handle, *Handle) callconv(.c) c_int,
    cuCtxSetCurrent: *const fn (Handle) callconv(.c) c_int,
    cuModuleLoadData: *const fn (*Handle, Input) callconv(.c) c_int,
    cuModuleGetFunction: *const fn (*Handle, Handle, [*:0]const u8) callconv(.c) c_int,
    cuLaunchKernel: *const fn (Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, ?[*]const Handle, ?[*]const Handle) callconv(.c) c_int,
    cuModuleUnload: *const fn (Handle) callconv(.c) c_int,
    cuProfilerStart: *const fn () callconv(.c) c_int,
    cuProfilerStop: *const fn () callconv(.c) c_int,

    cublasLtGetVersion: *const fn () callconv(.c) usize,
    cublasLtCreate: *const fn (*Handle) callconv(.c) c_int,
    cublasLtDestroy: *const fn (Handle) callconv(.c) c_int,
    cublasLtMatrixLayoutCreate: *const fn (*Handle, c_int, u64, u64, i64) callconv(.c) c_int,
    cublasLtMatrixLayoutDestroy: *const fn (Handle) callconv(.c) c_int,
    cublasLtMatmulDescCreate: *const fn (*Handle, c_int, c_int) callconv(.c) c_int,
    cublasLtMatmulDescDestroy: *const fn (Handle) callconv(.c) c_int,
    cublasLtMatmulDescSetAttribute: *const fn (Handle, c_int, Input, usize) callconv(.c) c_int,
    cublasLtMatmulPreferenceCreate: *const fn (*Handle) callconv(.c) c_int,
    cublasLtMatmulPreferenceDestroy: *const fn (Handle) callconv(.c) c_int,
    cublasLtMatmulPreferenceSetAttribute: *const fn (Handle, c_int, Input, usize) callconv(.c) c_int,
    cublasLtMatmulAlgoGetHeuristic: *const fn (Handle, Handle, Handle, Handle, Handle, Handle, Handle, c_int, [*]Heuristic, *c_int) callconv(.c) c_int,
    cublasLtMatmulAlgoConfigGetAttribute: *const fn (*const Algo, c_int, Handle, usize, ?*usize) callconv(.c) c_int,
    cublasLtMatmul: *const fn (Handle, Handle, Input, Input, Handle, Input, Handle, Input, Input, Handle, Handle, Handle, ?*const Algo, Handle, usize, Handle) callconv(.c) c_int,

    pub fn open() !Api {
        const windows = builtin.os.tag == .windows;
        if (@sizeOf(usize) != 8 or (!windows and builtin.os.tag != .linux)) @compileError("CUDA requires 64-bit Windows or Linux");
        if (!windows and !builtin.link_libc) @compileError("CUDA library loading on Linux requires libc");
        var api: Api = undefined;
        api.driver = Lib.open(if (windows) "nvcuda.dll" else "libcuda.so.1") catch return error.CudaDriverUnavailable;
        errdefer api.driver.close();
        api.runtime = Lib.open(if (windows) "cudart64_13.dll" else "libcudart.so.13") catch return error.CudaRuntimeUnavailable;
        errdefer api.runtime.close();
        api.lt = Lib.open(if (windows) "cublasLt64_13.dll" else "libcublasLt.so.13") catch return error.CublasLtUnavailable;
        errdefer api.lt.close();
        api.graphs = GraphApi.load(&api.runtime);
        api.mapping = MappingApi.load(&api.runtime);
        api.registration = RegistrationApi.load(&api.runtime);
        api.split_k = SplitKApi.load(&api.lt);
        @setEvalBranchQuota(10000);
        const info = @typeInfo(Api).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            if (T == Lib or T == ?GraphApi or T == ?SplitKApi or T == ?MappingApi or T == ?RegistrationApi) continue;
            const lib = if (comptime std.mem.startsWith(u8, name, "cuda"))
                &api.runtime
            else if (comptime std.mem.startsWith(u8, name, "cublasLt"))
                &api.lt
            else
                &api.driver;
            @field(api, name) = lib.lookup(T, name) orelse return error.CudaSymbolMissing;
        }
        // On Windows, unloading both CUDA DLLs after the first matmul causes
        // cuBLASLtCreate to fail with status 14 on the next open. Keep the
        // runtime mapped once per process while balancing every loader call.
        if (windows) try api.runtime.pin();
        return api;
    }

    pub fn close(self: *Api) void {
        self.lt.close();
        self.runtime.close();
        self.driver.close();
    }
};

// Zig 0.17's std.DynLib has no Win32 backend. Restrict the driver to
// System32 and the toolkit to CUDA_PATH rather than searching the CWD.
const WindowsLibrary = struct {
    module: *anyopaque,
    const system32 = 0x800;
    const dll_load_dir = 0x100;
    extern "kernel32" fn GetEnvironmentVariableW([*:0]const u16, [*]u16, u32) callconv(.winapi) u32;
    extern "kernel32" fn LoadLibraryExW([*:0]const u16, Handle, u32) callconv(.winapi) Handle;
    extern "kernel32" fn GetProcAddress(*anyopaque, [*:0]const u8) callconv(.winapi) Handle;
    extern "kernel32" fn GetModuleHandleExW(u32, *const anyopaque, *Handle) callconv(.winapi) c_int;
    extern "kernel32" fn FreeLibrary(*anyopaque) callconv(.winapi) c_int;

    fn pin(self: WindowsLibrary) !void {
        const from_address = 0x4;
        const pin_until_exit = 0x1;
        var pinned: Handle = null;
        if (GetModuleHandleExW(from_address | pin_until_exit, self.module, &pinned) == 0)
            return error.CudaRuntimeUnavailable;
    }

    fn open(comptime name: []const u8) !WindowsLibrary {
        const wide = std.unicode.utf8ToUtf16LeStringLiteral;
        if (comptime std.mem.eql(u8, name, "nvcuda.dll"))
            return .{ .module = LoadLibraryExW(wide(name), null, system32) orelse return error.FileNotFound };
        var path: [32768]u16 = undefined;
        const len = GetEnvironmentVariableW(wide("CUDA_PATH"), &path, path.len);
        if (len == 0 or len >= path.len) return error.FileNotFound;
        inline for (.{ "\\bin\\x64\\", "\\bin\\" }) |dir| {
            const suffix = wide(dir ++ name);
            if (len + suffix.len >= path.len) return error.NameTooLong;
            @memcpy(path[len..][0..suffix.len], suffix);
            path[len + suffix.len] = 0;
            if (LoadLibraryExW(path[0 .. len + suffix.len :0].ptr, null, system32 | dll_load_dir)) |module| return .{ .module = module };
        }
        return error.FileNotFound;
    }

    fn lookup(self: *WindowsLibrary, comptime T: type, name: [:0]const u8) ?T {
        return @ptrCast(GetProcAddress(self.module, name.ptr) orelse return null);
    }

    fn close(self: *WindowsLibrary) void {
        _ = FreeLibrary(self.module);
    }
};

test "CUDA 13 cuBLASLt ABI sizes and offsets" {
    try std.testing.expectEqual(64, @sizeOf(Algo));
    try std.testing.expectEqual(96, @sizeOf(Heuristic));
    try std.testing.expectEqual(64, @offsetOf(Heuristic, "workspaceSize"));
    try std.testing.expectEqual(72, @offsetOf(Heuristic, "state"));
}
