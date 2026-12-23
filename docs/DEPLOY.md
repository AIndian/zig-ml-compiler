# Running an ONNX model from Zig or C

[Quick start](../README.md#load-a-model-from-disk) · [C header](../include/zig_ml.h) · [CUDA setup](CUDA.md#setup-and-checks) · [Validation and timings](../benchmarks/V10.md) · [Packaging and rollback](PACKAGING.md)

Use the included [demo model](../tests/models/demo.onnx) to check an installation. It stores two sets of weights and biases and one ReLU. The C and Zig programs feed it the same two input rows as [the original example](../src/main.zig). The expected output is `[7.5, -2.5]`.

## Install and run

Use Zig 0.17.1 from the repository root. Choose a separate prefix for each build. The CPU build needs no NVIDIA software. On Windows the programs end in `.exe`. Run these commands from a shell that resolves the executable suffix, or append it explicitly.

```sh
zig build deploy -Doptimize=fast -p zig-out/cpu
./zig-out/cpu/bin/infer-zig tests/models/demo.onnx
./zig-out/cpu/bin/infer tests/models/demo.onnx
./zig-out/cpu/bin/infer tests/models/residual.onnx
./zig-out/cpu/bin/infer tests/models/gemm.onnx

zig build deploy -Doptimize=fast -Dcuda=true -p zig-out/gpu
./zig-out/gpu/bin/infer tests/models/demo.onnx --cuda
```

The installed header is `include/zig_ml.h`. Windows puts `zig_ml.dll` beside the executables and `zig_ml.lib` under `lib`. On Linux keep `lib/libzig_ml.so` next to the `bin` directory. The C example uses a relative library search path. The [C program](../examples/infer.c) selects demonstration inputs by length for the three small fixtures. The [Zig program](../examples/infer.zig) supplies only the demo input. For another model, provide your own input array.

## Supported files

ONNX describes a graph and its data. The [IR version](https://onnx.ai/onnx/repo-docs/IR.html) identifies the file schema. An opset fixes the operator definitions. The importer reads **IR 9 and exactly one standard-domain opset 13**. The [schema reader](../src/onnx/proto.zig) accepts one named graph with one FP32 matrix input, fixed positive dimensions, topologically ordered nodes and up to 16 matrix outputs. Give each produced value a unique name. Graph outputs are concatenated in declaration order.

| Operator | Accepted form | What the compiler does |
| --- | --- | --- |
| [MatMul](https://onnx.ai/onnx/operators/onnx__MatMul.html) | Activation `[M,K]` and constant `[K,N]` | Produce `[M,N]` using the shared CPU or GPU plan. |
| [Gemm](https://onnx.ai/onnx/operators/onnx__Gemm.html) | `alpha × (A × B) + beta × C`, constant B and optional constant C | Allow `transA=0` and `transB=0` or `1`. For `transB=1` read B as `[N,K]` and transpose during packing. Apply finite `alpha` after summation and precompute the scaled bias. The default scales are one. |
| [Add](https://onnx.ai/onnx/operators/onnx__Add.html) | Two equal-shaped activations, or an activation and a constant bias in either order | Add element by element, or repeat a row bias. |
| [Relu](https://onnx.ai/onnx/operators/onnx__Relu.html) | One activation | Replace negative values with zero. Fuse with a preceding product when sharing and export rules allow. |

A constant bias can be `[N]`, `[1,N]`, `[1]` or `[1,1]`. A single value repeats across columns. Other broadcast shapes fail. Gemm accepts an omitted C or an empty final input name. Variables with rank other than two, symbolic dimensions, custom domains, local functions, training graphs and external tensor files are outside this subset. The reader rejects unknown fields, including unsupported metadata. It does not automatically upgrade earlier model versions.

Weights are embedded FP32 initializers. Each uses one little-endian `raw_data` block or one packed `float_data` field. The reader rejects mixed, segmented and unpacked float encodings. Inputs and outputs are contiguous row-major arrays. Pass finite data and check the range of intermediate computations. A model can overflow even with finite inputs. FP16, replay and automatic selection remain separate [Zig API options](CUDA.md) with their own constraints.

### Resource limits

| Resource | Hard ceiling |
| --- | ---: |
| Serialized file | 64 MiB |
| Input, output, scratch and unpacked FP32 parameters combined | 128 MiB |
| Elements per tensor | 16,777,216 |
| Individual dimension | 65,536 |
| ONNX nodes / lowered nodes / initializers / intermediate shape declarations | 128 each |
| Graph outputs | 16 |
| Tensor or operator name | 256 UTF-8 bytes |
| Nested message depth below the root | 7 |

The [wire reader](../src/onnx/wire.zig) bounds every read by the enclosing message. The [importer](../src/onnx.zig) uses fixed tables, checks dimensions and computes the plan before allocating the packed parameters. Gemm with a bias uses two lowered nodes. Reused constants count for each packed copy. The budget covers numeric storage for one execution. Serialized bytes, fixed metadata, transient host copies during GPU setup, CUDA workspace, driver state and other requests are separate. The default library workspace limit is 8 MiB per request. Use `loadBounded` for lower limits in Zig.

## Zig ownership

```zig
var model = try ml.onnx.loadBounded(allocator, bytes, .{
    .file_bytes = 8 * 1024 * 1024,
    .tensor_bytes = 32 * 1024 * 1024,
});
defer model.deinit();
const scratch = try allocator.alloc(f32, model.plan.scratch_len);
defer allocator.free(scratch);
const output = try allocator.alloc(f32, model.plan.output_len);
defer allocator.free(output);
try model.plan.run(input, model.params, scratch, output);
```

The loaded model owns its parameters. Release the serialized bytes after loading. Retain the allocator until `model.deinit()`. The plan checks the array lengths and writable ranges. Use `model.plan.input_len` to size the input. Pass `model.plan` and `model.params` to `ml.cuda.prepare` to build an explicit GPU model. See [CUDA ownership](CUDA.md#ownership-and-timing) for lifetimes.

## C ABI version 1

An ABI defines the calling convention, data types and return values shared by compiled programs. The [header](../include/zig_ml.h) exposes an opaque handle. The [implementation](../src/c_api.zig) keeps the Zig layout, device pointers and stream private. Check every status before moving to the next call.

| Function | Contract |
| --- | --- |
| `zml_abi_version` | Report the loaded library’s interface version. |
| `zml_create` | Pass `ZML_ABI_VERSION` and either `ZML_CPU` or `ZML_CUDA`. A version mismatch or unavailable build fails. |
| `zml_prepare` | Borrow the ONNX bytes for this call only. After success, reuse this handle with the same model. On a preparation error retry or destroy the handle. |
| `zml_lengths` | Provide two distinct pointers to `size_t`. Returned lengths count floats, including all concatenated outputs. |
| `zml_run` | Pass aligned, disjoint host buffers of the exact lengths. Leave both buffers alive and untouched after a successful run. |
| `zml_wait` | Call once for each successful run. Only read the output on success. The CPU computes synchronously. CUDA can finish later. |
| `zml_last_error` | Borrow the diagnostic text. Inspect it before the next operation and branch on the numeric status. |
| `zml_destroy` | Drain pending work and release the handle. Null is accepted. Never reuse a destroyed handle. |

Serialize operations on a handle. Keep the CUDA thread and device unchanged through destruction. The CUDA build opens the device during preparation. An explicit CUDA error never redirects a run to CPU. Destroy the handle after an execution failure. Use separate handles for concurrent callers.

| Status | Meaning |
| --- | --- |
| 0 | Success |
| 1 | Invalid argument, alignment or overlapping buffers |
| 2 | ABI version mismatch |
| 3 | Wrong call order, such as a second run before wait |
| 4 | Invalid or unsupported model. Diagnostics include `UnsupportedIrVersion`, `UnsupportedOpset`, `DynamicDimension`, `ExternalDataDisabled` and `MemoryLimit`. |
| 5 | Incorrect input or output length |
| 6 | Backend unavailable or GPU preparation failed |
| 7 | Allocation failed |
| 8 | Execution failed |

## Check the installation

Run `zig build test` for CPU-only tests or `zig build test -Dcuda=true` with hardware. Repeat with `-Doptimize=fast`. The [validation script](../benchmarks/onnx_validate.py) regenerates each example in memory, checks it against the committed bytes, then compares CPU and CUDA outputs with ONNX Runtime. Python is only needed for this cross-check. See [the measured results](../benchmarks/V10.md) for versions and commands.
