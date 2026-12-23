# Recovering after CUDA context loss

Run both drills on a host with [CUDA 13 and Zig](CUDA.md#setup-and-checks). Each starts a fresh [Zig worker](../src/recovery.zig), validates a known prediction, tests a failure and verifies two replacement processes. The [Python supervisor](../scripts/recovery.py) exits successfully only when every stage matches the selected protocol.

```sh
zig build recovery-bin -Dcuda=true -Doptimize=fast
python -B scripts/recovery.py simulated.json
python -B scripts/recovery.py simulated.json --summarize
python -B scripts/recovery.py private.json --destroy-context
python -B scripts/recovery.py private.json --summarize --destroy-context
```

Use new filenames to preserve earlier evidence. Pass `--worker PATH` for a custom install prefix. Replaying a file with `--destroy-context` rejects an injected failure. The [protocol tests](../scripts/test_recovery.py) also reject incomplete restarts, missing ownership checks and unrelated CUDA failures.

| Drill | Fault | Required first worker exit |
| --- | --- | ---: |
| Default | Inject runtime status 709 after a successful event wait | 75 |
| `--destroy-context` | Destroy the worker's own private CUDA context and verify real driver and runtime errors | 76 |

## What the private drill checks

1. A context is the CUDA state that owns resources such as streams and device memory. The worker creates a private context for the first visible device. In its local API table it checks the current device instead of calling `cudaSetDevice`, which would switch to the primary context. See [NVIDIA's runtime and driver interoperability rules](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DRIVER.html).
2. A normal inference must produce both expected values. A second inference leaves its result on the GPU. Before accepting that result, the worker verifies that both the current context and the request stream belong to the private context. It waits for all submitted work to complete successfully.
3. A helper thread calls `cuCtxDestroy` on the private context. The inference thread makes no CUDA calls until the helper has exited. The driver must report successful destruction followed by `CUDA_ERROR_CONTEXT_IS_DESTROYED` (709) when the inference thread calls `cuCtxSynchronize`. This exercises [CUDA's documented cross-thread destruction behavior](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html).
4. Destruction invalidates the old stream, events and device addresses. Test-only callbacks route the request's completion and abort checks to `cudaDeviceSynchronize` without submitting those handles. The runtime must return 201 (device uninitialized) or 709 (context destroyed). The normal request error path must then reject download and reuse. The output buffer must remain untouched. The process exits without trying to free already invalidated resources.
5. The supervisor validates the first worker's evidence and starts a clean CPU worker with CUDA hidden. It then starts a new CUDA worker. Both must reproduce the expected predictions. A timeout, crash, wrong failure or bad prediction fails the drill.

This is a controlled loss of a drained context before releasing the second result. It does not test physical GPU removal, a driver reset, outstanding transfers during a fault or recovery from a host crash. No GPU reset or primary context reset occurs. Use [the rollback procedure](PACKAGING.md#disable-cuda-and-roll-back) for deployment incidents.
