#ifndef ZIG_ML_H
#define ZIG_ML_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ABI v1. Each handle supports one prepared model and one outstanding run.
 * Serialize calls on each handle. For CUDA, keep the same current device
 * and calling thread through destruction. No CUDA headers are required. */
typedef struct zml_handle zml_handle;
typedef uint32_t zml_status;

#define ZML_ABI_VERSION 1u
#define ZML_CPU 0u
#define ZML_CUDA 1u

#define ZML_OK 0u
#define ZML_INVALID_ARGUMENT 1u
#define ZML_ABI_MISMATCH 2u
#define ZML_BAD_STATE 3u
#define ZML_INVALID_MODEL 4u
#define ZML_BUFFER_SIZE 5u
#define ZML_BACKEND_UNAVAILABLE 6u
#define ZML_OUT_OF_MEMORY 7u
#define ZML_EXECUTION_ERROR 8u

uint32_t zml_abi_version(void);

/* Pass ZML_ABI_VERSION and an explicit backend. A failed call clears *out.
 * A CPU-only library rejects ZML_CUDA. A CUDA build probes during prepare. */
zml_status zml_create(uint32_t abi_version, uint32_t backend, zml_handle **out);

/* Borrow the complete ONNX file for this call only. The handle owns the
 * prepared model. Retry after failure or destroy the handle. */
zml_status zml_prepare(zml_handle *h, const uint8_t *onnx, size_t bytes);

/* Use distinct destinations. All lengths below count floats. */
zml_status zml_lengths(zml_handle *h, size_t *input_len, size_t *output_len);

/* Supply disjoint, aligned host arrays of exactly the reported lengths.
 * CPU computation is synchronous. CUDA submits work and may return early.
 * After every successful run call wait once, keeping both arrays live and
 * untouched until it returns. Output is valid only on successful wait.
 * An execution failure requires destroying the handle. */
zml_status zml_run(zml_handle *h, const float *input, size_t input_len,
                   float *output, size_t output_len);
zml_status zml_wait(zml_handle *h);

/* Borrowed diagnostic for the last operation. Never free it. Branch on
 * status codes above, as diagnostic text may change between builds. */
const char *zml_last_error(const zml_handle *h);

/* Wait for pending work and release all resources. NULL is accepted.
 * After destruction the handle is invalid. Call wait first to see errors. */
void zml_destroy(zml_handle *h);

#ifdef __cplusplus
}
#endif
#endif
