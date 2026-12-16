// Monotonic Linux clock for the OxCaml benchmark. No math runs in C.
#include <caml/mlvalues.h>
#include <time.h>
#include <stdlib.h>

CAMLprim value bench_monotonic_ns(value unit) {
    (void)unit;
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) abort();
    return Val_long(t.tv_sec * 1000000000L + t.tv_nsec);
}

// OxCaml emits symbol references in the primitive table even when it
// lowers every call to an instruction. Never time an emulated fallback.
void caml_avx_float32x8_max(void) { abort(); }
void caml_avx_float32x8_mul(void) { abort(); }
void caml_avx_float32x8_add(void) { abort(); }
void caml_avx_vec256_broadcast_32(void) { abort(); }
void caml_float32x4_low_of_float32(void) { abort(); }
