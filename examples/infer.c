/* Small caller for the demo, residual and Gemm fixtures in tests/models. */
#include "zig_ml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *read_model(const char *path, size_t *bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    uint8_t *data = NULL;
    if (fseek(f, 0, SEEK_END) == 0) {
        long n = ftell(f);
        if (n > 0 && n <= 64 * 1024 * 1024 && fseek(f, 0, SEEK_SET) == 0) {
            *bytes = (size_t)n;
            data = malloc(*bytes);
            if (data && fread(data, 1, *bytes, f) != *bytes) {
                free(data);
                data = NULL;
            }
        }
    }
    fclose(f);
    return data;
}

int main(int argc, char **argv) {
    if (argc != 2 && !(argc == 3 && strcmp(argv[2], "--cuda") == 0)) {
        fprintf(stderr, "Usage: %s MODEL.onnx [--cuda]\n", argv[0]);
        return 2;
    }
    size_t bytes, nx, ny;
    uint8_t *data = read_model(argv[1], &bytes);
    if (!data) {
        fprintf(stderr, "Cannot read model or file outside 1 byte to 64 MiB\n");
        return 1;
    }
    zml_handle *model = NULL;
    uint32_t backend = argc == 3 ? ZML_CUDA : ZML_CPU;
    zml_status rc = zml_create(ZML_ABI_VERSION, backend, &model);
    if (rc == ZML_OK) rc = zml_prepare(model, data, bytes);
    free(data); /* The parsed model is now owned by the handle. */
    if (rc == ZML_OK) rc = zml_lengths(model, &nx, &ny);
    if (rc != ZML_OK) goto fail;

    const float demo[] = {1, 2, -2, 1};
    const float residual[] = {1, 2, -3, 4};
    const float gemm[] = {1, 2, 3, -1, 0, 2};
    const float *x;
    float y[8];
    if (nx == 4 && ny == 2) x = demo;
    else if (nx == 4 && ny == 8) x = residual;
    else if (nx == 6 && ny == 8) x = gemm;
    else {
        fprintf(stderr, "No example input for %zu inputs and %zu outputs\n", nx, ny);
        zml_destroy(model);
        return 1;
    }

    rc = zml_run(model, x, nx, y, ny);
    if (rc == ZML_OK) rc = zml_wait(model);
    if (rc != ZML_OK) goto fail;
    printf("Predictions: [");
    for (size_t i = 0; i < ny; ++i) printf("%s%g", i ? ", " : "", y[i]);
    printf("]\n");
    zml_destroy(model);
    return 0;

fail:
    fprintf(stderr, "zig-ml error %u (%s)\n", (unsigned)rc,
            model ? zml_last_error(model) : "create");
    zml_destroy(model);
    return 1;
}
