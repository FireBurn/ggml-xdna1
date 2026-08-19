#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// AMD XDNA1 / AIE2 NPU backend.
//
// GEMM kernels are synthesised in-process from a built-in AIE2 template, so
// there is no kernel directory, no per-shape build step and no mlir-aie or XRT
// at deploy time -- just this library and /dev/accel/accel0. Behaviour is
// tuned through the environment; see the README for the full list.
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_xdna1_reg(void);
GGML_BACKEND_API ggml_backend_t     ggml_backend_xdna1_init(void);
GGML_BACKEND_API bool               ggml_backend_is_xdna1(ggml_backend_t backend);

#ifdef __cplusplus
}
#endif
