#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// AMD XDNA1 / AIE2 NPU backend.
//
// Kernels are compiled per GEMM shape (see kernel/gen_gemm.py) and loaded at
// init from a directory of gemm_<M>x<K>x<N> subdirectories. Set XDNA1_KERNELS
// to point at it; it defaults to ./kernels.
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_xdna1_reg(void);
GGML_BACKEND_API ggml_backend_t     ggml_backend_xdna1_init(void);
GGML_BACKEND_API bool               ggml_backend_is_xdna1(ggml_backend_t backend);

#ifdef __cplusplus
}
#endif
