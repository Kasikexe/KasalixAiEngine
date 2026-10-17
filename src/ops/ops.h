#pragma once

#include <cstdint>

#include "backend/cpu/thread_pool.h"
#include "tensor/tensor.h"

namespace kasalix::ops {

// y[i] = dot(weights row i, x), with quantized weights decoded inside the kernel.
// `pool` may be null; when provided, rows are split across workers.
void matvec(const tensor::Tensor& weights, const float* x, float* y, backend::ThreadPool* pool);

float dot(const float* a, const float* b, std::int64_t n);

// out = x / sqrt(mean(x^2) + eps) * weight
void rms_norm(const float* x, const float* weight, float* out, std::int64_t n, float eps);

// Rotary position embedding in llama.cpp's "norm" layout (adjacent dimension
// pairs), applied to every head of `q` and `k` in place at the given position.
// GGUF Llama checkpoints are permuted for this layout during conversion.
void rope(float* q, float* k, std::int64_t n_heads, std::int64_t n_kv_heads, std::int64_t head_dim,
          std::int64_t position, float theta);

// Numerically stable softmax in place. Throws Error(internal_error) when the input
// contains a non-finite value.
void softmax(float* values, std::int64_t n);

// gate[i] = silu(gate[i]) * up[i]
void swiglu(float* gate, const float* up, std::int64_t n);

void add_inplace(float* accumulator, const float* values, std::int64_t n);

}  // namespace kasalix::ops
