#include "ops/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "common/error.h"

namespace kasalix::ops {
namespace {

float dot_f32(const float* a, const float* b, std::int64_t n) {
  float sum = 0.0F;
  for (std::int64_t i = 0; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

float dot_f16(const std::uint8_t* a, const float* b, std::int64_t n) {
  float sum = 0.0F;
  for (std::int64_t i = 0; i < n; ++i) {
    std::uint16_t half = 0;
    std::memcpy(&half, a + static_cast<std::size_t>(i) * 2U, sizeof(half));
    sum += tensor::f16_to_f32(half) * b[i];
  }
  return sum;
}

float dot_q8_0(const std::uint8_t* a, const float* b, std::int64_t n) {
  float sum = 0.0F;
  const std::int64_t blocks = n / 32;
  for (std::int64_t block = 0; block < blocks; ++block) {
    std::uint16_t half = 0;
    std::memcpy(&half, a, sizeof(half));
    const float scale = tensor::f16_to_f32(half);
    const auto* quants = reinterpret_cast<const std::int8_t*>(a + 2);
    float block_sum = 0.0F;
    for (std::int64_t i = 0; i < 32; ++i) {
      block_sum += static_cast<float>(quants[i]) * b[block * 32 + i];
    }
    sum += scale * block_sum;
    a += 34;
  }
  return sum;
}

constexpr std::int64_t kParallelMatvecThreshold = 1 << 16;

}  // namespace

float dot(const float* a, const float* b, std::int64_t n) {
  if (a == nullptr || b == nullptr || n <= 0) {
    throw Error(ErrorCode::internal_error, "dot received an empty operand");
  }
  return dot_f32(a, b, n);
}

void matvec(const tensor::Tensor& weights, const float* x, float* y, backend::ThreadPool* pool) {
  if (!weights.defined() || x == nullptr || y == nullptr) {
    throw Error(ErrorCode::internal_error, "matvec received an undefined operand");
  }
  const std::int64_t rows = weights.rows();
  const std::int64_t cols = weights.cols();

  const auto run = [&](std::int64_t begin, std::int64_t end) {
    if (weights.dtype() == tensor::DType::f32) {
      const float* data = weights.f32_data();
      for (std::int64_t row = begin; row < end; ++row) {
        y[row] = dot_f32(data + row * cols, x, cols);
      }
    } else {
      const std::uint8_t* data = weights.raw_data();
      const std::int64_t row_bytes = cols / tensor::dtype_block_size(weights.dtype()) *
                                     tensor::dtype_block_bytes(weights.dtype());
      for (std::int64_t row = begin; row < end; ++row) {
        const std::uint8_t* row_data = data + row * row_bytes;
        y[row] = weights.dtype() == tensor::DType::q8_0 ? dot_q8_0(row_data, x, cols)
                                                        : dot_f16(row_data, x, cols);
      }
    }
  };

  if (pool != nullptr && rows * cols >= kParallelMatvecThreshold) {
    pool->parallel_for(rows, run);
  } else {
    run(0, rows);
  }
}

void rms_norm(const float* x, const float* weight, float* out, std::int64_t n, float eps) {
  if (x == nullptr || weight == nullptr || out == nullptr || n <= 0) {
    throw Error(ErrorCode::internal_error, "rms_norm received an invalid operand");
  }
  float sum_squares = 0.0F;
  for (std::int64_t i = 0; i < n; ++i) {
    sum_squares += x[i] * x[i];
  }
  const float scale = 1.0F / std::sqrt(sum_squares / static_cast<float>(n) + eps);
  for (std::int64_t i = 0; i < n; ++i) {
    out[i] = x[i] * scale * weight[i];
  }
}

void rope(float* q, float* k, std::int64_t n_heads, std::int64_t n_kv_heads, std::int64_t head_dim,
          std::int64_t position, float theta) {
  if (q == nullptr || k == nullptr || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
      head_dim % 2 != 0 || theta <= 0.0F || position < 0) {
    throw Error(ErrorCode::internal_error, "rope received an invalid operand");
  }
  const std::int64_t half = head_dim / 2;
  // GGUF Llama checkpoints store Q/K rows in llama.cpp's "norm" rotary layout:
  // dimension (2i, 2i+1) is one rotated pair, with frequency theta^(-2i/head_dim).
  // Hugging Face's half-split pairing only applies to the original, unpermuted
  // checkpoint, so pairing head[i] with head[i + half] here silently corrupts
  // attention as the position index grows.
  const auto rotate = [&](float* head) {
    for (std::int64_t i = 0; i < half; ++i) {
      const float frequency =
          static_cast<float>(position) /
          std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
      const float cosine = std::cos(frequency);
      const float sine = std::sin(frequency);
      const float x0 = head[2 * i];
      const float x1 = head[2 * i + 1];
      head[2 * i] = x0 * cosine - x1 * sine;
      head[2 * i + 1] = x0 * sine + x1 * cosine;
    }
  };

  for (std::int64_t head = 0; head < n_heads; ++head) {
    rotate(q + head * head_dim);
  }
  for (std::int64_t head = 0; head < n_kv_heads; ++head) {
    rotate(k + head * head_dim);
  }
}

void softmax(float* values, std::int64_t n) {
  if (values == nullptr || n <= 0) {
    throw Error(ErrorCode::internal_error, "softmax received an invalid operand");
  }
  float maximum = values[0];
  bool finite = std::isfinite(maximum);
  for (std::int64_t i = 1; i < n; ++i) {
    maximum = std::max(maximum, values[i]);
    finite = finite && std::isfinite(values[i]);
  }
  if (!finite) {
    throw Error(ErrorCode::internal_error, "softmax input contains a non-finite value");
  }
  float total = 0.0F;
  for (std::int64_t i = 0; i < n; ++i) {
    values[i] = std::exp(values[i] - maximum);
    total += values[i];
  }
  if (!(total > 0.0F) || !std::isfinite(total)) {
    throw Error(ErrorCode::internal_error, "softmax normaliser is not finite");
  }
  for (std::int64_t i = 0; i < n; ++i) {
    values[i] /= total;
  }
}

void swiglu(float* gate, const float* up, std::int64_t n) {
  if (gate == nullptr || up == nullptr || n <= 0) {
    throw Error(ErrorCode::internal_error, "swiglu received an invalid operand");
  }
  for (std::int64_t i = 0; i < n; ++i) {
    const float value = gate[i];
    const float silu = value / (1.0F + std::exp(-value));
    gate[i] = silu * up[i];
  }
}

void add_inplace(float* accumulator, const float* values, std::int64_t n) {
  if (accumulator == nullptr || values == nullptr || n <= 0) {
    throw Error(ErrorCode::internal_error, "add_inplace received an invalid operand");
  }
  for (std::int64_t i = 0; i < n; ++i) {
    accumulator[i] += values[i];
  }
}

}  // namespace kasalix::ops
