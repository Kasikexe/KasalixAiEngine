#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "backend/cpu/thread_pool.h"
#include "harness.h"
#include "ops/ops.h"
#include "tensor/dtype.h"
#include "tensor/tensor.h"

namespace {

using kasalix::tensor::DType;
using kasalix::tensor::Tensor;

std::vector<std::uint8_t> f32_bytes(const std::vector<float>& values) {
  std::vector<std::uint8_t> bytes(values.size() * sizeof(float));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

std::vector<std::uint8_t> f16_bytes(const std::vector<float>& values) {
  std::vector<std::uint8_t> bytes(values.size() * sizeof(std::uint16_t));
  std::size_t offset = 0;
  for (const float value : values) {
    const std::uint16_t half = kasalix::tensor::f32_to_f16(value);
    std::memcpy(bytes.data() + offset, &half, sizeof(half));
    offset += sizeof(half);
  }
  return bytes;
}

}  // namespace

KASALIX_TEST_CASE(ops, matvec_f32) {
  const Tensor weights("w", {3, 2}, DType::f32, f32_bytes({1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}));
  const float x[3] = {1.0F, 1.0F, 1.0F};
  float y[2] = {0.0F, 0.0F};
  kasalix::ops::matvec(weights, x, y, nullptr);
  CHECK_EQ(y[0], 6.0F);
  CHECK_EQ(y[1], 15.0F);
}

KASALIX_TEST_CASE(ops, matvec_f16) {
  const Tensor weights("w", {2, 1}, DType::f16, f16_bytes({1.0F, 2.0F}));
  const float x[2] = {3.0F, 4.0F};
  float y[1] = {0.0F};
  kasalix::ops::matvec(weights, x, y, nullptr);
  CHECK_NEAR(y[0], 11.0F, 1e-6);
}

KASALIX_TEST_CASE(ops, matvec_q8_0) {
  const std::uint16_t scale = kasalix::tensor::f32_to_f16(1.0F);
  std::vector<std::uint8_t> raw(34, 0);
  std::memcpy(raw.data(), &scale, sizeof(scale));
  for (int i = 0; i < 32; ++i) {
    raw[2 + i] = static_cast<std::uint8_t>(i + 1);
  }
  const Tensor weights("w", {32, 1}, DType::q8_0, raw);
  std::vector<float> x(32, 1.0F);
  float y[1] = {0.0F};
  kasalix::ops::matvec(weights, x.data(), y, nullptr);
  CHECK_NEAR(y[0], 528.0F, 1e-3);
}

KASALIX_TEST_CASE(ops, matvec_parallel_matches_serial) {
  constexpr std::int64_t rows = 32;
  constexpr std::int64_t cols = 64;
  std::vector<float> values(static_cast<std::size_t>(rows * cols));
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>((i % 17) - 8) * 0.25F;
  }
  const Tensor weights("w", {cols, rows}, DType::f32, f32_bytes(values));
  std::vector<float> x(static_cast<std::size_t>(cols));
  for (std::int64_t i = 0; i < cols; ++i) {
    x[static_cast<std::size_t>(i)] = static_cast<float>(i % 5) - 2.0F;
  }
  std::vector<float> serial(static_cast<std::size_t>(rows), 0.0F);
  std::vector<float> parallel(static_cast<std::size_t>(rows), 0.0F);
  kasalix::ops::matvec(weights, x.data(), serial.data(), nullptr);
  kasalix::backend::ThreadPool pool(4);
  kasalix::ops::matvec(weights, x.data(), parallel.data(), &pool);
  for (std::size_t i = 0; i < serial.size(); ++i) {
    CHECK_EQ(serial[i], parallel[i]);
  }
}

KASALIX_TEST_CASE(ops, rms_norm_known_values) {
  const float x[2] = {3.0F, 4.0F};
  const float weight[2] = {1.0F, 1.0F};
  float out[2] = {0.0F, 0.0F};
  kasalix::ops::rms_norm(x, weight, out, 2, 0.0F);
  CHECK_NEAR(out[0], 0.84852813F, 1e-6);
  CHECK_NEAR(out[1], 1.13137084F, 1e-6);

  const float scaled_weight[2] = {2.0F, 0.5F};
  kasalix::ops::rms_norm(x, scaled_weight, out, 2, 0.0F);
  CHECK_NEAR(out[0], 1.69705627F, 1e-6);
  CHECK_NEAR(out[1], 0.56568542F, 1e-6);
}

KASALIX_TEST_CASE(ops, rope_position_zero_is_identity) {
  float q[2] = {1.5F, -0.25F};
  float k[2] = {0.75F, 2.0F};
  kasalix::ops::rope(q, k, 1, 1, 2, 0, 10000.0F);
  CHECK_NEAR(q[0], 1.5F, 1e-7);
  CHECK_NEAR(q[1], -0.25F, 1e-7);
  CHECK_NEAR(k[0], 0.75F, 1e-7);
  CHECK_NEAR(k[1], 2.0F, 1e-7);
}

KASALIX_TEST_CASE(ops, rope_rotates_by_position) {
  float q[2] = {1.0F, 0.0F};
  float k[2] = {0.0F, 0.0F};
  kasalix::ops::rope(q, k, 1, 1, 2, 1, 10000.0F);
  CHECK_NEAR(q[0], std::cos(1.0F), 1e-6);
  CHECK_NEAR(q[1], std::sin(1.0F), 1e-6);

  // Rotation preserves each adjacent pair's norm and is applied per head.
  float multi[8] = {1.0F, 2.0F, 3.0F, 4.0F, 0.5F, -0.5F, 1.5F, -1.5F};
  float k_multi[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  const std::vector<float> original(multi, multi + 8);
  kasalix::ops::rope(multi, k_multi, 2, 1, 4, 3, 10000.0F);
  for (int head = 0; head < 2; ++head) {
    const std::size_t base = static_cast<std::size_t>(head) * 4U;
    CHECK_NEAR(multi[base] * multi[base] + multi[base + 1] * multi[base + 1],
               original[base] * original[base] + original[base + 1] * original[base + 1], 1e-5);
    CHECK_NEAR(multi[base + 2] * multi[base + 2] + multi[base + 3] * multi[base + 3],
               original[base + 2] * original[base + 2] + original[base + 3] * original[base + 3],
               1e-5);
  }
}

KASALIX_TEST_CASE(ops, softmax_properties) {
  float values[3] = {0.0F, 0.0F, 0.0F};
  kasalix::ops::softmax(values, 3);
  CHECK_NEAR(values[0], 1.0F / 3.0F, 1e-7);
  CHECK_NEAR(values[2], 1.0F / 3.0F, 1e-7);

  float skewed[3] = {1.0F, 2.0F, 3.0F};
  kasalix::ops::softmax(skewed, 3);
  CHECK_NEAR(skewed[0] + skewed[1] + skewed[2], 1.0F, 1e-6);
  CHECK(skewed[2] > skewed[1]);
  CHECK(skewed[1] > skewed[0]);

  float extreme[2] = {1000.0F, -1000.0F};
  kasalix::ops::softmax(extreme, 2);
  CHECK_NEAR(extreme[0], 1.0F, 1e-6);
  CHECK_NEAR(extreme[1], 0.0F, 1e-6);

  float invalid[2] = {std::numeric_limits<float>::quiet_NaN(), 0.0F};
  CHECK_THROWS_CODE(kasalix::ops::softmax(invalid, 2), kasalix::ErrorCode::internal_error);
}

KASALIX_TEST_CASE(ops, swiglu_and_add) {
  float gate[2] = {0.0F, 1.0F};
  const float up[2] = {2.0F, 3.0F};
  kasalix::ops::swiglu(gate, up, 2);
  CHECK_NEAR(gate[0], 0.0F, 0.0F);
  CHECK_NEAR(gate[1], 0.73105857863F * 3.0F, 1e-6);

  float accumulator[2] = {1.0F, -1.0F};
  const float addend[2] = {0.5F, 0.25F};
  kasalix::ops::add_inplace(accumulator, addend, 2);
  CHECK_NEAR(accumulator[0], 1.5F, 0.0);
  CHECK_NEAR(accumulator[1], -0.75F, 0.0);
}
