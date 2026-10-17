#include <cstdint>
#include <cstring>
#include <vector>

#include "harness.h"
#include "tensor/tensor.h"

namespace {

using kasalix::tensor::DType;
using kasalix::tensor::Tensor;

std::vector<std::uint8_t> f32_bytes(std::initializer_list<float> values) {
  std::vector<std::uint8_t> bytes(values.size() * sizeof(float));
  std::size_t offset = 0;
  for (const float value : values) {
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
    offset += sizeof(float);
  }
  return bytes;
}

}  // namespace

KASALIX_TEST_CASE(tensor, f32_shape_and_rows) {
  Tensor tensor("w", {3, 2}, DType::f32, f32_bytes({1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}));
  CHECK_EQ(tensor.rows(), 2);
  CHECK_EQ(tensor.cols(), 3);
  CHECK_EQ(tensor.elements(), 6);
  CHECK_EQ(tensor.f32_data()[4], 5.0F);

  std::vector<float> row(3, 0.0F);
  tensor.dequantize_row(1, row.data());
  CHECK_EQ(row[0], 4.0F);
  CHECK_EQ(row[2], 6.0F);
}

KASALIX_TEST_CASE(tensor, rejects_inconsistent_byte_size) {
  CHECK_THROWS_CODE((Tensor("w", {3, 2}, DType::f32, std::vector<std::uint8_t>(4))),
                    kasalix::ErrorCode::corrupt_model);
}

KASALIX_TEST_CASE(tensor, rejects_invalid_dimensions) {
  CHECK_THROWS_CODE(Tensor("w", {0}, DType::f32, {}), kasalix::ErrorCode::corrupt_model);
  CHECK_THROWS_CODE(Tensor("w", {-4}, DType::f32, {}), kasalix::ErrorCode::corrupt_model);
  CHECK_THROWS_CODE((Tensor("w", {1LL << 40, 1LL << 40, 4, 4}, DType::f32, {})),
                    kasalix::ErrorCode::corrupt_model);
}

KASALIX_TEST_CASE(tensor, require_shape_reports_mismatch) {
  Tensor tensor("w", {4}, DType::f32, f32_bytes({1.0F, 2.0F, 3.0F, 4.0F}));
  tensor.require_shape({4}, "weight");
  CHECK_THROWS_CODE(tensor.require_shape({2, 2}, "weight"), kasalix::ErrorCode::model_load_failure);
}

KASALIX_TEST_CASE(tensor, row_range_is_checked) {
  Tensor tensor("w", {2}, DType::f32, f32_bytes({1.0F, 2.0F}));
  float output[2] = {0.0F, 0.0F};
  CHECK_THROWS_CODE(tensor.dequantize_row(1, output), kasalix::ErrorCode::internal_error);
}

KASALIX_TEST_CASE(tensor, converts_quantized_tensor_to_f32) {
  const std::uint16_t scale = kasalix::tensor::f32_to_f16(0.5F);
  std::vector<std::uint8_t> raw(34, 0);
  std::memcpy(raw.data(), &scale, sizeof(scale));
  for (int i = 0; i < 32; ++i) {
    raw[2 + i] = static_cast<std::uint8_t>(i + 1);
  }
  const Tensor quantized("q", {32}, DType::q8_0, raw);
  const Tensor converted = quantized.converted_to_f32();
  CHECK(converted.dtype() == DType::f32);
  CHECK_NEAR(converted.f32_data()[0], 0.5F, 1e-6);
  CHECK_NEAR(converted.f32_data()[31], 16.0F, 1e-6);
}
