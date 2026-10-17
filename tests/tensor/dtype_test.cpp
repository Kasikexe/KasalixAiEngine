#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "harness.h"
#include "tensor/dtype.h"

namespace {

using kasalix::tensor::DType;
using kasalix::tensor::f16_to_f32;
using kasalix::tensor::f32_to_f16;

std::uint16_t read_half(const std::uint8_t* data) {
  std::uint16_t value = 0;
  std::memcpy(&value, data, sizeof(value));
  return value;
}

}  // namespace

KASALIX_TEST_CASE(dtype, f16_conversion) {
  CHECK_NEAR(f16_to_f32(0x3C00), 1.0F, 0.0);
  CHECK_NEAR(f16_to_f32(0xBC00), -1.0F, 0.0);
  CHECK_NEAR(f16_to_f32(0xC000), -2.0F, 0.0);
  CHECK_NEAR(f16_to_f32(0x8000), -0.0F, 0.0);
  CHECK_EQ(f16_to_f32(0x7C00), std::numeric_limits<float>::infinity());
  CHECK_EQ(f16_to_f32(0xFC00), -std::numeric_limits<float>::infinity());
  CHECK(std::isnan(f16_to_f32(0x7E00)));
  // Smallest positive subnormal half = 2^-24.
  CHECK_NEAR(f16_to_f32(0x0001), 5.9604645e-8F, 1e-14);
}

KASALIX_TEST_CASE(dtype, f16_round_trip) {
  CHECK_EQ(f32_to_f16(1.0F), static_cast<std::uint16_t>(0x3C00));
  CHECK_EQ(f32_to_f16(0.5F), static_cast<std::uint16_t>(0x3800));
  CHECK_EQ(f32_to_f16(-2.0F), static_cast<std::uint16_t>(0xC000));
  CHECK_EQ(f32_to_f16(65504.0F), static_cast<std::uint16_t>(0x7BFF));
  CHECK_EQ(f32_to_f16(std::numeric_limits<float>::infinity()), static_cast<std::uint16_t>(0x7C00));
  for (const float value : {0.0F, 0.25F, -0.75F, 3.5F, -1024.0F}) {
    CHECK_NEAR(f16_to_f32(f32_to_f16(value)), value, std::fabs(value) * 1e-3F + 1e-6F);
  }
}

KASALIX_TEST_CASE(dtype, q8_0_dequantizes_known_block) {
  std::vector<std::uint8_t> block(34);
  const std::uint16_t scale = f32_to_f16(2.0F);
  std::memcpy(block.data(), &scale, sizeof(scale));
  for (int i = 0; i < 32; ++i) {
    block[2 + i] = static_cast<std::uint8_t>(i);
  }
  std::vector<float> output(32, -1.0F);
  kasalix::tensor::dequantize(block.data(), DType::q8_0, 32, output.data());
  for (int i = 0; i < 32; ++i) {
    CHECK_NEAR(output[static_cast<std::size_t>(i)], 2.0F * static_cast<float>(i), 1e-6);
  }
  CHECK_NEAR(read_half(block.data()), scale, 0.0);
}

KASALIX_TEST_CASE(dtype, rejects_unsupported_types) {
  CHECK_THROWS_CODE(kasalix::tensor::dtype_from_type_id(12),
                    kasalix::ErrorCode::unsupported_quantization);
  CHECK_THROWS_CODE(kasalix::tensor::dtype_from_type_id(99),
                    kasalix::ErrorCode::unsupported_format);
  CHECK_THROWS_CODE(kasalix::tensor::validate_element_count(DType::q8_0, 33, "test"),
                    kasalix::ErrorCode::corrupt_model);
  CHECK_THROWS_CODE(kasalix::tensor::validate_element_count(DType::f32, 0, "test"),
                    kasalix::ErrorCode::corrupt_model);
}

KASALIX_TEST_CASE(dtype, names_and_sizes) {
  CHECK_EQ(std::string(kasalix::tensor::dtype_name(DType::q8_0)), std::string("Q8_0"));
  CHECK_EQ(kasalix::tensor::dtype_block_size(DType::q8_0), 32);
  CHECK_EQ(kasalix::tensor::dtype_block_bytes(DType::q8_0), 34);
  CHECK_EQ(kasalix::tensor::dtype_storage_bytes(DType::f16, 64), 128);
  CHECK_EQ(kasalix::tensor::dtype_storage_bytes(DType::q8_0, 64), 68);
}
