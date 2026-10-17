#include "tensor/dtype.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <string>

#include "common/error.h"

namespace kasalix::tensor {
namespace {

std::uint16_t read_u16(const std::uint8_t* source) {
  std::uint16_t value = 0;
  std::memcpy(&value, source, sizeof(value));
  return value;
}

}  // namespace

std::string_view dtype_name(DType type) noexcept {
  switch (type) {
    case DType::f32:
      return "F32";
    case DType::f16:
      return "F16";
    case DType::q8_0:
      return "Q8_0";
  }
  return "UNKNOWN";
}

std::string_view ggml_type_name(std::uint32_t type_id) noexcept {
  switch (type_id) {
    case 0:
      return "F32";
    case 1:
      return "F16";
    case 2:
      return "Q4_0";
    case 3:
      return "Q4_1";
    case 6:
      return "Q5_0";
    case 7:
      return "Q5_1";
    case 8:
      return "Q8_0";
    case 9:
      return "Q8_1";
    case 10:
      return "Q2_K";
    case 11:
      return "Q3_K";
    case 12:
      return "Q4_K";
    case 13:
      return "Q5_K";
    case 14:
      return "Q6_K";
    case 15:
      return "Q8_K";
    case 16:
      return "IQ2_XXS";
    case 17:
      return "IQ2_XS";
    case 18:
      return "IQ3_XXS";
    case 19:
      return "IQ1_S";
    case 20:
      return "IQ4_NL";
    case 21:
      return "IQ3_S";
    case 22:
      return "IQ2_S";
    case 23:
      return "IQ4_XS";
    case 24:
      return "I8";
    case 25:
      return "I16";
    case 26:
      return "I32";
    case 27:
      return "I64";
    case 28:
      return "F64";
    case 30:
      return "BF16";
    default:
      return "unknown";
  }
}

bool is_supported_type_id(std::uint32_t type_id) noexcept {
  return type_id == 0 || type_id == 1 || type_id == 8;
}

DType dtype_from_type_id(std::uint32_t type_id) {
  switch (type_id) {
    case 0:
      return DType::f32;
    case 1:
      return DType::f16;
    case 8:
      return DType::q8_0;
    default:
      break;
  }
  if (type_id < 64) {
    throw Error(ErrorCode::unsupported_quantization,
                "tensor type " + std::string(ggml_type_name(type_id)) + " (ggml type " +
                    std::to_string(type_id) +
                    ") is not implemented; 1.0.0 supports F32, F16 and Q8_0");
  }
  throw Error(ErrorCode::unsupported_format,
              "unknown GGML tensor type id " + std::to_string(type_id));
}

std::int64_t dtype_block_size(DType type) noexcept {
  switch (type) {
    case DType::f32:
    case DType::f16:
      return 1;
    case DType::q8_0:
      return 32;
  }
  return 0;
}

std::int64_t dtype_block_bytes(DType type) noexcept {
  switch (type) {
    case DType::f32:
      return 4;
    case DType::f16:
      return 2;
    case DType::q8_0:
      return 34;
  }
  return 0;
}

void validate_element_count(DType type, std::int64_t elements, std::string_view context) {
  const std::int64_t block = dtype_block_size(type);
  if (elements <= 0 || block <= 0 || elements % block != 0) {
    throw Error(ErrorCode::corrupt_model,
                std::string(context) + ": element count " + std::to_string(elements) +
                    " is not a valid multiple of " + std::to_string(block) + " for " +
                    std::string(dtype_name(type)));
  }
}

std::int64_t dtype_storage_bytes(DType type, std::int64_t elements) {
  validate_element_count(type, elements, "tensor");
  return (elements / dtype_block_size(type)) * dtype_block_bytes(type);
}

float f16_to_f32(std::uint16_t value) noexcept {
  const std::uint32_t sign = (value >> 15U) & 1U;
  const std::uint32_t exponent = (value >> 10U) & 0x1FU;
  std::uint32_t mantissa = value & 0x3FFU;

  if (exponent == 0) {
    if (mantissa == 0) {
      return sign != 0 ? -0.0F : 0.0F;
    }
    // Subnormal half: normalise into a float.
    int shift = 0;
    while ((mantissa & 0x400U) == 0) {
      mantissa <<= 1U;
      ++shift;
    }
    mantissa &= 0x3FFU;
    const float magnitude = std::ldexp(1.0F + static_cast<float>(mantissa) / 1024.0F, -14 - shift);
    return sign != 0 ? -magnitude : magnitude;
  }

  if (exponent == 0x1FU) {
    if (mantissa == 0) {
      return sign != 0 ? -std::numeric_limits<float>::infinity()
                       : std::numeric_limits<float>::infinity();
    }
    return std::numeric_limits<float>::quiet_NaN();
  }

  const std::uint32_t float_bits =
      (sign << 31U) | ((exponent + (127U - 15U)) << 23U) | (mantissa << 13U);
  float result = 0.0F;
  std::memcpy(&result, &float_bits, sizeof(result));
  return result;
}

std::uint16_t f32_to_f16(float value) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t sign = (bits >> 16U) & 0x8000U;
  std::int32_t exponent = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
  std::uint32_t mantissa = bits & 0x7FFFFFU;

  if (exponent <= 0) {
    if (exponent < -10) {
      return static_cast<std::uint16_t>(sign);
    }
    mantissa |= 0x800000U;
    const std::uint32_t shift = static_cast<std::uint32_t>(14 - exponent);
    return static_cast<std::uint16_t>(sign | (mantissa >> shift));
  }
  if (exponent >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00U | (mantissa != 0 ? 0x200U : 0U));
  }
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exponent) << 10U) |
                                    (mantissa >> 13U));
}

void dequantize(const std::uint8_t* source, DType type, std::int64_t elements, float* destination) {
  if (source == nullptr || destination == nullptr) {
    throw Error(ErrorCode::internal_error, "dequantize received a null buffer");
  }
  validate_element_count(type, elements, "dequantize");

  switch (type) {
    case DType::f32:
      std::memcpy(destination, source, static_cast<std::size_t>(elements) * sizeof(float));
      return;
    case DType::f16:
      for (std::int64_t i = 0; i < elements; ++i) {
        destination[i] = f16_to_f32(read_u16(source + static_cast<std::size_t>(i) * 2U));
      }
      return;
    case DType::q8_0: {
      const std::int64_t blocks = elements / 32;
      const std::uint8_t* block = source;
      for (std::int64_t b = 0; b < blocks; ++b) {
        const float scale = f16_to_f32(read_u16(block));
        const auto* quants = reinterpret_cast<const std::int8_t*>(block + 2);
        for (std::int64_t i = 0; i < 32; ++i) {
          destination[b * 32 + i] = scale * static_cast<float>(quants[i]);
        }
        block += 34;
      }
      return;
    }
  }
  throw Error(ErrorCode::internal_error, "unreachable dequantize dtype");
}

}  // namespace kasalix::tensor
