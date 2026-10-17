#pragma once

#include <cstdint>
#include <string_view>

namespace kasalix::tensor {

// Numeric values match the GGML/GGUF type identifiers. Only the listed types are
// implemented; recognising a type identifier is not the same as decoding it.
enum class DType : std::uint32_t {
  f32 = 0,
  f16 = 1,
  q8_0 = 8,
};

std::string_view dtype_name(DType type) noexcept;

// Name of any GGML type id, including ones this engine does not implement.
std::string_view ggml_type_name(std::uint32_t type_id) noexcept;

bool is_supported_type_id(std::uint32_t type_id) noexcept;

// Throws Error(unsupported_quantization) for well-known but unimplemented types and
// Error(unsupported_format) for unknown identifiers.
DType dtype_from_type_id(std::uint32_t type_id);

// Elements per quantization block (1 for uncompressed types).
std::int64_t dtype_block_size(DType type) noexcept;

// Stored bytes per block.
std::int64_t dtype_block_bytes(DType type) noexcept;

// Number of elements that must be representable; throws corrupt_model when a row
// cannot be split into whole blocks.
void validate_element_count(DType type, std::int64_t elements, std::string_view context);

// Bytes occupied by `elements` values in the given dtype.
std::int64_t dtype_storage_bytes(DType type, std::int64_t elements);

float f16_to_f32(std::uint16_t value) noexcept;
std::uint16_t f32_to_f16(float value) noexcept;

// Decodes `elements` values from `source` into float32. `elements` must satisfy
// validate_element_count().
void dequantize(const std::uint8_t* source, DType type, std::int64_t elements, float* destination);

}  // namespace kasalix::tensor
