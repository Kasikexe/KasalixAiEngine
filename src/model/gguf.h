#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kasalix::model {

enum class GgufValueType : std::uint32_t {
  uint8 = 0,
  int8 = 1,
  uint16 = 2,
  int16 = 3,
  uint32 = 4,
  int32 = 5,
  float32 = 6,
  boolean = 7,
  string = 8,
  array = 9,
  uint64 = 10,
  int64 = 11,
  float64 = 12,
};

std::string_view gguf_value_type_name(GgufValueType type) noexcept;

// A metadata value. Only the field matching `type` is meaningful. Arrays may contain
// nested arrays (bounded by the reader's nesting limit).
struct GgufValue {
  GgufValueType type = GgufValueType::uint32;
  std::uint64_t unsigned_value = 0;
  std::int64_t signed_value = 0;
  double float_value = 0.0;
  bool bool_value = false;
  std::string string_value;
  std::vector<GgufValue> array_value;
};

std::int64_t value_as_int64(const GgufValue& value, std::string_view key);
std::uint64_t value_as_uint64(const GgufValue& value, std::string_view key);
double value_as_double(const GgufValue& value, std::string_view key);
float value_as_float(const GgufValue& value, std::string_view key);
bool value_as_bool(const GgufValue& value, std::string_view key);
const std::string& value_as_string(const GgufValue& value, std::string_view key);
const std::vector<GgufValue>& value_as_array(const GgufValue& value, std::string_view key);

struct TensorInfo {
  std::string name;
  // As stored in the file: shape[0] is the innermost (row) dimension.
  std::vector<std::int64_t> shape;
  std::uint32_t type_id = 0;
  std::uint64_t offset = 0;  // relative to the data section
  std::int64_t element_count = 0;
  std::int64_t byte_size = 0;
};

// Reads and validates the GGUF header, metadata and tensor index of a file. Tensor
// payloads are read separately so the loader can decide what to materialise.
//
// Supported subset (documented in docs/supported-models.md):
//   - GGUF versions 2 and 3, little-endian hosts, 32-byte (or declared) alignment.
//   - Tensor types F32, F16 and Q8_0. Any other type is rejected instead of being
//     misinterpreted.
class GgufFile {
 public:
  static GgufFile open(const std::filesystem::path& path);

  const std::filesystem::path& path() const noexcept { return path_; }
  std::uint32_t version() const noexcept { return version_; }
  std::uint64_t file_size() const noexcept { return file_size_; }
  std::uint64_t data_offset() const noexcept { return data_offset_; }

  const std::vector<std::pair<std::string, GgufValue>>& metadata() const noexcept {
    return metadata_;
  }
  const std::vector<TensorInfo>& tensors() const noexcept { return tensors_; }

  const GgufValue* find_metadata(std::string_view key) const;
  const TensorInfo* find_tensor(std::string_view name) const;

  std::vector<std::uint8_t> read_tensor_bytes(const TensorInfo& tensor) const;

 private:
  std::filesystem::path path_;
  std::uint64_t file_size_ = 0;
  std::uint64_t data_offset_ = 0;
  std::uint32_t version_ = 0;
  std::vector<std::pair<std::string, GgufValue>> metadata_;
  std::vector<TensorInfo> tensors_;
};

}  // namespace kasalix::model
