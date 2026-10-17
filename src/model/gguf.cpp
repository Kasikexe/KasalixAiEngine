#include "model/gguf.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>
#include <unordered_set>

#include "common/error.h"
#include "logging/log.h"
#include "tensor/dtype.h"

namespace kasalix::model {
namespace {

constexpr std::uint32_t kGgufMagic = 0x46554747U;  // "GGUF" little-endian
constexpr std::uint64_t kMaxMetadataEntries = 1'000'000;
constexpr std::uint64_t kMaxTensors = 100'000;
constexpr std::uint64_t kMaxStringBytes = 32ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxArrayEntries = 10'000'000;
constexpr std::uint64_t kMaxAlignment = 1ULL << 20;
constexpr int kMaxNestingDepth = 4;
constexpr std::uint32_t kMaxTensorDimensions = 4;

static_assert(std::endian::native == std::endian::little,
              "the GGUF reader assumes a little-endian host");

std::string file_label(const std::filesystem::path& path) {
  return path.filename().string();
}

class Reader {
 public:
  Reader(const std::filesystem::path& path, std::uint64_t size) : size_(size) {
    stream_.open(path, std::ios::binary);
    if (!stream_) {
      throw Error(ErrorCode::io_error,
                  "cannot open model file '" + std::string(file_label(path)) + "'");
    }
  }

  std::uint64_t position() const noexcept { return position_; }
  std::uint64_t remaining() const noexcept { return size_ - position_; }
  std::uint64_t size() const noexcept { return size_; }

  void seek(std::uint64_t offset) {
    if (offset > size_) {
      throw Error(ErrorCode::corrupt_model, "model file is truncated (seek past end)");
    }
    stream_.clear();
    stream_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!stream_) {
      throw Error(ErrorCode::io_error, "cannot seek in model file");
    }
    position_ = offset;
  }

  void read(void* destination, std::uint64_t bytes, std::string_view what) {
    if (bytes > remaining()) {
      throw Error(ErrorCode::corrupt_model, "model file is truncated while reading " +
                                                std::string(what) + " (need " +
                                                std::to_string(bytes) + " bytes, " +
                                                std::to_string(remaining()) + " available)");
    }
    if (bytes > 0) {
      stream_.read(static_cast<char*>(destination), static_cast<std::streamsize>(bytes));
      if (!stream_) {
        throw Error(ErrorCode::io_error,
                    "read error while reading " + std::string(what) + " from the model file");
      }
    }
    position_ += bytes;
  }

  template <typename T>
  T read_scalar(std::string_view what) {
    static_assert(std::is_trivially_copyable_v<T>);
    T value{};
    read(&value, sizeof(T), what);
    return value;
  }

  std::string read_string(std::string_view what) {
    const std::uint64_t length = read_scalar<std::uint64_t>(what);
    if (length > kMaxStringBytes || length > remaining()) {
      throw Error(ErrorCode::corrupt_model, "invalid string length " + std::to_string(length) +
                                                " while reading " + std::string(what));
    }
    std::string value(static_cast<std::size_t>(length), '\0');
    read(value.data(), length, what);
    return value;
  }

 private:
  std::ifstream stream_;
  std::uint64_t size_ = 0;
  std::uint64_t position_ = 0;
};

std::uint64_t minimum_element_bytes(GgufValueType type) {
  switch (type) {
    case GgufValueType::uint8:
    case GgufValueType::int8:
    case GgufValueType::boolean:
      return 1;
    case GgufValueType::uint16:
    case GgufValueType::int16:
      return 2;
    case GgufValueType::uint32:
    case GgufValueType::int32:
    case GgufValueType::float32:
      return 4;
    case GgufValueType::uint64:
    case GgufValueType::int64:
    case GgufValueType::float64:
    case GgufValueType::string:
    case GgufValueType::array:
      return 8;
  }
  return 1;
}

void read_typed_value(Reader& reader, GgufValueType type, int depth, GgufValue& value);

void read_array(Reader& reader, int depth, GgufValue& value) {
  // In GGUF the element type and count are stored once; each element value follows
  // without repeating the scalar type tag. Array-valued elements carry their own
  // header.
  const auto element_type =
      static_cast<GgufValueType>(reader.read_scalar<std::uint32_t>("array element type"));
  const std::uint64_t count = reader.read_scalar<std::uint64_t>("array length");
  if (count > kMaxArrayEntries) {
    throw Error(ErrorCode::corrupt_model, "metadata array length " + std::to_string(count) +
                                              " exceeds the limit of " +
                                              std::to_string(kMaxArrayEntries));
  }
  const std::uint64_t minimum = minimum_element_bytes(element_type);
  if (count > reader.remaining() / (minimum == 0 ? 1 : minimum)) {
    throw Error(ErrorCode::corrupt_model, "metadata array length exceeds the remaining file size");
  }

  value.type = GgufValueType::array;
  value.array_value.clear();
  value.array_value.reserve(static_cast<std::size_t>(count));
  for (std::uint64_t i = 0; i < count; ++i) {
    GgufValue element;
    read_typed_value(reader, element_type, depth + 1, element);
    value.array_value.push_back(std::move(element));
  }
}

GgufValue read_value(Reader& reader, int depth) {
  if (depth > kMaxNestingDepth) {
    throw Error(ErrorCode::corrupt_model, "metadata array nesting is too deep");
  }
  const auto type =
      static_cast<GgufValueType>(reader.read_scalar<std::uint32_t>("metadata value type"));
  GgufValue value;
  read_typed_value(reader, type, depth, value);
  return value;
}

void read_typed_value(Reader& reader, GgufValueType type, int depth, GgufValue& value) {
  if (depth > kMaxNestingDepth) {
    throw Error(ErrorCode::corrupt_model, "metadata array nesting is too deep");
  }
  value = GgufValue{};
  value.type = type;
  switch (value.type) {
    case GgufValueType::uint8:
      value.unsigned_value = reader.read_scalar<std::uint8_t>("uint8 value");
      break;
    case GgufValueType::int8:
      value.signed_value = reader.read_scalar<std::int8_t>("int8 value");
      break;
    case GgufValueType::uint16:
      value.unsigned_value = reader.read_scalar<std::uint16_t>("uint16 value");
      break;
    case GgufValueType::int16:
      value.signed_value = reader.read_scalar<std::int16_t>("int16 value");
      break;
    case GgufValueType::uint32:
      value.unsigned_value = reader.read_scalar<std::uint32_t>("uint32 value");
      break;
    case GgufValueType::int32:
      value.signed_value = reader.read_scalar<std::int32_t>("int32 value");
      break;
    case GgufValueType::float32:
      value.float_value = reader.read_scalar<float>("float32 value");
      break;
    case GgufValueType::boolean:
      value.bool_value = reader.read_scalar<std::uint8_t>("bool value") != 0;
      break;
    case GgufValueType::string:
      value.string_value = reader.read_string("string value");
      break;
    case GgufValueType::array:
      read_array(reader, depth, value);
      break;
    case GgufValueType::uint64:
      value.unsigned_value = reader.read_scalar<std::uint64_t>("uint64 value");
      break;
    case GgufValueType::int64:
      value.signed_value = reader.read_scalar<std::int64_t>("int64 value");
      break;
    case GgufValueType::float64:
      value.float_value = reader.read_scalar<double>("float64 value");
      break;
    default:
      throw Error(
          ErrorCode::corrupt_model,
          "unknown metadata value type " + std::to_string(static_cast<std::uint32_t>(value.type)));
  }
}

std::int64_t checked_tensor_elements(const TensorInfo& tensor) {
  std::int64_t product = 1;
  for (const std::int64_t dimension : tensor.shape) {
    if (dimension <= 0) {
      throw Error(
          ErrorCode::corrupt_model,
          "tensor '" + tensor.name + "' has a non-positive dimension " + std::to_string(dimension));
    }
    if (product > std::numeric_limits<std::int64_t>::max() / dimension) {
      throw Error(ErrorCode::corrupt_model,
                  "tensor '" + tensor.name + "' dimension product overflows int64");
    }
    product *= dimension;
  }
  return product;
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
  const std::uint64_t remainder = value % alignment;
  return remainder == 0 ? value : value + (alignment - remainder);
}

}  // namespace

std::string_view gguf_value_type_name(GgufValueType type) noexcept {
  switch (type) {
    case GgufValueType::uint8:
      return "uint8";
    case GgufValueType::int8:
      return "int8";
    case GgufValueType::uint16:
      return "uint16";
    case GgufValueType::int16:
      return "int16";
    case GgufValueType::uint32:
      return "uint32";
    case GgufValueType::int32:
      return "int32";
    case GgufValueType::float32:
      return "float32";
    case GgufValueType::boolean:
      return "bool";
    case GgufValueType::string:
      return "string";
    case GgufValueType::array:
      return "array";
    case GgufValueType::uint64:
      return "uint64";
    case GgufValueType::int64:
      return "int64";
    case GgufValueType::float64:
      return "float64";
  }
  return "unknown";
}

namespace {

[[noreturn]] void type_mismatch(const GgufValue& value, std::string_view key,
                                std::string_view expected) {
  throw Error(ErrorCode::corrupt_model, "metadata key '" + std::string(key) + "' is " +
                                            std::string(gguf_value_type_name(value.type)) +
                                            " but " + std::string(expected) + " is required");
}

}  // namespace

std::int64_t value_as_int64(const GgufValue& value, std::string_view key) {
  switch (value.type) {
    case GgufValueType::uint8:
    case GgufValueType::uint16:
    case GgufValueType::uint32:
    case GgufValueType::uint64:
      if (value.unsigned_value >
          static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        throw Error(ErrorCode::corrupt_model,
                    "metadata key '" + std::string(key) + "' exceeds the int64 range");
      }
      return static_cast<std::int64_t>(value.unsigned_value);
    case GgufValueType::int8:
    case GgufValueType::int16:
    case GgufValueType::int32:
    case GgufValueType::int64:
      return value.signed_value;
    default:
      type_mismatch(value, key, "an integer");
  }
}

std::uint64_t value_as_uint64(const GgufValue& value, std::string_view key) {
  switch (value.type) {
    case GgufValueType::uint8:
    case GgufValueType::uint16:
    case GgufValueType::uint32:
    case GgufValueType::uint64:
      return value.unsigned_value;
    case GgufValueType::int8:
    case GgufValueType::int16:
    case GgufValueType::int32:
    case GgufValueType::int64:
      if (value.signed_value < 0) {
        throw Error(ErrorCode::corrupt_model,
                    "metadata key '" + std::string(key) + "' is negative");
      }
      return static_cast<std::uint64_t>(value.signed_value);
    default:
      type_mismatch(value, key, "an unsigned integer");
  }
}

double value_as_double(const GgufValue& value, std::string_view key) {
  switch (value.type) {
    case GgufValueType::float32:
    case GgufValueType::float64:
      return value.float_value;
    case GgufValueType::uint8:
    case GgufValueType::uint16:
    case GgufValueType::uint32:
    case GgufValueType::uint64:
      return static_cast<double>(value.unsigned_value);
    case GgufValueType::int8:
    case GgufValueType::int16:
    case GgufValueType::int32:
    case GgufValueType::int64:
      return static_cast<double>(value.signed_value);
    default:
      type_mismatch(value, key, "a number");
  }
}

float value_as_float(const GgufValue& value, std::string_view key) {
  return static_cast<float>(value_as_double(value, key));
}

bool value_as_bool(const GgufValue& value, std::string_view key) {
  switch (value.type) {
    case GgufValueType::boolean:
      return value.bool_value;
    case GgufValueType::uint8:
    case GgufValueType::uint16:
    case GgufValueType::uint32:
    case GgufValueType::uint64:
      return value.unsigned_value != 0;
    case GgufValueType::int8:
    case GgufValueType::int16:
    case GgufValueType::int32:
    case GgufValueType::int64:
      return value.signed_value != 0;
    default:
      type_mismatch(value, key, "a boolean");
  }
}

const std::string& value_as_string(const GgufValue& value, std::string_view key) {
  if (value.type != GgufValueType::string) {
    type_mismatch(value, key, "a string");
  }
  return value.string_value;
}

const std::vector<GgufValue>& value_as_array(const GgufValue& value, std::string_view key) {
  if (value.type != GgufValueType::array) {
    type_mismatch(value, key, "an array");
  }
  return value.array_value;
}

GgufFile GgufFile::open(const std::filesystem::path& path) {
  std::error_code error;
  const std::uint64_t size = std::filesystem::file_size(path, error);
  if (error) {
    throw Error(ErrorCode::io_error,
                "cannot stat model file '" + path.filename().string() + "': " + error.message());
  }
  if (size < 8) {
    throw Error(ErrorCode::corrupt_model,
                "model file '" + path.filename().string() + "' is too small to be a GGUF file");
  }

  Reader reader(path, size);

  GgufFile file;
  file.path_ = path;
  file.file_size_ = size;

  const std::uint32_t magic = reader.read_scalar<std::uint32_t>("magic");
  if (magic != kGgufMagic) {
    throw Error(ErrorCode::unsupported_format,
                "model file '" + path.filename().string() +
                    "' is not a GGUF file (bad magic); this engine supports GGUF only");
  }
  file.version_ = reader.read_scalar<std::uint32_t>("version");
  if (file.version_ != 2 && file.version_ != 3) {
    throw Error(ErrorCode::unsupported_format,
                "GGUF version " + std::to_string(file.version_) +
                    " is not supported; 1.0.0 supports versions 2 and 3");
  }

  const std::uint64_t tensor_count = reader.read_scalar<std::uint64_t>("tensor count");
  const std::uint64_t metadata_count = reader.read_scalar<std::uint64_t>("metadata count");
  if (tensor_count > kMaxTensors) {
    throw Error(ErrorCode::corrupt_model, "tensor count " + std::to_string(tensor_count) +
                                              " exceeds the limit of " +
                                              std::to_string(kMaxTensors));
  }
  if (metadata_count > kMaxMetadataEntries) {
    throw Error(ErrorCode::corrupt_model, "metadata entry count " + std::to_string(metadata_count) +
                                              " exceeds the limit of " +
                                              std::to_string(kMaxMetadataEntries));
  }

  file.metadata_.reserve(static_cast<std::size_t>(metadata_count));
  std::unordered_set<std::string> metadata_keys;
  for (std::uint64_t i = 0; i < metadata_count; ++i) {
    std::string key = reader.read_string("metadata key");
    if (key.empty()) {
      throw Error(ErrorCode::corrupt_model, "metadata key " + std::to_string(i) + " is empty");
    }
    GgufValue value = read_value(reader, 0);
    if (!metadata_keys.insert(key).second) {
      throw Error(ErrorCode::corrupt_model, "duplicate metadata key '" + key + "'");
    }
    file.metadata_.emplace_back(std::move(key), std::move(value));
  }

  file.tensors_.reserve(static_cast<std::size_t>(tensor_count));
  std::unordered_set<std::string> tensor_names;
  for (std::uint64_t i = 0; i < tensor_count; ++i) {
    TensorInfo tensor;
    tensor.name = reader.read_string("tensor name");
    if (tensor.name.empty()) {
      throw Error(ErrorCode::corrupt_model, "tensor " + std::to_string(i) + " has an empty name");
    }
    const std::uint32_t rank = reader.read_scalar<std::uint32_t>("tensor rank");
    if (rank == 0 || rank > kMaxTensorDimensions) {
      throw Error(ErrorCode::corrupt_model,
                  "tensor '" + tensor.name + "' has unsupported rank " + std::to_string(rank));
    }
    tensor.shape.reserve(rank);
    for (std::uint32_t d = 0; d < rank; ++d) {
      const std::uint64_t dimension = reader.read_scalar<std::uint64_t>("tensor dimension");
      if (dimension == 0 ||
          dimension > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        throw Error(ErrorCode::corrupt_model,
                    "tensor '" + tensor.name + "' has an invalid dimension");
      }
      tensor.shape.push_back(static_cast<std::int64_t>(dimension));
    }
    tensor.type_id = reader.read_scalar<std::uint32_t>("tensor type");
    tensor.offset = reader.read_scalar<std::uint64_t>("tensor offset");
    tensor.element_count = checked_tensor_elements(tensor);

    if (!tensor::is_supported_type_id(tensor.type_id)) {
      throw Error(
          ErrorCode::unsupported_quantization,
          "tensor '" + tensor.name + "' uses " +
              std::string(tensor::ggml_type_name(tensor.type_id)) + " (ggml type " +
              std::to_string(tensor.type_id) +
              "), which 1.0.0 does not implement; supported tensor types are F32, F16 and Q8_0");
    }
    const tensor::DType dtype = tensor::dtype_from_type_id(tensor.type_id);
    tensor::validate_element_count(dtype, tensor.element_count, "tensor '" + tensor.name + "'");
    tensor.byte_size = tensor::dtype_storage_bytes(dtype, tensor.element_count);

    if (!tensor_names.insert(tensor.name).second) {
      throw Error(ErrorCode::corrupt_model, "duplicate tensor name '" + tensor.name + "'");
    }
    file.tensors_.push_back(std::move(tensor));
  }

  std::uint64_t alignment = 32;
  if (const GgufValue* value = file.find_metadata("general.alignment"); value != nullptr) {
    alignment = value_as_uint64(*value, "general.alignment");
    if (alignment == 0 || alignment > kMaxAlignment || (alignment & (alignment - 1)) != 0) {
      throw Error(ErrorCode::corrupt_model, "general.alignment must be a power of two up to " +
                                                std::to_string(kMaxAlignment));
    }
  }

  const std::uint64_t unaligned = reader.position();
  if (unaligned > size) {
    throw Error(ErrorCode::corrupt_model, "model file is truncated before the tensor data");
  }
  file.data_offset_ = align_up(unaligned, alignment);
  if (file.data_offset_ > size) {
    throw Error(ErrorCode::corrupt_model, "model file ends before the tensor data section");
  }

  const std::uint64_t data_bytes = size - file.data_offset_;
  for (const TensorInfo& tensor : file.tensors_) {
    const std::uint64_t end = tensor.offset + static_cast<std::uint64_t>(tensor.byte_size);
    if (end < tensor.offset || end > data_bytes) {
      throw Error(ErrorCode::corrupt_model,
                  "tensor '" + tensor.name + "' extends past the end of the file");
    }
  }

  logging::debug("gguf: version=", file.version_, " tensors=", file.tensors_.size(),
                 " metadata=", file.metadata_.size(), " alignment=", alignment,
                 " data_offset=", file.data_offset_);
  return file;
}

const GgufValue* GgufFile::find_metadata(std::string_view key) const {
  for (const auto& [name, value] : metadata_) {
    if (name == key) {
      return &value;
    }
  }
  return nullptr;
}

const TensorInfo* GgufFile::find_tensor(std::string_view name) const {
  for (const TensorInfo& tensor : tensors_) {
    if (tensor.name == name) {
      return &tensor;
    }
  }
  return nullptr;
}

std::vector<std::uint8_t> GgufFile::read_tensor_bytes(const TensorInfo& tensor) const {
  if (tensor.byte_size < 0) {
    throw Error(ErrorCode::corrupt_model, "tensor '" + tensor.name + "' has a negative size");
  }
  const std::uint64_t absolute = data_offset_ + tensor.offset;
  const std::uint64_t bytes = static_cast<std::uint64_t>(tensor.byte_size);
  if (absolute > file_size_ || bytes > file_size_ - absolute) {
    throw Error(ErrorCode::corrupt_model,
                "tensor '" + tensor.name + "' extends past the end of the file");
  }

  Reader reader(path_, file_size_);
  reader.seek(absolute);
  std::vector<std::uint8_t> data(static_cast<std::size_t>(bytes));
  reader.read(data.data(), bytes, "tensor '" + tensor.name + "'");
  return data;
}

}  // namespace kasalix::model
