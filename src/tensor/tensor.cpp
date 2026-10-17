#include "tensor/tensor.h"

#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

#include "common/error.h"

namespace kasalix::tensor {
namespace {

std::int64_t checked_product(const std::vector<std::int64_t>& dims, std::string_view tensor_name) {
  std::int64_t product = 1;
  for (const std::int64_t dim : dims) {
    if (dim <= 0) {
      throw Error(ErrorCode::corrupt_model, "tensor '" + std::string(tensor_name) +
                                                "' has a non-positive dimension " +
                                                std::to_string(dim));
    }
    if (product > std::numeric_limits<std::int64_t>::max() / dim) {
      throw Error(ErrorCode::corrupt_model,
                  "tensor '" + std::string(tensor_name) + "' dimension product overflows int64");
    }
    product *= dim;
  }
  return product;
}

std::string shape_text(const std::vector<std::int64_t>& shape) {
  std::ostringstream out;
  out << "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) {
      out << ", ";
    }
    out << shape[i];
  }
  out << "]";
  return out.str();
}

}  // namespace

Tensor::Tensor(std::string name, std::vector<std::int64_t> shape, DType dtype,
               std::vector<std::uint8_t> raw)
    : name_(std::move(name)), shape_(std::move(shape)), dtype_(dtype), defined_(true) {
  if (shape_.empty()) {
    throw Error(ErrorCode::corrupt_model, "tensor '" + name_ + "' has an empty shape");
  }
  elements_ = checked_product(shape_, name_);
  cols_ = shape_.front();
  rows_ = elements_ / cols_;

  validate_element_count(dtype_, elements_, "tensor '" + name_ + "'");
  const std::int64_t expected_bytes = dtype_storage_bytes(dtype_, elements_);
  if (expected_bytes < 0 || static_cast<std::uint64_t>(expected_bytes) != raw.size()) {
    throw Error(ErrorCode::corrupt_model,
                "tensor '" + name_ + "' stores " + std::to_string(raw.size()) +
                    " bytes but its shape/dtype require " + std::to_string(expected_bytes) +
                    " (shape " + shape_text(shape_) + ", dtype " + std::string(dtype_name(dtype_)) +
                    ")");
  }

  if (dtype_ == DType::f32) {
    f32_.resize(static_cast<std::size_t>(elements_));
    if (!raw.empty()) {
      std::memcpy(f32_.data(), raw.data(), raw.size());
    }
  } else {
    raw_ = std::move(raw);
  }
}

const float* Tensor::f32_data() const {
  if (!defined_ || dtype_ != DType::f32) {
    throw Error(ErrorCode::internal_error, "tensor '" + name_ + "' is not an F32 tensor in memory");
  }
  return f32_.data();
}

const std::uint8_t* Tensor::raw_data() const {
  if (!defined_) {
    throw Error(ErrorCode::internal_error, "tensor '" + name_ + "' is not loaded");
  }
  return raw_.data();
}

void Tensor::dequantize_row(std::int64_t row, float* out) const {
  if (!defined_ || out == nullptr) {
    throw Error(ErrorCode::internal_error, "dequantize_row on an undefined tensor");
  }
  if (row < 0 || row >= rows_) {
    throw Error(ErrorCode::internal_error,
                "tensor '" + name_ + "' row " + std::to_string(row) + " is out of range");
  }
  if (dtype_ == DType::f32) {
    std::memcpy(out, f32_.data() + row * cols_, static_cast<std::size_t>(cols_) * sizeof(float));
    return;
  }
  const std::int64_t row_bytes = cols_ / dtype_block_size(dtype_) * dtype_block_bytes(dtype_);
  dequantize(raw_.data() + row * row_bytes, dtype_, cols_, out);
}

Tensor Tensor::converted_to_f32() const {
  if (!defined_) {
    throw Error(ErrorCode::internal_error, "converted_to_f32 on an undefined tensor");
  }
  if (dtype_ == DType::f32) {
    return *this;
  }
  std::vector<float> values(static_cast<std::size_t>(elements_));
  dequantize(raw_.data(), dtype_, elements_, values.data());
  std::vector<std::uint8_t> bytes(values.size() * sizeof(float));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return Tensor(name_, shape_, DType::f32, std::move(bytes));
}

void Tensor::require_shape(std::initializer_list<std::int64_t> expected,
                           std::string_view role) const {
  if (!defined_) {
    throw Error(ErrorCode::model_load_failure,
                "missing tensor '" + std::string(role) + "' for '" + name_ + "'");
  }
  bool matches = shape_.size() == expected.size();
  if (matches) {
    std::size_t index = 0;
    for (const std::int64_t dim : expected) {
      if (shape_[index] != dim) {
        matches = false;
        break;
      }
      ++index;
    }
  }
  if (!matches) {
    throw Error(ErrorCode::model_load_failure, "tensor '" + name_ + "' has shape " +
                                                   shape_text(shape_) + " but " +
                                                   std::string(role) + " requires " +
                                                   shape_text(std::vector<std::int64_t>(expected)));
  }
}

}  // namespace kasalix::tensor
