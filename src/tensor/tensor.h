#pragma once

#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#include "tensor/dtype.h"

namespace kasalix::tensor {

// An immutable weight tensor in row-major order. GGUF's innermost dimension is
// shape[0] (a row), so `rows()` is the product of all other dimensions. F32 tensors
// are materialised as floats; quantized tensors keep their raw blocks and are
// dequantized inside the kernels.
class Tensor {
 public:
  Tensor() = default;

  // `raw` contains exactly the stored bytes; for F32 the values are copied into a
  // float buffer. Throws Error(corrupt_model) on inconsistent sizes.
  Tensor(std::string name, std::vector<std::int64_t> shape, DType dtype,
         std::vector<std::uint8_t> raw);

  bool defined() const noexcept { return defined_; }
  const std::string& name() const noexcept { return name_; }
  const std::vector<std::int64_t>& shape() const noexcept { return shape_; }
  std::int64_t rank() const noexcept { return static_cast<std::int64_t>(shape_.size()); }
  std::int64_t cols() const noexcept { return cols_; }
  std::int64_t rows() const noexcept { return rows_; }
  std::int64_t elements() const noexcept { return elements_; }
  DType dtype() const noexcept { return dtype_; }

  // Only valid for F32 tensors.
  const float* f32_data() const;
  const std::uint8_t* raw_data() const;

  // Decodes one row (cols() values) into `out`.
  void dequantize_row(std::int64_t row, float* out) const;

  // Returns an equivalent F32 tensor. Used for small normalization weights so the
  // hot path does not decode them on every access.
  Tensor converted_to_f32() const;

  // Throws Error(corrupt_model) when the shape does not match exactly.
  void require_shape(std::initializer_list<std::int64_t> expected, std::string_view role) const;

 private:
  std::string name_;
  std::vector<std::int64_t> shape_;
  std::int64_t cols_ = 0;
  std::int64_t rows_ = 0;
  std::int64_t elements_ = 0;
  DType dtype_ = DType::f32;
  bool defined_ = false;
  std::vector<float> f32_;
  std::vector<std::uint8_t> raw_;
};

}  // namespace kasalix::tensor
