#pragma once

#include <cstdint>
#include <string>

#include "model/gguf.h"

namespace kasalix::model {

// Validated hyperparameters for the one supported architecture family. Values come
// from GGUF metadata and are cross-checked against tensor shapes when weights are
// bound. Unknown architecture-specific metadata is ignored, never reinterpreted.
struct ModelConfig {
  std::string architecture;
  std::string model_name;
  std::int64_t context_length = 0;
  std::int64_t hidden_size = 0;
  std::int64_t layer_count = 0;
  std::int64_t head_count = 0;
  std::int64_t head_count_kv = 0;
  std::int64_t feed_forward_size = 0;
  std::int64_t vocabulary_size = 0;
  std::int64_t head_dimension = 0;
  float rms_norm_epsilon = 0.0F;
  float rope_theta = 0.0F;
  bool add_bos_token = false;

  std::int64_t query_dimension() const noexcept { return head_count * head_dimension; }
  std::int64_t kv_dimension() const noexcept { return head_count_kv * head_dimension; }

  // Throws unsupported_architecture / unsupported_format for unsupported variants
  // and corrupt_model for missing or inconsistent metadata.
  static ModelConfig from_gguf(const GgufFile& file);
};

}  // namespace kasalix::model
