#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "model/config.h"
#include "model/gguf.h"
#include "tensor/tensor.h"

namespace kasalix::model {

struct LayerWeights {
  tensor::Tensor attn_norm;
  tensor::Tensor attn_q;
  tensor::Tensor attn_k;
  tensor::Tensor attn_v;
  tensor::Tensor attn_output;
  tensor::Tensor ffn_norm;
  tensor::Tensor ffn_gate;
  tensor::Tensor ffn_up;
  tensor::Tensor ffn_down;
};

// Model weights bound to a validated configuration. Every tensor shape is checked
// against the configuration at load time; unsupported tensor types are rejected by
// the GGUF reader before any payload is read.
class Model {
 public:
  static Model load(const GgufFile& file, const ModelConfig& config);

  const ModelConfig& config() const noexcept { return config_; }
  const tensor::Tensor& token_embedding() const noexcept { return token_embedding_; }
  const LayerWeights& layer(std::int64_t index) const;
  const tensor::Tensor& output_norm() const noexcept { return output_norm_; }
  const tensor::Tensor& output_weight() const noexcept { return output_weight_; }
  bool has_tied_output() const noexcept { return tied_output_; }

  std::int64_t weight_bytes() const noexcept { return weight_bytes_; }
  // Sorted, de-duplicated list such as "F32+Q8_0" describing materialised weights.
  std::string quantization_summary() const;

 private:
  ModelConfig config_;
  tensor::Tensor token_embedding_;
  std::vector<LayerWeights> layers_;
  tensor::Tensor output_norm_;
  tensor::Tensor output_weight_;
  bool tied_output_ = false;
  std::int64_t weight_bytes_ = 0;
};

}  // namespace kasalix::model
