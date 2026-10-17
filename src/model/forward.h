#pragma once

#include <cstdint>
#include <vector>

#include "backend/cpu/thread_pool.h"
#include "model/model.h"

namespace kasalix::model {

// Runs the Llama forward pass for a full token sequence and returns the logits for
// the last position. 1.0.0 has no KV cache: each call recomputes the whole sequence
// (Version 5.0.0 addresses this). Activation buffers are reused across calls.
class ForwardPass {
 public:
  ForwardPass(const Model& model, backend::ThreadPool& pool);

  const float* forward(const std::vector<std::int32_t>& tokens);

  std::int64_t vocab_size() const noexcept { return model_.config().vocabulary_size; }
  std::int64_t context_length() const noexcept { return model_.config().context_length; }

 private:
  void ensure_capacity(std::int64_t sequence);

  const Model& model_;
  backend::ThreadPool& pool_;
  std::int64_t capacity_ = 0;
  std::vector<float> state_;
  std::vector<float> normalized_;
  std::vector<float> query_;
  std::vector<float> attention_;
  std::vector<float> gate_;
  std::vector<float> up_;
  std::vector<float> key_;
  std::vector<float> value_;
  std::vector<float> logits_;
};

}  // namespace kasalix::model
