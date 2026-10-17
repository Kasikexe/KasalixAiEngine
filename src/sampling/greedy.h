#pragma once

#include <cstdint>

namespace kasalix::sampling {

struct TokenChoice {
  std::int32_t token = 0;
  float logit = 0.0F;
};

// Deterministic greedy selection. Ties are resolved to the lowest token id.
// Throws Error(internal_error) when logits contain a non-finite value, and
// Error(invalid_request) for an empty vector.
TokenChoice argmax(const float* logits, std::int64_t count);

}  // namespace kasalix::sampling
