#pragma once

#include <cstdint>
#include <optional>

#include "sampling/greedy.h"

namespace kasalix::sampling {

// Requested sampling settings. Every field has a defined meaning and range; values
// outside the range are rejected with ErrorCode::invalid_request rather than clamped
// silently (top_k above the vocabulary size is the one exception: it is clamped to
// the vocabulary, because it cannot change the result).
struct SamplerConfig {
  // 0.0 selects the exact greedy path (argmax over the raw logits, ties to the lowest
  // token id), which is what 1.0.0 always did. Values > 0 apply softmax(logits / T).
  float temperature = 0.0F;
  // 0 disables top-k. Otherwise keep only the k highest-logit tokens before sampling.
  std::int32_t top_k = 0;
  // 1.0 disables nucleus sampling. Otherwise keep the smallest set of tokens whose
  // cumulative probability reaches top_p (at least one token is always kept).
  float top_p = 1.0F;
  // Reproducible sampling: the generator always reports the seed it actually used.
  // nullopt means "pick one" (from std::random_device) and report it back.
  std::optional<std::int64_t> seed;
};

// Throws Error(invalid_request) with an actionable message when a value is out of range.
void validate(const SamplerConfig& config);

// Selection over one logits vector. Construct once per generation request so the RNG
// stream continues across tokens.
class Sampler {
 public:
  // Validates the configuration and resolves an unspecified seed to a concrete value.
  explicit Sampler(const SamplerConfig& config);

  const SamplerConfig& config() const noexcept { return config_; }
  std::int64_t seed_used() const noexcept { return seed_; }

  // Selects one token. temperature == 0 with top_k/top_p disabled delegates to
  // argmax(), so greedy behaviour is bit-for-bit identical to 1.0.0.
  TokenChoice select(const float* logits, std::int64_t count);

 private:
  std::uint64_t next_random();

  SamplerConfig config_;
  std::int64_t seed_ = 0;
  std::uint64_t state_ = 0;
  std::uint64_t increment_ = 0;
};

}  // namespace kasalix::sampling
