#include "sampling/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "common/error.h"

namespace kasalix::sampling {
namespace {

constexpr float kMaxTemperature = 10.0F;

// PCG32 (XSH RR 64/32), O'Neill 2014. Small, well-tested and seeded explicitly so a
// request that reports a seed can be replayed exactly.
constexpr std::uint64_t kPcgMultiplier = 6364136223846793005ULL;

std::int64_t resolve_seed(const std::optional<std::int64_t>& requested) {
  if (requested.has_value()) {
    return requested.value();
  }
  std::random_device device;
  const std::int64_t high = static_cast<std::int64_t>(device()) << 31;
  const std::int64_t low = static_cast<std::int64_t>(device());
  return (high ^ low) & std::numeric_limits<std::int64_t>::max();
}

}  // namespace

void validate(const SamplerConfig& config) {
  if (!std::isfinite(config.temperature) || config.temperature < 0.0F ||
      config.temperature > kMaxTemperature) {
    throw Error(ErrorCode::invalid_request, "temperature must be between 0 and " +
                                                std::to_string(kMaxTemperature) + ", got " +
                                                std::to_string(config.temperature));
  }
  if (config.top_k < 0) {
    throw Error(ErrorCode::invalid_request,
                "top_k must be 0 (disabled) or positive, got " + std::to_string(config.top_k));
  }
  if (!std::isfinite(config.top_p) || config.top_p <= 0.0F || config.top_p > 1.0F) {
    throw Error(ErrorCode::invalid_request,
                "top_p must be greater than 0 and at most 1, got " + std::to_string(config.top_p));
  }
  if (config.temperature == 0.0F && config.top_p < 1.0F) {
    throw Error(ErrorCode::invalid_request,
                "top_p requires temperature > 0 (temperature 0 is exact greedy decoding, so a "
                "nucleus size would be ignored rather than applied)");
  }
}

Sampler::Sampler(const SamplerConfig& config) : config_(config) {
  validate(config_);
  seed_ = resolve_seed(config_.seed);
  state_ = 0;
  increment_ = (static_cast<std::uint64_t>(seed_) << 1) | 1U;
  next_random();
  state_ += static_cast<std::uint64_t>(seed_);
  next_random();
}

std::uint64_t Sampler::next_random() {
  const std::uint64_t old_state = state_;
  state_ = old_state * kPcgMultiplier + increment_;
  const auto xorshifted = static_cast<std::uint32_t>(((old_state >> 18U) ^ old_state) >> 27U);
  const auto rotation = static_cast<std::uint32_t>(old_state >> 59U);
  return static_cast<std::uint32_t>((xorshifted >> rotation) |
                                    (xorshifted << ((32U - rotation) & 31U)));
}

TokenChoice Sampler::select(const float* logits, std::int64_t count) {
  if (logits == nullptr || count <= 0) {
    throw Error(ErrorCode::invalid_request, "cannot select a token from an empty logit vector");
  }

  const bool greedy_path =
      config_.temperature == 0.0F && config_.top_k == 0 && config_.top_p == 1.0F;
  if (greedy_path) {
    return argmax(logits, count);  // identical to the 1.0.0 behaviour
  }

  for (std::int64_t i = 0; i < count; ++i) {
    if (!std::isfinite(logits[i])) {
      throw Error(ErrorCode::internal_error, "model produced a non-finite logit at token " +
                                                 std::to_string(i) + "; refusing to generate");
    }
  }

  std::vector<std::int32_t> candidates(static_cast<std::size_t>(count));
  std::iota(candidates.begin(), candidates.end(), 0);
  if (config_.top_k > 0 && config_.top_k < count) {
    std::partial_sort(candidates.begin(), candidates.begin() + config_.top_k, candidates.end(),
                      [&](std::int32_t a, std::int32_t b) { return logits[a] > logits[b]; });
    candidates.resize(static_cast<std::size_t>(config_.top_k));
  }

  if (config_.temperature == 0.0F) {
    // Greedy over the top-k reduced set: deterministic, ties resolve to the lowest id.
    std::int32_t best = candidates.front();
    for (const std::int32_t id : candidates) {
      if (logits[id] > logits[best]) {
        best = id;
      }
    }
    return TokenChoice{best, logits[best]};
  }

  const double inverse_temperature = 1.0 / static_cast<double>(config_.temperature);
  std::sort(candidates.begin(), candidates.end(),
            [&](std::int32_t a, std::int32_t b) { return logits[a] > logits[b]; });

  std::vector<double> probabilities(candidates.size());
  const double maximum = static_cast<double>(logits[candidates.front()]);
  double total = 0.0;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    const double scaled =
        (static_cast<double>(logits[candidates[i]]) - maximum) * inverse_temperature;
    const double weight = std::exp(scaled);
    probabilities[i] = weight;
    total += weight;
  }

  if (config_.top_p < 1.0F) {
    const double cutoff = static_cast<double>(config_.top_p);
    double cumulative = 0.0;
    std::size_t kept = 0;
    do {
      cumulative += probabilities[kept] / total;
      ++kept;
    } while (kept < probabilities.size() && cumulative < cutoff);
    candidates.resize(kept);
    probabilities.resize(kept);
    total = std::accumulate(probabilities.begin(), probabilities.end(), 0.0);
  }

  const double draw = (static_cast<double>(next_random()) + 0.5) / 4294967296.0;
  double cumulative = 0.0;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    cumulative += probabilities[i] / total;
    if (draw < cumulative || i + 1 == candidates.size()) {
      return TokenChoice{candidates[i], logits[candidates[i]]};
    }
  }
  return TokenChoice{candidates.back(), logits[candidates.back()]};
}

}  // namespace kasalix::sampling
