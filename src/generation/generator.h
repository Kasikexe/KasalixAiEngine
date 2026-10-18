#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "metrics/metrics.h"
#include "model/forward.h"
#include "model/model.h"
#include "sampling/sampler.h"
#include "tokenizer/tokenizer.h"

namespace kasalix::generation {

enum class FinishReason {
  end_of_sequence,
  max_tokens,
  cancelled,
};

std::string_view finish_reason_name(FinishReason reason) noexcept;

struct GenerationOptions {
  std::int32_t max_new_tokens = 64;
  // Defaults to the tokenizer's EOS token when empty.
  std::vector<std::int32_t> stop_token_ids;
  // temperature 0 (the default) is exact greedy decoding and reproduces 1.0.0 output.
  sampling::SamplerConfig sampling;
};

struct GenerationResult {
  std::vector<std::int32_t> token_ids;  // emitted tokens, stop token excluded
  std::string text;
  FinishReason finish_reason = FinishReason::max_tokens;
  std::int32_t stop_token = -1;
  // The concrete seed the sampler used when temperature > 0, so a response can be
  // replayed exactly; -1 when decoding was greedy and no seed was consumed.
  std::int64_t seed_used = -1;
  metrics::GenerationMetrics metrics;
};

// Called once per accepted token with its ID and the newly decoded UTF-8 text. The
// delta may be empty while a multi-byte sequence is completed.
using TokenCallback = std::function<void(std::int32_t, std::string_view)>;
using CancelCheck = std::function<bool()>;

class Generator {
 public:
  Generator(const model::Model& model, const tokenizer::Tokenizer& tokenizer,
            model::ForwardPass& forward);

  // Stops on EOS, on another configured stop token or when max_new_tokens is reached.
  // Cancellation is checked between forward passes, so a request in a very long forward
  // pass stops after that pass. Sampling settings are validated before any work runs.
  GenerationResult generate(const std::vector<std::int32_t>& prompt,
                            const GenerationOptions& options, const TokenCallback& on_token = {},
                            const CancelCheck& is_cancelled = {});

 private:
  const model::Model& model_;
  const tokenizer::Tokenizer& tokenizer_;
  model::ForwardPass& forward_;
};

}  // namespace kasalix::generation
