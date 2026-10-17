#pragma once

#include <cstdint>

namespace kasalix::metrics {

// Timings are kept separate on purpose: prompt-processing speed must never be
// conflated with generation speed.
struct GenerationMetrics {
  std::int64_t prompt_tokens = 0;
  std::int64_t generated_tokens = 0;

  double model_load_ms = 0.0;
  double time_to_first_token_ms = 0.0;
  double prompt_processing_ms = 0.0;
  double generation_ms = 0.0;
  double total_ms = 0.0;

  double prompt_tokens_per_second = 0.0;
  double generation_tokens_per_second = 0.0;

  // Derives rates from the timing fields. Tokens/s for generation counts tokens
  // produced after the first one, matching the TTFT definition.
  void finalize();
};

}  // namespace kasalix::metrics
