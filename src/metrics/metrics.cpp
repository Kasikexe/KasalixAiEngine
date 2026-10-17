#include "metrics/metrics.h"

namespace kasalix::metrics {

void GenerationMetrics::finalize() {
  prompt_tokens_per_second = prompt_processing_ms > 0.0 ? static_cast<double>(prompt_tokens) /
                                                              (prompt_processing_ms / 1000.0)
                                                        : 0.0;
  generation_tokens_per_second =
      (generation_ms > 0.0 && generated_tokens > 1)
          ? static_cast<double>(generated_tokens - 1) / (generation_ms / 1000.0)
          : 0.0;
}

}  // namespace kasalix::metrics
