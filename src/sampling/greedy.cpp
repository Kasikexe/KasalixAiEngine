#include "sampling/greedy.h"

#include <cmath>
#include <string>

#include "common/error.h"

namespace kasalix::sampling {

TokenChoice argmax(const float* logits, std::int64_t count) {
  if (logits == nullptr || count <= 0) {
    throw Error(ErrorCode::invalid_request, "cannot select a token from an empty logit vector");
  }
  TokenChoice best{0, logits[0]};
  if (!std::isfinite(best.logit)) {
    throw Error(ErrorCode::internal_error,
                "model produced a non-finite logit at token 0; refusing to generate");
  }
  for (std::int64_t i = 1; i < count; ++i) {
    const float value = logits[i];
    if (!std::isfinite(value)) {
      throw Error(ErrorCode::internal_error, "model produced a non-finite logit at token " +
                                                 std::to_string(i) + "; refusing to generate");
    }
    if (value > best.logit) {
      best.token = static_cast<std::int32_t>(i);
      best.logit = value;
    }
  }
  return best;
}

}  // namespace kasalix::sampling
