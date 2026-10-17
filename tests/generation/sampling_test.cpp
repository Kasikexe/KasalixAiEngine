#include <cmath>
#include <limits>
#include <vector>

#include "harness.h"
#include "sampling/greedy.h"

KASALIX_TEST_CASE(sampling, selects_largest_logit) {
  const float logits[4] = {-1.0F, 0.5F, 2.0F, 1.5F};
  const kasalix::sampling::TokenChoice choice = kasalix::sampling::argmax(logits, 4);
  CHECK_EQ(choice.token, 2);
  CHECK_EQ(choice.logit, 2.0F);
}

KASALIX_TEST_CASE(sampling, ties_resolve_to_lowest_id) {
  const float logits[3] = {1.0F, 1.0F, 1.0F};
  const kasalix::sampling::TokenChoice choice = kasalix::sampling::argmax(logits, 3);
  CHECK_EQ(choice.token, 0);
}

KASALIX_TEST_CASE(sampling, rejects_non_finite_logits) {
  const float nan_logits[2] = {std::numeric_limits<float>::quiet_NaN(), 1.0F};
  CHECK_THROWS_CODE(kasalix::sampling::argmax(nan_logits, 2), kasalix::ErrorCode::internal_error);

  const float inf_logits[2] = {1.0F, std::numeric_limits<float>::infinity()};
  CHECK_THROWS_CODE(kasalix::sampling::argmax(inf_logits, 2), kasalix::ErrorCode::internal_error);

  const float empty[1] = {0.0F};
  CHECK_THROWS_CODE(kasalix::sampling::argmax(empty, 0), kasalix::ErrorCode::invalid_request);
}
