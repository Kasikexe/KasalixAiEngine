#include <cmath>
#include <limits>
#include <vector>

#include "harness.h"
#include "sampling/greedy.h"
#include "sampling/sampler.h"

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

namespace {

const float kLogits[6] = {-0.5F, 0.25F, 1.75F, 0.0F, 1.5F, -2.0F};

std::vector<std::int32_t> draw_sequence(float temperature, std::int32_t top_k, float top_p,
                                        std::int64_t seed, std::int32_t draws) {
  kasalix::sampling::SamplerConfig config;
  config.temperature = temperature;
  config.top_k = top_k;
  config.top_p = top_p;
  config.seed = seed;
  kasalix::sampling::Sampler sampler(config);
  std::vector<std::int32_t> tokens;
  for (std::int32_t i = 0; i < draws; ++i) {
    tokens.push_back(sampler.select(kLogits, 6).token);
  }
  return tokens;
}

}  // namespace

KASALIX_TEST_CASE(sampler, greedy_defaults_match_argmax_bit_for_bit) {
  kasalix::sampling::SamplerConfig config;  // temperature 0, top_k 0, top_p 1
  kasalix::sampling::Sampler sampler(config);
  const kasalix::sampling::TokenChoice expected = kasalix::sampling::argmax(kLogits, 6);
  for (int i = 0; i < 16; ++i) {
    const kasalix::sampling::TokenChoice choice = sampler.select(kLogits, 6);
    CHECK_EQ(choice.token, expected.token);
    CHECK_EQ(choice.logit, expected.logit);
  }
  CHECK(sampler.seed_used() >= 0);  // an unspecified seed is resolved to a real value
}

KASALIX_TEST_CASE(sampler, same_seed_reproduces_the_same_sequence) {
  const std::vector<std::int32_t> first = draw_sequence(0.8F, 0, 1.0F, 1234, 32);
  const std::vector<std::int32_t> second = draw_sequence(0.8F, 0, 1.0F, 1234, 32);
  CHECK_EQ(first, second);

  const std::vector<std::int32_t> other = draw_sequence(0.8F, 0, 1.0F, 1235, 32);
  CHECK(first != other);
}

KASALIX_TEST_CASE(sampler, top_k_one_always_selects_the_argmax) {
  const std::vector<std::int32_t> tokens = draw_sequence(0.7F, 1, 1.0F, 99, 16);
  for (const std::int32_t token : tokens) {
    CHECK_EQ(token, 2);
  }
}

KASALIX_TEST_CASE(sampler, tiny_top_p_keeps_only_the_dominant_token) {
  const std::vector<std::int32_t> tokens = draw_sequence(1.0F, 0, 0.01F, 5, 16);
  for (const std::int32_t token : tokens) {
    CHECK_EQ(token, 2);
  }
}

KASALIX_TEST_CASE(sampler, flat_logits_are_spread_across_tokens) {
  float flat[16];
  for (int i = 0; i < 16; ++i) {
    flat[i] = 0.0F;
  }
  kasalix::sampling::SamplerConfig config;
  config.temperature = 1.0F;
  config.seed = 7;
  kasalix::sampling::Sampler sampler(config);
  std::vector<int> counts(16, 0);
  for (int i = 0; i < 4096; ++i) {
    ++counts[static_cast<std::size_t>(sampler.select(flat, 16).token)];
  }
  for (const int count : counts) {
    CHECK(count > 150);
    CHECK(count < 400);
  }
}

KASALIX_TEST_CASE(sampler, rejects_out_of_range_settings) {
  kasalix::sampling::SamplerConfig config;
  config.temperature = -0.5F;
  CHECK_THROWS_CODE(kasalix::sampling::validate(config), kasalix::ErrorCode::invalid_request);

  config.temperature = 11.0F;
  CHECK_THROWS_CODE(kasalix::sampling::validate(config), kasalix::ErrorCode::invalid_request);

  config.temperature = std::numeric_limits<float>::quiet_NaN();
  CHECK_THROWS_CODE(kasalix::sampling::validate(config), kasalix::ErrorCode::invalid_request);

  config.temperature = 1.0F;
  config.top_k = -1;
  CHECK_THROWS_CODE(kasalix::sampling::validate(config), kasalix::ErrorCode::invalid_request);

  config.top_k = 0;
  config.top_p = 0.0F;
  CHECK_THROWS_CODE(kasalix::sampling::validate(config), kasalix::ErrorCode::invalid_request);

  config.top_p = 1.5F;
  CHECK_THROWS_CODE(kasalix::sampling::validate(config), kasalix::ErrorCode::invalid_request);

  // top_p with temperature 0 would be silently ignored, so it is refused instead.
  config.temperature = 0.0F;
  config.top_p = 0.9F;
  CHECK_THROWS_CODE(kasalix::sampling::validate(config), kasalix::ErrorCode::invalid_request);
}

KASALIX_TEST_CASE(sampler, rejects_non_finite_logits_when_sampling) {
  kasalix::sampling::SamplerConfig config;
  config.temperature = 0.7F;
  kasalix::sampling::Sampler sampler(config);
  const float nan_logits[3] = {0.0F, std::numeric_limits<float>::quiet_NaN(), 1.0F};
  CHECK_THROWS_CODE(sampler.select(nan_logits, 3), kasalix::ErrorCode::internal_error);
}
