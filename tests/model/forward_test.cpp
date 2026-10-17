#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "backend/cpu/thread_pool.h"
#include "harness.h"
#include "model/forward.h"

#include "fixture.h"

namespace {

using kasalix::ErrorCode;
using kasalix::test::FixtureModel;

struct ReferenceLogits {
  std::vector<std::int32_t> tokens;
  std::vector<float> logits;
};

ReferenceLogits load_reference() {
  ReferenceLogits reference;
  std::istringstream stream(
      kasalix::test::read_text_file(kasalix::test::fixture_path("tiny-llama/expected-logits.txt")));
  std::string line;
  std::getline(stream, line);
  CHECK(line.rfind("TOKENS ", 0) == 0);
  {
    std::istringstream tokens(line.substr(7));
    std::int32_t token = 0;
    while (tokens >> token) {
      reference.tokens.push_back(token);
    }
  }
  std::getline(stream, line);
  CHECK(line.rfind("LOGITS ", 0) == 0);
  std::size_t expected = 0;
  {
    std::istringstream count(line.substr(7));
    count >> expected;
  }
  float value = 0.0F;
  while (stream >> value) {
    reference.logits.push_back(value);
  }
  CHECK_EQ(reference.logits.size(), expected);
  return reference;
}

}  // namespace

KASALIX_TEST_CASE(forward, matches_numpy_reference) {
  FixtureModel fixture;
  const ReferenceLogits reference = load_reference();
  CHECK_EQ(reference.tokens.size(), static_cast<std::size_t>(6));
  CHECK_EQ(reference.logits.size(), static_cast<std::size_t>(274));

  kasalix::backend::ThreadPool pool(2);
  kasalix::model::ForwardPass forward(fixture.model, pool);
  const float* logits = forward.forward(reference.tokens);
  CHECK(logits != nullptr);

  double maximum_difference = 0.0;
  for (std::size_t i = 0; i < reference.logits.size(); ++i) {
    CHECK(std::isfinite(logits[i]));
    const double difference =
        std::fabs(static_cast<double>(logits[i]) - static_cast<double>(reference.logits[i]));
    maximum_difference = std::max(maximum_difference, difference);
    if (difference > 2e-3) {
      kasalix::test::fail("logit " + std::to_string(i) + " differs from the NumPy reference by " +
                              std::to_string(difference) + " (engine " + std::to_string(logits[i]) +
                              ", reference " + std::to_string(reference.logits[i]) + ")",
                          __FILE__, __LINE__);
    }
  }
  std::cout << "        max |logit - reference| = " << maximum_difference << "\n";
}

KASALIX_TEST_CASE(forward, repeated_calls_are_identical) {
  FixtureModel fixture;
  kasalix::backend::ThreadPool pool(3);
  kasalix::model::ForwardPass forward(fixture.model, pool);
  const std::vector<std::int32_t> tokens = {1, 2, 3, 4, 5};
  const float* first_logits = forward.forward(tokens);
  const std::vector<float> first(first_logits, first_logits + 274);
  const float* logits = forward.forward(tokens);
  for (std::size_t i = 0; i < first.size(); ++i) {
    CHECK_EQ(first[i], logits[i]);
  }
}

KASALIX_TEST_CASE(forward, thread_count_does_not_change_results) {
  FixtureModel fixture;
  const std::vector<std::int32_t> tokens = {9, 8, 7, 6, 5, 4, 3};
  kasalix::backend::ThreadPool single(1);
  kasalix::backend::ThreadPool many(6);
  kasalix::model::ForwardPass forward_single(fixture.model, single);
  kasalix::model::ForwardPass forward_many(fixture.model, many);
  const float* expected_logits = forward_single.forward(tokens);
  const std::vector<float> expected(expected_logits, expected_logits + 274);
  const float* actual = forward_many.forward(tokens);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    CHECK_EQ(expected[i], actual[i]);
  }
}

KASALIX_TEST_CASE(forward, validates_inputs) {
  FixtureModel fixture;
  kasalix::backend::ThreadPool pool(2);
  kasalix::model::ForwardPass forward(fixture.model, pool);
  CHECK_THROWS_CODE(forward.forward({}), ErrorCode::invalid_request);
  CHECK_THROWS_CODE(forward.forward({274}), ErrorCode::invalid_request);
  CHECK_THROWS_CODE(forward.forward({-1}), ErrorCode::invalid_request);
  std::vector<std::int32_t> too_long(129, 0);
  CHECK_THROWS_CODE(forward.forward(too_long), ErrorCode::context_length_exceeded);
}

KASALIX_TEST_CASE(forward, handles_every_vocabulary_row) {
  FixtureModel fixture;
  kasalix::backend::ThreadPool pool(2);
  kasalix::model::ForwardPass forward(fixture.model, pool);
  for (std::int32_t token = 0; token < 274; ++token) {
    const float* logits = forward.forward({token});
    CHECK(std::isfinite(logits[0]));
    CHECK(std::isfinite(logits[273]));
  }
}
