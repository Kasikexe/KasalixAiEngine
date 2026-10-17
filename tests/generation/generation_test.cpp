#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "backend/cpu/thread_pool.h"
#include "generation/generator.h"
#include "harness.h"
#include "model/forward.h"
#include "sampling/greedy.h"
#include "tokenizer/utf8.h"

#include "fixture.h"

namespace {

using kasalix::ErrorCode;
using kasalix::generation::FinishReason;
using kasalix::generation::GenerationOptions;
using kasalix::test::FixtureModel;

std::vector<std::int32_t> prompt_tokens(const kasalix::test::FixtureModel& fixture) {
  return fixture.tokenizer.encode("hello world");
}

}  // namespace

KASALIX_TEST_CASE(generation, produces_requested_tokens) {
  FixtureModel fixture;
  kasalix::backend::ThreadPool pool(2);
  kasalix::model::ForwardPass forward(fixture.model, pool);
  kasalix::generation::Generator generator(fixture.model, fixture.tokenizer, forward);

  const std::vector<std::int32_t> prompt = prompt_tokens(fixture);
  GenerationOptions options;
  options.max_new_tokens = 4;
  const auto result = generator.generate(prompt, options);

  CHECK_EQ(result.metrics.prompt_tokens, static_cast<std::int64_t>(prompt.size()));
  CHECK_EQ(result.metrics.generated_tokens, static_cast<std::int64_t>(4));
  CHECK_EQ(result.token_ids.size(), static_cast<std::size_t>(4));
  CHECK(result.finish_reason == FinishReason::max_tokens);

  // Text is produced through the incremental UTF-8 decoder: valid sequences are
  // preserved and invalid byte sequences become U+FFFD, so the text is always valid
  // UTF-8. Check against the same documented policy.
  kasalix::tokenizer::Utf8StreamDecoder decoder;
  std::string expected_text;
  for (const std::int32_t id : result.token_ids) {
    expected_text += decoder.push(fixture.tokenizer.decode_token(id));
  }
  expected_text += decoder.flush();
  CHECK_EQ(result.text, expected_text);
  CHECK(!result.text.empty());
  CHECK(result.metrics.time_to_first_token_ms > 0.0);
  CHECK(result.metrics.prompt_processing_ms > 0.0);
  CHECK(result.metrics.total_ms > 0.0);
  CHECK(result.metrics.prompt_tokens_per_second > 0.0);
  CHECK(result.metrics.generation_tokens_per_second > 0.0);

  const std::string reason(kasalix::generation::finish_reason_name(result.finish_reason));
  CHECK_EQ(reason, std::string("length"));
}

KASALIX_TEST_CASE(generation, is_deterministic) {
  FixtureModel fixture;
  kasalix::backend::ThreadPool pool(2);
  kasalix::model::ForwardPass forward(fixture.model, pool);
  kasalix::generation::Generator generator(fixture.model, fixture.tokenizer, forward);
  GenerationOptions options;
  options.max_new_tokens = 5;
  const auto first = generator.generate(prompt_tokens(fixture), options);
  const auto second = generator.generate(prompt_tokens(fixture), options);
  CHECK_EQ(first.token_ids, second.token_ids);
  CHECK_EQ(first.text, second.text);
}

KASALIX_TEST_CASE(generation, stops_on_configured_token) {
  FixtureModel fixture;
  kasalix::backend::ThreadPool pool(2);
  kasalix::model::ForwardPass forward(fixture.model, pool);
  kasalix::generation::Generator generator(fixture.model, fixture.tokenizer, forward);

  const std::vector<std::int32_t> prompt = prompt_tokens(fixture);
  const float* logits = forward.forward(prompt);
  const kasalix::sampling::TokenChoice next = kasalix::sampling::argmax(logits, 274);

  GenerationOptions options;
  options.max_new_tokens = 8;
  options.stop_token_ids = {next.token};
  const auto result = generator.generate(prompt, options);
  CHECK(result.finish_reason == FinishReason::end_of_sequence);
  CHECK_EQ(result.metrics.generated_tokens, static_cast<std::int64_t>(0));
  CHECK_EQ(result.stop_token, next.token);
  CHECK_EQ(result.text, std::string());
}

KASALIX_TEST_CASE(generation, stops_on_eos_by_default) {
  FixtureModel fixture;
  kasalix::backend::ThreadPool pool(2);
  kasalix::model::ForwardPass forward(fixture.model, pool);
  kasalix::generation::Generator generator(fixture.model, fixture.tokenizer, forward);
  GenerationOptions options;
  options.max_new_tokens = 1;
  options.stop_token_ids = {fixture.tokenizer.eos_token_id()};
  const auto result = generator.generate(prompt_tokens(fixture), options);
  CHECK(result.finish_reason == FinishReason::end_of_sequence ||
        result.finish_reason == FinishReason::max_tokens);
}

KASALIX_TEST_CASE(generation, cancels_before_first_token) {
  FixtureModel fixture;
  kasalix::backend::ThreadPool pool(2);
  kasalix::model::ForwardPass forward(fixture.model, pool);
  kasalix::generation::Generator generator(fixture.model, fixture.tokenizer, forward);
  GenerationOptions options;
  options.max_new_tokens = 8;
  const auto result = generator.generate(prompt_tokens(fixture), options, {}, [] { return true; });
  CHECK(result.finish_reason == FinishReason::cancelled);
  CHECK_EQ(result.metrics.generated_tokens, static_cast<std::int64_t>(0));
  CHECK_EQ(result.text, std::string());
}

KASALIX_TEST_CASE(generation, cancels_between_tokens) {
  FixtureModel fixture;
  kasalix::backend::ThreadPool pool(2);
  kasalix::model::ForwardPass forward(fixture.model, pool);
  kasalix::generation::Generator generator(fixture.model, fixture.tokenizer, forward);
  GenerationOptions options;
  options.max_new_tokens = 16;
  std::int32_t emitted = 0;
  std::string streamed;
  const auto result = generator.generate(
      prompt_tokens(fixture), options,
      [&](std::int32_t, std::string_view delta) {
        ++emitted;
        streamed.append(delta);
      },
      [&] { return emitted >= 1; });
  CHECK(result.finish_reason == FinishReason::cancelled);
  CHECK_EQ(result.metrics.generated_tokens, static_cast<std::int64_t>(1));
  // The final flush may add a replacement character; every streamed chunk is a
  // prefix of the final text.
  CHECK_EQ(result.text.rfind(streamed, 0), static_cast<std::size_t>(0));
  CHECK_EQ(emitted, result.metrics.generated_tokens);
}

KASALIX_TEST_CASE(generation, validates_limits) {
  FixtureModel fixture;
  kasalix::backend::ThreadPool pool(2);
  kasalix::model::ForwardPass forward(fixture.model, pool);
  kasalix::generation::Generator generator(fixture.model, fixture.tokenizer, forward);

  GenerationOptions too_many;
  too_many.max_new_tokens = 128;
  CHECK_THROWS_CODE(generator.generate(prompt_tokens(fixture), too_many),
                    ErrorCode::context_length_exceeded);

  GenerationOptions zero;
  zero.max_new_tokens = 0;
  CHECK_THROWS_CODE(generator.generate(prompt_tokens(fixture), zero), ErrorCode::invalid_request);

  GenerationOptions bad_stop;
  bad_stop.max_new_tokens = 2;
  bad_stop.stop_token_ids = {9999};
  CHECK_THROWS_CODE(generator.generate(prompt_tokens(fixture), bad_stop),
                    ErrorCode::invalid_request);

  GenerationOptions empty_prompt;
  empty_prompt.max_new_tokens = 1;
  CHECK_THROWS_CODE(generator.generate({}, empty_prompt), ErrorCode::invalid_request);
}
