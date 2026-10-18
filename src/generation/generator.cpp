#include "generation/generator.h"

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>

#include "common/error.h"
#include "sampling/greedy.h"
#include "tokenizer/utf8.h"

namespace kasalix::generation {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

bool contains_token(const std::vector<std::int32_t>& tokens, std::int32_t token) {
  return std::find(tokens.begin(), tokens.end(), token) != tokens.end();
}

}  // namespace

std::string_view finish_reason_name(FinishReason reason) noexcept {
  switch (reason) {
    case FinishReason::end_of_sequence:
      return "eos";
    case FinishReason::max_tokens:
      return "length";
    case FinishReason::cancelled:
      return "cancelled";
  }
  return "length";
}

Generator::Generator(const model::Model& model, const tokenizer::Tokenizer& tokenizer,
                     model::ForwardPass& forward)
    : model_(model), tokenizer_(tokenizer), forward_(forward) {}

GenerationResult Generator::generate(const std::vector<std::int32_t>& prompt,
                                     const GenerationOptions& options,
                                     const TokenCallback& on_token,
                                     const CancelCheck& is_cancelled) {
  const std::int64_t context = model_.config().context_length;
  if (prompt.empty()) {
    throw Error(ErrorCode::invalid_request, "prompt must contain at least one token");
  }
  if (options.max_new_tokens < 1) {
    throw Error(ErrorCode::invalid_request, "max_new_tokens must be at least 1");
  }
  if (static_cast<std::int64_t>(prompt.size()) + options.max_new_tokens > context) {
    throw Error(ErrorCode::context_length_exceeded,
                "prompt tokens (" + std::to_string(prompt.size()) + ") plus max_new_tokens (" +
                    std::to_string(options.max_new_tokens) + ") exceed the model context of " +
                    std::to_string(context) + " tokens");
  }

  std::vector<std::int32_t> stop_tokens = options.stop_token_ids;
  if (stop_tokens.empty()) {
    stop_tokens.push_back(tokenizer_.eos_token_id());
  }
  for (const std::int32_t token : stop_tokens) {
    if (token < 0 || token >= tokenizer_.vocab_size()) {
      throw Error(ErrorCode::invalid_request,
                  "stop token id " + std::to_string(token) + " is outside the vocabulary");
    }
  }

  GenerationResult result;
  result.metrics.prompt_tokens = static_cast<std::int64_t>(prompt.size());
  sampling::Sampler sampler(options.sampling);  // validates settings before any work runs
  if (options.sampling.temperature > 0.0F) {
    result.seed_used = sampler.seed_used();
  }
  const auto start = Clock::now();

  if (is_cancelled && is_cancelled()) {
    result.finish_reason = FinishReason::cancelled;
    result.metrics.total_ms = elapsed_ms(start);
    result.metrics.finalize();
    return result;
  }

  // Step 1: prompt processing.
  const float* logits = forward_.forward(prompt);
  result.metrics.prompt_processing_ms = elapsed_ms(start);
  sampling::TokenChoice choice = sampler.select(logits, forward_.vocab_size());
  result.metrics.time_to_first_token_ms = elapsed_ms(start);

  std::vector<std::int32_t> sequence = prompt;
  tokenizer::Utf8StreamDecoder stream;

  const auto accept = [&](std::int32_t token) {
    sequence.push_back(token);
    result.token_ids.push_back(token);
    ++result.metrics.generated_tokens;
    const std::string delta = stream.push(tokenizer_.decode_token(token));
    result.text += delta;
    if (on_token) {
      on_token(token, delta);
    }
  };

  if (is_cancelled && is_cancelled()) {
    result.finish_reason = FinishReason::cancelled;
    result.metrics.total_ms = elapsed_ms(start);
    result.metrics.finalize();
    return result;
  }

  if (contains_token(stop_tokens, choice.token)) {
    result.finish_reason = FinishReason::end_of_sequence;
    result.stop_token = choice.token;
  } else {
    accept(choice.token);
  }

  while (result.finish_reason == FinishReason::max_tokens &&
         result.metrics.generated_tokens < options.max_new_tokens) {
    if (is_cancelled && is_cancelled()) {
      result.finish_reason = FinishReason::cancelled;
      break;
    }

    const auto step_start = Clock::now();
    logits = forward_.forward(sequence);
    result.metrics.generation_ms += elapsed_ms(step_start);
    choice = sampler.select(logits, forward_.vocab_size());

    if (contains_token(stop_tokens, choice.token)) {
      result.finish_reason = FinishReason::end_of_sequence;
      result.stop_token = choice.token;
      break;
    }
    accept(choice.token);
  }

  if (result.finish_reason == FinishReason::max_tokens &&
      result.metrics.generated_tokens >= options.max_new_tokens) {
    result.finish_reason = FinishReason::max_tokens;
  }

  result.text += stream.flush();
  result.metrics.total_ms = elapsed_ms(start);
  result.metrics.finalize();
  return result;
}

}  // namespace kasalix::generation
