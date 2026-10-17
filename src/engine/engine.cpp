#include "engine/engine.h"

#include <algorithm>
#include <chrono>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include "common/error.h"
#include "logging/log.h"
#include "model/config.h"
#include "model/gguf.h"
#include "model/prompt.h"

namespace kasalix::engine {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

unsigned resolve_thread_count(unsigned requested) {
  if (requested != 0) {
    if (requested > 1024) {
      throw Error(ErrorCode::invalid_request, "thread count must be between 1 and 1024");
    }
    return requested;
  }
  const unsigned hardware = std::thread::hardware_concurrency();
  return hardware == 0 ? 1U : hardware;
}

}  // namespace

std::unique_ptr<Engine> Engine::load(const std::filesystem::path& model_path,
                                     const EngineOptions& options) {
  const auto start = Clock::now();
  const unsigned threads = resolve_thread_count(options.thread_count);

  logging::info("loading model file '", model_path.filename().string(), "'");
  model::GgufFile file = model::GgufFile::open(model_path);
  const model::ModelConfig config = model::ModelConfig::from_gguf(file);

  std::int64_t context_limit = config.context_length;
  if (options.context_limit != 0) {
    if (options.context_limit < 1) {
      throw Error(ErrorCode::invalid_request, "context limit must be positive");
    }
    if (options.context_limit > config.context_length) {
      throw Error(ErrorCode::invalid_request, "requested context limit " +
                                                  std::to_string(options.context_limit) +
                                                  " exceeds the model's supported context of " +
                                                  std::to_string(config.context_length));
    }
    context_limit = options.context_limit;
  }

  tokenizer::Tokenizer tokenizer = tokenizer::Tokenizer::from_gguf(file, config.vocabulary_size);
  model::Model model = model::Model::load(file, config);

  auto loaded = std::unique_ptr<Engine>(
      new Engine(std::move(model), std::move(tokenizer), threads, context_limit, elapsed_ms(start),
                 "GGUF v" + std::to_string(file.version()), model_path.filename().string()));

  const ModelInfo& info = loaded->info();
  logging::info("model ready: ", info.model_name, " [", info.architecture, ", ", info.quantization,
                "] weights=", info.weight_bytes / (1024.0 * 1024.0), " MiB ",
                "context=", info.context_limit, " backend=", info.backend,
                " threads=", info.thread_count, " load=", info.load_ms, " ms");
  if (!info.chat_supported) {
    logging::warn("this model has no ChatML control tokens; chat prompting is unavailable");
  }
  return loaded;
}

Engine::Engine(model::Model model, tokenizer::Tokenizer tokenizer, unsigned thread_count,
               std::int64_t context_limit, double load_ms, std::string format_version,
               std::string model_file)
    : model_(std::move(model)),
      tokenizer_(std::move(tokenizer)),
      pool_(std::make_unique<backend::ThreadPool>(thread_count)) {
  forward_ = std::make_unique<model::ForwardPass>(model_, *pool_);

  const model::ModelConfig& config = model_.config();
  info_.model_file = std::move(model_file);
  info_.model_name = config.model_name;
  info_.architecture = config.architecture;
  info_.format_version = std::move(format_version);
  info_.quantization = model_.quantization_summary();
  info_.tokenizer_model = "gpt2";
  info_.tokenizer_pre = tokenizer_.pre_tokenizer();
  info_.tokenizer_unrepresentable_bytes =
      static_cast<std::int64_t>(tokenizer_.unrepresentable_byte_count());
  info_.context_length = config.context_length;
  info_.context_limit = context_limit;
  info_.vocabulary_size = config.vocabulary_size;
  info_.layer_count = config.layer_count;
  info_.hidden_size = config.hidden_size;
  info_.head_count = config.head_count;
  info_.head_count_kv = config.head_count_kv;
  info_.feed_forward_size = config.feed_forward_size;
  info_.weight_bytes = model_.weight_bytes();
  info_.thread_count = thread_count;
  info_.load_ms = load_ms;
  info_.tied_output = model_.has_tied_output();
  info_.backend = "cpu";
  info_.device = "host-cpu";

  const std::optional<model::PromptFormat> format = model::detect_prompt_format(tokenizer_);
  info_.prompt_format =
      format.has_value() ? std::string(model::prompt_format_name(*format)) : std::string("none");
  info_.chat_supported = format.has_value();
}

Engine::~Engine() = default;

generation::GenerationResult Engine::generate_tokens(const std::vector<std::int32_t>& prompt_tokens,
                                                     const generation::GenerationOptions& options,
                                                     const generation::TokenCallback& on_token,
                                                     const generation::CancelCheck& is_cancelled) {
  if (prompt_tokens.empty()) {
    throw Error(ErrorCode::invalid_request, "prompt must not be empty");
  }
  if (static_cast<std::int64_t>(prompt_tokens.size()) + options.max_new_tokens >
      info_.context_limit) {
    throw Error(ErrorCode::context_length_exceeded,
                "prompt tokens (" + std::to_string(prompt_tokens.size()) +
                    ") plus max_new_tokens (" + std::to_string(options.max_new_tokens) +
                    ") exceed the active context limit of " + std::to_string(info_.context_limit) +
                    "; lower --max-new-tokens or raise --context");
  }

  generation::Generator generator(model_, tokenizer_, *forward_);
  generation::GenerationResult result =
      generator.generate(prompt_tokens, options, on_token, is_cancelled);
  result.metrics.model_load_ms = info_.load_ms;
  result.metrics.finalize();
  return result;
}

generation::GenerationResult Engine::generate_text(const std::string& prompt, bool chat,
                                                   const std::string& system_prompt,
                                                   const generation::GenerationOptions& options,
                                                   const generation::TokenCallback& on_token,
                                                   const generation::CancelCheck& is_cancelled) {
  std::vector<std::int32_t> prompt_tokens;
  if (chat) {
    const std::optional<model::PromptFormat> format = model::detect_prompt_format(tokenizer_);
    if (!format.has_value()) {
      throw Error(ErrorCode::unsupported_format,
                  "chat prompting is not supported for this model: tokenizer has no ChatML "
                  "control tokens");
    }
    std::vector<model::ChatMessage> messages;
    // No implicit system message: 1.0.0 sends exactly the messages the caller
    // supplies. SmolLM2's chat template would insert a default system prompt, but
    // that Jinja behaviour is not reproduced (see docs/supported-models.md).
    if (!system_prompt.empty()) {
      messages.push_back(model::ChatMessage{"system", system_prompt});
    }
    messages.push_back(model::ChatMessage{"user", prompt});
    prompt_tokens = model::build_chat_prompt(tokenizer_, messages, *format, true);
    logging::debug("chat prompt tokens=", prompt_tokens.size(),
                   " tail=", tokenizer_.decode(prompt_tokens, true));
  } else {
    prompt_tokens = model::build_raw_prompt(tokenizer_, prompt);
    logging::debug("raw prompt tokens=", prompt_tokens.size());
  }
  return generate_tokens(prompt_tokens, options, on_token, is_cancelled);
}

}  // namespace kasalix::engine
