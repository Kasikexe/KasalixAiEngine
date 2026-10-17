#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "generation/generator.h"
#include "model/model.h"
#include "tokenizer/tokenizer.h"

namespace kasalix::engine {

struct EngineOptions {
  unsigned thread_count = 0;       // 0 = hardware concurrency
  std::int64_t context_limit = 0;  // 0 = the model's advertised context length
};

struct ModelInfo {
  std::string model_file;
  std::string model_name;
  std::string architecture;
  std::string format_version;
  std::string quantization;
  std::string tokenizer_model;
  std::string tokenizer_pre;
  std::int64_t tokenizer_unrepresentable_bytes = 0;
  std::string prompt_format;
  std::string backend;
  std::string device;

  std::int64_t context_length = 0;
  std::int64_t context_limit = 0;
  std::int64_t vocabulary_size = 0;
  std::int64_t layer_count = 0;
  std::int64_t hidden_size = 0;
  std::int64_t head_count = 0;
  std::int64_t head_count_kv = 0;
  std::int64_t feed_forward_size = 0;
  std::int64_t weight_bytes = 0;

  unsigned thread_count = 0;
  double load_ms = 0.0;
  bool tied_output = false;
  bool chat_supported = false;
};

// Owns one loaded model. Loading validates format, architecture, tensor shapes and
// tokenizer metadata before any generation is possible. 1.0.0 executes on CPU only;
// `backend` is always reported as "cpu".
class Engine {
 public:
  static std::unique_ptr<Engine> load(const std::filesystem::path& model_path,
                                      const EngineOptions& options = {});
  ~Engine();

  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  const ModelInfo& info() const noexcept { return info_; }
  const model::Model& model() const noexcept { return model_; }
  const tokenizer::Tokenizer& tokenizer() const noexcept { return tokenizer_; }

  // Builds the prompt (raw or ChatML) and runs greedy generation.
  generation::GenerationResult generate_text(const std::string& prompt, bool chat,
                                             const std::string& system_prompt,
                                             const generation::GenerationOptions& options,
                                             const generation::TokenCallback& on_token = {},
                                             const generation::CancelCheck& is_cancelled = {});

  generation::GenerationResult generate_tokens(const std::vector<std::int32_t>& prompt_tokens,
                                               const generation::GenerationOptions& options,
                                               const generation::TokenCallback& on_token = {},
                                               const generation::CancelCheck& is_cancelled = {});

 private:
  Engine(model::Model model, tokenizer::Tokenizer tokenizer, unsigned thread_count,
         std::int64_t context_limit, double load_ms, std::string format_version,
         std::string model_file);

  model::Model model_;
  tokenizer::Tokenizer tokenizer_;
  std::unique_ptr<backend::ThreadPool> pool_;
  std::unique_ptr<model::ForwardPass> forward_;
  ModelInfo info_;
};

}  // namespace kasalix::engine
