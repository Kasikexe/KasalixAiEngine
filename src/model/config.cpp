#include "model/config.h"

#include <cmath>
#include <limits>
#include <string>
#include <string_view>

#include "common/error.h"
#include "logging/log.h"

namespace kasalix::model {
namespace {

constexpr std::int64_t kMaxSupportedContext = 1'048'576;

const GgufValue& require_metadata(const GgufFile& file, std::string_view key) {
  const GgufValue* value = file.find_metadata(key);
  if (value == nullptr) {
    throw Error(ErrorCode::corrupt_model,
                "model metadata is missing required key '" + std::string(key) + "'");
  }
  return *value;
}

std::int64_t require_integer(const GgufFile& file, std::string_view key) {
  return value_as_int64(require_metadata(file, key), key);
}

std::string require_string(const GgufFile& file, std::string_view key) {
  return value_as_string(require_metadata(file, key), key);
}

std::int64_t optional_integer(const GgufFile& file, std::string_view key, std::int64_t fallback) {
  const GgufValue* value = file.find_metadata(key);
  return value == nullptr ? fallback : value_as_int64(*value, key);
}

float optional_float(const GgufFile& file, std::string_view key, float fallback) {
  const GgufValue* value = file.find_metadata(key);
  return value == nullptr ? fallback : value_as_float(*value, key);
}

}  // namespace

ModelConfig ModelConfig::from_gguf(const GgufFile& file) {
  ModelConfig config;
  config.architecture = require_string(file, "general.architecture");
  if (config.architecture != "llama") {
    throw Error(ErrorCode::unsupported_architecture,
                "model architecture '" + config.architecture +
                    "' is not implemented; 1.0.0 supports the llama architecture only");
  }

  if (file.find_metadata("general.name") != nullptr) {
    config.model_name = value_as_string(*file.find_metadata("general.name"), "general.name");
  }
  if (config.model_name.empty()) {
    config.model_name = file.path().filename().string();
  }

  config.context_length = require_integer(file, "llama.context_length");
  config.hidden_size = require_integer(file, "llama.embedding_length");
  config.layer_count = require_integer(file, "llama.block_count");
  config.head_count = require_integer(file, "llama.attention.head_count");
  config.head_count_kv = optional_integer(file, "llama.attention.head_count_kv", config.head_count);
  config.feed_forward_size = require_integer(file, "llama.feed_forward_length");
  config.rms_norm_epsilon = optional_float(file, "llama.attention.layer_norm_rms_epsilon", 1.0e-5F);
  config.rope_theta = optional_float(file, "llama.rope.freq_base", 10'000.0F);
  config.add_bos_token = false;

  if (config.context_length <= 0 || config.context_length > kMaxSupportedContext) {
    throw Error(ErrorCode::corrupt_model,
                "model context length " + std::to_string(config.context_length) +
                    " is outside the supported range 1.." + std::to_string(kMaxSupportedContext));
  }
  if (config.hidden_size <= 0 || config.layer_count <= 0 || config.feed_forward_size <= 0) {
    throw Error(ErrorCode::corrupt_model, "model dimensions must be positive");
  }
  if (config.head_count <= 0 || config.head_count_kv <= 0) {
    throw Error(ErrorCode::corrupt_model, "model attention head counts must be positive");
  }
  if (config.head_count % config.head_count_kv != 0) {
    throw Error(ErrorCode::corrupt_model, "attention head count " +
                                              std::to_string(config.head_count) +
                                              " is not a multiple of the KV head count " +
                                              std::to_string(config.head_count_kv));
  }

  // GGUF stores an explicit key length for some models; otherwise it is implied.
  config.head_dimension =
      optional_integer(file, "llama.attention.key_length", config.hidden_size / config.head_count);
  if (config.head_dimension <= 0 || config.head_dimension % 2 != 0) {
    throw Error(ErrorCode::corrupt_model, "attention head dimension " +
                                              std::to_string(config.head_dimension) +
                                              " must be positive and even for rotary embeddings");
  }
  if (config.head_dimension * config.head_count != config.hidden_size) {
    throw Error(ErrorCode::corrupt_model,
                "attention head layout (heads=" + std::to_string(config.head_count) +
                    ", head_dim=" + std::to_string(config.head_dimension) +
                    ") does not match embedding length " + std::to_string(config.hidden_size));
  }

  if (!std::isfinite(config.rms_norm_epsilon) || config.rms_norm_epsilon <= 0.0F) {
    throw Error(ErrorCode::corrupt_model, "RMSNorm epsilon must be positive and finite");
  }
  if (!std::isfinite(config.rope_theta) || config.rope_theta <= 1.0F) {
    throw Error(ErrorCode::corrupt_model, "RoPE theta must be finite and greater than 1");
  }

  // Unsupported architecture variants must fail instead of silently producing
  // different mathematics.
  if (const GgufValue* scaling = file.find_metadata("llama.rope.scaling.type");
      scaling != nullptr) {
    const std::string type = value_as_string(*scaling, "llama.rope.scaling.type");
    if (type != "none") {
      throw Error(ErrorCode::unsupported_format,
                  "RoPE scaling type '" + type +
                      "' is not implemented; 1.0.0 supports unscaled rotary embeddings only");
    }
  }
  if (file.find_metadata("llama.rope.dimension_sections") != nullptr) {
    throw Error(ErrorCode::unsupported_format,
                "GPT-NeoX style split rotary embeddings are not implemented");
  }
  if (file.find_metadata("llama.attention.sliding_window") != nullptr) {
    throw Error(ErrorCode::unsupported_format,
                "sliding-window attention is not implemented for the llama architecture");
  }

  const TensorInfo* embedding = file.find_tensor("token_embd.weight");
  if (embedding == nullptr) {
    throw Error(ErrorCode::model_load_failure, "model has no token_embd.weight tensor");
  }
  if (embedding->shape.size() != 2 || embedding->shape[0] != config.hidden_size ||
      embedding->shape[1] <= 0) {
    throw Error(ErrorCode::model_load_failure,
                "token_embd.weight must have shape [embedding_length, vocabulary_size]");
  }
  config.vocabulary_size = embedding->shape[1];
  if (config.vocabulary_size <= 0 ||
      config.vocabulary_size > std::numeric_limits<std::int32_t>::max()) {
    throw Error(ErrorCode::corrupt_model, "model vocabulary size is out of range");
  }

  config.add_bos_token = false;
  if (const GgufValue* add_bos = file.find_metadata("tokenizer.ggml.add_bos_token");
      add_bos != nullptr) {
    config.add_bos_token = value_as_bool(*add_bos, "tokenizer.ggml.add_bos_token");
  }

  logging::debug("model: arch=", config.architecture, " layers=", config.layer_count,
                 " hidden=", config.hidden_size, " heads=", config.head_count,
                 " kv_heads=", config.head_count_kv, " ffn=", config.feed_forward_size,
                 " vocab=", config.vocabulary_size, " context=", config.context_length);
  return config;
}

}  // namespace kasalix::model
