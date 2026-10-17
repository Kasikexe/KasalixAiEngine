#include "model/prompt.h"

#include <string>
#include <vector>

#include "common/error.h"

namespace kasalix::model {
namespace {

std::int32_t require_token(const tokenizer::Tokenizer& tokenizer, std::string_view text) {
  const std::optional<std::int32_t> id = tokenizer.token_id(text);
  if (!id.has_value()) {
    throw Error(ErrorCode::unsupported_format,
                "model tokenizer has no '" + std::string(text) +
                    "' token; chat prompting requires ChatML control tokens");
  }
  return id.value();
}

void append_encoded(std::vector<std::int32_t>& ids, const tokenizer::Tokenizer& tokenizer,
                    const std::string& text) {
  const std::vector<std::int32_t> encoded = tokenizer.encode(text);
  ids.insert(ids.end(), encoded.begin(), encoded.end());
}

}  // namespace

std::string_view prompt_format_name(PromptFormat format) noexcept {
  switch (format) {
    case PromptFormat::chatml:
      return "chatml";
  }
  return "none";
}

std::optional<PromptFormat> detect_prompt_format(const tokenizer::Tokenizer& tokenizer) {
  if (tokenizer.token_id("<|im_start|>").has_value() &&
      tokenizer.token_id("<|im_end|>").has_value()) {
    return PromptFormat::chatml;
  }
  return std::nullopt;
}

std::vector<std::int32_t> build_chat_prompt(const tokenizer::Tokenizer& tokenizer,
                                            const std::vector<ChatMessage>& messages,
                                            PromptFormat format, bool add_generation_prompt) {
  if (format != PromptFormat::chatml) {
    throw Error(ErrorCode::unsupported_format, "unsupported prompt format");
  }
  if (messages.empty()) {
    throw Error(ErrorCode::invalid_request, "chat prompt requires at least one message");
  }

  const std::int32_t im_start = require_token(tokenizer, "<|im_start|>");
  const std::int32_t im_end = require_token(tokenizer, "<|im_end|>");

  std::vector<std::int32_t> ids;
  for (const ChatMessage& message : messages) {
    if (message.role.empty()) {
      throw Error(ErrorCode::invalid_request, "chat message role must not be empty");
    }
    if (message.role.find('\n') != std::string::npos ||
        message.role.find('\r') != std::string::npos) {
      throw Error(ErrorCode::invalid_request, "chat message role must not contain newlines");
    }
    ids.push_back(im_start);
    append_encoded(ids, tokenizer, message.role + "\n" + message.content);
    ids.push_back(im_end);
    append_encoded(ids, tokenizer, "\n");
  }

  if (add_generation_prompt) {
    ids.push_back(im_start);
    append_encoded(ids, tokenizer, "assistant\n");
  }
  return ids;
}

std::vector<std::int32_t> build_raw_prompt(const tokenizer::Tokenizer& tokenizer,
                                           std::string_view text) {
  std::vector<std::int32_t> ids;
  if (tokenizer.add_bos_token() && tokenizer.bos_token_id() >= 0) {
    ids.push_back(tokenizer.bos_token_id());
  }
  const std::vector<std::int32_t> encoded = tokenizer.encode(text);
  ids.insert(ids.end(), encoded.begin(), encoded.end());
  if (ids.empty()) {
    throw Error(ErrorCode::invalid_request, "prompt is empty");
  }
  return ids;
}

}  // namespace kasalix::model
