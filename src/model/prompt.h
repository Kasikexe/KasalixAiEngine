#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer/tokenizer.h"

namespace kasalix::model {

struct ChatMessage {
  std::string role;
  std::string content;
};

enum class PromptFormat { chatml };

std::string_view prompt_format_name(PromptFormat format) noexcept;

// Chat formatting is only offered when the loaded tokenizer actually contains the
// required control tokens, so the engine never claims chat support it cannot provide.
std::optional<PromptFormat> detect_prompt_format(const tokenizer::Tokenizer& tokenizer);

// ChatML (SmolLM2-Instruct):
//   <|im_start|>role\ncontent<|im_end|>\n ... <|im_start|>assistant\n
// Content is encoded as ordinary text; control tokens are emitted as IDs, so prompt
// text cannot inject template control tokens.
std::vector<std::int32_t> build_chat_prompt(const tokenizer::Tokenizer& tokenizer,
                                            const std::vector<ChatMessage>& messages,
                                            PromptFormat format, bool add_generation_prompt = true);

// Raw completion prompt: optional BOS (per tokenizer metadata) followed by the
// encoded text.
std::vector<std::int32_t> build_raw_prompt(const tokenizer::Tokenizer& tokenizer,
                                           std::string_view text);

}  // namespace kasalix::model
