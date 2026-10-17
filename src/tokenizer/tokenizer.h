#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "model/gguf.h"

namespace kasalix::tokenizer {

// Byte-level BPE tokenizer ("gpt2" model in GGUF metadata). Supported by 1.0.0 for
// the documented SmolLM2 model only; other tokenizer families are rejected.
class Tokenizer {
 public:
  struct Parts {
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::vector<std::uint32_t> token_types;  // 3 = control, 1 = normal, ...
    std::int32_t bos_token_id = -1;
    std::int32_t eos_token_id = -1;
    bool add_bos_token = false;
    std::string chat_template;
    // GGUF tokenizer.ggml.pre. "gpt2" (default) or "smollm" (individual digits).
    std::string pre_tokenizer = "gpt2";
  };

  static Tokenizer from_gguf(const model::GgufFile& file, std::int64_t expected_vocab_size);
  static Tokenizer from_parts(Parts parts);

  std::int64_t vocab_size() const noexcept { return static_cast<std::int64_t>(tokens_.size()); }

  // Encodes arbitrary UTF-8 text. Throws Error(tokenizer_error) for invalid UTF-8 or
  // for a vocabulary that cannot represent the input bytes.
  std::vector<std::int32_t> encode(std::string_view text) const;

  // Decodes token IDs back to bytes. Control tokens are skipped unless
  // `include_control` is true, in which case their literal text is emitted.
  std::string decode(const std::vector<std::int32_t>& ids, bool include_control = false) const;
  std::string decode_token(std::int32_t id, bool include_control = false) const;

  bool is_control(std::int32_t id) const;
  std::optional<std::int32_t> token_id(std::string_view text) const;

  std::int32_t bos_token_id() const noexcept { return bos_token_id_; }
  std::int32_t eos_token_id() const noexcept { return eos_token_id_; }
  bool add_bos_token() const noexcept { return add_bos_token_; }
  const std::string& chat_template() const noexcept { return chat_template_; }
  const std::string& pre_tokenizer() const noexcept { return pre_tokenizer_; }

  // Byte values that have no single-byte token in the vocabulary. Such bytes are
  // skipped during encoding, matching the reference tokenizer for this vocabulary.
  std::size_t unrepresentable_byte_count() const noexcept { return missing_bytes_.size(); }

 private:
  Tokenizer() = default;
  void build_byte_maps();
  void validate_vocabulary() const;
  std::vector<std::int32_t> encode_segment(std::string_view segment) const;

  std::vector<std::string> tokens_;
  std::vector<std::uint32_t> token_types_;
  std::unordered_map<std::string, std::int32_t> lookup_;
  std::unordered_map<std::string, std::int64_t> merge_ranks_;
  std::unordered_map<unsigned char, std::string> byte_to_piece_;
  std::unordered_map<char32_t, unsigned char> piece_to_byte_;
  std::array<bool, 256> byte_available_{};
  std::vector<unsigned> missing_bytes_;
  std::int32_t bos_token_id_ = -1;
  std::int32_t eos_token_id_ = -1;
  bool add_bos_token_ = false;
  bool individual_digits_ = false;
  std::string chat_template_;
  std::string pre_tokenizer_ = "gpt2";
};

}  // namespace kasalix::tokenizer
