#include "tokenizer/tokenizer.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>

#include "common/error.h"
#include "logging/log.h"
#include "tokenizer/utf8.h"

namespace kasalix::tokenizer {
namespace {

constexpr std::uint32_t kTokenTypeControl = 3U;
constexpr std::uint64_t kMaxMerges = 5'000'000;

bool is_ascii_letter(char32_t c) {
  return (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z');
}

bool is_ascii_digit(char32_t c) {
  return c >= U'0' && c <= U'9';
}

char32_t ascii_lower(char32_t c) {
  return (c >= U'A' && c <= U'Z') ? c + 32 : c;
}

bool is_unicode_space(char32_t c) {
  if (c == U' ' || (c >= U'\t' && c <= U'\r')) {
    return true;
  }
  switch (c) {
    case 0x0085:
    case 0x00A0:
    case 0x1680:
    case 0x2028:
    case 0x2029:
    case 0x202F:
    case 0x205F:
    case 0x3000:
      return true;
    default:
      break;
  }
  return c >= 0x2000 && c <= 0x200A;
}

// Approximation of Unicode general categories for non-ASCII text: every non-space,
// non-punctuation code point is treated as a letter. ASCII behaviour is exact.
bool is_unicode_letter(char32_t c) {
  if (is_ascii_letter(c)) {
    return true;
  }
  if (c < 0x80) {
    return false;
  }
  if (is_unicode_space(c)) {
    return false;
  }
  if ((c >= 0x2000 && c <= 0x206F) || (c >= 0x2E00 && c <= 0x2E7F) ||
      (c >= 0x3000 && c <= 0x303F) || (c >= 0xFE10 && c <= 0xFE1F) ||
      (c >= 0xFE30 && c <= 0xFE4F) || (c >= 0xFF00 && c <= 0xFFEF) ||
      (c >= 0x00A1 && c <= 0x00BF) || c == 0x00D7 || c == 0x00F7) {
    return false;
  }
  return true;
}

bool is_unicode_number(char32_t c) {
  return is_ascii_digit(c);
}

bool is_punctuation(char32_t c) {
  return !is_unicode_space(c) && !is_unicode_letter(c) && !is_unicode_number(c) &&
         !(c >= U'\t' && c <= U'\r');
}

// GPT-2's contraction alternative: 's 't 're 've 'm 'll 'd (case-insensitive).
std::size_t contraction_length(const std::vector<char32_t>& codepoints, std::size_t index) {
  if (codepoints[index] != U'\'' || index + 1 >= codepoints.size()) {
    return 0;
  }
  const char32_t first = ascii_lower(codepoints[index + 1]);
  if (first == U's' || first == U't' || first == U'm' || first == U'd') {
    return 2;
  }
  if (index + 2 < codepoints.size()) {
    const char32_t second = ascii_lower(codepoints[index + 2]);
    if ((first == U'r' && second == U'e') || (first == U'v' && second == U'e') ||
        (first == U'l' && second == U'l')) {
      return 3;
    }
  }
  return 0;
}

struct Segment {
  std::size_t begin = 0;  // byte offset
  std::size_t end = 0;
};

// GPT-2 pre-tokenization pattern, implemented without a Unicode regex engine:
//   's|'t|'re|'ve|'m|'ll|'d | ?\p{L}+ | ?\p{N}+ | ?[^\s\p{L}\p{N}]+ |
//   \s+(?!\S) | \s+
// SmolLM additionally applies the Hugging Face `Digits(individual_digits=true)`
// pre-tokenizer first, so each digit is encoded on its own and a space before a
// digit is never attached to it.
std::vector<Segment> pretokenize(const DecodedText& text, bool individual_digits) {
  std::vector<Segment> segments;
  const auto& codepoints = text.codepoints;
  const std::size_t count = codepoints.size();
  const auto emit = [&](std::size_t begin_cp, std::size_t end_cp) {
    if (end_cp > begin_cp) {
      segments.push_back(Segment{text.offsets[begin_cp], text.offsets[end_cp]});
    }
  };

  std::size_t index = 0;
  while (index < count) {
    const char32_t current = codepoints[index];

    if (const std::size_t contraction = contraction_length(codepoints, index); contraction > 0) {
      emit(index, index + contraction);
      index += contraction;
      continue;
    }

    std::size_t start = index;
    if (current == U' ' && index + 1 < count) {
      const char32_t next = codepoints[index + 1];
      const bool attach_digit = is_unicode_number(next) && !individual_digits;
      if (is_unicode_letter(next) || attach_digit || is_punctuation(next)) {
        start = index + 1;
      }
    }

    if (is_unicode_letter(codepoints[start])) {
      std::size_t end = start;
      while (end < count && is_unicode_letter(codepoints[end])) {
        ++end;
      }
      emit(index, end);
      index = end;
      continue;
    }
    if (is_unicode_number(codepoints[start])) {
      std::size_t end = start;
      if (individual_digits) {
        end = start + 1;
      } else {
        while (end < count && is_unicode_number(codepoints[end])) {
          ++end;
        }
      }
      emit(index, end);
      index = end;
      continue;
    }
    if (is_punctuation(codepoints[start])) {
      std::size_t end = start;
      while (end < count && is_punctuation(codepoints[end])) {
        ++end;
      }
      emit(index, end);
      index = end;
      continue;
    }

    if (is_unicode_space(current)) {
      std::size_t end = index;
      while (end < count && is_unicode_space(codepoints[end])) {
        ++end;
      }
      // `\s+(?!\S)`: leave the final whitespace character for the next alternative
      // unless the run reaches the end of the text.
      const std::size_t emit_end = (end == count) ? end : (end > index + 1 ? end - 1 : end);
      emit(index, emit_end);
      index = emit_end;
      continue;
    }

    // Unreachable with the classification above; keep forward progress defensively.
    emit(index, index + 1);
    ++index;
  }
  return segments;
}

std::string byte_piece(unsigned char byte) {
  // GPT-2 bytes-to-unicode mapping: printable ranges map to themselves, the rest to
  // code points starting at U+0100.
  std::uint32_t codepoint = 0;
  if ((byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || (byte >= 174)) {
    codepoint = byte;
  } else {
    unsigned offset = 0;
    for (unsigned candidate = 0; candidate < byte; ++candidate) {
      if (!((candidate >= 33 && candidate <= 126) || (candidate >= 161 && candidate <= 172) ||
            (candidate >= 174))) {
        ++offset;
      }
    }
    codepoint = 256 + offset;
  }
  std::string piece;
  append_utf8(piece, static_cast<char32_t>(codepoint));
  return piece;
}

}  // namespace

Tokenizer Tokenizer::from_parts(Parts parts) {
  Tokenizer tokenizer;
  tokenizer.tokens_ = std::move(parts.tokens);
  tokenizer.token_types_ = std::move(parts.token_types);
  tokenizer.bos_token_id_ = parts.bos_token_id;
  tokenizer.eos_token_id_ = parts.eos_token_id;
  tokenizer.add_bos_token_ = parts.add_bos_token;
  tokenizer.chat_template_ = std::move(parts.chat_template);
  tokenizer.pre_tokenizer_ = std::move(parts.pre_tokenizer);
  if (tokenizer.pre_tokenizer_ != "gpt2" && tokenizer.pre_tokenizer_ != "smollm") {
    throw Error(ErrorCode::unsupported_format,
                "pre-tokenizer '" + tokenizer.pre_tokenizer_ +
                    "' is not implemented; 1.0.0 supports 'gpt2' and 'smollm'");
  }
  tokenizer.individual_digits_ = tokenizer.pre_tokenizer_ == "smollm";

  if (tokenizer.tokens_.empty()) {
    throw Error(ErrorCode::tokenizer_error, "tokenizer vocabulary is empty");
  }
  if (tokenizer.token_types_.empty()) {
    tokenizer.token_types_.assign(tokenizer.tokens_.size(), 1U);
  }
  if (tokenizer.token_types_.size() != tokenizer.tokens_.size()) {
    throw Error(ErrorCode::tokenizer_error,
                "tokenizer token_types length does not match the vocabulary");
  }
  if (tokenizer.bos_token_id_ >= tokenizer.vocab_size() ||
      tokenizer.eos_token_id_ >= tokenizer.vocab_size()) {
    throw Error(ErrorCode::tokenizer_error, "tokenizer BOS/EOS id is outside the vocabulary");
  }

  for (std::size_t id = 0; id < tokenizer.tokens_.size(); ++id) {
    if (tokenizer.tokens_[id].empty()) {
      throw Error(ErrorCode::tokenizer_error,
                  "tokenizer vocabulary entry " + std::to_string(id) + " is empty");
    }
    const auto [iterator, inserted] =
        tokenizer.lookup_.emplace(tokenizer.tokens_[id], static_cast<std::int32_t>(id));
    if (!inserted) {
      throw Error(ErrorCode::tokenizer_error, "tokenizer vocabulary contains duplicate token '" +
                                                  tokenizer.tokens_[id] + "' at ids " +
                                                  std::to_string(iterator->second) + " and " +
                                                  std::to_string(id));
    }
  }

  for (std::size_t rank = 0; rank < parts.merges.size(); ++rank) {
    const std::string& merge = parts.merges[rank];
    const std::size_t separator = merge.find(' ');
    if (separator == std::string::npos || separator == 0 || separator + 1 >= merge.size()) {
      throw Error(ErrorCode::tokenizer_error,
                  "malformed merge rule " + std::to_string(rank) + " '" + merge + "'");
    }
    tokenizer.merge_ranks_.emplace(merge, static_cast<std::int64_t>(rank));
  }

  tokenizer.build_byte_maps();
  tokenizer.validate_vocabulary();
  return tokenizer;
}

void Tokenizer::build_byte_maps() {
  for (unsigned value = 0; value < 256; ++value) {
    const auto byte = static_cast<unsigned char>(value);
    std::string piece = byte_piece(byte);
    const DecodedText decoded = decode_utf8(piece);
    piece_to_byte_.emplace(decoded.codepoints.front(), byte);
    byte_available_[value] = lookup_.find(piece) != lookup_.end();
    if (!byte_available_[value]) {
      missing_bytes_.push_back(value);
    }
    byte_to_piece_.emplace(byte, std::move(piece));
  }
}

void Tokenizer::validate_vocabulary() const {
  // Every printable ASCII byte must be representable; otherwise this is not a
  // byte-level BPE vocabulary. Some vocabularies (including SmolLM2) omit byte
  // values that never occur in valid UTF-8 text or in their training data.
  for (unsigned value = 33; value <= 126; ++value) {
    if (!byte_available_[value]) {
      throw Error(ErrorCode::tokenizer_error,
                  "byte-level BPE vocabulary cannot represent printable ASCII byte " +
                      std::to_string(value) +
                      "; the tokenizer is incomplete or not GPT-2 "
                      "byte-level");
    }
  }
  if (!missing_bytes_.empty()) {
    logging::warn("tokenizer omits ", missing_bytes_.size(),
                  " byte value(s) with no single-byte token; text containing them is encoded "
                  "without those bytes (matches the reference tokenizer)");
  }
}

Tokenizer Tokenizer::from_gguf(const model::GgufFile& file, std::int64_t expected_vocab_size) {
  const auto* model_value = file.find_metadata("tokenizer.ggml.model");
  if (model_value == nullptr) {
    throw Error(ErrorCode::tokenizer_error,
                "model file has no tokenizer metadata (tokenizer.ggml.model is missing)");
  }
  const std::string& model_name = model::value_as_string(*model_value, "tokenizer.ggml.model");
  if (model_name != "gpt2") {
    throw Error(ErrorCode::unsupported_format,
                "tokenizer model '" + model_name +
                    "' is not implemented; 1.0.0 supports byte-level BPE ('gpt2') only");
  }

  const auto* tokens_value = file.find_metadata("tokenizer.ggml.tokens");
  if (tokens_value == nullptr) {
    throw Error(ErrorCode::tokenizer_error, "model file has no tokenizer vocabulary");
  }
  const auto& token_array = model::value_as_array(*tokens_value, "tokenizer.ggml.tokens");
  if (static_cast<std::int64_t>(token_array.size()) != expected_vocab_size) {
    throw Error(ErrorCode::tokenizer_error, "tokenizer vocabulary has " +
                                                std::to_string(token_array.size()) +
                                                " tokens but the model embedding has " +
                                                std::to_string(expected_vocab_size) + " rows");
  }

  Parts parts;
  parts.tokens.reserve(token_array.size());
  for (const model::GgufValue& entry : token_array) {
    parts.tokens.push_back(model::value_as_string(entry, "tokenizer.ggml.tokens[]"));
  }

  if (const auto* types_value = file.find_metadata("tokenizer.ggml.token_type");
      types_value != nullptr) {
    const auto& type_array = model::value_as_array(*types_value, "tokenizer.ggml.token_type");
    if (type_array.size() != token_array.size()) {
      throw Error(ErrorCode::tokenizer_error,
                  "tokenizer token_type array length does not match the vocabulary");
    }
    parts.token_types.reserve(type_array.size());
    for (const model::GgufValue& entry : type_array) {
      const std::int64_t type = model::value_as_int64(entry, "tokenizer.ggml.token_type[]");
      if (type < 0 || type > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::tokenizer_error, "tokenizer token type is out of range");
      }
      parts.token_types.push_back(static_cast<std::uint32_t>(type));
    }
  }

  const auto* merges_value = file.find_metadata("tokenizer.ggml.merges");
  if (merges_value == nullptr) {
    throw Error(ErrorCode::tokenizer_error,
                "byte-level BPE tokenizer requires tokenizer.ggml.merges");
  }
  const auto& merge_array = model::value_as_array(*merges_value, "tokenizer.ggml.merges");
  if (merge_array.size() > kMaxMerges) {
    throw Error(ErrorCode::tokenizer_error, "tokenizer merge table is unreasonably large");
  }
  parts.merges.reserve(merge_array.size());
  for (const model::GgufValue& entry : merge_array) {
    parts.merges.push_back(model::value_as_string(entry, "tokenizer.ggml.merges[]"));
  }

  if (const auto* bos = file.find_metadata("tokenizer.ggml.bos_token_id"); bos != nullptr) {
    const std::int64_t id = model::value_as_int64(*bos, "tokenizer.ggml.bos_token_id");
    if (id < 0 || id > std::numeric_limits<std::int32_t>::max()) {
      throw Error(ErrorCode::tokenizer_error, "tokenizer BOS id is out of range");
    }
    parts.bos_token_id = static_cast<std::int32_t>(id);
  }
  if (const auto* eos = file.find_metadata("tokenizer.ggml.eos_token_id"); eos != nullptr) {
    const std::int64_t id = model::value_as_int64(*eos, "tokenizer.ggml.eos_token_id");
    if (id < 0 || id > std::numeric_limits<std::int32_t>::max()) {
      throw Error(ErrorCode::tokenizer_error, "tokenizer EOS id is out of range");
    }
    parts.eos_token_id = static_cast<std::int32_t>(id);
  }
  if (parts.eos_token_id < 0) {
    throw Error(ErrorCode::tokenizer_error,
                "model file declares no end-of-sequence token; 1.0.0 requires EOS stopping");
  }
  if (const auto* add_bos = file.find_metadata("tokenizer.ggml.add_bos_token");
      add_bos != nullptr) {
    parts.add_bos_token = model::value_as_bool(*add_bos, "tokenizer.ggml.add_bos_token");
  }
  if (const auto* template_value = file.find_metadata("tokenizer.chat_template");
      template_value != nullptr && template_value->type == model::GgufValueType::string) {
    parts.chat_template = template_value->string_value;
  }
  if (const auto* pre_value = file.find_metadata("tokenizer.ggml.pre");
      pre_value != nullptr && pre_value->type == model::GgufValueType::string) {
    parts.pre_tokenizer = pre_value->string_value;
  }

  logging::debug("tokenizer: vocab=", parts.tokens.size(), " merges=", parts.merges.size(),
                 " pre=", parts.pre_tokenizer, " bos=", parts.bos_token_id,
                 " eos=", parts.eos_token_id, " add_bos=", parts.add_bos_token);
  return from_parts(std::move(parts));
}

bool Tokenizer::is_control(std::int32_t id) const {
  if (id < 0 || id >= vocab_size()) {
    return false;
  }
  return token_types_[static_cast<std::size_t>(id)] == kTokenTypeControl;
}

std::optional<std::int32_t> Tokenizer::token_id(std::string_view text) const {
  const auto iterator = lookup_.find(std::string(text));
  if (iterator == lookup_.end()) {
    return std::nullopt;
  }
  return iterator->second;
}

std::vector<std::int32_t> Tokenizer::encode_segment(std::string_view segment) const {
  std::vector<std::string> symbols;
  symbols.reserve(segment.size());
  for (const char raw : segment) {
    const auto byte = static_cast<unsigned char>(raw);
    if (!byte_available_[byte]) {
      continue;  // Documented: bytes with no token are skipped.
    }
    const auto iterator = byte_to_piece_.find(byte);
    if (iterator == byte_to_piece_.end()) {
      throw Error(ErrorCode::tokenizer_error, "byte-level mapping is incomplete");
    }
    symbols.push_back(iterator->second);
  }

  while (symbols.size() > 1) {
    std::int64_t best_rank = std::numeric_limits<std::int64_t>::max();
    std::size_t best_index = 0;
    for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
      const auto iterator = merge_ranks_.find(symbols[i] + " " + symbols[i + 1]);
      if (iterator != merge_ranks_.end() && iterator->second < best_rank) {
        best_rank = iterator->second;
        best_index = i;
      }
    }
    if (best_rank == std::numeric_limits<std::int64_t>::max()) {
      break;
    }
    const std::string first = symbols[best_index];
    const std::string second = symbols[best_index + 1];
    const std::string merged = first + second;

    std::vector<std::string> next;
    next.reserve(symbols.size());
    for (std::size_t i = 0; i < symbols.size();) {
      if (i + 1 < symbols.size() && symbols[i] == first && symbols[i + 1] == second) {
        next.push_back(merged);
        i += 2;
      } else {
        next.push_back(std::move(symbols[i]));
        ++i;
      }
    }
    symbols = std::move(next);
  }

  std::vector<std::int32_t> ids;
  ids.reserve(symbols.size());
  for (const std::string& symbol : symbols) {
    const auto iterator = lookup_.find(symbol);
    if (iterator == lookup_.end()) {
      throw Error(ErrorCode::tokenizer_error,
                  "encoded piece '" + symbol + "' is not in the tokenizer vocabulary");
    }
    ids.push_back(iterator->second);
  }
  return ids;
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text) const {
  const DecodedText decoded = decode_utf8(text);
  const std::vector<Segment> segments = pretokenize(decoded, individual_digits_);
  std::vector<std::int32_t> ids;
  for (const Segment& segment : segments) {
    const std::vector<std::int32_t> segment_ids =
        encode_segment(text.substr(segment.begin, segment.end - segment.begin));
    ids.insert(ids.end(), segment_ids.begin(), segment_ids.end());
  }
  return ids;
}

std::string Tokenizer::decode_token(std::int32_t id, bool include_control) const {
  if (id < 0 || id >= vocab_size()) {
    throw Error(ErrorCode::tokenizer_error,
                "token id " + std::to_string(id) + " is outside the vocabulary");
  }
  if (is_control(id)) {
    return include_control ? tokens_[static_cast<std::size_t>(id)] : std::string();
  }
  const DecodedText decoded = decode_utf8(tokens_[static_cast<std::size_t>(id)]);
  std::string bytes;
  bytes.reserve(decoded.codepoints.size());
  for (const char32_t codepoint : decoded.codepoints) {
    const auto iterator = piece_to_byte_.find(codepoint);
    if (iterator == piece_to_byte_.end()) {
      throw Error(ErrorCode::tokenizer_error,
                  "token id " + std::to_string(id) + " is not byte-level encoded");
    }
    bytes.push_back(static_cast<char>(iterator->second));
  }
  return bytes;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids, bool include_control) const {
  std::string bytes;
  for (const std::int32_t id : ids) {
    bytes += decode_token(id, include_control);
  }
  return bytes;
}

}  // namespace kasalix::tokenizer
