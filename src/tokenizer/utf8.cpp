#include "tokenizer/utf8.h"

#include "common/error.h"

namespace kasalix::tokenizer {
namespace {

constexpr char32_t kReplacementCharacter = 0xFFFD;

bool decode_one(const unsigned char* data, std::size_t available, std::size_t& consumed,
                char32_t& codepoint) {
  const unsigned char lead = data[0];
  std::size_t length = 0;
  char32_t value = 0;
  if (lead < 0x80U) {
    consumed = 1;
    codepoint = lead;
    return true;
  }
  if ((lead & 0xE0U) == 0xC0U) {
    length = 2;
    value = lead & 0x1FU;
  } else if ((lead & 0xF0U) == 0xE0U) {
    length = 3;
    value = lead & 0x0FU;
  } else if ((lead & 0xF8U) == 0xF0U) {
    length = 4;
    value = lead & 0x07U;
  } else {
    return false;
  }
  if (available < length) {
    return false;
  }
  for (std::size_t i = 1; i < length; ++i) {
    const unsigned char continuation = data[i];
    if ((continuation & 0xC0U) != 0x80U) {
      return false;
    }
    value = (value << 6U) | (continuation & 0x3FU);
  }
  if ((length == 2 && value < 0x80U) || (length == 3 && value < 0x800U) ||
      (length == 4 && value < 0x10000U) || value > 0x10FFFFU ||
      (value >= 0xD800U && value <= 0xDFFFU)) {
    return false;
  }
  consumed = length;
  codepoint = value;
  return true;
}

}  // namespace

DecodedText decode_utf8(std::string_view text) {
  DecodedText result;
  result.codepoints.reserve(text.size());
  result.offsets.reserve(text.size() + 1);
  const auto* bytes = reinterpret_cast<const unsigned char*>(text.data());
  std::size_t position = 0;
  while (position < text.size()) {
    std::size_t consumed = 0;
    char32_t codepoint = 0;
    if (!decode_one(bytes + position, text.size() - position, consumed, codepoint)) {
      throw Error(ErrorCode::tokenizer_error,
                  "input is not valid UTF-8 at byte offset " + std::to_string(position));
    }
    result.codepoints.push_back(codepoint);
    result.offsets.push_back(position);
    position += consumed;
  }
  result.offsets.push_back(text.size());
  return result;
}

void append_utf8(std::string& out, char32_t codepoint) {
  if (codepoint <= 0x7FU) {
    out.push_back(static_cast<char>(codepoint));
  } else if (codepoint <= 0x7FFU) {
    out.push_back(static_cast<char>(0xC0U | (codepoint >> 6U)));
    out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
  } else if (codepoint <= 0xFFFFU) {
    out.push_back(static_cast<char>(0xE0U | (codepoint >> 12U)));
    out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
  } else {
    out.push_back(static_cast<char>(0xF0U | (codepoint >> 18U)));
    out.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
  }
}

std::string Utf8StreamDecoder::push(std::string_view bytes) {
  pending_.append(bytes);
  std::string output;
  const auto* data = reinterpret_cast<const unsigned char*>(pending_.data());
  std::size_t position = 0;
  while (position < pending_.size()) {
    std::size_t consumed = 0;
    char32_t codepoint = 0;
    if (!decode_one(data + position, pending_.size() - position, consumed, codepoint)) {
      const bool incomplete =
          ((data[position] & 0xE0U) == 0xC0U && pending_.size() - position < 2) ||
          ((data[position] & 0xF0U) == 0xE0U && pending_.size() - position < 3) ||
          ((data[position] & 0xF8U) == 0xF0U && pending_.size() - position < 4);
      if (incomplete) {
        break;
      }
      append_utf8(output, kReplacementCharacter);
      ++position;
      continue;
    }
    output.append(pending_, position, consumed);
    position += consumed;
  }
  pending_.erase(0, position);
  return output;
}

std::string Utf8StreamDecoder::flush() {
  std::string output;
  if (!pending_.empty()) {
    append_utf8(output, kReplacementCharacter);
    pending_.clear();
  }
  return output;
}

}  // namespace kasalix::tokenizer
