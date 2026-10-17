#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace kasalix::tokenizer {

// Byte offset of each decoded code point, plus the total text length at the end.
struct DecodedText {
  std::vector<char32_t> codepoints;
  std::vector<std::size_t> offsets;
};

// Throws Error(tokenizer_error) for malformed UTF-8. The tokenizer has no byte
// fallback for invalid input: silently replacing characters would hide errors.
DecodedText decode_utf8(std::string_view text);

void append_utf8(std::string& out, char32_t codepoint);

// Converts arbitrary bytes into valid UTF-8. Incomplete sequences at the end are
// kept until more data arrives; invalid bytes become U+FFFD.
class Utf8StreamDecoder {
 public:
  std::string push(std::string_view bytes);
  std::string flush();

 private:
  std::string pending_;
};

}  // namespace kasalix::tokenizer
