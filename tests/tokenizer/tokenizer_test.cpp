#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "harness.h"
#include "model/gguf.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/utf8.h"

namespace {

using kasalix::ErrorCode;
using kasalix::tokenizer::Tokenizer;

Tokenizer load_fixture_tokenizer() {
  const auto file =
      kasalix::model::GgufFile::open(kasalix::test::fixture_path("tiny-llama/tiny-llama.gguf"));
  return Tokenizer::from_gguf(file, 274);
}

std::vector<std::int32_t> parse_ids(const std::string& text) {
  std::vector<std::int32_t> ids;
  if (text.empty()) {
    return ids;
  }
  std::istringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    std::istringstream value(item);
    std::int32_t id = -1;
    value >> id;
    if (!value) {
      kasalix::test::fail("invalid id list in fixture: '" + text + "'", __FILE__, __LINE__);
    }
    ids.push_back(id);
  }
  return ids;
}

}  // namespace

KASALIX_TEST_CASE(tokenizer, metadata_and_specials) {
  const Tokenizer tokenizer = load_fixture_tokenizer();
  CHECK_EQ(tokenizer.vocab_size(), 274);
  CHECK_EQ(tokenizer.eos_token_id(), 258);
  CHECK_EQ(tokenizer.bos_token_id(), 257);
  CHECK(!tokenizer.add_bos_token());
  CHECK(tokenizer.is_control(257));
  CHECK(tokenizer.is_control(258));
  CHECK(!tokenizer.is_control(0));
  CHECK(tokenizer.token_id("<|im_start|>").has_value());
  CHECK_EQ(*tokenizer.token_id("<|im_start|>"), 257);
  CHECK(!tokenizer.token_id("this-token-does-not-exist").has_value());
}

KASALIX_TEST_CASE(tokenizer, known_answer_cases) {
  const Tokenizer tokenizer = load_fixture_tokenizer();
  const std::string fixture =
      kasalix::test::read_text_file(kasalix::test::fixture_path("tiny-llama/tokenizer_cases.txt"));
  std::istringstream stream(fixture);
  std::string line;
  std::size_t checked = 0;
  while (std::getline(stream, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty() || line[0] == '#') {
      continue;
    }
    const std::size_t separator = line.find(' ');
    CHECK(separator != std::string::npos);
    const std::string text = kasalix::test::hex_decode(line.substr(0, separator));
    std::string id_text = line.substr(separator + 1);
    while (!id_text.empty() && id_text.front() == ' ') {
      id_text.erase(id_text.begin());
    }
    const std::vector<std::int32_t> expected = parse_ids(id_text);
    CHECK_EQ(tokenizer.encode(text), expected);
    CHECK_EQ(tokenizer.decode(expected), text);
    ++checked;
  }
  CHECK(checked >= 10);
}

KASALIX_TEST_CASE(tokenizer, merges_are_applied) {
  const Tokenizer tokenizer = load_fixture_tokenizer();
  // "hello" is a merged token in the fixture vocabulary (id 262).
  const std::vector<std::int32_t> ids = tokenizer.encode("hello");
  CHECK_EQ(ids.size(), static_cast<std::size_t>(1));
  if (!ids.empty()) {
    CHECK_EQ(ids.front(), 262);
  }
}

KASALIX_TEST_CASE(tokenizer, control_tokens_are_not_parsed_from_text) {
  const Tokenizer tokenizer = load_fixture_tokenizer();
  const std::vector<std::int32_t> ids = tokenizer.encode("<|im_start|>");
  for (const std::int32_t id : ids) {
    CHECK(id != 257);
  }
  CHECK_EQ(tokenizer.decode(ids), std::string("<|im_start|>"));
  CHECK_EQ(tokenizer.decode({257}), std::string());
  CHECK_EQ(tokenizer.decode({257}, true), std::string("<|im_start|>"));
}

KASALIX_TEST_CASE(tokenizer, rejects_invalid_utf8) {
  const Tokenizer tokenizer = load_fixture_tokenizer();
  CHECK_THROWS_CODE(tokenizer.encode(std::string("\xFF", 1)), ErrorCode::tokenizer_error);
  CHECK_THROWS_CODE(tokenizer.encode(std::string("\xC3", 1)), ErrorCode::tokenizer_error);
  CHECK_THROWS_CODE(tokenizer.decode({9999}), ErrorCode::tokenizer_error);
}

KASALIX_TEST_CASE(tokenizer, utf8_stream_handles_split_sequences) {
  kasalix::tokenizer::Utf8StreamDecoder decoder;
  const std::string bytes = "\xC3\xA9";  // "é"
  CHECK_EQ(decoder.push(bytes.substr(0, 1)), std::string());
  CHECK_EQ(decoder.push(bytes.substr(1, 1)), std::string("é"));
  CHECK_EQ(decoder.push("ok"), std::string("ok"));

  kasalix::tokenizer::Utf8StreamDecoder broken;
  CHECK_EQ(broken.push(std::string("\xC3", 1)), std::string());
  CHECK_EQ(broken.flush(), std::string("\xEF\xBF\xBD"));
}

KASALIX_TEST_CASE(tokenizer, rejects_non_gpt2_vocabulary) {
  Tokenizer::Parts parts;
  parts.tokens = {"a", "b", "c"};
  parts.merges = {"a b"};
  parts.eos_token_id = 1;
  CHECK_THROWS_CODE(Tokenizer::from_parts(parts), ErrorCode::tokenizer_error);

  Tokenizer::Parts duplicate;
  duplicate.tokens = {"x", "x"};
  duplicate.eos_token_id = 0;
  CHECK_THROWS_CODE(Tokenizer::from_parts(duplicate), ErrorCode::tokenizer_error);

  Tokenizer::Parts bad_merge;
  bad_merge.tokens = {"<|endoftext|>"};
  bad_merge.merges = {"not-a-pair"};
  bad_merge.eos_token_id = 0;
  CHECK_THROWS_CODE(Tokenizer::from_parts(bad_merge), ErrorCode::tokenizer_error);
}
