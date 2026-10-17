#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "harness.h"
#include "model/prompt.h"
#include "tokenizer/tokenizer.h"

namespace {

using kasalix::tokenizer::Tokenizer;

Tokenizer load_smollm2_tokenizer() {
  const std::string text =
      kasalix::test::read_text_file(kasalix::test::fixture_path("smollm2/tokenizer_fixture.txt"));
  std::istringstream stream(text);
  std::string line;

  Tokenizer::Parts parts;
  std::int32_t bos = -1;
  std::int32_t eos = -1;
  std::vector<std::string> merges;
  std::int32_t next_id = 0;

  while (std::getline(stream, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream fields(line);
    std::string kind;
    fields >> kind;
    if (kind == "PRE") {
      fields >> parts.pre_tokenizer;
    } else if (kind == "BOS") {
      fields >> bos;
    } else if (kind == "EOS") {
      fields >> eos;
    } else if (kind == "ADD_BOS") {
      int value = 0;
      fields >> value;
      parts.add_bos_token = value != 0;
    } else if (kind == "V") {
      std::int32_t id = 0;
      std::uint32_t type = 1;
      std::string hex;
      fields >> id >> type >> hex;
      if (id != next_id) {
        kasalix::test::fail("tokenizer fixture ids are not contiguous", __FILE__, __LINE__);
      }
      ++next_id;
      if (parts.tokens.size() <= static_cast<std::size_t>(id)) {
        parts.tokens.resize(static_cast<std::size_t>(id) + 1);
        parts.token_types.resize(static_cast<std::size_t>(id) + 1);
      }
      parts.tokens[static_cast<std::size_t>(id)] = kasalix::test::hex_decode(hex);
      parts.token_types[static_cast<std::size_t>(id)] = type;
    } else if (kind == "M") {
      std::string hex;
      fields >> hex;
      merges.push_back(kasalix::test::hex_decode(hex));
    } else {
      kasalix::test::fail("unknown tokenizer fixture line: " + line, __FILE__, __LINE__);
    }
  }
  parts.merges = std::move(merges);
  parts.bos_token_id = bos;
  parts.eos_token_id = eos;
  return Tokenizer::from_parts(std::move(parts));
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

KASALIX_TEST_CASE(tokenizer_real, metadata) {
  const Tokenizer tokenizer = load_smollm2_tokenizer();
  CHECK_EQ(tokenizer.vocab_size(), static_cast<std::int64_t>(49152));
  CHECK_EQ(tokenizer.eos_token_id(), 2);
  CHECK_EQ(tokenizer.bos_token_id(), 1);
  CHECK(!tokenizer.add_bos_token());
  CHECK_EQ(tokenizer.pre_tokenizer(), std::string("smollm"));
  CHECK(tokenizer.token_id("<|im_start|>").has_value());
  CHECK_EQ(*tokenizer.token_id("<|im_start|>"), 1);
  CHECK(tokenizer.unrepresentable_byte_count() > 0);
}

KASALIX_TEST_CASE(tokenizer_real, matches_reference_known_answers) {
  const Tokenizer tokenizer = load_smollm2_tokenizer();
  const std::string fixture =
      kasalix::test::read_text_file(kasalix::test::fixture_path("smollm2/tokenizer_cases.txt"));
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
    const std::vector<std::int32_t> actual = tokenizer.encode(text);
    if (actual != expected) {
      kasalix::test::fail("tokenization differs for \"" + text + "\": engine " +
                              kasalix::test::stringify(actual) + ", reference " +
                              kasalix::test::stringify(expected),
                          __FILE__, __LINE__);
    }
    CHECK_EQ(tokenizer.decode(expected), text);
    ++checked;
  }
  CHECK(checked >= 25);
}

KASALIX_TEST_CASE(tokenizer_real, chatml_prompt_matches_reference) {
  const Tokenizer tokenizer = load_smollm2_tokenizer();
  const auto format = kasalix::model::detect_prompt_format(tokenizer);
  CHECK(format.has_value());

  const std::string fixture =
      kasalix::test::read_text_file(kasalix::test::fixture_path("smollm2/chat_prompt_cases.txt"));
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
    const std::size_t first = line.find(' ');
    const std::size_t second = line.find(' ', first + 1);
    CHECK(first != std::string::npos);
    CHECK(second != std::string::npos);
    const std::string system_text = kasalix::test::hex_decode(line.substr(0, first));
    const std::string user_text =
        kasalix::test::hex_decode(line.substr(first + 1, second - first - 1));
    const std::vector<std::int32_t> expected = parse_ids(line.substr(second + 1));

    std::vector<kasalix::model::ChatMessage> messages;
    if (!system_text.empty()) {
      messages.push_back(kasalix::model::ChatMessage{"system", system_text});
    }
    messages.push_back(kasalix::model::ChatMessage{"user", user_text});
    const std::vector<std::int32_t> actual =
        kasalix::model::build_chat_prompt(tokenizer, messages, *format, true);
    CHECK_EQ(actual, expected);
    ++checked;
  }
  CHECK_EQ(checked, static_cast<std::size_t>(4));
}

KASALIX_TEST_CASE(tokenizer_real, special_tokens_are_not_parsed_from_text) {
  const Tokenizer tokenizer = load_smollm2_tokenizer();
  const std::vector<std::int32_t> ids = tokenizer.encode("<|im_end|>");
  CHECK(!ids.empty());
  for (const std::int32_t id : ids) {
    CHECK(id != 2);
  }
  CHECK_EQ(tokenizer.decode(ids), std::string("<|im_end|>"));
}
