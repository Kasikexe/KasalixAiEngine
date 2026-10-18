#include <string>
#include <vector>

#include "common/json.h"
#include "common/json_reader.h"
#include "harness.h"

namespace {

using kasalix::json::parse;
using kasalix::json::Value;

void expect_invalid(const std::string& text, const char* what, const char* file, int line) {
  try {
    parse(text);
  } catch (const kasalix::Error& error) {
    if (error.code() != kasalix::ErrorCode::invalid_request) {
      kasalix::test::fail(std::string(what) + ": expected invalid_request, got " +
                              std::string(kasalix::error_code_name(error.code())),
                          file, line);
    }
    return;
  }
  kasalix::test::fail(std::string(what) + ": expected a parse failure for " + text, file, line);
}

}  // namespace

#define EXPECT_INVALID(text, what) expect_invalid((text), (what), __FILE__, __LINE__)

KASALIX_TEST_CASE(json_reader, parses_scalars) {
  CHECK(parse("null").is_null());
  CHECK_EQ(parse("true").as_bool(), true);
  CHECK_EQ(parse("false").as_bool(), false);
  CHECK_EQ(parse("-12").as_int(), static_cast<std::int64_t>(-12));
  CHECK_NEAR(parse("3.5").as_double(), 3.5, 1e-12);
  CHECK_NEAR(parse("1e3").as_double(), 1000.0, 1e-9);
  CHECK_EQ(parse("\"hi\\n\"").as_string(), std::string("hi\n"));
  CHECK_EQ(parse("  42  ").as_int(), static_cast<std::int64_t>(42));
}

KASALIX_TEST_CASE(json_reader, decodes_escapes_and_surrogate_pairs) {
  CHECK_EQ(parse("\"\\u00e9\"").as_string(), std::string("\xc3\xa9"));
  CHECK_EQ(parse("\"\\u0041b\"").as_string(), std::string("Ab"));
  // U+1F600 GRINNING FACE as a UTF-16 surrogate pair.
  CHECK_EQ(parse("\"\\ud83d\\ude00\"").as_string(), std::string("\xf0\x9f\x98\x80"));
  CHECK_EQ(parse("\"a\\\\b\\/c\"").as_string(), std::string("a\\b/c"));
}

KASALIX_TEST_CASE(json_reader, reads_objects_and_arrays) {
  const Value document = parse("{\"a\": [1, 2, {\"b\": \"c\"}], \"n\": 7}");
  CHECK(document.is_object());
  CHECK_EQ(document.size(), static_cast<std::size_t>(2));
  const Value* array = document.find("a");
  CHECK(array != nullptr && array->is_array());
  CHECK_EQ(array->size(), static_cast<std::size_t>(3));
  CHECK_EQ(array->at(0).as_int(), static_cast<std::int64_t>(1));
  CHECK_EQ(array->at(2).find("b")->as_string(), std::string("c"));
  CHECK(document.find("missing") == nullptr);
  CHECK_EQ(document.string_or("missing", "fallback"), std::string("fallback"));
  CHECK_EQ(document.int_or("n", 0), static_cast<std::int64_t>(7));
  CHECK_EQ(document.int_or("missing", 5), static_cast<std::int64_t>(5));
  CHECK_EQ(document.bool_or("missing", true), true);

  const Value empty = parse("{}");
  CHECK(empty.is_object());
  CHECK_EQ(empty.size(), static_cast<std::size_t>(0));
  CHECK_EQ(parse("[]").size(), static_cast<std::size_t>(0));
}

KASALIX_TEST_CASE(json_reader, accessors_reject_wrong_types) {
  const Value number = parse("3.5");
  CHECK_THROWS_CODE(number.as_int(), kasalix::ErrorCode::invalid_request);
  CHECK_THROWS_CODE(number.as_string(), kasalix::ErrorCode::invalid_request);
  const Value text = parse("\"x\"");
  CHECK_THROWS_CODE(text.as_int(), kasalix::ErrorCode::invalid_request);
  CHECK_THROWS_CODE(text.as_bool(), kasalix::ErrorCode::invalid_request);
  CHECK_THROWS_CODE(text.items(), kasalix::ErrorCode::invalid_request);
  CHECK_THROWS_CODE(parse("{}").at(0), kasalix::ErrorCode::invalid_request);
  CHECK_THROWS_CODE(parse("[1]").at(4), kasalix::ErrorCode::invalid_request);
}

KASALIX_TEST_CASE(json_reader, rejects_malformed_documents) {
  EXPECT_INVALID("", "empty body");
  EXPECT_INVALID("   ", "blank body");
  EXPECT_INVALID("{", "unterminated object");
  EXPECT_INVALID("[1,]", "trailing comma");
  EXPECT_INVALID("{\"a\":1,}", "trailing comma in object");
  EXPECT_INVALID("{\"a\":1 \"b\":2}", "missing comma");
  EXPECT_INVALID("{\"a\" 1}", "missing colon");
  EXPECT_INVALID("{1: 2}", "non-string key");
  EXPECT_INVALID("tru", "broken literal");
  EXPECT_INVALID("01", "leading zero");
  EXPECT_INVALID("1.", "dangling fraction");
  EXPECT_INVALID("-", "dangling minus");
  EXPECT_INVALID("1e", "dangling exponent");
  EXPECT_INVALID("\"unterminated", "unterminated string");
  EXPECT_INVALID("\"a\\qb\"", "unknown escape");
  EXPECT_INVALID("\"line\nfeed\"", "raw control character");
  EXPECT_INVALID("\"\\ud800\"", "lone high surrogate");
  EXPECT_INVALID("\"\\udc00\"", "lone low surrogate");
  EXPECT_INVALID("1 2", "trailing content");
  EXPECT_INVALID("{\"a\":1,\"a\":2}", "duplicate object key");
  EXPECT_INVALID("9223372036854775808", "int64 overflow");
  EXPECT_INVALID("1e400", "non-finite number");
}

KASALIX_TEST_CASE(json_reader, enforces_nesting_depth) {
  std::string deep;
  for (int i = 0; i < 40; ++i) {
    deep.push_back('[');
  }
  for (int i = 0; i < 40; ++i) {
    deep.push_back(']');
  }
  CHECK_THROWS_CODE(parse(deep, 32), kasalix::ErrorCode::invalid_request);
  CHECK_THROWS_CODE(parse(deep), kasalix::ErrorCode::invalid_request);  // default limit
}

KASALIX_TEST_CASE(json_reader, round_trips_the_json_writer) {
  const std::vector<std::string> values = {
      "plain",
      "with \"quotes\" and \\ backslash",
      "tab\tnewline\nreturn\r",
      "\x01\x1f control bytes",
      "unicode: caf\xc3\xa9 \xf0\x9f\x98\x80 \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e",
      "",
  };
  for (const std::string& value : values) {
    const std::string encoded = kasalix::json::quote(value);
    CHECK_EQ(parse(encoded).as_string(), value);
  }
}
