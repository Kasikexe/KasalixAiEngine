#include "common/json_reader.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>

#include "common/error.h"

namespace kasalix::json {
namespace {

[[noreturn]] void fail(const std::string& what, std::size_t offset) {
  throw Error(ErrorCode::invalid_request,
              "invalid JSON: " + what + " at byte " + std::to_string(offset));
}

const char* type_name(Value::Type type) {
  switch (type) {
    case Value::Type::null:
      return "null";
    case Value::Type::boolean:
      return "boolean";
    case Value::Type::number:
      return "number";
    case Value::Type::string:
      return "string";
    case Value::Type::array:
      return "array";
    case Value::Type::object:
      return "object";
  }
  return "value";
}

void append_utf8(std::string& out, std::uint32_t code_point) {
  if (code_point <= 0x7FU) {
    out.push_back(static_cast<char>(code_point));
  } else if (code_point <= 0x7FFU) {
    out.push_back(static_cast<char>(0xC0U | (code_point >> 6U)));
    out.push_back(static_cast<char>(0x80U | (code_point & 0x3FU)));
  } else if (code_point <= 0xFFFFU) {
    out.push_back(static_cast<char>(0xE0U | (code_point >> 12U)));
    out.push_back(static_cast<char>(0x80U | ((code_point >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (code_point & 0x3FU)));
  } else {
    out.push_back(static_cast<char>(0xF0U | (code_point >> 18U)));
    out.push_back(static_cast<char>(0x80U | ((code_point >> 12U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | ((code_point >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (code_point & 0x3FU)));
  }
}

}  // namespace

class Parser {
 public:
  Parser(std::string_view text, std::size_t max_depth) : text_(text), max_depth_(max_depth) {}

  Value document() {
    skip_ws();
    Value value = parse_value(0);
    skip_ws();
    if (position_ != text_.size()) {
      fail("unexpected trailing content", position_);
    }
    return value;
  }

 private:
  static bool is_digit(char c) { return c >= '0' && c <= '9'; }

  void skip_ws() {
    while (position_ < text_.size()) {
      const char c = text_[position_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++position_;
      } else {
        break;
      }
    }
  }

  char take() {
    if (position_ >= text_.size()) {
      fail("unexpected end of input", position_);
    }
    return text_[position_++];
  }

  bool consume_literal(std::string_view literal) {
    if (text_.substr(position_, literal.size()) != literal) {
      return false;
    }
    position_ += literal.size();
    return true;
  }

  std::uint32_t parse_hex4() {
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = take();
      value <<= 4U;
      if (c >= '0' && c <= '9') {
        value |= static_cast<std::uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        value |= static_cast<std::uint32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        value |= static_cast<std::uint32_t>(c - 'A' + 10);
      } else {
        fail(std::string("\\u escape needs four hex digits, got '") + c + "'", position_ - 1);
      }
    }
    return value;
  }

  std::string parse_string() {
    std::string out;
    while (true) {
      const char c = take();
      if (c == '"') {
        return out;
      }
      if (static_cast<unsigned char>(c) < 0x20U) {
        fail("unescaped control character in string", position_ - 1);
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      const char escape = take();
      switch (escape) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          std::uint32_t code_point = parse_hex4();
          if (code_point >= 0xD800U && code_point <= 0xDBFFU) {
            if (take() != '\\' || take() != 'u') {
              fail("high surrogate must be followed by a low surrogate", position_ - 1);
            }
            const std::uint32_t low = parse_hex4();
            if (low < 0xDC00U || low > 0xDFFFU) {
              fail("expected a low surrogate after a high surrogate", position_ - 5);
            }
            code_point = 0x10000U + ((code_point - 0xD800U) << 10U) + (low - 0xDC00U);
          } else if (code_point >= 0xDC00U && code_point <= 0xDFFFU) {
            fail("unexpected low surrogate", position_ - 5);
          }
          append_utf8(out, code_point);
          break;
        }
        default:
          fail(std::string("unknown escape '\\") + escape + "'", position_ - 1);
      }
    }
  }

  Value parse_number() {
    const std::size_t start = position_;
    if (position_ < text_.size() && text_[position_] == '-') {
      ++position_;
    }
    if (position_ >= text_.size() || !is_digit(text_[position_])) {
      fail("malformed number", start);
    }
    if (text_[position_] == '0') {
      ++position_;
      if (position_ < text_.size() && is_digit(text_[position_])) {
        fail("leading zeros are not allowed in a number", position_);
      }
    } else {
      while (position_ < text_.size() && is_digit(text_[position_])) {
        ++position_;
      }
    }
    bool is_integer = true;
    if (position_ < text_.size() && text_[position_] == '.') {
      is_integer = false;
      ++position_;
      if (position_ >= text_.size() || !is_digit(text_[position_])) {
        fail("a fraction needs at least one digit", position_);
      }
      while (position_ < text_.size() && is_digit(text_[position_])) {
        ++position_;
      }
    }
    if (position_ < text_.size() && (text_[position_] == 'e' || text_[position_] == 'E')) {
      is_integer = false;
      ++position_;
      if (position_ < text_.size() && (text_[position_] == '+' || text_[position_] == '-')) {
        ++position_;
      }
      if (position_ >= text_.size() || !is_digit(text_[position_])) {
        fail("an exponent needs at least one digit", position_);
      }
      while (position_ < text_.size() && is_digit(text_[position_])) {
        ++position_;
      }
    }

    const std::string literal(text_.substr(start, position_ - start));
    Value value;
    value.type_ = Value::Type::number;
    if (is_integer) {
      errno = 0;
      char* end = nullptr;
      const long long parsed = std::strtoll(literal.c_str(), &end, 10);
      if (errno == ERANGE || end == nullptr || *end != '\0') {
        fail("integer out of range for a 64-bit signed value", start);
      }
      value.is_integer_ = true;
      value.integer_ = static_cast<std::int64_t>(parsed);
      value.number_ = static_cast<double>(value.integer_);
    } else {
      errno = 0;
      char* end = nullptr;
      const double parsed = std::strtod(literal.c_str(), &end);
      if (end == nullptr || *end != '\0' || !std::isfinite(parsed)) {
        fail("number is not a finite value", start);
      }
      value.number_ = parsed;
    }
    return value;
  }

  Value parse_array(std::size_t depth) {
    Value value;
    value.type_ = Value::Type::array;
    skip_ws();
    if (position_ < text_.size() && text_[position_] == ']') {
      ++position_;
      return value;
    }
    while (true) {
      skip_ws();
      value.array_.push_back(parse_value(depth + 1));
      skip_ws();
      const char c = take();
      if (c == ']') {
        return value;
      }
      if (c != ',') {
        fail("expected ',' or ']' in array", position_ - 1);
      }
    }
  }

  Value parse_object(std::size_t depth) {
    Value value;
    value.type_ = Value::Type::object;
    skip_ws();
    if (position_ < text_.size() && text_[position_] == '}') {
      ++position_;
      return value;
    }
    while (true) {
      skip_ws();
      if (position_ >= text_.size() || text_[position_] != '"') {
        fail("object keys must be strings", position_);
      }
      ++position_;
      std::string key = parse_string();
      skip_ws();
      if (take() != ':') {
        fail("expected ':' after an object key", position_ - 1);
      }
      skip_ws();
      Value member = parse_value(depth + 1);
      for (const auto& existing : value.object_) {
        if (existing.first == key) {
          fail("duplicate object key \"" + key + "\"", position_);
        }
      }
      value.object_.emplace_back(std::move(key), std::move(member));
      skip_ws();
      const char c = take();
      if (c == '}') {
        return value;
      }
      if (c != ',') {
        fail("expected ',' or '}' in object", position_ - 1);
      }
    }
  }

  Value parse_value(std::size_t depth) {
    if (depth > max_depth_) {
      fail("nesting deeper than " + std::to_string(max_depth_) + " levels", position_);
    }
    if (position_ >= text_.size()) {
      fail("unexpected end of input", position_);
    }
    const char c = text_[position_];
    if (c == '{') {
      ++position_;
      return parse_object(depth);
    }
    if (c == '[') {
      ++position_;
      return parse_array(depth);
    }
    if (c == '"') {
      ++position_;
      Value value;
      value.type_ = Value::Type::string;
      value.string_ = parse_string();
      return value;
    }
    if (c == '-' || is_digit(c)) {
      return parse_number();
    }
    if (consume_literal("true")) {
      Value value;
      value.type_ = Value::Type::boolean;
      value.boolean_ = true;
      return value;
    }
    if (consume_literal("false")) {
      Value value;
      value.type_ = Value::Type::boolean;
      value.boolean_ = false;
      return value;
    }
    if (consume_literal("null")) {
      Value value;
      value.type_ = Value::Type::null;
      return value;
    }
    fail(std::string("unexpected character '") + c + "'", position_);
  }

  std::string_view text_;
  std::size_t max_depth_;
  std::size_t position_ = 0;
};

Value parse(std::string_view text, std::size_t max_depth) {
  if (text.empty()) {
    throw Error(ErrorCode::invalid_request, "invalid JSON: empty request body");
  }
  Parser parser(text, max_depth);
  return parser.document();
}

const Value* Value::find(std::string_view key) const noexcept {
  if (type_ != Type::object) {
    return nullptr;
  }
  for (const auto& member : object_) {
    if (member.first == key) {
      return &member.second;
    }
  }
  return nullptr;
}

const std::vector<Value>& Value::items() const {
  if (type_ != Type::array) {
    throw Error(ErrorCode::invalid_request,
                std::string("expected a JSON array, got a ") + type_name(type_));
  }
  return array_;
}

const std::vector<Value::Member>& Value::members() const {
  if (type_ != Type::object) {
    throw Error(ErrorCode::invalid_request,
                std::string("expected a JSON object, got a ") + type_name(type_));
  }
  return object_;
}

std::size_t Value::size() const {
  if (type_ == Type::array) {
    return array_.size();
  }
  if (type_ == Type::object) {
    return object_.size();
  }
  throw Error(ErrorCode::invalid_request,
              std::string("expected an array or object, got a ") + type_name(type_));
}

const Value& Value::at(std::size_t index) const {
  if (type_ != Type::array) {
    throw Error(ErrorCode::invalid_request,
                std::string("expected a JSON array, got a ") + type_name(type_));
  }
  if (index >= array_.size()) {
    throw Error(ErrorCode::invalid_request, "array index " + std::to_string(index) +
                                                " is out of range (size " +
                                                std::to_string(array_.size()) + ")");
  }
  return array_[index];
}

std::string Value::as_string() const {
  if (type_ != Type::string) {
    throw Error(ErrorCode::invalid_request,
                std::string("expected a JSON string, got a ") + type_name(type_));
  }
  return string_;
}

std::int64_t Value::as_int() const {
  if (type_ != Type::number || !is_integer_) {
    if (type_ == Type::number) {
      throw Error(ErrorCode::invalid_request,
                  "expected an integer, got the number " + std::to_string(number_));
    }
    throw Error(ErrorCode::invalid_request,
                std::string("expected an integer, got a ") + type_name(type_));
  }
  return integer_;
}

double Value::as_double() const {
  if (type_ != Type::number) {
    throw Error(ErrorCode::invalid_request,
                std::string("expected a JSON number, got a ") + type_name(type_));
  }
  return number_;
}

bool Value::as_bool() const {
  if (type_ != Type::boolean) {
    throw Error(ErrorCode::invalid_request,
                std::string("expected a JSON boolean, got a ") + type_name(type_));
  }
  return boolean_;
}

std::string Value::string_or(std::string_view key, std::string fallback) const {
  const Value* member = find(key);
  return member == nullptr ? std::move(fallback) : member->as_string();
}

std::int64_t Value::int_or(std::string_view key, std::int64_t fallback) const {
  const Value* member = find(key);
  return member == nullptr ? fallback : member->as_int();
}

double Value::double_or(std::string_view key, double fallback) const {
  const Value* member = find(key);
  return member == nullptr ? fallback : member->as_double();
}

bool Value::bool_or(std::string_view key, bool fallback) const {
  const Value* member = find(key);
  return member == nullptr ? fallback : member->as_bool();
}

}  // namespace kasalix::json
