#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace kasalix::json {

// Strict JSON reader for API request bodies (2.0.0). `json.h` writes JSON; this
// parses it. The parser rejects malformed documents with ErrorCode::invalid_request
// and a byte offset, enforces a nesting-depth limit, rejects duplicate object keys
// and control characters inside strings, and decodes \uXXXX escapes (including
// surrogate pairs) into UTF-8.
//
// A parsed document is a Value tree. Accessors throw invalid_request when asked for
// the wrong type, so a handler cannot accidentally treat a string as a number.
class Value {
 public:
  enum class Type { null, boolean, number, string, array, object };

  using Member = std::pair<std::string, Value>;

  Type type() const noexcept { return type_; }
  bool is_null() const noexcept { return type_ == Type::null; }
  bool is_object() const noexcept { return type_ == Type::object; }
  bool is_array() const noexcept { return type_ == Type::array; }
  bool is_string() const noexcept { return type_ == Type::string; }
  bool is_number() const noexcept { return type_ == Type::number; }

  // Object lookup: nullptr when the key is absent or the value is not an object.
  const Value* find(std::string_view key) const noexcept;

  const std::vector<Value>& items() const;     // throws unless array
  const std::vector<Member>& members() const;  // throws unless object
  std::size_t size() const;                    // array/object length
  const Value& at(std::size_t index) const;    // throws unless array

  std::string as_string() const;  // throws unless string
  std::int64_t as_int() const;    // throws unless an integer number
  double as_double() const;       // throws unless number
  bool as_bool() const;           // throws unless boolean

  // Convenience: optional field with a default when absent. Wrong types still throw.
  std::string string_or(std::string_view key, std::string fallback) const;
  std::int64_t int_or(std::string_view key, std::int64_t fallback) const;
  double double_or(std::string_view key, double fallback) const;
  bool bool_or(std::string_view key, bool fallback) const;

 private:
  friend class Parser;
  Type type_ = Type::null;
  bool boolean_ = false;
  bool is_integer_ = false;
  double number_ = 0.0;
  std::int64_t integer_ = 0;
  std::string string_;
  std::vector<Value> array_;
  std::vector<Member> object_;
};

// Parses one complete JSON document. Throws Error(ErrorCode::invalid_request) with a
// byte offset on any syntax, encoding or depth violation, or trailing content.
// `max_depth` bounds nesting (default 32); request bodies themselves must be size
// limited by the caller.
Value parse(std::string_view text, std::size_t max_depth = 32);

}  // namespace kasalix::json
