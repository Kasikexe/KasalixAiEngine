#pragma once

#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "common/error.h"

namespace kasalix::test {

struct Case {
  std::string suite;
  std::string name;
  std::function<void()> fn;
};

std::vector<Case>& registry();

struct Registrar {
  Registrar(std::string suite, std::string name, std::function<void()> fn);
};

struct Failure {
  std::string message;
};

[[noreturn]] void fail(const std::string& message, const char* file, int line);

std::filesystem::path fixture_path(std::string_view relative);
std::string read_text_file(const std::filesystem::path& path);
std::vector<std::uint8_t> read_binary_file(const std::filesystem::path& path);
std::string hex_decode(std::string_view hex);

struct Near {
  double actual;
  double expected;
  double tolerance;
};

std::ostream& operator<<(std::ostream& out, const Near& value);

std::string stringify(const std::vector<std::int32_t>& values);

template <typename T>
std::string stringify(const T& value) {
  std::ostringstream out;
  out << value;
  return out.str();
}

}  // namespace kasalix::test

#define KASALIX_TEST_CASE(suite_name, case_name)                                  \
  static void kasalix_test_##suite_name##_##case_name();                          \
  static ::kasalix::test::Registrar kasalix_registrar_##suite_name##_##case_name( \
      #suite_name, #case_name, kasalix_test_##suite_name##_##case_name);          \
  static void kasalix_test_##suite_name##_##case_name()

#define CHECK(condition)                                                      \
  do {                                                                        \
    if (!(condition)) {                                                       \
      ::kasalix::test::fail("CHECK failed: " #condition, __FILE__, __LINE__); \
    }                                                                         \
  } while (0)

#define CHECK_EQ(actual, expected)                                                             \
  do {                                                                                         \
    const auto kasalix_actual = (actual);                                                      \
    const auto kasalix_expected = (expected);                                                  \
    if (!(kasalix_actual == kasalix_expected)) {                                               \
      ::kasalix::test::fail("CHECK_EQ failed: " #actual " == " #expected " (actual '" +        \
                                ::kasalix::test::stringify(kasalix_actual) + "', expected '" + \
                                ::kasalix::test::stringify(kasalix_expected) + "')",           \
                            __FILE__, __LINE__);                                               \
    }                                                                                          \
  } while (0)

#define CHECK_NEAR(actual, expected, tolerance)                                                 \
  do {                                                                                          \
    const double kasalix_actual = static_cast<double>(actual);                                  \
    const double kasalix_expected = static_cast<double>(expected);                              \
    const double kasalix_tolerance = static_cast<double>(tolerance);                            \
    if (!(std::fabs(kasalix_actual - kasalix_expected) <= kasalix_tolerance)) {                 \
      std::ostringstream kasalix_message;                                                       \
      kasalix_message << "CHECK_NEAR failed: " << #actual << " ~= " << #expected << " (actual " \
                      << kasalix_actual << ", expected " << kasalix_expected << ", tolerance "  \
                      << kasalix_tolerance << ")";                                              \
      ::kasalix::test::fail(kasalix_message.str(), __FILE__, __LINE__);                         \
    }                                                                                           \
  } while (0)

#define CHECK_THROWS_CODE(expression, expected_code)                                           \
  do {                                                                                         \
    bool kasalix_threw = false;                                                                \
    try {                                                                                      \
      (void)(expression);                                                                      \
    } catch (const ::kasalix::Error& kasalix_error) {                                          \
      kasalix_threw = true;                                                                    \
      if (kasalix_error.code() != (expected_code)) {                                           \
        std::ostringstream kasalix_message;                                                    \
        kasalix_message << "wrong error code: expected "                                       \
                        << ::kasalix::error_code_name(expected_code) << ", got "               \
                        << ::kasalix::error_code_name(kasalix_error.code()) << " ("            \
                        << kasalix_error.what() << ")";                                        \
        ::kasalix::test::fail(kasalix_message.str(), __FILE__, __LINE__);                      \
      }                                                                                        \
    } catch (const std::exception& kasalix_error) {                                            \
      ::kasalix::test::fail(std::string("unexpected exception type: ") + kasalix_error.what(), \
                            __FILE__, __LINE__);                                               \
    }                                                                                          \
    if (!kasalix_threw) {                                                                      \
      ::kasalix::test::fail("expected an exception, none was thrown", __FILE__, __LINE__);     \
    }                                                                                          \
  } while (0)
