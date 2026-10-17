#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "harness.h"

#ifndef KASALIX_FIXTURES_DIR
#define KASALIX_FIXTURES_DIR "tests/fixtures"
#endif

namespace kasalix::test {
namespace {

std::string normalize_hex(std::string_view hex) {
  std::string digits;
  digits.reserve(hex.size());
  for (const char c : hex) {
    if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
      digits.push_back(c);
    }
  }
  return digits;
}

int hex_value(char c) {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return c - 'a' + 10;
  }
  if (c >= 'A' && c <= 'F') {
    return c - 'A' + 10;
  }
  return -1;
}

}  // namespace

std::vector<Case>& registry() {
  static std::vector<Case> cases;
  return cases;
}

Registrar::Registrar(std::string suite, std::string name, std::function<void()> fn) {
  registry().push_back(Case{std::move(suite), std::move(name), std::move(fn)});
}

void fail(const std::string& message, const char* file, int line) {
  throw Failure{std::string(file) + ":" + std::to_string(line) + ": " + message};
}

std::filesystem::path fixture_path(std::string_view relative) {
  return std::filesystem::path(KASALIX_FIXTURES_DIR) / std::filesystem::path(relative);
}

std::string read_text_file(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    fail("cannot open fixture '" + path.string() + "'", __FILE__, __LINE__);
  }
  std::ostringstream buffer;
  buffer << stream.rdbuf();
  return buffer.str();
}

std::vector<std::uint8_t> read_binary_file(const std::filesystem::path& path) {
  const std::string bytes = read_text_file(path);
  return std::vector<std::uint8_t>(bytes.begin(), bytes.end());
}

std::string hex_decode(std::string_view hex) {
  const std::string digits = normalize_hex(hex);
  if (digits.size() % 2 != 0) {
    fail("hex string has an odd number of digits", __FILE__, __LINE__);
  }
  std::string bytes;
  bytes.reserve(digits.size() / 2);
  for (std::size_t i = 0; i < digits.size(); i += 2) {
    const int high = hex_value(digits[i]);
    const int low = hex_value(digits[i + 1]);
    if (high < 0 || low < 0) {
      fail("invalid hex string", __FILE__, __LINE__);
    }
    bytes.push_back(static_cast<char>((high << 4) | low));
  }
  return bytes;
}

std::ostream& operator<<(std::ostream& out, const Near& value) {
  out << value.actual << " ~= " << value.expected << " (tol " << value.tolerance << ")";
  return out;
}

std::string stringify(const std::vector<std::int32_t>& values) {
  std::ostringstream out;
  out << "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      out << ", ";
    }
    out << values[i];
  }
  out << "]";
  return out.str();
}

}  // namespace kasalix::test

int main() {
  int passed = 0;
  int failed = 0;
  for (const kasalix::test::Case& test_case : kasalix::test::registry()) {
    try {
      test_case.fn();
      ++passed;
      std::cout << "[PASS] " << test_case.suite << "." << test_case.name << "\n";
    } catch (const kasalix::test::Failure& failure) {
      ++failed;
      std::cout << "[FAIL] " << test_case.suite << "." << test_case.name << ": " << failure.message
                << "\n";
    } catch (const kasalix::Error& error) {
      ++failed;
      std::cout << "[FAIL] " << test_case.suite << "." << test_case.name << ": unexpected Error("
                << kasalix::error_code_name(error.code()) << "): " << error.what() << "\n";
    } catch (const std::exception& error) {
      ++failed;
      std::cout << "[FAIL] " << test_case.suite << "." << test_case.name
                << ": unexpected exception: " << error.what() << "\n";
    }
  }
  std::cout << "\n"
            << passed << " passed, " << failed << " failed, " << kasalix::test::registry().size()
            << " total\n";
  return failed == 0 ? 0 : 1;
}
