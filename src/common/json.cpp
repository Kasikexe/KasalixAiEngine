#include "common/json.h"

#include <cmath>
#include <iomanip>
#include <sstream>

namespace kasalix::json {
namespace {

void append_code_point(std::string& out, std::uint32_t cp) {
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

bool continuation(unsigned char byte) {
  return (byte & 0xC0U) == 0x80U;
}

}  // namespace

std::string quote(std::string_view value) {
  std::string out;
  out.reserve(value.size() + 2);
  out.push_back('"');
  for (std::size_t i = 0; i < value.size();) {
    const auto byte = static_cast<unsigned char>(value[i]);
    if (byte < 0x80U) {
      switch (byte) {
        case '"':
          out += "\\\"";
          break;
        case '\\':
          out += "\\\\";
          break;
        case '\n':
          out += "\\n";
          break;
        case '\r':
          out += "\\r";
          break;
        case '\t':
          out += "\\t";
          break;
        default:
          if (byte < 0x20U) {
            std::ostringstream escaped;
            escaped << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                    << static_cast<int>(byte);
            out += escaped.str();
          } else {
            out.push_back(static_cast<char>(byte));
          }
      }
      ++i;
      continue;
    }

    // Preserve valid UTF-8 sequences. Invalid bytes are replaced so the output is
    // always valid JSON.
    std::uint32_t cp = 0;
    std::size_t length = 0;
    if ((byte & 0xE0U) == 0xC0U) {
      cp = byte & 0x1FU;
      length = 2;
    } else if ((byte & 0xF0U) == 0xE0U) {
      cp = byte & 0x0FU;
      length = 3;
    } else if ((byte & 0xF8U) == 0xF0U) {
      cp = byte & 0x07U;
      length = 4;
    }

    bool valid = length != 0 && i + length <= value.size();
    for (std::size_t k = 1; valid && k < length; ++k) {
      const auto next = static_cast<unsigned char>(value[i + k]);
      if (!continuation(next)) {
        valid = false;
      } else {
        cp = (cp << 6) | (next & 0x3FU);
      }
    }
    if (!valid || (length == 2 && cp < 0x80U) || (length == 3 && cp < 0x800U) ||
        (length == 4 && cp < 0x10000U) || cp > 0x10FFFFU || (cp >= 0xD800U && cp <= 0xDFFFU)) {
      append_code_point(out, 0xFFFDU);
      ++i;
      continue;
    }
    out.append(value.substr(i, length));
    i += length;
  }
  out.push_back('"');
  return out;
}

std::string number(double value, int precision) {
  if (!std::isfinite(value)) {
    return "null";
  }
  std::ostringstream out;
  out << std::fixed << std::setprecision(precision) << value;
  std::string text = out.str();
  // Trim trailing zeros but keep at least one fractional digit.
  if (text.find('.') != std::string::npos) {
    while (text.size() > 1 && text.back() == '0') {
      text.pop_back();
    }
    if (!text.empty() && text.back() == '.') {
      text.push_back('0');
    }
  }
  return text;
}

std::string integer(std::int64_t value) {
  return std::to_string(value);
}

std::string boolean(bool value) {
  return value ? "true" : "false";
}

std::string object(const std::vector<std::pair<std::string, std::string>>& fields) {
  std::string out("{");
  bool first = true;
  for (const auto& [key, value] : fields) {
    if (!first) {
      out += ", ";
    }
    first = false;
    out += quote(key);
    out += " : ";
    out += value;
  }
  out.push_back('}');
  return out;
}

}  // namespace kasalix::json
