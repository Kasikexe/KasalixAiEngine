#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kasalix::json {

// JSON encoding helpers. The engine only *writes* JSON in 1.0.0; requests arrive
// through the CLI, so no parser is needed yet.

std::string quote(std::string_view value);
std::string number(double value, int precision = 6);
std::string integer(std::int64_t value);
std::string boolean(bool value);
std::string object(const std::vector<std::pair<std::string, std::string>>& fields);

}  // namespace kasalix::json
