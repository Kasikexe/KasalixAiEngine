#pragma once

#include <sstream>
#include <string>
#include <string_view>
#include <utility>

namespace kasalix::logging {

enum class Level { debug = 0, info = 1, warn = 2, error = 3 };

void set_level(Level level) noexcept;
Level level() noexcept;
bool enabled(Level level) noexcept;

// Writes one line to stderr. Thread-safe; logs never contain model contents or
// environment variables.
void write(Level level, std::string_view message);

template <typename... Args>
void log(Level lvl, Args&&... args) {
  if (!enabled(lvl)) {
    return;
  }
  std::ostringstream stream;
  (stream << ... << std::forward<Args>(args));
  write(lvl, stream.str());
}

template <typename... Args>
void debug(Args&&... args) {
  log(Level::debug, std::forward<Args>(args)...);
}

template <typename... Args>
void info(Args&&... args) {
  log(Level::info, std::forward<Args>(args)...);
}

template <typename... Args>
void warn(Args&&... args) {
  log(Level::warn, std::forward<Args>(args)...);
}

template <typename... Args>
void error(Args&&... args) {
  log(Level::error, std::forward<Args>(args)...);
}

}  // namespace kasalix::logging
