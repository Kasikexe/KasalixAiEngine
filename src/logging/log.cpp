#include "logging/log.h"

#include <atomic>
#include <cstdio>
#include <mutex>

namespace kasalix::logging {
namespace {

std::atomic<Level> g_level{Level::info};
std::mutex g_output_mutex;

std::string_view level_name(Level level) noexcept {
  switch (level) {
    case Level::debug:
      return "debug";
    case Level::info:
      return "info";
    case Level::warn:
      return "warn";
    case Level::error:
      return "error";
  }
  return "info";
}

}  // namespace

void set_level(Level level) noexcept {
  g_level.store(level, std::memory_order_relaxed);
}

Level level() noexcept {
  return g_level.load(std::memory_order_relaxed);
}

bool enabled(Level lvl) noexcept {
  return static_cast<int>(lvl) >= static_cast<int>(level());
}

void write(Level lvl, std::string_view message) {
  std::lock_guard<std::mutex> lock(g_output_mutex);
  std::string line = "[";
  line += level_name(lvl);
  line += "] ";
  line.append(message);
  line.push_back('\n');
  std::fwrite(line.data(), 1, line.size(), stderr);
  std::fflush(stderr);
}

}  // namespace kasalix::logging
