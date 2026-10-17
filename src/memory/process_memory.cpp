#include "memory/process_memory.h"

#include <cstdint>
#include <optional>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <psapi.h>
#elif defined(__linux__)
#include <cstdio>
#include <cstring>
#else
#endif

namespace kasalix::memory {

#if defined(_WIN32)

std::optional<std::uint64_t> peak_resident_bytes() noexcept {
  PROCESS_MEMORY_COUNTERS counters{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)) == 0) {
    return std::nullopt;
  }
  return static_cast<std::uint64_t>(counters.PeakWorkingSetSize);
}

const char* measurement_source() noexcept {
  return "windows_psapi";
}

#elif defined(__linux__)

std::optional<std::uint64_t> peak_resident_bytes() noexcept {
  std::FILE* file = std::fopen("/proc/self/status", "r");
  if (file == nullptr) {
    return std::nullopt;
  }
  char line[256];
  std::optional<std::uint64_t> result;
  while (std::fgets(line, sizeof(line), file) != nullptr) {
    if (std::strncmp(line, "VmHWM:", 6) == 0) {
      unsigned long long kilobytes = 0;
      if (std::sscanf(line + 6, "%llu", &kilobytes) == 1) {
        result = static_cast<std::uint64_t>(kilobytes) * 1024U;
      }
      break;
    }
  }
  std::fclose(file);
  return result;
}

const char* measurement_source() noexcept {
  return "proc_status";
}

#else

std::optional<std::uint64_t> peak_resident_bytes() noexcept {
  return std::nullopt;
}

const char* measurement_source() noexcept {
  return "unavailable";
}

#endif

}  // namespace kasalix::memory
