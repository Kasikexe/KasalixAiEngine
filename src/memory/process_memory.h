#pragma once

#include <cstdint>
#include <optional>

namespace kasalix::memory {

// Peak resident set size in bytes, when the platform can report it.
std::optional<std::uint64_t> peak_resident_bytes() noexcept;

// Human-readable name of the memory-measurement source ("windows_psapi",
// "proc_status" or "unavailable").
const char* measurement_source() noexcept;

}  // namespace kasalix::memory
