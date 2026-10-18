#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

#include "generation/generator.h"
#include "logging/log.h"

namespace kasalix::cli {

struct Options {
  enum class Command { help, version, inspect, run, serve };

  Command command = Command::help;

  std::filesystem::path model_path;
  std::string prompt;
  std::string prompt_file;
  std::string system_prompt;
  bool chat = false;
  std::int64_t max_new_tokens = 64;
  std::int64_t context_limit = 0;
  unsigned thread_count = 0;

  // Sampling (2.0.0). Defaults reproduce 1.0.0's greedy decoding exactly.
  float temperature = 0.0F;
  std::int32_t top_k = 0;
  float top_p = 1.0F;
  std::optional<std::int64_t> seed;
  bool sampling_seen = false;  // --seed alone counts: it has no effect without temperature

  // HTTP API ('serve', 2.0.0).
  std::string host = "127.0.0.1";
  int port = 8086;
  bool allow_remote = false;
  std::int64_t max_body_bytes = 64 * 1024;
  int keepalive_seconds = 5;
  std::filesystem::path model_dir;

  bool json_output = false;
  logging::Level log_level = logging::Level::info;
};

std::string usage();

// Throws Error(invalid_request) for unknown options, invalid values or missing
// required arguments. Unsupported settings are rejected instead of ignored.
Options parse(int argc, char** argv);

// Runs the selected command. Returns the documented process exit code.
int execute(const Options& options, const generation::CancelCheck& cancelled);

}  // namespace kasalix::cli
