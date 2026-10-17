#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

#include "generation/generator.h"
#include "logging/log.h"

namespace kasalix::cli {

struct Options {
  enum class Command { help, version, inspect, run };

  Command command = Command::help;

  std::filesystem::path model_path;
  std::string prompt;
  std::string prompt_file;
  std::string system_prompt;
  bool chat = false;
  std::int64_t max_new_tokens = 64;
  std::int64_t context_limit = 0;
  unsigned thread_count = 0;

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
