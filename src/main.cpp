#include <csignal>
#include <cstdio>
#include <exception>
#include <iostream>
#include <string>

#include "common/error.h"
#include "config/cli.h"
#include "logging/log.h"
#include "version.h"

namespace {

volatile std::sig_atomic_t g_interrupted = 0;

extern "C" void handle_signal(int) {
  g_interrupted = 1;
}

int exit_code_for(kasalix::ErrorCode code) {
  using kasalix::ErrorCode;
  switch (code) {
    case ErrorCode::invalid_request:
      return 2;
    case ErrorCode::unsupported_architecture:
    case ErrorCode::unsupported_format:
    case ErrorCode::unsupported_quantization:
    case ErrorCode::tokenizer_error:
    case ErrorCode::corrupt_model:
    case ErrorCode::model_load_failure:
    case ErrorCode::backend_unavailable:
    case ErrorCode::io_error:
    case ErrorCode::insufficient_memory:
      return 3;
    case ErrorCode::context_length_exceeded:
      return 4;
    case ErrorCode::cancelled:
      return 130;
    // API-side conditions; they only reach the CLI exit path via 'serve'.
    case ErrorCode::busy:
    case ErrorCode::not_found:
      return 2;
    case ErrorCode::model_not_loaded:
      return 3;
    case ErrorCode::internal_error:
      return 5;
  }
  return 5;
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, handle_signal);
#ifdef SIGTERM
  std::signal(SIGTERM, handle_signal);
#endif

  try {
    const kasalix::cli::Options options = kasalix::cli::parse(argc, argv);
    if (options.command == kasalix::cli::Options::Command::help) {
      std::cout << kasalix::cli::usage();
      return 0;
    }
    if (options.command == kasalix::cli::Options::Command::version) {
      std::cout << "kasalix-engine " << kasalix::kVersion << "\n";
      return 0;
    }
    const int code = kasalix::cli::execute(options, [] { return g_interrupted != 0; });
    if (code == 130) {
      std::fprintf(stderr, "[info] generation cancelled by user; partial output kept\n");
    }
    return code;
  } catch (const kasalix::Error& error) {
    std::fprintf(stderr, "error[%s]: %s\n",
                 std::string(kasalix::error_code_name(error.code())).c_str(), error.what());
    return exit_code_for(error.code());
  } catch (const std::bad_alloc&) {
    std::fprintf(stderr, "error[insufficient_memory]: out of memory while loading or running\n");
    return 3;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error[internal_error]: %s\n", error.what());
    return 5;
  }
}
