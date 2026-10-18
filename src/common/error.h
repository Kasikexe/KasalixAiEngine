#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

namespace kasalix {

// Stable, machine-readable error categories exposed by the CLI (and later by the
// HTTP API). The names are part of the documented contract: do not rename them
// without a changelog entry.
enum class ErrorCode {
  invalid_request,
  unsupported_architecture,
  unsupported_format,
  unsupported_quantization,
  tokenizer_error,
  corrupt_model,
  insufficient_memory,
  backend_unavailable,
  model_load_failure,
  cancelled,
  context_length_exceeded,
  io_error,
  internal_error,
  // Added in 2.0.0 for the HTTP API (documented in CHANGELOG.md):
  busy,              // another generation request is already running
  model_not_loaded,  // generate was called with no model loaded
  not_found,         // unknown route, request id or model id
};

std::string_view error_code_name(ErrorCode code) noexcept;

class Error final : public std::runtime_error {
 public:
  Error(ErrorCode code, const std::string& message);

  ErrorCode code() const noexcept { return code_; }

 private:
  ErrorCode code_;
};

}  // namespace kasalix
