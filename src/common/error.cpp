#include "common/error.h"

namespace kasalix {

std::string_view error_code_name(ErrorCode code) noexcept {
  switch (code) {
    case ErrorCode::invalid_request:
      return "invalid_request";
    case ErrorCode::unsupported_architecture:
      return "unsupported_architecture";
    case ErrorCode::unsupported_format:
      return "unsupported_format";
    case ErrorCode::unsupported_quantization:
      return "unsupported_quantization";
    case ErrorCode::tokenizer_error:
      return "tokenizer_error";
    case ErrorCode::corrupt_model:
      return "corrupt_model";
    case ErrorCode::insufficient_memory:
      return "insufficient_memory";
    case ErrorCode::backend_unavailable:
      return "backend_unavailable";
    case ErrorCode::model_load_failure:
      return "model_load_failure";
    case ErrorCode::cancelled:
      return "cancelled";
    case ErrorCode::context_length_exceeded:
      return "context_length_exceeded";
    case ErrorCode::io_error:
      return "io_error";
    case ErrorCode::internal_error:
      return "internal_error";
    case ErrorCode::busy:
      return "busy";
    case ErrorCode::model_not_loaded:
      return "model_not_loaded";
    case ErrorCode::not_found:
      return "not_found";
  }
  return "internal_error";
}

Error::Error(ErrorCode code, const std::string& message)
    : std::runtime_error(message), code_(code) {}

}  // namespace kasalix
