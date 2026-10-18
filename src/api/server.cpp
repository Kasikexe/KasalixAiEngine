#include "api/server.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <exception>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common/error.h"
#include "common/json.h"
#include "common/json_reader.h"
#include "logging/log.h"
#include "memory/process_memory.h"
#include "sampling/sampler.h"
#include "version.h"
#include "httplib.h"

namespace kasalix::api {
namespace {

using json::boolean;
using json::integer;
using json::number;
using json::object;
using json::quote;

// An HTTP-layer validation failure. Unlike kasalix::Error (whose codes are the public
// error vocabulary), this carries the status code the handler must answer with, so a
// size limit can be 413 while still reporting `invalid_request`.
class RequestError : public std::exception {
 public:
  RequestError(int status, ErrorCode code, std::string message)
      : status_(status), code_(code), message_(std::move(message)) {}

  int status() const noexcept { return status_; }
  ErrorCode code() const noexcept { return code_; }
  const char* what() const noexcept override { return message_.c_str(); }

 private:
  int status_;
  ErrorCode code_;
  std::string message_;
};

// Status codes per public error code. Documented in docs/api.md; keep the two in sync.
int status_for(ErrorCode code) {
  switch (code) {
    case ErrorCode::invalid_request:
    case ErrorCode::context_length_exceeded:
      return 400;
    case ErrorCode::not_found:
    case ErrorCode::io_error:
      return 404;
    case ErrorCode::model_not_loaded:
      return 409;
    case ErrorCode::busy:
      return 429;
    case ErrorCode::unsupported_architecture:
    case ErrorCode::unsupported_format:
    case ErrorCode::unsupported_quantization:
    case ErrorCode::tokenizer_error:
    case ErrorCode::corrupt_model:
    case ErrorCode::model_load_failure:
      return 422;
    case ErrorCode::cancelled:
      return 409;
    case ErrorCode::insufficient_memory:
      return 507;
    case ErrorCode::backend_unavailable:
      return 503;
    case ErrorCode::internal_error:
      break;
  }
  return 500;
}

std::string error_body(ErrorCode code, const std::string& message, const std::string& request_id) {
  std::vector<std::pair<std::string, std::string>> fields = {
      {"code", quote(error_code_name(code))},
      {"message", quote(message)},
  };
  if (!request_id.empty()) {
    fields.emplace_back("request_id", quote(request_id));
  }
  return object({{"error", object(fields)}});
}

void set_error(httplib::Response& res, int status, ErrorCode code, const std::string& message,
               const std::string& request_id = {}) {
  res.status = status;
  res.set_content(error_body(code, message, request_id), "application/json");
  if (status == 429) {
    res.set_header("Retry-After", "1");
  }
}

void set_json(httplib::Response& res, const std::string& body, int status = 200) {
  res.status = status;
  res.set_content(body, "application/json");
}

bool valid_request_id(std::string_view id) {
  if (id.empty() || id.size() > 64) {
    return false;
  }
  for (const char c : id) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                    c == '-' || c == '_' || c == '.';
    if (!ok) {
      return false;
    }
  }
  return true;
}

// Client-supplied id from the X-Request-Id header; empty when absent.
std::string request_id_header(const httplib::Request& req) {
  if (!req.has_header("X-Request-Id")) {
    return {};
  }
  const std::string value = req.get_header_value("X-Request-Id");
  if (value.empty()) {
    return {};
  }
  if (!valid_request_id(value)) {
    throw RequestError(400, ErrorCode::invalid_request,
                       "X-Request-Id must match [A-Za-z0-9._-]{1,64}");
  }
  return value;
}

std::string random_request_id() {
  static std::mt19937_64 generator(std::random_device{}());
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  return "req-" + std::to_string(generator());
}

// One generation request parsed and range-checked. Nothing here is guessed: every
// numeric bound mirrors a documented limit, and unknown fields are refused.
struct ParsedRequest {
  GenerateRequest request;
};

const std::set<std::string>& generate_fields() {
  static const std::set<std::string> fields = {
      "model", "prompt", "chat", "system",         "max_new_tokens", "temperature",
      "top_k", "top_p",  "seed", "stop_token_ids", "request_id"};
  return fields;
}

void reject_unknown_fields(const json::Value& body) {
  std::vector<std::string> unknown;
  for (const auto& member : body.members()) {
    if (generate_fields().count(member.first) == 0) {
      unknown.push_back(member.first);
    }
  }
  if (!unknown.empty()) {
    std::string list;
    for (const std::string& key : unknown) {
      if (!list.empty()) {
        list += ", ";
      }
      list += "'" + key + "'";
    }
    throw RequestError(400, ErrorCode::invalid_request,
                       "unknown field(s) " + list +
                           "; allowed fields are model, prompt, chat, system, max_new_tokens, "
                           "temperature, top_k, top_p, seed, stop_token_ids, request_id");
  }
}

std::int64_t require_int_range(const json::Value& body, const char* key, std::int64_t low,
                               std::int64_t high, bool required, std::int64_t fallback) {
  const json::Value* field = body.find(key);
  if (field == nullptr) {
    if (required) {
      throw RequestError(400, ErrorCode::invalid_request, std::string("'") + key + "' is required");
    }
    return fallback;
  }
  const std::int64_t value = field->as_int();  // throws invalid_request on a non-integer
  if (value < low || value > high) {
    throw RequestError(400, ErrorCode::invalid_request,
                       std::string("'") + key + "' must be between " + std::to_string(low) +
                           " and " + std::to_string(high) + ", got " + std::to_string(value));
  }
  return value;
}

double require_double_range(const json::Value& body, const char* key, double low, double high,
                            bool low_inclusive, double fallback) {
  const json::Value* field = body.find(key);
  if (field == nullptr) {
    return fallback;
  }
  const double value = field->as_double();
  const bool below = low_inclusive ? value < low : value <= low;
  if (below || value > high) {
    throw RequestError(400, ErrorCode::invalid_request,
                       std::string("'") + key + "' must be in " + (low_inclusive ? "[" : "(") +
                           std::to_string(low) + ", " + std::to_string(high) + "], got " +
                           std::to_string(value));
  }
  return value;
}

std::string require_string(const json::Value& body, const char* key, bool required,
                           const std::string& fallback) {
  const json::Value* field = body.find(key);
  if (field == nullptr) {
    if (required) {
      throw RequestError(400, ErrorCode::invalid_request,
                         std::string("'") + key + "' is required (a non-empty string)");
    }
    return fallback;
  }
  return field->as_string();
}

ParsedRequest parse_generate_body(const std::string& body, const ServerOptions& api_options,
                                  const SessionOptions& session_options,
                                  const std::string& header_request_id) {
  if (body.size() > static_cast<std::size_t>(api_options.max_body_bytes)) {
    throw RequestError(413, ErrorCode::invalid_request,
                       "request body is " + std::to_string(body.size()) +
                           " bytes, over the "
                           "configured limit of " +
                           std::to_string(api_options.max_body_bytes) + " bytes");
  }
  if (body.empty()) {
    throw RequestError(400, ErrorCode::invalid_request, "request body must be a JSON object");
  }

  json::Value document;
  try {
    document = json::parse(body);
  } catch (const Error& error) {
    throw RequestError(400, ErrorCode::invalid_request,
                       "malformed JSON: " + std::string(error.what()));
  }
  if (!document.is_object()) {
    throw RequestError(400, ErrorCode::invalid_request, "request body must be a JSON object");
  }
  reject_unknown_fields(document);

  ParsedRequest parsed;
  GenerateRequest& request = parsed.request;

  const std::string body_request_id = require_string(document, "request_id", false, {});
  if (!body_request_id.empty() && !valid_request_id(body_request_id)) {
    throw RequestError(400, ErrorCode::invalid_request,
                       "'request_id' must match [A-Za-z0-9._-]{1,64}");
  }
  if (!body_request_id.empty() && !header_request_id.empty() &&
      body_request_id != header_request_id) {
    throw RequestError(400, ErrorCode::invalid_request,
                       "request_id in the body and the X-Request-Id header differ");
  }
  request.request_id = !body_request_id.empty() ? body_request_id : header_request_id;
  if (request.request_id.empty()) {
    request.request_id = random_request_id();
  }

  request.prompt = require_string(document, "prompt", true, {});
  if (request.prompt.empty()) {
    throw RequestError(400, ErrorCode::invalid_request, "'prompt' must not be empty");
  }
  if (static_cast<std::int64_t>(request.prompt.size()) > session_options.max_prompt_bytes) {
    throw RequestError(413, ErrorCode::invalid_request,
                       "prompt is " + std::to_string(request.prompt.size()) +
                           " bytes, over the configured limit of " +
                           std::to_string(session_options.max_prompt_bytes) + " bytes");
  }

  request.model = require_string(document, "model", false, {});
  request.chat = document.bool_or("chat", false);
  request.system_prompt = require_string(document, "system", false, {});
  if (!request.system_prompt.empty() && !request.chat) {
    throw RequestError(400, ErrorCode::invalid_request, "'system' requires 'chat' to be true");
  }

  request.options.max_new_tokens = static_cast<std::int32_t>(
      require_int_range(document, "max_new_tokens", 1, 1000000, false, 64));

  sampling::SamplerConfig sampling;
  sampling.temperature =
      static_cast<float>(require_double_range(document, "temperature", 0.0, 10.0, true, 0.0));
  sampling.top_k =
      static_cast<std::int32_t>(require_int_range(document, "top_k", 0, 1000000, false, 0));
  sampling.top_p =
      static_cast<float>(require_double_range(document, "top_p", 0.0, 1.0, false, 1.0));
  const json::Value* seed = document.find("seed");
  if (seed != nullptr) {
    sampling.seed = seed->as_int();
  }
  request.options.sampling = sampling;
  sampling::validate(request.options.sampling);  // actionable range errors

  const json::Value* stop_ids = document.find("stop_token_ids");
  if (stop_ids != nullptr) {
    if (!stop_ids->is_array()) {
      throw RequestError(400, ErrorCode::invalid_request, "'stop_token_ids' must be an array");
    }
    for (const json::Value& item : stop_ids->items()) {
      const std::int64_t token = item.as_int();
      if (token < 0 || token > 2147483647) {
        throw RequestError(400, ErrorCode::invalid_request,
                           "'stop_token_ids' entries must be token ids >= 0");
      }
      request.options.stop_token_ids.push_back(static_cast<std::int32_t>(token));
    }
  }

  return parsed;
}

std::string model_json(const engine::ModelInfo& info, const std::string& model_id,
                       const std::string& path) {
  return object({
      {"id", quote(model_id)},
      {"model_file", quote(path.empty() ? info.model_file : path)},
      {"model_name", quote(info.model_name)},
      {"architecture", quote(info.architecture)},
      {"quantization", quote(info.quantization)},
      {"tokenizer", quote(info.tokenizer_model)},
      {"tokenizer_pre", quote(info.tokenizer_pre)},
      {"vocabulary_size", integer(info.vocabulary_size)},
      {"context_length", integer(info.context_length)},
      {"context_limit", integer(info.context_limit)},
      {"layer_count", integer(info.layer_count)},
      {"hidden_size", integer(info.hidden_size)},
      {"head_count", integer(info.head_count)},
      {"head_count_kv", integer(info.head_count_kv)},
      {"feed_forward_size", integer(info.feed_forward_size)},
      {"weight_bytes", integer(info.weight_bytes)},
      {"prompt_format", quote(info.prompt_format)},
      {"backend", quote(info.backend)},
      {"device", quote(info.device)},
      {"threads", integer(info.thread_count)},
      {"load_ms", number(info.load_ms, 3)},
      {"tied_output", boolean(info.tied_output)},
      {"capabilities", object({
                           {"text_input", boolean(true)},
                           {"text_output", boolean(true)},
                           {"chat", boolean(info.chat_supported)},
                           {"image_input", boolean(false)},
                           {"audio_input", boolean(false)},
                           {"audio_output", boolean(false)},
                           {"tool_calling", boolean(false)},
                           {"gpu", boolean(false)},
                       })},
  });
}

std::string entry_json(const ModelEntry& entry) {
  std::string error = "null";
  if (!entry.supported) {
    error = object({{"code", quote(entry.error_code)}, {"message", quote(entry.error_message)}});
  }
  return object({
      {"id", quote(entry.id)},
      {"path", quote(entry.path)},
      {"supported", boolean(entry.supported)},
      {"loaded", boolean(entry.loaded)},
      {"error", error},
  });
}

std::string timings_json(const metrics::GenerationMetrics& metrics) {
  return object({
      {"time_to_first_token", number(metrics.time_to_first_token_ms, 2)},
      {"prompt_processing", number(metrics.prompt_processing_ms, 2)},
      {"generation", number(metrics.generation_ms, 2)},
      {"total", number(metrics.total_ms, 2)},
  });
}

std::string result_json(const generation::GenerationResult& result, const std::string& request_id,
                        bool stream) {
  return object({
      {"request_id", quote(request_id)},
      {"object", quote(stream ? "generation.chunk" : "generation")},
      {"output", quote(result.text)},
      {"finish_reason", quote(std::string(generation::finish_reason_name(result.finish_reason)))},
      {"stop_token", integer(result.stop_token)},
      {"seed_used", integer(result.seed_used)},
      {"prompt_tokens", integer(result.metrics.prompt_tokens)},
      {"generated_tokens", integer(result.metrics.generated_tokens)},
      {"timings_ms", timings_json(result.metrics)},
      {"throughput",
       object({
           {"prompt_tokens_per_second", number(result.metrics.prompt_tokens_per_second, 2)},
           {"generation_tokens_per_second", number(result.metrics.generation_tokens_per_second, 2)},
       })},
  });
}

std::string metrics_json(const SessionMetrics& metrics, std::int64_t peak_resident) {
  std::string peak = "null";
  if (peak_resident >= 0) {
    peak = object({{"resident_bytes", integer(peak_resident)},
                   {"source", quote(memory::measurement_source())}});
  }
  return object({
      {"requests", object({
                       {"total", integer(metrics.requests_total)},
                       {"completed", integer(metrics.requests_completed)},
                       {"cancelled", integer(metrics.requests_cancelled)},
                       {"rejected", integer(metrics.requests_rejected)},
                       {"busy", integer(metrics.requests_busy)},
                   })},
      {"models", object({
                     {"loaded", integer(metrics.models_loaded)},
                     {"unloaded", integer(metrics.models_unloaded)},
                 })},
      {"tokens_generated", integer(metrics.tokens_generated)},
      {"uptime_ms", number(metrics.uptime_ms, 1)},
      {"peak_memory", peak},
  });
}

std::string capabilities_json(const ServerOptions& options, const SessionOptions& session_options) {
  std::string context_limit = "null";
  if (session_options.context_limit > 0) {
    context_limit = integer(session_options.context_limit);
  }
  return object({
      {"api_version", quote("2.0.0")},
      {"engine_version", quote(kVersion)},
      {"endpoints", object({
                        {"health", quote("GET /health")},
                        {"status", quote("GET /v1/status")},
                        {"models", quote("GET /v1/models")},
                        {"load", quote("POST /v1/models/load")},
                        {"unload", quote("POST /v1/models/unload")},
                        {"generate", quote("POST /v1/generate")},
                        {"stream", quote("POST /v1/generate/stream")},
                        {"cancel", quote("POST /v1/generate/:request_id/cancel")},
                        {"metrics", quote("GET /v1/metrics")},
                        {"capabilities", quote("GET /v1/capabilities")},
                    })},
      {"backend", quote("cpu")},
      {"gpu", boolean(false)},
      {"streaming", object({
                        {"transport", quote("text/event-stream")},
                        {"event_types", object({
                                            {"meta", quote("meta")},
                                            {"token", quote("token")},
                                            {"done", quote("done")},
                                            {"error", quote("error")},
                                        })},
                    })},
      {"sampling", object({
                       {"temperature", object({{"min", number(0.0, 1)},
                                               {"max", number(10.0, 1)},
                                               {"default", number(0.0, 1)}})},
                       {"top_k", object({{"min", integer(0)}, {"default", integer(0)}})},
                       {"top_p", object({{"min_exclusive", number(0.0, 1)},
                                         {"max", number(1.0, 1)},
                                         {"default", number(1.0, 1)}})},
                       {"seed", object({{"optional", boolean(true)}})},
                   })},
      {"limits", object({
                     {"bind_host", quote(options.host)},
                     {"max_body_bytes", integer(options.max_body_bytes)},
                     {"keepalive_seconds", integer(options.keepalive_seconds)},
                     {"max_prompt_bytes", integer(session_options.max_prompt_bytes)},
                     {"server_context_limit", context_limit},
                     {"threads", integer(session_options.thread_count)},
                 })},
      {"concurrency", object({
                          {"model", quote("single_slot")},
                          {"note", quote("one generation request at a time; a second request is "
                                         "refused with 429 busy (batching is Version 7.0.0)")},
                      })},
      {"not_implemented", object({
                              {"multi_model", quote("one loaded model (7.0.0)")},
                              {"batching", quote("single request at a time (7.0.0)")},
                              {"authentication", quote("loopback only (10.0.0)")},
                              {"gpu", quote("CPU only (1.0.0)")},
                          })},
  });
}

}  // namespace

struct ApiServer::Impl {
  Session& session;
  ServerOptions options;
  SessionOptions session_options;
  httplib::Server server;
  std::thread listener;
  std::atomic<bool> running{false};
  std::atomic<bool> stopping{false};
  int bound_port = 0;
  std::mutex stop_mutex;  // serialises stop() with the signal handler
  // Registered route patterns -> allowed methods, so a wrong method on a known path
  // answers 405 with an Allow header instead of an unhelpful 404.
  std::map<std::string, std::set<std::string>> routes;

  Impl(Session& session_ref, ServerOptions server_options, const SessionOptions& session_opts);

  void install_routes();

  void request_stop() {
    if (stopping.exchange(true)) {
      return;
    }
    // Cancel whatever is generating so a graceful shutdown never hangs on a long
    // generation; the client receives a `done` event with finish_reason cancelled.
    const std::string active_id = session.active_request_id();
    if (!active_id.empty()) {
      session.cancel(active_id);
    }
    server.stop();
  }

  // The active server for SIGINT/SIGTERM. At most one API server runs per process.
  static std::atomic<Impl*> active;
  static void handle_signal(int);
};

std::atomic<ApiServer::Impl*> ApiServer::Impl::active{nullptr};

void ApiServer::Impl::handle_signal(int) {
  Impl* server = active.load();
  if (server != nullptr) {
    server->request_stop();
  }
}

ApiServer::Impl::Impl(Session& session_ref, ServerOptions server_options,
                      const SessionOptions& session_opts)
    : session(session_ref), options(std::move(server_options)), session_options(session_opts) {}

ApiServer::ApiServer(Session& session, ServerOptions options)
    : impl_(new Impl(session, std::move(options), session.options())) {}

ApiServer::~ApiServer() {
  stop();
  delete impl_;
}

void ApiServer::Impl::install_routes() {
  // Route handlers capture `this` (the Impl, which owns the server and outlives it),
  // never a local reference: they keep running long after this function returns.
  const auto track = [this](const std::string& pattern, const std::string& method) {
    routes[pattern].insert(method);
  };
  const auto get = [this, &track](const std::string& pattern, httplib::Server::Handler handler) {
    track(pattern, "GET");
    server.Get(pattern, std::move(handler));
  };
  const auto post = [this, &track](const std::string& pattern, httplib::Server::Handler handler) {
    track(pattern, "POST");
    server.Post(pattern, std::move(handler));
  };

  server.set_payload_max_length(static_cast<size_t>(options.max_body_bytes) * 4U);
  server.set_read_timeout(std::chrono::seconds(30));
  server.set_write_timeout(std::chrono::seconds(60));
  server.set_idle_interval(std::chrono::seconds(1));
  server.set_keep_alive_max_count(8);
  server.set_keep_alive_timeout(options.keepalive_seconds);
  server.set_tcp_nodelay(true);

  // Structured JSON for anything that reaches an error status without a body
  // (unknown route, wrong method, oversized payload). Handler errors already carry a
  // body and are left untouched.
  server.set_error_handler([this](const httplib::Request& req, httplib::Response& res) {
    if (!res.body.empty()) {
      return;
    }
    const std::string request_id =
        req.has_header("X-Request-Id") ? req.get_header_value("X-Request-Id") : std::string{};
    int status = res.status > 0 ? res.status : 500;
    ErrorCode code = ErrorCode::internal_error;
    std::string message = "request failed";
    if (status == 404) {
      // A path that exists under other methods deserves 405 + Allow, not a bare 404.
      std::set<std::string> allowed;
      for (const auto& [pattern, methods] : routes) {
        bool matches = pattern == req.path;
        if (!matches) {
          try {
            matches = std::regex_match(req.path, std::regex(pattern));
          } catch (const std::regex_error&) {
            matches = false;
          }
        }
        if (matches) {
          allowed.insert(methods.begin(), methods.end());
        }
      }
      if (!allowed.empty()) {
        std::string allow_list;
        for (const std::string& method : allowed) {
          if (!allow_list.empty()) {
            allow_list += ", ";
          }
          allow_list += method;
        }
        res.set_header("Allow", allow_list);
        status = 405;
        code = ErrorCode::invalid_request;
        message =
            "method " + req.method + " is not allowed for " + req.path + "; allowed: " + allow_list;
      } else {
        code = ErrorCode::not_found;
        message = "no route matches " + req.method + " " + req.path;
        status = 404;
      }
    } else if (status == 413) {
      code = ErrorCode::invalid_request;
      message = "request body is over the configured limit of " +
                std::to_string(options.max_body_bytes) + " bytes";
      status = 413;
    } else if (status == 405) {
      code = ErrorCode::invalid_request;
      message = "method " + req.method + " is not allowed for " + req.path;
      status = 405;
    } else if (status >= 400 && status < 500) {
      code = ErrorCode::invalid_request;
      message = req.path + " was rejected";
    }
    set_error(res, status, code, message,
              valid_request_id(request_id) ? request_id : std::string{});
  });

  get("/health", [this](const httplib::Request&, httplib::Response& res) {
    const SessionMetrics metrics = session.metrics();
    set_json(res, object({
                      {"status", quote("ok")},
                      {"version", quote(kVersion)},
                      {"backend", quote("cpu")},
                      {"uptime_ms", number(metrics.uptime_ms, 1)},
                  }));
  });

  get("/v1/status", [this](const httplib::Request&, httplib::Response& res) {
    const std::optional<engine::ModelInfo> info = session.info();
    const SessionMetrics metrics = session.metrics();
    std::string model = "null";
    if (info.has_value()) {
      // The registry id is the file stem, which is how clients reference the model.
      model = model_json(*info, std::filesystem::path(info->model_file).stem().string(),
                         info->model_file);
    }
    const std::string active_id = session.active_request_id();
    set_json(res,
             object({
                 {"version", quote(kVersion)},
                 {"backend", quote("cpu")},
                 {"device", quote(info.has_value() ? info->device : "cpu")},
                 {"model", model},
                 {"in_flight", boolean(!active_id.empty())},
                 {"active_request_id", active_id.empty() ? std::string{"null"} : quote(active_id)},
                 {"uptime_ms", number(metrics.uptime_ms, 1)},
             }));
  });

  get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
    const std::vector<ModelEntry> entries = session.registry();
    std::string items;
    for (const ModelEntry& entry : entries) {
      if (!items.empty()) {
        items += ",";
      }
      items += entry_json(entry);
    }
    set_json(res, object({{"object", quote("model.list")},
                          {"model_dir_configured", boolean(!session_options.model_dir.empty())},
                          {"models", "[" + items + "]"}}));
  });

  post("/v1/models/load", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      json::Value body;
      if (req.body.empty()) {
        throw RequestError(400, ErrorCode::invalid_request,
                           "request body must be {\"model\": \"<id or path>\"}");
      }
      try {
        body = json::parse(req.body);
      } catch (const Error& error) {
        throw RequestError(400, ErrorCode::invalid_request,
                           "malformed JSON: " + std::string(error.what()));
      }
      if (!body.is_object()) {
        throw RequestError(400, ErrorCode::invalid_request, "request body must be a JSON object");
      }
      for (const auto& member : body.members()) {
        if (member.first != "model") {
          throw RequestError(400, ErrorCode::invalid_request,
                             "unknown field '" + member.first + "'; allowed fields are 'model'");
        }
      }
      const std::string model = require_string(body, "model", true, {});
      const ModelEntry entry = session.load(model);
      set_json(res, object({{"object", quote("model.loaded")},
                            {"id", quote(entry.id)},
                            {"path", quote(entry.path)},
                            {"model", model_json(*session.info(), entry.id, entry.path)}}));
    } catch (const RequestError& error) {
      set_error(res, error.status(), error.code(), error.what());
    } catch (const Error& error) {
      set_error(res, status_for(error.code()), error.code(), error.what());
    } catch (const std::exception& error) {
      set_error(res, 500, ErrorCode::internal_error, error.what());
    }
  });

  post("/v1/models/unload", [this](const httplib::Request& req, httplib::Response& res) {
    try {
      if (!req.body.empty()) {
        const json::Value body = json::parse(req.body);
        if (!body.is_object() || !body.members().empty()) {
          throw RequestError(400, ErrorCode::invalid_request,
                             "POST /v1/models/unload takes an empty body");
        }
      }
      const bool unloaded = session.unload();
      set_json(res, object({{"object", quote("model.unloaded")}, {"unloaded", boolean(unloaded)}}));
    } catch (const RequestError& error) {
      set_error(res, error.status(), error.code(), error.what());
    } catch (const Error& error) {
      set_error(res, status_for(error.code()), error.code(), error.what());
    } catch (const std::exception& error) {
      set_error(res, 500, ErrorCode::internal_error, error.what());
    }
  });

  get("/v1/metrics", [this](const httplib::Request&, httplib::Response& res) {
    const SessionMetrics metrics = session.metrics();
    set_json(res, metrics_json(metrics, session.peak_resident_bytes()));
  });

  get("/v1/capabilities", [this](const httplib::Request&, httplib::Response& res) {
    set_json(res, capabilities_json(options, session_options));
  });

  // ---- generation -----------------------------------------------------------

  post("/v1/generate", [this](const httplib::Request& req, httplib::Response& res) {
    session.record_request();
    std::string request_id;
    try {
      request_id = request_id_header(req);
      const GenerateRequest request =
          parse_generate_body(req.body, options, session_options, request_id).request;
      request_id = request.request_id;

      session.preflight(request);
      if (!session.begin(request.request_id)) {
        session.record_busy();
        set_error(res, 429, ErrorCode::busy,
                  "another generation request is already running (active request " +
                      session.active_request_id() + ")",
                  request_id);
        return;
      }
      struct SlotGuard {
        Session& session;
        std::string id;
        ~SlotGuard() { session.end(id); }
      } guard{session, request.request_id};

      const GenerateOutcome outcome = session.generate(request);
      if (outcome.busy) {
        // Unreachable while this request holds the slot; reported, never ignored.
        set_error(res, 429, ErrorCode::busy, "another generation request is already running",
                  request_id);
        return;
      }
      set_json(res, result_json(outcome.result, request.request_id, /*stream=*/false));
    } catch (const RequestError& error) {
      session.record_rejected();
      set_error(res, error.status(), error.code(), error.what(), request_id);
    } catch (const Error& error) {
      session.record_rejected();
      set_error(res, status_for(error.code()), error.code(), error.what(), request_id);
    } catch (const std::exception& error) {
      session.record_rejected();
      set_error(res, 500, ErrorCode::internal_error, error.what(), request_id);
    }
  });

  post("/v1/generate/stream", [this](const httplib::Request& req, httplib::Response& res) {
    session.record_request();
    std::string request_id;
    try {
      request_id = request_id_header(req);
      GenerateRequest request =
          parse_generate_body(req.body, options, session_options, request_id).request;
      request_id = request.request_id;

      // Validate everything before the first byte is streamed: after the response
      // headers are sent, a failure can only be reported as an SSE `error` event.
      session.preflight(request);
      if (!session.begin(request.request_id)) {
        session.record_busy();
        set_error(res, 429, ErrorCode::busy,
                  "another generation request is already running (active request " +
                      session.active_request_id() + ")",
                  request_id);
        return;
      }
      // Until the chunked provider is installed, this handler owns the slot: if
      // anything below throws, the guard releases it instead of leaking a busy slot.
      bool handed_off = false;
      struct StreamGuard {
        Session& session;
        std::string id;
        bool* handed_off;
        ~StreamGuard() {
          if (!*handed_off) {
            session.end(id);
          }
        }
      } stream_guard{session, request.request_id, &handed_off};

      res.status = 200;
      res.set_header("Cache-Control", "no-cache");
      res.set_header("X-Accel-Buffering", "no");

      const std::string stream_request_id = request.request_id;
      res.set_chunked_content_provider(
          "text/event-stream",
          [this, request](size_t, httplib::DataSink& sink) {
            bool open = true;
            const auto write = [&sink, &open](const std::string& event,
                                              const std::string& data) -> bool {
              if (!open) {
                return false;
              }
              try {
                const std::string frame = "event: " + event + "\ndata: " + data + "\n\n";
                if (!sink.write(frame.data(), frame.size())) {
                  open = false;
                }
              } catch (...) {
                open = false;  // the client is gone; the next token check cancels
              }
              return open;
            };

            write("meta", object({{"request_id", quote(request.request_id)},
                                  {"object", quote("generation.stream")},
                                  {"max_new_tokens", integer(request.options.max_new_tokens)},
                                  {"temperature", number(request.options.sampling.temperature, 3)},
                                  {"top_k", integer(request.options.sampling.top_k)},
                                  {"top_p", number(request.options.sampling.top_p, 3)}}));

            try {
              const GenerateOutcome outcome = session.generate(
                  request, [this, &write, &request](std::int32_t, std::string_view delta) {
                    if (!write("token", object({{"request_id", quote(request.request_id)},
                                                {"object", quote("generation.token")},
                                                {"delta", quote(std::string(delta))}}))) {
                      // Writing failed: the client disconnected. Cancel so the forward
                      // passes stop instead of running to max_new_tokens.
                      session.cancel(request.request_id);
                    }
                  });
              if (outcome.busy) {
                write("error",
                      error_body(ErrorCode::busy, "another generation request is already running",
                                 request.request_id));
              } else {
                write("done", result_json(outcome.result, request.request_id, /*stream=*/true));
              }
            } catch (const Error& error) {
              write("error", error_body(error.code(), error.what(), request.request_id));
            } catch (const std::exception& error) {
              write("error",
                    error_body(ErrorCode::internal_error, error.what(), request.request_id));
            }
            if (sink.done) {
              sink.done();
            }
            return true;
          },
          [this, stream_request_id](bool) {
            // Runs when the response finishes or the connection drops: always release
            // the generation slot, even if the provider never ran.
            session.end(stream_request_id);
          });
      handed_off = true;
    } catch (const RequestError& error) {
      session.record_rejected();
      set_error(res, error.status(), error.code(), error.what(), request_id);
    } catch (const Error& error) {
      session.record_rejected();
      set_error(res, status_for(error.code()), error.code(), error.what(), request_id);
    } catch (const std::exception& error) {
      session.record_rejected();
      set_error(res, 500, ErrorCode::internal_error, error.what(), request_id);
    }
  });

  // A pattern without a "/:" parameter is compiled as a full regex by cpp-httplib,
  // so the id shape is exactly the documented [A-Za-z0-9._-]{1,64}.
  post(R"(/v1/generate/([A-Za-z0-9._-]{1,64})/cancel)",
       [this](const httplib::Request& req, httplib::Response& res) {
         const std::string id = req.matches[1].str();
         if (session.cancel(id)) {
           set_json(res, object({{"object", quote("generation.cancelled")},
                                 {"request_id", quote(id)},
                                 {"cancelled", boolean(true)}}));
         } else {
           set_error(res, 404, ErrorCode::not_found,
                     "no in-flight generation request with id '" + id + "'", id);
         }
       });
}

int ApiServer::start() {
  if (impl_->running.load()) {
    return impl_->bound_port;
  }
  if (!impl_->options.allow_remote && impl_->options.host != "127.0.0.1" &&
      impl_->options.host != "localhost" && impl_->options.host != "::1") {
    throw Error(ErrorCode::invalid_request,
                "refusing to bind " + impl_->options.host +
                    ": the API has no authentication in 2.0.0, so it may only listen on "
                    "loopback. Pass --allow-remote to bind another address deliberately.");
  }

  impl_->install_routes();

  // Port 0 asks the OS for a free port, which the integration tests rely on.
  if (impl_->options.port == 0) {
    impl_->bound_port = impl_->server.bind_to_any_port(impl_->options.host);
    if (impl_->bound_port < 0) {
      throw Error(ErrorCode::backend_unavailable,
                  "cannot bind " + impl_->options.host + ":0 (no free port)");
    }
  } else {
    if (!impl_->server.bind_to_port(impl_->options.host, impl_->options.port)) {
      throw Error(ErrorCode::backend_unavailable,
                  "cannot bind " + impl_->options.host + ":" + std::to_string(impl_->options.port));
    }
    impl_->bound_port = impl_->options.port;
  }
  impl_->stopping.store(false);

  Impl::active.store(impl_);
  std::signal(SIGINT, Impl::handle_signal);
#ifdef SIGTERM
  std::signal(SIGTERM, Impl::handle_signal);
#endif

  // Set before the thread starts so a caller polling running() right after start()
  // does not race into thinking the server already stopped.
  impl_->running.store(true);
  impl_->listener = std::thread([this]() {
    const bool ok = impl_->server.listen_after_bind();
    impl_->running.store(false);
    if (!ok && !impl_->stopping.load()) {
      logging::error("HTTP server stopped unexpectedly");
    }
  });

  logging::info("API listening on http://", impl_->options.host, ":", impl_->bound_port,
                " (loopback only unless --allow-remote)");
  return impl_->bound_port;
}

void ApiServer::stop() {
  std::lock_guard<std::mutex> lock(impl_->stop_mutex);
  if (!impl_->running.load() && !impl_->listener.joinable()) {
    return;
  }
  impl_->request_stop();
  if (impl_->listener.joinable()) {
    impl_->listener.join();
  }
  impl_->running.store(false);
  Impl::active.store(nullptr);
  std::signal(SIGINT, SIG_DFL);
#ifdef SIGTERM
  std::signal(SIGTERM, SIG_DFL);
#endif
}

bool ApiServer::running() const noexcept {
  return impl_->running.load();
}

int ApiServer::port() const noexcept {
  return impl_->bound_port;
}

}  // namespace kasalix::api
