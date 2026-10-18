#include "api/session.h"

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>

#include "common/error.h"
#include "logging/log.h"
#include "memory/process_memory.h"
#include "model/config.h"
#include "model/gguf.h"
#include "model/prompt.h"

namespace kasalix::api {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Probes a file the cheap way: header + configuration only, exactly what the real load
// does before any tensor payload is read. Failures are reported, never hidden.
ModelEntry probe_file(const std::filesystem::path& path) {
  ModelEntry entry;
  entry.path = path.string();
  std::error_code ec;
  const std::filesystem::path filename = path.filename();
  entry.id = filename.stem().string().empty() ? filename.string() : filename.stem().string();
  if (!std::filesystem::exists(path, ec) || !std::filesystem::is_regular_file(path, ec)) {
    entry.error_code = error_code_name(ErrorCode::io_error);
    entry.error_message = "model file not found: " + entry.path;
    return entry;
  }
  try {
    const model::GgufFile file = model::GgufFile::open(path);
    const model::ModelConfig config = model::ModelConfig::from_gguf(file);
    (void)config;
    entry.supported = true;
  } catch (const Error& error) {
    entry.error_code = error_code_name(error.code());
    entry.error_message = error.what();
  } catch (const std::exception& error) {
    entry.error_code = error_code_name(ErrorCode::internal_error);
    entry.error_message = error.what();
  }
  return entry;
}

bool path_exists(const std::filesystem::path& path) {
  std::error_code ec;
  return std::filesystem::exists(path, ec) && std::filesystem::is_regular_file(path, ec);
}

// Registry entries, explicit paths and the loaded path must compare equal however the
// client spelled them, so every stored path is absolutised and lexically normalised.
std::string normalized_path(const std::filesystem::path& path) {
  std::error_code ec;
  const std::filesystem::path absolute = std::filesystem::absolute(path, ec);
  return (ec ? path : absolute).lexically_normal().string();
}

// Builds the exact token list the engine will use, so preflight counts what generation
// will really process instead of guessing from the raw prompt.
std::vector<std::int32_t> build_prompt_tokens(const engine::Engine& engine,
                                              const GenerateRequest& request) {
  if (!request.chat) {
    return model::build_raw_prompt(engine.tokenizer(), request.prompt);
  }
  const std::optional<model::PromptFormat> format = model::detect_prompt_format(engine.tokenizer());
  if (!format.has_value()) {
    throw Error(ErrorCode::invalid_request,
                "chat prompting is not supported by this model's tokenizer");
  }
  std::vector<model::ChatMessage> messages;
  if (!request.system_prompt.empty()) {
    messages.push_back(model::ChatMessage{"system", request.system_prompt});
  }
  messages.push_back(model::ChatMessage{"user", request.prompt});
  return model::build_chat_prompt(engine.tokenizer(), messages, *format,
                                  /*add_generation_prompt=*/true);
}

}  // namespace

struct Session::Impl {
  // One mutex guards model state, the in-flight slot and the counters. Every critical
  // section is short: model loading and generation run unlocked, holding only a
  // shared_ptr to the engine so a concurrent unload cannot free it underneath.
  mutable std::mutex mutex;
  std::shared_ptr<engine::Engine> engine;
  engine::ModelInfo info;
  std::string loaded_path;

  std::string active_id;
  bool cancel_requested = false;

  Clock::time_point started = Clock::now();

  std::int64_t requests_total = 0;
  std::int64_t requests_completed = 0;
  std::int64_t requests_cancelled = 0;
  std::int64_t requests_rejected = 0;
  std::int64_t requests_busy = 0;
  std::int64_t models_loaded = 0;
  std::int64_t models_unloaded = 0;
  std::int64_t tokens_generated = 0;
};

Session::Session(const SessionOptions& options)
    : impl_(std::make_unique<Impl>()), options_(options) {}

Session::~Session() = default;

std::vector<ModelEntry> Session::registry() const {
  std::vector<ModelEntry> entries;
  if (options_.model_dir.empty()) {
    return entries;
  }
  std::error_code ec;
  if (!std::filesystem::is_directory(options_.model_dir, ec)) {
    return entries;
  }
  for (const auto& item : std::filesystem::directory_iterator(options_.model_dir, ec)) {
    if (ec) {
      break;
    }
    if (!item.is_regular_file(ec)) {
      continue;
    }
    const std::filesystem::path path = item.path();
    if (path.extension() != ".gguf") {
      continue;
    }
    ModelEntry entry = probe_file(path);
    entry.path = normalized_path(path);
    entries.push_back(std::move(entry));
  }
  std::sort(entries.begin(), entries.end(),
            [](const ModelEntry& a, const ModelEntry& b) { return a.id < b.id; });

  std::lock_guard<std::mutex> lock(impl_->mutex);
  for (ModelEntry& entry : entries) {
    if (impl_->engine &&
        (impl_->loaded_path == entry.path || std::filesystem::path(impl_->loaded_path).stem() ==
                                                 std::filesystem::path(entry.path).stem())) {
      entry.loaded = true;
    }
  }
  return entries;
}

ModelEntry Session::load(const std::string& model_id_or_path) {
  if (model_id_or_path.empty()) {
    throw Error(ErrorCode::invalid_request, "model id or path must not be empty");
  }
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->active_id.empty()) {
      throw Error(ErrorCode::busy, "cannot load or unload a model while request " +
                                       impl_->active_id + " is generating");
    }
  }

  std::filesystem::path path(model_id_or_path);
  if (!path_exists(path)) {
    // Resolve an id against the configured model directory before failing.
    if (!options_.model_dir.empty()) {
      std::filesystem::path candidate = options_.model_dir / (model_id_or_path + ".gguf");
      if (path_exists(candidate)) {
        path = candidate;
      } else {
        candidate = options_.model_dir / model_id_or_path;
        if (path_exists(candidate)) {
          path = candidate;
        }
      }
    }
  }
  if (!path_exists(path)) {
    throw Error(ErrorCode::io_error, "model file not found: " + model_id_or_path);
  }

  // The real loader, not a simulated success: header, configuration, every tensor shape.
  engine::EngineOptions engine_options;
  engine_options.thread_count = options_.thread_count;
  engine_options.context_limit = options_.context_limit;
  std::unique_ptr<engine::Engine> loaded = engine::Engine::load(path, engine_options);
  engine::ModelInfo info = loaded->info();

  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    // Re-check under the lock: a generation may have started while the file loaded.
    if (!impl_->active_id.empty()) {
      throw Error(ErrorCode::busy, "cannot load or unload a model while request " +
                                       impl_->active_id + " is generating");
    }
    impl_->engine = std::shared_ptr<engine::Engine>(std::move(loaded));
    impl_->info = info;
    impl_->loaded_path = normalized_path(path);
    ++impl_->models_loaded;
  }
  logging::info("model loaded: ", info.model_file, " (", info.layer_count, " layers)");

  ModelEntry entry;
  entry.id = path.stem().string().empty() ? path.filename().string() : path.stem().string();
  entry.path = normalized_path(path);
  entry.supported = true;
  entry.loaded = true;
  return entry;
}

bool Session::unload() {
  bool had = false;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->active_id.empty()) {
      throw Error(ErrorCode::busy, "cannot load or unload a model while request " +
                                       impl_->active_id + " is generating");
    }
    had = static_cast<bool>(impl_->engine);
    impl_->engine.reset();
    impl_->info = engine::ModelInfo{};
    impl_->loaded_path.clear();
    if (had) {
      ++impl_->models_unloaded;
    }
  }
  if (had) {
    logging::info("model unloaded");
  }
  return had;
}

bool Session::has_model() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return static_cast<bool>(impl_->engine);
}

std::optional<engine::ModelInfo> Session::info() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (!impl_->engine) {
    return std::nullopt;
  }
  return impl_->info;
}

bool Session::is_loaded(const std::string& model_id_or_path) const {
  if (model_id_or_path.empty()) {
    return false;
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (!impl_->engine) {
    return false;
  }
  if (impl_->loaded_path == model_id_or_path) {
    return true;
  }
  if (normalized_path(std::filesystem::path(model_id_or_path)) == impl_->loaded_path) {
    return true;
  }
  return std::filesystem::path(impl_->loaded_path).stem() == model_id_or_path;
}

SessionMetrics Session::metrics() const {
  SessionMetrics out;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  out.requests_total = impl_->requests_total;
  out.requests_completed = impl_->requests_completed;
  out.requests_cancelled = impl_->requests_cancelled;
  out.requests_rejected = impl_->requests_rejected;
  out.requests_busy = impl_->requests_busy;
  out.models_loaded = impl_->models_loaded;
  out.models_unloaded = impl_->models_unloaded;
  out.tokens_generated = impl_->tokens_generated;
  out.uptime_ms = elapsed_ms(impl_->started);
  return out;
}

std::int64_t Session::peak_resident_bytes() const {
  const std::optional<std::uint64_t> peak = memory::peak_resident_bytes();
  return peak.has_value() ? static_cast<std::int64_t>(*peak) : -1;
}

void Session::preflight(const GenerateRequest& request) const {
  std::shared_ptr<engine::Engine> engine;
  engine::ModelInfo model_info;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->engine) {
      throw Error(ErrorCode::model_not_loaded,
                  "no model is loaded; load one with POST /v1/models/load first");
    }
    engine = impl_->engine;
    model_info = impl_->info;
  }
  if (!request.model.empty() && !is_loaded(request.model)) {
    throw Error(ErrorCode::model_not_loaded,
                "model '" + request.model +
                    "' is not the loaded model; only one model can be loaded at a time "
                    "(load it with POST /v1/models/load)");
  }
  if (request.prompt.empty()) {
    throw Error(ErrorCode::invalid_request, "prompt must not be empty");
  }
  if (static_cast<std::int64_t>(request.prompt.size()) > options_.max_prompt_bytes) {
    throw Error(ErrorCode::invalid_request, "prompt is " + std::to_string(request.prompt.size()) +
                                                " bytes, over the configured limit of " +
                                                std::to_string(options_.max_prompt_bytes) +
                                                " bytes");
  }
  if (!request.system_prompt.empty() && !request.chat) {
    throw Error(ErrorCode::invalid_request, "system requires chat to be true");
  }
  const std::vector<std::int32_t> tokens = build_prompt_tokens(*engine, request);
  if (tokens.empty()) {
    throw Error(ErrorCode::invalid_request, "prompt produced no tokens");
  }
  const std::int64_t context = model_info.context_limit;
  if (static_cast<std::int64_t>(tokens.size()) + request.options.max_new_tokens > context) {
    throw Error(ErrorCode::context_length_exceeded,
                "prompt tokens (" + std::to_string(tokens.size()) + ") plus max_new_tokens (" +
                    std::to_string(request.options.max_new_tokens) +
                    ") exceed the model context of " + std::to_string(context) + " tokens");
  }
}

bool Session::begin(const std::string& request_id) {
  if (request_id.empty()) {
    return false;
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (!impl_->active_id.empty()) {
    // Any in-flight request holds the slot, including one with the same id: a
    // duplicate request is refused rather than silently run twice.
    return false;
  }
  impl_->active_id = request_id;
  impl_->cancel_requested = false;  // a fresh request starts uncancelled
  active_.store(true);
  return true;
}

void Session::end(const std::string& request_id) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->active_id != request_id) {
    return;  // someone else holds the slot; nothing to release
  }
  impl_->active_id.clear();
  impl_->cancel_requested = false;
  active_.store(false);
}

std::string Session::active_request_id() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->active_id;
}

GenerateOutcome Session::generate(const GenerateRequest& request,
                                  const generation::TokenCallback& on_token) {
  GenerateOutcome outcome;

  std::shared_ptr<engine::Engine> engine;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->engine) {
      throw Error(ErrorCode::model_not_loaded,
                  "no model is loaded; load one with POST /v1/models/load first");
    }
    engine = impl_->engine;
    if (impl_->active_id != request.request_id) {
      if (!impl_->active_id.empty()) {
        ++impl_->requests_busy;
        outcome.busy = true;
        return outcome;
      }
      impl_->active_id = request.request_id;
      impl_->cancel_requested = false;
    }
    active_.store(true);
  }

  // Releases the slot on every exit path, including exceptions. end() ignores an id it
  // no longer holds, so a duplicate release is harmless.
  struct SlotGuard {
    Session& session;
    std::string id;
    ~SlotGuard() { session.end(id); }
  } guard{*this, request.request_id};

  const auto is_cancelled = [this, &request]() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->cancel_requested && impl_->active_id == request.request_id;
  };

  generation::GenerationResult result = engine->generate_text(
      request.prompt, request.chat, request.system_prompt, request.options, on_token, is_cancelled);

  const bool cancelled = result.finish_reason == generation::FinishReason::cancelled;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (cancelled) {
      ++impl_->requests_cancelled;
    } else {
      ++impl_->requests_completed;
    }
    impl_->tokens_generated += result.metrics.generated_tokens;
  }

  outcome.result = std::move(result);
  return outcome;
}

bool Session::cancel(const std::string& request_id) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->active_id.empty() || impl_->active_id != request_id) {
    return false;
  }
  impl_->cancel_requested = true;
  logging::info("cancel requested for request ", request_id);
  return true;
}

void Session::record_request() {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  ++impl_->requests_total;
}

void Session::record_rejected() {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  ++impl_->requests_rejected;
}

void Session::record_busy() {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  ++impl_->requests_busy;
}

}  // namespace kasalix::api
