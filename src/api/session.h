#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "engine/engine.h"
#include "generation/generator.h"

namespace kasalix::api {

// One model file as the engine knows it. `supported` comes from actually parsing the
// file's header and configuration, never from its name or extension.
struct ModelEntry {
  std::string id;
  std::string path;
  bool supported = false;
  std::string error_code;  // set when supported == false
  std::string error_message;
  bool loaded = false;
};

struct SessionOptions {
  unsigned thread_count = 0;        // 0 = hardware concurrency (same rule as the CLI)
  std::int64_t context_limit = 0;   // 0 = the model's advertised context
  std::filesystem::path model_dir;  // scanned for *.gguf; may be empty
  std::int64_t max_prompt_bytes = 8 * 1024 * 1024;
};

// A generation request as the HTTP layer validated it. Everything here is already
// range-checked; Session refuses to run without a loaded model.
struct GenerateRequest {
  std::string request_id;
  std::string model;  // empty = the currently loaded model
  std::string prompt;
  bool chat = false;
  std::string system_prompt;
  generation::GenerationOptions options;
};

struct GenerateOutcome {
  generation::GenerationResult result;
  bool busy = false;  // another generation was already running
};

// Counters exposed by GET /v1/metrics.
struct SessionMetrics {
  std::int64_t requests_total = 0;
  std::int64_t requests_completed = 0;
  std::int64_t requests_cancelled = 0;
  std::int64_t requests_rejected = 0;  // validation failures before any inference
  std::int64_t requests_busy = 0;
  std::int64_t models_loaded = 0;
  std::int64_t models_unloaded = 0;
  std::int64_t tokens_generated = 0;
  double uptime_ms = 0.0;
};

// Owns exactly one loaded model plus the registry scan, and tracks in-flight requests
// so they can be cancelled and so a second generation request is refused with `busy`
// rather than silently interleaved (concurrency/batching is Version 7.0.0).
class Session {
 public:
  explicit Session(const SessionOptions& options);
  ~Session();

  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  const SessionOptions& options() const noexcept { return options_; }

  // Re-scans the model directory. Ids are file stems. Each file is probed with the
  // real loader (header + configuration only), so `supported` is measured.
  std::vector<ModelEntry> registry() const;

  // Loads by registry id or by path. Throws Error(model_load_failure) and friends
  // from the real loader; nothing is claimed to work before it has been executed.
  ModelEntry load(const std::string& model_id_or_path);

  // Unloads the current model (no-op when none is loaded). Returns true when a model
  // was released.
  bool unload();

  bool has_model() const;
  std::optional<engine::ModelInfo> info() const;
  bool is_loaded(const std::string& model_id_or_path) const;

  SessionMetrics metrics() const;
  std::int64_t peak_resident_bytes() const;

  // Validates a request against the loaded model *before* anything is streamed:
  // model loaded, chat support present, prompt builds, context fits. Throws the same
  // structured errors generate() would, so callers can answer with a status code.
  void preflight(const GenerateRequest& request) const;

  // Reserves the single generation slot for a request id. Returns false when another
  // request holds it (the API answers 429 busy). Pairs with end().
  bool begin(const std::string& request_id);
  void end(const std::string& request_id);

  // Runs one generation. Reserves the slot when begin() was not called first, and
  // always releases what it reserved. Refuses (outcome.busy = true, no inference)
  // when another request is already generating.
  GenerateOutcome generate(const GenerateRequest& request,
                           const generation::TokenCallback& on_token = {});

  // Cancels the in-flight generation request. Returns false when no request is running
  // or the id is unknown (the API maps that to a 404 with a structured code).
  bool cancel(const std::string& request_id);

  // Counters fed by the HTTP layer: every request received, every validation
  // rejection, every refusal because the slot was taken.
  void record_request();
  void record_rejected();
  void record_busy();

  bool generation_active() const noexcept { return active_.load(); }
  std::string active_request_id() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  SessionOptions options_;
  std::atomic<bool> active_{false};
};

}  // namespace kasalix::api
