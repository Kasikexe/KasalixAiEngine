#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "api/session.h"

namespace kasalix::api {

// Service settings (§5.1 "Service" group). Every field has a CLI flag and a
// documented default; nothing here is accepted without an effect.
struct ServerOptions {
  std::string host = "127.0.0.1";
  int port = 8086;
  // Binding anywhere except loopback requires this flag: without authentication
  // (10.0.0) a non-loopback bind would expose generation to the network.
  bool allow_remote = false;
  // Largest accepted JSON request body.
  std::int64_t max_body_bytes = 64 * 1024;
  // TCP keepalive for accepted connections (seconds).
  int keepalive_seconds = 5;
};

// Runs the local HTTP API until stop() is called or SIGINT/SIGTERM arrives.
// Returns the process exit code (0 on a clean shutdown).
class ApiServer {
 public:
  ApiServer(Session& session, ServerOptions options);
  ~ApiServer();

  ApiServer(const ApiServer&) = delete;
  ApiServer& operator=(const ApiServer&) = delete;

  // Binds the socket and starts accepting on a background thread. Throws
  // Error(backend_unavailable) when the address cannot be bound.
  // Returns the actual bound port (useful when options.port == 0).
  int start();

  // Requests a graceful shutdown: stop accepting, let the in-flight request finish
  // (or cancel it after `drain_ms`), then release resources. Idempotent.
  void stop();

  bool running() const noexcept;
  int port() const noexcept;

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace kasalix::api
