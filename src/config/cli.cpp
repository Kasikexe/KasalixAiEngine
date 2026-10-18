#include "config/cli.h"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "api/server.h"
#include "api/session.h"
#include "common/error.h"
#include "common/json.h"
#include "engine/engine.h"
#include "logging/log.h"
#include "memory/process_memory.h"
#include "version.h"

namespace kasalix::cli {
namespace {

constexpr std::int64_t kMaxPromptFileBytes = 8 * 1024 * 1024;
constexpr std::int64_t kMaxNewTokens = 1'000'000;

std::int64_t parse_integer(const std::string& flag, const std::string& text, std::int64_t minimum,
                           std::int64_t maximum) {
  std::int64_t value = 0;
  const char* begin = text.data();
  const char* end = text.data() + text.size();
  const auto [pointer, error] = std::from_chars(begin, end, value);
  if (error != std::errc() || pointer != end) {
    throw Error(ErrorCode::invalid_request,
                "option '" + flag + "' requires an integer, got '" + text + "'");
  }
  if (value < minimum || value > maximum) {
    throw Error(ErrorCode::invalid_request,
                "option '" + flag + "' must be between " + std::to_string(minimum) + " and " +
                    std::to_string(maximum) + ", got " + std::to_string(value));
  }
  return value;
}

double parse_number(const std::string& flag, const std::string& text, double minimum,
                    double maximum) {
  std::size_t consumed = 0;
  double value = 0.0;
  try {
    value = std::stod(text, &consumed);
  } catch (const std::exception&) {
    throw Error(ErrorCode::invalid_request,
                "option '" + flag + "' requires a number, got '" + text + "'");
  }
  if (consumed != text.size() || !std::isfinite(value) || value < minimum || value > maximum) {
    throw Error(ErrorCode::invalid_request, "option '" + flag + "' must be between " +
                                                std::to_string(minimum) + " and " +
                                                std::to_string(maximum) + ", got '" + text + "'");
  }
  return value;
}

std::string read_prompt_file(const std::string& path) {
  if (path == "-") {
    std::ostringstream buffer;
    buffer << std::cin.rdbuf();
    const std::string text = buffer.str();
    if (static_cast<std::int64_t>(text.size()) > kMaxPromptFileBytes) {
      throw Error(ErrorCode::invalid_request, "stdin prompt exceeds the 8 MiB limit");
    }
    return text;
  }

  std::error_code size_error;
  const std::uintmax_t size = std::filesystem::file_size(path, size_error);
  if (size_error) {
    throw Error(ErrorCode::io_error,
                "cannot read prompt file '" + path + "': " + size_error.message());
  }
  if (size > static_cast<std::uintmax_t>(kMaxPromptFileBytes)) {
    throw Error(ErrorCode::invalid_request, "prompt file exceeds the 8 MiB limit");
  }
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw Error(ErrorCode::io_error, "cannot open prompt file '" + path + "'");
  }
  std::ostringstream buffer;
  buffer << stream.rdbuf();
  return buffer.str();
}

std::string megabytes(std::int64_t bytes) {
  std::ostringstream out;
  out.setf(std::ios::fixed);
  out.precision(1);
  out << (static_cast<double>(bytes) / (1024.0 * 1024.0));
  return out.str();
}

std::string millis(double value) {
  std::ostringstream out;
  out.setf(std::ios::fixed);
  out.precision(2);
  out << value;
  return out.str();
}

std::string printable_or_none(const std::string& value) {
  return value.empty() ? "none" : value;
}

void print_inspect_human(const engine::ModelInfo& info) {
  std::printf("model_file:      %s\n", info.model_file.c_str());
  std::printf("model_name:      %s\n", info.model_name.c_str());
  std::printf("format:          %s\n", info.format_version.c_str());
  std::printf("architecture:    %s\n", info.architecture.c_str());
  std::printf("quantization:    %s\n", info.quantization.c_str());
  std::printf("tokenizer:       %s (byte-level BPE, pre-tokenizer %s), vocab %lld\n",
              info.tokenizer_model.c_str(), info.tokenizer_pre.c_str(),
              static_cast<long long>(info.vocabulary_size));
  std::printf("context:         %lld tokens (active limit %lld)\n",
              static_cast<long long>(info.context_length),
              static_cast<long long>(info.context_limit));
  std::printf("layers:          %lld, hidden %lld, heads %lld/%lld, ffn %lld\n",
              static_cast<long long>(info.layer_count), static_cast<long long>(info.hidden_size),
              static_cast<long long>(info.head_count), static_cast<long long>(info.head_count_kv),
              static_cast<long long>(info.feed_forward_size));
  std::printf("weights:         %s MiB (%s output embedding)\n",
              megabytes(info.weight_bytes).c_str(), info.tied_output ? "tied" : "separate");
  std::printf("prompt_format:   %s\n", printable_or_none(info.prompt_format).c_str());
  std::printf("backend:         %s (%u threads, device %s)\n", info.backend.c_str(),
              info.thread_count, info.device.c_str());
  std::printf("load_time:       %s ms\n", millis(info.load_ms).c_str());
  std::printf("capabilities:    text_input=%s text_output=%s chat=%s\n", "true", "true",
              info.chat_supported ? "true" : "false");
  if (info.tokenizer_unrepresentable_bytes > 0) {
    std::printf("tokenizer_note:  %lld byte value(s) have no token and are skipped\n",
                static_cast<long long>(info.tokenizer_unrepresentable_bytes));
  }
}

std::string inspect_json(const engine::ModelInfo& info) {
  using json::boolean;
  using json::integer;
  using json::number;
  using json::object;
  using json::quote;
  return object({
      {"model_file", quote(info.model_file)},
      {"model_name", quote(info.model_name)},
      {"format", quote(info.format_version)},
      {"architecture", quote(info.architecture)},
      {"quantization", quote(info.quantization)},
      {"tokenizer", quote(info.tokenizer_model)},
      {"tokenizer_pre", quote(info.tokenizer_pre)},
      {"tokenizer_unrepresentable_bytes", integer(info.tokenizer_unrepresentable_bytes)},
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

std::string run_json(const engine::ModelInfo& info, const generation::GenerationResult& result,
                     const std::optional<std::uint64_t>& peak_resident_bytes,
                     const std::string& peak_memory_source) {
  using json::integer;
  using json::number;
  using json::object;
  using json::quote;
  const metrics::GenerationMetrics& metrics = result.metrics;

  std::string memory_value = "null";
  if (peak_resident_bytes.has_value()) {
    memory_value = object({
        {"resident_bytes", integer(static_cast<std::int64_t>(*peak_resident_bytes))},
        {"source", quote(peak_memory_source)},
    });
  }

  return object({
      {"model_file", quote(info.model_file)},
      {"model_name", quote(info.model_name)},
      {"architecture", quote(info.architecture)},
      {"quantization", quote(info.quantization)},
      {"backend", quote(info.backend)},
      {"device", quote(info.device)},
      {"threads", integer(info.thread_count)},
      {"prompt_format", quote(info.prompt_format)},
      {"output", quote(result.text)},
      {"finish_reason", quote(std::string(generation::finish_reason_name(result.finish_reason)))},
      {"stop_token", integer(result.stop_token)},
      {"prompt_tokens", integer(metrics.prompt_tokens)},
      {"generated_tokens", integer(metrics.generated_tokens)},
      {"timings_ms", object({
                         {"model_load", number(metrics.model_load_ms, 2)},
                         {"time_to_first_token", number(metrics.time_to_first_token_ms, 2)},
                         {"prompt_processing", number(metrics.prompt_processing_ms, 2)},
                         {"generation", number(metrics.generation_ms, 2)},
                         {"total", number(metrics.total_ms, 2)},
                     })},
      {"throughput",
       object({
           {"prompt_tokens_per_second", number(metrics.prompt_tokens_per_second, 2)},
           {"generation_tokens_per_second", number(metrics.generation_tokens_per_second, 2)},
       })},
      {"peak_memory", memory_value},
  });
}

}  // namespace

std::string usage() {
  std::ostringstream out;
  out << "kasalix-engine " << kVersion << " - local LLM inference engine (CPU only)\n"
      << "\n"
      << "Usage:\n"
      << "  kasalix-engine run     --model PATH (--prompt TEXT | --prompt-file PATH)\n"
      << "                         [--chat] [--system TEXT] [--max-new-tokens N]\n"
      << "                         [--temperature T] [--top-k K] [--top-p P] [--seed N]\n"
      << "                         [--context N] [--threads N] [--json] [--quiet|--verbose]\n"
      << "  kasalix-engine inspect --model PATH [--json] [--quiet|--verbose]\n"
      << "  kasalix-engine serve   [--model PATH] [--model-dir DIR] [--host HOST] [--port N]\n"
      << "                         [--allow-remote] [--max-body-bytes N] [--keepalive N]\n"
      << "                         [--context N] [--threads N] [--quiet|--verbose]\n"
      << "  kasalix-engine version\n"
      << "  kasalix-engine help\n"
      << "\n"
      << "Options:\n"
      << "  --model PATH          GGUF model file (see docs/supported-models.md)\n"
      << "  --prompt TEXT         prompt text\n"
      << "  --prompt-file PATH    read the prompt from a file ('-' for stdin, max 8 MiB)\n"
      << "  --chat                wrap the prompt in the model's chat template (ChatML)\n"
      << "  --system TEXT         system message (requires --chat)\n"
      << "  --max-new-tokens N    maximum tokens to generate (default 64)\n"
      << "  --temperature T       sampling temperature, 0 <= T <= 10 (default 0: exact greedy)\n"
      << "  --top-k K             keep only the K highest-logit tokens (0 = disabled)\n"
      << "  --top-p P             nucleus sampling, 0 < P <= 1 (1 = disabled)\n"
      << "  --seed N              RNG seed for reproducible sampling (with --temperature > 0)\n"
      << "  --context N           cap the usable context (default: model context)\n"
      << "  --threads N           CPU worker threads (default: hardware concurrency)\n"
      << "  --json                print one JSON object instead of text (run/inspect)\n"
      << "  --host HOST           API bind address (default 127.0.0.1, loopback only)\n"
      << "  --port N              API port (default 8086; 0 lets the OS pick a free port)\n"
      << "  --allow-remote        permit a non-loopback bind (the API has no auth yet)\n"
      << "  --max-body-bytes N    largest accepted JSON request body (default 65536)\n"
      << "  --keepalive N         TCP keepalive seconds for API connections (default 5)\n"
      << "  --model-dir DIR       directory scanned for *.gguf models served by the API\n"
      << "  --quiet / --verbose   reduce / increase log detail\n"
      << "\n"
      << "Decoding stays exactly greedy (1.0.0 behaviour) unless a sampling option is\n"
      << "requested; the seed actually used is reported back so a run can be replayed.\n"
      << "'serve' runs the local HTTP API documented in docs/api.md.\n"
      << "Exit codes: 0 ok, 2 invalid request, 3 model/format failure, 4 context error,\n"
      << "5 internal error, 130 cancelled.\n";
  return out.str();
}

Options parse(int argc, char** argv) {
  Options options;
  bool command_seen = false;
  bool prompt_seen = false;
  bool prompt_file_seen = false;
  bool quiet = false;
  bool verbose = false;

  const auto require_value = [&](int& index, const std::string& flag) -> std::string {
    if (index + 1 >= argc) {
      throw Error(ErrorCode::invalid_request, "option '" + flag + "' requires a value");
    }
    ++index;
    return argv[index];
  };

  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "-h" || argument == "--help" || argument == "help") {
      options.command = Options::Command::help;
      command_seen = true;
    } else if (argument == "-V" || argument == "--version" || argument == "version") {
      options.command = Options::Command::version;
      command_seen = true;
    } else if (argument == "run") {
      options.command = Options::Command::run;
      command_seen = true;
    } else if (argument == "inspect") {
      options.command = Options::Command::inspect;
      command_seen = true;
    } else if (argument == "serve") {
      options.command = Options::Command::serve;
      command_seen = true;
    } else if (argument == "--temperature") {
      options.temperature =
          static_cast<float>(parse_number(argument, require_value(i, argument), 0.0, 10.0));
      options.sampling_seen = true;
    } else if (argument == "--top-k") {
      options.top_k = static_cast<std::int32_t>(
          parse_integer(argument, require_value(i, argument), 0, 1'000'000));
      options.sampling_seen = true;
    } else if (argument == "--top-p") {
      const double value = parse_number(argument, require_value(i, argument), 0.0, 1.0);
      if (value <= 0.0) {
        throw Error(ErrorCode::invalid_request, "--top-p must be greater than 0");
      }
      options.top_p = static_cast<float>(value);
      options.sampling_seen = true;
    } else if (argument == "--seed") {
      options.seed = parse_integer(argument, require_value(i, argument),
                                   std::numeric_limits<std::int64_t>::min(),
                                   std::numeric_limits<std::int64_t>::max());
      options.sampling_seen = true;
    } else if (argument == "--host") {
      options.host = require_value(i, argument);
    } else if (argument == "--port") {
      options.port =
          static_cast<int>(parse_integer(argument, require_value(i, argument), 0, 65535));
    } else if (argument == "--allow-remote") {
      options.allow_remote = true;
    } else if (argument == "--max-body-bytes") {
      options.max_body_bytes =
          parse_integer(argument, require_value(i, argument), 1024, 16 * 1024 * 1024);
    } else if (argument == "--keepalive") {
      options.keepalive_seconds =
          static_cast<int>(parse_integer(argument, require_value(i, argument), 1, 3600));
    } else if (argument == "--model-dir") {
      options.model_dir = require_value(i, argument);
    } else if (argument == "--model") {
      options.model_path = require_value(i, argument);
    } else if (argument == "--prompt") {
      options.prompt = require_value(i, argument);
      prompt_seen = true;
    } else if (argument == "--prompt-file") {
      options.prompt_file = require_value(i, argument);
      prompt_file_seen = true;
    } else if (argument == "--system") {
      options.system_prompt = require_value(i, argument);
    } else if (argument == "--chat") {
      options.chat = true;
    } else if (argument == "--max-new-tokens") {
      options.max_new_tokens =
          parse_integer(argument, require_value(i, argument), 1, kMaxNewTokens);
    } else if (argument == "--context") {
      options.context_limit = parse_integer(argument, require_value(i, argument), 1, 1'048'576);
    } else if (argument == "--threads") {
      options.thread_count =
          static_cast<unsigned>(parse_integer(argument, require_value(i, argument), 1, 1024));
    } else if (argument == "--json") {
      options.json_output = true;
    } else if (argument == "--quiet") {
      quiet = true;
    } else if (argument == "--verbose") {
      verbose = true;
    } else if (argument.rfind("--", 0) == 0) {
      throw Error(ErrorCode::invalid_request,
                  "option '" + argument +
                      "' is not implemented; run 'kasalix-engine help' for supported options");
    } else {
      throw Error(ErrorCode::invalid_request, "unexpected argument '" + argument + "'");
    }
  }

  if (quiet && verbose) {
    throw Error(ErrorCode::invalid_request, "--quiet and --verbose are mutually exclusive");
  }
  options.log_level =
      quiet ? logging::Level::warn : (verbose ? logging::Level::debug : logging::Level::info);

  if (!command_seen) {
    options.command = Options::Command::help;
  }
  if (options.command == Options::Command::inspect) {
    if (prompt_seen || prompt_file_seen || options.chat || !options.system_prompt.empty()) {
      throw Error(ErrorCode::invalid_request,
                  "prompt options are not valid for the 'inspect' command");
    }
  }
  if (options.command == Options::Command::run) {
    if (options.model_path.empty()) {
      throw Error(ErrorCode::invalid_request, "'run' requires --model PATH");
    }
    if (prompt_seen == prompt_file_seen) {
      throw Error(ErrorCode::invalid_request,
                  "'run' requires exactly one of --prompt TEXT or --prompt-file PATH");
    }
    if (!options.system_prompt.empty() && !options.chat) {
      throw Error(ErrorCode::invalid_request, "--system requires --chat");
    }
  }
  if (options.command == Options::Command::serve) {
    // Prompting and sampling belong to each API request; accepting them here would
    // silently do nothing, which this engine never does.
    if (prompt_seen || prompt_file_seen || options.chat || !options.system_prompt.empty() ||
        options.json_output || options.sampling_seen || options.max_new_tokens != 64) {
      throw Error(ErrorCode::invalid_request,
                  "--prompt/--chat/--system/--max-new-tokens/--json and sampling options "
                  "apply to 'run'; the API takes them per request (see docs/api.md)");
    }
  }
  return options;
}

int execute(const Options& options, const generation::CancelCheck& cancelled) {
  logging::set_level(options.log_level);

  switch (options.command) {
    case Options::Command::help:
    case Options::Command::version:
      return 0;
    case Options::Command::serve: {
      api::SessionOptions session_options;
      session_options.thread_count = options.thread_count;
      session_options.context_limit = options.context_limit;
      session_options.model_dir = options.model_dir;
      api::Session session(session_options);
      if (!options.model_path.empty()) {
        const api::ModelEntry entry = session.load(options.model_path.string());
        logging::info("preloaded model ", entry.id, " from ", entry.path);
      }

      api::ServerOptions server_options;
      server_options.host = options.host;
      server_options.port = options.port;
      server_options.allow_remote = options.allow_remote;
      server_options.max_body_bytes = options.max_body_bytes;
      server_options.keepalive_seconds = options.keepalive_seconds;

      api::ApiServer server(session, server_options);
      const int port = server.start();
      std::printf("Kasalix Engine %s API listening on http://%s:%d\n", kVersion,
                  options.host.c_str(), port);
      std::fflush(stdout);
      // SIGINT/SIGTERM stop the listener; the CLI's own flag covers a stop request
      // raised elsewhere. Either way, stop() drains and exits cleanly.
      while (!cancelled() && server.running()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      server.stop();
      logging::info("API stopped");
      return 0;
    }
    case Options::Command::inspect:
    case Options::Command::run:
      break;
  }

  if (options.model_path.empty()) {
    throw Error(ErrorCode::invalid_request, "--model PATH is required");
  }

  engine::EngineOptions engine_options;
  engine_options.thread_count = options.thread_count;
  engine_options.context_limit = options.context_limit;
  const std::unique_ptr<engine::Engine> engine =
      engine::Engine::load(options.model_path, engine_options);

  if (options.command == Options::Command::inspect) {
    if (options.json_output) {
      std::printf("%s\n", inspect_json(engine->info()).c_str());
    } else {
      print_inspect_human(engine->info());
    }
    return 0;
  }

  std::string prompt = options.prompt;
  if (!options.prompt_file.empty()) {
    prompt = read_prompt_file(options.prompt_file);
  }

  generation::GenerationOptions generation_options;
  generation_options.max_new_tokens = static_cast<std::int32_t>(options.max_new_tokens);
  generation_options.sampling.temperature = options.temperature;
  generation_options.sampling.top_k = options.top_k;
  generation_options.sampling.top_p = options.top_p;
  generation_options.sampling.seed = options.seed;
  if (options.seed.has_value() && options.temperature == 0.0F) {
    logging::warn(
        "--seed has no effect while --temperature is 0 (exact greedy decoding); "
        "the output reports seed_used=-1");
  }

  const generation::TokenCallback on_token =
      options.json_output ? generation::TokenCallback()
                          : generation::TokenCallback([](std::int32_t, std::string_view delta) {
                              std::fwrite(delta.data(), 1, delta.size(), stdout);
                              std::fflush(stdout);
                            });

  const generation::GenerationResult result = engine->generate_text(
      prompt, options.chat, options.system_prompt, generation_options, on_token, cancelled);

  if (options.json_output) {
    std::printf("%s\n", run_json(engine->info(), result, memory::peak_resident_bytes(),
                                 memory::measurement_source())
                            .c_str());
  } else {
    std::printf("\n");
    const metrics::GenerationMetrics& metrics = result.metrics;
    std::fprintf(stderr,
                 "[metrics] prompt_tokens=%lld generated_tokens=%lld finish=%s "
                 "ttft_ms=%.2f prompt_tps=%.2f generation_tps=%.2f total_ms=%.2f\n",
                 static_cast<long long>(metrics.prompt_tokens),
                 static_cast<long long>(metrics.generated_tokens),
                 std::string(generation::finish_reason_name(result.finish_reason)).c_str(),
                 metrics.time_to_first_token_ms, metrics.prompt_tokens_per_second,
                 metrics.generation_tokens_per_second, metrics.total_ms);
    if (const auto peak = memory::peak_resident_bytes(); peak.has_value()) {
      std::fprintf(stderr, "[metrics] peak_rss=%s MiB\n",
                   megabytes(static_cast<std::int64_t>(*peak)).c_str());
    }
  }

  return result.finish_reason == generation::FinishReason::cancelled ? 130 : 0;
}

}  // namespace kasalix::cli
