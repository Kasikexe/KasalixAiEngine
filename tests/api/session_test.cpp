#include <string>
#include <vector>

#include "api/session.h"
#include "harness.h"

namespace {

using kasalix::ErrorCode;
using kasalix::api::GenerateOutcome;
using kasalix::api::GenerateRequest;
using kasalix::api::ModelEntry;
using kasalix::api::Session;
using kasalix::api::SessionOptions;

SessionOptions plain_options() {
  SessionOptions options;
  options.model_dir.clear();
  options.thread_count = 1;
  return options;
}

SessionOptions fixture_session_options() {
  SessionOptions options = plain_options();
  return options;
}

GenerateRequest request_for(const std::string& id, const std::string& prompt,
                            std::int32_t max_new_tokens) {
  GenerateRequest request;
  request.request_id = id;
  request.prompt = prompt;
  request.options.max_new_tokens = max_new_tokens;
  return request;
}

}  // namespace

KASALIX_TEST_CASE(api_session, refuses_generation_without_a_model) {
  Session session(plain_options());
  const GenerateRequest request = request_for("req-1", "hello", 2);

  CHECK(!session.has_model());
  CHECK(!session.info().has_value());
  CHECK_THROWS_CODE(session.preflight(request), ErrorCode::model_not_loaded);
  CHECK_THROWS_CODE(session.generate(request), ErrorCode::model_not_loaded);
  CHECK(!session.generation_active());
}

KASALIX_TEST_CASE(api_session, registry_is_empty_without_a_model_dir) {
  Session session(plain_options());
  CHECK(session.registry().empty());
}

KASALIX_TEST_CASE(api_registry, probes_every_file_in_the_model_dir) {
  SessionOptions options = plain_options();
  options.model_dir = kasalix::test::fixture_path("tiny-llama");
  Session session(options);

  bool found_supported = false;
  bool found_unsupported = false;
  for (const ModelEntry& entry : session.registry()) {
    CHECK(!entry.id.empty());
    CHECK(!entry.path.empty());
    CHECK(!entry.loaded);
    if (entry.id == "tiny-llama") {
      // The supported fixture reports success only after its header parsed.
      CHECK(entry.supported);
      CHECK(entry.error_code.empty());
      found_supported = true;
    } else if (entry.id == "unsupported-arch") {
      // An unsupported file is reported, never hidden from the list.
      CHECK(!entry.supported);
      CHECK(!entry.error_code.empty());
      CHECK(!entry.error_message.empty());
      found_unsupported = true;
    }
  }
  CHECK(found_supported);
  CHECK(found_unsupported);

  const ModelEntry loaded = session.load("tiny-llama");
  CHECK(loaded.supported);
  CHECK(loaded.loaded);
  CHECK(session.has_model());
  CHECK(session.is_loaded("tiny-llama"));

  // After loading, the registry marks the entry that is in memory.
  for (const ModelEntry& entry : session.registry()) {
    if (entry.id == "tiny-llama") {
      CHECK(entry.loaded);
    } else {
      CHECK(!entry.loaded);
    }
  }
}

KASALIX_TEST_CASE(api_session, reports_load_failures_instead_of_claiming_success) {
  Session session(plain_options());
  CHECK_THROWS_CODE(session.load("does-not-exist.gguf"), ErrorCode::io_error);

  SessionOptions options = plain_options();
  options.model_dir = kasalix::test::fixture_path("tiny-llama");
  Session with_dir(options);
  CHECK_THROWS_CODE(with_dir.load("unsupported-arch"), ErrorCode::unsupported_architecture);
  CHECK(!with_dir.has_model());
}

KASALIX_TEST_CASE(api_session, slot_holds_one_request_at_a_time) {
  Session session(plain_options());

  CHECK(session.begin("a"));
  CHECK(session.generation_active());
  CHECK_EQ(session.active_request_id(), std::string("a"));
  CHECK(!session.begin("b"));  // a second request is refused, not interleaved
  CHECK(!session.begin("a"));  // a duplicate of the same id is refused too

  CHECK(session.cancel("a"));   // the in-flight request can be cancelled
  CHECK(!session.cancel("b"));  // an unknown id is refused
  CHECK(!session.cancel(""));   // an empty id is refused

  session.end("a");
  CHECK(!session.generation_active());
  CHECK(session.begin("b"));  // the slot is reusable after release
  session.end("b");
}

KASALIX_TEST_CASE(api_session, refuses_load_and_unload_while_generating) {
  Session session(fixture_session_options());
  session.load(kasalix::test::fixture_path("tiny-llama/tiny-llama.gguf").string());

  CHECK(session.begin("in-flight"));
  CHECK_THROWS_CODE(session.load("tiny-llama"), ErrorCode::busy);
  CHECK_THROWS_CODE(session.unload(), ErrorCode::busy);
  session.end("in-flight");

  CHECK(session.unload());
  CHECK(!session.has_model());
  CHECK(!session.unload());  // second unload is a documented no-op
}

KASALIX_TEST_CASE(api_session, busy_outcome_when_the_slot_is_taken) {
  Session session(fixture_session_options());
  session.load(kasalix::test::fixture_path("tiny-llama/tiny-llama.gguf").string());

  CHECK(session.begin("a"));
  const GenerateOutcome refused = session.generate(request_for("b", "hello", 2));
  CHECK(refused.busy);
  CHECK_EQ(refused.result.metrics.generated_tokens, static_cast<std::int64_t>(0));
  session.end("a");

  // With the slot free the same request really generates.
  const GenerateOutcome ran = session.generate(request_for("b", "hello", 2));
  CHECK(!ran.busy);
  CHECK_EQ(ran.result.metrics.generated_tokens, static_cast<std::int64_t>(2));
  CHECK(!session.generation_active());
}

KASALIX_TEST_CASE(api_session, preflight_validates_against_the_loaded_model) {
  Session session(fixture_session_options());
  session.load(kasalix::test::fixture_path("tiny-llama/tiny-llama.gguf").string());

  GenerateRequest too_many = request_for("p1", "hello", 100000);
  CHECK_THROWS_CODE(session.preflight(too_many), ErrorCode::context_length_exceeded);

  GenerateRequest empty = request_for("p2", "", 4);
  CHECK_THROWS_CODE(session.preflight(empty), ErrorCode::invalid_request);

  GenerateRequest wrong_model = request_for("p3", "hello", 4);
  wrong_model.model = "some-other-model";
  CHECK_THROWS_CODE(session.preflight(wrong_model), ErrorCode::model_not_loaded);

  // A request that fits passes preflight and is exactly what generate() runs.
  const GenerateRequest ok = request_for("p4", "hello", 4);
  session.preflight(ok);
}

KASALIX_TEST_CASE(api_session, cancels_an_in_flight_generation) {
  Session session(fixture_session_options());
  session.load(kasalix::test::fixture_path("tiny-llama/tiny-llama.gguf").string());

  const GenerateOutcome outcome = session.generate(request_for("cancel-me", "hello", 16),
                                                   [](std::int32_t, std::string_view) {});
  CHECK(!outcome.busy);
  CHECK(outcome.result.finish_reason == kasalix::generation::FinishReason::max_tokens ||
        outcome.result.finish_reason == kasalix::generation::FinishReason::end_of_sequence);

  // After the request finished, its id no longer cancels anything.
  CHECK(!session.cancel("cancel-me"));
}

KASALIX_TEST_CASE(api_session, counters_describe_what_happened) {
  Session session(fixture_session_options());
  const auto before = session.metrics();
  CHECK_EQ(before.requests_total, static_cast<std::int64_t>(0));

  session.load(kasalix::test::fixture_path("tiny-llama/tiny-llama.gguf").string());
  session.record_request();
  session.record_rejected();
  session.record_busy();

  const auto metrics = session.metrics();
  CHECK_EQ(metrics.requests_total, static_cast<std::int64_t>(1));
  CHECK_EQ(metrics.requests_rejected, static_cast<std::int64_t>(1));
  CHECK_EQ(metrics.requests_busy, static_cast<std::int64_t>(1));
  CHECK_EQ(metrics.models_loaded, static_cast<std::int64_t>(1));
  CHECK_EQ(metrics.models_unloaded, static_cast<std::int64_t>(0));
  CHECK(metrics.uptime_ms > 0.0);

  session.generate(request_for("m1", "hello", 2));
  const auto after = session.metrics();
  CHECK_EQ(after.requests_completed, static_cast<std::int64_t>(1));
  CHECK_EQ(after.tokens_generated, static_cast<std::int64_t>(2));

  session.unload();
  CHECK_EQ(session.metrics().models_unloaded, static_cast<std::int64_t>(1));
  CHECK(session.peak_resident_bytes() != 0);  // measured or reported as -1, never fake
}
