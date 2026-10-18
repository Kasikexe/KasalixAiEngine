#!/usr/bin/env python3
"""End-to-end test of the Kasalix Engine HTTP API (docs/api.md is the contract).

Usage: api_integration.py <path-to-kasalix-engine> <path-to-tiny-gguf>

The script spawns a real `serve` process on loopback and talks to it over HTTP using
only the Python standard library, because the point of 2.0.0 is that an *external*
client can get real answers out of the engine.
"""

import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

FAILURES = []
NOTES = []


def check(condition, message):
    if condition:
        print("  ok   - %s" % message)
    else:
        print("  FAIL - %s" % message)
        FAILURES.append(message)
    return condition


def section(title):
    print("\n== %s" % title)


def http(base, method, path, body=None, headers=None, timeout=60):
    """Sends one request and returns (status, headers, parsed-body-or-raw-bytes)."""
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(base + path, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return response.status, dict(response.headers), raw
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


def json_body(raw):
    return json.loads(raw.decode("utf-8"))


def error_code(raw):
    try:
        return json_body(raw)["error"]["code"]
    except Exception:  # noqa: BLE001 - any parse failure is a test failure below
        return None


def read_sse(stream):
    """Yields (event, data) pairs from a text/event-stream response."""
    event = None
    while True:
        line = stream.readline()
        if not line:
            return
        text = line.decode("utf-8")  # strict: the stream must be valid UTF-8
        if text.startswith("event: "):
            event = text[len("event: "):].strip()
        elif text.startswith("data: "):
            yield event, json.loads(text[len("data: "):])
        elif text.strip() == "":
            event = None


def wait_for_port(process, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        line = process.stdout.readline()
        if not line:
            break
        match = re.search(r"listening on http://[^:]+:(\d+)", line)
        if match:
            return int(match.group(1))
        if process.poll() is not None:
            break
    stderr = process.stderr.read() if process.poll() is not None else ""
    raise SystemExit("server did not report a port (exit=%s)\n%s" % (process.poll(), stderr))


def run_suite(base, model_path, model_dir):
    section("health and status")
    status, _, raw = http(base, "GET", "/health")
    body = json_body(raw)
    check(status == 200, "GET /health returns 200")
    check(body["status"] == "ok", "health reports status ok")
    check(body["version"].startswith("2."), "health reports the 2.x engine version")
    check(body["backend"] == "cpu", "health reports the cpu backend")

    status, _, raw = http(base, "GET", "/v1/status")
    body = json_body(raw)
    check(status == 200, "GET /v1/status returns 200")
    check(body["model"] is not None, "the preloaded model is reported")
    check(body["model"]["backend"] == "cpu", "status reports backend cpu")
    check(body["model"]["capabilities"]["gpu"] is False, "status never claims a GPU")
    check(body["in_flight"] is False, "nothing is in flight at rest")

    section("model registry")
    status, _, raw = http(base, "GET", "/v1/models")
    body = json_body(raw)
    check(status == 200, "GET /v1/models returns 200")
    ids = {entry["id"]: entry for entry in body["models"]}
    check("tiny-llama" in ids, "the supported fixture is listed by id")
    check(ids["tiny-llama"]["loaded"] is True, "the preloaded model is marked loaded")
    check(ids["tiny-llama"]["supported"] is True, "the supported fixture is marked supported")
    unsupported_path = os.path.join(model_dir, "unsupported-arch.gguf")
    if os.path.exists(unsupported_path):
        check("unsupported-arch" in ids, "the unsupported fixture is listed too")
        check(ids["unsupported-arch"]["supported"] is False,
              "an unsupported file is reported as unsupported")
        check(bool(ids["unsupported-arch"]["error"]["code"]),
              "the unsupported file carries a machine-readable error code")

    section("capabilities")
    status, _, raw = http(base, "GET", "/v1/capabilities")
    body = json_body(raw)
    check(status == 200, "GET /v1/capabilities returns 200")
    check(body["backend"] == "cpu" and body["gpu"] is False, "capabilities never claim a GPU")
    check("temperature" in body["sampling"] and "top_p" in body["sampling"],
          "capabilities document the sampling parameters")
    check(body["streaming"]["transport"] == "text/event-stream",
          "capabilities document the streaming transport")
    check(body["limits"]["max_body_bytes"] > 0, "capabilities document the body limit")

    section("generation")
    status, _, raw = http(base, "POST", "/v1/generate",
                          {"prompt": "hello world", "max_new_tokens": 4})
    body = json_body(raw)
    check(status == 200, "POST /v1/generate returns 200")
    check(body["object"] == "generation", "generate reports its object kind")
    check(isinstance(body["output"], str), "generate returns text output")
    check(body["finish_reason"] in ("eos", "length", "cancelled"),
          "generate reports a documented finish reason")
    check(body["generated_tokens"] >= 0, "generate reports the tokens it produced")
    check(body["timings_ms"]["total"] > 0, "generate reports real timings")
    check(bool(body["request_id"]), "generate echoes a request id")

    # Determinism: the default is exact greedy decoding (1.0.0 behaviour).
    status, _, first = http(base, "POST", "/v1/generate",
                            {"prompt": "hello world", "max_new_tokens": 6})
    status, _, second = http(base, "POST", "/v1/generate",
                             {"prompt": "hello world", "max_new_tokens": 6})
    check(json_body(first)["output"] == json_body(second)["output"],
          "greedy generation is reproducible across requests")

    # Sampling with an explicit seed must replay exactly the same tokens.
    seeded = {"prompt": "hello world", "max_new_tokens": 8,
              "temperature": 0.8, "top_k": 20, "top_p": 0.95, "seed": 12345}
    status, _, first = http(base, "POST", "/v1/generate", seeded)
    body = json_body(first)
    check(status == 200, "sampling parameters are accepted")
    check(body["seed_used"] == 12345, "the requested seed is reported back")
    status, _, second = http(base, "POST", "/v1/generate", seeded)
    check(json_body(first)["output"] == json_body(second)["output"],
          "the same seed replays the same sampled text")

    section("structured validation errors")
    cases = [
        ("unknown field", {"prompt": "hi", "temprature": 0.5}, 400, "invalid_request"),
        ("missing prompt", {"max_new_tokens": 4}, 400, "invalid_request"),
        ("empty prompt", {"prompt": ""}, 400, "invalid_request"),
        ("negative temperature", {"prompt": "hi", "temperature": -1}, 400, "invalid_request"),
        ("temperature over 10", {"prompt": "hi", "temperature": 11}, 400, "invalid_request"),
        ("top_p of zero", {"prompt": "hi", "top_p": 0}, 400, "invalid_request"),
        ("top_p over one", {"prompt": "hi", "top_p": 1.5}, 400, "invalid_request"),
        ("negative top_k", {"prompt": "hi", "top_k": -1}, 400, "invalid_request"),
        ("max_new_tokens zero", {"prompt": "hi", "max_new_tokens": 0}, 400, "invalid_request"),
        ("system without chat", {"prompt": "hi", "system": "be brief"}, 400, "invalid_request"),
        ("context overflow", {"prompt": "hi", "max_new_tokens": 100000}, 400,
         "context_length_exceeded"),
        ("wrong model", {"prompt": "hi", "model": "not-loaded"}, 409, "model_not_loaded"),
        ("stop ids not an array", {"prompt": "hi", "stop_token_ids": 7}, 400, "invalid_request"),
    ]
    for name, payload, expected_status, expected_code in cases:
        status, _, raw = http(base, "POST", "/v1/generate", payload)
        check(status == expected_status and error_code(raw) == expected_code,
              "%s -> %d %s (got %d %s)" % (name, expected_status, expected_code,
                                           status, error_code(raw)))

    status, _, raw = http(base, "POST", "/v1/generate", b'{"prompt": "hi",}')
    check(status == 400 and error_code(raw) == "invalid_request",
          "malformed JSON -> 400 invalid_request")
    status, _, raw = http(base, "POST", "/v1/generate", b'["not", "an", "object"]')
    check(status == 400 and error_code(raw) == "invalid_request",
          "non-object body -> 400 invalid_request")
    status, _, raw = http(base, "POST", "/v1/generate",
                          {"prompt": "hi", "request_id": "bad id with spaces"})
    check(status == 400 and error_code(raw) == "invalid_request",
          "an invalid request_id is refused")
    status, _, raw = http(base, "POST", "/v1/generate", {"prompt": "hi"},
                          headers={"X-Request-Id": "header-id"})
    check(status == 200 and json_body(raw)["request_id"] == "header-id",
          "X-Request-Id is honoured")
    status, _, raw = http(base, "POST", "/v1/generate", {"prompt": "hi", "request_id": "body-id"},
                          headers={"X-Request-Id": "header-id"})
    check(status == 400 and error_code(raw) == "invalid_request",
          "conflicting body and header request ids are refused")

    big = {"prompt": "x" * (200 * 1024), "max_new_tokens": 4}
    status, _, raw = http(base, "POST", "/v1/generate", big)
    check(status == 413 and error_code(raw) == "invalid_request",
          "an oversized request body -> 413 invalid_request")

    status, headers, raw = http(base, "GET", "/v1/generate")
    check(status == 405 and error_code(raw) == "invalid_request",
          "a wrong method -> 405 with a structured error")
    check("POST" in headers.get("Allow", ""), "the 405 response lists the allowed methods")
    status, _, raw = http(base, "GET", "/no/such/route")
    check(status == 404 and error_code(raw) == "not_found",
          "an unknown route -> 404 not_found")

    section("streaming")
    unicode_prompt = "héllo wörld — a prompt with multi-byte text: 😀 café ñ"
    status, _, raw = http(base, "POST", "/v1/generate",
                          {"prompt": unicode_prompt, "max_new_tokens": 8})
    reference = json_body(raw)["output"]

    request = urllib.request.Request(
        base + "/v1/generate/stream",
        data=json.dumps({"prompt": unicode_prompt, "max_new_tokens": 8}).encode("utf-8"),
        method="POST")
    request.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(request, timeout=120) as response:
        check(response.status == 200, "POST /v1/generate/stream returns 200")
        check(response.headers.get("Content-Type", "").startswith("text/event-stream"),
              "the stream uses text/event-stream")
        events = [(event, data) for event, data in read_sse(response)]
    kinds = [event for event, _ in events]
    check(kinds[0] == "meta", "the stream opens with a meta event")
    check(kinds[-1] == "done", "the stream closes with a done event")
    check("token" in kinds, "the stream carries token events")
    deltas = "".join(data["delta"] for event, data in events if event == "token")
    done = events[-1][1]
    check(done["output"].startswith(deltas),
          "streamed deltas concatenate to a prefix of the reported output")
    check(done["output"] == reference,
          "a streamed multi-byte prompt reassembles byte-identically to the "
          "non-streaming response")
    check(done["timings_ms"]["total"] > 0, "the done event carries timings")
    check(done["object"] == "generation.chunk", "the done event reports its object kind")

    section("cancellation, busy and metrics")
    cancel_id = "integration-cancel"
    long_request = urllib.request.Request(
        base + "/v1/generate/stream",
        data=json.dumps({"prompt": "hello world", "max_new_tokens": 120,
                         "request_id": cancel_id}).encode("utf-8"),
        method="POST")
    long_request.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(long_request, timeout=180) as stream:
        iterator = read_sse(stream)
        first_event, first_data = next(iterator)
        check(first_event == "meta" and first_data["request_id"] == cancel_id,
              "the stream acknowledges the client-supplied request id")

        # While that request holds the generation slot, another one must be refused.
        status, headers, raw = http(base, "POST", "/v1/generate",
                                    {"prompt": "hello world", "max_new_tokens": 4})
        if status == 429:
            check(error_code(raw) == "busy", "a second generation request -> 429 busy")
            check("Retry-After" in headers, "the busy response asks the client to retry")
        else:
            NOTES.append("the first generation finished before the busy check ran; "
                         "429 busy is covered deterministically by the C++ unit tests")
            check(status == 200, "the overlapping request still succeeded cleanly")

        status, _, raw = http(base, "POST", "/v1/generate/%s/cancel" % cancel_id)
        cancelled = status == 200 and json_body(raw)["cancelled"] is True
        check(cancelled, "POST /v1/generate/<id>/cancel cancels the in-flight request")

        events = [(event, data) for event, data in iterator]
    if cancelled:
        done = [data for event, data in events if event == "done"]
        check(bool(done) and done[0]["finish_reason"] == "cancelled",
              "the cancelled request reports finish_reason cancelled")
        check(not any(event == "error" for event, _ in events),
              "cancellation is not reported as an error")
    else:
        NOTES.append("generation finished before the cancel landed; "
                     "cancellation is covered deterministically by the C++ unit tests")

    status, _, raw = http(base, "POST", "/v1/generate/never-existed/cancel")
    check(status == 404 and error_code(raw) == "not_found",
          "cancelling an unknown request id -> 404 not_found")

    status, _, raw = http(base, "GET", "/v1/metrics")
    metrics = json_body(raw)
    check(status == 200, "GET /v1/metrics returns 200")
    check(metrics["requests"]["total"] > 0, "metrics count the requests served")
    check(metrics["requests"]["rejected"] > 0, "metrics count the rejected requests")
    check(metrics["requests"]["cancelled"] >= 0, "metrics report cancellations")
    check(metrics["models"]["loaded"] >= 1, "metrics count model loads")
    check("peak_memory" in metrics, "metrics report process memory")

    section("load and unload")
    status, _, raw = http(base, "POST", "/v1/models/unload")
    check(status == 200 and json_body(raw)["unloaded"] is True, "unloading reports success")

    status, _, raw = http(base, "POST", "/v1/generate", {"prompt": "hello world"})
    check(status == 409 and error_code(raw) == "model_not_loaded",
          "generating without a loaded model -> 409 model_not_loaded")

    status, _, raw = http(base, "POST", "/v1/models/load", {"model": "missing-model"})
    check(status == 404 and error_code(raw) == "io_error",
          "loading a missing model -> 404 io_error")

    if os.path.exists(unsupported_path):
        status, _, raw = http(base, "POST", "/v1/models/load", {"model": unsupported_path})
        check(status == 422 and error_code(raw) == "unsupported_architecture",
              "loading an unsupported model -> 422 unsupported_architecture")

    status, _, raw = http(base, "POST", "/v1/models/load", {"model": model_path})
    body = json_body(raw)
    check(status == 200 and body["object"] == "model.loaded",
          "loading a model by path works")
    status, _, raw = http(base, "POST", "/v1/generate",
                          {"prompt": "hello world", "max_new_tokens": 4})
    check(status == 200, "generation works again after a reload")
    status, _, raw = http(base, "POST", "/v1/models/load", {"model": "tiny-llama"})
    check(status == 200, "loading by registry id works")

    status, _, raw = http(base, "POST", "/v1/models/load", {"unexpected": "field"})
    check(status == 400 and error_code(raw) == "invalid_request",
          "an unknown field on load is refused")


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    cli = os.path.abspath(sys.argv[1])
    model_path = os.path.abspath(sys.argv[2])
    model_dir = os.path.dirname(model_path)
    socket.setdefaulttimeout(60)

    process = subprocess.Popen(
        [cli, "serve", "--port", "0", "--model", model_path, "--model-dir", model_dir,
         "--quiet"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        port = wait_for_port(process)
        print("server up on port %d" % port)
        run_suite("http://127.0.0.1:%d" % port, model_path, model_dir)
    finally:
        # POSIX: terminate() sends SIGTERM, which the server must turn into a graceful
        # shutdown with exit code 0. Windows has no signal to deliver here (Python's
        # terminate() is TerminateProcess), so the test only asserts that the process
        # stops; Ctrl+C in a console exercises the same path and is documented in
        # docs/troubleshooting.md.
        process.terminate()
        try:
            returncode = process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            returncode = process.wait(timeout=30)

    if os.name == "nt":
        check(returncode is not None, "the server process stops when asked to stop")
        NOTES.append("graceful SIGTERM shutdown is asserted on POSIX; on Windows the test "
                     "can only verify that the process stops")
    else:
        check(returncode == 0, "the server exits cleanly on SIGTERM (exit code %d)" % returncode)

    for note in NOTES:
        print("note: %s" % note)
    if FAILURES:
        print("\n%d API check(s) FAILED" % len(FAILURES))
        return 1
    print("\nall API checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
