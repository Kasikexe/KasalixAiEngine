#!/usr/bin/env python3
"""End-to-end HTTP API test against a real model (enabled by -DKASALIX_MODEL_PATH=...).

Usage: api_real_model.py <path-to-kasalix-engine> <path-to-gguf>

The fixture-driven suite (tests/api/api_integration.py) proves the protocol; this script proves
the protocol carries *real inference*: a chat completion against actual weights, the same prompt
replayed through the SSE stream reassembling byte-identically, and the example client in
`examples/api_client.py` working as an external consumer. Standard library only.
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

FAILURES = []


def check(condition, message):
    if condition:
        print("  ok   - %s" % message)
    else:
        print("  FAIL - %s" % message)
        FAILURES.append(message)
    return condition


def section(title):
    print("\n== %s" % title)


def http(base, method, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(base + path, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


def json_body(raw):
    return json.loads(raw.decode("utf-8"))


def read_sse(stream):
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


def wait_for_port(process, timeout=120):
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


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    cli = os.path.abspath(sys.argv[1])
    model_path = os.path.abspath(sys.argv[2])

    process = subprocess.Popen(
        [cli, "serve", "--port", "0", "--model", model_path, "--quiet"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        port = wait_for_port(process)
        base = "http://127.0.0.1:%d" % port
        print("server up on port %d with %s" % (port, os.path.basename(model_path)))

        section("real model status")
        status, _, raw = http(base, "GET", "/v1/status")
        body = json_body(raw)
        check(status == 200 and body["model"] is not None, "the real model is reported as loaded")
        check(body["model"]["backend"] == "cpu", "the real model reports the cpu backend")
        check(body["model"]["prompt_format"] == "chatml",
              "the real model reports its prompt format")

        section("real chat completion (own inference)")
        payload = {"prompt": "What is the capital of France?",
                   "chat": True, "max_new_tokens": 24}
        status, _, raw = http(base, "POST", "/v1/generate", payload)
        eager = json_body(raw)
        check(status == 200, "POST /v1/generate returns 200 against real weights")
        check(bool(eager["output"].strip()), "the real model produced text")
        check(eager["generated_tokens"] > 0, "the real model produced tokens")
        check(eager["finish_reason"] in ("eos", "length"), "a real completion finishes cleanly")
        check("\ufffd" not in eager["output"],
              "the real model output decodes as valid UTF-8 (no replacement characters)")
        print("       output: %s" % eager["output"])

        section("the same prompt through the SSE stream")
        request = urllib.request.Request(base + "/v1/generate/stream",
                                         data=json.dumps(payload).encode("utf-8"),
                                         method="POST")
        request.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(request, timeout=600) as response:
            events = [(event, data) for event, data in read_sse(response)]
        kinds = [event for event, _ in events]
        deltas = "".join(data["delta"] for event, data in events if event == "token")
        done = events[-1][1]
        check(kinds[0] == "meta" and kinds[-1] == "done",
              "the real-model stream runs meta -> token* -> done")
        check(bool(deltas), "the real-model stream delivered token deltas")
        check(done["output"].startswith(deltas),
              "streamed deltas concatenate to a prefix of the reported output")
        check(done["output"] == eager["output"],
              "greedy stream reassembles byte-identically to the non-streaming response")
        check("\ufffd" not in done["output"],
              "the streamed output decodes as valid UTF-8 (no replacement characters)")

        section("the example client works as an external consumer")
        example = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "..", "..", "examples", "api_client.py")
        if os.path.exists(example):
            runner = [sys.executable, example, "--url", base]
            generated = subprocess.run(
                runner + ["generate", "Say hello in one short sentence.",
                          "--chat", "--max-new-tokens", "16"],
                capture_output=True, text=True, encoding="utf-8", timeout=600)
            check(generated.returncode == 0 and '"object": "generation"' in generated.stdout,
                  "examples/api_client.py gets a real completion (exit %d)" % generated.returncode)
            streamed = subprocess.run(
                runner + ["generate", "Say goodbye in one short sentence.",
                          "--chat", "--stream", "--max-new-tokens", "16"],
                capture_output=True, text=True, encoding="utf-8", timeout=600)
            check(streamed.returncode == 0 and '"finish_reason"' in streamed.stdout,
                  "examples/api_client.py consumes the SSE stream (exit %d)" % streamed.returncode)
        else:
            check(False, "examples/api_client.py exists")

        section("result")
        status, _, raw = http(base, "GET", "/v1/metrics")
        metrics = json_body(raw)
        check(status == 200 and metrics["tokens_generated"] > 0,
              "metrics accounted for the tokens this run generated")
    finally:
        process.terminate()
        try:
            returncode = process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            returncode = process.wait(timeout=30)

    if os.name == "nt":
        check(returncode is not None, "the server process stops when asked to stop")
    else:
        check(returncode == 0, "the server exits cleanly on SIGTERM (exit code %d)" % returncode)

    if FAILURES:
        print("\n%d real-model API check(s) FAILED" % len(FAILURES))
        return 1
    print("\nall real-model API checks passed (%s)" % os.path.basename(model_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())