#!/usr/bin/env python3
"""A small client for the Kasalix Engine HTTP API (docs/api.md).

Standard library only, on purpose: any language that can speak HTTP can use the API.

Start the server first:

    kasalix-engine serve --model models/smollm2-135m-instruct.Q2_K.gguf

Then, for example:

    python examples/api_client.py generate "Hello!" --chat --stream
    python examples/api_client.py generate "Write a haiku" --max-new-tokens 64 \\
        --temperature 0.8 --top-p 0.95 --seed 7
    python examples/api_client.py models
    python examples/api_client.py load smollm2-135m-instruct.Q2_K
    python examples/api_client.py status
    python examples/api_client.py metrics
    python examples/api_client.py cancel req-123
"""

import argparse
import json
import sys
import urllib.error
import urllib.request


def call(base, method, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(base + path, data=data, method=method)
    if body is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        try:
            return error.code, json.loads(raw)
        except json.JSONDecodeError:
            return error.code, {"error": {"code": "internal_error", "message": raw}}


def stream(base, body, timeout=600):
    """Prints streamed deltas as they arrive and returns the final done event."""
    request = urllib.request.Request(base + "/v1/generate/stream",
                                     data=json.dumps(body).encode("utf-8"), method="POST")
    request.add_header("Content-Type", "application/json")
    event = None
    done = None
    with urllib.request.urlopen(request, timeout=timeout) as response:
        while True:
            line = response.readline()
            if not line:
                break
            text = line.decode("utf-8")
            if text.startswith("event: "):
                event = text[len("event: "):].strip()
            elif text.startswith("data: "):
                data = json.loads(text[len("data: "):])
                if event == "token":
                    sys.stdout.write(data["delta"])
                    sys.stdout.flush()
                elif event == "done":
                    done = data
                    sys.stdout.write("\n")
                elif event == "error":
                    sys.stdout.write("\n")
                    print("error[%s]: %s" % (data["error"]["code"], data["error"]["message"]),
                          file=sys.stderr)
    return done


def show(status, body):
    print(json.dumps(body, indent=2, sort_keys=False))
    if status >= 400:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8086",
                        help="API base URL (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)

    generate = sub.add_parser("generate", help="generate a completion")
    generate.add_argument("prompt")
    generate.add_argument("--chat", action="store_true",
                          help="wrap the prompt in the model's chat template")
    generate.add_argument("--system", default="", help="system message (requires --chat)")
    generate.add_argument("--stream", action="store_true", help="print tokens as they arrive")
    generate.add_argument("--model", default="", help="loaded model id to use")
    generate.add_argument("--max-new-tokens", type=int, default=64)
    generate.add_argument("--temperature", type=float, default=0.0)
    generate.add_argument("--top-k", type=int, default=0)
    generate.add_argument("--top-p", type=float, default=1.0)
    generate.add_argument("--seed", type=int, default=None)

    for name in ("status", "health", "metrics", "capabilities", "models"):
        sub.add_parser(name, help="GET /%s" % ("health" if name == "health" else "v1/" + name))

    load = sub.add_parser("load", help="load a model by registry id or path")
    load.add_argument("model")
    sub.add_parser("unload", help="unload the current model")

    cancel = sub.add_parser("cancel", help="cancel an in-flight generation request")
    cancel.add_argument("request_id")

    args = parser.parse_args()
    base = args.url.rstrip("/")

    if args.command == "generate":
        body = {
            "prompt": args.prompt,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
        }
        if args.chat:
            body["chat"] = True
        if args.system:
            body["system"] = args.system
        if args.model:
            body["model"] = args.model
        if args.seed is not None:
            body["seed"] = args.seed
        if args.stream:
            done = stream(base, body)
            if done is None:
                print("error: the stream ended without a done event", file=sys.stderr)
                return 1
            print(json.dumps({"finish_reason": done["finish_reason"],
                              "generated_tokens": done["generated_tokens"],
                              "timings_ms": done["timings_ms"]}, indent=2))
            return 0
        status, response = call(base, "POST", "/v1/generate", body)
        show(status, response)
        return 0

    if args.command == "status":
        show(*call(base, "GET", "/v1/status"))
    elif args.command == "health":
        show(*call(base, "GET", "/health"))
    elif args.command == "metrics":
        show(*call(base, "GET", "/v1/metrics"))
    elif args.command == "capabilities":
        show(*call(base, "GET", "/v1/capabilities"))
    elif args.command == "models":
        show(*call(base, "GET", "/v1/models"))
    elif args.command == "load":
        show(*call(base, "POST", "/v1/models/load", {"model": args.model}))
    elif args.command == "unload":
        show(*call(base, "POST", "/v1/models/unload", {}))
    elif args.command == "cancel":
        show(*call(base, "POST", "/v1/generate/%s/cancel" % args.request_id))
    return 0


if __name__ == "__main__":
    sys.exit(main())
