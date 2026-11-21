#!/usr/bin/env python3
"""Run small, repeatable Qwen coding prompts; output must be reviewed before execution."""
import argparse
import datetime as dt
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / 'Model/Qwen3.8-Flash-Next-Uncensored-IQ2_XXS-00001-of-00002.gguf'
SERVER = ROOT / 'build/llama/bin/llama-server.exe'
TASKS = [
    ('unique', 'Write a Python function unique_in_order(items) that returns a new list containing each hashable item only once, preserving first occurrence order. It must handle an empty list. Return only the function code.'),
    ('merge', 'Write a Python function merge_intervals(intervals). Input is a list of [start, end] integer pairs where start <= end, in any order. Return a new list of merged [start, end] pairs sorted by start; intervals that overlap or touch must merge. Do not mutate the input. Handle empty input. Return only the function code.'),
    ('debug', 'Fix this Python function: def average_positive(nums): return sum(n for n in nums if n > 0) / len(nums). It should return the arithmetic mean of positive numbers only, or None when there are none. Return only the corrected function code.'),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--context', type=int, default=1024)
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--concise', action='store_true')
    args = parser.parse_args()
    if args.context < 256 or args.max_tokens < 1 or args.max_tokens >= args.context:
        parser.error('Context must be at least 256 and exceed the positive output limit')
    model = args.model.resolve()
    if not model.is_file() or not SERVER.is_file():
        raise SystemExit('Missing Qwen model or server; see README.md.')
    with socket.socket() as sock:
        try:
            sock.bind(('127.0.0.1', 18084))
        except OSError:
            raise SystemExit('Port 18084 is already in use; stop the other process before benchmarking.')
    output = ROOT / 'benchmarks' / ('coding-' + dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    output.mkdir(parents=True)
    cmd = [str(SERVER), '--model', str(model), '--device', 'Vulkan0', '--cpu-moe',
           '--moe-cache-mib', '4096', '--moe-cache-cpu-share', '1', '--threads', '12', '--load-mode', 'mmap', '--ctx-size', str(args.context),
           '--batch-size', '128', '--ubatch-size', '32', '--parallel', '1',
           '--host', '127.0.0.1', '--port', '18084', '--no-warmup']
    results = {'model': str(model), 'command': cmd, 'temperature': 0, 'max_tokens': args.max_tokens,
               'concise': args.concise, 'thinking': False, 'tasks': [], 'status': 'starting'}
    start = time.monotonic()
    process = None
    counters = None
    try:
        with (output / 'backend.log').open('wb') as log:
            process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            spec = importlib.util.spec_from_file_location('benchmark', ROOT / 'scripts/benchmark.py')
            benchmark = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(benchmark)
            counters = benchmark.ProcessCounters(process.pid)
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f'Server exited with code {process.returncode}')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:18084/health', timeout=2) as response:
                        if json.load(response).get('status') == 'ok':
                            break
                except (OSError, urllib.error.URLError):
                    pass
                if time.monotonic() - start > 300:
                    raise TimeoutError('Server startup timed out')
                time.sleep(0.5)
            results['startup_seconds'] = time.monotonic() - start
            print(f"Server ready in {results['startup_seconds']:.1f} s", flush=True)
            for name, prompt in TASKS:
                if args.concise:
                    prompt += ' Write concise code without comments, docstrings, or explanations.'
                print(f'Running {name} task...', flush=True)
                data = json.dumps({'model': 'local', 'messages': [{'role': 'user', 'content': prompt}],
                    'stream': False, 'temperature': 0, 'seed': 42, 'max_tokens': args.max_tokens,
                    'cache_prompt': False, 'chat_template_kwargs': {'enable_thinking': False}}).encode('utf-8')
                request = urllib.request.Request('http://127.0.0.1:18084/v1/chat/completions', data=data,
                                                 headers={'Content-Type': 'application/json'})
                request_start = time.monotonic()
                with urllib.request.urlopen(request, timeout=900) as response:
                    reply = json.load(response)
                choice = reply['choices'][0]
                result = {'name': name, 'prompt': prompt, 'elapsed_seconds': time.monotonic() - request_start,
                          'content': choice['message'].get('content'), 'finish_reason': choice.get('finish_reason'),
                          'usage': reply.get('usage'), 'timings': reply.get('timings'),
                          'process_counters': counters.sample()}
                results['tasks'].append(result)
                (output / 'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
                print(f"  {result['elapsed_seconds']:.1f} s; finish={result['finish_reason']}\n{result['content']}\n", flush=True)
            results['status'] = 'complete'
    except (OSError, RuntimeError, ValueError, KeyError) as e:
        results['status'] = 'failed'
        results['error'] = str(e)
        print(f'Evaluation failed: {e}', file=sys.stderr, flush=True)
    finally:
        if counters:
            counters.close()
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        (output / 'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'Results: {output}', flush=True)
    return 0 if results['status'] == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main())
