#!/usr/bin/env python3
"""Run repeatable, local llama.cpp measurements; Python standard library only."""
import argparse
import ctypes
from ctypes import wintypes
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / 'Model' / 'Qwen3.8-Flash-Next-Uncensored-IQ2_XXS-00001-of-00002.gguf'
PROMPTS = {
    'coding': ('Write a Python function merge_intervals(intervals) that merges overlapping '
               'and touching integer intervals without mutating the input. Include a docstring '
               'and five unittest cases, including a test for input mutation. Return only Python code.'),
    'short': 'Explain in three brief sentences how a mixture-of-experts language model works.\nAnswer:',
    'long': ('A local mixture-of-experts language model selects a small number of experts for each token. '
             'Experts may be stored in GPU memory, system memory, or on a solid-state drive. '
             'A cache keeps frequently used experts close to the processor. ' * 18
             + '\nSummarize the memory tradeoffs in two sentences.\nAnswer:'),
}


def validate_model(model):
    match = re.search(r'-(\d{5})-of-(\d{5})\.gguf$', model.name)
    if match:
        index, count = map(int, match.groups())
        if index != 1 or count < 1:
            raise ValueError('Select the first shard of the GGUF model')
        prefix = model.name[:match.start()]
        shards = [model.with_name(f'{prefix}-{i:05d}-of-{count:05d}.gguf') for i in range(1, count + 1)]
    else:
        if model.suffix.lower() != '.gguf':
            raise ValueError('Expected a GGUF model file')
        shards = [model]
    for path in shards:
        if not path.is_file():
            raise FileNotFoundError(f'Missing model shard: {path}')
        with path.open('rb') as f:
            if f.read(4) != b'GGUF':
                raise ValueError(f'Invalid GGUF header: {path}')
    return shards


class ProcessCounters:
    """Best-effort Windows per-process counters; transfer bytes are not physical disk bytes."""
    class IO(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in
                    ('read_ops', 'write_ops', 'other_ops', 'read_bytes', 'write_bytes', 'other_bytes')]

    class MEMORY(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
             'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
             'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage')]

    def __init__(self, pid):
        self.handle = None
        if os.name != 'nt':
            return
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.psapi = ctypes.WinDLL('psapi', use_last_error=True)
        self.kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.GetProcessIoCounters.argtypes = [wintypes.HANDLE, ctypes.POINTER(self.IO)]
        self.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(self.MEMORY), wintypes.DWORD]
        self.handle = self.kernel.OpenProcess(0x1000 | 0x0010, False, pid)

    def sample(self):
        if not self.handle:
            return {}
        result = {}
        mem = self.MEMORY()
        mem.cb = ctypes.sizeof(mem)
        if self.psapi.GetProcessMemoryInfo(self.handle, ctypes.byref(mem), mem.cb):
            result.update(working_set_bytes=mem.WorkingSetSize, peak_working_set_bytes=mem.PeakWorkingSetSize,
                          private_commit_bytes=mem.PrivateUsage, page_faults=mem.PageFaultCount)
        io = self.IO()
        if self.kernel.GetProcessIoCounters(self.handle, ctypes.byref(io)):
            result.update(io_read_bytes=io.read_bytes, io_write_bytes=io.write_bytes)
        return result

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def request_completion(url, prompt, tokens, timeout, chat=False):
    body = {'temperature': 0, 'seed': 42, 'stream': True, 'cache_prompt': False}
    if chat:
        endpoint = '/v1/chat/completions'
        body.update(model='local', messages=[{'role': 'user', 'content': prompt}],
                    max_tokens=tokens, chat_template_kwargs={'enable_thinking': False})
    else:
        endpoint = '/completion'
        body.update(prompt=prompt, n_predict=tokens)
    req = urllib.request.Request(url + endpoint, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    start = time.perf_counter()
    first = None
    text = []
    timings = None
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            payload = line[5:].strip()
            if payload == b'[DONE]':
                break
            event = json.loads(payload)
            if event.get('error'):
                raise RuntimeError(str(event['error']))
            if chat:
                content = ''.join(choice.get('delta', {}).get('content') or ''
                                  for choice in event.get('choices', []))
            else:
                content = event.get('content', '')
            if content:
                if first is None:
                    first = time.perf_counter() - start
                text.append(content)
            if 'timings' in event:
                timings = event['timings']
    if timings is None:
        raise RuntimeError('Server stream ended without final token timings')
    if first is None:
        raise RuntimeError('Server returned no visible generated text')
    return {'time_to_first_text_seconds': first, 'request_seconds': time.perf_counter() - start,
            'timings': timings, 'output': ''.join(text)}


def wait_ready(url, process, timeout):
    start = time.perf_counter()
    while time.perf_counter() - start < timeout:
        if process.poll() is not None:
            raise RuntimeError(f'Backend exited during startup (exit code {process.returncode})')
        try:
            with urllib.request.urlopen(url + '/health', timeout=2) as r:
                if r.status == 200 and json.load(r).get('status') == 'ok':
                    return
        except (OSError, ValueError, urllib.error.URLError):
            pass
        time.sleep(0.5)
    raise TimeoutError('Timed out waiting for model/server readiness')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--device', default='Vulkan0')
    parser.add_argument('--context', type=int, default=1024)
    parser.add_argument('--expert-cache-mib', type=int, default=4096)
    parser.add_argument('--cpu-share', type=float, default=0.0, help='fraction of expert-cache misses computed on CPU')
    parser.add_argument('--threads', type=int, default=None, help='CPU threads; omit for backend default')
    parser.add_argument('--threads-batch', type=int, help='CPU threads used during prompt processing')
    parser.add_argument('--cpu-moe-layers', type=int,
                        help='keep experts of the first N layers on the CPU (default: all)')
    parser.add_argument('--no-op-offload', action='store_true',
                        help='disable automatic GPU offload of operations on host weights')
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--short-only', action='store_true', help='run only the two short-prompt repetitions')
    parser.add_argument('--coding-decode', nargs='?', choices=['new', 'edit'], const='new',
                        help='generate or edit code on a fresh server and again warm')
    parser.add_argument('--ngram-draft', action='store_true', help='try drafting repeated token sequences during generation')
    parser.add_argument('--short-runs', type=int, default=2, help='number of short-prompt runs (default: 2; 0 runs only the long prompt)')
    parser.add_argument('--source-file', help='also measure a code-reading prompt using this UTF-8 file')
    parser.add_argument('--source-only', action='store_true', help='run only the source-file chat prompt')
    parser.add_argument('--batch-size', type=int, default=128, help='maximum logical prompt batch size')
    parser.add_argument('--ubatch-size', type=int, default=32, help='maximum physical prompt batch size')
    parser.add_argument('--port', type=int, default=18081)
    parser.add_argument('--timeout', type=int, default=3600, help='startup and each request timeout in seconds')
    parser.add_argument('--check', action='store_true', help='validate shards without starting the backend')
    args = parser.parse_args()
    if args.coding_decode and (args.source_file or args.short_only):
        parser.error('--coding-decode is a separate workload')
    if args.threads_batch is not None and args.threads_batch < 1:
        parser.error('--threads-batch must be positive')
    if args.cpu_moe_layers is not None and args.cpu_moe_layers < 0:
        parser.error('--cpu-moe-layers must be nonnegative')
    if args.source_only and not args.source_file:
        parser.error('--source-only requires --source-file')
    prompts = PROMPTS.copy()
    if args.coding_decode == 'edit':
        source = (ROOT / 'scripts/build_dashboard.py').read_text(encoding='utf-8')
        prompts['edit'] = ('Change the output filename from benchmark-dashboard.html to report.html. '
                           'Return the complete updated Python file verbatim, with no explanation.\n\n' + source)
    if args.source_file:
        if args.short_only:
            parser.error('--source-file cannot be combined with --short-only')
        try:
            source = Path(args.source_file).read_text(encoding='utf-8')
        except (OSError, UnicodeError) as e:
            parser.error(str(e))
        prompts['source'] = f'Explain the purpose of this source file in one sentence.\n\n{source}'
    if args.context < 256 or args.tokens < 1 or args.short_runs < 0 or (args.short_only and args.short_runs == 0) or args.expert_cache_mib < 0 or not 0 <= args.cpu_share <= 1 or (args.threads is not None and args.threads < 1) or args.batch_size < 1 or not 1 <= args.ubatch_size <= args.batch_size or not 1 <= args.port <= 65535 or args.timeout < 1:
        parser.error('invalid context, token count, cache size, port, or timeout')
    model = args.model.resolve()
    try:
        shards = validate_model(model)
    except (ValueError, OSError) as e:
        print(f'Cannot benchmark: {e}', file=sys.stderr)
        return 2
    print('Model shard headers found; this does not verify checksums or completeness.', flush=True)
    if args.check:
        return 0
    server = ROOT / 'build' / 'llama' / 'bin' / 'llama-server.exe'
    if not server.is_file():
        print('Backend missing; run scripts/build.ps1.', file=sys.stderr)
        return 2

    # Refuse to connect to an unrelated running service.
    import socket
    with socket.socket() as s:
        try:
            s.bind(('127.0.0.1', args.port))
        except OSError:
            print(f'Port {args.port} is unavailable; select a free port.', file=sys.stderr)
            return 2
    outdir = ROOT / 'benchmarks' / dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    outdir.mkdir(parents=True)
    url = f'http://127.0.0.1:{args.port}'
    expert_placement = ['--cpu-moe'] if args.cpu_moe_layers is None else ['--n-cpu-moe', str(args.cpu_moe_layers)]
    command = [str(server), '--model', str(model), '--device', args.device, *expert_placement,
               '--moe-cache-mib', str(args.expert_cache_mib), '--load-mode', 'mmap',
               '--ctx-size', str(args.context), '--parallel', '1', '--host', '127.0.0.1',
               '--port', str(args.port), '--batch-size', str(args.batch_size),
               '--ubatch-size', str(args.ubatch_size), '--no-warmup']
    command.extend(['--moe-cache-cpu-share', str(args.cpu_share)])
    if args.no_op_offload:
        command.append('--no-op-offload')
    if args.threads is not None:
        command.extend(['--threads', str(args.threads)])
    if args.threads_batch is not None:
        command.extend(['--threads-batch', str(args.threads_batch)])
    if args.ngram_draft:
        command.extend(['--spec-type', 'ngram-simple'])
    result = {'schema_version': 1, 'started_local': dt.datetime.now().astimezone().isoformat(),
              'configuration': vars(args) | {'model': str(model)}, 'command': command,
              'vulkan_environment': {k: os.environ[k] for k in ('GGML_VK_DISABLE_COOPMAT', 'GGML_VK_DISABLE_FUSION')
                                     if k in os.environ},
              'shards': [{'path': str(p), 'bytes': p.stat().st_size} for p in shards],
              'measurements': [], 'status': 'starting',
              'notes': ['OS file cache is uncontrolled; first run is not guaranteed cold.',
                        'I/O counters are process transfer bytes, not physical SSD traffic; mapped page I/O may not appear.',
                        'GPU VRAM usage and GPU cache hit rate are not sampled; consult backend log.',
                        'Time to first text includes network and prompt processing; token timings come from backend.']}
    process = None
    monitor = None
    stop = threading.Event()
    samples = []
    start = time.perf_counter()
    try:
        with (outdir / 'backend.log').open('wb') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            counters = ProcessCounters(process.pid)
            def sample_loop():
                while not stop.wait(1):
                    samples.append({'elapsed_seconds': time.perf_counter() - start, **counters.sample()})
            monitor = threading.Thread(target=sample_loop, daemon=True)
            monitor.start()
            print('Starting backend; model loading can take a long time...', flush=True)
            wait_ready(url, process, args.timeout)
            result['server_ready_seconds'] = time.perf_counter() - start
            result['after_load_counters'] = counters.sample()
            print(f"Server ready in {result['server_ready_seconds']:.1f} seconds.", flush=True)
            workload = ['short'] * args.short_runs + ([] if args.short_only else ['long'])
            if args.source_file:
                workload = ['source'] if args.source_only else [*workload, 'source']
            if args.coding_decode:
                workload = ['edit' if args.coding_decode == 'edit' else 'coding'] * 2
            for name in workload:
                print(f'Running {name} prompt...', flush=True)
                before = counters.sample()
                measurement = request_completion(url, prompts[name], args.tokens, args.timeout, chat=name in ('source', 'coding', 'edit'))
                measurement.update(name=name, before_counters=before, after_counters=counters.sample())
                result['measurements'].append(measurement)
                t = measurement['timings']
                print(f"  first text {measurement['time_to_first_text_seconds']:.2f}s; "
                      f"prompt {t.get('prompt_per_second', 0):.2f} tok/s; "
                      f"generation {t.get('predicted_per_second', 0):.2f} tok/s", flush=True)
            result['status'] = 'complete'
    except (OSError, RuntimeError, TimeoutError, ValueError) as e:
        result['status'] = 'failed'
        result['error'] = str(e)
        if process:
            result['backend_exit_code_at_failure'] = process.poll()
        print(f'Benchmark failed: {e}', file=sys.stderr, flush=True)
    finally:
        stop.set()
        if monitor:
            monitor.join(timeout=3)
            counters.close()
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        result['samples'] = samples
        (outdir / 'results.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'Results and backend log: {outdir}', flush=True)
        try:
            subprocess.run([sys.executable, str(ROOT / 'scripts/build_dashboard.py')], cwd=ROOT, check=True)
        except (OSError, subprocess.CalledProcessError) as e:
            print(f'Could not refresh dashboard: {e}', file=sys.stderr, flush=True)
    return 0 if result['status'] == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main())
