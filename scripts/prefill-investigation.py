#!/usr/bin/env python3
"""Compare prompt batches in ABBA order with best-effort Windows resource counters."""
import datetime as dt
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load('bench', ROOT / 'scripts/benchmark.py')
multi = load('multi', ROOT / 'scripts/multiturn-benchmark.py')
try:
    import psutil
except ImportError:
    psutil = None


def disk():
    try:
        d = psutil.disk_io_counters() if psutil else None
        return {'read_bytes': d.read_bytes, 'write_bytes': d.write_bytes} if d else None
    except (OSError, RuntimeError):
        return None


def snapshot(proc, counters):
    try:
        ct = proc.cpu_times() if proc else None
        cpu = ct.user + ct.system if ct else None
    except (psutil.Error, OSError) if psutil else (OSError,):
        cpu = None
    return {'cpu_seconds': cpu, 'disk': disk(), 'process': counters.sample(),
            'available_ram_bytes': psutil.virtual_memory().available if psutil else None}


def completion(url, prompt, proc, counters):
    body = {'model': 'local', 'messages': [{'role': 'user', 'content': prompt}], 'stream': True,
            'cache_prompt': False, 'temperature': 0, 'seed': 42, 'max_tokens': 16,
            'chat_template_kwargs': {'enable_thinking': False}}
    request = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    before = snapshot(proc, counters)
    start = time.perf_counter()
    first = None
    first_snapshot = None
    timings = None
    text = []
    done = False
    with urllib.request.urlopen(request, timeout=900) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                done = True
                break
            if not data:
                continue
            event = json.loads(data)
            if event.get('error'):
                raise RuntimeError(str(event['error']))
            if event.get('timings'):
                timings = event['timings']
            for choice in event.get('choices', []):
                fragment = choice.get('delta', {}).get('content') or ''
                if fragment:
                    if first is None:
                        first = time.perf_counter() - start
                        first_snapshot = snapshot(proc, counters)
                    text.append(fragment)
    if not done or timings is None or first is None:
        raise RuntimeError('Incomplete streamed response')
    return {'first_text_seconds': first, 'request_seconds': time.perf_counter() - start,
            'timings': timings, 'before': before, 'at_first_text': first_snapshot,
            'after': snapshot(proc, counters), 'response': ''.join(text)}


def main():
    model = bench.DEFAULT_MODEL.resolve()
    bench.validate_model(model)
    server = ROOT / 'build/llama/bin/llama-server.exe'
    with socket.socket() as sock:
        try:
            sock.bind(('127.0.0.1', 18086))
        except OSError:
            raise SystemExit('Port 18086 is already in use')
    outdir = ROOT / 'benchmarks' / ('prefill-' + dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    outdir.mkdir(parents=True)
    results = {'status': 'running', 'prompt': multi.FIRST, 'runs': [],
        'notes': ['ABBA order, same prompt, generation limit 16, context 4096, cache_prompt=false.',
                  'Each run starts a new server; Windows file cache is not cleared.',
                  'System disk counts cover all disks and processes, not model reads alone.',
                  'CPU seconds are aggregated over all process threads, not GPU utilization.',
                  'at_first_text includes the time to generate and stream the first text.']}
    for index, micro in enumerate((32, 64, 64, 32), 1):
        cmd = [str(server), '--model', str(model), '--device', 'Vulkan0', '--cpu-moe',
               '--moe-cache-mib', '4096', '--moe-cache-cpu-share', '1', '--threads', '12',
               '--load-mode', 'mmap', '--ctx-size', '4096', '--batch-size', '128',
               '--ubatch-size', str(micro), '--parallel', '1', '--host', '127.0.0.1',
               '--port', '18086', '--no-warmup']
        process = None
        counters = None
        run = {'order': index, 'batch_size': 128, 'ubatch_size': micro, 'command': cmd}
        results['runs'].append(run)
        try:
            with (outdir / f'backend-{index}.log').open('wb') as log:
                process = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                counters = bench.ProcessCounters(process.pid)
                tracked = psutil.Process(process.pid) if psutil else None
                start = time.perf_counter()
                bench.wait_ready('http://127.0.0.1:18086', process, 300)
                run['load_seconds'] = time.perf_counter() - start
                print(f'Run {index}/4: batch 128, microbatch {micro}; ready in {run["load_seconds"]:.1f}s.', flush=True)
                run['measurement'] = completion('http://127.0.0.1:18086', multi.FIRST, tracked, counters)
                m = run['measurement']
                print(f'  first text {m["first_text_seconds"]:.2f}s; '
                      f'prompt {m["timings"]["prompt_per_second"]:.2f} tok/s.', flush=True)
                run['status'] = 'complete'
        except (OSError, RuntimeError, ValueError, KeyError) as e:
            run['status'] = 'failed'
            run['error'] = str(e)
            run['backend_exit_code'] = process.poll() if process else None
            print(f'  Failed: {e}', file=sys.stderr, flush=True)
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
            (outdir / 'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf8')
    results['status'] = 'complete' if all(r['status'] == 'complete' for r in results['runs']) else 'partial'
    (outdir / 'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf8')
    print(f'Results: {outdir}', flush=True)
    return 0 if results['status'] == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main())
