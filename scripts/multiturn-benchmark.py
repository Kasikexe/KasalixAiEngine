#!/usr/bin/env python3
"""Compare prompt reuse across the same three-turn coding conversation."""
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
spec = importlib.util.spec_from_file_location('benchmark', ROOT / 'scripts/benchmark.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

CODE = '''from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal

@dataclass
class InvoiceLine:
    description: str
    quantity: int
    unit_price: Decimal
    discount: Decimal = Decimal("0")

    def total(self):
        return self.quantity * self.unit_price - self.discount

class Invoice:
    def __init__(self, customer_id, currency="USD"):
        self.customer_id = customer_id
        self.currency = currency
        self.lines = []
        self.created_at = datetime.now(timezone.utc)
        self.paid_at = None

    def add_line(self, description, quantity, unit_price, discount=Decimal("0")):
        if quantity < 1:
            raise ValueError("quantity must be positive")
        self.lines.append(InvoiceLine(description, quantity, unit_price, discount))

    def subtotal(self):
        return sum((line.total() for line in self.lines), Decimal("0"))

    def apply_tax(self, rate):
        return self.subtotal() * rate

    def total(self, tax_rate=Decimal("0")):
        return self.subtotal() + self.apply_tax(tax_rate)

    def pay(self, paid_at=None):
        if self.paid_at is not None:
            raise ValueError("invoice is already paid")
        self.paid_at = paid_at or datetime.now(timezone.utc)

    def is_paid(self):
        return self.paid_at is not None

    def summary(self, tax_rate=Decimal("0")):
        return {"customer": self.customer_id, "currency": self.currency,
                "subtotal": str(self.subtotal()), "total": str(self.total(tax_rate)),
                "paid": self.is_paid()}
'''
FIRST = ('Help debug this Python invoice implementation. The discount is intended to apply per unit. '
         'Find the bug and suggest the smallest fix in at most two sentences.\n\n```python\n' + CODE + '\n```')
SECOND = ('The test runner says: test_quantity_discount FAILED: expected Decimal("24.00"), '
          'got Decimal("28.00") for quantity=3, unit_price=10, discount=2. '
          'Explain the failed assertion and give the corrected return expression. Keep it short.')
THIRD = ('The corrected test passes. What two additional edge cases would you test for this fix? '
         'Give a brief answer.')


def disk_snapshot():
    try:
        import psutil
        d = psutil.disk_io_counters()
        return {'read_bytes': d.read_bytes, 'write_bytes': d.write_bytes} if d else None
    except (ImportError, OSError):
        return None


def run_turn(url, messages, cache):
    body = {'model': 'local', 'messages': messages, 'stream': True, 'temperature': 0,
            'seed': 42, 'max_tokens': 48, 'cache_prompt': cache,
            'chat_template_kwargs': {'enable_thinking': False}}
    req = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    start = time.perf_counter()
    first = None
    fragments = []
    timings = None
    done = False
    with urllib.request.urlopen(req, timeout=900) as response:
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
                text = choice.get('delta', {}).get('content') or ''
                if text:
                    if first is None:
                        first = time.perf_counter() - start
                    fragments.append(text)
    if not done or timings is None or first is None:
        raise RuntimeError('Incomplete stream or missing response/timings')
    return {'time_to_first_text_seconds': first, 'elapsed_seconds': time.perf_counter() - start,
            'timings': timings, 'response': ''.join(fragments)}


def main():
    model = bench.DEFAULT_MODEL.resolve()
    bench.validate_model(model)
    server = ROOT / 'build/llama/bin/llama-server.exe'
    if not server.is_file():
        raise SystemExit('Missing backend')
    with socket.socket() as sock:
        try:
            sock.bind(('127.0.0.1', 18085))
        except OSError:
            raise SystemExit('Port 18085 is in use')
    outdir = ROOT / 'benchmarks' / ('multiturn-' + dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    outdir.mkdir(parents=True)
    url = 'http://127.0.0.1:18085'
    cmd = [str(server), '--model', str(model), '--device', 'Vulkan0', '--cpu-moe',
           '--moe-cache-mib', '4096', '--moe-cache-cpu-share', '1', '--threads', '12',
           '--load-mode', 'mmap', '--ctx-size', '4096', '--batch-size', '128',
           '--ubatch-size', '32', '--parallel', '1', '--host', '127.0.0.1', '--port', '18085', '--no-warmup']
    result = {'status': 'starting', 'command': cmd, 'turns': [], 'scripted_user_messages': [FIRST, SECOND, THIRD],
              'notes': ['The second phase replays the same user inputs and first-phase assistant outputs.',
                        'Cache-on always runs first; OS caches and download activity can affect comparisons.',
                        'System disk counters include unrelated applications and may not capture all storage behavior.',
                        'CPU-versus-storage bottleneck cannot be established by these timings alone.']}
    process = None
    counters = None
    try:
        with (outdir / 'backend.log').open('wb') as log:
            process = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            counters = bench.ProcessCounters(process.pid)
            start = time.perf_counter()
            bench.wait_ready(url, process, 300)
            result['ready_seconds'] = time.perf_counter() - start
            print(f"Server ready in {result['ready_seconds']:.1f}s.", flush=True)
            saved_answers = []
            for cache in (True, False):
                messages = []
                for i, prompt in enumerate((FIRST, SECOND, THIRD)):
                    messages.append({'role': 'user', 'content': prompt})
                    print(f"{'Reuse on' if cache else 'Reuse off'}, turn {i+1}...", flush=True)
                    before_disk = disk_snapshot()
                    before_process = counters.sample()
                    turn = run_turn(url, messages, cache)
                    after_disk = disk_snapshot()
                    turn.update(phase='reuse_on' if cache else 'reuse_off', turn=i+1,
                                process_before=before_process, process_after=counters.sample(),
                                system_disk_before=before_disk, system_disk_after=after_disk)
                    result['turns'].append(turn)
                    t = turn['timings']
                    print(f"  first {turn['time_to_first_text_seconds']:.2f}s; cached {t.get('cache_n')} tokens; "
                          f"processed {t.get('prompt_n')} tokens in {t.get('prompt_ms', 0)/1000:.2f}s; "
                          f"generation {t.get('predicted_per_second', 0):.2f} tok/s", flush=True)
                    if cache:
                        saved_answers.append(turn['response'])
                    # Replay exactly the same prior assistant messages in both phases.
                    messages.append({'role': 'assistant', 'content': saved_answers[i]})
                    (outdir / 'results.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf8')
            result['status'] = 'complete'
    except (OSError, RuntimeError, ValueError, KeyError) as e:
        result['status'] = 'failed'
        result['error'] = str(e)
        print(f'Benchmark failed: {e}', file=sys.stderr, flush=True)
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
        (outdir / 'results.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf8')
        print(f'Results: {outdir}', flush=True)
    return 0 if result['status'] == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main())
