#!/usr/bin/env python3
"""Check the MiniCPM projector with a synthetic image; no user images are used."""
import argparse
import base64
import datetime as dt
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('benchmark', ROOT / 'scripts/benchmark.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
MODELS = [('Q4_K_M', ROOT / 'Model/MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf'),
          ('Q8_0', ROOT / 'Model/MiniCPM-V-4_7-35B-A3B-Q8_0.gguf')]
PROJECTOR = ROOT / 'Model/mmproj-model-f16.gguf'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tuned-q4', action='store_true', help='verify the tuned 4-bit profile with the projector')
    args = parser.parse_args()
    models = MODELS[:1] if args.tuned_q4 else MODELS
    for _, model in models:
        bench.validate_model(model)
    if not PROJECTOR.is_file() or PROJECTOR.open('rb').read(4) != b'GGUF':
        raise SystemExit('Missing or invalid multimodal projector')
    with socket.socket() as sock:
        try:
            sock.bind(('127.0.0.1', 18088))
        except OSError:
            raise SystemExit('Port 18088 is already in use')
    out = ROOT / 'benchmarks' / ('vision-' + dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    out.mkdir(parents=True)
    img = Image.new('RGB', (480, 240), 'white')
    draw = ImageDraw.Draw(img)
    draw.rectangle((45, 45, 195, 195), fill=(230, 30, 30))
    draw.ellipse((285, 45, 435, 195), fill=(30, 70, 230))
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    data_url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
    result = {'status': 'running', 'fixture_description': 'red square on left, blue circle on right',
              'projector': str(PROJECTOR), 'tuned_q4': args.tuned_q4, 'models': []}
    for name, model in models:
        entry = {'name': name, 'model': str(model)}
        result['models'].append(entry)
        command = [str(ROOT/'build/llama/bin/llama-server.exe'), '--model', str(model), '--mmproj', str(PROJECTOR),
            '--device', 'Vulkan0', '--moe-cache-mib', '2048', '--moe-cache-cpu-share', '1',
            '--threads', '12', '--load-mode', 'mmap', '--ctx-size', '4096', '--parallel', '1',
            '--host', '127.0.0.1', '--port', '18088', '--no-warmup']
        env = os.environ.copy()
        if args.tuned_q4:
            command.extend(['--n-cpu-moe', '24', '--threads-batch', '16', '--batch-size', '1024',
                            '--ubatch-size', '1024', '--no-op-offload'])
            env.update(GGML_VK_DISABLE_COOPMAT='1', GGML_VK_DISABLE_FUSION='1')
        else:
            command.extend(['--cpu-moe', '--batch-size', '128', '--ubatch-size', '32'])
        entry['command'] = command
        process = None
        try:
            with (out / f'backend-{name}.log').open('wb') as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
                start = time.perf_counter()
                bench.wait_ready('http://127.0.0.1:18088', process, 300)
                entry['load_seconds'] = time.perf_counter() - start
                print(f'{name}: ready in {entry["load_seconds"]:.1f}s; testing image...', flush=True)
                body = {'model':'local', 'messages':[{'role':'user', 'content':[
                    {'type':'text', 'text':'Describe the two large shapes from left to right, including their colors. Answer in one short sentence.'},
                    {'type':'image_url', 'image_url':{'url':data_url}}]}], 'stream':False, 'temperature':0,
                    'max_tokens':96, 'chat_template_kwargs':{'enable_thinking':False}}
                req = urllib.request.Request('http://127.0.0.1:18088/v1/chat/completions',
                    data=json.dumps(body).encode('utf8'), headers={'Content-Type':'application/json'})
                start = time.perf_counter()
                with urllib.request.urlopen(req, timeout=900) as response:
                    reply = json.load(response)
                entry.update(status='complete', elapsed_seconds=time.perf_counter()-start,
                    output=reply['choices'][0]['message'].get('content'), timings=reply.get('timings'), usage=reply.get('usage'))
                print(f'{name}: {entry["output"]}', flush=True)
        except (OSError, RuntimeError, ValueError, KeyError) as e:
            entry.update(status='failed', error=str(e))
            print(f'{name}: failed: {e}', flush=True)
        finally:
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            (out/'results.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf8')
    result['status'] = 'complete' if all(x['status']=='complete' for x in result['models']) else 'partial'
    (out/'results.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf8')
    print(f'Results: {out}', flush=True)
    return 0 if result['status']=='complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
