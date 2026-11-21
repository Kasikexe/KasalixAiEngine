#!/usr/bin/env python3
"""Serve Kasalix Chat and manage one local GGUF inference process."""
import argparse
from collections import deque
from contextlib import suppress
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import threading
import webbrowser

from benchmark import validate_model


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / 'Model'
WEB = ROOT / 'web-chat'
SERVER = ROOT / 'build/llama/bin/llama-server.exe'
QWEN_4 = 'Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf'
QWEN_2 = 'Qwen3.8-Flash-Next-Uncensored-IQ2_XXS-00001-of-00002.gguf'
MINI_4 = 'MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf'
MINI_8 = 'MiniCPM-V-4_7-35B-A3B-Q8_0.gguf'
LABELS = {
    QWEN_4: 'Qwen 3.8 Flash Next · 4-bit',
    QWEN_2: 'Qwen 3.8 Flash Next · 2-bit',
    MINI_4: 'MiniCPM-V 4.7 · 4-bit',
    MINI_8: 'MiniCPM-V 4.7 · 8-bit',
}
SHARD = re.compile(r'-(\d{5})-of-\d{5}\.gguf$', re.I)
LISTENING = re.compile(r'listening on http://127\.0\.0\.1:(\d+)')
ASSETS = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/style.css': ('style.css', 'text/css; charset=utf-8'),
    '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
}


def model_label(path):
    return LABELS.get(path.name, SHARD.sub('', path.name) if SHARD.search(path.name) else path.stem)


def find_models():
    models = []
    root = MODEL_DIR.resolve()
    for path in sorted(MODEL_DIR.rglob('*.gguf')):
        if not path.is_file() or not path.resolve().is_relative_to(root):
            continue
        if path.name.lower().startswith('mmproj'):
            continue
        shard = SHARD.search(path.name)
        if shard and shard[1] != '00001':
            continue
        entry = {'id': path.relative_to(MODEL_DIR).as_posix(), 'label': model_label(path)}
        try:
            shards = validate_model(path)
            if any(not item.resolve().is_relative_to(root) for item in shards):
                raise ValueError('Model shards must be inside the Model folder.')
            entry['bytes'] = sum(item.stat().st_size for item in shards)
        except (ValueError, OSError) as exc:
            entry['error'] = str(exc)
        models.append(entry)
    return models


def build_command(model, context, api_key, args):
    command = [str(SERVER), '--model', str(model), '--ctx-size', str(context),
               '--load-mode', 'mmap', '--parallel', '1', '--host', '127.0.0.1',
               '--port', '0', '--api-key', api_key, '--no-webui', '--no-warmup']
    env = os.environ.copy()
    name = model.name
    if name not in LABELS:
        return command, env

    command.extend(['--device', 'Vulkan0', '--threads', '12', '--moe-cache-cpu-share', '1'])
    if name in (MINI_4, MINI_8):
        command.extend(['--n-cpu-moe', '24' if name == MINI_4 else '32', '--threads-batch', '16'])
        cache, batch, microbatch = 2048, 1024, 1024
    elif name == QWEN_4 and args.fast_prefill:
        command.extend(['--n-cpu-moe', '46', '--threads-batch', '16'])
        cache, batch, microbatch = args.cache_mib, 2048, 2048
    else:
        command.append('--cpu-moe')
        cache = args.cache_mib if name == QWEN_4 else 4096
        batch, microbatch = (512, 512) if name == QWEN_4 and not args.legacy_batching else (128, 32)
    if microbatch > 32:
        command.append('--no-op-offload')
        env.update(GGML_VK_DISABLE_COOPMAT='1', GGML_VK_DISABLE_FUSION='1')
    command.extend(['--moe-cache-mib', str(cache), '--batch-size', str(batch), '--ubatch-size', str(microbatch)])
    if name == QWEN_4 and args.edit_draft:
        command.extend(['--spec-type', 'ngram-simple'])
    return command, env


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


class Engine:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.process = None
        self.port = None
        self.api_key = secrets.token_urlsafe(24)
        self.request = None
        self.state = {'phase': 'idle', 'model': None, 'context': 4096}
        self.closed = False

    def status(self):
        with self.lock:
            return self.state | {'generating': self.request is not None}

    def select(self, model_id, context):
        if not isinstance(model_id, str) or type(context) is not int or not 512 <= context <= 131072:
            raise ValueError('Select a model and enter a context size from 512 to 131,072 tokens.')
        model = next((item for item in find_models() if item['id'] == model_id), None)
        if model is None or model.get('error'):
            raise ValueError(model['error'] if model else 'Select a GGUF from the Model folder.')
        with self.lock:
            if self.closed or self.state['phase'] == 'loading' or self.request:
                raise RuntimeError('Wait for the current operation to finish.')
            if (self.state['phase'] == 'ready' and self.state['model']['id'] == model_id
                    and self.state['context'] == context):
                return
            old = self.process
            self.port = None
            state = self.state = {'phase': 'loading', 'model': model, 'context': context}
        threading.Thread(target=self._load, args=(old, state), daemon=True).start()

    def _load(self, old, state):
        model, context = state['model'], state['context']
        tail = deque(maxlen=8)
        process = None
        try:
            stop_process(old)
            command, env = build_command(MODEL_DIR / model['id'], context, self.api_key, self.args)
            with self.lock:
                if self.closed:
                    return
                process = subprocess.Popen(
                    command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding='utf-8', errors='replace',
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0,
                )
                self.process = process
            with process.stdout:
                for line in process.stdout:
                    tail.append(line.rstrip())
                    listening = LISTENING.search(line)
                    if listening:
                        port = int(listening[1])
                        actual_context = self._context_size(port, context)
                        with self.lock:
                            if self.state is state and not self.closed:
                                self.port = port
                                self.state.update(phase='ready', activeContext=actual_context)
            raise RuntimeError(f'Engine exited (code {process.wait()}).')
        except (OSError, RuntimeError) as exc:
            with self.lock:
                if not self.closed and self.state is state:
                    error = '\n'.join([str(exc), *tail])
                    self.port = None
                    self.state.update(phase='error', error=error[-4000:])

    def _context_size(self, port, fallback):
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
        try:
            connection.request('GET', '/props', headers={'Authorization': f'Bearer {self.api_key}'})
            response = connection.getresponse()
            if response.status == 200:
                context = json.loads(response.read()).get('default_generation_settings', {}).get('n_ctx')
                if type(context) is int and context > 0:
                    return context
        except (OSError, ValueError, http.client.HTTPException):
            pass
        finally:
            connection.close()
        return fallback

    def begin_request(self, request_id, model_id, max_tokens):
        with self.lock:
            if self.closed or self.state['phase'] != 'ready' or self.port is None:
                raise RuntimeError('Load a model before sending a message.')
            if model_id != self.state['model']['id']:
                raise RuntimeError('The loaded model changed. Send the message again.')
            if self.request:
                raise RuntimeError('Another reply is running.')
            if type(max_tokens) is not int or not 1 <= max_tokens < self.state['activeContext']:
                raise ValueError('Maximum output must be smaller than the active context.')
            connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=900)
            connection.connect()
            # Keep the socket reference even if HTTPConnection hands it off to HTTPResponse.
            self.request = (request_id, connection.sock)
            return connection

    def cancel_request(self, request_id):
        with self.lock:
            if self.request and self.request[0] == request_id:
                with suppress(OSError):
                    self.request[1].shutdown(socket.SHUT_RDWR)

    def end_request(self, request_id):
        with self.lock:
            if self.request and self.request[0] == request_id:
                self.request = None

    def close(self):
        with self.lock:
            self.closed = True
            process = self.process
        stop_process(process)


class ChatHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def log_message(self, *_):
        pass

    def send_body(self, status, content_type, body):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def json_reply(self, status, value):
        self.send_body(status, 'application/json', json.dumps(value).encode())

    def trusted(self):
        origin = self.headers.get('Origin')
        return self.headers.get('Host') == self.server.authority and (
            origin is None or origin == 'http://' + self.server.authority)

    def do_GET(self):
        if not self.trusted():
            return self.json_reply(403, {'error': 'Use the local chat address from the launcher.'})
        if self.path == '/api/models':
            return self.json_reply(200, {'models': find_models()})
        if self.path == '/api/status':
            return self.json_reply(200, self.server.engine.status())
        if self.path in ASSETS:
            filename, content_type = ASSETS[self.path]
            return self.send_body(200, content_type, (WEB / filename).read_bytes())
        self.json_reply(404, {'error': 'Unknown endpoint.'})

    def do_POST(self):
        if not self.trusted() or self.headers.get_content_type() != 'application/json':
            return self.json_reply(403, {'error': 'Expected a local JSON request.'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 4 * 1024 * 1024:
                raise ValueError('Request is empty or too large.')
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError('Expected a JSON object.')
            if self.path == '/api/model':
                self.server.engine.select(body.get('model'), body.get('context'))
                return self.json_reply(202, self.server.engine.status())
            if self.path == '/api/stop':
                self.server.engine.cancel_request(body.get('id'))
                return self.json_reply(200, {'ok': True})
            if self.path == '/v1/chat/completions':
                return self.stream_chat(body)
            self.json_reply(404, {'error': 'Unknown endpoint.'})
        except (ValueError, UnicodeError) as exc:
            self.json_reply(400, {'error': str(exc)})
        except RuntimeError as exc:
            self.json_reply(409, {'error': str(exc)})
        except OSError:
            pass  # The browser stopped or closed the request.

    def stream_chat(self, body):
        engine = self.server.engine
        request_id = body.pop('requestId', None)
        if not isinstance(request_id, str) or not request_id or len(request_id) > 100:
            raise ValueError('Missing request identifier.')
        connection = None
        started = False
        try:
            connection = engine.begin_request(request_id, body.get('model'), body.get('max_tokens'))
            body.update(model='local', stream=True)
            connection.request('POST', '/v1/chat/completions', body=json.dumps(body), headers={
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {engine.api_key}',
            })
            with connection.getresponse() as reply:
                self.send_response(reply.status)
                self.send_header('Content-Type', reply.getheader('Content-Type', 'application/json'))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Connection', 'close')
                self.end_headers()
                started = True
                while chunk := reply.read1(8192):
                    self.wfile.write(chunk)
        except (OSError, http.client.HTTPException):
            if not started:
                self.json_reply(502, {'error': 'The model request stopped or the inference server disconnected.'})
        finally:
            if connection is not None:
                connection.close()
                engine.end_request(request_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', help='model path relative to Model, to load at startup')
    parser.add_argument('--port', type=int, default=18087, help='local chat port (0 picks a free port)')
    parser.add_argument('--no-browser', action='store_true', help='print the address without opening a browser')
    parser.add_argument('--cache-mib', type=int, default=5120, help='Qwen 4-bit expert cache in MiB')
    parser.add_argument('--edit-draft', action='store_true', help='draft repeated sequences for Qwen 4-bit edits')
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument('--legacy-batching', action='store_true', help='use Qwen 4-bit legacy batching')
    profiles.add_argument('--fast-prefill', action='store_true', help='use Qwen 4-bit fast prompt processing')
    args = parser.parse_args()
    if not 0 <= args.cache_mib <= 16384 or not 0 <= args.port <= 65535:
        parser.error('Invalid cache size or port.')
    if not SERVER.is_file() or not all((WEB / asset).is_file() for asset, _ in ASSETS.values()):
        parser.error('The inference backend or chat interface is missing. See README.md.')

    engine = Engine(args)
    try:
        with ThreadingHTTPServer(('127.0.0.1', args.port), ChatHandler) as server:
            server.engine = engine
            server.authority = f'127.0.0.1:{server.server_port}'
            url = 'http://' + server.authority
            if args.model:
                engine.select(args.model, 4096)
            print(f'Kasalix Chat: {url}', flush=True)
            print('Keep this console open while chatting. Ctrl+C stops the chat and its model.', flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError) as exc:
        print(f'Could not start chat: {exc}', flush=True)
        return 1
    finally:
        engine.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
