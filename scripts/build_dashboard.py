#!/usr/bin/env python3
"""Embed local benchmark summaries into an offline HTML dashboard."""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    runs = []
    for path in sorted((ROOT / 'benchmarks').glob('*/results.json')):
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (ValueError, OSError) as e:
            print(f'Skipping {path}: {e}')
            continue
        config = data.get('configuration')
        if not config:
            continue
        name = str(config.get('model', '')).lower()
        model = 'DeepSeek' if 'deepseek' in name else 'MiniCPM' if 'minicpm' in name else 'Qwen' if 'qwen' in name else 'Other'
        variant = ('4-bit' if 'iq4_xs' in name or 'q4_k_m' in name else
                   '8-bit' if 'q8_0' in name else '2-bit' if 'iq2_xxs' in name else 'Other')
        measurements = []
        for m in data.get('measurements', []):
            t = m.get('timings') or {}
            measurements.append({'name': m.get('name'), 'tokens': t.get('predicted_n'),
                'decode': t.get('predicted_per_second'), 'prefill': t.get('prompt_per_second'),
                'first': m.get('time_to_first_text_seconds'), 'prompt_tokens': t.get('prompt_n')})
        sample_peaks = [s.get('working_set_bytes', 0) for s in data.get('samples', [])]
        runs.append({'id': path.parent.name, 'model': model, 'variant': variant, 'status': data.get('status'),
            'date': data.get('started_local'), 'config': config, 'ready': data.get('server_ready_seconds'),
            'peak_gib': max(sample_peaks) / 2**30 if sample_peaks else None,
            'measurements': measurements, 'error': data.get('error')})
    template = (ROOT / 'dashboard' / 'template.html').read_text(encoding='utf-8')
    payload = json.dumps(runs, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    generated = html.escape(__import__('datetime').datetime.now().astimezone().strftime('%d %b %Y, %H:%M'))
    result = template.replace('/*__BENCHMARK_DATA__*/', payload).replace('__GENERATED__', generated)
    target = ROOT / 'benchmark-dashboard.html'
    target.write_text(result, encoding='utf-8')
    print(f'Updated {target} with {len(runs)} benchmark runs')


if __name__ == '__main__':
    main()
