"""Run local embedding comparisons sequentially on synthetic data.

Each model runs in a separate process, so local model requests do not overlap.
The standard benchmark does not attach passages. The separate passage check
exercises explicit preservation with the same encoder and the real queue.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

MODELS = [
    ('bge-small', 'bge-small-en-v1.5-4bit', 'bge'),
    ('minilm', 'all-MiniLM-L6-v2-4bit', 'minilm'),
    ('e5', 'multilingual-e5-small-mlx', 'e5'),
    ('bge-m3', 'bge-m3-mlx-4bit', 'plain'),
    ('gemma', 'embeddinggemma-300m-4bit', 'embeddinggemma'),
    ('qwen', 'Qwen3-Embedding-0.6B-4bit-DWQ', 'qwen3'),
]


def main():
    output = Path('case_studies/results')
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, model, profile in MODELS:
        started = time.perf_counter()
        print(f'Checking {model}', flush=True)
        base = [sys.executable, '-m']
        run = subprocess.run(base + ['case_studies.hermes_eval', '--model', model,
            '--profile', profile, '--output', str(output / f'hermes-{name}-v2.json')],
            capture_output=True, text=True)
        if run.returncode:
            print(run.stderr[-4000:], file=sys.stderr, flush=True)
            raise SystemExit(f'Benchmark failed for {model}')
        smoke = subprocess.run(base + ['case_studies.preserved_model_check', '--model', model,
                                      '--profile', profile], capture_output=True, text=True)
        if smoke.returncode:
            print(smoke.stderr[-4000:], file=sys.stderr, flush=True)
            raise SystemExit(f'Preserved passage check failed for {model}')
        report = json.loads((output / f'hermes-{name}-v2.json').read_text())
        entry = dict(model=model, profile=profile, corpus_sha256=report['dataset_sha256'],
                     evaluation_version=report['evaluation_version'], scoring_budget=report['scoring_budget'],
                     fixed=report['metrics']['holdout:fixed:total'],
                     calibrated=report['metrics'].get('holdout:calibrated:total'),
                     calibrated_threshold=report['calibrated_threshold'],
                     query_median_ms=report['query_median_ms'], query_p95_ms=report['query_p95_ms'],
                     passage_check=json.loads(smoke.stdout), elapsed_seconds=round(time.perf_counter()-started, 1))
        summary.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        (output / 'hermes-all-models-v2.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    if len({r['corpus_sha256'] for r in summary}) != 1:
        raise SystemExit('Corpus changed between model runs')


if __name__ == '__main__':
    main()
