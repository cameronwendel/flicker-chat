"""Verify confirmed passage handling across all configured local embedding models."""
import json
from pathlib import Path
import subprocess
import sys
from .all_model_checks import MODELS


def main():
    results = []
    for _, model, profile in MODELS:
        print(f'Checking {model}', flush=True)
        proc = subprocess.run([sys.executable, '-m', 'case_studies.preserved_model_check',
                               '--model', model, '--profile', profile], capture_output=True, text=True)
        if proc.returncode:
            print(proc.stderr, file=sys.stderr)
            raise SystemExit(f'Passage check failed for {model}')
        results.append(json.loads(proc.stdout))
        print(proc.stdout.strip(), flush=True)
    Path('case_studies/results/confirmed-passage-checks.json').write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
