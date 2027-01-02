"""Measure the opt-in fourth exchange using the frozen benchmark and budgets."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from flicker_chat import memory
from . import benchmark


def run(before):
    # Pass only the public option. Reuse the frozen evaluator without changing
    # its loader, score definitions or recent-only control.
    with patch.object(memory, "build", partial(memory.build, extend_recent=True)):
        after = benchmark.run(before["split"])
    if before["production_source_sha256"] != after["production_source_sha256"]:
        raise ValueError("Compare the option with a default run of the same product revision.")
    after["changes"] = benchmark.compare(before, after)
    after["extend_recent"] = True
    after["extension_runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--against", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    before = json.loads(args.against.read_text(encoding="utf-8"))
    if before.get("extend_recent"):
        parser.error("Use a default benchmark run for comparison.")
    after = run(before)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(after, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(after["changes"], indent=2))


if __name__ == "__main__":
    main()
