"""Opt-in diagnostic app: record only allowlisted OpenAI plan failure categories."""
import argparse
import logging
import runpy
import sys
from contextlib import contextmanager
from pathlib import Path

from flicker_chat.oauth_openai_errors import diagnostics


@contextmanager
def record_failures(path):
    """Subscribe to sanitized OAuth errors only. Create a fresh file for each run."""
    handler = logging.FileHandler(path, mode="x", encoding="utf-8")
    previous = diagnostics.level
    diagnostics.setLevel(logging.INFO)
    diagnostics.addHandler(handler)
    try:
        yield
    finally:
        diagnostics.removeHandler(handler)
        diagnostics.setLevel(previous)
        handler.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-output", type=Path, required=True)
    args, app_args = parser.parse_known_args()
    if app_args and app_args[0] == "--":
        app_args = app_args[1:]
    if args.diagnostic_output.exists():
        parser.error("diagnostic output already exists")
    with record_failures(args.diagnostic_output):
        sys.argv = ["flicker_chat", *app_args]
        runpy.run_module("flicker_chat", run_name="__main__")


if __name__ == "__main__":
    main()
