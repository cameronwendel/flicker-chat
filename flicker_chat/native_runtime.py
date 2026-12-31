"""Native runtime diagnostics and data-only Python checks for managed projects."""
import argparse
import json
import re
import subprocess
import sys
import tempfile

from . import sandbox
from .projects import MAX_FILE_BYTES, _text


def platform_name():
    return {"darwin": "macos", "linux": "linux"}.get(sys.platform, "unsupported")


def _probe():
    if platform_name() == "macos":
        from .native_macos import probe
    elif platform_name() == "linux":
        from .native_linux import probe
    else:
        return dict(platform="unsupported", status="blocked", reason="unsupported_platform", checks={})
    return probe()


def _code(value):
    return type(value) is str and re.fullmatch("[a-z][a-z0-9_]{0,79}", value)


def diagnose():
    """Only synthetic diagnostics. Even a passing probe grants no permission."""
    host = platform_name()
    try:
        report = _probe()
        if (type(report) is not dict or set(report) != {"platform", "status", "reason", "checks"}
                or report["platform"] != host or report["status"] not in ("passed", "blocked")
                or not _code(report["reason"]) or type(report["checks"]) is not dict
                or len(report["checks"]) > 64 or any(not _code(name) or type(ok) is not bool
                                                    for name, ok in report["checks"].items())
                or (report["status"] == "passed" and (not report["checks"]
                    or not all(report["checks"].values())))):
            raise ValueError("Malformed probe.")
    except (OSError, RuntimeError, ValueError, TypeError, subprocess.SubprocessError):
        report = dict(platform=host, status="blocked", reason="probe_failed", checks={})
    return dict(version=1, scope="synthetic_only", project_execution=False, **report)


# Fixed program. Pass source as UTF-8 data without an attacker-controlled
# filename, module search path, command argument or source encoding hook.
_PARSE = """
import json, resource, sys, warnings
warnings.simplefilter('ignore')
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
if sys.platform == 'linux':
    resource.setrlimit(resource.RLIMIT_AS, (536870912, 536870912))
source = sys.stdin.buffer.read().decode('utf-8')
try:
    compile(source, '<managed>', 'exec', dont_inherit=True)
except SyntaxError as error:
    print(json.dumps([error.lineno or 1, error.offset or 1, error.msg[:128]]))
else:
    print('null')
"""


def python_diagnostics(snapshot, path):
    """Compile to catch invalid syntax and scope errors. Never execute the result."""
    if platform_name() == "unsupported" or not path.endswith(".py"):
        raise ValueError("Unsupported native Python check.")
    source = snapshot.content(path)
    _text(source, MAX_FILE_BYTES)
    with tempfile.TemporaryDirectory(prefix="flicker-parse-") as work:
        with tempfile.TemporaryFile(dir=work) as data:
            data.write(source.encode("utf-8"))
            data.seek(0)
            result = sandbox._run([sys.executable, "-I", "-S", "-B", "-c", _PARSE],
                                  cwd=work, env={"PATH": "/usr/bin:/bin", "HOME": work,
                                                 "TMPDIR": work}, stdin=data,
                                  timeout=4, output_limit=4096)
    if (result.exit_code != 0 or result.timed_out or result.output_limited
            or not result.stdout.complete or result.stdout.truncated or result.stderr.bytes_seen):
        raise RuntimeError("Python check unavailable.")
    diagnostic = json.loads(result.stdout.head)
    if diagnostic is None:
        return ()
    if (type(diagnostic) is not list or len(diagnostic) != 3 or type(diagnostic[0]) is not int
            or type(diagnostic[1]) is not int or type(diagnostic[2]) is not str):
        raise ValueError("Invalid Python check result.")
    return ((path, *diagnostic),)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["doctor"], help="Run fixed host diagnostics")
    parser.parse_args(argv)
    report = diagnose()
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
