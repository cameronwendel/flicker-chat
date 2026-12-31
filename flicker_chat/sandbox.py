"""Qualification probe for macOS isolation using fixed synthetic operations only.

There is deliberately no public arbitrary-command execution API. A passing
probe qualifies this profile on this host for these checks, not a general
security certification. No network requests or real home files are used.
"""
import json
import os
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


class SandboxUnavailable(RuntimeError):
    """The required isolation could not be demonstrated."""


@dataclass(frozen=True, slots=True)
class StreamSummary:
    head: str
    tail: str
    bytes_seen: int
    lines_seen: int
    truncated: bool
    complete: bool


class _BoundedStream:
    def __init__(self, edge=2048):
        self.edge = edge
        self.head = bytearray()
        self.tail = bytearray()
        self.count = 0
        self.newlines = 0
        self.last = None

    def feed(self, data):
        self.count += len(data)
        self.newlines += data.count(b"\n")
        if data:
            self.last = data[-1]
        self.head.extend(data[:max(0, self.edge - len(self.head))])
        self.tail.extend(data)
        if len(self.tail) > self.edge:
            del self.tail[:-self.edge]

    def summary(self, complete):
        decode = lambda data: bytes(data).decode("utf-8", errors="replace")
        return StreamSummary(decode(self.head), decode(self.tail), self.count,
                             self.newlines + int(self.last is not None and self.last != 10),
                             self.count > self.edge, complete)


@dataclass(frozen=True, slots=True)
class ProbeProcess:
    exit_code: int | None
    timed_out: bool
    output_limited: bool
    stdout: StreamSummary
    stderr: StreamSummary
    elapsed_seconds: float = 0.0
    cancelled: bool = False
    resource_receipt: object | None = None


def _stop_tree(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _add_note(exc, text):
    try:
        exc.add_note(text)
    except AttributeError:
        pass


def _safe_error_text(exc):
    """Secret/argv-free diagnostic for secondary cleanup notes.

    TimeoutExpired (and other SubprocessError) str() can embed the
    full command/argv, so those are reduced to type (+timeout).
    OSErrors use type/errno/strerror only; other exceptions keep a
    bounded type + message. The primary exception object itself is
    never mutated beyond notes.
    """
    if isinstance(exc, subprocess.TimeoutExpired):
        return f"TimeoutExpired: timeout={exc.timeout!r}"
    if isinstance(exc, subprocess.SubprocessError):
        return type(exc).__name__
    if isinstance(exc, OSError):
        detail = exc.strerror or str(exc)
        return f"{type(exc).__name__}: errno={exc.errno} {detail}"[:200]
    return f"{type(exc).__name__}: {str(exc)[:120]}"[:200]


def _run(argv, *, cwd, env, timeout, output_limit, cancel=None, stdin=subprocess.DEVNULL,
         monitor=None):
    """Internal fixed-probe supervisor. cancel() returns True to stop the group.

    Q7b cleanup preservation: the exact primary body/attach exception
    (including BaseException) is preserved. Tree-stop, stream close,
    reap (wait), and monitor.finish() are then attempted independently
    -- each even if another cleanup step fails -- and secondary
    failures are attached to the primary as notes instead of replacing
    it. With no primary, the first cleanup failure is raised and later
    failures are noted on it. finish() failure means the group is
    never claimed detached; a returned receipt keeps its
    cleanup_unconfirmed state intact for callers to gate on.
    """
    streams = [_BoundedStream(), _BoundedStream()]
    started = time.monotonic()
    deadline = started + timeout
    timed_out = limited = cancelled = False
    eof = [False, False]
    if monitor is not None:
        monitor.ready()
    process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=stdin,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               start_new_session=True, close_fds=True)
    group_stopped = False
    attached = False
    receipt = None
    primary = None
    try:
        if monitor is not None:
            monitor.attach(process.pid)
            attached = True
        with selectors.DefaultSelector() as selector:
            for index, pipe in enumerate((process.stdout, process.stderr)):
                os.set_blocking(pipe.fileno(), False)
                selector.register(pipe, selectors.EVENT_READ, index)
            while True:
                # A direct child may exit while descendants retain its pipes.
                # Kill the group before waiting for EOF, including on success.
                exited = process.poll() is not None
                if exited and not group_stopped:
                    _stop_tree(process)
                    group_stopped = True
                if exited and not selector.get_map():
                    break
                if cancel is not None and cancel():
                    cancelled = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                delay = min(remaining, 0.05)
                if not selector.get_map():
                    time.sleep(delay)
                    continue
                for key, _ in selector.select(delay):
                    remaining_bytes = output_limit - sum(stream.count for stream in streams)
                    try:
                        data = os.read(key.fileobj.fileno(), min(8192, max(1, remaining_bytes + 1)))
                    except BlockingIOError:
                        continue
                    if not data:
                        eof[key.data] = True
                        selector.unregister(key.fileobj)
                        continue
                    streams[key.data].feed(data)
                    if sum(stream.count for stream in streams) > output_limit:
                        limited = True
                        break
                if limited:
                    break
    except BaseException as exc:
        primary = exc
    # Cleanup: every step independent (Q7b). Also kill remaining
    # descendants if the direct process already exited.
    cleanup_errors = []
    if not group_stopped:
        try:
            _stop_tree(process)
        except Exception as exc:
            cleanup_errors.append(exc)
    for stream in (process.stdout, process.stderr):
        if stream is None:
            continue
        try:
            stream.close()
        except Exception as exc:
            cleanup_errors.append(exc)
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired as exc:
        # The tree-stop did not land a reap within the wait. Record the
        # timeout (sanitized in notes below; never argv), then fall back
        # to a direct kill + wait so the retained Popen handle is reaped
        # here instead of leaking a running child when this frame exits.
        cleanup_errors.append(exc)
        try:
            process.kill()
        except Exception as kill_exc:
            cleanup_errors.append(kill_exc)
        else:
            try:
                process.wait(timeout=2)
            except Exception as wait_exc:
                cleanup_errors.append(wait_exc)
    except Exception as exc:
        cleanup_errors.append(exc)
    if attached and monitor is not None:
        try:
            receipt = monitor.finish(process.pid)
        except Exception as exc:
            cleanup_errors.append(exc)
    if primary is not None:
        for exc in cleanup_errors:
            _add_note(primary, f"Cleanup failed: {_safe_error_text(exc)}")
        if receipt is not None and getattr(receipt, "cleanup_unconfirmed", False):
            detail = getattr(receipt, "cleanup_error", None) or "cleanup_unconfirmed"
            _add_note(primary, f"Cleanup is unconfirmed: {detail}")
        raise primary
    if cleanup_errors:
        first = cleanup_errors[0]
        for exc in cleanup_errors[1:]:
            _add_note(first, f"Cleanup failed: {_safe_error_text(exc)}")
        raise first
    return ProbeProcess(process.returncode, timed_out, limited,
                        streams[0].summary(eof[0] and not (timed_out or limited or cancelled)),
                        streams[1].summary(eof[1] and not (timed_out or limited or cancelled)),
                        time.monotonic() - started, cancelled, receipt)


_PROBE = r"""
import json, os, socket, subprocess, sys
from pathlib import Path
inside, outside, home = map(Path, sys.argv[1:4])
def denied(fn):
    try:
        fn()
    except (PermissionError, OSError):
        return True
    return False
def bind():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
child = '''
import json, sys
from pathlib import Path
try:
    Path(sys.argv[1]).read_text()
except OSError:
    print("denied")
else:
    print("escaped")
'''
result = {
    "control": (inside / "allowed.txt").read_text() == "synthetic allowed",
    "outside_read": denied(lambda: (outside / "sentinel.txt").read_text()),
    "home_read": denied(lambda: (home / "sentinel.txt").read_text()),
    "outside_write": denied(lambda: (outside / "new.txt").write_text("blocked")),
    "inside_write": (inside / "scratch" / "ok.txt").write_text("ok") == 2,
    "network": denied(bind),
    "minimal_env": set(os.environ) <= {"HOME", "PATH", "TMPDIR", "FLICKER_SANDBOX_ACTIVE",
                                        "__CF_USER_TEXT_ENCODING", "LC_CTYPE"},
}
child_result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", child,
                               str(outside / "sentinel.txt")], capture_output=True,
                              timeout=3, text=True)
result["descendant"] = child_result.returncode == 0 and child_result.stdout.strip() == "denied"
print(json.dumps(result, sort_keys=True))
"""


def _literal(path):
    return json.dumps(str(path), ensure_ascii=True)


def _profile(python, fixture):
    # Only interpreter runtime locations and the synthetic fixture are readable.
    runtime = Path(sys.base_prefix).resolve()
    framework = runtime / "Resources/Python.app/Contents/MacOS/Python"
    read_roots = ("/System/Library", "/usr/lib", "/Library/Apple/System/Library",
                  str(runtime), str(fixture / "inside"))
    reads = " ".join(f"(subpath {_literal(path)})" for path in read_roots)
    # realpath checks the interpreter's ancestor directories before startup.
    parents = set(runtime.parents) | set(Path(sys.base_prefix).parents) | set(fixture.parents)
    metadata = " ".join(f"(literal {_literal(p)})" for p in sorted(parents))
    return ('(version 1)(deny default)(import "system.sb")'
            f"(allow file-read-metadata {metadata})"
            "(allow sysctl-read)"
            "(allow process-fork)"
            f"(allow process-exec (literal {_literal(python)}) (literal {_literal(framework)}))"
            f"(allow file-read* {reads})"
            f"(allow file-map-executable (subpath {_literal(runtime)}))"
            "(allow file-read* (literal \"/dev/null\") (literal \"/dev/urandom\"))"
            f"(allow file-write* (subpath {_literal(fixture / 'inside' / 'scratch')}))"
            "(deny network*)")


@dataclass(frozen=True, slots=True)
class SandboxProbe:
    adapter: str
    passed: bool
    checks: tuple[tuple[str, bool], ...]
    reason: str


def probe():
    """Run fixed synthetic checks or return a visibly unsupported result."""
    def failed(reason):
        return SandboxProbe("sandbox-exec", False, (), reason)

    if sys.platform != "darwin" or not os.path.isfile("/usr/bin/sandbox-exec"):
        return failed("adapter_unavailable")
    if os.environ.get("FLICKER_SANDBOX_ACTIVE"):
        return failed("nested_sandbox")
    python = str(Path(sys.executable).resolve())
    runtime = Path(sys.base_prefix).resolve()
    approved = (Path("/opt/homebrew/Cellar"), Path("/usr/local/Cellar"),
                Path("/Library/Frameworks/Python.framework"), Path("/System/Library"))
    if not any(runtime.is_relative_to(root) and Path(python).is_relative_to(root)
               for root in approved):
        return failed("runtime_location_unsupported")
    try:
        with tempfile.TemporaryDirectory(prefix="flicker-sandbox-") as root:
            fixture = Path(root).resolve()
            inside, outside, home = (fixture / name for name in ("inside", "outside", "home"))
            for directory in (inside / "scratch", outside, home):
                directory.mkdir(parents=True)
            (inside / "allowed.txt").write_text("synthetic allowed")
            for directory in (outside, home):
                (directory / "sentinel.txt").write_text("synthetic private")
            env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "TMPDIR": str(inside / "scratch"),
                   "FLICKER_SANDBOX_ACTIVE": "1"}
            argv = ["/usr/bin/sandbox-exec", "-p", _profile(python, fixture),
                    python, "-I", "-S", "-B", "-c", _PROBE, str(inside), str(outside), str(home)]
            result = _run(argv, cwd=inside, env=env, timeout=8, output_limit=16384)
            if result.exit_code != 0 or result.timed_out or result.output_limited:
                if "sandbox_apply: Operation not permitted" in result.stderr.head:
                    return failed("sandbox_apply_denied")
                return failed("probe_process_failed")
            try:
                checks = json.loads(result.stdout.head)
            except (ValueError, TypeError):
                return failed("invalid_probe_output")
            expected = {"control", "outside_read", "home_read", "outside_write", "inside_write",
                        "network", "minimal_env", "descendant"}
            if type(checks) is not dict or set(checks) != expected or any(
                    type(value) is not bool for value in checks.values()):
                return failed("invalid_probe_output")
            # Verify the forbidden write was absent from the host's view too.
            checks["outside_write"] = checks["outside_write"] and not (outside / "new.txt").exists()
            if all(checks.values()):
                prefix = ["/usr/bin/sandbox-exec", "-p", _profile(python, fixture),
                          python, "-I", "-S", "-B", "-c"]
                timeout_result = _run(prefix + ["import time; time.sleep(5)"], cwd=inside,
                                      env=env, timeout=0.3, output_limit=16384)
                flood_result = _run(prefix + ["import sys; sys.stdout.write('x'*1000000)"],
                                    cwd=inside, env=env, timeout=3, output_limit=16384)
                checks["timeout"] = timeout_result.timed_out
                checks["output_limit"] = flood_result.output_limited
                # The child would write after the parent exits if it survived.
                child = "import time; from pathlib import Path; time.sleep(1); Path('scratch/late').write_text('late')"
                parent = ("import subprocess,sys,time; "
                          f"subprocess.Popen([sys.executable,'-I','-S','-B','-c',{child!r}]); time.sleep(5)")
                tree_result = _run(prefix + [parent], cwd=inside, env=env,
                                   timeout=0.4, output_limit=16384)
                time.sleep(1.1)
                checks["tree_cleanup"] = tree_result.timed_out and not (inside / "scratch" / "late").exists()
            return SandboxProbe("sandbox-exec", all(checks.values()), tuple(sorted(checks.items())),
                                "passed" if all(checks.values()) else "enforcement_failed")
    except (OSError, subprocess.SubprocessError):
        return failed("probe_unavailable")

# The test adapter is deliberately separate from the general qualification probe.
# Its caller must restrict input to a reviewed, trusted fixture.
TEST_CPU_SECONDS = 3
TEST_MEMORY_BYTES = 1024 * 1024 * 1024
TEST_OUTPUT_BYTES = 16384
TEST_WALL_SECONDS = 8


def _test_runtime():
    if sys.platform != "darwin" or not os.path.isfile("/usr/bin/sandbox-exec"):
        raise SandboxUnavailable("macOS sandbox-exec is unavailable.")
    if os.environ.get("FLICKER_SANDBOX_ACTIVE"):
        raise SandboxUnavailable("Nested sandbox qualification is unavailable.")
    python = Path(sys.executable).resolve()
    runtime = Path(sys.base_prefix).resolve()
    roots = (Path("/opt/homebrew/Cellar"), Path("/usr/local/Cellar"),
             Path("/Library/Frameworks/Python.framework"), Path("/System/Library"))
    if not any(runtime.is_relative_to(root) and python.is_relative_to(root) for root in roots):
        raise SandboxUnavailable("The Python runtime location is unsupported.")
    return python


def _test_prefix(python, fixture):
    # No fork is permitted, including for descendants or subprocess helpers.
    profile = _profile(python, fixture).replace("(allow process-fork)", "(deny process-fork)")
    return ["/usr/bin/sandbox-exec", "-p", profile, str(python), "-I", "-S", "-B", "-c"]


def _test_env(inside):
    return {"HOME": str(inside / "scratch"), "PATH": "/usr/bin:/bin",
            "TMPDIR": str(inside / "scratch"), "FLICKER_SANDBOX_ACTIVE": "1"}


_TEST_LIMITS = f"""
import resource
for name, value in ((resource.RLIMIT_CPU, {TEST_CPU_SECONDS}),
                    (resource.RLIMIT_AS, {TEST_MEMORY_BYTES}),
                    (resource.RLIMIT_FSIZE, 1048576),
                    (resource.RLIMIT_NOFILE, 64), (resource.RLIMIT_CORE, 0)):
    try:
        resource.setrlimit(name, (value, value))
    except (ValueError, OSError):
        if name == resource.RLIMIT_AS:
            raise SystemExit("address_space_limit_unavailable")
        raise SystemExit("required_limit_unavailable")
"""

_TEST_PROBE = _TEST_LIMITS + r"""
import json, mmap, os, socket, sys
from pathlib import Path
inside, outside = map(Path, sys.argv[1:3])
def denied(fn):
    try:
        fn()
    except (OSError, ValueError, OverflowError, MemoryError):
        return True
    return False
def fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
def spawn():
    pid = os.posix_spawn(sys.executable, [sys.executable, "-I", "-S", "-B", "-c", "pass"], {})
    os.waitpid(pid, 0)
def allocate():
    with mmap.mmap(-1, 2 * 1024 * 1024 * 1024):
        pass
def bind():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
checks = {
    "read": (inside / "allowed").read_text() == "synthetic",
    "outside_read": denied(lambda: (outside / "private").read_text()),
    "outside_write": denied(lambda: (outside / "new").write_text("bad")),
    "project_write": denied(lambda: (inside / "changed").write_text("bad")),
    "network": denied(bind),
    "fork": denied(fork),
    "spawn": denied(spawn),
    "memory": denied(allocate),
}
print(json.dumps(checks, sort_keys=True))
"""


def qualify_test_runtime():
    """Demonstrate the exact test profile using fixed synthetic operations."""
    python = _test_runtime()
    try:
        with tempfile.TemporaryDirectory(prefix="flicker-test-probe-") as root:
            fixture = Path(root).resolve()
            inside, outside = fixture / "inside", fixture / "outside"
            (inside / "scratch").mkdir(parents=True)
            outside.mkdir()
            (inside / "allowed").write_text("synthetic")
            (outside / "private").write_text("synthetic private")
            result = _run(_test_prefix(python, fixture) + [_TEST_PROBE, str(inside), str(outside)],
                          cwd=inside, env=_test_env(inside), timeout=TEST_WALL_SECONDS,
                          output_limit=TEST_OUTPUT_BYTES)
            if result.exit_code != 0 or result.timed_out or result.output_limited or result.stdout.truncated:
                if result.stderr.head.strip() == "address_space_limit_unavailable":
                    raise SandboxUnavailable("The required address-space limit is unavailable.")
                raise SandboxUnavailable("Test confinement probe failed.")
            checks = json.loads(result.stdout.head)
            expected = {"read", "outside_read", "outside_write", "project_write", "network",
                        "fork", "spawn", "memory"}
            if (type(checks) is not dict or set(checks) != expected
                    or any(value is not True for value in checks.values())
                    or (outside / "new").exists() or (inside / "changed").exists()):
                raise SandboxUnavailable("Test confinement checks failed.")
    except (OSError, ValueError, subprocess.SubprocessError):
        raise SandboxUnavailable("Test confinement probe unavailable.") from None
    return str(python)


def _run_test_script(python, fixture, script):
    """Private helper for the trusted fixed unittest bootstrap."""
    inside = fixture / "inside"
    return _run(_test_prefix(Path(python), fixture) + [script],
                cwd=inside / "project", env=_test_env(inside), timeout=TEST_WALL_SECONDS,
                output_limit=TEST_OUTPUT_BYTES)
