"""Interactive owner-only Python or POSIX sh session in a temporary copy.

Code has native account privileges. Framing is for cooperating tools only.
Never use this as an untrusted tool transport or a verification source.
"""
import json
import os
from pathlib import Path
import secrets
import select
import subprocess
import sys
import tempfile
import time

from . import sandbox
from .development import _materialize
from .resource_watchdog import ResourceExceeded, SamplingUnavailable

_PYTHON = """
import sys,json,traceback,os
sys.path.insert(0, os.getcwd())
scope = {'__name__':'__main__'}
for line in sys.stdin:
    source, marker = json.loads(line)
    try:
        exec(compile(source,'<trusted-session>','exec'), scope)
        status = 0
    except Exception:
        traceback.print_exc()
        status = 1
    print(marker+str(status), flush=True)
"""


def _add_note(exc, text):
    try:
        exc.add_note(text)
    except AttributeError:
        pass


def _safe_error_text(exc):
    """Universal type-only text for secondary notes/details.

    Returns ONLY the exception type name for every exception,
    including ordinary Exception, OSError, TimeoutExpired and
    other SubprocessError, and non-Exception BaseException.
    Never include args, message text, repr, strerror, filename,
    argv, errno or timeout values: any of those may be supplied
    by a caller and carry source text, paths, argv or secrets.
    There is no ordinary-Exception carve-out. The primary
    exception object is never replaced or mutated beyond notes;
    exception chaining is preserved -- sanitization concerns
    only synthesized notes/details, not chained traceback content.
    """
    return type(exc).__name__


def _submit(child, language, source, monitor, timeout):
    if child.poll() is not None:
        raise RuntimeError("Session exited.")
    monitor.check(child.pid)
    marker = secrets.token_hex(24)
    if language == "python":
        payload = json.dumps([source, marker], ensure_ascii=False) + "\n"
    else:
        quoted = source.replace("'", "'\\''")
        payload = f"eval '{quoted}'\nprintf '{marker}%d\\n' \"$?\"\n"
    data = payload.encode()
    end = time.monotonic() + timeout
    buf = bytearray()
    while True:
        monitor.check(child.pid)
        remaining = end - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Session command expired.")
        try:
            reads, writes, _ = select.select([child.stdout], [child.stdin] if data else [],
                                             [], min(remaining, 0.1))
        except InterruptedError:
            continue  # retry within the existing deadline
        except (OSError, ValueError) as exc:
            raise RuntimeError("Session exited.") from exc
        if writes:
            try:
                written = os.write(child.stdin.fileno(), data[:512])
            except OSError:
                raise RuntimeError("Session exited.") from None
            if written <= 0:
                raise RuntimeError("Session exited.")
            data = data[written:]
        if reads:
            try:
                chunk = os.read(child.stdout.fileno(), 4096)
            except OSError:
                raise RuntimeError("Session exited.") from None
            if not chunk:
                raise RuntimeError("Session exited.")
            buf.extend(chunk)
            if len(buf) > 16384:
                raise RuntimeError("Session output limit.")
            output, sep, status = buf.partition(marker.encode())
            if sep and b"\n" in status:
                if not status.endswith(b"\n") or not status[:-1].isdigit():
                    raise RuntimeError("Invalid session framing.")
                return dict(output=output.decode(errors="replace"), exit_code=int(status))


def _commands(source):
    pending = bytearray()
    for step in range(32):
        deadline = time.monotonic() + 120
        while b"\n" not in pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([source], [], [], remaining)[0]:
                raise TimeoutError("Idle session expired.")
            chunk = os.read(source.fileno(), 8193 - len(pending))
            if not chunk:
                if not pending:
                    return
                break
            pending.extend(chunk)
            if len(pending) > 8192 and b"\n" not in pending:
                raise ValueError("Oversized session command.")
        raw, _, pending = pending.partition(b"\n")
        yield step, raw


def interact(snapshot, language, actions, monitor, source, output, *, root):
    """One bounded JSON command per line. An error destroys session state."""
    if language not in ("python", "sh"):
        raise ValueError("Choose python or sh.")
    argv = [sys.executable, "-I", "-S", "-B", "-u", "-c", _PYTHON] if language == "python" else ["/bin/sh"]
    with tempfile.TemporaryDirectory(prefix="flicker-session-") as tmp:
        root = Path(tmp)
        work = root / "project"
        work.mkdir()
        _materialize(snapshot, work)
        child = None
        attached = False
        return_receipt = None
        session = secrets.token_hex(16)
        body_exc = None
        resource_exc = None
        audit_exc = None
        try:
            for step, raw in _commands(source):
                if child:
                    monitor.check(child.pid)
                item = json.loads(raw)
                if (type(item) is not dict or set(item) != {"code"} or type(item["code"]) is not str
                        or not item["code"].strip() or "\0" in item["code"]):
                    raise ValueError("Invalid session command.")
                detail = dict(root=str(root), files=[p for p, _ in snapshot.files],
                              session=session, step=step, language=language, code=item["code"],
                              base=snapshot.digest, memory_bytes=monitor.group_limit)
                if not actions.approve("trusted.exec", detail):
                    raise PermissionError("Session command declined.")
                if child is None:
                    monitor.ready()
                    child = subprocess.Popen(argv, cwd=work, env={"PATH": "/usr/bin:/bin", "HOME": tmp,
                        "TMPDIR": tmp}, start_new_session=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, bufsize=0)
                    monitor.attach(child.pid)
                    attached = True
                result = _submit(child, language, item["code"], monitor, 10)
                actions.finish("succeeded" if result["exit_code"] == 0 else "failed")
                print(json.dumps(dict(step=step, **result)), file=output, flush=True)
        except ResourceExceeded as exc:
            resource_exc = exc
            try:
                actions.finish("failed")
            except BaseException as audit_finish_exc:
                # Audit recording must not mask the primary limit nor
                # skip cleanup below; it is noted on resource_exc and
                # prevents a clean receipt return (see handler below).
                audit_exc = audit_finish_exc
        except BaseException as exc:
            body_exc = exc
        # Cleanup: always attempt tree stop and monitor.finish() independently.
        # Neither a cleanup failure nor a `return` here may suppress later
        # steps or mask a body exception. Stop-tree failure falls back to a
        # best-effort direct kill only (not proof descendants stopped) and
        # marks cleanup unconfirmed.
        cleanup_errors = []
        finish_exc = None
        cleanup_unconfirmed = False
        if child:
            try:
                sandbox._stop_tree(child)
            except Exception as exc:
                cleanup_errors.append(exc)
                cleanup_unconfirmed = True
                try:
                    child.kill()
                except BaseException as kill_exc:
                    cleanup_errors.append(kill_exc)
            except BaseException as exc:
                # Q-C split handler: a BaseException (non-Exception)
                # from tree stop is an unconfirmed stop. Record it and
                # continue WITHOUT rerouting through the narrow
                # Exception/OSError-class direct-kill fallback above.
                cleanup_errors.append(exc)
                cleanup_unconfirmed = True
            # Attempt each stream close independently: one failure
            # (including non-OSError/ValueError) must not abort the
            # remaining closes, the wait, or monitor.finish() below.
            # Non-OSError/ValueError failures are recorded/noted and
            # mark cleanup unconfirmed; OSError/ValueError keep the
            # prior benign already-closed/broken-pipe pass-through.
            for stream in (child.stdin, child.stdout):
                if stream is None:
                    continue
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
                except BaseException as exc:
                    cleanup_errors.append(exc)
                    cleanup_unconfirmed = True
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    child.kill()
                    child.wait(timeout=2)
                except BaseException as exc:
                    cleanup_errors.append(exc)
                    cleanup_unconfirmed = True
            except Exception as exc:
                cleanup_errors.append(exc)
                cleanup_unconfirmed = True
                try:
                    child.kill()
                except BaseException as kill_exc:
                    cleanup_errors.append(kill_exc)
            except BaseException as exc:
                # Recorded (type-only note via _safe_error_text) and
                # cleanup continues to monitor.finish(); no retry.
                cleanup_errors.append(exc)
                cleanup_unconfirmed = True
            if attached:
                try:
                    return_receipt = monitor.finish(child.pid)
                except BaseException as exc:
                    finish_exc = exc
                    cleanup_errors.append(exc)
                    cleanup_unconfirmed = True
                else:
                    if getattr(return_receipt, "cleanup_unconfirmed", False):
                        cleanup_unconfirmed = True
        if body_exc is not None:
            for exc in cleanup_errors:
                _add_note(body_exc, f"Session cleanup failed: {_safe_error_text(exc)}")
            if cleanup_unconfirmed and not cleanup_errors:
                # Fixed label only: no receipt cleanup text.
                _add_note(body_exc, "Session cleanup is unconfirmed.")
            raise body_exc
        if resource_exc is not None and (audit_exc is not None or finish_exc is not None or cleanup_unconfirmed or cleanup_errors):
            # ResourceExceeded is primary exactly like a generic body
            # exception when cleanup also fails: preserve its type,
            # args and traceback, attach cleanup failures as notes, and
            # never return a success receipt. With clean cleanup it
            # falls through to the receipt return below (existing
            # behaviour: the receipt reason reports the limit). An
            # audit-finish failure is likewise primary-preserving: it
            # is noted separately and likewise blocks the receipt.
            for exc in cleanup_errors:
                _add_note(resource_exc, f"Session cleanup failed: {_safe_error_text(exc)}")
            if audit_exc is not None:
                _add_note(resource_exc, f"Session audit finish failed: {_safe_error_text(audit_exc)}")
            if cleanup_unconfirmed and not cleanup_errors:
                # Fixed label only: no receipt cleanup text.
                _add_note(resource_exc, "Session cleanup is unconfirmed.")
            raise resource_exc
        if attached:
            if finish_exc is not None:
                error = SamplingUnavailable("Session cleanup is unconfirmed.")
                for exc in cleanup_errors:
                    if exc is not finish_exc:
                        _add_note(error, f"Session cleanup failed: {_safe_error_text(exc)}")
                raise error from finish_exc
            if cleanup_unconfirmed or cleanup_errors:
                if cleanup_errors:
                    cause = cleanup_errors[0]
                    cause_text = _safe_error_text(cause)
                else:
                    # No captured cleanup exception: synthesize the
                    # cause from a fixed label only. The detail below
                    # is built from its sanitized type name, never
                    # from any receipt cleanup text.
                    cause = RuntimeError("cleanup_unconfirmed")
                    cause_text = _safe_error_text(cause)
                error = SamplingUnavailable(f"Session cleanup is unconfirmed: {cause_text}")
                if resource_exc is not None:
                    _add_note(error, f"Resource limit exceeded: {_safe_error_text(resource_exc)}")
                for exc in cleanup_errors[1:]:
                    _add_note(error, f"Session cleanup failed: {_safe_error_text(exc)}")
                raise error from cause
            return return_receipt
        return None
