"""Linux-only qualification of fixed synthetic isolation prerequisites.

The probe never runs project code. Namespace availability is measured separately
from resource enforcement and Landlock filesystem denial. A blocked result
must never authorize native execution.
"""
import json
import os
import subprocess
import sys

from .sandbox import _run

_CHECKS = frozenset({"cpu", "memory", "file_size", "descriptors", "no_new_privs",
                     "user_namespace", "mount_namespace", "network_namespace", "filesystem"})

_PROBE = r"""
import ctypes, errno, json, mmap, os, resource, signal, sys

checks = {key: False for key in
          ('cpu', 'memory', 'file_size', 'descriptors', 'no_new_privs',
           'user_namespace', 'mount_namespace', 'network_namespace', 'filesystem')}
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
def limit(kind, soft, hard=None):
    try:
        resource.setrlimit(kind, (soft, soft if hard is None else hard))
        return resource.getrlimit(kind) == (soft, soft if hard is None else hard)
    except (ValueError, OSError):
        return False

# Exercise the CPU limit in a disposable child. No project content is loaded.
limit(resource.RLIMIT_CORE, 0)
try:
    pid = os.fork()
    if pid == 0:
        if not limit(resource.RLIMIT_CPU, 1, 2):
            os._exit(2)
        signal.signal(signal.SIGXCPU, lambda *_: os._exit(77))
        while True:
            pass
    _, status = os.waitpid(pid, 0)
    checks['cpu'] = os.waitstatus_to_exitcode(status) == 77
except (OSError, ValueError):
    pass

if limit(resource.RLIMIT_AS, 256 * 1024 * 1024):
    try:
        with mmap.mmap(-1, 512 * 1024 * 1024):
            pass
    except (OSError, MemoryError, ValueError):
        checks['memory'] = True

if limit(resource.RLIMIT_FSIZE, 4096):
    try:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        fd = os.memfd_create('flicker-synthetic-probe', os.MFD_CLOEXEC)
        try:
            os.ftruncate(fd, 8192)
        except OSError as exc:
            checks['file_size'] = exc.errno == errno.EFBIG
        finally:
            os.close(fd)
    except (AttributeError, OSError):
        pass

if limit(resource.RLIMIT_NOFILE, 48):
    fds = []
    try:
        while len(fds) < 64:
            fds.append(os.open('/dev/null', os.O_RDONLY | os.O_CLOEXEC))
    except OSError as exc:
        checks['descriptors'] = exc.errno == errno.EMFILE and bool(fds)
    finally:
        for fd in fds:
            os.close(fd)
limit(resource.RLIMIT_CORE, 0)

# PR_SET_NO_NEW_PRIVS / PR_GET_NO_NEW_PRIVS.
checks['no_new_privs'] = libc.prctl(38, 1, 0, 0, 0) == 0 and libc.prctl(39, 0, 0, 0, 0) == 1

# A successful unshare changes this disposable process only. No host mounts,
# interfaces, UID maps, or network endpoints are modified.
try:
    names = ('user', 'mnt', 'net')
    before = [os.stat('/proc/self/ns/' + name).st_ino for name in names]
    if libc.unshare(0x10000000 | 0x00020000 | 0x40000000) == 0:
        after = [os.stat('/proc/self/ns/' + name).st_ino for name in names]
        for key, a, b in zip(('user_namespace', 'mount_namespace', 'network_namespace'), before, after):
            checks[key] = a != b
except OSError:
    pass

# Landlock ABI detection followed by actual deny/allow operations. The only
# permitted path is /dev/null, opened read-only. No host file is written.
if checks['no_new_privs'] and os.uname().machine in ('x86_64', 'aarch64'):
    ruleset = parent = -1
    try:
        abi = libc.syscall(444, 0, 0, 1)
        if abi < 3:
            raise OSError('Landlock ABI unavailable')
        class Ruleset(ctypes.Structure):
            _fields_ = [('handled_access_fs', ctypes.c_uint64)]
        class PathRule(ctypes.Structure):
            _pack_ = 1
            _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int32)]
        mask = (1 << (16 if abi >= 5 else 15)) - 1
        attr = Ruleset(mask)
        ruleset = libc.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0)
        if ruleset < 0:
            raise OSError('ruleset unavailable')
        parent = os.open('/dev/null', os.O_PATH | os.O_CLOEXEC)
        rule = PathRule(1 << 2, parent)
        if libc.syscall(445, ruleset, 1, ctypes.byref(rule), 0) != 0:
            raise OSError('rule unavailable')
        if libc.syscall(446, ruleset, 0) != 0:
            raise OSError('restriction unavailable')
        fd = os.open('/dev/null', os.O_RDONLY)
        os.close(fd)
        denied = []
        for path, flags in (('/proc/self/status', os.O_RDONLY), ('/dev/null', os.O_WRONLY)):
            try:
                fd = os.open(path, flags)
            except PermissionError:
                denied.append(True)
            else:
                os.close(fd)
                denied.append(False)
        checks['filesystem'] = all(denied)
    except (OSError, ValueError):
        pass
    finally:
        for fd in (parent, ruleset):
            if fd >= 0:
                os.close(fd)

print(json.dumps(checks, sort_keys=True), flush=True)
"""


def _result(reason, checks=None):
    checks = {} if checks is None else checks
    passed = set(checks) == _CHECKS and all(checks.values())
    return dict(platform="linux", status="passed" if passed else "blocked",
                reason="qualified" if passed else reason, checks=checks)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate probe key.")
        result[key] = value
    return result


def probe():
    """Run fixed synthetic checks. Detection alone never qualifies a backend."""
    if sys.platform != "linux":
        return _result("not_linux")
    if os.environ.get("FLICKER_NATIVE_ACTIVE"):
        return _result("nested_probe")
    try:
        result = _run([sys.executable, "-I", "-S", "-B", "-c", _PROBE],
                      cwd="/", env={"PATH": "/usr/bin:/bin", "FLICKER_NATIVE_ACTIVE": "1"},
                      timeout=10, output_limit=16384)
    except (OSError, subprocess.SubprocessError):
        return _result("probe_unavailable")
    if result.timed_out or result.output_limited or result.exit_code != 0:
        return _result("probe_process_failed")
    if result.stdout.truncated or not result.stdout.complete:
        return _result("invalid_probe_output")
    try:
        checks = json.loads(result.stdout.head, object_pairs_hook=_unique)
        if (type(checks) is not dict or set(checks) != _CHECKS
                or any(type(value) is not bool for value in checks.values())):
            raise ValueError("Invalid probe response.")
    except (ValueError, TypeError, RecursionError):
        return _result("invalid_probe_output")
    return _result("isolation_incomplete", checks)
