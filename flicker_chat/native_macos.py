"""Opt-in macOS diagnostics using fixed synthetic operations only.

Nothing runs on import. A passing result qualifies only the current trusted
synthetic control and the observed host profile, never arbitrary projects.
"""
import json
import sys
import tempfile
from pathlib import Path

from . import sandbox, test_runner


_ADDRESS_CHECK = r"""
import json, mmap
try:
    import resource
    limit = 1024 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    available = resource.getrlimit(resource.RLIMIT_AS) == (limit, limit)
except (ImportError, AttributeError, OSError, ValueError):
    available = False
enforced = False
if available:
    try:
        # Reserve virtual address space without touching its pages.
        with mmap.mmap(-1, 2 * 1024 * 1024 * 1024):
            pass
    except (OSError, ValueError, OverflowError, MemoryError):
        enforced = True
print(json.dumps(dict(available=available, enforced=enforced)))
"""

_PROBE_KEYS = frozenset({
    "control", "outside_read", "home_read", "outside_write", "inside_write",
    "network", "minimal_env", "descendant", "timeout", "output_limit", "tree_cleanup",
})


def _address_space():
    """Return whether the limit was available and demonstrably enforced."""
    python = sandbox._test_runtime()
    with tempfile.TemporaryDirectory(prefix="flicker-address-probe-") as root:
        fixture = Path(root).resolve()
        inside = fixture / "inside"
        (inside / "scratch").mkdir(parents=True)
        result = sandbox._run(sandbox._test_prefix(python, fixture) + [_ADDRESS_CHECK],
                              cwd=inside, env=sandbox._test_env(inside),
                              timeout=sandbox.TEST_WALL_SECONDS,
                              output_limit=sandbox.TEST_OUTPUT_BYTES)
        if (result.exit_code != 0 or result.timed_out or result.output_limited
                or result.stdout.truncated or not result.stdout.complete):
            return False, False
        try:
            data = json.loads(result.stdout.head)
        except (ValueError, TypeError):
            return False, False
        if (type(data) is not dict or set(data) != {"available", "enforced"}
                or any(type(value) is not bool for value in data.values())):
            return False, False
        return data["available"], data["available"] and data["enforced"]


def probe():
    """Run explicit fixed diagnostics. Return only codes and boolean checks."""
    checks = {}

    def result(reason, passed=False):
        return dict(platform="macos", status="passed" if passed else "blocked",
                    reason=reason, checks=checks)

    if sys.platform != "darwin":
        return result("platform_unsupported")
    try:
        base = sandbox.probe()
        observed = dict(base.checks)
        checks["sandbox_probe"] = (base.passed is True
                                    and all(observed.get(key) is True for key in _PROBE_KEYS))
        for name, value in base.checks:
            if name in _PROBE_KEYS and type(value) is bool:
                checks["sandbox_" + name] = value
    except Exception:
        checks["sandbox_probe"] = False

    try:
        available, enforced = _address_space()
    except Exception:
        available, enforced = False, False
    checks["address_space_available"] = available is True
    checks["address_space_enforced"] = enforced is True

    # Qualify the stricter profile independently of the general probe.
    try:
        sandbox.qualify_test_runtime()
        checks["strict_test_profile"] = True
    except Exception:
        checks["strict_test_profile"] = False

    if not checks["sandbox_probe"]:
        return result("sandbox_blocked")
    if not checks["address_space_available"] or not checks["address_space_enforced"]:
        return result("address_space_unavailable")
    if not checks["strict_test_profile"]:
        return result("strict_sandbox_blocked")

    try:
        snapshot = test_runner.trusted_fixture()
        control = test_runner.run(snapshot, reviewed_digest=snapshot.digest, approve=lambda _: True)
        checks["trusted_control"] = control.passed is True and control.receipt.tests_run == 1
    except Exception:
        checks["trusted_control"] = False
    if not checks["trusted_control"]:
        return result("trusted_control_failed")
    return result("passed", passed=True)
