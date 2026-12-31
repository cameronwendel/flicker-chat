"""Mocked diagnostics. These tests never launch a process."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from flicker_chat import native_macos as native, sandbox


def base_probe(*, passed=True, checks=None):
    checks = tuple((name, True) for name in native._PROBE_KEYS) if checks is None else checks
    return SimpleNamespace(passed=passed, checks=checks, reason="/private/secret")


class NativeMacOSTests(unittest.TestCase):
    def test_unsupported_does_not_probe(self):
        with patch.object(native.sys, "platform", "linux"), patch.object(sandbox, "probe") as base:
            self.assertEqual(native.probe(), dict(platform="macos", status="blocked",
                                                 reason="platform_unsupported", checks={}))
            base.assert_not_called()

    def test_partial_probe_blocks_without_raw_details(self):
        base = base_probe(checks=(("control", True), ("/private/secret", True)))
        with (patch.object(native.sys, "platform", "darwin"), patch.object(sandbox, "probe", return_value=base),
              patch.object(native, "_address_space", return_value=(True, True)),
              patch.object(sandbox, "qualify_test_runtime") as strict,
              patch.object(native.test_runner, "run") as control):
            result = native.probe()
        self.assertEqual(result["reason"], "sandbox_blocked")
        self.assertNotIn("/private/secret", str(result))
        strict.assert_called_once()
        control.assert_not_called()

    def test_address_space_and_strict_profile_are_independent(self):
        with (patch.object(native.sys, "platform", "darwin"),
              patch.object(sandbox, "probe", return_value=base_probe()),
              patch.object(native, "_address_space", return_value=(True, False)),
              patch.object(sandbox, "qualify_test_runtime") as strict,
              patch.object(native.test_runner, "run") as control):
            result = native.probe()
        self.assertEqual(result["reason"], "address_space_unavailable")
        self.assertTrue(result["checks"]["address_space_available"])
        self.assertFalse(result["checks"]["address_space_enforced"])
        strict.assert_called_once()
        control.assert_not_called()

    def test_strict_failure_blocks_control_without_exception_text(self):
        with (patch.object(native.sys, "platform", "darwin"),
              patch.object(sandbox, "probe", return_value=base_probe()),
              patch.object(native, "_address_space", return_value=(True, True)),
              patch.object(sandbox, "qualify_test_runtime", side_effect=RuntimeError("private detail")),
              patch.object(native.test_runner, "run") as control):
            result = native.probe()
        self.assertEqual(result["reason"], "strict_sandbox_blocked")
        self.assertNotIn("private detail", str(result))
        control.assert_not_called()

    def test_success_requires_trusted_control(self):
        control = SimpleNamespace(passed=True, receipt=SimpleNamespace(tests_run=1))
        with (patch.object(native.sys, "platform", "darwin"),
              patch.object(sandbox, "probe", return_value=base_probe()),
              patch.object(native, "_address_space", return_value=(True, True)),
              patch.object(sandbox, "qualify_test_runtime"),
              patch.object(native.test_runner, "run", return_value=control) as run):
            result = native.probe()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["reason"], "passed")
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(run.call_args.args[0], native.test_runner.trusted_fixture())
        self.assertTrue(all(type(v) is bool for v in result["checks"].values()))

    def test_failed_control_blocks(self):
        control = SimpleNamespace(passed=False, receipt=SimpleNamespace(tests_run=0))
        with (patch.object(native.sys, "platform", "darwin"),
              patch.object(sandbox, "probe", return_value=base_probe()),
              patch.object(native, "_address_space", return_value=(True, True)),
              patch.object(sandbox, "qualify_test_runtime"),
              patch.object(native.test_runner, "run", return_value=control)):
            result = native.probe()
        self.assertEqual(result["reason"], "trusted_control_failed")
        self.assertEqual(result["status"], "blocked")

    def test_address_probe_rejects_untrusted_output(self):
        output = SimpleNamespace(exit_code=0, timed_out=False, output_limited=False,
                                 stdout=SimpleNamespace(head="/private/secret", truncated=False, complete=True))
        with (patch.object(sandbox, "_test_runtime", return_value="/synthetic/python"),
              patch.object(sandbox, "_test_prefix", return_value=[]),
              patch.object(sandbox, "_run", return_value=output)):
            self.assertEqual(native._address_space(), (False, False))


if __name__ == "__main__":
    unittest.main()
