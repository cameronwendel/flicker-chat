import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from flicker_chat import native_linux as native


def process(output, **changes):
    values = dict(exit_code=0, timed_out=False, output_limited=False,
                  stdout=SimpleNamespace(head=output, truncated=False, complete=True))
    return SimpleNamespace(**(values | changes))


class NativeLinuxTests(unittest.TestCase):
    def test_non_linux_and_nested_never_launch(self):
        with patch.object(native.sys, "platform", "darwin"), patch.object(
                native, "_run", side_effect=AssertionError("unexpected subprocess")):
            self.assertEqual(native.probe(), dict(platform="linux", status="blocked",
                                                  reason="not_linux", checks={}))
        with patch.object(native.sys, "platform", "linux"), patch.dict(
                native.os.environ, {"FLICKER_NATIVE_ACTIVE": "1"}), patch.object(
                native, "_run", side_effect=AssertionError("unexpected subprocess")):
            self.assertEqual(native.probe()["reason"], "nested_probe")

    def test_permissions_failure_is_blocked(self):
        with patch.object(native.sys, "platform", "linux"), patch.object(
                native, "_run", side_effect=PermissionError()):
            result = native.probe()
        self.assertEqual((result["status"], result["reason"]), ("blocked", "probe_unavailable"))

    def test_malformed_and_incomplete_results_fail_closed(self):
        complete = {name: True for name in native._CHECKS}
        incomplete = complete | {"network_namespace": False}
        malformed = ["", "[]", "{}", json.dumps(complete | {"cpu": 1}),
                     '{"cpu":true,"cpu":true}', json.dumps(complete | {"extra": True})]
        with patch.object(native.sys, "platform", "linux"):
            for output in malformed:
                with self.subTest(output=output), patch.object(native, "_run", return_value=process(output)):
                    self.assertEqual(native.probe()["reason"], "invalid_probe_output")
            with patch.object(native, "_run", return_value=process(json.dumps(incomplete))):
                result = native.probe()
                self.assertEqual((result["status"], result["reason"]), ("blocked", "isolation_incomplete"))
            with patch.object(native, "_run", return_value=process(json.dumps(complete))):
                self.assertEqual(native.probe()["status"], "passed")

    def test_timeout_truncation_and_bounded_launch(self):
        with patch.object(native.sys, "platform", "linux"):
            for result in (process("", timed_out=True), process("", output_limited=True),
                           process("", exit_code=1)):
                with patch.object(native, "_run", return_value=result) as run:
                    self.assertEqual(native.probe()["reason"], "probe_process_failed")
                    self.assertEqual(run.call_args.kwargs["timeout"], 10)
                    self.assertEqual(run.call_args.kwargs["output_limit"], 16384)
                    self.assertEqual(run.call_args.args[0][:5], [sys.executable, "-I", "-S", "-B", "-c"])
            result = process("")
            result.stdout.truncated = True
            with patch.object(native, "_run", return_value=result):
                self.assertEqual(native.probe()["reason"], "invalid_probe_output")

    @unittest.skipUnless(sys.platform == "linux", "Linux resource controls")
    def test_linux_resource_controls_are_exercised(self):
        result = native.probe()
        self.assertEqual(result["platform"], "linux")
        self.assertTrue(result["checks"].get("cpu"), result)
        self.assertTrue(result["checks"].get("memory"), result)
        self.assertTrue(result["checks"].get("file_size"), result)
        self.assertTrue(result["checks"].get("descriptors"), result)
        if result["status"] == "passed":
            self.assertTrue(all(result["checks"].values()))
        else:
            self.assertEqual(result["status"], "blocked")

    def test_fixed_probe_compiles(self):
        compile(native._PROBE, "<native-probe>", "exec")


if __name__ == "__main__":
    unittest.main()
