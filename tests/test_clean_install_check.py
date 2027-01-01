"""Unit tests for scripts/clean_install_check.py.

Most tests are fast and mock the subprocess/venv seams (``fake_runner``: no
venv is created and no subprocess runs). A few ``ParsingTests`` additionally
execute the real import-probe snippet in a subprocess against a minimal
staged fixture for the exact imported roots -- still no venv -- to prove
origin/baseline capture and the startup-isolated (-S) probe. The one real
clean-venv run is opt-in via FLICKER_CLEAN_INSTALL_CHECK=1 (it is
script/manual evidence, not suite time).
"""
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


def _load_module():
    path = Path(__file__).resolve().parent.parent / "scripts" / "clean_install_check.py"
    spec = importlib.util.spec_from_file_location("clean_install_check_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cic = _load_module()
REPO_ROOT = Path(__file__).resolve().parent.parent

DOCTOR_PASSED = {"platform": "macos", "status": "passed", "reason": "passed",
                 "checks": {"control": True}, "project_execution": False}
DOCTOR_BLOCKED = {"platform": "macos", "status": "blocked",
                  "reason": "sandbox_blocked",
                  "checks": {"control": False}, "project_execution": False}


def make_repo(root):
    package = root / "flicker_chat"
    (package / "static").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "native_runtime.py").write_text("# fixture\n")
    (package / "static" / "app.js").write_text("// fixture\n")
    cache = package / "__pycache__"
    cache.mkdir()
    (cache / "native_runtime.cpython-311.pyc").write_bytes(b"stale bytecode")
    tests = root / "tests"
    tests.mkdir()
    (tests / "__init__.py").write_text("")
    for name in cic.FOCUSED_TEST_FILES:
        (tests / name).write_text("# focused fixture\n")
    (tests / "test_unrelated.py").write_text("# must not be staged\n")
    scripts = root / "scripts"
    scripts.mkdir()
    (scripts / "clean_install_check.py").write_text("# self-copy marker\n")
    (root / "GPT_review.md").write_text("review v1\n")
    data = root / ".data"
    data.mkdir()
    (data / "secret.txt").write_text("do not copy\n")
    return root


def fake_runner(*, doctor_payload=None, doctor_rc=0, tests_rc=0, tests_stderr=None,
                imports_rc=0, venv_rc=0, mutate=None, git_rc=0, git_status="",
                extra_origins=None, imports_payload=None, baseline_origins=None,
                imports_stderr="", isolated_payload=None, isolated_rc=0,
                isolated_extra_origins=None, isolated_baseline_origins=None,
                isolated_stderr="", isolated_stdout=None):
    calls = []
    state = {"mutated": False}

    def runner(argv, cwd=None, env=None, timeout=None):
        argv = [str(part) for part in argv]
        calls.append({"argv": argv, "cwd": cwd, "env": env, "timeout": timeout})
        joined = " ".join(argv)
        if argv and argv[0] == "git":
            return SimpleNamespace(returncode=git_rc, stdout=git_status, stderr="")
        if "venv" in argv:
            if mutate is not None and not state["mutated"]:
                state["mutated"] = True
                mutate()
            return SimpleNamespace(returncode=venv_rc, stdout="", stderr="venv boom")
        if "-S" in argv and "extra_module_origins" in joined:
            # Startup-isolated (-S) probe. Default: a clean isolated run
            # (site disabled, so in_venv is False and no extras/baseline).
            if isolated_payload is not None:
                payload = isolated_payload
            else:
                payload = {"imported": list(cic.IMPORT_MODULES),
                           "in_venv": False,
                           "base_prefix": "/opt/base", "prefix": "/opt/base",
                           "cwd": "/tmp/stage-src",
                           "extra_module_origins": isolated_extra_origins or {},
                           "startup_baseline_module_origins":
                               isolated_baseline_origins or {},
                           "version": [3, 11]}
            return SimpleNamespace(
                returncode=isolated_rc,
                stdout=(isolated_stdout if isolated_stdout is not None
                        else json.dumps(payload) + "\n"),
                stderr=isolated_stderr)
        if "extra_module_origins" in joined:
            if imports_payload is not None:
                payload = imports_payload
            else:
                payload = {"imported": list(cic.IMPORT_MODULES), "in_venv": True,
                           "base_prefix": "/opt/base", "prefix": "/tmp/venv",
                           "cwd": "/tmp/stage-src",
                           "extra_module_origins": extra_origins or {},
                           "version": [3, 11]}
                if baseline_origins is not None:
                    payload["startup_baseline_module_origins"] = baseline_origins
            return SimpleNamespace(returncode=imports_rc,
                                   stdout=json.dumps(payload) + "\n",
                                   stderr=imports_stderr)
        if "flicker_chat.native_runtime" in joined and "doctor" in joined:
            payload = DOCTOR_PASSED if doctor_payload is None else doctor_payload
            stdout = payload if isinstance(payload, str) else json.dumps(payload)
            return SimpleNamespace(returncode=doctor_rc, stdout=stdout + "\n", stderr="")
        if "unittest" in joined:
            stderr = tests_stderr
            if stderr is None:
                stderr = "Ran 3 tests in 0.01s\n\nOK\n" if tests_rc == 0 else \
                    "Ran 3 tests in 0.01s\n\nFAILED (failures=1)\n"
            return SimpleNamespace(returncode=tests_rc, stdout="", stderr=stderr)
        return SimpleNamespace(returncode=99, stdout="", stderr="unexpected argv")

    runner.calls = calls
    return runner


def steps_by_name(report):
    return {step["name"]: step for step in report["steps"]}


class CommandBuilderTests(unittest.TestCase):
    def test_venv_command_is_without_pip(self):
        command = cic.venv_create_command("/opt/python/bin/python3", "/tmp/venv-x")
        self.assertEqual(command, ["/opt/python/bin/python3", "-I", "-B", "-m", "venv",
                                   "--without-pip", "/tmp/venv-x"])
        self.assertNotIn(" install", " ".join(command))

    def test_isolated_module_command_uses_I_B_and_cwd_bootstrap(self):
        command = cic.isolated_module_command(
            "/tmp/venv/bin/python", "flicker_chat.native_runtime", "doctor")
        self.assertEqual(command[1:4], ["-I", "-B", "-c"])
        snippet = command[-1]
        self.assertIn("os.getcwd()", snippet)
        self.assertIn("sys.path.insert(0,os.getcwd())", snippet)
        self.assertIn("flicker_chat.native_runtime", snippet)
        self.assertNotIn("PYTHONPATH", snippet)
        self.assertNotIn("PYTHONPATH", " ".join(command))

    def test_startup_isolated_command_uses_S_I_B_and_baseline_first(self):
        command = cic.startup_isolated_import_command("/tmp/venv/bin/python")
        self.assertEqual(command[1:4], ["-S", "-I", "-B"])
        snippet = command[-1]
        # Baseline capture precedes cwd insertion and any import of the
        # exact imported roots.
        self.assertLess(snippet.index("baseline=sorted"),
                        snippet.index("sys.path.insert"))
        self.assertLess(snippet.index("baseline=sorted"),
                        snippet.index("import_module"))
        self.assertIn("startup_baseline_module_origins", snippet)
        self.assertNotIn("PYTHONPATH", " ".join(command))

    def test_primary_import_snippet_captures_baseline_before_import(self):
        snippet = cic._import_snippet()
        self.assertLess(snippet.index("baseline=sorted"),
                        snippet.index("sys.path.insert"))
        self.assertLess(snippet.index("baseline=sorted"),
                        snippet.index("[importlib.import_module(m) for m in mods]"))
        self.assertIn("'startup_baseline_modules':baseline", snippet)

    def test_clean_env_drops_secrets_and_pythonpath(self):
        env = cic.clean_env(
            home="/tmp/home-x", tmpdir="/tmp/tmp-x",
            base_env={"PATH": "/usr/bin:/bin", "PYTHONPATH": "/elsewhere",
                      "PYTHONHOME": "/bad", "VIRTUAL_ENV": "/bad-venv",
                      "MY_SECRET_KEY": "must-not-leak"})
        self.assertEqual(env["HOME"], "/tmp/home-x")
        self.assertEqual(env["TMPDIR"], "/tmp/tmp-x")
        self.assertEqual(env["PYTHONNOUSERSITE"], "1")
        self.assertEqual(env["PYTHONDONTWRITEBYTECODE"], "1")
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "MY_SECRET_KEY"):
            self.assertNotIn(key, env)


class StagingTests(unittest.TestCase):
    def test_stage_copies_package_and_focused_tests_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo")
            staging = Path(tmp) / "stage-outside"
            count = cic.stage_source(repo, staging)
            self.assertTrue((staging / "flicker_chat" / "__init__.py").is_file())
            self.assertTrue((staging / "flicker_chat" / "static" / "app.js").is_file())
            for name in cic.FOCUSED_TEST_FILES:
                self.assertTrue((staging / "tests" / name).is_file(), name)
            self.assertFalse((staging / "tests" / "test_unrelated.py").exists())
            self.assertFalse((staging / ".data").exists())
            self.assertFalse(list(staging.rglob("*.pyc")))
            self.assertFalse(list(staging.rglob("__pycache__")))
            staged_text = "".join(
                p.read_text(errors="ignore")
                for p in staging.rglob("*") if p.is_file())
            self.assertNotIn("do not copy", staged_text)
            self.assertNotIn("self-copy marker", staged_text)
            self.assertFalse(
                (staging / "scripts" / "clean_install_check.py").exists())
            self.assertGreaterEqual(count, 3 + len(cic.FOCUSED_TEST_FILES))

    def test_stage_missing_package_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                cic.stage_source(Path(tmp) / "empty", Path(tmp) / "stage")


class ParsingTests(unittest.TestCase):
    def test_doctor_passed_blocked_and_mismatch(self):
        passed = cic.parse_doctor_output(json.dumps(DOCTOR_PASSED), 0)
        self.assertEqual(passed["status"], "passed")
        blocked = cic.parse_doctor_output(json.dumps(DOCTOR_BLOCKED), 2)
        self.assertEqual(blocked["status"], "blocked")
        self.assertEqual(blocked["reason"], "sandbox_blocked")
        mismatch = cic.parse_doctor_output(json.dumps(DOCTOR_BLOCKED), 0)
        self.assertEqual(mismatch["status"], "failed")
        garbage = cic.parse_doctor_output("not json\n", 0)
        self.assertEqual(garbage["status"], "failed")

    def test_doctor_checks_are_sanitized(self):
        payload = dict(DOCTOR_PASSED, checks={"control": True, "/private/path": True,
                                              "Bad Name": False, "other": "yes"})
        result = cic.parse_doctor_output(json.dumps(payload), 0)
        self.assertEqual(result["checks"], {"control": True})

    def test_unittest_counts(self):
        ok = cic.parse_unittest_output("", "Ran 28 tests in 1.0s\n\nOK (skipped=2)\n", 0)
        self.assertEqual(ok, {"tests_run": 28, "passed": True,
                              "failures": 0, "errors": 0, "skipped": 2})
        failed = cic.parse_unittest_output(
            "", "Ran 28 tests in 1.0s\n\nFAILED (failures=1, errors=2, skipped=1)\n", 1)
        self.assertFalse(failed["passed"])
        self.assertEqual((failed["failures"], failed["errors"], failed["skipped"]),
                         (1, 2, 1))
        unknown = cic.parse_unittest_output("", "boom\n", 1)
        self.assertIsNone(unknown["tests_run"])
        self.assertFalse(unknown["passed"])

    def _import_payload(self, origins, *, baseline=None, **overrides):
        payload = {"imported": list(cic.IMPORT_MODULES), "in_venv": True,
                   "base_prefix": "/opt/base", "prefix": "/tmp/venv",
                   "cwd": "/tmp/stage-src", "extra_module_origins": origins,
                   "version": [3, 11]}
        if baseline is not None:
            payload["startup_baseline_module_origins"] = baseline
        payload.update(overrides)
        return json.dumps(payload)

    def test_host_sitecustomize_only_passes_and_is_reported(self):
        result = cic.parse_import_output(self._import_payload(
            {"sitecustomize": "/opt/base/lib/python3.13/sitecustomize.py"}), 0)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["non_stdlib_imports"], [])
        self.assertEqual(result["host_site_modules"], ["sitecustomize"])
        self.assertEqual(result["host_site_module_count"], 1)
        self.assertEqual(result["host_site_module_origins"],
                         {"sitecustomize": "/opt/base/lib/python3.13/sitecustomize.py"})

    def test_host_usercustomize_only_passes_and_is_reported(self):
        result = cic.parse_import_output(self._import_payload(
            {"usercustomize": "/opt/base/lib/python3.13/site-packages/usercustomize.py"}), 0)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["host_site_modules"], ["usercustomize"])

    def test_sitecustomize_plus_evilmodule_fails(self):
        result = cic.parse_import_output(self._import_payload({
            "sitecustomize": "/opt/base/lib/python3.13/sitecustomize.py",
            "evilmodule": "/opt/base/lib/python3.13/site-packages/evilmodule.py",
        }), 0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["non_stdlib_imports"], ["evilmodule"])
        self.assertEqual(result["host_site_modules"], ["sitecustomize"])

    def test_sitecustomize_inside_venv_fails(self):
        result = cic.parse_import_output(self._import_payload(
            {"sitecustomize": "/tmp/venv/lib/python3.13/site-packages/sitecustomize.py"}), 0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["non_stdlib_imports"], ["sitecustomize"])
        self.assertEqual(result["host_site_modules"], [])

    def test_sitecustomize_inside_staged_tree_fails(self):
        result = cic.parse_import_output(self._import_payload(
            {"sitecustomize": "/tmp/stage-src/sitecustomize.py"}), 0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["host_site_modules"], [])

    def test_sitecustomize_without_origin_fails(self):
        result = cic.parse_import_output(self._import_payload(
            {"sitecustomize": None}), 0)
        self.assertFalse(result["passed"])

    def test_legacy_import_payload_stays_conservative(self):
        payload = {"imported": list(cic.IMPORT_MODULES), "in_venv": True,
                   "non_stdlib_imports": ["sitecustomize"], "version": [3, 11]}
        result = cic.parse_import_output(json.dumps(payload), 0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["host_site_modules"], [])

    def test_startup_baseline_excluded_and_reported_distinctly(self):
        # Anaconda-style: sitecustomize (plus another host startup module)
        # loaded before importing the exact roots; neither is newly imported.
        origins = {"sitecustomize": "/opt/base/lib/python3.13/sitecustomize.py",
                   "hostdep": "/opt/base/lib/python3.13/site-packages/hostdep.py"}
        result = cic.parse_import_output(
            self._import_payload(origins, baseline=dict(origins)), 0)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["non_stdlib_imports"], [])
        self.assertEqual(result["startup_baseline_modules"],
                         ["hostdep", "sitecustomize"])
        self.assertEqual(result["startup_baseline_module_origins"], origins)
        self.assertEqual(result["startup_baseline_excluded_modules"],
                         ["hostdep", "sitecustomize"])
        self.assertEqual(result["startup_baseline_excluded_module_origins"],
                         origins)
        self.assertEqual(result["startup_baseline_module_count"], 2)
        # host_site_modules stays the narrower, origin-checked subset.
        self.assertEqual(result["host_site_modules"], ["sitecustomize"])
        self.assertEqual(result["startup_baseline_failing_modules"], [])

    def test_newly_imported_module_fails_despite_baseline_present(self):
        origins = {"sitecustomize": "/opt/base/lib/python3.13/sitecustomize.py",
                   "evilmodule": "/opt/base/lib/python3.13/site-packages/evilmodule.py"}
        result = cic.parse_import_output(self._import_payload(
            origins,
            baseline={"sitecustomize": origins["sitecustomize"]}), 0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["non_stdlib_imports"], ["evilmodule"])
        self.assertEqual(result["startup_baseline_modules"], ["sitecustomize"])

    def test_baseline_origin_inside_staged_fails(self):
        origins = {"evilmod": "/tmp/stage-src/evilmod.py"}
        result = cic.parse_import_output(
            self._import_payload(origins, baseline=dict(origins)), 0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["non_stdlib_imports"], ["evilmod"])
        self.assertEqual(result["startup_baseline_excluded_modules"], [])
        self.assertEqual(result["startup_baseline_failing_modules"], ["evilmod"])

    def test_baseline_without_origin_fails(self):
        result = cic.parse_import_output(
            self._import_payload({"evilmod": None}, baseline={"evilmod": None}), 0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["non_stdlib_imports"], ["evilmod"])

    def test_baseline_inside_venv_fails(self):
        origins = {
            "sitecustomize": "/tmp/venv/lib/python3.13/site-packages/sitecustomize.py"}
        result = cic.parse_import_output(
            self._import_payload(origins, baseline=dict(origins)), 0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["non_stdlib_imports"], ["sitecustomize"])
        self.assertEqual(result["host_site_modules"], [])

    def test_isolated_probe_clean_passes_without_in_venv(self):
        # -S disables venv detection: in_venv False must not fail isolated.
        payload = self._import_payload(
            {}, baseline={}, in_venv=False, prefix="/opt/base")
        result = cic.parse_import_output(payload, 0, isolated=True)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["non_stdlib_imports"], [])
        self.assertEqual(result["host_site_modules"], [])

    def test_isolated_probe_fails_on_any_extra_including_host_site(self):
        for origins in (
                {"evilmod": "/opt/base/lib/python3.13/site-packages/evilmod.py"},
                {"sitecustomize": "/opt/base/lib/python3.13/sitecustomize.py"}):
            payload = self._import_payload(
                origins, baseline=dict(origins), in_venv=False,
                prefix="/opt/base")
            result = cic.parse_import_output(payload, 0, isolated=True)
            self.assertFalse(result["passed"], result)
            self.assertEqual(result["non_stdlib_imports"], sorted(origins))
            self.assertEqual(result["host_site_modules"], [])
            # Baseline is reported but excuses nothing in isolated mode.
            self.assertEqual(result["startup_baseline_modules"], sorted(origins))
            self.assertEqual(result["startup_baseline_excluded_modules"], [])
            self.assertEqual(result["startup_baseline_failing_modules"],
                             sorted(origins))

    def test_isolated_probe_fails_on_baseline_only_payload(self):
        # Gap regression: a payload listing a module only in the -S
        # baseline (not in extra_module_origins) must not pass isolated
        # while reporting it as startup-baseline-failing.
        payload = self._import_payload(
            {},
            baseline={"evilmod": "/opt/base/lib/python3.13/site-packages/evilmod.py"},
            in_venv=False, prefix="/opt/base")
        result = cic.parse_import_output(payload, 0, isolated=True)
        self.assertFalse(result["passed"], result)
        self.assertEqual(result["non_stdlib_imports"], ["evilmod"])
        self.assertEqual(result["startup_baseline_failing_modules"], ["evilmod"])
        self.assertEqual(result["startup_baseline_excluded_modules"], [])
        primary = cic.parse_import_output(
            self._import_payload({}), 0)
        self.assertTrue(primary["passed"], primary)
        combined = cic.combine_import_summaries(primary, result)
        self.assertFalse(combined["passed"], combined)
        self.assertFalse(combined["isolated_passed"])
        self.assertEqual(combined["non_stdlib_imports"], ["evilmod"])
        self.assertEqual(
            combined["isolated_startup_baseline_failing_modules"], ["evilmod"])

    def test_combine_fails_closed_on_isolated_passed_with_baseline_failing(self):
        # Defense in depth at the combine layer: even a hand-built
        # isolated summary claiming passed=True cannot pass combined
        # while its startup_baseline_failing_modules is non-empty, and
        # an isolated invalid-output reason surfaces distinctly.
        primary = cic.parse_import_output(self._import_payload({}), 0)
        self.assertTrue(primary["passed"], primary)
        isolated = dict(primary, passed=True,
                        startup_baseline_failing_modules=["evilmod"],
                        reason="import_output_invalid")
        combined = cic.combine_import_summaries(primary, isolated)
        self.assertFalse(combined["passed"], combined)
        self.assertEqual(combined["non_stdlib_imports"], ["evilmod"])
        self.assertEqual(
            combined["isolated_startup_baseline_failing_modules"], ["evilmod"])
        self.assertEqual(combined["isolated_reason"], "import_output_invalid")
        self.assertIsNone(combined.get("reason"))

    def test_preloaded_project_dependency_fails_when_combined(self):
        # Gameability: fake sitecustomize preloads evilmod (primary sees it
        # only in the baseline), importing the exact roots imports
        # evilmod (isolated -S probe sees it as a newly imported extra)
        # -- must FAIL, narrowed to those roots, not the whole package.
        origins = {"sitecustomize": "/opt/base/lib/python3.13/sitecustomize.py",
                   "evilmod": "/opt/base/lib/python3.13/site-packages/evilmod.py"}
        primary = cic.parse_import_output(
            self._import_payload(origins, baseline=dict(origins)), 0)
        self.assertTrue(primary["passed"], primary)
        isolated = cic.parse_import_output(self._import_payload(
            {"evilmod": origins["evilmod"]}, baseline={},
            in_venv=False, prefix="/opt/base"), 0, isolated=True)
        self.assertFalse(isolated["passed"])
        combined = cic.combine_import_summaries(primary, isolated)
        self.assertFalse(combined["passed"])
        self.assertEqual(combined["non_stdlib_imports"], ["evilmod"])
        self.assertEqual(combined["preloaded_project_dependencies"], ["evilmod"])
        self.assertFalse(combined["isolated_passed"])
        self.assertEqual(combined["startup_baseline_modules"],
                         ["evilmod", "sitecustomize"])
        self.assertEqual(combined["host_site_modules"], ["sitecustomize"])
        # Isolated diagnostics surface distinctly from the primary ones.
        self.assertEqual(combined["isolated_non_stdlib_imports"], ["evilmod"])
        self.assertEqual(combined["isolated_startup_baseline_failing_modules"], [])
        self.assertIsNone(combined["isolated_reason"])

    def test_import_snippet_reports_real_origins(self):
        # Real (non-mocked) execution of the probe snippet against a minimal
        # staged fixture for the exact imported roots: every extra this
        # interpreter loaded must carry an origin entry, and a base-prefix
        # sitecustomize must not be a failure.
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "flicker_chat"
            package.mkdir()
            for name in ("__init__.py", "native_runtime.py",
                         "trusted_workspace.py", "providers.py"):
                (package / name).write_text("")
            completed = subprocess.run(
                [sys.executable, "-I", "-B", "-c", cic._import_snippet()],
                cwd=tmp, capture_output=True, text=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            payload = json.loads(completed.stdout.strip().splitlines()[-1])
            self.assertTrue(payload["extra_module_origins"] is not None)
            self.assertEqual(set(payload["extra_module_origins"]),
                             set(payload["extra_modules"]))
            # Baseline is captured pre-import and reported distinctly.
            self.assertIn("startup_baseline_modules", payload)
            self.assertEqual(set(payload["startup_baseline_module_origins"]),
                             set(payload["startup_baseline_modules"]))
            self.assertLessEqual(set(payload["startup_baseline_modules"]),
                                 set(payload["extra_modules"]))
            result = cic.parse_import_output(completed.stdout, 0)
            self.assertEqual(result["startup_baseline_modules"],
                             payload["startup_baseline_modules"])
            if "sitecustomize" in payload["extra_module_origins"]:
                origin = payload["extra_module_origins"]["sitecustomize"]
                if origin and origin.startswith(payload["base_prefix"]):
                    self.assertNotIn("sitecustomize",
                                     result["non_stdlib_imports"] or [])
                    self.assertIn("sitecustomize", result["host_site_modules"])
            # Real isolated (-S) execution: site/sitecustomize disabled,
            # clean fixture imports pass with no extras at all.
            isolated = subprocess.run(
                cic.startup_isolated_import_command(sys.executable),
                cwd=tmp, capture_output=True, text=True, check=False)
            self.assertEqual(isolated.returncode, 0, isolated.stderr)
            isolated_result = cic.parse_import_output(
                isolated.stdout, 0, isolated=True)
            self.assertTrue(isolated_result["passed"], isolated_result)
            self.assertEqual(isolated_result["non_stdlib_imports"], [])

    def test_real_newly_imported_third_party_fails_both_probes(self):
        # Real execution: importing the exact roots (this fixture's
        # ``flicker_chat/__init__.py``) imports a sibling third-party
        # module that was NOT in the startup baseline -- both probes fail.
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "flicker_chat"
            package.mkdir()
            (package / "__init__.py").write_text("import evilmod\n")
            for name in ("native_runtime.py", "trusted_workspace.py",
                         "providers.py"):
                (package / name).write_text("")
            (Path(tmp) / "evilmod.py").write_text("VALUE = 1\n")
            primary = subprocess.run(
                cic.isolated_import_command(sys.executable),
                cwd=tmp, capture_output=True, text=True, check=False)
            self.assertEqual(primary.returncode, 0, primary.stderr)
            primary_result = cic.parse_import_output(primary.stdout, 0)
            self.assertNotIn("evilmod",
                             primary_result["startup_baseline_modules"])
            self.assertIn("evilmod", primary_result["non_stdlib_imports"])
            self.assertFalse(primary_result["passed"])
            isolated = subprocess.run(
                cic.startup_isolated_import_command(sys.executable),
                cwd=tmp, capture_output=True, text=True, check=False)
            self.assertEqual(isolated.returncode, 0, isolated.stderr)
            isolated_result = cic.parse_import_output(
                isolated.stdout, 0, isolated=True)
            self.assertIn("evilmod", isolated_result["non_stdlib_imports"])
            self.assertFalse(isolated_result["passed"])

    def test_real_preloaded_dependency_fails_isolated_probe(self):
        # Real gameability simulation: a fake host sitecustomize (via
        # PYTHONPATH, loaded by site at startup in a plain -B run)
        # preloads evilmod; importing the exact roots imports evilmod. The
        # primary baseline excludes evilmod, but the -S isolated probe
        # (PYTHONPATH ignored under -I, sitecustomize not loaded) cannot
        # import it and fails -- combined result must fail.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            host = root / "host"
            host.mkdir()
            (host / "sitecustomize.py").write_text("import evilmod\n")
            (host / "evilmod.py").write_text("VALUE = 1\n")
            stage = root / "stage"
            package = stage / "flicker_chat"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("import evilmod\n")
            for name in ("native_runtime.py", "trusted_workspace.py",
                         "providers.py"):
                (package / name).write_text("")
            env = dict(os.environ)
            env["PYTHONPATH"] = str(host)
            env["PYTHONNOUSERSITE"] = "1"
            primary = subprocess.run(
                [sys.executable, "-B", "-c", cic._import_snippet()],
                cwd=str(stage), env=env, capture_output=True, text=True,
                check=False)
            self.assertEqual(primary.returncode, 0, primary.stderr)
            payload = json.loads(primary.stdout.strip().splitlines()[-1])
            if "evilmod" not in payload.get("startup_baseline_modules", []):
                self.skipTest(
                    "PYTHONPATH sitecustomize preload not loaded by this "
                    "interpreter; mock gameability tests still cover logic")
            primary_result = cic.parse_import_output(primary.stdout, 0)
            self.assertIn("evilmod",
                          primary_result["startup_baseline_excluded_modules"])
            isolated = subprocess.run(
                cic.startup_isolated_import_command(sys.executable),
                cwd=str(stage), env=env, capture_output=True, text=True,
                check=False)
            isolated_result = cic.parse_import_output(
                isolated.stdout, isolated.returncode, isolated=True)
            self.assertFalse(isolated_result["passed"], isolated_result)
            combined = cic.combine_import_summaries(
                primary_result, isolated_result)
            self.assertFalse(combined["passed"])

    def test_classify_overall_exit2_only_for_doctor_blocked(self):
        self.assertEqual(cic.classify_overall(hard_failed=False,
                                              doctor_status="blocked",
                                              repo_unchanged=True), ("blocked", 2))
        self.assertEqual(cic.classify_overall(hard_failed=False,
                                              doctor_status="passed",
                                              repo_unchanged=True), ("passed", 0))
        for kwargs in (
                {"hard_failed": True, "doctor_status": "blocked", "repo_unchanged": True},
                {"hard_failed": False, "doctor_status": "failed", "repo_unchanged": True},
                {"hard_failed": False, "doctor_status": "blocked", "repo_unchanged": False},
                {"hard_failed": False, "doctor_status": None, "repo_unchanged": True},
        ):
            self.assertEqual(cic.classify_overall(**kwargs), ("failed", 1), kwargs)


class RunCheckTests(unittest.TestCase):
    def run_fixture(self, runner, mutate_root=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        repo = make_repo(Path(tmp.name) / "repo")
        if mutate_root is not None:
            mutate_root(repo)
        return cic.run_check(repo, runner=runner), repo

    def test_happy_path_passes_outside_repo(self):
        runner = fake_runner()
        (report, code), repo = self.run_fixture(runner)
        self.assertEqual(code, 0, report)
        self.assertEqual(report["status"], "passed")
        self.assertTrue(report["repo"]["unchanged"])
        self.assertEqual(report["focused_tests"]["tests_run"], 3)
        steps = steps_by_name(report)
        self.assertEqual(steps["doctor"]["status"], "passed")
        self.assertEqual(steps["imports"]["status"], "passed")
        self.assertTrue(report["imports"]["isolated_passed"])
        self.assertEqual(report["imports"]["preloaded_project_dependencies"], [])
        self.assertEqual(report["imports"]["startup_baseline_modules"], [])
        import_calls = [c for c in runner.calls
                        if "extra_module_origins" in " ".join(c["argv"])]
        self.assertEqual(len(import_calls), 2)
        self.assertEqual(
            sum(1 for c in import_calls if "-S" in c["argv"]), 1)

        venv_calls = [c for c in runner.calls if "venv" in c["argv"]]
        self.assertEqual(len(venv_calls), 1)
        self.assertIn("--without-pip", venv_calls[0]["argv"])
        staged_calls = [c for c in runner.calls
                        if c["cwd"] and "src" in Path(c["cwd"]).name]
        for call in runner.calls:
            if call["argv"] and call["argv"][0] != "git":
                self.assertIn("-B", call["argv"], call)
                self.assertIn("-I", call["argv"], call)
                self.assertIn(call["argv"][1], ("-I", "-S"), call)
            if call["env"] is not None:
                self.assertNotIn("PYTHONPATH", call["env"])
                self.assertNotIn(str(repo), call["env"]["HOME"])
                self.assertNotIn(str(repo), call["env"]["TMPDIR"])
        for call in staged_calls:
            self.assertNotEqual(Path(call["cwd"]), repo)
            self.assertNotIn(str(repo), call["cwd"])
        self.assertIn("source smoke is not package-install proof",
                      report["limitations"])
        self.assertTrue(any("Linux unverified" in item
                            for item in report["limitations"]))

    def test_doctor_blocked_exit2_is_not_a_pass(self):
        runner = fake_runner(doctor_payload=DOCTOR_BLOCKED, doctor_rc=2)
        (report, code), _repo = self.run_fixture(runner)
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["doctor"]["status"], "blocked")
        self.assertEqual(report["doctor"]["reason"], "sandbox_blocked")
        steps = steps_by_name(report)
        self.assertEqual(steps["imports"]["status"], "passed")
        self.assertEqual(steps["focused_tests"]["status"], "passed")
        self.assertEqual(steps["doctor"]["status"], "blocked")

    def test_focused_test_failure_fails(self):
        runner = fake_runner(tests_rc=1)
        (report, code), _repo = self.run_fixture(runner)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(steps_by_name(report)["focused_tests"]["status"], "failed")

    def test_doctor_malformed_output_fails(self):
        runner = fake_runner(doctor_payload="garbage", doctor_rc=0)
        (report, code), _repo = self.run_fixture(runner)
        self.assertEqual(code, 1)
        self.assertEqual(report["doctor"]["status"], "failed")

    def test_repo_change_during_run_fails(self):
        holder = {}

        def mutate():
            (holder["repo"] / "GPT_review.md").write_text("tampered during run\n")

        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo")
            holder["repo"] = repo
            runner = fake_runner(mutate=mutate)
            report, code = cic.run_check(repo, runner=runner)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["repo"]["unchanged"])
        self.assertNotEqual(report["repo"]["gpt_review_sha256_before"],
                            report["repo"]["gpt_review_sha256_after"])

    def test_venv_failure_skips_later_steps(self):
        runner = fake_runner(venv_rc=1)
        (report, code), _repo = self.run_fixture(runner)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "failed")
        joined = " ".join(" ".join(c["argv"]) for c in runner.calls)
        self.assertNotIn("doctor", joined)
        self.assertEqual(report["doctor"]["status"], "failed")
        self.assertIsNone(report["focused_tests"])

    def test_git_unavailable_falls_back_to_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo")
            snapshot = cic.snapshot_repo_state(repo, runner=fake_runner(git_rc=128))
        self.assertFalse(snapshot["git_available"])
        self.assertIsNone(snapshot["git_status"])
        self.assertEqual(len(snapshot["gpt_review_sha256"]), 64)

    def test_main_prints_json_and_returns_blocked_code(self):
        runner = fake_runner(doctor_payload=DOCTOR_BLOCKED, doctor_rc=2)
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo")
            output = io.StringIO()
            with redirect_stdout(output):
                code = cic.main(["--repo-root", str(repo)], runner=runner)
        self.assertEqual(code, 2)
        report = json.loads(output.getvalue())
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["doctor"]["reason"], "sandbox_blocked")

    def test_host_sitecustomize_reported_and_imports_pass(self):
        runner = fake_runner(extra_origins={
            "sitecustomize": "/opt/base/lib/python3.13/sitecustomize.py"})
        (report, code), _repo = self.run_fixture(runner)
        self.assertEqual(code, 0, report)
        self.assertEqual(report["imports"]["host_site_modules"], ["sitecustomize"])
        self.assertEqual(report["imports"]["host_site_module_count"], 1)
        self.assertEqual(report["imports"]["non_stdlib_imports"], [])
        step = steps_by_name(report)["imports"]
        self.assertEqual(step["status"], "passed")
        self.assertEqual(step["host_site_modules"], ["sitecustomize"])

    def test_sitecustomize_plus_evilmodule_fails_run(self):
        runner = fake_runner(extra_origins={
            "sitecustomize": "/opt/base/lib/python3.13/sitecustomize.py",
            "evilmodule": "/tmp/venv/lib/python3.13/site-packages/evilmodule.py"})
        (report, code), _repo = self.run_fixture(runner)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["imports"]["non_stdlib_imports"], ["evilmodule"])

    def test_preloaded_project_dependency_fails_run(self):
        # Gameability at run level: primary baseline contains evilmod
        # (preloaded by fake sitecustomize), isolated -S probe shows
        # importing the exact roots imports evilmod -- must fail, not
        # pass as baseline (narrowed to those roots, not the package).
        origins = {
            "sitecustomize": "/opt/base/lib/python3.13/sitecustomize.py",
            "evilmod": "/opt/base/lib/python3.13/site-packages/evilmod.py"}
        runner = fake_runner(
            extra_origins=dict(origins), baseline_origins=dict(origins),
            isolated_extra_origins={"evilmod": origins["evilmod"]})
        (report, code), _repo = self.run_fixture(runner)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["imports"]["passed"])
        self.assertEqual(report["imports"]["non_stdlib_imports"], ["evilmod"])
        self.assertEqual(report["imports"]["preloaded_project_dependencies"],
                         ["evilmod"])
        self.assertEqual(report["imports"]["startup_baseline_modules"],
                         ["evilmod", "sitecustomize"])
        self.assertEqual(report["imports"]["startup_baseline_excluded_modules"],
                         ["evilmod", "sitecustomize"])
        self.assertEqual(report["imports"]["host_site_modules"], ["sitecustomize"])
        self.assertFalse(report["imports"]["isolated_passed"])
        self.assertEqual(steps_by_name(report)["imports"]["status"], "failed")

    def test_isolated_probe_failure_fails_run(self):
        runner = fake_runner(
            extra_origins={
                "sitecustomize": "/opt/base/lib/python3.13/sitecustomize.py"},
            baseline_origins={
                "sitecustomize": "/opt/base/lib/python3.13/sitecustomize.py"},
            isolated_rc=1)
        (report, code), _repo = self.run_fixture(runner)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["imports"]["isolated_passed"])
        self.assertEqual(steps_by_name(report)["imports"]["status"], "failed")

    def test_isolated_failure_diagnostics_surfaced_distinctly(self):
        # Primary probe passes (rc 0, clean payload); the isolated -S
        # probe fails with its own stderr marker and an unparsable
        # stdout. The step must carry the isolated tail/exit code and
        # report the isolated reason distinctly, not just the primary
        # probe's (passing) output_tail.
        runner = fake_runner(
            imports_stderr="primary tail marker",
            isolated_rc=1,
            isolated_stdout="isolated garbage not json\n",
            isolated_stderr="isolated tail marker")
        (report, code), _repo = self.run_fixture(runner)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "failed")
        step = steps_by_name(report)["imports"]
        self.assertEqual(step["status"], "failed")
        self.assertEqual(step["exit_code"], 1)
        self.assertEqual(step["primary_exit_code"], 0)
        self.assertEqual(step["isolated_exit_code"], 1)
        self.assertIn("isolated tail marker", step["isolated_output_tail"])
        self.assertIn("isolated garbage not json", step["isolated_output_tail"])
        self.assertNotIn("isolated tail marker", step.get("output_tail", ""))
        self.assertNotIn("primary_output_tail", step)
        self.assertFalse(report["imports"]["isolated_passed"])
        self.assertEqual(report["imports"]["isolated_reason"],
                         "import_output_invalid")
        self.assertEqual(
            report["imports"]["isolated_startup_baseline_failing_modules"], [])
        self.assertEqual(step["isolated_reason"], "import_output_invalid")

    def test_isolated_baseline_only_failure_fails_run(self):
        # Run-level baseline gap: isolated payload lists evilmod only
        # in its baseline; the run must fail with it surfaced under the
        # distinct isolated baseline-failing key.
        runner = fake_runner(
            isolated_baseline_origins={
                "evilmod": "/opt/base/lib/python3.13/site-packages/evilmod.py"})
        (report, code), _repo = self.run_fixture(runner)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["imports"]["passed"])
        self.assertFalse(report["imports"]["isolated_passed"])
        self.assertEqual(report["imports"]["non_stdlib_imports"], ["evilmod"])
        self.assertEqual(
            report["imports"]["isolated_startup_baseline_failing_modules"],
            ["evilmod"])
        self.assertEqual(steps_by_name(report)["imports"]["status"], "failed")

    def test_baseline_inside_staged_fails_run(self):
        origins = {"evilmod": "/tmp/stage-src/evilmod.py"}
        runner = fake_runner(extra_origins=dict(origins),
                             baseline_origins=dict(origins))
        (report, code), _repo = self.run_fixture(runner)
        self.assertEqual(code, 1)
        self.assertEqual(report["imports"]["non_stdlib_imports"], ["evilmod"])
        self.assertEqual(report["imports"]["startup_baseline_failing_modules"],
                         ["evilmod"])

    def test_platform_is_linux_and_linux_verified_gating(self):
        runner = fake_runner()
        (report, code), _repo = self.run_fixture(runner)
        self.assertEqual(report["platform_is_linux"],
                         sys.platform.startswith("linux"))
        expected = bool(report["platform_is_linux"]
                        and report["status"] == "passed"
                        and code == 0
                        and report["doctor"]["status"] == "passed"
                        and report["focused_tests"]["passed"])
        self.assertEqual(report["linux_verified"], expected)
        self.assertTrue(any("Linux unverified without a real Linux runner" in item
                            for item in report["limitations"]))

    def test_linux_verified_true_only_on_linux_pass(self):
        with mock.patch.object(cic.sys, "platform", "linux"):
            runner = fake_runner()
            (report, code), _repo = self.run_fixture(runner)
            self.assertTrue(report["platform_is_linux"])
            self.assertTrue(report["linux_verified"], report)
            runner = fake_runner(doctor_payload=DOCTOR_BLOCKED, doctor_rc=2)
            (report, code), _repo = self.run_fixture(runner)
            self.assertEqual(code, 2)
            self.assertTrue(report["platform_is_linux"])
            self.assertFalse(report["linux_verified"])

    def test_simulated_linux_failed_imports_not_linux_verified(self):
        # Simulated Linux only (mocked sys.platform); this is not native
        # Linux qualification. Failed imports must block linux_verified
        # even when doctor and focused tests pass.
        with mock.patch.object(cic.sys, "platform", "linux"):
            runner = fake_runner(imports_rc=1)
            (report, code), _repo = self.run_fixture(runner)
            self.assertEqual(code, 1)
            self.assertEqual(report["status"], "failed")
            self.assertTrue(report["platform_is_linux"])
            self.assertEqual(report["doctor"]["status"], "passed")
            self.assertTrue(report["focused_tests"]["passed"])
            self.assertFalse(report["imports"]["passed"])
            self.assertFalse(report["linux_verified"], report)

    def test_simulated_linux_changed_repo_not_linux_verified(self):
        # Simulated Linux only (mocked sys.platform); this is not native
        # Linux qualification. A repository change during the run must
        # block linux_verified even when doctor and tests pass.
        holder = {}

        def mutate():
            (holder["repo"] / "GPT_review.md").write_text("tampered during run\n")

        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo")
            holder["repo"] = repo
            runner = fake_runner(mutate=mutate)
            with mock.patch.object(cic.sys, "platform", "linux"):
                report, code = cic.run_check(repo, runner=runner)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "failed")
        self.assertTrue(report["platform_is_linux"])
        self.assertEqual(report["doctor"]["status"], "passed")
        self.assertTrue(report["focused_tests"]["passed"])
        self.assertFalse(report["repo"]["unchanged"])
        self.assertFalse(report["linux_verified"], report)

    def test_simulated_linux_all_success_synthetic_control_verified(self):
        # Simulated Linux only (mocked sys.platform) synthetic control;
        # this is not native Linux qualification.
        with mock.patch.object(cic.sys, "platform", "linux"):
            runner = fake_runner()
            (report, code), _repo = self.run_fixture(runner)
            self.assertEqual(code, 0)
            self.assertEqual(report["status"], "passed")
            self.assertTrue(report["platform_is_linux"])
            self.assertTrue(report["linux_verified"], report)

    def test_argparse_usage_errors_exit_1_not_2(self):
        for argv in (["--unknown-flag"], ["--timeout-seconds", "0"],
                     ["--repo-root", "/definitely/missing-clean-install-root"]):
            with redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    cic.main(argv, runner=fake_runner())
            self.assertEqual(caught.exception.code, 1, argv)


@unittest.skipUnless(os.environ.get("FLICKER_CLEAN_INSTALL_CHECK") == "1",
                     "real clean-venv run is opt-in (FLICKER_CLEAN_INSTALL_CHECK=1)")
class RealCleanVenvTests(unittest.TestCase):
    def test_real_clean_venv_smoke(self):
        report, code = cic.run_check(REPO_ROOT)
        steps = steps_by_name(report)
        self.assertEqual(steps["imports"]["status"], "passed", report)
        self.assertIsInstance(report["imports"]["host_site_modules"], list)
        self.assertEqual(report["imports"]["host_site_module_count"],
                         len(report["imports"]["host_site_modules"]))
        self.assertIsInstance(report["imports"]["startup_baseline_modules"], list)
        self.assertEqual(
            report["imports"]["startup_baseline_module_count"],
            len(report["imports"]["startup_baseline_modules"]))
        self.assertEqual(
            report["imports"]["startup_baseline_module_origins"].keys(),
            set(report["imports"]["startup_baseline_modules"]))
        self.assertTrue(report["imports"]["isolated_passed"], report)
        self.assertEqual(
            report["imports"]["preloaded_project_dependencies"], [])
        self.assertEqual(steps["focused_tests"]["status"], "passed", report)
        self.assertIn(report["doctor"]["status"], ("passed", "blocked"), report)
        self.assertTrue(report["repo"]["unchanged"], report)
        self.assertIn(code, (0, 2), report)


if __name__ == "__main__":
    unittest.main()
