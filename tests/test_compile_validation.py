"""Offline compile-validation regression for bounded repair (Item 5, Delphi Q1-Q8).

Justification for this new file (ownership allows ONE new test module):
the behavior spans both seams -- ``tool_loop.plan()`` (primary bounded
correction) and ``development.repair()`` (secondary launch guard) --
plus their composition. Keeping the cross-seam regression in one
offline module avoids touching the two existing suites for a slice
whose contract is precisely the interaction between them.

Shared-helper seam: Delphi Q7 requires ONE private pure helper used by
both call sites, importable by both without circularity. The tests pin
that helper as ``tool_loop._compile_validation_feedback(path, text)``
(``development`` already imports ``tool_loop``; the reverse would be
circular). It returns the exact sanitized feedback string, or ``None``
when the candidate passes / is out of scope. All other tests exercise
only public seams (``tool_loop.plan``, ``development.repair`` /
``run_tests``) with scripted responders and direct planners -- no live
model, no network, no endpoint contact.

Trigger (Q5): exact case-sensitive ``path.endswith(".py")`` only.
``.PY`` / ``.pyi`` / ``.pyw`` / extensionless and other paths are
transparent to this gate (documented bypass, including on
case-insensitive filesystems); each class is tested below with content
that would fail Python compilation.

Null bytes: ``ProjectSnapshot``/``EditPlan.replace_lines`` reject NUL
text before ``compile()`` is reachable through the public proposing
path, so the compile-time ``ValueError``/``SyntaxError`` null-byte case
is exercised at the shared helper directly and via injected
``compile()`` failures at both call sites (counting toward the Q3 cap).

Corrective pins (re-review of the red parent): the helper must call
builtin ``compile`` exactly once per gated candidate with the exact
materialized full text, the fixed filename ``"<candidate>"``, mode
``"exec"`` and ``dont_inherit=True`` (the ``native_runtime`` precedent:
no path/source-derived filename), must not call it at all for non-.py
paths, and must never execute its result or the candidate code. The
secondary guard gets the same materialized-full-text pin through a
direct planner whose fragment is clean alone but whose retained
baseline is broken, so only compiling the full candidate stops it.
"""

import ast
import copy
import json
import tempfile
import unittest
import warnings
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

from flicker_chat import development, tool_loop
from flicker_chat.projects import ProjectSnapshot
from flicker_chat.resource_watchdog import ResourceWatchdog
from flicker_chat.workspace_edits import EditPlan

REAL_COMPILE = compile
SENTINEL = "SENTINEL_LEAK_9f3c7"
HELPER = "_compile_validation_feedback"

ARITHMETIC = "arithmetic.py"
TEST_FILE = "test_arithmetic.py"
TEST_BEFORE = (
    "import unittest\n"
    "from arithmetic import value\n"
    "class TestValue(unittest.TestCase):\n"
    "    def test_value(self):\n"
    "        self.assertEqual(value(), 2)\n"
)
BASE_ARITHMETIC = "def value():\n    return 0\n"
GOAL = "Repair value() to return 2."


def feedback(line, column):
    return (f"Candidate Python file failed compile validation at line {line}, "
            f"column {column}. Correct the proposal and retry.")


def helper(path, text):
    return getattr(tool_loop, HELPER)(path, text)


def fake_compile_marker(marker, exc_factory):
    """compile() stand-in: raise for marker text, real-compile otherwise."""
    def fake(source, filename="<candidate>", mode="exec", dont_inherit=False, **_kw):
        if isinstance(source, str) and marker in source:
            raise exc_factory()
        return REAL_COMPILE(source, filename, mode, dont_inherit=dont_inherit)
    return fake


def propose(path, start, end, replacement):
    return ("project.propose", dict(path=path, start=start, end=end, replacement=replacement))


def read(path="arithmetic.py", start=1, end=2):
    return ("project.read", dict(path=path, start=start, end=end))


class ScriptedResponder:
    """Deterministic OpenAI-envelope responder; captures every request body."""

    def __init__(self, script):
        self.script = list(script)
        self.bodies = []
        self.calls = 0

    def __call__(self, body):
        self.bodies.append(copy.deepcopy(body))
        if self.calls >= len(self.script):
            raise AssertionError("scripted responder exhausted (extra planning round)")
        name, args = self.script[self.calls]
        self.calls += 1
        description = next(d.description for d in tool_loop.TOOLS if d.name == name)
        native = next(t["function"]["name"] for t in body["tools"]
                      if t["function"]["description"] == description)
        call = dict(type="function", id=f"call_{self.calls}",
                    function=dict(name=native, arguments=json.dumps(args)))
        return {"choices": [{"message": {"tool_calls": [call]}}]}

    def body_has(self, index, text):
        if index >= len(self.bodies):
            return False
        return text in json.dumps(self.bodies[index], ensure_ascii=False)

    def final_bodies_have(self, text):
        return any(text in json.dumps(b, ensure_ascii=False) for b in self.bodies[1:])


def arithmetic_snapshot(extra=None):
    files = {ARITHMETIC: BASE_ARITHMETIC, TEST_FILE: TEST_BEFORE}
    if extra:
        files.update(extra)
    return ProjectSnapshot.create("fixture", files)


# ---------------------------------------------------------------------------
# Shared helper: Q1/Q5/Q6 semantics
# ---------------------------------------------------------------------------

class CompileHelperTests(unittest.TestCase):
    def test_clean_py_and_non_py_returns_none(self):
        self.assertIsNone(helper("mod.py", "x = 2\n"))
        self.assertIsNone(helper("mod.txt", "def broken(:\n"))

    def test_syntax_table_exact_coordinates(self):
        cases = (
            ("unindented-granite", "def value():\nreturn 2\n", 2, 1),
            ("missing-colon", "def value()\n    return 2\n", 1, 12),
            ("unclosed-bracket", "x = (\n", 1, 5),
            ("retained-baseline-error",
             "def value():\n    return 2\ndef broken(:\n    pass\n", 3, 12),
        )
        for label, text, line, column in cases:
            with self.subTest(label=label):
                self.assertEqual(feedback(line, column), helper("mod.py", text))

    def test_compile_only_scope_errors_prove_compile_not_ast_parse(self):
        # ast.parse accepts both; compile() (symtable scope checks) rejects.
        for label, text in (("return-outside-function", "return 5\n"),
                            ("break-outside-loop", "break\n")):
            with self.subTest(label=label):
                ast.parse(text)  # must NOT raise: gate cannot be ast.parse
                self.assertEqual(feedback(1, 1), helper("mod.py", text))

    def test_non_py_paths_transparent_even_when_uncompilable(self):
        for path in ("mod.PY", "mod.pyi", "mod.pyw", "mod", "mod.txt", "sub/mod.PY"):
            with self.subTest(path=path):
                self.assertIsNone(helper(path, "return 5\n"))
        # Exact lowercase .py (only) is gated.
        self.assertEqual(feedback(1, 1), helper("sub/mod.py", "return 5\n"))

    def test_null_bytes_normalize_to_1_1(self):
        # Real compile() raises SyntaxError (3.13) with lineno None here;
        # either way the contract is fixed feedback at (1, 1).
        self.assertEqual(feedback(1, 1), helper("mod.py", "x = 1\x00\n"))

    def test_null_byte_value_error_maps_to_1_1(self):
        with patch(f"flicker_chat.tool_loop.compile", create=True,
                   side_effect=ValueError(f"null bytes {SENTINEL}")):
            result = helper("mod.py", "x = 1\n")
        self.assertEqual(feedback(1, 1), result)
        self.assertNotIn(SENTINEL, result)

    def test_sentinel_in_real_syntax_error_never_leaks(self):
        # Source line contains the sentinel; msg does not need to.
        result = helper("mod.py", f"{SENTINEL} = (\n")
        self.assertEqual(feedback(1, 23), result)
        self.assertNotIn(SENTINEL, result)

    def test_sentinel_in_injected_syntax_error_never_leaks(self):
        exc = SyntaxError(SENTINEL, ("<candidate>", 2, 7, SENTINEL))
        with patch("flicker_chat.tool_loop.compile", create=True, side_effect=exc):
            result = helper("mod.py", "x = 1\n")
        self.assertEqual(feedback(2, 7), result)
        self.assertNotIn(SENTINEL, result)

    def test_nonpositive_coordinates_fall_back_to_one(self):
        for details in (("<candidate>", 0, -3, "src"), ("<candidate>", None, None, "src")):
            with self.subTest(details=details):
                with patch("flicker_chat.tool_loop.compile", create=True,
                           side_effect=SyntaxError("boom", details)):
                    self.assertEqual(feedback(1, 1), helper("mod.py", "x = 1\n"))

    def test_recursion_memory_and_warning_propagate_from_helper(self):
        for exc_type in (RecursionError, MemoryError, SyntaxWarning):
            with self.subTest(exc=exc_type.__name__):
                with patch("flicker_chat.tool_loop.compile", create=True,
                           side_effect=exc_type("injected")):
                    with self.assertRaises(exc_type):
                        helper("mod.py", "x = 1\n")

    def test_helper_compile_args_exact_for_clean_py(self):
        text = "x = 2\n"
        with patch("flicker_chat.tool_loop.compile", create=True,
                   wraps=REAL_COMPILE) as mock_compile:
            result = helper("mod.py", text)
        self.assertIsNone(result)
        # Delphi Q1 exact pin: fixed '<candidate>' filename (never the
        # path or source-derived), mode 'exec', dont_inherit=True, once.
        mock_compile.assert_called_once_with(
            text, "<candidate>", "exec", dont_inherit=True)

    def test_helper_compile_args_use_full_text_for_retained_error(self):
        text = "def value():\n    return 2\ndef broken(:\n    pass\n"
        with patch("flicker_chat.tool_loop.compile", create=True,
                   wraps=REAL_COMPILE) as mock_compile:
            result = helper("mod.py", text)
        self.assertEqual(feedback(3, 12), result)
        mock_compile.assert_called_once_with(
            text, "<candidate>", "exec", dont_inherit=True)

    def test_helper_non_py_never_calls_compile(self):
        with patch("flicker_chat.tool_loop.compile", create=True,
                   wraps=REAL_COMPILE) as mock_compile:
            for path in ("mod.PY", "mod.pyi", "mod.pyw", "mod", "mod.txt", "sub/mod.PY"):
                with self.subTest(path=path):
                    self.assertIsNone(helper(path, "return 5\n"))
        mock_compile.assert_not_called()

    def test_helper_never_executes_compile_clean_payload(self):
        # Top level would write a marker, raise SystemExit, fail an import
        # and divide by zero if executed; it is compile-clean, so helper
        # validation alone must return None without any of that happening.
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "executed.txt"
            payload = (
                "import pathlib\n"
                f"pathlib.Path({str(marker)!r}).write_text('executed')\n"
                f"raise SystemExit({SENTINEL!r})\n"
                "import definitely_missing_module_compile_probe\n"
                "value = 1 / 0\n"
            )
            REAL_COMPILE(payload, "<candidate>", "exec", dont_inherit=True)
            result = helper("mod.py", payload)
            self.assertIsNone(result)
            self.assertFalse(marker.exists())
            self.assertNotIn(SENTINEL, repr(result))

    def test_helper_never_executes_compile_result(self):
        with patch("flicker_chat.tool_loop.compile", create=True,
                   return_value=object()) as mock_compile:
            result = helper("mod.py", "x = 2\n")
        self.assertIsNone(result)
        mock_compile.assert_called_once_with(
            "x = 2\n", "<candidate>", "exec", dont_inherit=True)


# ---------------------------------------------------------------------------
# Primary gate: tool_loop.plan()  (Q1/Q3/Q4/Q5/Q6/Q7/Q8)
# ---------------------------------------------------------------------------

class ToolLoopCompileTests(unittest.TestCase):
    def plan(self, snapshot, script, **kwargs):
        responder = ScriptedResponder(script)
        plan = tool_loop.plan(snapshot, GOAL, responder, **kwargs)
        return plan, responder

    def test_unindented_granite_invalid_then_corrected(self):
        snapshot = arithmetic_snapshot()
        plan, responder = self.plan(snapshot, [
            propose(ARITHMETIC, 2, 2, "return 2\n"),          # unindented: invalid
            propose(ARITHMETIC, 2, 2, "    return 2\n"),      # corrected
        ])
        self.assertEqual("def value():\n    return 2\n", plan.edit.replacement)
        self.assertEqual(2, responder.calls)
        self.assertTrue(responder.body_has(1, feedback(2, 1)))
        self.assertEqual("failed", plan.rounds[0]["results"][0]["status"])
        self.assertEqual("ok", plan.rounds[1]["results"][0]["status"])
        # Preview is the exact disposable diff; snapshot is untouched (Q8 e2e).
        preview = plan.edit.preview(snapshot)
        self.assertIn("-    return 0\n", preview)
        self.assertIn("+    return 2\n", preview)
        self.assertEqual(BASE_ARITHMETIC, snapshot.content(ARITHMETIC))

    def test_full_file_coordinates_and_retained_baseline_error(self):
        snapshot = ProjectSnapshot.create("fixture", {ARITHMETIC:
            "def value():\n    return 0\ndef broken(:\n    pass\n"})
        plan, responder = self.plan(snapshot, [
            propose(ARITHMETIC, 2, 2, "    return 2\n"),      # preserves line-3 error
            propose(ARITHMETIC, 2, 4, "    return 2\ndef broken():\n    pass\n"),
        ])
        # Coordinates refer to the FULL file (line 3), not the edited fragment.
        self.assertTrue(responder.body_has(1, feedback(3, 12)))
        self.assertEqual("def value():\n    return 2\ndef broken():\n    pass\n",
                         plan.edit.replacement)

    def test_syntax_table_through_plan_with_correction(self):
        cases = (
            ("return-outside-function", "return 5\n", 1, 1),
            ("break-outside-loop", "break\n", 1, 1),
            ("unclosed-bracket", "x = (\n", 1, 5),
            ("missing-colon", "def value()\n    return 2\n", 1, 12),
        )
        for label, invalid, line, column in cases:
            with self.subTest(label=label):
                snapshot = ProjectSnapshot.create("fixture", {"mod.py": "placeholder = 0\n"})
                plan, responder = self.plan(snapshot, [
                    propose("mod.py", 1, 1, invalid),
                    propose("mod.py", 1, 1, "x = 2\n"),
                ])
                self.assertEqual("x = 2\n", plan.edit.replacement)
                self.assertTrue(responder.body_has(1, feedback(line, column)))

    def test_compile_clean_but_failing_proposal_returned_without_syntax_retry(self):
        snapshot = arithmetic_snapshot()
        plan, responder = self.plan(snapshot, [
            propose(ARITHMETIC, 2, 2, "    return 1\n"),      # clean, test-failing
        ])
        self.assertEqual(1, responder.calls)
        self.assertEqual("ok", plan.rounds[0]["results"][0]["status"])
        self.assertFalse(responder.final_bodies_have("failed compile validation"))

    def test_renamed_symbol_compile_clean_returned_without_syntax_retry(self):
        snapshot = arithmetic_snapshot()
        plan, responder = self.plan(snapshot, [
            propose(ARITHMETIC, 1, 2, "def other():\n    return 2\n"),
        ])
        self.assertEqual(1, responder.calls)
        self.assertEqual("ok", plan.rounds[0]["results"][0]["status"])

    def test_clean_edit_passes_gate_despite_untouched_broken_file(self):
        snapshot = arithmetic_snapshot({"other.py": "def broken(:\n"})
        plan, responder = self.plan(snapshot, [
            propose(ARITHMETIC, 2, 2, "    return 2\n"),
        ])
        self.assertEqual(1, responder.calls)
        self.assertEqual("def broken(:\n", plan.edit.apply(snapshot).content("other.py"))

    def test_non_py_proposals_transparent_through_plan(self):
        for path in ("mod.PY", "mod.pyi", "mod.pyw", "mod", "mod.txt"):
            with self.subTest(path=path):
                snapshot = ProjectSnapshot.create("fixture", {path: "placeholder = 0\n"})
                plan, responder = self.plan(snapshot, [
                    propose(path, 1, 1, "return 5\n"),        # uncompilable if gated
                ])
                self.assertEqual(1, responder.calls)
                self.assertEqual("return 5\n", plan.edit.replacement)

    def test_identical_invalid_cap_exactly_three_no_double_count(self):
        snapshot = arithmetic_snapshot()
        invalid = propose(ARITHMETIC, 2, 2, "return 2\n")
        responder = ScriptedResponder([invalid, invalid, invalid])
        with self.assertRaises(ValueError) as caught:
            tool_loop.plan(snapshot, GOAL, responder)
        # Third rejection is the sanitized cap error -- not the generic
        # identical-failure error a double-count would produce first.
        self.assertEqual(feedback(2, 1), str(caught.exception))
        self.assertEqual(3, responder.calls)
        self.assertTrue(responder.body_has(1, feedback(2, 1)))
        self.assertTrue(responder.body_has(2, feedback(2, 1)))
        self.assertNotIn(SENTINEL, str(caught.exception))

    def test_varied_invalid_shared_cap_with_intervening_read(self):
        snapshot = arithmetic_snapshot()
        responder = ScriptedResponder([
            propose(ARITHMETIC, 2, 2, "return 2\n"),          # invalid A (2,1)
            read(),                                            # intervening tool call
            propose(ARITHMETIC, 1, 1, "def value()\n"),       # invalid B (1,12)
            propose(ARITHMETIC, 1, 2, "return 5\n"),          # invalid C (1,1) -> cap
        ])
        with self.assertRaises(ValueError) as caught:
            tool_loop.plan(snapshot, GOAL, responder)
        self.assertEqual(feedback(1, 1), str(caught.exception))
        self.assertEqual(4, responder.calls)
        self.assertTrue(responder.body_has(1, feedback(2, 1)))
        # Body after B (index 3) carries B's sanitized feedback.
        self.assertTrue(responder.body_has(3, feedback(1, 12)))

    def test_invalid_invalid_clean_succeeds(self):
        snapshot = arithmetic_snapshot()
        plan, responder = self.plan(snapshot, [
            propose(ARITHMETIC, 2, 2, "return 9\n"),
            propose(ARITHMETIC, 1, 1, "def value()\n"),
            propose(ARITHMETIC, 2, 2, "    return 2\n"),
        ])
        self.assertEqual(3, responder.calls)
        self.assertEqual("def value():\n    return 2\n", plan.edit.replacement)

    def test_syntax_counter_resets_per_plan_call(self):
        snapshot = arithmetic_snapshot()
        invalid = propose(ARITHMETIC, 2, 2, "return 2\n")
        clean = propose(ARITHMETIC, 2, 2, "    return 2\n")
        first = ScriptedResponder([invalid, invalid, invalid])
        with self.assertRaises(ValueError):
            tool_loop.plan(snapshot, GOAL, first)
        # A persisted counter would trip on the first invalid here.
        plan, second = self.plan(snapshot, [invalid, invalid, clean])
        self.assertEqual(3, second.calls)
        self.assertEqual("def value():\n    return 2\n", plan.edit.replacement)

    def test_sentinel_absent_from_feedback_bodies_and_records(self):
        snapshot = arithmetic_snapshot()
        fake = fake_compile_marker(
            "return 9",
            lambda: SyntaxError(SENTINEL, ("<candidate>", 2, 7, SENTINEL)))
        responder = ScriptedResponder([
            propose(ARITHMETIC, 2, 2, "    return 9\n"),
            propose(ARITHMETIC, 2, 2, "    return 2\n"),
        ])
        with patch("flicker_chat.tool_loop.compile", create=True, side_effect=fake):
            plan = tool_loop.plan(snapshot, GOAL, responder)
        self.assertTrue(responder.body_has(1, feedback(2, 7)))
        for body in responder.bodies[1:]:
            self.assertNotIn(SENTINEL, json.dumps(body, ensure_ascii=False))
        self.assertNotIn(SENTINEL, repr(plan.rounds))  # records stay hash-only

    def test_sentinel_absent_from_cap_error(self):
        snapshot = arithmetic_snapshot()
        fake = fake_compile_marker(
            "return 9", lambda: SyntaxError(SENTINEL, ("<candidate>", 2, 7, SENTINEL)))
        bad = propose(ARITHMETIC, 2, 2, "    return 9\n")
        responder = ScriptedResponder([bad, bad, bad])
        with patch("flicker_chat.tool_loop.compile", create=True, side_effect=fake):
            with self.assertRaises(ValueError) as caught:
                tool_loop.plan(snapshot, GOAL, responder)
        self.assertEqual(feedback(2, 7), str(caught.exception))
        self.assertNotIn(SENTINEL, str(caught.exception))
        self.assertEqual(3, responder.calls)

    def test_value_error_counts_toward_syntax_cap(self):
        # Injected compile() ValueError (the null-byte class) -> (1,1), capped.
        snapshot = arithmetic_snapshot()
        fake = fake_compile_marker(
            "return 9", lambda: ValueError(f"source code string cannot contain null bytes {SENTINEL}"))
        bad = propose(ARITHMETIC, 2, 2, "    return 9\n")
        responder = ScriptedResponder([bad, bad, bad])
        with patch("flicker_chat.tool_loop.compile", create=True, side_effect=fake):
            with self.assertRaises(ValueError) as caught:
                tool_loop.plan(snapshot, GOAL, responder)
        self.assertEqual(feedback(1, 1), str(caught.exception))
        self.assertNotIn(SENTINEL, str(caught.exception))
        self.assertEqual(3, responder.calls)

    def test_recursion_error_uses_existing_generic_tool_path(self):
        snapshot = arithmetic_snapshot()
        fake = fake_compile_marker("return 9", lambda: RecursionError(SENTINEL))
        responder = ScriptedResponder([
            propose(ARITHMETIC, 2, 2, "    return 9\n"),
            propose(ARITHMETIC, 2, 2, "    return 2\n"),
        ])
        with patch("flicker_chat.tool_loop.compile", create=True, side_effect=fake):
            plan = tool_loop.plan(snapshot, GOAL, responder)
        self.assertEqual("failed", plan.rounds[0]["results"][0]["status"])
        self.assertTrue(responder.body_has(1, "Check the path, range and current snapshot."))
        self.assertFalse(responder.body_has(1, "failed compile validation"))
        self.assertNotIn(SENTINEL, json.dumps(responder.bodies[1], ensure_ascii=False))

    def test_memory_error_propagates_from_plan_without_proposal(self):
        snapshot = arithmetic_snapshot()
        fake = fake_compile_marker("return 9", lambda: MemoryError("injected"))
        responder = ScriptedResponder([propose(ARITHMETIC, 2, 2, "    return 9\n")])
        with patch("flicker_chat.tool_loop.compile", create=True, side_effect=fake):
            with self.assertRaises(MemoryError):
                tool_loop.plan(snapshot, GOAL, responder)
        self.assertEqual(1, responder.calls)

    def test_warning_not_promoted_is_clean_and_filters_unchanged(self):
        snapshot = arithmetic_snapshot()
        before = list(warnings.filters)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plan, responder = self.plan(snapshot, [
                propose(ARITHMETIC, 2, 2, '    return "a" is "a"\n'),
            ])
        self.assertEqual(1, responder.calls)
        self.assertEqual("ok", plan.rounds[0]["results"][0]["status"])
        self.assertEqual(before, list(warnings.filters))

    def test_warning_promoted_is_not_clean_and_filters_unchanged(self):
        # Python 3.13 compile() surfaces a promoted SyntaxWarning as a
        # SyntaxError; either propagation or a sanitized bounded rejection
        # satisfies "not clean" -- acceptance as a clean ok proposal (the
        # baseline) satisfies neither branch.
        snapshot = arithmetic_snapshot()
        before = list(warnings.filters)
        responder = ScriptedResponder([
            propose(ARITHMETIC, 2, 2, '    return "a" is "a"\n'),
            propose(ARITHMETIC, 2, 2, "    return 2\n"),
        ])
        outcome = None
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            try:
                outcome = tool_loop.plan(snapshot, GOAL, responder)
            except (SyntaxWarning, SyntaxError):
                outcome = "propagated"
        self.assertEqual(before, list(warnings.filters))
        if outcome == "propagated":
            pass  # promoted warning propagated; candidate never accepted
        else:
            self.assertIsNotNone(outcome)
            self.assertEqual(2, responder.calls)
            self.assertTrue(responder.body_has(1, feedback(2, 12)))
            self.assertEqual("failed", outcome.rounds[0]["results"][0]["status"])

    def test_injected_syntax_warning_propagates_from_plan(self):
        snapshot = arithmetic_snapshot()
        fake = fake_compile_marker("return 9", lambda: SyntaxWarning("promoted warning"))
        responder = ScriptedResponder([propose(ARITHMETIC, 2, 2, "    return 9\n")])
        with patch("flicker_chat.tool_loop.compile", create=True, side_effect=fake):
            with self.assertRaises(SyntaxWarning):
                tool_loop.plan(snapshot, GOAL, responder)

    def test_compile_clean_top_level_raise_proposal_never_executed(self):
        # Compile-clean but execution-fatal candidate: the primary gate
        # must compile the materialized full text exactly once (Q1 args)
        # and accept it without executing a single top-level statement.
        snapshot = arithmetic_snapshot()
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "executed.txt"
            payload = (
                "import pathlib\n"
                f"pathlib.Path({str(marker)!r}).write_text('executed')\n"
                f"raise RuntimeError({SENTINEL!r})\n"
            )
            REAL_COMPILE(payload, "<candidate>", "exec", dont_inherit=True)
            compile_calls = []

            def counting_compile(source, filename="<candidate>", mode="exec",
                                 dont_inherit=False, **kw):
                compile_calls.append((source, filename, mode, dont_inherit, kw))
                return REAL_COMPILE(source, filename, mode, dont_inherit=dont_inherit)

            responder = ScriptedResponder([propose(ARITHMETIC, 1, 2, payload)])
            with patch("flicker_chat.tool_loop.compile", create=True,
                       side_effect=counting_compile):
                plan = tool_loop.plan(snapshot, GOAL, responder)
            self.assertEqual(payload, plan.edit.replacement)
            self.assertEqual(1, responder.calls)
            self.assertEqual("ok", plan.rounds[0]["results"][0]["status"])
            self.assertEqual([(payload, "<candidate>", "exec", True, {})],
                             compile_calls)
            self.assertFalse(marker.exists())


# ---------------------------------------------------------------------------
# Secondary guard + composition: development.repair()  (Q2/Q3/Q4/Q7/Q8)
# ---------------------------------------------------------------------------

class RepairCompileTests(unittest.TestCase):
    def setUp(self):
        class Samples(dict):
            def __contains__(self, key):
                return True

            def get(self, key, default=None):
                return 64 * 1024**2

        self.enterContext(patch("flicker_chat.resource_watchdog._samples",
                                return_value=Samples()))
        self.monitor = self.enterContext(ResourceWatchdog(
            group_limit_bytes=2 * 1024**3, aggregate_limit_bytes=4 * 1024**3))
        self.snapshot = arithmetic_snapshot()
        self.approvals = []
        self.planner_calls = 0

    def approve(self, argv, digest, snapshot):
        self.approvals.append(digest)
        return True

    def direct_planner(self, make_replacement):
        def planner(snapshot, goal):
            self.planner_calls += 1
            path, start, end, replacement = make_replacement(snapshot, self.planner_calls)
            edit = EditPlan.replace_lines(snapshot, path, start, end, replacement)
            return tool_loop.Plan(edit, (), snapshot.digest)
        return planner

    def repair(self, snapshot, planner, **kwargs):
        return development.repair(snapshot, GOAL, planner=planner, approve=self.approve,
                                  monitor=self.monitor, **kwargs)

    def assert_terminal_compile_guard(self, result, base):
        # Q2 shape: existing RepairResult, prior receipts preserved exactly,
        # last valid current retained, no extra approval/launch.
        self.assertEqual(["status", "snapshot", "attempts", "receipts"],
                         [f.name for f in fields(result)])
        self.assertEqual("error", result.status)
        self.assertEqual(0, result.attempts)
        self.assertEqual(["failed"], [r.status for r in result.receipts])
        self.assertEqual("development_checks_failed", result.receipts[0].reason)
        self.assertEqual(base, result.snapshot)
        self.assertEqual([base.digest], self.approvals)
        self.assertEqual(1, sum(1 for r in result.receipts if r.process is not None))

    def test_direct_plan_invalid_bypass_stopped_at_secondary_guard(self):
        planner = self.direct_planner(
            lambda snap, n: (ARITHMETIC, 2, 2, f"return 2 # {SENTINEL}\n"))
        result = self.repair(self.snapshot, planner)
        self.assert_terminal_compile_guard(result, self.snapshot)
        self.assertEqual(1, self.planner_calls)
        self.assertNotIn(SENTINEL, repr(result))

    def test_direct_plan_compile_only_scope_candidate_stopped(self):
        planner = self.direct_planner(lambda snap, n: (ARITHMETIC, 1, 2, "return 5\n"))
        result = self.repair(self.snapshot, planner)
        self.assert_terminal_compile_guard(result, self.snapshot)

    def test_direct_plan_retained_baseline_error_materialized_full_text_stopped(self):
        # Direct planner bypasses tool_loop.plan(); the secondary guard in
        # repair() must compile the materialized candidate file, not only
        # the planner's standalone-clean fragment. Fragment-only validation
        # would wrongly pass here: the fragment alone is compile-clean (it
        # fixes helper()'s return value), but the materialized candidate
        # retains the baseline line-3 syntax error in other.py, so the full
        # text is invalid and Q2 requires the terminal shape, no launch.
        other_before = "def helper():\n    return 0\ndef broken(:\n    pass\n"
        fragment = f"def helper():\n    return 1  # {SENTINEL}\n"
        materialized = (f"def helper():\n    return 1  # {SENTINEL}\n"
                        "def broken(:\n    pass\n")
        # Sanity, independent of the implementation under test: the fragment
        # alone compiles clean; the materialized full file does not (3, 12).
        REAL_COMPILE(fragment, "<candidate>", "exec", dont_inherit=True)
        with self.assertRaises(SyntaxError) as caught:
            REAL_COMPILE(materialized, "<candidate>", "exec", dont_inherit=True)
        self.assertEqual((3, 12), (caught.exception.lineno, caught.exception.offset))
        snapshot = arithmetic_snapshot({"other.py": other_before})
        # Q7: materialized edited-file text equals the proposed replacement.
        expected_edit = EditPlan.replace_lines(snapshot, "other.py", 1, 2, fragment)
        self.assertEqual(materialized, expected_edit.replacement)
        self.assertEqual(materialized,
                         expected_edit.apply(snapshot).content("other.py"))
        compile_calls = []

        def counting_compile(source, filename="<candidate>", mode="exec",
                             dont_inherit=False, **kw):
            compile_calls.append((source, filename, mode, dont_inherit, kw))
            return REAL_COMPILE(source, filename, mode, dont_inherit=dont_inherit)

        planner = self.direct_planner(lambda snap, n: ("other.py", 1, 2, fragment))
        with patch("flicker_chat.tool_loop.compile", create=True,
                   side_effect=counting_compile):
            result = self.repair(snapshot, planner)
        self.assert_terminal_compile_guard(result, snapshot)
        # Q2 explicit: only the initial failed launch happened -- one
        # approval, one process receipt, no candidate launch or apply.
        self.assertEqual(0, result.attempts)
        self.assertEqual(["failed"], [r.status for r in result.receipts])
        self.assertEqual("development_checks_failed", result.receipts[0].reason)
        self.assertEqual(snapshot, result.snapshot)
        self.assertEqual([snapshot.digest], self.approvals)
        self.assertEqual(1, self.planner_calls)
        # Exactly one gated compile, of the materialized full text with the
        # Q1 args; the standalone-clean fragment alone was never compiled.
        self.assertEqual([(materialized, "<candidate>", "exec", True, {})],
                         compile_calls)
        self.assertNotIn(fragment, [call[0] for call in compile_calls])
        self.assertNotIn(SENTINEL, repr(result))

    def test_secondary_recursion_error_terminal_without_launch(self):
        planner = self.direct_planner(lambda snap, n: (ARITHMETIC, 2, 2, "    return 2\n"))
        with patch("flicker_chat.tool_loop.compile", create=True,
                   side_effect=RecursionError("injected")):
            result = self.repair(self.snapshot, planner)
        self.assert_terminal_compile_guard(result, self.snapshot)

    def test_secondary_memory_error_propagates_without_launch(self):
        planner = self.direct_planner(lambda snap, n: (ARITHMETIC, 2, 2, "    return 2\n"))
        with patch("flicker_chat.tool_loop.compile", create=True,
                   side_effect=MemoryError("injected")):
            with self.assertRaises(MemoryError):
                self.repair(self.snapshot, planner)
        self.assertEqual([self.snapshot.digest], self.approvals)
        self.assertEqual(1, self.planner_calls)

    def test_secondary_null_byte_direct_plan_terminal_shape(self):
        # Direct EditPlan construction bypasses replace_lines' text checks;
        # whether apply fails first or the compile guard does, the Q2
        # terminal shape and no-launch accounting must hold.
        planner_calls = []

        def planner(snapshot, goal):
            planner_calls.append(1)
            edit = EditPlan(snapshot.project_id, snapshot.digest, ARITHMETIC,
                            snapshot.content(ARITHMETIC),
                            "def value():\n    return 2\x00\n")
            return tool_loop.Plan(edit, (), snapshot.digest)

        result = self.repair(self.snapshot, planner)
        self.assert_terminal_compile_guard(result, self.snapshot)
        self.assertEqual(1, len(planner_calls))

    def test_test_edit_ban_precedes_compile_gate(self):
        compile_calls = []

        def counting_compile(source, filename="<candidate>", mode="exec",
                             dont_inherit=False, **kw):
            compile_calls.append(source)
            return REAL_COMPILE(source, filename, mode, dont_inherit=dont_inherit)

        planner = self.direct_planner(lambda snap, n: (TEST_FILE, 5, 5, "def broken(:\n"))
        with patch("flicker_chat.tool_loop.compile", create=True,
                   side_effect=counting_compile):
            result = self.repair(self.snapshot, planner)
        self.assert_terminal_compile_guard(result, self.snapshot)
        self.assertEqual([], compile_calls)  # test-edit rejection came first

    def test_compile_clean_duplicate_still_stalled(self):
        def make(snapshot, n):
            current = snapshot.content(ARITHMETIC)
            replacement = "    return 1\n" if "return 0" in current else "    return 0\n"
            return (ARITHMETIC, 2, 2, replacement)

        result = self.repair(self.snapshot, self.direct_planner(make))
        self.assertEqual("stalled", result.status)
        self.assertEqual(1, result.attempts)
        self.assertEqual(["failed", "failed"], [r.status for r in result.receipts])
        self.assertEqual("def value():\n    return 1\n", result.snapshot.content(ARITHMETIC))

    def test_valid_but_failing_candidate_follows_normal_repair_path(self):
        def make(snapshot, n):
            return (ARITHMETIC, 2, 2, "    return 1\n" if n == 1 else "    return 2\n")

        result = self.repair(self.snapshot, self.direct_planner(make))
        self.assertEqual("passed", result.status)
        self.assertEqual(2, result.attempts)
        self.assertEqual(["failed", "failed", "passed"],
                         [r.status for r in result.receipts])

    def test_broken_test_file_discovery_error_stays_terminal(self):
        snapshot = ProjectSnapshot.create("fixture", {
            ARITHMETIC: "def value():\n    return 2\n", TEST_FILE: "def broken(:\n"})

        def planner(snap, goal):
            self.planner_calls += 1
            self.fail("planner must not run after a discovery error")

        result = self.repair(snapshot, planner)
        self.assertEqual("error", result.status)
        self.assertEqual(0, result.attempts)
        self.assertEqual([("error", "discovery_failed")],
                         [(r.status, r.reason) for r in result.receipts])
        self.assertEqual(0, self.planner_calls)
        self.assertEqual(snapshot, result.snapshot)

    def test_renamed_symbol_import_error_stays_terminal_no_syntax_retry(self):
        planner = self.direct_planner(
            lambda snap, n: (ARITHMETIC, 1, 2, "def other():\n    return 2\n"))
        result = self.repair(self.snapshot, planner)
        self.assertEqual("error", result.status)
        self.assertEqual(1, result.attempts)
        self.assertEqual(["failed", "error"], [r.status for r in result.receipts])
        self.assertEqual("discovery_failed", result.receipts[-1].reason)
        self.assertEqual(1, self.planner_calls)
        self.assertEqual("def other():\n    return 2\n", result.snapshot.content(ARITHMETIC))

    def test_clean_edit_passes_despite_untouched_broken_other_file(self):
        snapshot = arithmetic_snapshot({"other.py": "def broken(:\n"})
        planner = self.direct_planner(lambda snap, n: (ARITHMETIC, 2, 2, "    return 2\n"))
        result = self.repair(snapshot, planner)
        self.assertEqual("passed", result.status)
        self.assertEqual(1, result.attempts)
        self.assertEqual(["failed", "passed"], [r.status for r in result.receipts])
        self.assertEqual("def broken(:\n", result.snapshot.content("other.py"))

    def test_non_py_invalid_candidate_transparent_at_secondary_guard(self):
        snapshot = arithmetic_snapshot({"notes.PY": "placeholder = 0\n"})

        def make(snap, n):
            if "return 0" in snap.content(ARITHMETIC) and n == 1:
                return ("notes.PY", 1, 1, "return 5\n")   # uncompilable, not gated
            return (ARITHMETIC, 2, 2, "    return 2\n")

        result = self.repair(snapshot, self.direct_planner(make))
        self.assertEqual("passed", result.status)
        self.assertEqual(2, result.attempts)
        self.assertEqual(["failed", "failed", "passed"],
                         [r.status for r in result.receipts])
        self.assertEqual("return 5\n", result.snapshot.content("notes.PY"))

    def test_cancel_before_approval_never_plans_or_launches(self):
        with patch("flicker_chat.development.sandbox._run") as launch:
            result = self.repair(self.snapshot, self.direct_planner(
                lambda snap, n: (ARITHMETIC, 2, 2, "    return 2\n")),
                cancel=lambda: True)
        launch.assert_not_called()
        self.assertEqual("cancelled", result.status)
        self.assertEqual(0, result.attempts)
        self.assertEqual([("cancelled", "cancelled_before_approval")],
                         [(r.status, r.reason) for r in result.receipts])
        self.assertEqual([], self.approvals)
        self.assertEqual(0, self.planner_calls)

    def test_cancel_after_first_failure_never_plans(self):
        state = {"cancelled": False}

        def on_result(result):
            if result.status == "failed":
                state["cancelled"] = True

        result = self.repair(self.snapshot, self.direct_planner(
            lambda snap, n: (ARITHMETIC, 2, 2, "    return 2\n")),
            cancel=lambda: state["cancelled"], on_result=on_result)
        self.assertEqual("cancelled", result.status)
        self.assertEqual(0, result.attempts)
        self.assertEqual(["failed"], [r.status for r in result.receipts])
        self.assertEqual(0, self.planner_calls)
        self.assertEqual([self.snapshot.digest], self.approvals)

    def test_e2e_invalid_invalid_clean_through_tool_loop_into_repair(self):
        # Q8 offline e2e: failed test -> invalid proposal -> bounded
        # sanitized feedback -> second invalid -> compile-clean proposal
        # -> passing test. Syntax retries consume ZERO repair attempts.
        responder = ScriptedResponder([
            propose(ARITHMETIC, 2, 2, "return 2\n"),
            propose(ARITHMETIC, 1, 1, "def value()\n"),
            propose(ARITHMETIC, 2, 2, "    return 2\n"),
        ])
        captured = {}

        def planner(snapshot, goal):
            self.planner_calls += 1
            captured["before"] = snapshot.content(ARITHMETIC)
            plan = tool_loop.plan(snapshot, goal, responder)
            captured["plan"] = plan
            captured["after_plan"] = snapshot.content(ARITHMETIC)
            return plan

        result = self.repair(self.snapshot, planner)
        self.assertEqual("passed", result.status)
        self.assertEqual(1, result.attempts)  # +1 test loop, not +2 syntax retries
        self.assertEqual(["failed", "passed"], [r.status for r in result.receipts])
        self.assertEqual(1, self.planner_calls)
        self.assertEqual(3, responder.calls)
        self.assertTrue(responder.body_has(1, feedback(2, 1)))
        self.assertTrue(responder.body_has(2, feedback(1, 12)))
        # Disposable source byte-identical in preview; snapshot immutable.
        expected = EditPlan.replace_lines(self.snapshot, ARITHMETIC, 2, 2, "    return 2\n")
        self.assertEqual(expected.preview(self.snapshot),
                         captured["plan"].edit.preview(self.snapshot))
        self.assertEqual(BASE_ARITHMETIC, captured["before"])
        self.assertEqual(BASE_ARITHMETIC, captured["after_plan"])
        self.assertEqual(BASE_ARITHMETIC, self.snapshot.content(ARITHMETIC))
        self.assertEqual("def value():\n    return 2\n", result.snapshot.content(ARITHMETIC))

    def test_syntax_cap_exhaustion_through_repair_launches_no_candidate(self):
        bad = propose(ARITHMETIC, 2, 2, "return 2\n")
        responder = ScriptedResponder([bad, bad, bad])
        captured = {}

        def planner(snapshot, goal):
            self.planner_calls += 1
            try:
                return tool_loop.plan(snapshot, goal, responder)
            except ValueError as exc:
                captured["cap_error"] = str(exc)
                raise

        result = self.repair(self.snapshot, planner)
        self.assertEqual(feedback(2, 1), captured.get("cap_error"))
        self.assertNotIn(SENTINEL, captured.get("cap_error", ""))
        self.assert_terminal_compile_guard(result, self.snapshot)
        self.assertEqual(3, responder.calls)


if __name__ == "__main__":
    unittest.main()
