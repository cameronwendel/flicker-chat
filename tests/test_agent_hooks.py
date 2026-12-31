import json
import unittest
from unittest.mock import patch

from flicker_chat import tool_loop
from flicker_chat.hooks import HookConfig, HookRule
from flicker_chat.projects import ProjectSnapshot
from flicker_chat.tool_protocol import ToolCall, ToolResult
from flicker_chat.worker import fixture_provider, project


class HookTests(unittest.TestCase):
    def config(self, *rules):
        return HookConfig("owner_v1", rules)

    def test_order_and_fail_closed_context(self):
        hooks = self.config(HookRule("later", "pre_tool", priority=3, deny=True),
                            HookRule("first", "pre_tool", priority=1, deny=True))
        call = ToolCall("c1", "project.read", '{"path":"a"}')
        self.assertEqual(hooks.evaluate("pre_tool", call=call).rule_id, "first")
        self.assertFalse(hooks.evaluate("post_tool", call=call,
                                        result=ToolResult("other", "ok", "")).allowed)
        self.assertFalse(hooks.evaluate("pre_tool").allowed)
        with self.assertRaises(ValueError):
            self.config(HookRule("same", "pre_tool", deny=True), HookRule("same", "failure", deny=True))
        with self.assertRaises(ValueError):
            HookRule("execute", "pre_tool", required_status="ok")
        with self.assertRaises(ValueError):
            HookRule("shell", "pre_tool", tool="sh -c", deny=True)

    def test_pre_tool_blocks_before_handler_and_post_preserves_receipt(self):
        hooks = self.config(HookRule("no_search", "pre_tool", tool="project.search", deny=True),
                            HookRule("post_read", "post_tool", tool="project.read", deny=True))
        with patch.object(ProjectSnapshot, "search", side_effect=AssertionError("blocked search ran")):
            plan = tool_loop.plan(project(), "Fix add", fixture_provider(), hooks=hooks)
        self.assertEqual(plan.rounds[0]["hooks"][0][0], "pre_tool")
        self.assertEqual(plan.rounds[1]["hooks"][0][0], "post_tool")
        self.assertEqual(plan.rounds[1]["tool_receipts"][0]["status"], "ok")
        self.assertEqual(plan.rounds[1]["results"][0]["status"], "denied")

    def test_pre_finish_requires_evidence_and_failure_can_stop(self):
        hooks = self.config(HookRule("needs_symbols", "pre_finish", required_tool="project.symbols"),
                            HookRule("stop_denial", "failure", required_status="ok"))
        with self.assertRaisesRegex(ValueError, "Failure hook"):
            tool_loop.plan(project(), "Fix add", fixture_provider(), hooks=hooks)

    def test_finish_denial_does_not_return_proposal(self):
        hooks = self.config(HookRule("needs_symbols", "pre_finish", required_tool="project.symbols"))
        def respond(body):
            desc = next(d.description for d in tool_loop.TOOLS if d.name == "project.propose")
            native = next(t["function"]["name"] for t in body["tools"]
                          if t["function"]["description"] == desc)
            return {"choices": [{"message": {"tool_calls": [{
                "id": "c" + str(len(body["messages"])), "type": "function",
                "function": {"name": native, "arguments": json.dumps({
                    "path": "arithmetic.py", "start": 2, "end": 2,
                    "replacement": "    return left + right\n"})}}]}}]}
        with self.assertRaisesRegex(ValueError, "Repeated finish"):
            tool_loop.plan(project(), "Fix add", respond, hooks=hooks)

    def test_no_untrusted_config_and_default_compatible(self):
        with self.assertRaisesRegex(ValueError, "trusted hook"):
            tool_loop.plan(project(), "Fix add", fixture_provider(), hooks={"rules": []})
        plain = tool_loop.plan(project(), "Fix add", fixture_provider())
        hooked = tool_loop.plan(project(), "Fix add", fixture_provider(), hooks=self.config())
        self.assertEqual(plain.edit, hooked.edit)


if __name__ == "__main__":
    unittest.main()
