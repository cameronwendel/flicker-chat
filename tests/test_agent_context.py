"""Offline contracts for future context packing and native tool adapters."""

import json
import unittest

from flicker_chat import context_state as ctx, provider_tools as native, tool_protocol as p


class AgentContextTests(unittest.TestCase):
    def setUp(self):
        self.tool = p.ToolDefinition("fs.read", "Read a file", json.dumps({
            "type": "object", "properties": {"path": {"type": "string"}},
            "required": ["path"], "additionalProperties": False}))
        self.source = ctx.Source("file:one", "file", "a" * 64, "v1")
        self.call = p.ToolCall("call_1", "fs.read", '{"path":"a.py"}')
        self.result = p.ToolResult("call_1", "ok", "hello")

    def test_compaction_preserves_essential_and_source_receipt(self):
        entries = (ctx.Entry("old", "x" * 4000, (self.source,), calls=(self.call,), results=(self.result,)),
                   ctx.Entry("goal", "repair", essential=True))
        packed = ctx.pack("system", (self.tool,), entries, (ctx.Scratch("plan", "check"),),
                          "current", 1600, validate=lambda s: True)
        self.assertEqual(("old",), packed.compacted)
        self.assertFalse(packed.entries[0].calls)
        self.assertIn("sha256:", packed.entries[0].text)
        self.assertEqual((self.source,), packed.entries[0].sources)
        self.assertEqual("repair", packed.entries[1].text)

    def test_stale_sources_and_scratch_fail_closed(self):
        entries = (ctx.Entry("old", "sensitive obsolete content", (self.source,)),)
        packed = ctx.pack("system", (), entries, (ctx.Scratch("x", "stale", self.source),),
                          "current", 4000)
        self.assertNotIn("sensitive", packed.entries[0].text)
        self.assertEqual((), packed.scratch)
        with self.assertRaisesRegex(ValueError, "essential"):
            ctx.pack("system", (), (ctx.Entry("old", "text", (self.source,), True),), (), "", 4000)

    def test_child_inherits_only_selected_evidence_and_tools(self):
        parent = ctx.pack("system", (self.tool,), (ctx.Entry("a", "one"), ctx.Entry("b", "two")),
                          (ctx.Scratch("secret", "parent only"),), "question", 4000)
        child = ctx.child(parent, ["a"], tools=(), prefix="child system", current="task", input_limit=4000)
        self.assertEqual(["a"], [e.entry_id for e in child.entries])
        self.assertEqual((), child.tools)
        self.assertEqual((), child.scratch)
        with self.assertRaises(ValueError):
            ctx.child(parent, ["missing"], tools=(), prefix="child", current="", input_limit=4000)
        other = p.ToolDefinition("fs.other", "Other", self.tool.input_schema_json)
        with self.assertRaises(ValueError):
            ctx.child(parent, [], tools=(other,), prefix="child", current="", input_limit=4000)

    def test_serialized_measure_and_essential_overflow(self):
        with self.assertRaisesRegex(ValueError, "Essential"):
            ctx.pack("system", (), (), (), "x" * 100, 50)
        with self.assertRaisesRegex(ValueError, "Essential"):
            ctx.pack("system", (), (ctx.Entry("x", "keep", essential=True),), (), "", 10,
                     measure=lambda value: 11)

    def test_native_shapes_and_validation(self):
        for provider in ("openai", "anthropic"):
            with self.subTest(provider=provider):
                tools, messages = native.encode(provider, (self.tool,),
                    (("reading", (self.call,), (self.result,)),), supports_tools=True)
                if provider == "openai":
                    name = tools[0]["function"]["name"]
                    response = {"choices": [{"message": {"content": "reading", "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {
                            "name": name, "arguments": '{"path":"a.py"}'}}]}}]}
                    self.assertEqual("tool", messages[1]["role"])
                else:
                    name = tools[0]["name"]
                    response = {"content": [{"type": "text", "text": "reading"},
                        {"type": "tool_use", "id": "call_1", "name": name, "input": {"path": "a.py"}}]}
                    self.assertEqual("tool_result", messages[1]["content"][0]["type"])
                text, calls = native.parse(provider, response, (self.tool,), supports_tools=True)
                self.assertEqual("reading", text)
                self.assertEqual((self.call,), calls)
                with self.assertRaises(p.ToolSupportError):
                    native.encode(provider, (self.tool,))
                with self.assertRaises(p.ToolProtocolError):
                    native.encode(provider, (self.tool,), (("reading", (self.call,), ()),), supports_tools=True)

    def test_bad_native_proposal_rejected(self):
        tools, _ = native.encode("openai", (self.tool,), supports_tools=True)
        response = {"choices": [{"message": {"tool_calls": [{"id": "call_1", "type": "function",
                    "function": {"name": tools[0]["function"]["name"], "arguments": '{"path":1}'}}]}}]}
        with self.assertRaises(p.ToolProtocolError):
            native.parse("openai", response, (self.tool,), supports_tools=True)
