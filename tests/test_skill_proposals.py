import hashlib
import json
import unittest
import threading
from types import SimpleNamespace
from unittest.mock import patch

from flicker_chat import chat_projects, memory, providers, skill_proposals
from flicker_chat.budget import Budget
from flicker_chat.projects import ProjectSnapshot
from flicker_chat.settings import Connection, Sessions


def selected(text="Make the source concise."):
    return {"origin": "library/concise/SKILL.md", "content": text,
            "sha256": hashlib.sha256(text.encode()).hexdigest()}


class SkillProposalTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = ProjectSnapshot.create("p", {"a.txt": "old\n", "b.txt": "untouched"})
        self.config = Connection("local", "test-model", 1234, Budget())
        self.response = {"model": "test-model", "choices": [{"finish_reason": "stop",
                         "message": {"role": "assistant", "content": "new\n"}}]}

    def test_selected_file_and_one_request_without_history_or_tools(self):
        checks = []
        with patch("flicker_chat.skill_proposals.providers._request", return_value=self.response) as request:
            result = skill_proposals.propose(self.snapshot, "a.txt", "shorten", selected(),
                                             self.config, lambda: checks.append(1))
        self.assertEqual(request.call_count, 1)
        body = request.call_args.args[4]
        self.assertNotIn("tools", body)
        self.assertEqual(len(body["messages"]), 2)
        self.assertNotIn("untouched", str(body))
        self.assertEqual(result["content"], "new\n")
        self.assertEqual(result["tests_run"], 0)
        self.assertGreaterEqual(len(checks), 2)

    def test_uses_active_server_transport_and_loopback(self):
        policy = providers.transport_policy()
        with providers.use_transport_policy(policy), patch(
                "flicker_chat.providers.http.client.HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(self.response).encode()
            result = skill_proposals.propose(self.snapshot, "a.txt", "shorten", selected(),
                                             self.config, lambda: None)
        self.assertEqual(result['content'], 'new\n')
        connection.assert_called_once_with('127.0.0.1', 1234, timeout=90)
        connection.return_value.request.assert_called_once()

    def test_origin_hash_and_path_validation(self):
        item = selected()
        item["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            skill_proposals.skill(**{"origin": item["origin"], "content": item["content"], "claimed_hash": item["sha256"]})
        with self.assertRaises(ValueError):
            skill_proposals.skill("../x/SKILL.md", item["content"], item["sha256"])
        with self.assertRaises(ValueError):
            skill_proposals.skill("x/run.py", item["content"], item["sha256"])

    def test_hosted_and_truncated_or_tool_response_rejected(self):
        with patch("flicker_chat.skill_proposals.providers._request") as request:
            with self.assertRaises(ValueError):
                skill_proposals.propose(self.snapshot, "a.txt", "edit", selected(),
                                        Connection("offline"), lambda: None)
            request.assert_not_called()
        for choice in ({"finish_reason": "length", "message": {"role": "assistant", "content": "partial"}},
                       {"finish_reason": "stop", "message": {"role": "assistant", "content": "x", "tool_calls": [1]}}):
            with self.subTest(choice=choice), patch("flicker_chat.skill_proposals.providers._request", return_value={"choices": [choice]}):
                with self.assertRaises(ValueError):
                    skill_proposals.propose(self.snapshot, "a.txt", "edit", selected(), self.config, lambda: None)

    def test_stage_binds_project_thread_revision_and_single_working_file(self):
        db = memory.connect(":memory:")
        self.addCleanup(db.close)
        with db:
            memory.install(db)
            project = chat_projects.create(db, {"name": "test", "memory": "private", "files": [
                {"area": "working", "path": "a.txt", "text": "old\n"},
                {"area": "working", "path": "b.txt", "text": "other"}]})
            thread = memory.create(db)
            chat_projects.bind(db, thread, project)
        session = "a" * 32
        server = SimpleNamespace(writer=threading.Lock(), sessions=Sessions(self.config),
                                 project_previews=SimpleNamespace(stage=lambda db, **kw: kw))
        request = dict(project=project, thread=thread, session=session, revision=self.config.revision,
                       project_revision=1, path="a.txt", task="edit", skill=selected(), catalog="a" * 64)
        with patch("flicker_chat.skill_proposals.providers._request", return_value=self.response):
            result = skill_proposals.stage(server, db, request)
        self.assertEqual(result["changes"], {"a.txt": "new\n"})
        self.assertEqual(result["kind"], "skill")
        self.assertEqual(result["thread"], thread)
        self.assertEqual(result["model_revision"], self.config.revision)
        self.assertEqual(chat_projects.read_file(db, project, {"area":"working", "path":"a.txt"})["text"], "old\n")
        request["thread"] = "other"
        with patch("flicker_chat.skill_proposals.providers._request") as send:
            with self.assertRaises(ValueError):
                skill_proposals.stage(server, db, request)
            send.assert_not_called()

    def test_freshness_failure_after_request_discards_result(self):
        calls = []
        def check():
            calls.append(1)
            if len(calls) > 1:
                raise RuntimeError("changed")
        with patch("flicker_chat.skill_proposals.providers._request", return_value=self.response):
            with self.assertRaises(RuntimeError):
                skill_proposals.propose(self.snapshot, "a.txt", "edit", selected(), self.config, check)

if __name__ == "__main__":
    unittest.main()
