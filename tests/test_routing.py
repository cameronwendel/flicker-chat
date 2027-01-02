"""Synthetic multi-key dispatch. No accounts, credentials or network required."""
import json
import threading
import unittest
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

from flicker_chat import __main__ as app, chat_imports, chat_trace, memory, providers, routing
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions
from tests.test_chat_imports import fixture
from tests.test_quota_metadata import Response


def choices(mode="round_robin"):
    return dict(mode=mode, authorized=True, routes=[
        dict(provider=name, model="fixture-" + name, api_key="synthetic-" + name,
             context=8192, target=512, max_output=128, token_limit=5000)
        for name in ("openai", "openrouter")])


def reply(total=75, headers=None, text="Synthetic reply"):
    usage = {} if total is None else dict(prompt_tokens=total-10, completion_tokens=10, total_tokens=total)
    return Response(200, headers, dict(choices=[dict(message=dict(content=text))], usage=usage))


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.db = self.enterContext(closing(memory.connect(":memory:")))
        memory.install(self.db)
        self.db.commit()
        self.handler = object.__new__(app.Handler)
        self.server = self.handler.server = SimpleNamespace(writer=threading.Lock(),
            sessions=Sessions(Connection()), embedding=EmbeddingConnection(), readers={}, cross_chat=True)
        self.session = "b"*32
        self.key = None
        self.https = self.enterContext(patch("http.client.HTTPSConnection"))
        self.enterContext(patch("socket.socket", side_effect=AssertionError("no network")))
        self.response = self.https.return_value.getresponse
        self.response.return_value = reply()

    def call(self, action, **data):
        self.handler.path = "/api/" + action
        config = self.server.sessions.get(self.session)
        fields = dict(session=self.session, revision=config.revision,
                      embedding_revision=self.server.embedding.revision, thread=self.key)
        if action == "send":
            fields.update(text="Synthetic question", route_index=config.pool.view()["next_index"] if config.pool else None)
        result = self.handler.dispatch(self.db, {**fields, **data})
        if action == "send":
            self.key = result["current"]
        return result

    def test_preview_send_rechecks_headroom_before_dispatch(self):
        self.call("routing", **choices("adaptive"))
        pool = self.server.sessions.get(self.session).pool
        names = (*routing.SHAPES, "general")
        prefs = [dict(strengths={name: 0 for name in names}, outcomes={name: 0 for name in names}) for _ in pool.routes]
        prefs[1]["strengths"]["code"] = 2
        preview = self.call("routing-preview", text="debug code", adaptive_preferences=prefs)
        self.assertEqual(1, preview["routing"]["next_index"])
        pool.routes[1].usage.used = 101
        with self.assertRaisesRegex(ValueError, "destination changed"):
            self.call("send", text="debug code", route_index=1, adaptive_preferences=prefs, adaptive_shapes=preview["shapes"])
        self.assertFalse(self.https.called)

    def test_turn_rotation_rebuilds_context_uses_correct_key_and_records_actual_destination(self):
        params = choices()
        params["routes"][1].update(max_output=256, target=768)
        self.call("routing", **params)
        self.assertEqual("openai", self.call("state")["connection"]["provider"])
        for i in range(3):
            route = params["routes"][i % 2]
            sent = self.call("send", text=f"Question {i}")
            self.assertEqual(route["provider"], sent["turns"][-1]["provider"])
            self.assertEqual(route["model"], sent["turns"][-1]["model"])
            self.assertEqual(route["target"], sent["trace"]["budget"])
            self.assertEqual(route["max_output"], sent["trace"]["max_output"])
            self.assertEqual(i % 2, sent["trace"]["routing"]["index"])
            self.assertEqual(1 - i % 2, sent["routing"]["next_index"])
            _, _, body, headers = self.https.return_value.request.call_args.args
            self.assertEqual("Bearer " + route["api_key"], headers["Authorization"])
            self.assertEqual(route["model"], json.loads(body)["model"])
            self.assertIn(b"Question 0", body)
            self.assertNotIn("synthetic-", json.dumps(sent))
        self.assertEqual([150, 75], [r["used_tokens"] for r in sent["routing"]["routes"]])
        self.assertEqual(["api.openai.com", "openrouter.ai", "api.openai.com"],
                         [c.args[0] for c in self.https.call_args_list])
        self.assertEqual(3, len(chat_trace.recent(self.db)))
        self.assertNotIn(b"synthetic-", self.db.serialize())
        self.assertNotIn("synthetic-", repr(self.server.sessions.get(self.session)))

    def test_adaptive_uses_relative_headroom_and_provider_windows(self):
        params = choices("adaptive")
        params["routes"][1]["token_limit"] = 10000
        self.call("routing", **params)
        self.response.side_effect = [reply(500), reply(600), reply(100, {
            "x-ratelimit-remaining-requests":"1", "x-ratelimit-limit-requests":"100"})]
        self.assertEqual(1, self.call("send")["routing"]["next_index"])
        # 600/10000 exhausted less than 500/5000 despite more tokens used.
        self.assertEqual(1, self.call("send")["routing"]["next_index"])
        self.assertEqual(0, self.call("send")["routing"]["next_index"])

    def test_successful_dispatch_records_route_latency_only_for_the_claimed_model(self):
        self.call("routing", **choices("adaptive"))
        with patch("flicker_chat.send.time.monotonic_ns", side_effect=[1_000_000, 8_000_000]):
            routes = self.call("send")["routing"]["routes"]
        self.assertEqual([1, 0], [r["latency_samples"] for r in routes])
        self.assertEqual([7, None], [r["latency_mean_ms"] for r in routes])

    def test_headroom_explanation_windows_and_expiry(self):
        with patch("flicker_chat.routing.time.monotonic", return_value=100) as clock:
            pool = routing.configure(choices("adaptive")).pool
            usage = pool.routes[0].usage
            usage.used = 2500
            usage.windows = {"tokens": routing.Window(50, 100, 110),
                             "requests": routing.Window(1, 4, 105)}
            view = pool.view()
            route = view["routes"][0]
            self.assertEqual({"numerator": 1, "denominator": 4}, route["score"])
            self.assertEqual(["requests"], route["limiting"])
            self.assertEqual((10, 5), (route["expires_tokens_seconds"], route["expires_requests_seconds"]))
            self.assertEqual(1, view["next_index"])
            self.assertIn("Highest", view["next_reason"])
            clock.return_value = 105
            route = pool.view()["routes"][0]
            self.assertEqual({"numerator": 1, "denominator": 2}, route["score"])
            self.assertEqual(["session", "tokens"], route["limiting"])
            self.assertIsNone(route["expires_requests_seconds"])

    def test_latency_tiebreak_needs_three_successes_for_every_tied_route(self):
        params = choices("adaptive")
        params["latency_tiebreak"] = True
        pool = routing.configure(params).pool
        pool.timings[:] = [[3, 300], [2, 20]]
        self.assertEqual(0, pool.view()["next_index"])
        self.assertIn("until every tied route", pool.view()["next_reason"])
        pool.timings[1] = [3, 30]
        self.assertEqual(1, pool.view()["next_index"])
        self.assertIn("lowest observed", pool.view()["next_reason"])
        pool.routes[1].usage.used = 1
        self.assertEqual(0, pool.view()["next_index"])
        pool.routes[1].usage.used = 0
        pool.timings[1] = [3, 300]
        self.assertEqual(0, pool.view()["next_index"])
        self.assertIn("cursor order", pool.view()["next_reason"])
        pool.claim(0, "revision")
        pool.settle(dict(dispatched=True, http_status=429, route_latency_ns=10))
        self.assertEqual(3, pool.timings[0][0])
        selected = pool.select(dict(mode="manual", index=1, effort="")).pool
        self.assertTrue(selected.latency_tiebreak)
        self.assertIs(selected.timings, pool.timings)
        selected.claim(1, "revision")
        selected.settle(dict(dispatched=True, response_received=True, total_tokens=5, route_latency_ns=100))
        self.assertEqual([4, 400], selected.timings[1])
        self.assertEqual("Manually selected route.", selected.view()["next_reason"])

    def test_latency_is_opt_in_and_validated(self):
        params = choices("adaptive")
        pool = routing.configure(params).pool
        pool.timings[:] = [[3, 300], [3, 30]]
        self.assertEqual(0, pool.view()["next_index"])
        self.assertFalse(pool.view()["latency_tiebreak"])
        with self.assertRaises(ValueError):
            routing.configure({**params, "latency_tiebreak": 1})

    def test_latency_setting_survives_mode_changes_but_new_pool_resets_it(self):
        params = choices("adaptive")
        params["latency_tiebreak"] = True
        self.call("routing", **params)
        first = self.server.sessions.get(self.session).pool
        first.timings[:] = [[3, 300], [3, 30]]
        self.assertEqual(1, self.call("state")["routing"]["next_index"])
        self.call("chat-selection", mode="round_robin", effort="")
        self.assertEqual(0, self.call("state")["routing"]["next_index"])
        self.call("chat-selection", mode="manual", index=0, effort="")
        self.assertEqual(0, self.call("state")["routing"]["next_index"])
        self.call("chat-selection", mode="adaptive", effort="")
        self.assertEqual(1, self.call("state")["routing"]["next_index"])
        self.call("routing-disable")
        self.call("routing", **choices("adaptive"))
        state = self.call("state")["routing"]
        self.assertFalse(state["latency_tiebreak"])
        self.assertEqual([0, 0], [route["latency_samples"] for route in state["routes"]])
        self.assertEqual(0, state["next_index"])

    def test_rate_limited_or_rejected_key_no_replay(self):
        with patch("flicker_chat.routing.time.monotonic", return_value=100) as clock:
            self.call("routing", **choices())
            self.response.side_effect = [Response(429, {"retry-after":"9", "x-ratelimit-remaining-requests":"0"}), Response(402), reply()]
            for code in (429, 402):
                with self.assertRaisesRegex(RuntimeError, str(code)):
                    self.call("send")
            state = self.call("state")
            self.assertEqual(2, self.https.return_value.request.call_count)
            self.assertIsNone(state["current"])
            self.assertIsNone(state["routing"]["next_index"])
            self.assertEqual(["cooldown","blocked"], [r["status"] for r in state["routing"]["routes"]])
            with self.assertRaisesRegex(ValueError, "No route"):
                self.call("send")
            clock.return_value = 110
            self.assertEqual("openai", self.call("send")["turns"][0]["provider"])

    def test_unknown_usage_hold_and_insufficient_provider_tokens(self):
        params = choices()
        params["routes"][0]["token_limit"] = 640
        self.call("routing", **params)
        self.response.side_effect = [reply(None), reply(44, {"x-ratelimit-remaining-tokens":"639"})]
        self.call("send")
        pool = self.call("send")["routing"]
        a, b = pool["routes"]
        self.assertEqual((0, 640, "budget"), (a["used_tokens"], a["held_tokens"], a["status"]))
        self.assertEqual("cooldown", b["status"])
        self.assertIsNone(pool["next_index"])

    def test_timeout_retains_estimated_hold_even_if_diagnostics_are_off(self):
        self.call("privacy-update", request_preview=False, retention_days=0, policy_revision="initial")
        self.call("routing", **choices())
        self.response.side_effect = TimeoutError
        with self.assertRaises(RuntimeError):
            self.call("send")
        pool = self.call("state")["routing"]
        self.assertEqual((1,640), (pool["next_index"],pool["routes"][0]["held_tokens"]))
        self.assertEqual([],chat_trace.recent(self.db))

    def test_session_isolation_stale_destination_and_disable(self):
        old = self.call("state")["connection"]["revision"]
        self.call("routing", **choices())
        with self.assertRaisesRegex(ValueError, "settings changed"):
            self.call("send", revision=old)
        with self.assertRaisesRegex(ValueError, "destination changed"):
            self.call("send", route_index=1)
        self.https.assert_not_called()
        self.assertIsNone(self.call("state", session="f"*32)["routing"])
        with self.assertRaisesRegex(ValueError, "Disable"):
            self.call("routing", **choices())
        with self.assertRaisesRegex(ValueError, "Disable"):
            self.call("settings", provider="offline")
        self.call("routing-disable")
        self.assertIsNone(self.call("state")["routing"])
        self.assertEqual("offline", self.call("state")["connection"]["provider"])

    def test_cross_key_secret_never_reaches_context_or_persistence(self):
        params = choices()
        other = params["routes"][1]["api_key"]
        self.call("routing", **params)
        with self.assertRaisesRegex(ValueError, "credential"):
            self.call("send", text=other)
        self.https.assert_not_called()
        self.response.return_value = reply(93,text=other)
        with self.assertRaisesRegex(ValueError, "credential"):
            self.call("send")
        self.assertEqual(93, self.call("state")["routing"]["routes"][0]["used_tokens"])
        self.assertNotIn(other.encode(), self.db.serialize())
        self.assertEqual("response_not_committed", chat_trace.recent(self.db)[0]["status"])

    def test_preexisting_key_in_history_and_local_only_rejected(self):
        with self.db:
            self.key = memory.create(self.db)
            memory.append(self.db, self.key, "synthetic-openrouter", "", {"seq":1}, "offline")
        self.call("routing", **choices())
        with self.assertRaisesRegex(ValueError,"credential"):
            self.call("send")
        self.assertEqual(0, self.call("state")["routing"]["next_index"])
        with self.db:
            chat_imports.save(self.db,chat_imports.prepare(fixture(),"sample"),[0])
            imported = chat_imports.search(self.db)["chats"][0]["id"]
            self.key = chat_imports.continue_local(self.db, imported, "a")
            chat_imports.delete(self.db,dict(id=imported))
        with self.assertRaisesRegex(ValueError,"local-only"):
            self.call("send")
        self.https.assert_not_called()

    def test_in_flight_cannot_race_or_commit_after_disable(self):
        self.call("routing", **choices())
        def during():
            self.assertFalse(self.server.writer.locked())
            self.assertFalse(self.db.in_transaction)
            with self.assertRaisesRegex(ValueError,"in progress"):
                self.call("send",route_index=0)
            self.call("routing-disable")
            return reply()
        self.response.side_effect=during
        with self.assertRaisesRegex(ValueError, "settings changed"):
            self.call("send")
        self.assertIsNone(self.call("state")["current"])
        self.assertEqual(1,self.https.return_value.request.call_count)

    def test_bad_configuration_rejected_without_replacing_session(self):
        for invalid in (dict(authorized=1), dict(mode="guess"), dict(routes=[])):
            with self.assertRaises(ValueError):
                self.call("routing", **{**choices(), **invalid})
        for invalid in (dict(provider="local"), dict(api_key="synthetic-openai"), dict(auth_method="oauth"),
                        dict(model="synthetic-openai"), dict(token_limit=True), dict(token_limit=639)):
            params = choices()
            params["routes"][1].update(invalid)
            with self.assertRaises(ValueError):
                self.call("routing", **params)
        with providers.use_transport_policy(providers.transport_policy(offline_only=True)), self.assertRaises(RuntimeError):
            self.call("routing", **choices())
        self.server.owner = object()
        with self.assertRaisesRegex(ValueError, "agent"):
            self.call("routing", **choices())
        self.assertIsNone(self.call("state")["routing"])
        self.https.assert_not_called()

    def test_manual_pin_membership_effort_and_automatic_resume(self):
        self.call("routing", **choices("adaptive"))
        old = self.call("state")["connection"]["revision"]
        self.call("routing-members", enabled=[True, False])
        with self.assertRaisesRegex(ValueError, "settings changed"):
            self.call("chat-selection", revision=old, mode="manual", index=1, effort="")
        self.call("chat-selection", mode="manual", index=1, effort="high")
        for _ in range(2):
            sent = self.call("send")
            self.assertEqual(1, sent["routing"]["next_index"])
            self.assertEqual("openrouter", sent["turns"][-1]["provider"])
            self.assertEqual("high", sent["trace"]["reasoning_effort"])
            self.assertEqual({"mode": "manual", "index": 1}, sent["trace"]["routing"])
            body = json.loads(self.https.return_value.request.call_args.args[2])
            self.assertEqual({"effort": "high"}, body["reasoning"])
        self.call("chat-selection", mode="adaptive", effort="medium")
        for _ in range(3):
            sent = self.call("send")
            self.assertEqual(0, sent["routing"]["next_index"])
            self.assertEqual("medium", json.loads(self.https.return_value.request.call_args.args[2])["reasoning_effort"])
        self.call("routing-members", enabled=[True, True])
        state = self.call("state")
        self.assertEqual("", state["effort"])
        self.assertEqual(1, state["routing"]["next_index"])
        self.assertEqual([225, 150], [r["used_tokens"] for r in state["routing"]["routes"]])
        self.call("chat-selection", mode="round_robin", effort="")
        self.assertEqual(0, self.call("send")["routing"]["next_index"])
        self.assertNotIn("reasoning", json.loads(self.https.return_value.request.call_args.args[2]))

    def test_manual_never_falls_back(self):
        self.call("routing", **choices())
        self.call("chat-selection", mode="manual", index=0, effort="low")
        self.response.return_value = Response(429, {"retry-after":"120"})
        with self.assertRaisesRegex(RuntimeError, "429"):
            self.call("send")
        self.assertIsNone(self.call("state")["routing"]["next_index"])
        with self.assertRaisesRegex(ValueError, "No route"):
            self.call("send", route_index=1)
        self.assertEqual(1, self.https.return_value.request.call_count)
        self.call("chat-selection", mode="adaptive", effort="")
        self.assertEqual(1, self.call("state")["routing"]["next_index"])

    def test_shared_key_models_cannot_multiply_budgets_or_bypass_rate_limits(self):
        params = choices()
        first, second = params["routes"]
        second.update(provider="openai", api_key=first["api_key"])
        for change in (dict(token_limit=9000), dict(model=first["model"]), dict(enabled=0)):
            with self.assertRaises(ValueError):
                self.call("routing", **{**params, "routes":[first, {**second, **change}]})
        with patch("flicker_chat.routing.time.monotonic", return_value=100) as clock:
            self.call("routing", **params)
            self.response.side_effect = [reply(4000, {"x-ratelimit-remaining-requests":"0",
                                                       "x-ratelimit-reset-requests":"9s"}), reply(500)]
            state = self.call("send")["routing"]
            self.assertIsNone(state["next_index"])
            self.assertEqual([0, 0], [r["key_index"] for r in state["routes"]])
            self.assertEqual([4000, 4000], [r["used_tokens"] for r in state["routes"]])
            clock.return_value = 110
            sent = self.call("send")
            self.assertEqual(second["model"], sent["turns"][-1]["model"])
            self.assertEqual(["budget", "budget"], [r["status"] for r in sent["routing"]["routes"]])
            self.assertNotIn(first["api_key"], json.dumps(sent))

    def test_mixed_pool_only_allows_shared_effort_with_explicit_subset(self):
        params = choices()
        params["routes"][1].update(provider="anthropic", enabled=False)
        self.call("routing", **params)
        self.assertIn("high", self.call("state")["effort_choices"])
        self.call("routing-members", enabled=[True, True])
        state = self.call("state")
        self.assertFalse(state["effort_choices"])
        for invalid in (dict(mode="manual", index=1, effort="high"), dict(mode="adaptive", effort="low"),
                        dict(mode="manual", index=True, effort=""), dict(mode="single", effort=""),
                        dict(mode="adaptive", index=0, effort=""), dict(mode="manual", index=0, effort="unknown")):
            with self.assertRaises(ValueError):
                self.call("chat-selection", **invalid)
        for invalid in ([], [True], [False, False], [1, True]):
            with self.assertRaises(ValueError):
                self.call("routing-members", enabled=invalid)
        self.assertEqual(state["connection"], self.call("state")["connection"])
        self.https.assert_not_called()

    def test_single_effort_preserves_credentials_and_sampling(self):
        with self.assertRaises(ValueError):
            self.call("chat-selection", mode="single", effort="high")
        applied = self.call("settings", provider="groq", port=1234, model="test", context=8192,
                            max_output=512, target=512, api_key="synthetic-key", controls={"top_p": 0.8})
        self.assertIn("high", applied["effort_choices"])
        self.call("chat-selection", mode="single", effort="high")
        state = self.call("send")
        self.assertEqual("high", state["effort"])
        _, _, body, headers = self.https.return_value.request.call_args.args
        self.assertEqual("Bearer synthetic-key", headers["Authorization"])
        self.assertEqual("high", json.loads(body)["reasoning_effort"])
        self.call("chat-selection", mode="single", effort="")
        self.call("send")
        body = json.loads(self.https.return_value.request.call_args.args[2])
        self.assertEqual(0.8, body["top_p"])
        self.assertNotIn("reasoning_effort", body)

    def test_no_selection_changes_during_routed_request(self):
        self.call("routing", **choices())
        def during():
            with self.assertRaisesRegex(ValueError, "finish"):
                self.call("routing-members", enabled=[True, False])
            with self.assertRaisesRegex(ValueError, "finish"):
                self.call("chat-selection", mode="manual", index=0, effort="high")
            return reply()
        self.response.side_effect = during
        self.assertEqual(1, self.call("send")["routing"]["next_index"])
