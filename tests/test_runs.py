"""Durable run lifecycle with fake time and temporary SQLite stores."""
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from flicker_chat import memory, runs


class RunsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "runs.sqlite3"
        self.db = memory.connect(self.path)
        self.addCleanup(self.db.close)
        runs.install(self.db)
        self.now = 1000

    def clock(self):
        return self.now

    def submit(self, key="one", **kw):
        return runs.submit(self.db, "fake", key, clock=self.clock, **kw)

    def claim(self, **kw):
        return runs.claim_next(self.db, "fake", admit=lambda row: True, clock=self.clock, **kw)

    def test_dedup_and_transition_events(self):
        run = self.submit()
        self.assertEqual(run, self.submit())
        with self.assertRaises(runs.Conflict):
            self.submit(max_steps=2)
        job = self.claim()
        self.assertEqual(job["id"], run)
        done = runs.finish(self.db, job, {"checks": ["fake"]}, verified=True, clock=self.clock)
        self.assertEqual(done["state"], "succeeded")
        events = runs.events(self.db, run)
        self.assertEqual([e["state"] for e in events],
                         ["queued", "admitted", "running", "reviewing", "succeeded"])
        self.assertEqual(runs.artifact(self.db, run, events[-2]["seq"]), {"checks": ["fake"]})
        with self.assertRaises(runs.Conflict):
            runs.finish(self.db, job, {}, verified=True, clock=self.clock)

    def test_wait_wake_is_single_use_and_bound_to_proposal(self):
        run = self.submit()
        job = self.claim()
        waiting = runs.pause(self.db, job, {"action": "read"}, clock=self.clock)
        self.assertIsNone(self.claim())
        with self.assertRaises(runs.Conflict):
            runs.wake(self.db, run, waiting["pending"], "wrong", "wake", clock=self.clock)
        queued = runs.wake(self.db, run, waiting["pending"], waiting["expected"], "wake", clock=self.clock)
        self.assertEqual(queued["state"], "queued")
        with self.assertRaises(runs.Conflict):
            runs.wake(self.db, run, waiting["pending"], waiting["expected"], "wake", clock=self.clock)
        with self.assertRaises(runs.Conflict):
            runs.finish(self.db, job, {}, verified=True, clock=self.clock)

    def test_cancel_fences_late_finish(self):
        run = self.submit()
        job = self.claim()
        self.assertEqual(runs.cancel(self.db, run, clock=self.clock)["state"], "cancelled")
        with self.assertRaises(runs.Conflict):
            runs.finish(self.db, job, {}, verified=True, clock=self.clock)
        with self.assertRaises(runs.Conflict):
            runs.heartbeat(self.db, job, clock=self.clock)

    def test_restart_and_expiry_never_replay_running(self):
        run = self.submit()
        job = self.claim(lease_ms=10)
        self.now += 11
        self.assertEqual(runs.sweep(self.db, clock=self.clock), 1)
        self.assertEqual(runs.get(self.db, run)["state"], "uncertain")
        self.assertIsNone(self.claim())
        with self.assertRaises(runs.Conflict):
            runs.heartbeat(self.db, job, clock=self.clock)

    def test_restart_expires_approval_but_preserves_event_wait(self):
        first = self.submit("first")
        waiting = runs.pause(self.db, self.claim(), {}, reason="approval", clock=self.clock)
        second = self.submit("second")
        runs.pause(self.db, self.claim(), {}, reason="event", clock=self.clock)
        self.assertEqual(runs.sweep(self.db, restart=True, clock=self.clock), 1)
        self.assertEqual(runs.get(self.db, first)["state"], "cancelled")
        self.assertEqual(runs.get(self.db, second)["state"], "waiting")
        with self.assertRaises(runs.Conflict):
            runs.wake(self.db, first, waiting["pending"], waiting["expected"], "x", clock=self.clock)

    def test_wait_digest_cannot_be_substituted(self):
        run = self.submit()
        row = runs.pause(self.db, self.claim(), {"action": "a"}, clock=self.clock)
        self.db.execute("UPDATE runs SET expected=? WHERE id=?", ("b" * 64, run))
        self.db.commit()
        with self.assertRaises(runs.Conflict):
            runs.wake(self.db, run, row["pending"], "b" * 64, "event", clock=self.clock)
        self.assertEqual("waiting", runs.get(self.db, run)["state"])

    def test_artifact_tamper_fails_closed(self):
        run = self.submit()
        waiting = runs.pause(self.db, self.claim(), {"safe": True}, clock=self.clock)
        self.db.execute("UPDATE run_artifacts SET content=? WHERE run_id=?", (b"{}", run))
        self.db.commit()
        with self.assertRaises(runs.Conflict):
            runs.wake(self.db, run, waiting["pending"], waiting["expected"], "wake", clock=self.clock)
        self.assertEqual(runs.get(self.db, run)["state"], "waiting")

    def test_admission_and_limits(self):
        run = self.submit(timeout_ms=10)
        self.assertIsNone(runs.claim_next(self.db, "fake", admit=lambda row: False, clock=self.clock))
        self.assertEqual(runs.get(self.db, run)["state"], "blocked")
        run = self.submit("two", timeout_ms=10)
        self.now += 10
        self.assertIsNone(self.claim())
        self.assertEqual(runs.get(self.db, run)["state"], "failed")

    def test_claim_is_exclusive(self):
        self.submit()
        barrier = threading.Barrier(2)

        def compete(_):
            with closing(memory.connect(self.path)) as db:
                barrier.wait(timeout=5)
                return runs.claim_next(db, "fake", admit=lambda row: True, clock=self.clock)

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(compete, range(2)))
        self.assertEqual(sum(r is not None for r in results), 1)

    def test_replay_reads_all_pages_and_refuses_gaps_or_projection_drift(self):
        run = self.submit(max_steps=60)
        for i in range(51):
            row = runs.pause(self.db, self.claim(), {"step": i}, reason="event", clock=self.clock)
            runs.wake(self.db, run, row["pending"], row["expected"], str(i), clock=self.clock)
        result = runs.replay(self.db, run, "fake")
        self.assertEqual(205, len(result["events"]))
        self.assertEqual({"step": 50}, result["artifacts"][-1])
        self.assertNotIn("claim", result)
        self.assertNotIn("pending", result)
        self.assertEqual("queued", result["state"])
        with self.db:
            self.db.execute("UPDATE runs SET state='succeeded'")
        with self.assertRaises(runs.Conflict):
            runs.replay(self.db, run, "fake")
        with self.db:
            self.db.execute("UPDATE runs SET state='queued'")
            self.db.execute("DELETE FROM run_events WHERE seq=5")
        with self.assertRaises(runs.Conflict):
            runs.replay(self.db, run, "fake")

    def test_invalid_artifact_rolls_back_transition(self):
        run = self.submit()
        job = self.claim()
        with self.assertRaises(ValueError):
            runs.pause(self.db, job, "x" * 65536, clock=self.clock)
        self.assertEqual(runs.get(self.db, run)["state"], "running")
        self.assertEqual(runs.get(self.db, run)["generation"], job["generation"])
        self.assertEqual(len(runs.events(self.db, run)), 3)

    def test_step_limit_survives_wake(self):
        run = self.submit(max_steps=1)
        waiting = runs.pause(self.db, self.claim(), {"wait": True}, reason="event", clock=self.clock)
        runs.wake(self.db, run, waiting["pending"], waiting["expected"], "event-1", clock=self.clock)
        self.assertIsNone(self.claim())
        self.assertEqual(runs.get(self.db, run)["state"], "failed")

    def test_restart_fences_unexpired_running_claim(self):
        run = self.submit()
        job = self.claim()
        self.assertEqual(runs.sweep(self.db, restart=True, clock=self.clock), 1)
        self.assertEqual(runs.get(self.db, run)["state"], "uncertain")
        with self.assertRaises(runs.Conflict):
            runs.finish(self.db, job, {}, verified=True, clock=self.clock)


if __name__ == "__main__":
    unittest.main()
