"""Local triggers use fake wall time and temporary SQLite stores."""
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from flicker_chat import memory, runs, scheduler


def ms(value):
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = memory.connect(Path(temp.name) / "test.sqlite3")
        self.addCleanup(self.db.close)
        runs.install(self.db)
        scheduler.install(self.db)
        self.start = ms("2026-01-01T08:00:00Z")
        self.fire = ms("2026-01-01T09:00:00Z")
        self.profiles = {"p": "v1"}

    def schedule(self):
        scheduler.create_schedule(self.db, "s", "p", "v1", zone="UTC", hour=9, minute=0,
                                  now_ms=self.start, expires_ms=self.fire + 86400000 * 3)

    def test_paused_until_activated_and_only_waits(self):
        self.schedule()
        self.assertEqual(scheduler.tick(self.db, now_ms=self.fire, profiles=self.profiles), [])
        scheduler.activate(self.db, "s", revision="v1", now_ms=self.start)
        found = scheduler.tick(self.db, now_ms=self.fire, profiles=self.profiles)
        self.assertEqual(len(found), 1)
        self.assertEqual(runs.get(self.db, found[0])["state"], "waiting")
        self.assertTrue(scheduler.validate_trigger(self.db, found[0], now_ms=self.fire, profiles=self.profiles))
        with self.assertRaises(scheduler.SchedulerDenied):
            scheduler.validate_trigger(self.db, found[0], now_ms=self.fire, profiles={"p": "v2"})
        self.assertIsNone(runs.claim_next(self.db, "trigger_approval", admit=lambda _: True,
                                          clock=lambda: self.fire))
        self.assertEqual(scheduler.tick(self.db, now_ms=self.fire, profiles=self.profiles), [])

    def test_missed_fire_skipped_and_revision_pauses(self):
        self.schedule()
        scheduler.activate(self.db, "s", revision="v1", now_ms=self.start)
        self.assertEqual(scheduler.tick(self.db, now_ms=self.fire + 60001, profiles=self.profiles), [])
        tomorrow = self.fire + 86400000
        self.assertEqual(scheduler.tick(self.db, now_ms=tomorrow, profiles={"p": "v2"}), [])
        self.assertEqual(self.db.execute("SELECT state FROM agent_schedules").fetchone()[0], "paused")
        with self.assertRaises(scheduler.SchedulerDenied):
            scheduler.activate(self.db, "s", revision="v2", now_ms=tomorrow)

    def test_expiry(self):
        self.schedule()
        scheduler.activate(self.db, "s", revision="v1", now_ms=self.start)
        scheduler.tick(self.db, now_ms=self.fire + 3 * 86400000, profiles=self.profiles)
        self.assertEqual(self.db.execute("SELECT state FROM agent_schedules").fetchone()[0], "expired")

    def test_dst_gap_skipped_and_fold_fires_once(self):
        self.assertEqual(scheduler.next_daily(ms("2026-03-08T05:00:00Z"), "America/New_York", 2, 30),
                         ms("2026-03-09T06:30:00Z"))
        first = scheduler.next_daily(ms("2026-11-01T04:00:00Z"), "America/New_York", 1, 30)
        self.assertEqual(first, ms("2026-11-01T05:30:00Z"))
        self.assertEqual(scheduler.next_daily(first, "America/New_York", 1, 30),
                         ms("2026-11-02T06:30:00Z"))

    def test_inbox_auth_dedup_revision_and_revocation(self):
        token = scheduler.create_inbox(self.db, "in", "p", "v1", now_ms=self.start,
                                       expires_ms=self.fire)
        def receive(token=token, payload={"n": 1}, profiles=None, now=self.start):
            return scheduler.receive(self.db, "in", token, "event-1", payload, now_ms=now,
                                     profiles=self.profiles if profiles is None else profiles)
        with self.assertRaises(scheduler.SchedulerDenied):
            receive(token="0" * 64)
        with self.assertRaises(scheduler.SchedulerDenied):
            receive(profiles={"p": "v2"})
        with self.assertRaises(scheduler.SchedulerDenied):
            receive(now=self.fire)
        run = receive()
        self.assertEqual(runs.get(self.db, run)["state"], "waiting")
        self.assertEqual(receive(), run)
        with self.assertRaises(scheduler.SchedulerDenied):
            receive(payload={"n": 2})
        scheduler.revoke_inbox(self.db, "in")
        with self.assertRaises(scheduler.SchedulerDenied):
            receive()
        with self.assertRaises(scheduler.SchedulerDenied):
            scheduler.validate_trigger(self.db, run, now_ms=self.start, profiles=self.profiles)
        stored = self.db.execute("SELECT token_hash FROM agent_inboxes").fetchone()[0]
        self.assertNotEqual(stored, token)

    def test_invalid_zone_and_time(self):
        for zone, hour, minute in (("No/SuchZone", 1, 2), ("UTC", 24, 0), ("UTC", 1, -1)):
            with self.subTest(zone=zone, hour=hour, minute=minute), self.assertRaises(scheduler.SchedulerDenied):
                scheduler.next_daily(self.start, zone, hour, minute)


if __name__ == "__main__":
    unittest.main()
