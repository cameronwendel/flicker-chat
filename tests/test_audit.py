import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from flicker_chat import audit


_BOUNDARIES = (
    "intent.written", "intent.synced", "intent.replaced", "intent.directory_synced", "sqlite.written",
    "sqlite.committed", "anchor.written", "anchor.synced", "anchor.replaced", "anchor.directory_synced",
    "intent.unlinked", "intent.unlink_synced",
)


class Interrupted(RuntimeError):
    pass


def stop_at(target):
    def checkpoint(name):
        if name == target:
            raise Interrupted(name)
    return checkpoint


def event(number, disposition="deny", *, stage="admission", reason="scope_denied"):
    return audit.AuditEvent(number, f"{number:032x}", "fs.read", stage, disposition, reason)


def digest(data):
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(canonical).hexdigest()


def association(archive_id="a" * 32, epoch=1, schema_version=2, digest_value="b" * 64):
    return audit.ArchiveAssociation(archive_id, epoch, schema_version, digest_value)


class _AssociationSource:
    def __init__(self, claim):
        self._claim = claim
        self.calls = 0

    def association(self):
        self.calls += 1
        return self._claim


class _RaisingAssociationSource:
    def association(self):
        raise RuntimeError("synthetic storage failure")


class _SubAssociation(audit.ArchiveAssociation):
    pass


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.serial = 0

    def store(self, *, journal="delete"):
        self.serial += 1
        path = self.directory / f"audit-{self.serial}.sqlite3"
        path.touch(mode=0o600, exist_ok=False)
        if journal == "wal":
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("PRAGMA journal_mode=WAL").fetchone(), ("wal",))
        result = audit.AuditLog(path)
        result.bootstrap()
        return result

    def test_append_and_prune_recover_at_every_write_rename_and_sync_boundary(self):
        for journal in ("delete", "wal"):
            for operation in ("append", "prune"):
                for index, boundary in enumerate(_BOUNDARIES):
                    with self.subTest(journal=journal, operation=operation, boundary=boundary):
                        original = self.store(journal=journal)
                        for number in (1, 2, 3):
                            original.record(event(number))
                        before = original.recover()
                        faulted = audit.AuditLog(original.path, checkpoint=stop_at(boundary))
                        with self.assertRaises(Interrupted):
                            if operation == "append":
                                faulted.record(event(4))
                            else:
                                faulted.prune(2)

                        after = original.recover()
                        if index < _BOUNDARIES.index("sqlite.committed"):
                            self.assertEqual(after, before)
                        elif operation == "append":
                            self.assertEqual((after.count, after.first_id), (4, 1))
                            self.assertNotEqual(after.head_hash, before.head_hash)
                        else:
                            self.assertEqual((after.count, after.first_id), (1, 3))
                            self.assertEqual(after.head_hash, before.head_hash)
                            self.assertNotEqual(after.predecessor_hash, before.predecessor_hash)
                        self.assertFalse(original.intent.exists())
                        self.assertEqual(original.recover(), after)

    def test_real_process_exit_leaves_commit_and_intent_recoverable(self):
        log = self.store(journal="wal")
        for number in (1, 2, 3):
            log.record(event(number))
        script = """
import os, sys
from flicker_chat.audit import AuditLog
def stop(name):
    if name == 'sqlite.committed':
        os._exit(17)
AuditLog(sys.argv[1], checkpoint=stop).prune(2)
"""
        completed = subprocess.run([sys.executable, "-c", script, str(log.path)],
                                   capture_output=True, text=True, timeout=10)
        self.assertEqual(completed.returncode, 17, completed.stderr)
        self.assertTrue(log.intent.exists())
        self.assertEqual(log.recover().count, 1)
        self.assertEqual(log.record(event(4)), 4)

    def test_recovery_syncs_already_replaced_anchor_before_unlinking_intent(self):
        log = self.store()
        faulted = audit.AuditLog(log.path, checkpoint=stop_at("anchor.replaced"))
        with self.assertRaises(Interrupted):
            faulted.record(event(1))
        with patch.object(log, "_sync_parent", side_effect=OSError("synthetic failure")):
            with self.assertRaises(audit.AuditError):
                log.recover()
        self.assertTrue(log.intent.exists())
        self.assertEqual(log.recover().count, 1)

    def test_unapplied_intent_and_new_anchor_blocks_and_preserves_both_files(self):
        for operation in ("append", "prune"):
            with self.subTest(operation=operation):
                log = self.store()
                log.record(event(1))
                log.record(event(2))
                faulted = audit.AuditLog(log.path, checkpoint=stop_at("sqlite.written"))
                with self.assertRaises(Interrupted):
                    if operation == "append":
                        faulted.record(event(3))
                    else:
                        faulted.prune(1)
                intent = log.intent.read_bytes()
                new = (json.dumps(json.loads(intent)["new"], sort_keys=True, separators=(",", ":")) + "\n").encode()
                log.head.write_bytes(new)
                with self.assertRaisesRegex(audit.AuditError, "disagree"):
                    log.recover()
                self.assertEqual(log.head.read_bytes(), new)
                self.assertEqual(log.intent.read_bytes(), intent)

    def test_changed_prune_proof_blocks_even_when_head_hash_would_be_unchanged(self):
        log = self.store()
        log.record(event(1))
        log.record(event(2))
        faulted = audit.AuditLog(log.path, checkpoint=stop_at("intent.directory_synced"))
        with self.assertRaises(Interrupted):
            faulted.prune(1)
        intent = json.loads(log.intent.read_bytes())
        intent["new"]["change_digest"] = "f" * 64
        changed = json.dumps(intent, sort_keys=True, separators=(",", ":")) + "\n"
        log.intent.write_text(changed)
        with self.assertRaisesRegex(audit.AuditError, "exact range"):
            log.recover()
        self.assertEqual(log.intent.read_text(), changed)

    def test_malformed_intent_blocks_and_is_preserved(self):
        log = self.store()
        faulted = audit.AuditLog(log.path, checkpoint=stop_at("intent.directory_synced"))
        with self.assertRaises(Interrupted):
            faulted.record(event(1))
        log.intent.write_text("{}\n")
        with self.assertRaises(audit.AuditError):
            log.recover()
        self.assertEqual(log.intent.read_text(), "{}\n")

    def test_deleted_rows_rewritten_chain_and_missing_anchor_fail_closed(self):
        for tamper in ("middle", "tail", "rewrite", "missing"):
            with self.subTest(tamper=tamper):
                log = self.store()
                for number in (1, 2, 3):
                    log.record(event(number))
                if tamper == "missing":
                    log.head.unlink()
                else:
                    with closing(sqlite3.connect(log.path)) as db, db:
                        if tamper == "rewrite":
                            previous = "0" * 64
                            for row_id, body in db.execute("SELECT id,body FROM audit_events ORDER BY id").fetchall():
                                body = body.replace("scope_denied", "invalid_request")
                                row_hash = digest((row_id, previous, body))
                                db.execute("UPDATE audit_events SET previous=?,body=?,hash=? WHERE id=?",
                                           (previous, body, row_hash, row_id))
                                previous = row_hash
                            state = json.loads(db.execute("SELECT anchor FROM audit_state").fetchone()[0])
                            state["head_hash"] = previous
                            db.execute("UPDATE audit_state SET anchor=?", (json.dumps(state),))
                        else:
                            db.execute("DELETE FROM audit_events WHERE id=?", (2 if tamper == "middle" else 3,))
                with self.assertRaises(audit.AuditError):
                    log.record(event(4))
                self.assertFalse(log.intent.exists())
                if tamper == "missing":
                    self.assertFalse(log.head.exists())

    def test_rejects_silent_sql_mutation_before_admitting_effect(self):
        log = self.store()
        with closing(sqlite3.connect(log.path)) as db, db:
            db.execute("CREATE TRIGGER fixture_remove AFTER INSERT ON audit_events "
                       "BEGIN DELETE FROM audit_events WHERE id=NEW.id; END")
        with self.assertRaises(audit.AuditError):
            log.record(event(1, "allow", reason="confirmed"))
        self.assertTrue(log.intent.exists())
        self.assertEqual(log.recover().count, 0)

    def test_prune_retains_unresolved_actions_and_preserves_empty_chain_history(self):
        log = self.store()
        admission = event(1, "allow", reason="confirmed")
        failed = replace(admission, stage="outcome", disposition="uncertain", reason="uncertain")
        resolved = replace(failed, disposition="succeeded", reason="reconciled")
        with self.assertRaisesRegex(audit.AuditError, "matching open admission"):
            log.record(failed)
        self.assertEqual(log.record(admission), 1)
        with self.assertRaisesRegex(audit.AuditError, "unresolved"):
            log.prune(1)
        self.assertEqual(log.record(failed), 2)
        self.assertEqual(log.unresolved(), (admission.action_id,))
        with self.assertRaisesRegex(audit.AuditError, "unresolved"):
            log.prune(2)
        self.assertEqual(log.record(resolved), 3)
        self.assertEqual(log.unresolved(), ())
        with self.assertRaisesRegex(audit.AuditError, "unresolved"):
            log.prune(2)
        before = log.recover()
        empty = log.prune(3)
        self.assertEqual((empty.count, empty.first_id), (0, 4))
        self.assertEqual(empty.head_hash, before.head_hash)
        self.assertEqual(empty.predecessor_hash, before.head_hash)
        self.assertEqual(log.recover(), empty)
        self.assertEqual(log.record(event(2)), 4)

    def test_bootstrap_restarts_only_an_uncommitted_empty_initialization(self):
        path = self.directory / "bootstrap.sqlite3"
        path.touch(mode=0o600)
        faulted = audit.AuditLog(path, checkpoint=stop_at("anchor.replaced"))
        with self.assertRaises(Interrupted):
            faulted.bootstrap()
        self.assertTrue(faulted.head.exists())
        log = audit.AuditLog(path)
        log.bootstrap()
        self.assertEqual(log.recover().count, 0)
        log.record(event(1))
        log.head.unlink()
        with self.assertRaises(audit.AuditError):
            log.bootstrap()
        self.assertFalse(log.head.exists())

    def test_concurrent_appends_serialize_and_sidecars_are_private(self):
        log = self.store()
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(audit.AuditLog(log.path).record, event(n)) for n in range(1, 17)]
            self.assertCountEqual([future.result(timeout=5) for future in futures], range(1, 17))
        self.assertEqual(log.recover().count, 16)
        for path in (log.path, log.head, log.lock):
            self.assertEqual(path.stat().st_mode & 0o077, 0)
        os.chmod(log.head, 0o644)
        with self.assertRaisesRegex(audit.AuditError, "private regular files"):
            log.recover()

    def test_rejects_unreviewed_text_and_result_hashes_in_admission(self):
        allowed = event(1, "allow", reason="confirmed")
        for fields in ({"reason": "secret-fixture"}, {"capability": "fixture"}, {"target_hash": "private target"},
                       {"arg_hash": "fixture content"}, {"result_hash": "f" * 64}, {"thread_id": "some text"}):
            with self.subTest(fields=tuple(fields)), self.assertRaises(audit.AuditError):
                replace(allowed, **fields)


class AuditAssociationTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.serial = 0

    def store(self, *, journal="delete"):
        self.serial += 1
        path = self.directory / f"audit-{self.serial}.sqlite3"
        path.touch(mode=0o600, exist_ok=False)
        if journal == "wal":
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("PRAGMA journal_mode=WAL").fetchone(), ("wal",))
        result = audit.AuditLog(path)
        result.bootstrap()
        return result

    def test_bind_is_preserved_through_append_and_prune_and_is_idempotent(self):
        log = self.store()
        self.assertIsNone(log.association())
        bound = association()
        anchor = log.bind_archive(bound)
        self.assertEqual((anchor.archive_id, anchor.archive_epoch,
                          anchor.archive_schema_version, anchor.archive_digest),
                         (bound.archive_id, bound.epoch, bound.archive_schema_version, bound.digest))
        self.assertEqual(log.association(), bound)
        # Idempotent: rebinding the identical association writes no intent.
        self.assertEqual(log.bind_archive(bound), anchor)
        self.assertFalse(log.intent.exists())
        log.record(event(1), expected_association=bound)
        log.record(event(2), expected_association=bound)
        after = log.recover()
        self.assertEqual((after.archive_id, after.archive_epoch, after.archive_digest),
                         (bound.archive_id, bound.epoch, bound.digest))
        pruned = log.prune(1, expected_association=bound)
        self.assertEqual((pruned.archive_id, pruned.archive_epoch), (bound.archive_id, bound.epoch))
        self.assertEqual(log.association(), bound)

    def test_bind_rejects_a_different_archive_and_invalid_claims(self):
        log = self.store()
        log.bind_archive(association())
        with self.assertRaisesRegex(audit.AuditError, "already bound"):
            log.bind_archive(association(archive_id="c" * 32))
        self.assertFalse(log.intent.exists())
        self.assertEqual(log.association(), association())
        claims = (
            lambda: association(archive_id="not-hex"), lambda: association(epoch=0),
            lambda: association(epoch=True), lambda: association(schema_version=-1),
            lambda: association(digest_value="short"), lambda: None, lambda: "archive")
        for make_claim in claims:
            with self.subTest(claim=make_claim.__code__.co_firstlineno):
                fresh = self.store()
                with self.assertRaises(audit.AuditError):
                    fresh.bind_archive(make_claim())
                self.assertIsNone(fresh.association())

    def test_verify_classifies_matching_stale_superseded_mismatched_and_unbound(self):
        bound = association(epoch=2)
        log = self.store()
        self.assertEqual(log.verify_association(bound), audit.AssociationStatus.UNBOUND)
        log.bind_archive(bound)
        cases = (
            (bound, audit.AssociationStatus.MATCHING),
            (association(epoch=3), audit.AssociationStatus.STALE),
            (association(epoch=1), audit.AssociationStatus.SUPERSEDED),
            (association(archive_id="c" * 32, epoch=2), audit.AssociationStatus.MISMATCHED),
            (association(epoch=2, digest_value="d" * 64), audit.AssociationStatus.MISMATCHED),
            (association(epoch=2, schema_version=3), audit.AssociationStatus.MISMATCHED),
        )
        for claim, expected in cases:
            with self.subTest(status=expected.value, claim=claim):
                self.assertEqual(log.verify_association(claim), expected)
                self.assertEqual(log.verify_association(claim).value, expected.value)
        for claim in (None, "archive"):
            with self.subTest(claim=repr(claim)), self.assertRaises(audit.AuditError):
                log.verify_association(claim)
        self.assertEqual(log.assert_association(bound), bound)
        self.assertFalse(log.intent.exists())

    def test_assert_and_gated_record_block_nonmatching_without_writing(self):
        bound = association()
        log = self.store()
        with self.assertRaisesRegex(audit.AuditError, "unbound"):
            log.assert_association(bound)
        with self.assertRaisesRegex(audit.AuditError, "unbound"):
            log.record(event(1), expected_association=bound)
        self.assertEqual(log.recover().count, 0)
        log.bind_archive(bound)
        wrong = association(archive_id="c" * 32)
        with self.assertRaisesRegex(audit.AuditError, "mismatched"):
            log.assert_association(wrong)
        with self.assertRaisesRegex(audit.AuditError, "mismatched"):
            log.record(event(1), expected_association=wrong)
        with self.assertRaisesRegex(audit.AuditError, "stale"):
            log.record(event(1), expected_association=association(epoch=2))
        self.assertEqual(log.recover().count, 0)
        self.assertFalse(log.intent.exists())
        self.assertEqual(log.record(event(1), expected_association=bound), 1)
        with self.assertRaisesRegex(audit.AuditError, "association is required"):
            log.record(event(2))
        self.assertEqual(log.record(event(2), expected_association=bound), 2)
        self.assertFalse(log.intent.exists())
        self.assertEqual(log.association(), bound)

    def test_rebind_advances_epoch_same_archive_only_and_is_idempotent(self):
        log = self.store()
        first = association(epoch=1)
        with self.assertRaisesRegex(audit.AuditError, "unbound"):
            log.rebind_archive(association(epoch=2))
        log.bind_archive(first)
        log.record(event(1), expected_association=first)
        second = association(epoch=2, schema_version=3, digest_value="e" * 64)
        anchor = log.rebind_archive(second)
        self.assertEqual((anchor.archive_epoch, anchor.count), (2, 1))
        self.assertEqual(log.association(), second)
        self.assertEqual(log.rebind_archive(second), anchor)
        self.assertFalse(log.intent.exists())
        for claim, pattern in (
                (first, "superseded"),
                (association(epoch=2, digest_value="f" * 64), "mismatched"),
                (association(archive_id="c" * 32, epoch=3), "mismatched"),
                (association(epoch=3, schema_version=2), "mismatched")):
            with self.subTest(pattern=pattern, claim=claim):
                with self.assertRaisesRegex(audit.AuditError, pattern):
                    log.rebind_archive(claim)
        self.assertFalse(log.intent.exists())
        self.assertEqual(log.association(), second)
        self.assertEqual(log.record(event(2), expected_association=second), 2)

    def test_bind_and_rebind_recover_at_every_crash_boundary(self):
        for operation in ("bind", "rebind"):
            for index, boundary in enumerate(_BOUNDARIES):
                with self.subTest(operation=operation, boundary=boundary):
                    log = self.store()
                    log.record(event(1))
                    before_claim = None
                    if operation == "rebind":
                        before_claim = association(epoch=1)
                        log.bind_archive(before_claim)
                    before = log.recover()
                    target = association(epoch=1) if operation == "bind" else association(
                        epoch=2, digest_value="e" * 64)
                    faulted = audit.AuditLog(log.path, checkpoint=stop_at(boundary))
                    with self.assertRaises(Interrupted):
                        if operation == "bind":
                            faulted.bind_archive(target)
                        else:
                            faulted.rebind_archive(target)
                    after = log.recover()
                    committed = index >= _BOUNDARIES.index("sqlite.committed")
                    if committed:
                        self.assertEqual(log.association(), target)
                        self.assertEqual(after.count, before.count)
                        self.assertEqual(after.head_hash, before.head_hash)
                    else:
                        self.assertEqual(log.association(), before_claim)
                    self.assertFalse(log.intent.exists())
                    self.assertEqual(log.recover(), after)

    def test_tampered_association_intent_blocks_and_preserves_evidence(self):
        log = self.store()
        log.bind_archive(association(epoch=1))
        faulted = audit.AuditLog(log.path, checkpoint=stop_at("intent.directory_synced"))
        with self.assertRaises(Interrupted):
            faulted.rebind_archive(association(epoch=2, digest_value="e" * 64))
        intent = json.loads(log.intent.read_bytes())
        intent["new"]["archive_epoch"] = 1
        tampered = json.dumps(intent, sort_keys=True, separators=(",", ":")) + "\n"
        log.intent.write_text(tampered)
        head_before = log.head.read_bytes()
        with self.assertRaises(audit.AuditError):
            log.recover()
        self.assertEqual(log.intent.read_text(), tampered)
        self.assertEqual(log.head.read_bytes(), head_before)

    def test_legacy_unbound_anchor_parses_and_can_then_bind(self):
        log = self.store()
        log.record(event(1))
        with closing(sqlite3.connect(log.path)) as db, db:
            state = json.loads(db.execute("SELECT anchor FROM audit_state").fetchone()[0])
            for key in ("archive_id", "archive_epoch", "archive_schema_version", "archive_digest"):
                state.pop(key, None)
            db.execute("UPDATE audit_state SET anchor=?",
                       (json.dumps(state, sort_keys=True, separators=(",", ":")),))
        head = json.loads(log.head.read_bytes())
        for key in ("archive_id", "archive_epoch", "archive_schema_version", "archive_digest"):
            head.pop(key, None)
        log.head.write_text(json.dumps(head, sort_keys=True, separators=(",", ":")) + "\n")
        recovered = log.recover()
        self.assertEqual((recovered.count, recovered.archive_id), (1, None))
        self.assertIsNone(log.association())
        log.bind_archive(association())
        self.assertEqual(log.record(event(2), expected_association=association()), 2)

    _ARCHIVE_KEYS = ("archive_id", "archive_epoch", "archive_schema_version", "archive_digest")

    def _legacyify(self, log):
        def strip(data):
            for key in self._ARCHIVE_KEYS:
                data.pop(key, None)
            return data
        with closing(sqlite3.connect(log.path)) as db, db:
            state = strip(json.loads(db.execute("SELECT anchor FROM audit_state").fetchone()[0]))
            db.execute("UPDATE audit_state SET anchor=?",
                       (json.dumps(state, sort_keys=True, separators=(",", ":")),))
        log.head.write_text(json.dumps(strip(json.loads(log.head.read_bytes())),
                                       sort_keys=True, separators=(",", ":")) + "\n")
        if log.intent.exists():
            intent = json.loads(log.intent.read_bytes())
            strip(intent["old"])
            strip(intent["new"])
            log.intent.write_text(json.dumps(intent, sort_keys=True, separators=(",", ":")) + "\n")

    def test_legacy_pending_append_intent_recovers_unapplied_and_committed(self):
        for position, boundary in (("unapplied", "intent.directory_synced"),
                                   ("committed", "sqlite.committed"),
                                   ("committed", "anchor.replaced")):
            with self.subTest(position=position, boundary=boundary):
                log = self.store()
                log.record(event(1))
                log.record(event(2))
                before = log.recover()
                faulted = audit.AuditLog(log.path, checkpoint=stop_at(boundary))
                with self.assertRaises(Interrupted):
                    faulted.record(event(3))
                self.assertTrue(log.intent.exists())
                self._legacyify(log)
                after = log.recover()
                if position == "unapplied":
                    self.assertEqual(after, before)
                    self.assertEqual(after.count, 2)
                else:
                    self.assertEqual((after.count, after.first_id), (3, 1))
                    self.assertNotEqual(after.head_hash, before.head_hash)
                self.assertFalse(log.intent.exists())
                self.assertEqual(log.recover(), after)
                # Store remains usable and still parses in legacy anchor form.
                self.assertEqual(log.record(event(4)), after.count + 1)

    def test_legacy_pending_prune_intent_recovers_unapplied_and_committed(self):
        for position, boundary in (("unapplied", "intent.directory_synced"),
                                   ("committed", "sqlite.committed"),
                                   ("committed", "anchor.replaced")):
            with self.subTest(position=position, boundary=boundary):
                log = self.store()
                log.record(event(1))
                log.record(event(2))
                before = log.recover()
                faulted = audit.AuditLog(log.path, checkpoint=stop_at(boundary))
                with self.assertRaises(Interrupted):
                    faulted.prune(1)
                self.assertTrue(log.intent.exists())
                self._legacyify(log)
                after = log.recover()
                if position == "unapplied":
                    self.assertEqual(after, before)
                    self.assertEqual((after.count, after.first_id), (2, 1))
                else:
                    self.assertEqual((after.count, after.first_id), (1, 2))
                    self.assertEqual(after.head_hash, before.head_hash)
                    self.assertNotEqual(after.predecessor_hash, before.predecessor_hash)
                self.assertFalse(log.intent.exists())
                self.assertEqual(log.recover(), after)

    def test_partial_archive_keys_in_intent_still_fail_closed(self):
        # Bound store: removing one of four keys leaves a partial set.
        log = self.store()
        bound = association()
        log.bind_archive(bound)
        log.record(event(1), expected_association=bound)
        faulted = audit.AuditLog(log.path, checkpoint=stop_at("intent.directory_synced"))
        with self.assertRaises(Interrupted):
            faulted.record(event(2), expected_association=bound)
        intent = json.loads(log.intent.read_bytes())
        intent["new"].pop("archive_id")
        tampered = json.dumps(intent, sort_keys=True, separators=(",", ":")) + "\n"
        log.intent.write_text(tampered)
        with self.assertRaises(audit.AuditError):
            log.recover()
        self.assertEqual(log.intent.read_text(), tampered)
        # Unbound store: removing one key (others present as None) is not
        # the wholly-absent legacy case and must also fail closed.
        log = self.store()
        log.record(event(1))
        faulted = audit.AuditLog(log.path, checkpoint=stop_at("intent.directory_synced"))
        with self.assertRaises(Interrupted):
            faulted.record(event(2))
        intent = json.loads(log.intent.read_bytes())
        intent["new"].pop("archive_id")
        tampered = json.dumps(intent, sort_keys=True, separators=(",", ":")) + "\n"
        log.intent.write_text(tampered)
        with self.assertRaises(audit.AuditError):
            log.recover()
        self.assertEqual(log.intent.read_text(), tampered)
        # Unknown/extra keys in an intent anchor must also fail closed.
        log = self.store()
        log.record(event(1))
        faulted = audit.AuditLog(log.path, checkpoint=stop_at("intent.directory_synced"))
        with self.assertRaises(Interrupted):
            faulted.record(event(2))
        intent = json.loads(log.intent.read_bytes())
        intent["new"]["archive_extra"] = None
        tampered = json.dumps(intent, sort_keys=True, separators=(",", ":")) + "\n"
        log.intent.write_text(tampered)
        with self.assertRaises(audit.AuditError):
            log.recover()
        self.assertEqual(log.intent.read_text(), tampered)

    def test_tampered_association_in_append_intent_blocks_recovery(self):
        log = self.store()
        bound = association()
        log.bind_archive(bound)
        log.record(event(1), expected_association=bound)
        faulted = audit.AuditLog(log.path, checkpoint=stop_at("intent.directory_synced"))
        with self.assertRaises(Interrupted):
            faulted.record(event(2), expected_association=bound)
        intent = json.loads(log.intent.read_bytes())
        intent["new"]["archive_digest"] = "f" * 64
        tampered = json.dumps(intent, sort_keys=True, separators=(",", ":")) + "\n"
        log.intent.write_text(tampered)
        head_before = log.head.read_bytes()
        with self.assertRaises(audit.AuditError):
            log.recover()
        self.assertEqual(log.intent.read_text(), tampered)
        self.assertEqual(log.head.read_bytes(), head_before)

    def test_missing_anchor_blocks_bound_store_without_recreating_it(self):
        log = self.store()
        bound = association()
        log.bind_archive(bound)
        log.record(event(1), expected_association=bound)
        log.head.unlink()
        with self.assertRaisesRegex(audit.AuditError, "anchor is missing"):
            log.verify_association(bound)
        with self.assertRaisesRegex(audit.AuditError, "anchor is missing"):
            log.record(event(2), expected_association=bound)
        self.assertFalse(log.head.exists())
        self.assertFalse(log.intent.exists())

    def test_bound_record_and_prune_require_matching_association(self):
        log = self.store()
        bound = association()
        log.bind_archive(bound)
        # A bound store is a required path: omitting the claim is not a
        # fallback, and no intent may be written for a blocked mutation.
        with self.assertRaisesRegex(audit.AuditError, "association is required"):
            log.record(event(1))
        self.assertEqual(log.recover().count, 0)
        self.assertFalse(log.intent.exists())
        for claim in ("archive", _SubAssociation("a" * 32, 1, 2, "b" * 64)):
            with self.subTest(claim=type(claim).__name__):
                with self.assertRaises(audit.AuditError):
                    log.record(event(1), expected_association=claim)
        self.assertEqual(log.recover().count, 0)
        self.assertFalse(log.intent.exists())
        with self.assertRaisesRegex(audit.AuditError, "association is required"):
            log.prune(1)
        with self.assertRaisesRegex(audit.AuditError, "mismatched"):
            log.prune(1, expected_association=association(archive_id="c" * 32))
        with self.assertRaisesRegex(audit.AuditError, "stale"):
            log.prune(1, expected_association=association(epoch=2))
        self.assertFalse(log.intent.exists())
        self.assertEqual(log.record(event(1), expected_association=bound), 1)
        self.assertEqual(log.record(event(2), expected_association=bound), 2)
        with self.assertRaisesRegex(audit.AuditError, "association is required"):
            log.prune(1)
        self.assertEqual(log.recover().count, 2)
        self.assertFalse(log.intent.exists())
        pruned = log.prune(1, expected_association=bound)
        self.assertEqual((pruned.count, pruned.archive_id, pruned.archive_epoch),
                         (1, bound.archive_id, bound.epoch))
        self.assertEqual(log.association(), bound)

    def test_unbound_store_remains_legacy_ungated_until_bound(self):
        log = self.store()
        bound = association()
        self.assertEqual(log.record(event(1)), 1)
        with self.assertRaisesRegex(audit.AuditError, "unbound"):
            log.record(event(2), expected_association=bound)
        self.assertEqual(log.recover().count, 1)
        self.assertFalse(log.intent.exists())
        self.assertEqual(log.record(event(2)), 2)
        with self.assertRaisesRegex(audit.AuditError, "unbound"):
            log.prune(1, expected_association=bound)
        self.assertEqual(log.recover().count, 2)
        self.assertFalse(log.intent.exists())
        pruned = log.prune(1)
        self.assertEqual((pruned.count, pruned.archive_id), (1, None))

    def test_startup_helper_returns_bound_only_on_exact_match(self):
        log = self.store()
        bound = association(epoch=2)
        source = _AssociationSource(bound)
        # Startup verification never binds implicitly: an unbound store
        # blocks and stays unbound until a trusted bind step runs.
        with self.assertRaisesRegex(audit.AuditError, "unbound"):
            log.assert_startup_association(source)
        self.assertEqual(source.calls, 1)
        self.assertIsNone(log.association())
        self.assertFalse(log.intent.exists())
        log.bind_archive(bound)
        self.assertEqual(log.assert_startup_association(source), bound)
        self.assertEqual(source.calls, 2)
        self.assertFalse(log.intent.exists())
        for claim, pattern in (
                (association(epoch=3), "stale"),
                (association(epoch=1), "superseded"),
                (association(epoch=2, digest_value="d" * 64), "mismatched"),
                (association(epoch=2, archive_id="c" * 32), "mismatched")):
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(audit.AuditError, pattern):
                    log.assert_startup_association(_AssociationSource(claim))
                self.assertFalse(log.intent.exists())
                self.assertEqual(log.association(), bound)

    def test_startup_helper_fails_closed_on_unverifiable_sources(self):
        log = self.store()
        bound = association()
        log.bind_archive(bound)
        log.record(event(1), expected_association=bound)
        head_before = log.head.read_bytes()

        class NonCallableSource:
            association = "synthetic"

        sources = (
            None,
            object(),
            _AssociationSource(None),
            _AssociationSource("archive"),
            _AssociationSource(_SubAssociation("a" * 32, 1, 2, "b" * 64)),
            _RaisingAssociationSource(),
            NonCallableSource(),
            bound,  # A bare claim is not an association source.
        )
        for source in sources:
            with self.subTest(source=type(source).__name__):
                with self.assertRaises(audit.AuditError):
                    log.assert_startup_association(source)
                self.assertEqual(log.association(), bound)
                self.assertEqual(log.recover().count, 1)
                self.assertFalse(log.intent.exists())
                self.assertEqual(log.head.read_bytes(), head_before)

    def test_startup_verified_claim_gates_records_until_rebind(self):
        log = self.store()
        first = association(epoch=1)
        second = association(epoch=2, digest_value="e" * 64)
        log.bind_archive(first)
        verified = log.assert_startup_association(_AssociationSource(first))
        self.assertEqual(verified, first)
        self.assertEqual(log.record(event(1), expected_association=verified), 1)
        log.rebind_archive(second)
        with self.assertRaisesRegex(audit.AuditError, "superseded"):
            log.record(event(2), expected_association=verified)
        with self.assertRaisesRegex(audit.AuditError, "association is required"):
            log.record(event(2))
        self.assertEqual(log.recover().count, 1)
        self.assertFalse(log.intent.exists())
        reverified = log.assert_startup_association(_AssociationSource(second))
        self.assertEqual(log.record(event(2), expected_association=reverified), 2)

    def test_startup_helper_blocks_when_anchor_missing(self):
        log = self.store()
        bound = association()
        log.bind_archive(bound)
        log.record(event(1), expected_association=bound)
        log.head.unlink()
        with self.assertRaisesRegex(audit.AuditError, "anchor is missing"):
            log.assert_startup_association(_AssociationSource(bound))
        self.assertFalse(log.head.exists())
        self.assertFalse(log.intent.exists())
