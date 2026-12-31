import os
import sqlite3
import stat
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from flicker_chat import backup, memory


@unittest.skipUnless(os.name == 'posix', 'POSIX permissions')
class PrivateStorageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.old_umask = os.umask(0)
        self.addCleanup(os.umask, self.old_umask)

    def mode(self, path):
        return stat.S_IMODE(path.stat().st_mode)

    def test_new_plain_and_uri_files_are_private_and_existing_unchanged(self):
        for name, uri in (('plain.db', False), ('with space.db', True)):
            path = self.root / name
            target = path.as_uri() + '?mode=rwc' if uri else path
            with closing(memory.connect(target, uri=uri)) as db:
                self.assertEqual(1, db.execute('PRAGMA secure_delete').fetchone()[0])
                db.execute('CREATE TABLE item(value TEXT)')
                db.commit()
            self.assertEqual(0o600, self.mode(path))
            path.chmod(0o640)
            with closing(memory.connect(target, uri=uri)):
                pass
            self.assertEqual(0o640, self.mode(path))

    def test_wal_sidecars_inherit_private_database_mode(self):
        path = self.root / 'wal.db'
        with closing(memory.connect(path)) as db:
            self.assertEqual('wal', db.execute('PRAGMA journal_mode=WAL').fetchone()[0])
            db.execute('CREATE TABLE item(value TEXT)')
            db.execute("INSERT INTO item VALUES ('synthetic')")
            db.commit()
            for suffix in ('', '-wal', '-shm'):
                self.assertEqual(0o600, self.mode(Path(str(path) + suffix)))

    def test_secure_delete_overwrites_ordinary_deleted_record(self):
        path = self.root / 'delete.db'
        marker = 'SYNTHETIC_PRIVATE_MARKER_' * 30
        with closing(memory.connect(path)) as db:
            db.execute('CREATE TABLE item(value TEXT)')
            db.execute('INSERT INTO item VALUES (?)', (marker,))
            db.commit()
            self.assertIn(marker.encode(), path.read_bytes())
            db.execute('DELETE FROM item')
            db.commit()
            self.assertNotIn(marker.encode(), path.read_bytes())

    def test_read_only_uri_does_not_create_and_symlink_lease_is_rejected(self):
        missing = self.root / 'missing.db'
        with self.assertRaises(sqlite3.OperationalError):
            memory.connect(missing.as_uri() + '?mode=ro', uri=True)
        self.assertFalse(missing.exists())
        target = self.root / 'target.db'
        target.touch()
        link = self.root / 'link.db'
        link.symlink_to(target)
        with self.assertRaises(backup.BackupError):
            with backup.lease(link):
                pass

    def test_backup_and_restore_outputs_are_private(self):
        source, snapshot = self.root / 'source.db', self.root / 'snapshot.db'
        restored_dir = self.root / 'restore'
        restored_dir.mkdir()
        restored = restored_dir / 'restored.db'
        with closing(memory.connect(source)) as db:
            memory.install(db)
            db.commit()
        backup.create(source, snapshot)
        backup.restore(snapshot, restored)
        for path in (snapshot, backup.manifest_path(snapshot), restored,
                     restored_dir / 'restore_report.json'):
            self.assertEqual(0o600, self.mode(path), str(path))


if __name__ == '__main__':
    unittest.main()
