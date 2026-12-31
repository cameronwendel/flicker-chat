import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest

from flicker_chat.workspace import (
    OutsideWorkspace,
    SensitivePath,
    relative_path_parts,
    require_single_link_regular_file,
)


class WorkspacePathTests(unittest.TestCase):
    def test_accepts_relative_names_and_preserves_spelling(self):
        paths = {
            "notes.txt": ("notes.txt",),
            "docs/design notes.txt": ("docs", "design notes.txt"),
            "docs/Cafe\N{COMBINING ACUTE ACCENT}/日本語.md": (
                "docs", "Cafe\N{COMBINING ACUTE ACCENT}", "日本語.md"
            ),
            ".github/workflows/ci.yml": (".github", "workflows", "ci.yml"),
            "data.json": ("data.json",),
            "docs/edge/design.md": ("docs", "edge", "design.md"),
            "docs/firefox/design.md": ("docs", "firefox", "design.md"),
            "pem-notes.md": ("pem-notes.md",),
            "é" * 127 + "x": ("é" * 127 + "x",),
        }
        for target, expected in paths.items():
            with self.subTest(target=target):
                self.assertEqual(relative_path_parts(target), expected)

    def test_rejects_ambiguous_or_nonrelative_paths(self):
        candidates = (
            "",
            ".",
            "..",
            "../outside.txt",
            "docs/..",
            "docs/../inside.txt",
            "docs/../../outside.txt",
            "./notes.txt",
            "docs/./inside.txt",
            "/",
            "/etc/fixture.txt",
            "//host/share/fixture.txt",
            "docs//notes.txt",
            "docs/",
            "docs/notes.txt/",
            "docs ",
            "docs./notes.txt",
            "docs/notes.txt.",
            "docs/notes.txt ",
            "docs/.. /outside.txt",
            "docs/．．/outside.txt",
            "docs/notes／outside.txt",
            "docs/notes＼outside.txt",
            "C:notes.txt",
            "C:/notes.txt",
            "C:\\notes.txt",
            "\\\\host\\share\\notes.txt",
            "docs\\..\\notes.txt",
            "notes.txt:stream",
            "docs/notes\0.txt",
            "docs/notes\n.txt",
            "docs/notes\u0085.txt",
            "docs/notes\u202e.txt",
            "docs/notes\ud800.txt",
            "a" * 256,
            "é" * 128,
            "/".join(["a" * 255] * 17),
            "/".join(["é" * 127] * 17),
        )
        for target in candidates:
            with self.subTest(target=target):
                with self.assertRaises(OutsideWorkspace):
                    relative_path_parts(target)

    def test_rejects_non_text_input(self):
        for target in (None, b"notes.txt", Path("notes.txt")):
            with self.subTest(target=target):
                with self.assertRaises(OutsideWorkspace):
                    relative_path_parts(target)

    def test_rejects_sensitive_names_at_any_depth(self):
        candidates = (
            ".DATA/harness.sqlite3-wal",
            "docs/.Git/config",
            "docs/.SSH/config",
            ".gnupg/options",
            ".aws/config",
            ".NETRC",
            "docs/.env",
            "docs/.Env.local",
            "docs/．ｅｎｖ",
            "fixtures/backup.PEM",
            "fixtures/example.Key",
            "fixtures/id_rsa.backup",
            "fixtures/ID_ED25519.pub",
            ".mozilla/firefox/fixture.txt",
            "fixtures/Google Chrome/Default/fixture.txt",
        )
        for target in candidates:
            with self.subTest(target=target):
                with self.assertRaises(SensitivePath):
                    relative_path_parts(target)

    def test_rejects_browser_profile_names_and_path_patterns(self):
        candidates = (
            "fixtures/Firefox/Profiles/example.default/fixture.txt",
            "fixtures/FIREFOX PROFILES/example.default/fixture.txt",
            "fixtures/chromium/Default/fixture.txt",
            "fixtures/Microsoft Edge/Default/fixture.txt",
            "fixtures/microsoft-edge/Default/fixture.txt",
            "fixtures/Microsoft/Edge/User Data/Default/fixture.txt",
        )
        for target in candidates:
            with self.subTest(target=target):
                with self.assertRaises(SensitivePath):
                    relative_path_parts(target)


class WorkspaceFileMetadataTests(unittest.TestCase):
    def test_single_link_regular_file_and_sensitive_hard_link(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            root.mkdir()
            local = root / "notes.txt"
            local.write_text("synthetic local fixture", encoding="utf-8")
            require_single_link_regular_file(local.lstat())

            sensitive = Path(temporary) / ".env"
            sensitive.write_text("SYNTHETIC_FIXTURE=1", encoding="utf-8")
            alias = root / "notes-copy.txt"
            os.link(sensitive, alias)

            self.assertEqual(relative_path_parts(alias.name), (alias.name,))
            self.assertEqual(sensitive.lstat().st_ino, alias.lstat().st_ino)
            with self.assertRaises(OutsideWorkspace):
                require_single_link_regular_file(alias.lstat())

    def test_denies_nonregular_metadata(self):
        for mode in (stat.S_IFDIR, stat.S_IFLNK, stat.S_IFIFO, stat.S_IFSOCK, stat.S_IFCHR, stat.S_IFBLK):
            with self.subTest(mode=mode):
                info = os.stat_result((mode | 0o600, 0, 0, 1, 0, 0, 0, 0, 0, 0))
                with self.assertRaises(OutsideWorkspace):
                    require_single_link_regular_file(info)

    def test_denies_unknown_and_invalid_link_counts(self):
        for count in (None, 0, -1, 2, 10):
            with self.subTest(count=count):
                info = os.stat_result((stat.S_IFREG | 0o600, 0, 0, count, 0, 0, 0, 0, 0, 0))
                with self.assertRaises(OutsideWorkspace):
                    require_single_link_regular_file(info)
