import json
import unittest
from unittest.mock import patch

from flicker_chat.projects import ProjectSnapshot


class ProjectPageTests(unittest.TestCase):
    def setUp(self):
        self.project = ProjectSnapshot.create("fixture", {
            "src/a.py": "alpha\nmatch one\nmatch two\n",
            "src/nested/b.py": "match three\n",
            "src/z.txt": "match four\n",
            "tests/test_a.py": "match five\n",
            "top.py": "match six\n",
        })

    def collect(self, method, *args, **kwargs):
        items = []
        cursor = None
        while True:
            page = method(*args, cursor=cursor, **kwargs)
            encoded = json.dumps(dict(items=page.items, next_cursor=page.next_cursor),
                                 ensure_ascii=False, separators=(",", ":")).encode()
            self.assertLessEqual(len(encoded), kwargs.get("max_bytes", 8192))
            items.extend(page.items)
            if page.next_cursor is None:
                return tuple(items)
            self.assertNotEqual(cursor, page.next_cursor)
            cursor = page.next_cursor

    def test_sorted_pages_and_prefixes_without_io(self):
        with patch("builtins.open", side_effect=AssertionError("filesystem access")):
            self.assertEqual(self.collect(self.project.tree_page, limit=2), self.project.tree())
            self.assertEqual(self.collect(self.project.tree_page, prefix="src", limit=1),
                             self.project.tree("src"))
            self.assertEqual(self.collect(self.project.glob_page, "**/*.py", limit=2),
                             ("src/a.py", "src/nested/b.py", "tests/test_a.py", "top.py"))
            self.assertEqual(self.collect(self.project.glob_page, "src/*.py", limit=1), ("src/a.py",))
            self.assertEqual(self.collect(self.project.glob_page, "**/*.py", prefix="src", limit=1),
                             ("src/a.py", "src/nested/b.py"))
            self.assertEqual(self.collect(self.project.search_page, "match", prefix="src", limit=1),
                             self.project.search("match")[:4])

    def test_cursor_binds_operation_scope_snapshot_and_limits(self):
        first = self.project.search_page("match", limit=1)
        cursor = first.next_cursor
        tampered = ("B" if cursor.startswith("A") else "A") + cursor[1:]
        self.assertEqual(first, self.project.search_page("match", limit=1))
        for action in (
            lambda: self.project.search_page("other", limit=1, cursor=cursor),
            lambda: self.project.search_page("match", limit=2, cursor=cursor),
            lambda: self.project.search_page("match", limit=1, prefix="src", cursor=cursor),
            lambda: self.project.search_page("match", limit=1, max_bytes=2048, cursor=cursor),
            lambda: self.project.tree_page(limit=1, cursor=cursor),
            lambda: self.project.glob_page("**", limit=1, cursor=cursor),
            lambda: self.project.search_page("match", limit=1, cursor=tampered),
            lambda: self.project.search_page("match", limit=1, cursor=cursor + "="),
            lambda: ProjectSnapshot.create("other", dict(self.project.files)).search_page(
                "match", limit=1, cursor=cursor),
            lambda: ProjectSnapshot.create("fixture", dict(self.project.files) | {"top.py": "changed"}).search_page(
                "match", limit=1, cursor=cursor),
        ):
            with self.assertRaises(ValueError):
                action()

    def test_byte_cap_and_large_results(self):
        large = ProjectSnapshot.create("large", {"a.py": ("match " + "😀" * 300 + "\n") * 30})
        items = self.collect(large.search_page, "match", limit=50, max_bytes=4096)
        self.assertEqual(len(items), 30)
        self.assertTrue(all(len(item[2]) <= 512 for item in items))
        with self.assertRaises(ValueError):
            large.search_page("match", max_bytes=1024)

    def test_invalid_limits_patterns_and_scope(self):
        for kwargs in ({"limit": 0}, {"limit": True}, {"limit": 201}, {"max_bytes": 10},
                       {"prefix": "../outside"}, {"prefix": None}, {"cursor": "x" * 257}):
            with self.assertRaises(ValueError):
                self.project.tree_page(**kwargs)
        for pattern in ("", "../*", "/absolute", "src//x", "a/" * 65, "a" * 257):
            with self.assertRaises(ValueError):
                self.project.glob_page(pattern)
        with self.assertRaises(ValueError):
            self.project.search_page("")


if __name__ == "__main__":
    unittest.main()
