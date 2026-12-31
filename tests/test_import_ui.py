"""Safety checks for the import browser's handling of untrusted archive text."""
import pathlib
import re
import unittest

STATIC = pathlib.Path(__file__).resolve().parents[1] / "flicker_chat" / "static"


class ImportBrowserSafetyTest(unittest.TestCase):
    def test_import_surface_uses_text_nodes_and_local_routes(self):
        source = (STATIC / "app.js").read_text(encoding="utf-8")
        imported = source.split("// Imported records are separate", 1)[1]
        self.assertNotRegex(imported, r"\b(?:innerHTML|outerHTML|insertAdjacentHTML)\b")
        self.assertNotRegex(imported, r"fetch\(['\"]https?://")
        self.assertIn("el('p','',message.text || '')", imported)
        self.assertIn("el('span','warning',warning)", imported)
        self.assertIn("'X-Import-Ticket':ticket", imported)

    def test_import_navigation_and_file_types(self):
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        source = (STATIC / "app.js").read_text(encoding="utf-8")
        for control in ("imports", "diagnostics", "archiveImports", "archiveExport"):
            self.assertRegex(html, rf'id="{re.escape(control)}"')
        self.assertIn("picker.accept = '.zip,.json,.csv,application/zip,application/json,text/csv'", source)
        self.assertIn("32 * 1024 * 1024", source)


if __name__ == "__main__":
    unittest.main()
