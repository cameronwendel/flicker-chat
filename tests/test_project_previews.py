"""The shared review gate accepts exactly one scoped, current proposal."""

import unittest
from unittest.mock import patch

from flicker_chat import chat_projects, memory, project_previews


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        with self.db:
            memory.install(self.db)
            self.project = chat_projects.create(self.db, dict(name="Fixture", memory="private", files=[
                dict(area="working", path="notes.md", text="Original\n"),
                dict(area="reference", path="notes.md", text="Reference\n"),
            ]))
            self.thread = memory.create(self.db, "Fixture conversation")
            chat_projects.bind(self.db, self.thread, self.project)
        self.now = 0
        self.store = project_previews.PreviewStore(lambda: self.now)
        self.session = "b" * 32

    def text(self, path, area="working"):
        return chat_projects.read_file(self.db, self.project, dict(area=area, path=path))["text"]

    def preview(self, **options):
        options = dict(dict(session=self.session, project=self.project, revision=1, kind="template",
                            changes={"notes.md": "Proposed\n"}), **options)
        return self.store.stage(self.db, **options)

    def approved(self, preview, **kwargs):
        return dict(dict(project=self.project, preview=preview["preview"], digest=preview["digest"],
                         approved=True), **kwargs)

    def test_exact_approval_applies_once_to_working_folder_only(self):
        preview = self.preview(changes={"notes.md": "Proposed\n", "new.md": "New\n"})
        self.assertEqual(self.text("notes.md"), "Original\n")
        self.assertIn("+Proposed", preview["files"][0]["diff"])
        with self.db:
            result = self.store.apply(self.db, self.session, self.approved(preview, text="Forged"))
        self.assertEqual(result["receipt"]["project_revision"], 2)
        self.assertEqual(preview["digest"], result["receipt"]["digest"])
        self.assertEqual(self.text("notes.md"), "Proposed\n")
        self.assertEqual(self.text("new.md"), "New\n")
        self.assertEqual(self.text("notes.md", "reference"), "Reference\n")
        with self.assertRaisesRegex(ValueError, "expired or changed"):
            self.store.apply(self.db, self.session, self.approved(preview))

    def test_wrong_token_digest_or_session_and_cancel_leave_files_intact(self):
        preview = self.preview()
        with self.assertRaisesRegex(ValueError, "Approve"):
            self.store.apply(self.db, self.session, self.approved(preview, approved=1))
        with self.assertRaisesRegex(ValueError, "expired or changed"):
            self.store.apply(self.db, "c" * 32, self.approved(preview))
        with self.assertRaisesRegex(ValueError, "expired or changed"):
            self.store.apply(self.db, self.session, self.approved(preview, digest="0" * 64))
        self.assertEqual(self.store.cancel(self.session, self.approved(preview)), {"status": "cancelled"})
        with self.assertRaisesRegex(ValueError, "expired or changed"):
            self.store.apply(self.db, self.session, self.approved(preview))
        self.assertEqual(self.text("notes.md"), "Original\n")

    def test_stale_revision_and_stale_file_bytes_invalidate_edits(self):
        preview = self.preview()
        with self.db:
            chat_projects.update(self.db, self.project, dict(project_revision=1, name="Renamed", memory="private"))
        with self.assertRaisesRegex(ValueError, "Project changed"):
            self.store.apply(self.db, self.session, self.approved(preview))
        with self.assertRaisesRegex(ValueError, "expired or changed"):
            self.store.apply(self.db, self.session, self.approved(preview))
        preview = self.preview(revision=2)
        with self.db:
            self.db.execute("UPDATE project_files SET text=? WHERE area='working'", ("Other writer\n",))
        with self.assertRaisesRegex(ValueError, "target file changed"):
            self.store.apply(self.db, self.session, self.approved(preview))
        with self.assertRaisesRegex(ValueError, "expired or changed"):
            self.store.apply(self.db, self.session, self.approved(preview))
        self.assertEqual(self.text("notes.md"), "Other writer\n")

    def test_skill_binding_new_file_and_expiry(self):
        skill = dict(kind="skill", binding="chosen-origin-and-hash", thread=self.thread, model_revision="model-a")
        with self.assertRaisesRegex(ValueError, "existing"):
            self.preview(**skill, changes={"untargeted.md": "new"})
        preview = self.preview(**skill)
        with self.assertRaisesRegex(ValueError, "skill changed"):
            self.store.apply(self.db, self.session, self.approved(preview, binding="other"))
        with self.assertRaisesRegex(ValueError, "expired or changed"):
            self.store.apply(self.db, self.session, self.approved(preview, binding="chosen-origin-and-hash"))
        preview = self.preview()
        self.now = 601
        with self.assertRaisesRegex(ValueError, "expired or changed"):
            self.store.apply(self.db, self.session, self.approved(preview))
        self.assertEqual(self.text("notes.md"), "Original\n")

    def test_skill_approval_is_scoped_to_original_conversation_and_model(self):
        skill = dict(kind="skill", binding="chosen-origin-and-hash", thread=self.thread, model_revision="model-a")
        preview = self.preview(**skill)
        request = self.approved(preview, thread=self.thread, binding=skill["binding"])
        with self.assertRaisesRegex(ValueError, "model settings changed"):
            self.store.apply(self.db, self.session, request, model_revision="model-b")
        preview = self.preview(**skill)
        request = self.approved(preview, thread="other", binding=skill["binding"])
        with self.assertRaisesRegex(ValueError, "project conversation"):
            self.store.apply(self.db, self.session, request, model_revision="model-a")
        self.assertEqual(self.text("notes.md"), "Original\n")
        preview = self.preview(**skill)
        request = self.approved(preview, thread=self.thread, binding=skill["binding"])
        with self.db:
            result = self.store.apply(self.db, self.session, request, model_revision="model-a")
        self.assertEqual(result["status"], "applied")

    def test_limits_validate_complete_proposal_before_staging(self):
        with self.assertRaisesRegex(ValueError, "folder and a file"):
            self.preview(changes={"notes.md/sub.md": "Conflict"})
        with patch.object(chat_projects, "MAX_PROJECT_BYTES", 25):
            with self.assertRaisesRegex(ValueError, "512 KB"):
                self.preview(changes={"notes.md": "Original\n", "other.md": "0123456789"})
        preview = self.preview(changes={"notes.md": "Original\r\nNext\u202e\n"})
        self.assertIn("\\r", preview["files"][0]["diff"])
        self.assertIn("\\u202e", preview["files"][0]["diff"])
