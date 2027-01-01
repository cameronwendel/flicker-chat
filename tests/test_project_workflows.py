"""Workflow documents stay opt-in and use managed project copies."""
import unittest

from flicker_chat import chat_projects, memory, project_workflows as workflows


class ProjectWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(':memory:')
        self.addCleanup(self.db.close)
        with self.db:
            memory.install(self.db)
            self.project = chat_projects.create(self.db, dict(name='Synthetic', memory='private', files=[]))

    def proposal(self, workflow, **kwargs):
        return workflows.proposal(self.db, self.project, dict(project_revision=chat_projects.get(self.db, self.project)['revision'], workflow=workflow, **kwargs))

    def save(self, changes):
        with self.db:
            revision = chat_projects.get(self.db, self.project)['revision']
            for path, text in changes.items():
                chat_projects.change_files(self.db, self.project, dict(project_revision=revision, path=path, text=text), 'edit-file')
                revision += 1

    def test_binding_staleness_and_preserves_existing_document(self):
        with self.assertRaisesRegex(ValueError, 'First bind'):
            self.proposal('execplan')
        self.save(self.proposal('binding', repository='sample', revision='abc123', dirty='unknown'))
        self.save({'.flicker/EXECPLAN.md': 'Handwritten decision.\n'})
        change = self.proposal('execplan')
        self.assertTrue(change['.flicker/EXECPLAN.md'].startswith('Handwritten decision.\n'))
        self.assertIn('Revision (user supplied, not verified): "abc123"', change['.flicker/EXECPLAN.md'])
        self.save(change)
        entry = workflows.status(self.db, self.project)['templates'][0]
        self.assertFalse(entry['stale'])
        self.save(self.proposal('binding', repository='sample', revision='def456', dirty='modified'))
        self.assertTrue(workflows.status(self.db, self.project)['templates'][0]['stale'])
        self.assertIn('Handwritten decision.', self.proposal('execplan')['.flicker/EXECPLAN.md'])
        self.save({'src/example.txt': 'changed snapshot'})
        self.assertTrue(workflows.status(self.db, self.project)['snapshot_changed'])
        with self.assertRaisesRegex(ValueError, 'Managed project files changed'):
            self.proposal('context')

    def test_checkpoint_and_untrusted_metadata_do_not_trigger_recall(self):
        self.save(self.proposal('checkpoint'))
        self.save({workflows.BINDING: '{invalid', '.flicker/notes.md': 'zephyr uncommon secret'})
        self.assertIsNone(workflows.status(self.db, self.project)['binding'])
        self.assertEqual([], chat_projects.excerpts(self.db, self.project, 'zephyr uncommon secret'))
        row = chat_projects.read_file(self.db, self.project, dict(area='working', path='.flicker/notes.md'))
        self.assertEqual('zephyr uncommon secret', chat_projects.excerpts(self.db, self.project, 'zephyr', [row])[0]['text'])

    def test_revision_and_inputs_are_checked(self):
        with self.assertRaisesRegex(ValueError, 'Project changed'):
            workflows.proposal(self.db, self.project, dict(project_revision=0, workflow='checkpoint'))
        for revision in ('', 'a\nforged', 'x' * 241):
            with self.subTest(revision=revision), self.assertRaises(ValueError):
                self.proposal('binding', repository='sample', revision=revision, dirty='unknown')
        with self.assertRaises(ValueError):
            self.proposal('binding', repository='sample', revision='abc', dirty='verified')
