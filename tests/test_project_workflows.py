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
        updated = self.proposal('execplan')['.flicker/EXECPLAN.md']
        self.assertTrue(updated.startswith(change['.flicker/EXECPLAN.md']))
        self.assertEqual(0, updated.count('## Goal'))
        self.assertIn('## Repository revision checkpoint', updated)
        self.save({'.flicker/EXECPLAN.md': updated})
        self.assertFalse(workflows.status(self.db, self.project)['templates'][0]['stale'])
        self.save({'src/example.txt': 'changed snapshot'})
        self.assertTrue(workflows.status(self.db, self.project)['snapshot_changed'])
        with self.assertRaisesRegex(ValueError, 'Managed project files changed'):
            self.proposal('context')

    def test_generated_template_revision_adds_checkpoint_not_second_scaffold(self):
        self.save(self.proposal('binding', repository='sample', revision='abc', dirty='clean'))
        initial = self.proposal('execplan')['.flicker/EXECPLAN.md']
        self.assertEqual(1, initial.count('## Goal'))
        self.save({'.flicker/EXECPLAN.md': initial + '\nUser-authored decision.\n'})
        self.save(self.proposal('binding', repository='sample', revision='def', dirty='modified'))
        updated = self.proposal('execplan')['.flicker/EXECPLAN.md']
        self.assertTrue(updated.startswith(initial + '\nUser-authored decision.\n'))
        self.assertEqual(1, updated.count('## Goal'))
        self.assertIn('## Repository revision checkpoint', updated)

    def test_old_files_keep_recall_and_only_opted_in_working_files_are_excluded(self):
        self.save({workflows.BINDING: '{invalid quasar',
                   '.flicker/notes.md': 'zephyr uncommon secret',
                   '.flicker/EXECPLAN.md': 'legacy aurora decision'})
        self.assertIsNone(workflows.status(self.db, self.project)['binding'])
        self.assertEqual('.flicker/notes.md', chat_projects.excerpts(self.db, self.project, 'zephyr uncommon secret')[0]['path'])
        self.assertEqual('.flicker/EXECPLAN.md', chat_projects.excerpts(self.db, self.project, 'aurora decision')[0]['path'])
        with self.db:
            revision = chat_projects.get(self.db, self.project)['revision']
            chat_projects.change_files(self.db, self.project, dict(project_revision=revision, files=[
                dict(area='reference', path='.flicker/EXECPLAN.md', text='legacy nebula citation')]), 'add-files')
        self.assertEqual('reference', chat_projects.excerpts(self.db, self.project, 'nebula citation')[0]['area'])
        self.save(self.proposal('checkpoint'))
        self.assertEqual([], chat_projects.excerpts(self.db, self.project, 'Current state Next steps Decisions blockers'))
        row = chat_projects.read_file(self.db, self.project, dict(area='working', path=workflows.TEMPLATES['checkpoint'][0]))
        self.assertEqual(row['path'], chat_projects.excerpts(self.db, self.project, 'state', [row])[0]['path'])

    def test_unmanaged_binding_cannot_be_overwritten(self):
        for text in ('{invalid', '{"repository":"user document"}',
                     '{"format":"unknown","repository":"legacy"}'):
            with self.subTest(text=text):
                self.save({workflows.BINDING: text})
                with self.assertRaisesRegex(ValueError, 'unrecognized file'):
                    self.proposal('binding', repository='sample', revision='abc', dirty='unknown')
                self.assertEqual(text, chat_projects.read_file(self.db, self.project,
                                 dict(area='working', path=workflows.BINDING))['text'])

    def test_unrelated_dot_flicker_files_are_in_snapshot(self):
        self.save({'.flicker/notes.md': 'one'})
        self.save(self.proposal('binding', repository='sample', revision='abc', dirty='clean'))
        self.assertFalse(workflows.status(self.db, self.project)['snapshot_changed'])
        self.save({'.flicker/notes.md': 'two'})
        self.assertTrue(workflows.status(self.db, self.project)['snapshot_changed'])
        with self.assertRaisesRegex(ValueError, 'Managed project files changed'):
            self.proposal('execplan')

    def test_revision_and_inputs_are_checked(self):
        with self.assertRaisesRegex(ValueError, 'Project changed'):
            workflows.proposal(self.db, self.project, dict(project_revision=0, workflow='checkpoint'))
        for revision in ('', 'a\nforged', 'x' * 241):
            with self.subTest(revision=revision), self.assertRaises(ValueError):
                self.proposal('binding', repository='sample', revision=revision, dirty='unknown')
        with self.assertRaises(ValueError):
            self.proposal('binding', repository='sample', revision='abc', dirty='verified')
