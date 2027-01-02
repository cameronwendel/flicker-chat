"""Managed file proposals are local, reviewable, and reversible only while fresh."""
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from flicker_chat import chat_projects, memory, project_previews, skill_proposals
from flicker_chat.budget import Budget
from flicker_chat.settings import Connection, Sessions


class ManagedEditTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(':memory:')
        self.addCleanup(self.db.close)
        with self.db:
            memory.install(self.db)
            self.project = chat_projects.create(self.db, {'name':'test', 'memory':'private', 'files':[
                {'area':'working','path':'a.txt','text':'old'},
                {'area':'working','path':'b.txt','text':'secret other file'}]})
            self.thread = memory.create(self.db)
            chat_projects.bind(self.db,self.thread,self.project)
        self.config = Connection('local','test-model',1234,Budget())
        self.server = SimpleNamespace(writer=threading.Lock(), sessions=Sessions(self.config),
                                      project_previews=project_previews.PreviewStore())
        self.session = 'a'*32
        self.data = dict(project=self.project, project_revision=1, thread=self.thread, session=self.session,
                         revision=self.config.revision, path='a.txt', task='change it')
        self.response = {'model':'test-model','choices':[{'finish_reason':'stop',
                         'message':{'role':'assistant','content':'new'}}]}

    def stage(self):
        with patch('flicker_chat.providers._request',return_value=self.response) as request:
            result = skill_proposals.stage(self.server,self.db,self.data,managed=True)
        body = request.call_args.args[4]
        self.assertNotIn('secret other file',str(body))
        self.assertNotIn('"skill"',str(body))
        self.assertNotIn('tools',body)
        return result

    def apply(self, preview):
        with self.db:
            return self.server.project_previews.apply(self.db,self.session,dict(project=self.project,
                thread=self.thread,preview=preview['preview'],digest=preview['digest'],approved=True),
                model_revision=self.config.revision)

    def test_proposal_approval_and_undo(self):
        preview = self.stage()
        self.assertEqual('old',chat_projects.read_file(self.db,self.project,{'area':'working','path':'a.txt'})['text'])
        self.assertIn('+new',preview['files'][0]['diff'])
        self.apply(preview)
        with self.db:
            result = self.server.project_previews.undo(self.db,self.session,dict(project=self.project,
                thread=self.thread,preview=preview['preview'],digest=preview['digest'],confirmed=True))
        self.assertEqual('undone',result['status'])
        self.assertEqual('old',chat_projects.read_file(self.db,self.project,{'area':'working','path':'a.txt'})['text'])
        with self.assertRaises(ValueError):
            self.server.project_previews.undo(self.db,self.session,dict(project=self.project,thread=self.thread,
                preview=preview['preview'],digest=preview['digest'],confirmed=True))

    def test_stale_approval_and_stale_undo_do_not_overwrite(self):
        preview = self.stage()
        with self.db:
            chat_projects._advance(self.db,self.project)
        with self.assertRaises(ValueError): self.apply(preview)
        self.data['project_revision'] = 2
        preview = self.stage()
        self.apply(preview)
        with self.db:
            chat_projects._advance(self.db,self.project)
        with self.assertRaises(ValueError):
            with self.db:
                self.server.project_previews.undo(self.db,self.session,dict(project=self.project,thread=self.thread,
                    preview=preview['preview'],digest=preview['digest'],confirmed=True))
        self.assertEqual('new',chat_projects.read_file(self.db,self.project,{'area':'working','path':'a.txt'})['text'])

    def test_hosted_or_nonworking_target_rejected(self):
        self.server.sessions = Sessions(Connection('offline'))
        self.data['revision'] = self.server.sessions.get(self.session).revision
        with patch('flicker_chat.providers._request') as request:
            with self.assertRaises(ValueError): skill_proposals.stage(self.server,self.db,self.data,managed=True)
            request.assert_not_called()
        self.server.sessions = Sessions(self.config)
        self.data.update(revision=self.config.revision,path='missing.txt')
        with patch('flicker_chat.providers._request') as request:
            with self.assertRaises(LookupError): skill_proposals.stage(self.server,self.db,self.data,managed=True)
            request.assert_not_called()

    def test_changed_model_or_thread_rejects_approval(self):
        preview = self.stage()
        with self.db, self.assertRaises(ValueError):
            self.server.project_previews.apply(self.db,self.session,dict(project=self.project,
                thread=self.thread,preview=preview['preview'],digest=preview['digest'],approved=True),
                model_revision='different')
        preview = self.stage()
        with self.db, self.assertRaises(ValueError):
            self.server.project_previews.apply(self.db,self.session,dict(project=self.project,
                thread='different',preview=preview['preview'],digest=preview['digest'],approved=True),
                model_revision=self.config.revision)
        self.assertEqual('old',chat_projects.read_file(self.db,self.project,{'area':'working','path':'a.txt'})['text'])

    def test_wrong_undo_token_does_not_consume_valid_undo(self):
        preview = self.stage()
        self.apply(preview)
        with self.assertRaises(ValueError):
            self.server.project_previews.undo(self.db,self.session,dict(project=self.project,thread=self.thread,
                preview='bad',digest=preview['digest'],confirmed=True))
        with self.db:
            result = self.server.project_previews.undo(self.db,self.session,dict(project=self.project,thread=self.thread,
                preview=preview['preview'],digest=preview['digest'],confirmed=True))
        self.assertEqual('undone',result['status'])
