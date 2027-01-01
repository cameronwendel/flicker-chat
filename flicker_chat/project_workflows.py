"""Opt-in workflow documents for browser-managed project copies only.

Repository identity and revision are user assertions, never verified Git metadata.
"""
import json
import re

from . import chat_projects

BINDING = '.flicker/repository.json'
_BINDING_FORMAT = 'flicker-workflow-binding-v1'
_CHECKPOINT_MARKER = '<!-- flicker-workflow-checkpoint: v1 -->'
TEMPLATES = {
    'execplan': ('.flicker/EXECPLAN.md', 'ExecPlan', '## Goal\n\n## Progress\n\n## Decisions\n\n## Steps\n\n## Validation\n\n## Recovery\n'),
    'context': ('.flicker/REPO_CONTEXT.md', 'Repository context', '## Purpose\n\n## Current state\n\n## Decisions\n\n## Validation and open questions\n'),
    'checkpoint': ('.flicker/CHECKPOINT.md', 'Project checkpoint', '## Current state\n\n## Next steps\n\n## Decisions and blockers\n'),
}
_MARKER = re.compile(r'^<!-- flicker-repository-revision: ([a-f0-9]{64}) -->$', re.M)


def _field(value, label):
    if not isinstance(value, str) or not value.strip() or len(value.encode('utf-8')) > 240 or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f'Enter a single-line {label} of at most 240 UTF-8 bytes.')
    return value.strip()


def _read(db, project, path):
    row = db.execute("SELECT text FROM project_files WHERE project=? AND area='working' AND path=?", (project, path)).fetchone()
    return row['text'] if row else None


def _parse_binding(text):
    """Recognize the versioned format; all contents remain untrusted."""
    if text is None:
        return None
    try:
        item = json.loads(text)
        if (type(item) is not dict or set(item) != {'format', 'repository', 'revision', 'dirty', 'snapshot_sha256'}
                or item['format'] != _BINDING_FORMAT):
            return None
        repository = _field(item['repository'], 'repository label')
        revision = _field(item['revision'], 'repository revision')
        if item['dirty'] not in ('clean', 'modified', 'unknown'):
            return None
        if not isinstance(item['snapshot_sha256'], str) or not re.fullmatch(r'[a-f0-9]{64}', item['snapshot_sha256']):
            return None
        return dict(repository=repository, revision=revision, dirty=item['dirty'], snapshot_sha256=item['snapshot_sha256'])
    except (ValueError, TypeError, KeyError):
        return None


def binding(db, project):
    return _parse_binding(_read(db, project, BINDING))


def is_workflow_file(area, path, text):
    """Only explicitly opted-in working documents are omitted from auto recall."""
    if area != 'working':
        return False
    if path == BINDING:
        return _parse_binding(text) is not None
    if path == TEMPLATES['checkpoint'][0]:
        return _CHECKPOINT_MARKER in text.splitlines()
    if path in (TEMPLATES['execplan'][0], TEMPLATES['context'][0]):
        return bool(_MARKER.search(text))
    return False


def _fingerprint(item):
    import hashlib
    return hashlib.sha256(json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _snapshot(db, project):
    # Fingerprint selected managed copies, never inspect the host filesystem.
    rows = [(row['area'], row['path'], row['sha256']) for row in chat_projects.files(db, project)
            if not (row['area'] == 'working' and row['path'] in {BINDING, *(entry[0] for entry in TEMPLATES.values())})]
    import hashlib
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def status(db, project):
    chat_projects.get(db, project)
    current = binding(db, project)
    changed = current is not None and current['snapshot_sha256'] != _snapshot(db, project)
    entries = []
    for kind, (path, label, _) in TEMPLATES.items():
        text = _read(db, project, path)
        markers = _MARKER.findall(text or '')
        stale = None
        if text is not None and kind != 'checkpoint':
            stale = current is None or changed or not markers or markers[-1] != _fingerprint(current)
        entries.append(dict(kind=kind, path=path, label=label, exists=text is not None, stale=stale))
    return dict(binding=current, snapshot_changed=changed, templates=entries)


def proposal(db, project, data):
    """Prepare bounded file replacements for the shared reviewed-edit flow."""
    chat_projects.check_revision(db, project, data.get('project_revision'))
    action = data.get('workflow')
    if action == 'binding':
        existing = _read(db, project, BINDING)
        if existing is not None and _parse_binding(existing) is None:
            raise ValueError('The repository metadata path contains an unrecognized file. Move or rename it before binding.')
        item = dict(format=_BINDING_FORMAT, repository=_field(data.get('repository'), 'repository label'),
                    revision=_field(data.get('revision'), 'repository revision'), dirty=data.get('dirty'),
                    snapshot_sha256=_snapshot(db, project))
        if item['dirty'] not in ('clean', 'modified', 'unknown'):
            raise ValueError('Choose the user-reported working tree status.')
        return {BINDING: json.dumps(item, ensure_ascii=False, indent=2) + '\n'}
    if action not in TEMPLATES:
        raise ValueError('Choose a workflow document.')
    path, title, sections = TEMPLATES[action]
    current = binding(db, project)
    if action != 'checkpoint' and current is None:
        raise ValueError('First bind this project to a user-supplied repository revision.')
    if action != 'checkpoint' and current['snapshot_sha256'] != _snapshot(db, project):
        raise ValueError('Managed project files changed. Update the repository binding before preparing a template.')
    existing = _read(db, project, path) or ''
    stamp = ''
    if current and action != 'checkpoint':
        # JSON quoting keeps untrusted labels on one Markdown line.
        stamp = ('<!-- flicker-repository-revision: ' + _fingerprint(current) + ' -->\n'
                 + 'Repository (user supplied, not verified): ' + json.dumps(current['repository'], ensure_ascii=False) + '\n'
                 + 'Revision (user supplied, not verified): ' + json.dumps(current['revision'], ensure_ascii=False) + '\n'
                 + 'Working tree (user reported, not verified): ' + current['dirty'] + '\n\n')
    if existing and action != 'checkpoint':
        # A revision checkpoint does not imply prior notes were reviewed or updated.
        addition = '## Repository revision checkpoint\n\n' + stamp
    else:
        addition = '# ' + title + '\n\n' + (_CHECKPOINT_MARKER + '\n\n' if action == 'checkpoint' else stamp) + sections
    return {path: existing + ('\n\n' if existing and not existing.endswith('\n\n') else '') + addition}
