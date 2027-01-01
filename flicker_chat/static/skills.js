"use strict";
// Directory handles stay in this tab and are never sent to the server.
let skillRoot = null, skillCatalog = [], skillGeneration = 0;
const skillEncoder = new TextEncoder();
async function skillHash(text) {
  return [...new Uint8Array(await crypto.subtle.digest('SHA-256', skillEncoder.encode(text)))]
    .map(byte => byte.toString(16).padStart(2,'0')).join('');
}
async function scanSkillFolder(root) {
  const found = []; let count = 0;
  async function walk(dir, prefix, depth) {
    if (depth > 8) throw new Error('Skill folder nesting exceeds eight levels.');
    for await (const entry of dir.values()) {
      if (++count > 512) throw new Error('Skill folder has more than 512 entries.');
      const path = prefix ? prefix + '/' + entry.name : entry.name;
      if (skillEncoder.encode(path).length > 1024 || /[\x00-\x1f\x7f\\:]/.test(path) ||
          path.split('/').some(p => !p || p === '.' || p === '..')) throw new Error('Invalid skill path.');
      if (entry.kind === 'directory') await walk(entry, path, depth + 1);
      else if (entry.kind === 'file' && entry.name === 'SKILL.md') {
        const parts = path.split('/');
        if (parts.length < 2 || !/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/.test(parts.at(-2))) continue;
        const file = await entry.getFile();
        if (!file.size || file.size > 32768) throw new Error('A SKILL.md is empty or exceeds 32 KiB.');
        const bytes = await file.arrayBuffer();
        const text = new TextDecoder('utf-8', {fatal:true}).decode(bytes);
        if (text.includes('\0')) throw new Error('A SKILL.md contains invalid text.');
        found.push({origin:path, name:parts.at(-2), content:text, sha256:await skillHash(text)});
        if (found.length > 64) throw new Error('Choose a folder with at most 64 skills.');
      }
    }
  }
  await walk(root, root.name, 0);
  found.sort((a,b) => a.origin < b.origin ? -1 : a.origin > b.origin ? 1 : 0);
  return found;
}
async function catalogDigest(catalog) {
  return skillHash(JSON.stringify(catalog.map(({origin,sha256}) => [origin,sha256])));
}
async function chooseSkillFolder() {
  ++skillGeneration; skillRoot = null; skillCatalog = [];
  try {
    if (!window.showDirectoryPicker) throw new Error('This browser cannot select a refreshable skill folder. Use a browser supporting the File System Access API.');
    const root = await window.showDirectoryPicker({mode:'read'});
    const catalog = await scanSkillFolder(root);
    skillRoot = root; skillCatalog = catalog;
    popup('Skill folder selected', el('p','',`${catalog.length} skills found. Use /skill-name followed by a task in a project chat. Only selected SKILL.md files are read; links and scripts are never opened.`),
      ...catalog.map(item => el('p','subtle',`/${item.name} · ${item.origin} · SHA-256 ${item.sha256}`)));
  } catch (err) { if (err.name !== 'AbortError') popup('Skill folder unavailable',el('p','',err.message)); }
}
async function invokeSkill(raw) {
  const match = /^\s*\/([a-zA-Z0-9][a-zA-Z0-9_-]{0,63})\s+([\s\S]*\S)\s*$/.exec(raw);
  if (!state.project || !state.current || !skillRoot || !match) {
    $('error').textContent = 'Open a project chat, choose a skill folder in Project, then enter /skill-name followed by a task.'; return;
  }
  const generation = skillGeneration, thread = state.current, project = {...state.project}, revision = state.connection.revision;
  const panel = el('section','projectPanel'), status = projectStatus();
  const origins = el('select'), targets = el('select');
  const originLabel = el('label','','Skill origin and pinned SHA-256'); originLabel.append(origins);
  const targetLabel = el('label','','Working file to edit'); targetLabel.append(targets);
  const actions = el('div','projectActions');
  panel.append(el('p','subtle','This sends only the task, selected skill text, and selected working file to the configured local model. It does not run scripts or tests.'), originLabel,targetLabel,actions);
  projectActionTitle('Review skill proposal', panel, status);
  let pending = null;
  async function cancelPending() {
    if (!pending) return;
    const p = pending; pending = null;
    try { await api('projects-preview-cancel', {project:project.id, preview:p.preview, digest:p.digest, binding:p.binding}); } catch (_) {}
  }
  const onClose = () => { dialog.removeEventListener('close', onClose); cancelPending(); };
  dialog.addEventListener('close', onClose);
  function stillCurrent() { return generation === skillGeneration && state.current === thread && state.project?.id === project.id && state.project.revision === project.revision && state.connection.revision === revision && input.value === raw && panel.isConnected && dialog.open; }
  try {
    const fresh = await scanSkillFolder(skillRoot);
    const catalog = await catalogDigest(fresh);
    if (catalog !== await catalogDigest(skillCatalog) || !stillCurrent()) throw new Error('Skill catalog changed. Choose the folder again.');
    for (const item of fresh.filter(x => x.name === match[1])) {
      const opt = el('option','',`${item.origin} · SHA-256 ${item.sha256}`); opt.value = item.origin; origins.append(opt);
    }
    if (!origins.options.length) throw new Error('No selected skill has that slash name.');
    const detail = await api('projects-detail',{project:project.id});
    if (detail.project.revision !== project.revision || !stillCurrent()) throw new Error('Project or input changed. Reopen the project.');
    for (const f of detail.files.filter(x => x.area === 'working')) {
      const opt = el('option','',f.path); opt.value = f.path; targets.append(opt);
    }
    if (!targets.options.length) throw new Error('Add a text file to the Working folder first.');
    const run = buttonAction('Generate proposal', async () => {
      run.disabled = true; origins.disabled = targets.disabled = true; status.textContent = 'Requesting one local proposal…';
      try {
        const item = fresh.find(x => x.origin === origins.value);
        pending = await api('projects-skill-propose', {project:project.id, project_revision:project.revision,
          path:targets.value, task:match[2], catalog, skill:{origin:item.origin, content:item.content, sha256:item.sha256}});
        if (!stillCurrent() || catalog !== await catalogDigest(await scanSkillFolder(skillRoot))) throw new Error('Input or skill catalog changed. Proposal cancelled.');
        status.textContent = 'Pending approval. No tests ran.';
        const preview = pending;
        const diff = el('pre','projectFileText',preview.files.map(f => f.diff).join('\n'));
        const apply = buttonAction('Approve and apply', async () => {
          apply.disabled = true;
          try {
            if (!stillCurrent() || catalog !== await catalogDigest(await scanSkillFolder(skillRoot))) throw new Error('Input or skill catalog changed. Proposal cancelled.');
            const result = await api('projects-preview-apply', {project:project.id, preview:preview.preview,
              digest:preview.digest, binding:preview.binding, approved:true});
            pending = null; state.project.revision = result.project.revision;
            status.textContent = `Applied. Checks: ${result.receipt.checks.join(', ') || 'none'}. Tests run: 0.`;
            actions.replaceChildren(); input.value = ''; diff.setAttribute('aria-label','Applied diff');
          } catch (err) { await cancelPending(); status.textContent = err.message; actions.replaceChildren(); }
        },'correct');
        const cancel = buttonAction('Cancel proposal', async () => { await cancelPending(); status.textContent = 'Cancelled. No changes applied.'; actions.replaceChildren(); });
        actions.replaceChildren(apply,cancel);
        panel.append(el('p','subtle',`Target: ${targets.value} · Skill: ${item.origin} · SHA-256 ${item.sha256}`),diff);
      } catch (err) { await cancelPending(); status.textContent = err.message; }
    },'correct');
    actions.append(run);
  } catch (err) { status.textContent = err.message; }
}
