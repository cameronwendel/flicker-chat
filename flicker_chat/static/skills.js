"use strict";

// Folder handles and file text stay in this tab until a skill is invoked.
let skillSelection = null;
const skillEncoder = new TextEncoder();
const skillCommand = /^\s*\/([a-zA-Z0-9][a-zA-Z0-9_-]{0,63})\s+([\s\S]*\S)\s*$/;
const skillName = /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/;

async function skillHash(text) {
  return [...new Uint8Array(await crypto.subtle.digest('SHA-256', skillEncoder.encode(text)))]
    .map(byte => byte.toString(16).padStart(2,'0')).join('');
}

function matchesSkillCommand(text) {
  const command = skillCommand.exec(text);
  return !!(state.project && command && skillSelection?.catalog.some(skill => skill.name === command[1]));
}

function skillPath(path) {
  const parts = path.split('/');
  if (parts.length > 10 || skillEncoder.encode(path).length > 1024 || /[\x00-\x1f\x7f\\:]/.test(path) ||
      parts.some(part => !part || part === '.' || part === '..')) throw new Error('Invalid skill path or nesting.');
  return parts;
}

async function addSkill(catalog, path, file) {
  const parts = skillPath(path);
  if (parts.at(-1) !== 'SKILL.md' || parts.length < 2 || !skillName.test(parts.at(-2))) return;
  if (catalog.length >= 64) throw new Error('Choose a folder with at most 64 skills.');
  if (!file.size || file.size > 32768) throw new Error('A SKILL.md is empty or exceeds 32 KiB.');
  const text = new TextDecoder('utf-8', {fatal:true, ignoreBOM:true}).decode(await file.arrayBuffer());
  if (text.includes('\0')) throw new Error('A SKILL.md contains invalid text.');
  catalog.push({origin:path, name:parts.at(-2), content:text, sha256:await skillHash(text)});
}

function orderedSkills(catalog) {
  catalog.sort((a,b) => a.origin < b.origin ? -1 : a.origin > b.origin ? 1 : 0);
  if (new Set(catalog.map(skill => skill.origin)).size !== catalog.length) throw new Error('Duplicate skill origin.');
  return catalog;
}

async function scanSkillFolder(root) {
  const found = [];
  let count = 0;
  async function walk(dir, prefix, depth) {
    if (depth > 8) throw new Error('Skill folder nesting exceeds eight levels.');
    for await (const entry of dir.values()) {
      if (++count > 512) throw new Error('Skill folder has more than 512 entries.');
      const path = prefix + '/' + entry.name;
      skillPath(path);
      if (entry.kind === 'directory') await walk(entry, path, depth + 1);
      else if (entry.kind === 'file' && entry.name === 'SKILL.md') await addSkill(found, path, await entry.getFile());
    }
  }
  await walk(root, root.name, 0);
  return orderedSkills(found);
}

async function scanSkillFiles(files) {
  if (files.length > 512) throw new Error('Skill folder has more than 512 files.');
  const found = [];
  for (const file of files) {
    if (file.name === 'SKILL.md') await addSkill(found, file.webkitRelativePath, file);
  }
  return orderedSkills(found);
}

async function catalogDigest(catalog) {
  return skillHash(JSON.stringify(catalog.map(({origin,sha256}) => [origin,sha256])));
}

function skillFolderInput(labelText) {
  const label = el('label','projectFileInput',labelText);
  const picker = el('input');
  picker.type = 'file';
  picker.setAttribute('webkitdirectory','');
  label.append(picker);
  return {label,picker};
}

function showSkillCatalog(root, catalog) {
  skillSelection = {root,catalog};
  popup('Skill folder selected', el('p','',`${catalog.length} skills found. Enter /skill-name followed by a task in a project chat.`),
    ...catalog.map(item => el('p','subtle',`/${item.name} · ${item.origin} · SHA-256 ${item.sha256}`)));
}

async function chooseSkillFolder() {
  skillSelection = null;
  if (!window.showDirectoryPicker) {
    const {label,picker} = skillFolderInput('Select a skill folder');
    const status = projectStatus();
    popup('Choose skill folder', el('p','subtle','The browser reads SKILL.md files from this folder. You will reselect it before requesting a proposal and before applying one.'), label,status);
    picker.onchange = async () => {
      try {
        const catalog = await scanSkillFiles([...picker.files]);
        if (label.isConnected && dialog.open) showSkillCatalog(null,catalog);
      } catch (err) { status.textContent = err.message; }
    };
    return;
  }
  try {
    const root = await window.showDirectoryPicker({mode:'read'});
    const catalog = await scanSkillFolder(root);
    showSkillCatalog(root,catalog);
  } catch (err) {
    if (err.name !== 'AbortError') popup('Skill folder unavailable',el('p','',err.message));
  }
}

async function invokeSkill(raw) {
  const command = skillCommand.exec(raw);
  const selection = skillSelection;
  if (!state.project || !state.current || !selection || !command) return;
  const thread = state.current, project = {...state.project}, revision = state.connection.revision;
  const panel = el('section','projectPanel'), status = projectStatus();
  const origins = el('select'), targets = el('select');
  const originLabel = el('label','','Skill origin reported by the browser');
  const pin = el('p','subtle');
  pin.id = 'skillRevision';
  origins.setAttribute('aria-describedby',pin.id);
  const targetLabel = el('label','','Working file to edit');
  originLabel.append(origins);
  targetLabel.append(targets);
  const actions = el('div','projectActions');
  const {label,picker} = skillFolderInput('Reselect the skill folder');
  panel.append(el('p','subtle','Send the task, selected skill and working file to the configured local model. It will propose a change for review.'), originLabel,pin,targetLabel);
  if (!selection.root) {
    panel.append(el('p','subtle','Reselect the same folder just before you generate and apply a proposal.'), label);
  }
  panel.append(actions);
  projectActionTitle('Review skill proposal', panel, status);

  let pending = null;
  async function cancelPending() {
    if (!pending) return;
    const p = pending;
    pending = null;
    try { await api('projects-preview-cancel', {project:project.id, preview:p.preview, digest:p.digest}); } catch (_) {}
  }
  dialog.addEventListener('close', cancelPending, {once:true});
  function stillCurrent() {
    return selection === skillSelection && state.current === thread && state.project?.id === project.id &&
      state.project.revision === project.revision && state.connection.revision === revision &&
      input.value === raw && panel.isConnected && dialog.open;
  }

  try {
    const catalog = await catalogDigest(selection.catalog);
    async function refreshCatalog() {
      if (!stillCurrent()) throw new Error('Project, model or task changed. Open a new proposal.');
      const fresh = selection.root ? await scanSkillFolder(selection.root) : await scanSkillFiles([...picker.files]);
      if (!selection.root) picker.value = '';
      if (catalog !== await catalogDigest(fresh)) throw new Error('Select the same unchanged skill folder.');
      if (!stillCurrent()) throw new Error('Project, model or task changed. Open a new proposal.');
      return fresh;
    }
    const matchingSkills = selection.catalog.filter(skill => skill.name === command[1]);
    for (const item of matchingSkills) origins.add(new Option(item.origin, item.origin));
    if (!origins.options.length) throw new Error('No selected skill has that slash name.');
    function showPin() { pin.textContent = 'Pinned SHA-256 ' + matchingSkills[origins.selectedIndex].sha256; }
    origins.onchange = showPin;
    showPin();
    const detail = await api('projects-detail',{project:project.id});
    if (detail.project.revision !== project.revision || !stillCurrent()) throw new Error('Project or input changed. Reopen the project.');
    for (const file of detail.files.filter(file => file.area === 'working')) {
      targets.add(new Option(file.path, file.path));
    }
    if (!targets.options.length) throw new Error('Add a text file to the Working folder first.');
    const run = buttonAction('Generate proposal', async () => {
      run.disabled = origins.disabled = targets.disabled = true;
      status.textContent = 'Checking the skill and selected file…';
      try {
        const fresh = await refreshCatalog();
        const item = fresh.find(skill => skill.origin === origins.value);
        const target = targets.value;
        if (!stillCurrent()) throw new Error('Project, model or task changed. Open a new proposal.');
        status.textContent = 'Requesting one local proposal…';
        pending = await api('projects-skill-propose', {
          project:project.id, project_revision:project.revision, thread, revision, path:target, task:command[2], catalog,
          skill:{origin:item.origin, content:item.content, sha256:item.sha256},
        });
        if (selection.root) await refreshCatalog();
        if (!stillCurrent()) throw new Error('Proposal cancelled because the input changed.');
        status.textContent = 'Pending approval. Tests run: 0.';
        const preview = pending;
        const diff = el('pre','projectFileText',preview.files.map(file => file.diff).join('\n'));
        const apply = buttonAction('Approve and apply', async () => {
          apply.disabled = true;
          try {
            await refreshCatalog();
            if (!stillCurrent() || pending !== preview) throw new Error('This proposal is no longer active.');
            const result = await api('projects-preview-apply', {project:project.id, preview:preview.preview,
              digest:preview.digest, binding:preview.binding, thread, approved:true});
            pending = null;
            if (state.project?.id === project.id) {
              state.project.revision = result.project.revision;
              projectAttachments = [];
            }
            status.textContent = `Applied. Checks: ${result.receipt.checks.join(', ')}. Tests run: 0.`;
            actions.replaceChildren();
            if (input.value === raw) input.value = '';
            diff.setAttribute('aria-label','Applied diff');
          } catch (err) {
            await cancelPending();
            status.textContent = err.message;
            actions.replaceChildren();
          }
        },'correct');
        const cancel = buttonAction('Cancel proposal', async () => {
          await cancelPending();
          status.textContent = 'Cancelled. No changes applied.';
          actions.replaceChildren();
        });
        actions.replaceChildren(apply,cancel);
        panel.insertBefore(el('p','subtle',`Target: ${target} · Browser-reported skill origin: ${item.origin} · SHA-256 ${item.sha256}`),actions);
        panel.insertBefore(diff,actions);
        if (!selection.root) picker.focus();
        else apply.focus();
      } catch (err) {
        await cancelPending();
        status.textContent = err.message;
        run.disabled = origins.disabled = targets.disabled = false;
      }
    },'correct');
    actions.append(run);
    focusFirstDialogControl(true);
  } catch (err) { status.textContent = err.message; }
}
