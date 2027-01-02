"use strict";

// Only the selected browser files are read. Their names are archive paths.
function projectActionTitle(title, panel, status) {
  panel.append(status);
  popup(title, panel);
}

function projectStatus() {
  const status = el('p', 'projectStatus');
  status.setAttribute('role', 'status');
  return status;
}

function buttonAction(label, action, style = 'chip') {
  const control = button(style, action, label);
  control.type = 'button';
  return control;
}

function projectPopup() {
  if (busy || state.agent_mode) return;
  closeDrawer();
  const panel = el('section', 'projectPanel');
  const status = projectStatus();
  const list = el('div', 'projectList');
  panel.append(buttonAction('New project', () => projectSettings(), 'correct'), list);
  projectActionTitle('Projects', panel, status);
  status.textContent = 'Loading projects…';
  api('projects-list').then(({projects}) => {
    if (!panel.isConnected) return;
    status.textContent = '';
    for (const project of projects) {
      const open = button('result', () => openProject(project.id),
        el('strong', '', project.name),
        el('span', 'subtle', project.chats + (project.chats === 1 ? ' chat · ' : ' chats · ') +
          (project.memory === 'private' ? 'Project-only recall' : 'Personal recall on local models')));
      list.append(open);
    }
    if (!projects.length) list.append(el('p','subtle','Create a project to keep its chats and files together.'));
  }).catch(err => { status.textContent = err.message; });
}

function openProject(id, thread = null) {
  dialog.close();
  return load('state', {thread, open_project:id});
}

function projectSettings(current = null) {
  const panel = el('form','projectPanel');
  const status = projectStatus();
  const nameLabel = el('label','','Project name'), name = el('input');
  name.required = true; name.maxLength = 120; name.value = current?.name || '';
  nameLabel.append(name);
  const instructionsLabel = el('label','','Project instructions (optional)');
  const instructions = el('textarea'); instructions.rows = 4; instructions.maxLength = 1536;
  instructions.value = current?.instructions || '';
  instructions.placeholder = 'Conventions, constraints, or the response format you prefer';
  instructionsLabel.append(instructions);
  const modeLabel = el('label','','Memory scope'), mode = el('select');
  mode.append(new Option('Project only', 'private'), new Option('Project and personal chats on local models', 'personal'));
  mode.value = current?.memory || 'private'; modeLabel.append(mode);
  const confirmLabel = el('label');
  const personalConfirm = el('input'); personalConfirm.type = 'checkbox';
  confirmLabel.append(personalConfirm, document.createTextNode(' I understand relevant personal chats may be recalled in this project on local models.'));
  function updateConfirmation() {
    confirmLabel.hidden = mode.value !== 'personal' || current?.memory === 'personal';
    if (confirmLabel.hidden) personalConfirm.checked = false;
  }
  mode.onchange = updateConfirmation; updateConfirmation();
  panel.append(nameLabel, modeLabel,
    el('p','subtle','All chats in this project can recall relevant project turns. Other projects are excluded. Personal recall is optional and stays local.'),
    confirmLabel,
    instructionsLabel,
    el('p','subtle','Instructions and relevant excerpts are included when you send a message. Your selected provider can receive them.'));
  const picker = current ? null : projectFilePicker();
  if (picker) panel.append(picker.view);
  const actions = el('div','projectActions');
  actions.append(buttonAction('Back', current ? () => projectDetail(current.id) : projectPopup));
  const save = el('button','correct',current ? 'Save project settings' : 'Create project');
  save.type = 'submit'; actions.append(save); panel.append(actions);
  panel.onsubmit = async event => {
    event.preventDefault();
    if (save.disabled || picker?.pending) return;
    save.disabled = true;
    status.textContent = '';
    try {
      const settings = {name:name.value.trim(), instructions:instructions.value.trim(), memory:mode.value,
        personal_confirmed:personalConfirm.checked};
      if (current) {
        await api('projects-settings', {...settings, project:current.id, project_revision:current.revision});
        if (state.project?.id === current.id) await load('state');
        if (panel.isConnected && dialog.open) projectDetail(current.id);
      } else {
        const created = await api('projects-create', {...settings, files:picker.files});
        if (panel.isConnected && dialog.open) await openProject(created.project, created.thread);
      }
    } catch (err) {
      status.textContent = err.message; save.disabled = false;
    }
  };
  projectActionTitle(current ? 'Project settings' : 'New project', panel, status);
}

const MAX_PROJECT_FILES = 80;
const MAX_PROJECT_FILE = 64 * 1024;
const MAX_PROJECT_TEXT = 512 * 1024;
const IGNORED_FOLDER = /^(?:\.git|\.svn|\.hg|\.data|\.aws|\.ssh|node_modules|\.venv|__pycache__)$/i;
const IGNORED_FILE = /^(?:\.DS_Store|\.env(?:\..*)?|id_(?:rsa|ed25519|ecdsa|dsa).*|.*\.(?:pem|key))$/i;

async function droppedEntries(transfer) {
  const entries = [...transfer.items].filter(item => item.kind === 'file').map(item => ({
    entry:item.webkitGetAsEntry?.(), file:item.getAsFile(),
  }));
  if (entries.length === 0) return [...transfer.files].map(file => ({file, path:file.name}));
  const files = [];
  let visited = 0;
  async function walk(entry, directory, depth) {
    if (++visited > 600 || depth > 20) throw new Error('Select a smaller folder or choose individual files.');
    if (entry.isDirectory && !IGNORED_FOLDER.test(entry.name)) {
      const reader = entry.createReader();
      while (true) {
        const rows = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
        if (!rows.length) break;
        for (const row of rows) await walk(row, directory + entry.name + '/', depth + 1);
      }
    } else if (entry.isFile && !IGNORED_FILE.test(entry.name)) {
      const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
      files.push({file, path:directory + entry.name});
      if (files.length > MAX_PROJECT_FILES) throw new Error('Select up to 80 files at a time.');
    }
  }
  for (const {entry, file} of entries) {
    if (entry?.isDirectory) await walk(entry, '', 0);
    else if (file) files.push({file, path:file.name});
    else if (entry) await walk(entry, '', 0);
  }
  return files;
}

function projectFilePicker() {
  const view = el('fieldset','projectPicker');
  const areaLabel = el('label','','Save selected files in'), area = el('select');
  area.append(new Option('Reference files', 'reference'), new Option('Working folder', 'working'));
  areaLabel.append(area);
  const files = [], staged = el('ul','projectStaged'), status = projectStatus();
  let pending = false;
  function picker(label, folder = false) {
    const field = el('label','projectFileInput',label), input = el('input');
    input.type = 'file'; input.multiple = true;
    if (folder) input.setAttribute('webkitdirectory','');
    field.append(input);
    input.onchange = () => {
      const selected = [...input.files].map(file => ({file, path:file.webkitRelativePath || file.name}));
      input.value = '';
      stage(Promise.resolve(selected), area.value);
    };
    return field;
  }
  function showFiles() {
    staged.replaceChildren(...files.map((file, index) => {
      const item = el('li','',file.path + (file.area === 'working' ? ' · Working' : ' · Reference'));
      const remove = buttonAction('Remove', () => {
        files.splice(index, 1);
        showFiles();
        area.focus();
      });
      remove.setAttribute('aria-label', 'Remove staged file ' + file.path);
      item.append(remove);
      return item;
    }));
  }
  async function stage(entries, target) {
    if (pending) { entries.catch(() => {}); return; }
    pending = true;
    status.textContent = 'Reading selected files…';
    try {
      let skipped = 0;
      const chosen = await entries;
      if (chosen.length > 600) throw new Error('Select a smaller folder or choose individual files.');
      const accepted = [];
      let size = files.reduce((sum, file) => sum + new TextEncoder().encode(file.text).length, 0);
      for (const {file, path} of chosen) {
        if (file.size > MAX_PROJECT_FILE || path.split('/').some((part,i,parts) =>
          i === parts.length - 1 ? IGNORED_FILE.test(part) : IGNORED_FOLDER.test(part))) {
          skipped += 1; continue;
        }
        let text;
        try { text = new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer()); }
        catch (_) { skipped += 1; continue; }
        if (text.includes('\0') || [...files,...accepted].some(f => f.area === target && f.path === path)) {
          skipped += 1; continue;
        }
        size += file.size;
        if (size > MAX_PROJECT_TEXT || files.length + accepted.length >= MAX_PROJECT_FILES)
          throw new Error('Choose up to 80 files and 512 KB of text per project.');
        accepted.push({area:target, path, text});
      }
      files.push(...accepted); showFiles();
      status.textContent = accepted.length + ' added to selection.' +
        (skipped ? ' Skipped ' + skipped + ' duplicate, excluded, oversized or non-text files.' : '');
    } catch (err) {
      status.textContent = err.message || 'Could not read those files.';
    } finally {
      pending = false;
    }
  }
  const drop = el('div','projectDrop');
  drop.append(el('p','','Drop files or folders here'), picker('Choose files'), picker('Choose a folder', true));
  drop.ondragover = event => { event.preventDefault(); drop.classList.add('dragging'); };
  drop.ondragleave = event => { if (!drop.contains(event.relatedTarget)) drop.classList.remove('dragging'); };
  drop.ondrop = event => {
    event.preventDefault(); drop.classList.remove('dragging');
    stage(droppedEntries(event.dataTransfer), area.value);
  };
  view.append(el('legend','','Project files'), areaLabel, drop,
    el('p','subtle','UTF-8 text, up to 64 KB each. Subfolder paths are preserved. Flicker stores copies in the project.'),
    status, staged);
  return {view, files, get pending() {return pending;}};
}

async function projectDetail(id = state.project?.id) {
  if (!id || busy || state.agent_mode) return;
  closeDrawer();
  const panel = el('section','projectPanel');
  const status = projectStatus();
  const body = el('div','projectPanel');
  panel.append(body);
  projectActionTitle('Project', panel, status);
  status.textContent = 'Loading project…';
  try {
    const {project, files} = await api('projects-detail', {project:id});
    if (!panel.isConnected || !dialog.open) return;
    $('dialogTitle').textContent = project.name;
    if (state.project?.id === id) {
      const {name, memory, revision} = project;
      if (revision !== state.project.revision) {
        projectAttachments = [];
        renderProjectAttachments();
      }
      state.project = {id, name, memory, revision};
    }
    status.textContent = '';
    const actions = el('div','projectActions');
    actions.append(buttonAction('Projects', projectPopup),
      buttonAction('Project settings', () => projectSettings(project)),
      buttonAction(state.project?.id === id ? 'New project chat' : 'Open project chats', () => {
        if (state.project?.id !== id) return openProject(id);
        dialog.close();
        return load('new', {project:id});
      },'correct'));
    if (state.project?.id === id) actions.append(buttonAction('Choose skill folder', chooseSkillFolder));
    body.append(actions);
    body.append(buttonAction('Forget personal links', () => confirmForgetPersonalLinks(project)));
    body.append(buttonAction('Workflow documents', () => projectWorkflows(project)));
    if (state.project?.id === id) {
      body.append(el('p','subtle','Relevant excerpts can be recalled automatically. Open a file to attach an excerpt to your next message.'));
    }
    for (const [area, title] of [['reference','Reference files'],['working','Working folder']]) {
      const section = el('section','projectFileList');
      section.append(el('h3','',title));
      for (const file of files.filter(f => f.area === area)) {
        const row = button('result', () => viewProjectFile(project, file), icon('book'),
          el('span','',file.path), el('span','subtle',file.bytes.toLocaleString() + ' bytes'));
        section.append(row);
      }
      if (files.every(f => f.area !== area)) section.append(el('p','subtle','No files yet.'));
      else section.append(buttonAction('Download ' + title.toLowerCase() + ' ZIP', async () => {
        try {
          const archive = await api('projects-download', {project:id, area});
          const bytes = Uint8Array.from(atob(archive.zip_base64), character => character.charCodeAt(0));
          saveProjectDownload(bytes, 'flicker-' + area + '.zip', 'application/zip');
        } catch (err) { status.textContent = err.message; }
      }));
      if (area === 'working') section.append(buttonAction('New working file', () => editProjectFile(project)));
      body.append(section);
    }
    const picker = projectFilePicker();
    body.append(picker.view);
    const add = buttonAction('Add selected files', async () => {
      if (picker.pending || !picker.files.length) { status.textContent = 'Choose files first.'; return; }
      await changeProject(project, 'add-files', {files:picker.files}, status, add);
    }, 'correct');
    const fileActions = el('div','projectActions');
    fileActions.append(add, buttonAction('Delete project', () => confirmProjectDelete(project), 'danger'));
    body.append(fileActions);
    focusFirstDialogControl(true);
  } catch (err) { status.textContent = err.message; }
}

function confirmForgetPersonalLinks(project) {
  const panel = el('section', 'projectPanel'), status = projectStatus();
  panel.append(el('p', '', 'This returns the project to project-only recall and removes links to personal source chats and affected saved request previews. Project chats, answers, project receipts and original personal chats remain. Chats that used personal sources remain local-only. Their contents may still include personal information.'));
  const actions = el('div', 'projectActions');
  actions.append(buttonAction('Cancel', () => projectDetail(project.id)));
  const confirm = buttonAction('Forget personal links', () => changeProject(project, 'forget-personal-links', {confirmed:true}, status, confirm), 'danger');
  actions.append(confirm); panel.append(actions);
  projectActionTitle('Forget personal links', panel, status);
}

async function changeProject(project, action, data, status, control) {
  if (control.disabled) return;
  control.disabled = true;
  try {
    await api('projects-' + action, {project:project.id, project_revision:project.revision, ...data});
    if (state.project?.id === project.id) {
      projectAttachments = [];
      await load('state');
    }
    if (dialog.open && status.isConnected) projectDetail(project.id);
  } catch (err) { status.textContent = err.message; control.disabled = false; }
}

function saveProjectDownload(data, name, type) {
  const url = URL.createObjectURL(new Blob([data],{type}));
  const link = el('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function viewProjectFile(project, file) {
  const panel = el('section','projectPanel'), status = projectStatus();
  panel.append(buttonAction('Back to project', () => projectDetail(project.id)));
  projectActionTitle(file.path, panel, status);
  status.textContent = 'Loading file…';
  try {
    const result = await api('projects-file', {project:project.id, area:file.area, path:file.path});
    if (!panel.isConnected) return;
    if (result.sha256 !== file.sha256) throw new Error('This file has changed since the selected version.');
    const actions = el('div','projectActions');
    const download = buttonAction('Download file', () => saveProjectDownload(result.text, result.path.split('/').at(-1), 'text/plain;charset=utf-8'));
    actions.append(download);
    if (project.id === state.project?.id) {
      actions.append(buttonAction('Use in next message', () => {
        if (projectAttachments.length === 2) { status.textContent = 'Remove one of the two existing attachments first.'; return; }
        if (projectAttachments.some(f => f.area === file.area && f.path === file.path)) {
          status.textContent = 'This file is already attached.'; return;
        }
        projectAttachments.push({area:file.area, path:file.path, sha256:file.sha256});
        renderProjectAttachments();
        dialog.close();
        input.focus();
      },'correct'));
    }
    if (file.area === 'working') actions.append(buttonAction('Edit file', () => editProjectFile(project, result)));
    const remove = buttonAction('Remove file', () => {
      remove.disabled = true;
      const confirm = buttonAction('Confirm removal', () => changeProject(project,'remove-file',
        {area:file.area,path:file.path},status,confirm),'danger');
      actions.append(confirm);
      confirm.focus();
    },'danger');
    actions.append(remove);
    panel.insertBefore(actions, status);
    panel.insertBefore(el('pre','projectFileText',result.text), status);
    status.textContent = '';
  } catch (err) { status.textContent = err.message; }
}

function editProjectFile(project, file = null) {
  const panel = el('form','projectPanel'), status = projectStatus();
  const nameLabel = el('label','','Relative path in Working folder'), name = el('input');
  name.required = true; name.readOnly = !!file; name.value = file?.path || '';
  name.placeholder = 'notes/next-steps.md'; nameLabel.append(name);
  const contentLabel = el('label','','File contents'), content = el('textarea');
  content.rows = 12; content.spellcheck = false; content.value = file?.text || ''; contentLabel.append(content);
  const actions = el('div','projectActions');
  const save = el('button','correct','Save file');
  actions.append(buttonAction('Back', () => projectDetail(project.id)), save);
  panel.append(nameLabel, contentLabel, actions);
  panel.onsubmit = event => {
    event.preventDefault();
    changeProject(project, file ? 'edit-file' : 'add-files', file ?
      {path:file.path, text:content.value} : {files:[{area:'working',path:name.value.trim(),text:content.value}]}, status, save);
  };
  projectActionTitle(file ? 'Edit working file' : 'New working file', panel, status);
}

function confirmProjectDelete(project) {
  const panel = el('section','projectPanel'), status = projectStatus();
  const remove = buttonAction('Delete project and chats', async () => {
    remove.disabled = true;
    try {
      await api('projects-delete', {project:project.id, project_revision:project.revision, confirmed:true});
      if (state.project?.id === project.id) await openProject(null);
      else projectPopup();
    } catch (err) { status.textContent = err.message; remove.disabled = false; }
  },'danger');
  panel.append(el('p','','Delete “' + project.name + '” and all its chats, instructions and saved files from this archive?'),
    buttonAction('Cancel', () => projectDetail(project.id)), remove);
  projectActionTitle('Delete project?',panel,status);
}

$('projects').onclick = projectPopup;
$('projectDetail').onclick = () => projectDetail();
$('personalChats').onclick = () => openProject(null);


async function projectWorkflows(project) {
  const panel = el('section','projectPanel'), status = projectStatus();
  panel.append(buttonAction('Back to project', () => projectDetail(project.id)));
  projectActionTitle('Workflow documents', panel, status);
  status.textContent = 'Loading workflow documents…';
  try {
    const result = await api('projects-workflow-status', {project:project.id});
    if (!panel.isConnected) return;
    status.textContent = '';
    panel.insertBefore(el('p','subtle', 'Opted-in workflow documents live in the Working folder and are not selected automatically for model context. Repository details are user supplied. A matching revision checkpoint does not verify or update document contents.'), status);
    const binding = result.binding;
    panel.insertBefore(el('p','', binding ?
      'Repository: ' + binding.repository + ' · Revision: ' + binding.revision + ' · Working tree: ' + binding.dirty + ' (all user reported)' :
      'No repository revision is bound to this project.'), status);
    if (result.snapshot_changed) panel.insertBefore(el('p','','Managed project files changed since this binding. Update the binding to describe the current selected files.'), status);
    panel.insertBefore(buttonAction(binding ? 'Change repository revision' : 'Bind repository revision', () => projectWorkflowBinding(project, binding)), status);
    for (const template of result.templates) {
      const line = el('div','projectActions');
      const stateLabel = template.exists ? (template.stale === true ? ' · Checkpoint revision changed or unknown' : template.stale === false ? ' · Latest checkpoint matches binding; contents unverified' : ' · Exists') : ' · Not created';
      line.append(el('span','',template.label + stateLabel),
        buttonAction(template.exists ? (template.kind === 'checkpoint' ? 'Preview addition' : 'Preview revision checkpoint') : 'Preview template', () => projectWorkflowPreview(project, {workflow:template.kind})));
      panel.insertBefore(line, status);
    }
    focusFirstDialogControl(true);
  } catch (err) { status.textContent = err.message; }
}

function projectWorkflowBinding(project, current) {
  const panel = el('form','projectPanel'), status = projectStatus();
  const repoLabel = el('label','','Repository label'), repo = el('input');
  repo.required = true; repo.maxLength = 240; repo.value = current?.repository || ''; repoLabel.append(repo);
  const revLabel = el('label','','Repository revision or commit'), revision = el('input');
  revision.required = true; revision.maxLength = 240; revision.value = current?.revision || ''; revLabel.append(revision);
  const dirtyLabel = el('label','','Working tree status you report'), dirty = el('select');
  dirty.append(new Option('Unknown', 'unknown'), new Option('Clean', 'clean'), new Option('Modified', 'modified'));
  dirty.value = current?.dirty || 'unknown'; dirtyLabel.append(dirty);
  const submit = el('button','correct','Preview binding'); submit.type = 'submit';
  panel.append(el('p','subtle','Enter the revision for the files you selected. Flicker does not read your repository or verify this information. Update it when your selected snapshot changes.'),
    repoLabel, revLabel, dirtyLabel, buttonAction('Back', () => projectWorkflows(project)), submit);
  panel.onsubmit = event => {
    event.preventDefault();
    projectWorkflowPreview(project, {workflow:'binding',repository:repo.value,revision:revision.value,dirty:dirty.value});
  };
  projectActionTitle('Bind a repository snapshot', panel, status);
}

async function projectWorkflowPreview(project, data) {
  const panel = el('section','projectPanel'), status = projectStatus();
  panel.append(buttonAction('Back to workflow documents', () => projectWorkflows(project)));
  projectActionTitle('Review workflow changes', panel, status);
  status.textContent = 'Preparing preview…';
  try {
    const preview = await api('projects-workflow-preview', {project:project.id,project_revision:project.revision,...data});
    if (!panel.isConnected) return;
    status.textContent = '';
    panel.insertBefore(el('p','subtle','Review the exact changes to the project’s managed copies. Template additions preserve existing document text. Binding metadata may be replaced. No host files are changed.'), status);
    for (const file of preview.files) {
      panel.insertBefore(el('h3','',file.path),status);
      panel.insertBefore(el('pre','projectFileText',file.diff),status);
    }
    const approve = buttonAction('Approve and apply changes', async () => {
      approve.disabled = cancel.disabled = true;
      try {
        await api('projects-preview-apply', {project:project.id, preview:preview.preview, digest:preview.digest, approved:true});
        if (state.project?.id === project.id) { projectAttachments = []; await load('state'); }
        if (panel.isConnected && dialog.open) projectDetail(project.id);
      } catch (err) {
        // An apply attempt can consume the preview even when the write fails.
        status.textContent = err.message;
        approve.remove();
        const refresh = buttonAction('Reload project', () => projectDetail(project.id));
        cancel.replaceWith(refresh);
        if (panel.isConnected && dialog.open) refresh.focus();
      }
    },'correct');
    const cancel = buttonAction('Cancel preview', async () => {
      try { await api('projects-preview-cancel', {project:project.id,preview:preview.preview,digest:preview.digest}); projectWorkflows(project); }
      catch (err) { status.textContent = err.message; }
    });
    panel.insertBefore(approve,status); panel.insertBefore(cancel,status);
    focusFirstDialogControl(true);
  } catch (err) { status.textContent = err.message; }
}
