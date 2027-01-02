"use strict";

// The composer supplies the task; only the chosen managed file is sent.
async function proposeManagedEdit(task) {
  if (!state.project || !state.current || !task.trim()) return;
  const project = {...state.project}, thread = state.current, revision = state.connection.revision;
  const panel = el('section','projectPanel'), status = projectStatus();
  const targets = el('select'), label = el('label','','Working file to edit');
  label.append(targets);
  const actions = el('div','projectActions');
  panel.append(el('p','subtle','The task and selected working file will be sent to the configured local model. Review the proposed diff before applying it.'),label,actions);
  projectActionTitle('Propose file edit',panel,status);
  let pending = null;
  async function cancelPending() {
    if (!pending) return;
    const p = pending; pending = null;
    try { await api('projects-preview-cancel',{project:project.id,preview:p.preview,digest:p.digest}); } catch (_) {}
  }
  dialog.addEventListener('close',cancelPending,{once:true});
  function current() {
    return state.project?.id === project.id && state.project.revision === project.revision &&
      state.current === thread && state.connection.revision === revision && input.value === task &&
      panel.isConnected && dialog.open;
  }
  try {
    const detail = await api('projects-detail',{project:project.id});
    if (!current() || detail.project.revision !== project.revision) throw new Error('Project or task changed. Open a new proposal.');
    for (const file of detail.files.filter(file => file.area === 'working')) targets.add(new Option(file.path,file.path));
    if (!targets.options.length) throw new Error('Add a text file to the Working folder first.');
    if (state.connection.provider !== 'local' || state.routing) {
      throw new Error('Select a trusted local model in Model settings before proposing an edit.');
    }
    const run = buttonAction('Generate proposal',async () => {
      run.disabled = targets.disabled = true;
      try {
        if (!current()) throw new Error('Project, model or task changed. Open a new proposal.');
        status.textContent = 'Requesting one local proposal…';
        const target = targets.value;
        pending = await api('projects-managed-propose',{project:project.id,project_revision:project.revision,thread,revision,path:target,task});
        if (!current()) throw new Error('Proposal cancelled because the input changed.');
        const preview = pending;
        const diff = el('pre','projectFileText',preview.files.map(file => file.diff).join('\n'));
        const apply = buttonAction('Approve and apply',async () => {
          apply.disabled = true;
          try {
            if (!current() || pending !== preview) throw new Error('This proposal is no longer active.');
            const result = await api('projects-preview-apply',{project:project.id,preview:preview.preview,digest:preview.digest,thread,approved:true});
            pending = null;
            if (state.project?.id === project.id) { state.project.revision = result.project.revision; projectAttachments = []; renderProjectAttachments(); }
            status.textContent = `Applied. Checks: ${result.receipt.checks.join(', ')}. Tests run: 0.`;
            const undo = buttonAction('Undo applied edit',async () => {
              undo.disabled = true;
              try {
                const reverted = await api('projects-managed-undo',{project:project.id,thread,preview:preview.preview,digest:preview.digest,confirmed:true});
                if (state.project?.id === project.id) { state.project.revision = reverted.project.revision; projectAttachments = []; renderProjectAttachments(); }
                status.textContent = 'Edit undone.'; actions.replaceChildren();
              } catch (err) { status.textContent = err.message; actions.replaceChildren(); }
            });
            actions.replaceChildren(undo);
            if (input.value === task) { input.value = ''; resize(); }
            diff.setAttribute('aria-label','Applied diff');
          } catch (err) { await cancelPending(); status.textContent = err.message; actions.replaceChildren(); }
        },'correct');
        const cancel = buttonAction('Cancel proposal',async () => {
          await cancelPending(); status.textContent = 'Cancelled. No changes applied.'; actions.replaceChildren();
        });
        status.textContent = 'Pending approval. Tests run: 0.';
        panel.insertBefore(el('p','subtle',`Target: ${target}`),actions);
        panel.insertBefore(diff,actions);
        actions.replaceChildren(apply,cancel); apply.focus();
      } catch (err) { await cancelPending(); status.textContent = err.message; run.disabled = targets.disabled = false; }
    },'correct');
    actions.append(run); focusFirstDialogControl(true);
  } catch (err) { status.textContent = err.message; }
}
