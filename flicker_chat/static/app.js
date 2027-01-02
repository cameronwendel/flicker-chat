"use strict";
const $ = id => document.getElementById(id);
const icons = {
  search: 'M17 17l5 5M18 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0',
  settings: 'M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 1-4 0 2 2 0 0 1 4 0M17 17a2 2 0 1 1-4 0 2 2 0 0 1 4 0',
  logo: 'M1 17 7 6h5L6 17zM8 17l6-11h5l-6 11zM15 17l4-7h5l-4 7z',
  folder: 'M3 7q0-2 2-2h5l2 2h7q2 0 2 2v9q0 2-2 2H5q-2 0-2-2z',
  layers: 'm12 3 10 5-10 5L2 8z M2 12l10 5 10-5 M2 16l10 5 10-5',
  plus: 'M12 5v14M5 12h14', up: 'M12 20V4m-7 7 7-7 7 7',
  menu: 'M3 6h18M3 12h18M3 18h18', close: 'M6 6l12 12M6 18 18 6',
  info: 'M12 21a9 9 0 1 0 0-18 9 9 0 1 0 0 18M12 11v5M12 8v.1',
  trash: 'M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7M14 10v7',
  chat: 'M5 4h14q2 0 2 2v10q0 2-2 2H9l-6 3V6q0-2 2-2z',
  book: 'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
  cpu: 'M6 5h12q1 0 1 1v12q0 1-1 1H6q-1 0-1-1V6q0-1 1-1M9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3',
  down: 'M12 4v16m-7-7 7 7 7-7',
  scope: 'M12 19a7 7 0 1 0 0-14 7 7 0 1 0 0 14M12 2v4m0 12v4M2 12h4m12 0h4m-10 0h.1',
  code: 'm7 7-5 5 5 5M17 7l5 5-5 5M14 4l-4 16',
  open: 'M6 18 18 6M7 6h11v11', link: 'M9 15l6-6M11 6l2-2a5 5 0 0 1 7 7l-3 3M13 18l-2 2a5 5 0 0 1-7-7l3-3',
};
function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
  const path = document.createElementNS(svg.namespaceURI, 'path');
  path.setAttribute('d', icons[name]);
  svg.setAttribute('viewBox','0 0 24 24');
  svg.setAttribute('aria-hidden','true');
  path.setAttribute('fill', name === 'logo' ? 'currentColor' : 'none');
  path.setAttribute('stroke', name === 'logo' ? 'none' : 'currentColor');
  path.setAttribute('stroke-width', '1.8');
  path.setAttribute('stroke-linejoin', 'round');
  path.setAttribute('stroke-linecap', 'round');
  svg.append(path);
  return svg;
}
document.querySelectorAll('[data-icon]').forEach(el => el.append(icon(el.dataset.icon)));

const dialog = document.querySelector('dialog');
const input = $('input');
let dialogReturnFocus = null;
function focusableIn(root) {
  return [...root.querySelectorAll('a[href],button,input,select,textarea,summary,[tabindex]:not([tabindex="-1"])')]
    .filter(node => {
      if (node.disabled || !node.getClientRects().length || node.closest('[inert]')) return false;
      const closed = node.closest('details:not([open])');
      if (!closed) return true;
      // Own-summary exemption: a summary directly inside its closed details
      // stays reachable, unless that details is itself inside another closed
      // details' hidden content. All other closed-details descendants stay out.
      return node.tagName === 'SUMMARY' && node.parentElement === closed &&
        !closed.parentElement?.closest('details:not([open])');
    });
}
function trapTab(event, root) {
  if (event.key === 'Tab') {
    const items = focusableIn(root);
    if (!items.length) { event.preventDefault(); return; }
    const first = items[0], last = items[items.length - 1];
    if (event.shiftKey && (document.activeElement === first || !root.contains(document.activeElement))) {
      event.preventDefault(); last.focus();
    } else if (!event.shiftKey && (document.activeElement === last || !root.contains(document.activeElement))) {
      event.preventDefault(); first.focus();
    }
  }
}
function trapDialogTab(event) { if (dialog.open) trapTab(event, dialog); }
dialog.addEventListener('keydown', trapDialogTab);
function focusFirstDialogControl(force = false) {
  const active = document.activeElement;
  if (!force && active && active !== document.body && dialog.contains(active)) return;
  const target = focusableIn($('details')).find(node => !node.classList.contains('danger')) || $('dismiss');
  if (target) {
    const bottom = $('details').getBoundingClientRect().bottom;
    const visible = target.getBoundingClientRect().bottom <= bottom;
    (visible ? target : $('dismiss')).focus({preventScroll:true});
  }
}
let state = {current:null};
let busy = false;
let selectedFollowup = null;
let selectedPassage = null;
const drafts = new Map();
// Ephemeral controls are scoped to this tab and conversation. No transcript
// or credential is copied into browser storage.
const expandedChats = new Set();
const recallHalfLives = new Map();
const recallRatings = new Map();
let projectAttachments = [];
function renderProjectAttachments() {
  $('projectAttachments').replaceChildren(...projectAttachments.map(file => {
    const control = button('chip', () => {
      projectAttachments = projectAttachments.filter(item => item !== file);
      renderProjectAttachments();
      input.focus();
    }, 'Remove ' + file.path);
    control.type = 'button';
    return control;
  }));
}
const session = sessionStorage.flickerChatSession ||= crypto.randomUUID().replaceAll('-','');

function el(tag, cls='', text='') {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  return node;
}
function button(cls, action, ...children) {
  const b = el('button', cls);
  b.onclick = action;
  b.append(...children);
  return b;
}
function popup(title, ...children) {
  const wasOpen = dialog.open;
  if (!wasOpen) {
    const active = document.activeElement;
    dialogReturnFocus = active && active !== document.body && !dialog.contains(active) ? active : null;
  }
  dialog.classList.remove('archive');
  $('dialogTitle').textContent = title;
  $('details').replaceChildren(...children);
  if (!dialog.open) dialog.showModal();
  $('details').scrollTop = 0;
  focusFirstDialogControl(true);
}
function error(err) {
  $('error').textContent = err.message;
  closeDrawer();
}
async function api(route, data={}) {
  const result = await fetch('/api/' + route, {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({session, revision:state.connection?.revision,
      embedding_revision:state.embedding_revision, thread:state.current, open_project:state.project?.id, ...data}),
  });
  const payload = await result.json();
  if (!result.ok) throw new Error(payload.error || 'Request failed');
  return payload;
}
// Preferences and answer outcomes stay in this browser and archive namespace.
const adaptiveShapes = ['general','long','code','math','correction'];
function adaptiveStore() {
  try {
    if (!state.archive_scope) return {};
    const value = JSON.parse(localStorage.getItem('flicker-adaptive:' + state.archive_scope));
    return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
  }
  catch (_) { return {}; }
}
function saveAdaptiveStore(value) {
  if (!state.archive_scope) throw new Error('Adaptive preferences need a persistent archive.');
  try { localStorage.setItem('flicker-adaptive:' + state.archive_scope, JSON.stringify(value)); }
  catch (_) { throw new Error('Could not save browser preferences.'); }
}
function adaptivePayload() {
  const saved = adaptiveStore(), ratings = saved.ratings?.[state.current] || {};
  return state.routing.routes.map(route => {
    const id = JSON.stringify([route.provider, route.model]);
    const strengths = Object.fromEntries(adaptiveShapes.map(shape => [shape, saved.strengths?.[id]?.[shape] || 0]));
    const outcomes = Object.fromEntries(adaptiveShapes.map(shape => [shape, 0]));
    for (const entry of Object.values(ratings)) {
      if (entry.route !== id || !Array.isArray(entry.shapes)) continue;
      const score = {useful:1, correct:1, refusal:-1, incorrect:-1}[entry.rating] || 0;
      for (const shape of entry.shapes) if (shape in outcomes) outcomes[shape] += score;
    }
    for (const shape of adaptiveShapes) outcomes[shape] = Math.max(-10, Math.min(10, outcomes[shape]));
    return {strengths, outcomes};
  });
}
async function load(route, data={}) {
  if (busy) return;
  busy = true;
  $('error').textContent = '';
  drafts.set(state.current, input.value);
  input.disabled = true;
  $('send').disabled = true;
  $('remove').disabled = $('new').disabled = $('attached').disabled = $('preserved').disabled = true;
  $('threads').inert = true;
  if (route === 'send') $('hint').textContent = 'Building a fresh request…';
  if (route === 'send') $('replyStatus').textContent = '';
  try {
    if (route === 'send') {
      if (state.routing && data.route_index == null) data.route_index = state.routing.next_index;
      if (state.project) {
        data.project_revision = state.project.revision;
        if (projectAttachments.length) data.project_files = projectAttachments;
      }
      if (recallHalfLives.has(state.current)) data.half_life = recallHalfLives.get(state.current);
      if (expandedChats.has(state.current)) data.extend_recent = true;
      if (recallRatings.has(state.current)) data.recall_ratings = recallRatings.get(state.current);
      data.followup_id = selectedFollowup;
      if (selectedPassage) {
        const {seq, ...request} = selectedPassage;
        data.preserved_passage = request;
      }
    }
    const next = await api(route, data);
    if (route === 'send' && data.adaptive_shapes && next.current && next.turns.length) {
      try {
        const saved = adaptiveStore(), row = next.turns.at(-1);
        saved.ratings ||= {}; saved.ratings[next.current] ||= {};
        saved.ratings[next.current][row.id] = {route:JSON.stringify([row.provider,row.model]), shapes:data.adaptive_shapes, rating:''};
        const ids = Object.keys(saved.ratings[next.current]);
        for (const expired of ids.slice(0, -128)) delete saved.ratings[next.current][expired];
        saveAdaptiveStore(saved);
      } catch (_) { /* The send succeeded; rating storage is optional. */ }
    }
    if (route === 'send' || route === 'correct' || next.current !== state.current) {
      selectedFollowup = null;
      attachPassage(null);
    }
    if (route === 'send' || next.current !== state.current) {
      projectAttachments = [];
      renderProjectAttachments();
    }
    if (route === 'send' || route === 'delete') drafts.delete(state.current);
    if (route === 'delete') {
      expandedChats.delete(state.current);
      recallHalfLives.delete(state.current);
      recallRatings.delete(state.current);
      try { const saved = adaptiveStore(); if (saved.ratings) { delete saved.ratings[state.current]; saveAdaptiveStore(saved); } } catch (_) {}
    }
    if (route === 'new') $('threadFilter').value = '';
    state = {...next, routing_available:next.routing_available ?? state.routing_available,
      agent_mode:next.agent_mode ?? state.agent_mode,
      oauth_providers:next.oauth_providers ?? state.oauth_providers};
    input.value = drafts.get(state.current) || '';
    closeDrawer();
    render();
    if (route === 'send') $('replyStatus').textContent = 'Message processed. Go to the conversation to review it.';
  } catch (err) {
    if (route === 'send' && state.routing) {
      // A failed dispatch can change the next eligible key. Refresh only
      // the routing view and keep the draft. Never retry the message.
      try {
        const latest = await api('state');
        if (state.connection.revision === latest.connection.revision) {
          state.routing = latest.routing;
          state.connection = latest.connection;
          state.budget = latest.budget;
          state.model = latest.model;
          const nextIndex = latest.routing?.next_index;
          if (Number.isInteger(nextIndex) && nextIndex !== data.route_index) {
            const nextRoute = latest.routing.routes[nextIndex];
            err.message += ` No automatic retry. Review your draft before sending to ${nextRoute.provider} · ${nextRoute.model}.`;
          }
        }
      } catch (_) { /* keep the original error and stale revision guard */ }
    }
    error(err);
    if (state.connection) showConnection();
  } finally {
    busy = false;
    input.disabled = false;
    $('remove').disabled = !state.current;
    $('new').disabled = $('attached').disabled = $('preserved').disabled = false;
    $('threads').inert = false;
    if (state.connection) showChatSelection();
    resize();
    if (route === 'send' || route === 'new') input.focus();
  }
}
function attachFollowup(item) {
  if (item) attachPassage(null);
  selectedFollowup = item?.source_id ?? null;
  const attached = $('attached');
  attached.hidden = !item;
  attached.replaceChildren();
  if (item) {
    attached.append('Next message · ' + item.kind + ' from turn ' + item.seq, icon('close'));
    attached.setAttribute('aria-label', 'Remove attached note from the next message: ' + item.kind + ' from turn ' + item.seq);
    attached.title = 'Remove this note from the next message';
  }
}
$('attached').onclick = () => attachFollowup(null);
function attachPassage(item) {
  selectedPassage = item;
  const chip = $('preserved');
  chip.hidden = !item;
  chip.replaceChildren();
  if (item) {
    chip.append('Next message · preserved passage from turn ' + item.seq, icon('close'));
    chip.setAttribute('aria-label', 'Remove preserved passage from the next message from turn ' + item.seq);
    chip.title = 'Remove this passage from the next message';
  }
}
$('preserved').onclick = () => attachPassage(null);
async function digest(text) {
  const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return Array.from(new Uint8Array(bytes), b => b.toString(16).padStart(2,'0')).join('');
}


function followupControls(row, later) {
  const box = el('section','correction');
  const item = state.followups.find(f => f.source_id === row.id);
  const update = (kind, resolved_by=null) => {
    dialog.close();
    load('followup',{source_id:row.id,kind,resolved_by});
  };
  if (!item) {
    box.append(el('h3','','Track my message as'));
    const actions = el('div','flex');
    for (const kind of ['question','commitment']) {
      actions.append(button('chip', () => update(kind), kind === 'question' ? 'Open question' : 'Commitment'));
    }
    box.append(actions);
    return box;
  }
  box.append(el('h3','',(item.resolved_by ? 'Resolved ' : 'Open ') + item.kind));
  if (item.resolved_by) {
    box.append(button('turnLink', () => source({turn_id:item.resolved_by}), 'View resolution · Turn ' + item.resolved_seq),
      button('chip', () => update(item.kind), 'Reopen'));
  } else {
    if (item.needs_review) box.append(el('div','warning','Resolution replaced. Choose a new resolution.'));
    box.append(button('correct', () => {
      attachFollowup(item);
      dialog.close();
      closeDrawer();
      input.focus();
    }, 'Include my note in next message'));
    const options = later.filter(t => !state.links[t.id]);
    if (options.length) {
      const select = el('select');
      select.setAttribute('aria-label','Resolution');
      select.append(new Option('Choose a resolution',''), ...options.map(t =>
        new Option('Turn ' + t.seq + ' · ' + t.user.slice(0,52),t.id)));
      const resolve = button('chip', () => update(item.kind, Number(select.value)), 'Mark resolved');
      resolve.disabled = true;
      select.onchange = () => resolve.disabled = !select.value;
      box.append(select,resolve);
    }
  }
  box.append(button('turnLink', () => update(null), 'Stop tracking'));
  return box;
}
function knowledgeControls(row) {
  const box = el('section','correction');
  box.append(el('h3','','Source-backed notes'));
  const items = state.knowledge || [], links = state.knowledge_links || [];
  for (const item of items.filter(x => x.source_id === row.id)) {
    const entry = el('div');
    entry.append(el('p','',item.kind + ' · ' + item.text));
    for (const link of links.filter(x => x.from_id === item.id)) {
      const dest = items.find(x => x.id === link.to_id);
      if (dest) entry.append(el('p','subtle',link.kind + ' → Turn ' + dest.seq + ' · ' + dest.text),
        button('chip', () => { dialog.close(); load('knowledge-unlink',link); }, 'Remove link'));
    }
    const targets = items.filter(x => x.id !== item.id);
    if (targets.length) {
      const target = el('select');
      target.setAttribute('aria-label','Related note');
      target.append(...targets.map(x => new Option('Turn ' + x.seq + ' · ' + x.kind + ' · ' + x.text.slice(0,60),x.id)));
      const kind = el('select');
      kind.setAttribute('aria-label','Relationship');
      kind.append(...['related','supports','supersedes','resolves'].map(x => new Option(x,x)));
      entry.append(target,kind,button('chip', () => { dialog.close(); load('knowledge-link',
        {from_id:item.id,to_id:Number(target.value),kind:kind.value}); }, 'Add directed link'));
    }
    entry.append(button('chip', () => { dialog.close(); load('knowledge-remove',{item_id:item.id}); }, 'Remove note'));
    box.append(entry);
  }
  const area = document.createElement('textarea');
  area.readOnly = true; area.value = row.user; area.className = 'passageSelector';
  area.setAttribute('aria-label','Select source text for a note');
  const kind = el('select');
  kind.setAttribute('aria-label','Note type');
  kind.append(...['decision','constraint','question','idea'].map(x => new Option(x,x)));
  const status = el('div','warning'); status.setAttribute('role','status');
  box.append(el('p','subtle','Select exact words from your message to classify. Links are explicit and stay in this conversation.'),
    area,kind,button('chip', async () => {
      const text = area.value.slice(area.selectionStart,area.selectionEnd);
      const start = Array.from(area.value.slice(0,area.selectionStart)).length;
      const end = Array.from(area.value.slice(0,area.selectionEnd)).length;
      if (!text.trim() || area.value !== row.user || Array.from(row.user).slice(start,end).join('') !== text) {
        status.textContent = 'Select exact words in the original message.'; return;
      }
      try {
        const source_hash = await digest(row.user);
        if (!dialog.open || !area.isConnected) return;
        if (row.thread !== state.current) throw new Error('Conversation changed. Select the passage again.');
        dialog.close(); load('knowledge-add',{source_id:row.id,kind:kind.value,text,role:'user',start,end,source_hash});
      } catch (err) { status.textContent = err.message; }
    }, 'Save note'),status);
  return box;
}
function pinControls(row) {
  const box = el('section','correction');
  const pinned = (state.pins || []).some(p => p.source_id === row.id);
  const status = el('div','warning'); status.setAttribute('role','status');
  box.append(el('h3','','Pinned exchange'),
    el('p','subtle','A pinned exchange includes your full message and the full assistant reply in future requests in this conversation. They are sent to the selected provider. Pins are skipped when memory is off. Up to five turns can be pinned.'));
  box.append(button('chip', async () => {
    try {
      if (pinned) { dialog.close(); load('unpin-turn',{source_id:row.id}); return; }
      const [user_hash, assistant_hash] = await Promise.all([digest(row.user), digest(row.assistant)]);
      if (!dialog.open || !box.isConnected) return;
      if (row.thread !== state.current) throw new Error('Conversation changed. Open the turn again.');
      dialog.close(); load('pin-turn',{source_id:row.id,user_hash,assistant_hash});
    } catch (err) { status.textContent = err.message; }
  }, pinned ? 'Unpin exchange' : 'Pin exchange'), status);
  return box;
}
async function source(hit) {
  if (busy) return;
  if (hit.thread && hit.thread !== state.current) return viewOriginal(hit);
  const loading = el('p','subtle','Loading source…');
  popup('Source', loading);
  const visible = () => dialog.open && loading.isConnected;
  try {
    const row = await api('source', {id:hit.turn_id});
    if (!visible() || row.thread !== state.current) return;
    const content = [el('div','sourceDate',fullTimestamp(row)),
      button('chip archiveJump', () => viewOriginal(row),icon('open'),'Open in archive')];
    if (hit.terms) content.push(el('p','subtle',reason(hit) + (hit.score == null ? '' : ' · Score ' + hit.score)));
    if (hit.retention) content.push(el('p','subtle','Retention ' + Math.round(hit.retention*100) + '%'));
    if (hit.clipped) content.push(el('p','subtle','Only an excerpt was included in the request.'));
    if (row.pair && hit.terms) {
      const answer = row.pair.answer ? row.pair.speaker + ' · ' + row.pair.answer : 'No reply recorded';
      content.push(el('h3','','Stored memory pair'),el('p','',row.pair.question + '\n' + answer));
    }
    const selected = hit.selection;
    const highlight = role => selected && (selected.role || 'user') === role &&
      Array.from(row[role]).slice(selected.start, selected.end).join('') === selected.text ? selected : null;
    content.push(el('h3','','You'), passage(row.user, highlight('user')));
    if (row.assistant) content.push(el('h3','',row.mode === 'sample' ? 'Sample reply' : 'Assistant'), passage(row.assistant, highlight('assistant')));
    const later = state.turns.filter(t => t.seq > row.seq);
    const target = state.links[row.id];
    if (!target) content.push(pinControls(row),followupControls(row, later),knowledgeControls(row));
    if (target) {
      let last = target, visited = new Set([row.id]);
      while (state.links[last] && !visited.has(last)) { visited.add(last); last = state.links[last]; }
      const replacement = await api('source', {id:last});
      if (!visible()) return;
      const box = el('section','correction');
      box.append(el('h3','','Keep part of this message'),
        el('p','subtle','Select words that still apply. Include them once or save them for relevant future questions. The current correction accompanies them.'));
      for (const saved of (state.retained || []).filter(item => item.source_id === row.id)) {
        box.append(el('p','subtle','Saved: ' + saved.text), button('chip', () => {
          dialog.close(); load('revoke-passage',{passage_id:saved.id});
        }, 'Remove saved passage'));
      }
      const area = document.createElement('textarea');
      area.readOnly = true; area.value = row.user; area.className = 'passageSelector';
      area.setAttribute('aria-label','Select the original passage that still applies');
      const preview = el('p','subtle','Select part of the original message.');
      const label = el('label');
      const confirmed = document.createElement('input'); confirmed.type = 'checkbox';
      label.append(confirmed,document.createTextNode(' I confirm the selected words still apply.'));
      const status = el('div','warning'); status.setAttribute('role','status');
      async function selectPassage(save) {
        const text = area.value.slice(area.selectionStart,area.selectionEnd);
        const start = Array.from(area.value.slice(0,area.selectionStart)).length;
        const end = Array.from(area.value.slice(0,area.selectionEnd)).length;
        if (area.value !== row.user || !text.trim() || text === row.user ||
            Array.from(row.user).slice(start,end).join('') !== text || !confirmed.checked) {
          status.textContent = area.value !== row.user ? 'This message contains line endings that cannot be selected safely here.' : 'Select part of the original message and confirm it still applies.'; return;
        }
        apply.disabled = saveButton.disabled = true;
        try {
          const hashes = await Promise.all([digest(row.user),digest(replacement.user)]);
          if (!dialog.open || !area.isConnected) return;
          if (row.thread !== state.current) throw new Error('Conversation changed. Select the passage again.');
          const selection = {source_id:row.id,replacement_id:replacement.id,start,end,text,
            source_hash:hashes[0],replacement_hash:hashes[1]};
          if (save) {
            dialog.close();
            await load('retain-passage', {selection});
            input.focus();
            return;
          } else {
            attachFollowup(null);
            attachPassage({...selection,seq:row.seq});
          }
          dialog.close(); closeDrawer(); input.focus();
        } catch (err) { status.textContent = err.message; }
        finally { apply.disabled = saveButton.disabled = false; }
      }
      const apply = button('chip', () => selectPassage(false), 'Include selected passage once');
      const saveButton = button('chip', () => selectPassage(true), 'Save for future recall');
      let selectionKey = '';
      area.onselect = () => {
        const nextKey = area.selectionStart + ':' + area.selectionEnd;
        const changed = nextKey !== selectionKey; selectionKey = nextKey;
        const value = area.value.slice(area.selectionStart,area.selectionEnd);
        preview.textContent = value ? 'Selected: ' + value : 'Select part of the original message.';
        if (changed) confirmed.checked = false;
      };
      box.append(area,preview,el('p','subtle','Current replacement · Turn ' + replacement.seq + ': ' + replacement.user),label,apply,saveButton,status);
      content.push(box);
    }
    if (later.length || target) {
      const correction = el('section','correction');
      const choose = el('select');
      choose.append(new Option('Choose a later turn',''), ...later.map(t =>
        new Option('Turn ' + t.seq + ' · ' + t.user.slice(0,52),t.id)));
      choose.value = target || '';
      const label = el('label','','Replace this exchange in future requests');
      label.append(choose);
      const apply = button('correct', () => {
        dialog.close();
        load('correct',{older:row.id,newer:Number(choose.value)});
      },'Mark as replaced');
      choose.onchange = () => apply.disabled = !choose.value || Number(choose.value) === target;
      choose.onchange();
      correction.append(label,el('div','subtle','Keeps both originals. The inspector still shows the last request.'),apply);
      if (target) correction.append(button('chip', () => {
        dialog.close();
        load('correct',{older:row.id,newer:null});
      },'Undo replacement'));
      content.push(correction);
    }
    popup('Source · Turn ' + row.seq, ...content);
  } catch (err) {
    if (visible()) popup('Source', el('p','warning',err.message));
  }
}
function exchange(row) {
  const item = el('article','exchange');
  const reply = el('div','reply');
  const mark = el('div','avatar');
  mark.append(icon('logo'));
  const body = el('div');
  const name = {offline:'Local recall · no AI reply',sample:'Sample reply',model:'AI-generated reply'};
  const label = el('div','byline',name[row.mode]);
  const turn = button('turnLink', () => source({turn_id:row.id}),'Turn ' + row.seq + (state.links[row.id] ? ' · Replaced' : ''));
  turn.title = 'View source, track a follow-up or mark as replaced';
  turn.setAttribute('aria-haspopup','dialog');
  turn.append(icon('open'));
  if (row.mode === 'model') label.append(el('small','', [row.provider || 'Model',row.model].filter(Boolean).join(' · ')));
  label.append(turn);
  if (row.mode !== 'sample') label.append(el('small','',timestamp(row)));
  label.title = [row.provider,row.model,timestamp(row,true)].filter(Boolean).join(' · ');
  body.append(label);
  const outcome = adaptiveStore().ratings?.[state.current]?.[row.id];
  if (outcome) {
    const choice = el('select');
    for (const [value, text] of [['','Rate answer'],['useful','Useful'],['refusal','Refusal'],['correct','Correct'],['incorrect','Incorrect']]) choice.append(new Option(text,value));
    choice.value = outcome.rating; choice.setAttribute('aria-label', 'Answer outcome for turn ' + row.seq);
    choice.onchange = () => {
      try { const saved = adaptiveStore(); saved.ratings[state.current][row.id].rating = choice.value; saveAdaptiveStore(saved); }
      catch (err) { error(err); }
    };
    body.append(choice);
  }
  const trace = row.seq === state.trace?.seq ? state.trace : null;
  if (row.assistant) body.append(el('p','copy',row.assistant));
  else if (trace?.active.length) body.append(el('p','copy','From turn ' + trace.active[0].seq + ' · ' + trace.active[0].summary));
  else body.append(el('p','subtle',trace ? 'Saved locally. No older matches beyond recent context.' : 'Saved locally.'));
  for (const hit of trace?.active || []) {
    body.append(button('chip', () => source(hit), icon('link'), 'Turn ' + hit.seq));
  }
  for (const file of row.project_sources || []) {
    const label = file.path + (file.stale ? ' · Source changed or removed' : '');
    if (file.stale) body.append(el('p','subtle',label));
    else if (state.project?.id === file.project) {
      body.append(button('chip', () => viewProjectFile(state.project,file), icon('book'), label));
    }
  }
  if (row.evidence?.length) body.append(receipt(row));
  reply.append(mark,body);
  item.append(el('div','user',row.user),reply);
  return item;
}
function renderChat() {
  const chat = $('chat');
  chat.replaceChildren();
  if (state.local_only) {
    const banner = el('div','localOnlyBanner');
    banner.append(el('strong','','Local-only conversation'),el('p','subtle','Hosted sends are unavailable in this conversation. Start a fresh conversation to use a hosted provider.'));
    if (state.imported_context) {
      const source = state.imported_context, detail = el('details');
      detail.append(el('summary','',[source.title,source.provider,source.role].filter(Boolean).join(' · ') || 'Imported source'),el('p','',source.text || ''));
      banner.append(detail);
    } else if (state.import_linked) banner.append(el('p','subtle','The imported source is no longer attached.'));
    chat.append(banner);
  }
  if (!state.turns.length) {
    const intro = el('div','empty');
    const required = planSelectionHint(state.connection);
    const mark = el('span','welcomeMark');
    mark.append(icon('logo'));
    intro.append(mark, el('h2','','Start a conversation'),
      el('p','',required || (state.model ? 'Ask a question or pick up a thread. Flicker can show the earlier messages it draws on.' :
        'Save a detail and ask about it later, or connect a model to get generated replies.')));
    if (state.project && !state.current) {
      intro.append(button('chip', () => load('new', {project:state.project.id}), icon('plus'),'New project chat'));
    } else if (required || !state.model) {
      const actions = el('div','welcomeActions');
      actions.append(button('chip', settings, icon('settings'), 'Choose a model'),
        button('chip', () => $('imports').click(), icon('book'), 'Import chats'));
      intro.append(actions);
    }
    chat.append(intro);
  }
  if (state.turns[0]?.seq > 1) {
    const more = button('subtle', async () => {
      const key = state.current;
      const before = state.turns[0].seq;
      more.disabled = true;
      try {
        const older = await api('history',{before});
        if (key !== state.current || before !== state.turns[0].seq) return;
        const height = chat.offsetHeight;
        state.turns.unshift(...older);
        renderChat();
        $('scroll').scrollTop += chat.offsetHeight - height;
      } catch (err) { error(err); more.disabled = false; }
    }, 'Load earlier turns');
    more.id = 'more';
    chat.append(more);
  }
  chat.append(...state.turns.map(exchange));
}
function tier(name, color, count, description) {
  const section = el('section','tier');
  section.style.setProperty('--color','var(--' + color + ')');
  const head = el('div','flex');
  head.append(el('span','dot'), el('h2','',name),el('div','space'),el('span','count',count + (count === 1 ? ' turn' : ' turns')));
  section.append(head,el('p','subtle',description));
  $('memory').append(section);
  return section;
}
function reason(h,related=false) {
  const parts = [];
  if (h.label) parts.push(h.label);
  if (h.kind) parts.push('Selected ' + h.kind + ' · User note only');
  if (h.replaces) parts.push('Replaces turn ' + h.replaces);
  if (h.terms.length) parts.push((related ? 'Linked by ' : 'Matched ') + h.terms.join(', '));
  if (h.similarity != null) parts.push('Similarity ' + h.similarity.toFixed(2));
  if (h.association?.anchor_turn != null) {
    const {anchor_turn, link_type, from_turn, to_turn} = h.association;
    if (link_type === 'similarity') {
      const score = h.association_similarity;
      parts.push('Similar to turn ' + anchor_turn + (score == null ? '' : ' (' + score.toFixed(2) + ')'));
      if (h.association.entity) {
        parts.push('Shared ' + h.association.entity, 'Matched ' + h.association.details.join(', '));
      }
    } else {
      parts.push('Turn ' + from_turn + ' ' + (link_type === 'related' ? 'relates to' : link_type) + ' turn ' + to_turn);
    }
  }
  return parts.join(' · ');
}
function renderRequestPlan(box, plan) {
  if (plan?.version !== 1) return;
  const panel = el('details','requestPlan');
  panel.append(el('summary','','Request plan · ' + plan.remaining + ' ' + plan.unit + ' left'),
    el('p','subtle',`Recent window of ${plan.window} exchanges · Half-life ${plan.half_life}`),
    el('p','subtle','Costs show the extra space needed at each decision. The totals above reflect the final request.'));
  const list = el('ol');
  for (const d of plan.decisions) {
    const target = d.turn ? ' · Turn ' + d.turn : d.position ? ' · File ' + d.position : '';
    const detail = [d.reason, d.clipped && 'excerpt', d.replaces && 'replaces turn ' + d.replaces,
      d.anchor && 'via turn ' + d.anchor, d.rating, d.count && d.count + ' sources',
      d.cost != null && `needs ${d.cost} of ${d.room} available`].filter(Boolean);
    const row = el('li');
    row.append(el('strong','',d.stage + target + ' · ' + d.action), el('p','subtle',detail.join(' · ')));
    list.append(row);
  }
  panel.append(list);
  box.append(panel);
}

function memoryOptions(box, t) {
  const key = state.current;
  if (t.seq && t.system_size != null) {
    box.append(el('p','subtle',`System and framing ${t.system_size} · Current input and attachments ${t.input_size}`));
    const clipped = t.hot.filter(h => h.clipped).map(h => h.seq);
    const excerpts = t.active.filter(h => h.clipped).map(h => h.seq);
    if (clipped.length) box.append(el('p','subtle','Clipped recent turns · ' + clipped.join(', ')));
    if (excerpts.length) box.append(el('p','subtle','Recall excerpts · ' + excerpts.join(', ')));
    if (t.skipped.length) box.append(el('p','subtle','Skipped for space · ' + t.skipped.join(', ')));
    if (t.recent_density != null) box.append(el('p','subtle',
      `Recent average · ${t.recent_density} estimated tokens per exchange` +
      (t.expanded ? ' · Included one extra exchange' : '')));
  }
  if (!key || state.import_linked) { renderRequestPlan(box, t.plan); return; }
  const settings = el('details','memoryOptions');
  settings.append(el('summary','','Recall options for this tab'));
  const halfLabel = el('label','windowSetting','Recent window');
  const halfLife = el('select');
  for (const [life, window] of [[2,3],[3,4],[4,6],[6,8]]) {
    halfLife.add(new Option(`${window} exchanges · Half-life ${life}`, String(life)));
  }
  halfLife.value = String(recallHalfLives.get(key) || 2);
  halfLife.onchange = () => recallHalfLives.set(key, Number(halfLife.value));
  halfLabel.append(halfLife);
  settings.append(halfLabel);
  const label = el('label','routingMember');
  const check = el('input');
  check.type = 'checkbox';
  check.checked = expandedChats.has(key);
  check.onchange = () => check.checked ? expandedChats.add(key) : expandedChats.delete(key);
  label.append(check, el('span','','Extend short exchanges'));
  settings.append(label,el('p','subtle',
    'When the recent window averages at most 48 estimated tokens per exchange, send one more short exchange to the selected model if space remains.'));
  const votes = recallRatings.get(key) || [];
  settings.append(el('p','subtle','Rate recalled turns to reorder similar matches in this chat. These choices reset when you reload the page.'));
  if (votes.length) settings.append(button('chip', () => {
    recallRatings.delete(key);
    renderMemory();
    $('memory').querySelector('.memoryOptions summary')?.focus();
  }, 'Clear ratings (' + votes.length + ')'));
  box.append(settings);
  renderRequestPlan(box, t.plan);
}

function rateRecall(section, hit, seq) {
  const key = state.current;
  const label = el('label','recallRating','Recall quality · ' + (hit.thread ? hit.label.split(' · ')[0] + ' · ' : '') + 'Turn ' + hit.seq);
  const select = el('select');
  select.append(new Option('Unrated', ''), new Option('Useful', 'yes'), new Option('Not useful', 'no'));
  const matches = vote => vote.turn === hit.turn_id && vote.answer === seq;
  const existing = (recallRatings.get(key) || []).find(matches);
  if (existing) select.value = existing.useful ? 'yes' : 'no';
  select.onchange = () => {
    const votes = (recallRatings.get(key) || []).filter(v => !matches(v));
    if (select.value) votes.push({turn:hit.turn_id, answer:seq, useful:select.value === 'yes'});
    if (votes.length) recallRatings.set(key,votes.slice(-32));
    else recallRatings.delete(key);
    const previous = $('memory').scrollTop;
    renderMemory();
    $('memory').scrollTop = previous;
    $('memory').querySelector(`select[data-rating="${hit.turn_id}"]`)?.focus({preventScroll:true});
  };
  select.dataset.rating = hit.turn_id;
  label.append(select);
  section.append(label);
  if (hit.feedback) section.append(el('p','subtle','Prior rating applied · ' + hit.feedback));
}

function renderMemory() {
  const t = state.trace || {used:0,base:0,active_size:0,hot_size:0,budget:state.budget,hot:[],active:[],related:[],passive:0,skipped:[]};
  const unit = t.unit || (state.trace ? 'bytes' : state.connection.unit);
  const box = el('section','budget');
  const head = el('div','flex');
  head.append(el('strong','', 'Input budget'),el('div','space'),el('span','percent',Math.round(t.used*100/t.budget) + '%'));
  const meter = el('div','meter');
  const legend = el('div','legend');
  for (const [color,name,value] of [['dark','System + input',t.base],['hot','Hot',t.hot_size],['active','Active',t.active_size]]) {
    const bar = el('i');
    bar.style.background = 'var(--' + color + ')';
    bar.style.width = value*100/t.budget + '%';
    meter.append(bar);
    const key = el('span','dot');
    key.style.background = bar.style.background;
    const label = el('span');
    label.append(key, name, el('b','',value.toLocaleString()));
    legend.append(label);
  }
  const view = button('request', () => popup('Messages · Turn ' + t.seq,
      el('p','subtle',(t.model ? t.model + ' · ' : '') + unit + ' · System and input ' + t.base + ' · Hot ' + t.hot_size + ' · Active ' + t.active_size),
      el('pre','',JSON.stringify(t.messages,null,2))), icon('code'), 'View request');
  view.disabled = !t.messages;
  box.append(head,meter,el('div','mono', t.used.toLocaleString() + ' / ' + t.budget.toLocaleString() + ' ' + unit));
  if (t.seq) box.append(legend,el('div','subtle','Last request · Turn ' + t.seq + ' · ' + timestamp(state.turns.find(row => row.seq === t.seq) || t)));
  memoryOptions(box, t);
  if (t.project?.files.length) {
    const fileList = el('div','projectUsed');
    fileList.append(el('strong','','Project excerpts'));
    for (const file of t.project.files) {
      if (state.project?.id === t.project.id) fileList.append(button('chip', () => viewProjectFile(state.project,file), icon('book'), file.path));
      else fileList.append(el('p','subtle',file.path));
    }
    box.append(fileList);
  }
  if (t.reasoning_effort) box.append(el('div','subtle','Requested reasoning effort · ' + t.reasoning_effort));
  if (t.input_tokens != null) {
    const over = t.unit === 'estimated tokens' && t.input_tokens > t.budget;
    box.append(el('div',over ? 'warning' : 'subtle','Provider reported ' + t.input_tokens.toLocaleString() + ' input tokens' + (over ? ' · Above target' : '')));
  }
  if (t.embedding_warning) box.append(el('div','warning',t.embedding_warning + ' Used text search.'));
  if (t.seq && (t.budget !== state.budget || unit !== state.connection.unit || (t.model || '') !== state.model))
    box.append(el('div','subtle','Next request · ' + state.budget.toLocaleString() + ' ' + state.connection.unit));
  if (t.messages) box.append(view);
  if (!t.seq) box.append(el('p','subtle','Send a message to see which earlier turns it draws on.'));
  else if (!t.messages) box.append(el('p','subtle','No request preview is available. The latest request may be shown temporarily after sending. Enable storage for later access.'),button('chip',() => privacyPopup(),'Request preview settings'));
  $('memory').replaceChildren(box);
  if (state.followups.length) {
    const open = state.followups.filter(f => !f.resolved_by);
    const panel = el('section','tier');
    panel.append(el('h2','','Follow-ups · ' + open.length + ' open'),
      el('p','subtle','Select a note to include it once or mark it resolved.'));
    const closed = el('details');
    closed.append(el('summary','subtle','Resolved · ' + (state.followups.length - open.length)));
    for (const item of state.followups) {
      const line = button('line', () => source({turn_id:item.source_id}),
        el('span','mono','#' + item.seq),el('span','ellipsis',item.preview),
        el('span',item.needs_review ? 'warning' : 'subtle',item.needs_review ? 'Review' : item.kind));
      (item.resolved_by ? closed : panel).append(line);
    }
    if (state.followups.length > open.length) panel.append(closed);
    $('memory').append(panel);
  }
  if ((state.pins || []).length) {
    const panel = el('section','tier');
    panel.append(el('h2','','Pinned exchanges · ' + state.pins.length),
      el('p','subtle','Open a turn to review or unpin it. Pinned exchanges are sent to the selected provider when memory is on.'));
    for (const pin of state.pins) {
      const line = el('div','flex');
      line.append(button('line', () => source({turn_id:pin.source_id}),
        el('span','mono','#' + pin.seq),el('span','',pin.active ? 'Pinned exchange' : 'Inactive · source changed or replaced')),
        button('chip', () => load('unpin-turn',{source_id:pin.source_id}), 'Unpin turn ' + pin.seq));
      panel.append(line);
    }
    $('memory').append(panel);
  }
  const saved = [...state.knowledge, ...state.retained];
  if (saved.length) {
    const panel = el('section','tier');
    panel.append(el('h2','','Saved notes & passages · ' + saved.length),
      el('p','subtle','Open a source to review or remove a selection.'));
    for (const item of saved) {
      const author = item.role === 'assistant' ? 'Assistant' : 'You';
      const line = button('line', () => source({turn_id:item.source_id, selection:item}),
        el('span','mono',item.seq ? '#' + item.seq + ' · ' + author : author),
        el('span','ellipsis',item.text),el('span','subtle',item.kind || 'passage'));
      line.title = author + ' · ' + item.text;
      panel.append(line);
    }
    $('memory').append(panel);
  }
  if (!t.seq) return;
  const hot = tier('Hot','hot',t.hot.length,'Recent exchanges in the request');
  t.hot.forEach(h => {
    const b = button('line',() => source(h), el('span','mono','#' + h.seq),el('span','ellipsis',h.preview),
        el('span','mono',h.extended ? 'Extra' : h.clipped ? 'Clipped' : Math.round(h.retention*100) + '%'));
    const preview = b.querySelector('.ellipsis');
    preview.append(el('small','traceDate',traceDate(h)));
    b.title = h.extended ? 'Short exchange extension · Open source' : 'Retention by age · Open source';
    hot.append(b);
  });
  for (const [title, color, hits, desc] of [
    ['Active','active',t.active,'Earlier sources in the request'],
    ['Active-passive','related',t.related,'Connected ideas held outside the request'],
  ]) {
    const section = tier(title,color,hits.length,desc);
    hits.forEach(h => {
      const origin = h.thread && h.thread !== state.current ? 'Other chat · ' : '';
      const head = el('div','flex',origin + 'Turn ' + h.seq + (h.clipped ? ' · Excerpt' : ''));
      head.append(el('span','space'),icon('open'));
      section.append(button('card', () => source(h), head, el('small','traceDate',traceDate(h)), el('p','',h.question || h.answer),
          el('div','terms',reason(h,color !== 'active'))));
      if (color === 'active' && !state.import_linked && !h.replaces && !h.kind &&
          t.evidence?.some(e => e.seq === h.seq && (origin
            ? e.tier === 'cross' && e.thread === h.thread && e.turn_id === h.turn_id
            : e.tier === 'active' && (h.association || (!h.label && e.reason === 'Recall'))))) {
        rateRecall(section, h, t.seq);
      }
    });
    if (color === 'active' && t.system_size == null && t.skipped.length) section.append(el('p','subtle','Over budget · ' + t.skipped.join(', ')));
  }
  tier('Passive','passive',t.passive,'Other turns stored in the local archive');
}
function filterThreads() {
  const filter = $('threadFilter').value.trim().toLocaleLowerCase();
  let count = 0;
  for (const row of $('threads').children) {
    row.hidden = !row.title.toLocaleLowerCase().includes(filter);
    if (!row.hidden) count++;
  }
  $('filterStatus').textContent = filter && !count ? 'No matching titles' : '';
}
$('threadFilter').oninput = filterThreads;
$('threadFilter').onkeydown = event => {
  if (event.key === 'Escape' && event.target.value) {
    event.stopPropagation();
    event.target.value = '';
    filterThreads();
  }
};

const scroller = $('scroll');
function updateLatest() {
  $('latest').hidden = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 120;
}
scroller.onscroll = updateLatest;
new ResizeObserver(updateLatest).observe(scroller);
$('latest').onclick = () => {
  scroller.scrollTop = scroller.scrollHeight;
  $('chat').querySelector('.exchange:last-child .turnLink')?.focus({preventScroll:true});
};

function render() {
  $('projects').hidden = $('personalChats').hidden = !!state.agent_mode;
  if (state.project) {
    $('projects').setAttribute('aria-current','page');
    $('personalChats').removeAttribute('aria-current');
  } else {
    $('projects').removeAttribute('aria-current');
    $('personalChats').setAttribute('aria-current','page');
  }
  $('projectDetail').hidden = !state.project;
  $('projectDetail').replaceChildren(icon('folder'), el('span','ellipsis', state.project?.name || ''));
  $('projectDetail').setAttribute('aria-label', state.project ? 'Manage project ' + state.project.name : 'Manage project');
  $('newLabel').textContent = state.project ? 'New project chat' : 'New conversation';
  $('rehearsal').hidden = !state.agent_mode;
  const current = state.threads.find(t => t.id === state.current);
  $('threads').replaceChildren(...state.threads.map(t => {
    const row = button(t === current ? 'selected' : '', () => load('state',{thread:t.id}),
      icon('chat'),el('span','ellipsis',t.title));
    row.title = t.title;
    if (t === current) row.setAttribute('aria-current','true');
    return row;
  }));
  filterThreads();
  $('title').textContent = $('title').title = current?.title || 'New conversation';
  $('sample').hidden = !current?.sample;
  $('remove').disabled = !current;
  attachFollowup(state.followups.find(f => f.source_id === selectedFollowup && !f.resolved_by));
  showConnection();
  renderChat();
  renderMemory();
  scroller.scrollTop = scroller.scrollHeight;
  updateLatest();
  $('memory').scrollTop = 0;
}
// This surface can only drive the bundled, synthetic project. No user paths
// or chat messages are accepted as worker input.
$('rehearsal').onclick = () => {
  const panel = el('section', 'rehearsal');
  const notice = el('p', 'subtle', 'A scripted model repairs an in-memory addition function. No files, network calls or test processes are used.');
  popup('Agent rehearsal', notice, panel);
  let sequence = 0;
  async function refresh(operation, fields={}) {
    const ticket = ++sequence;
    panel.inert = true;
    try {
      const job = await api('rehearsal', {operation,...fields});
      if (!panel.isConnected || !dialog.open || ticket !== sequence) return;
      panel.replaceChildren();
      if (job.jobs) {
        panel.append(button('chip', () => refresh('submit', {submission:crypto.randomUUID()}), 'Start a rehearsal'));
        for (const row of job.jobs) {
          const label = row.state + ' · ' + new Date(row.updated_ms).toLocaleString() + ' · ' + row.id.slice(0,8);
          panel.append(button('', () => refresh('status', {run:row.id}), label));
        }
        return;
      }
      const run = job.run;
      panel.append(button('chip', () => refresh('list'), 'All rehearsals'),
        el('h3','',job.state + ' · ' + run.slice(0,8)));
      const timeline = el('ol');
      for (const event of job.events) timeline.append(el('li','',event.reason.replaceAll('_',' ')));
      panel.append(timeline);
      for (const item of job.artifacts) {
        if (item.diff) panel.append(el('pre','',item.diff));
        if (item.undo_exact !== undefined) panel.append(el('p','',
          'Expected syntax tree ' + (item.expected_ast ? 'matched' : 'failed') +
          ' · Undo ' + (item.undo_exact ? 'restored every byte' : 'failed')));
        const details = el('details');
        details.append(el('summary','','Inspect receipt'),el('pre','',JSON.stringify(item,null,2)));
        panel.append(details);
      }
      if (job.state === 'waiting') {
        const digest = job.events.at(-1).artifact_hash;
        panel.append(button('chip', () => refresh('resume',{run,digest,generation:job.generation}),
          'Apply in memory, check and undo'));
      }
      if (['queued','running','waiting'].includes(job.state)) {
        panel.append(button('chip', () => refresh('cancel',{run}), 'Cancel run'));
        if (job.state !== 'waiting') setTimeout(() => {
          if (dialog.open && panel.isConnected && ticket === sequence) refresh('status',{run});
        }, 500);
      }
    } catch (err) {
      panel.replaceChildren(el('p','warning',err.message),button('chip', () => refresh('list'), 'Refresh'));
    } finally {
      if (ticket === sequence) panel.inert = false;
    }
  }
  refresh('list');
};
function resize() {
  input.style.height = 'auto';
  input.style.height = input.scrollHeight + 'px';
  const c = state.connection;
  $('managedEdit').hidden = !state.project || !state.current;
  $('managedEdit').disabled = busy || selectionBusy || !state.project || !state.current || !c || !input.value.trim();
  $('send').disabled = busy || selectionBusy || !c || !input.value.trim() || !!planSelectionHint(c) ||
    !!(state.project && !state.current) ||
    !!(state.local_only && chatHost(c.provider,c.auth_method)) ||
    !!(state.routing && state.routing.next_index == null);
}
input.oninput = resize;
$('managedEdit').onclick = () => proposeManagedEdit(input.value);
input.onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!busy && input.value.trim()) input.form.requestSubmit();
  }
};
input.form.onsubmit = async e => {
  e.preventDefault();
  if ($('send').disabled) return;
  if (matchesSkillCommand(input.value)) { invokeSkill(input.value); return; }
  const c = state.connection;
  const host = chatHost(c.provider,c.auth_method);
  const last = state.turns.at(-1);
  if (!state.routing && host && last && last.mode !== 'sample' && last.provider !== c.provider &&
      !window.confirm('Send this message and selected context from this conversation to ' + host +
        '? Earlier messages and replies may be included. Start a new conversation to keep this history separate.')) return;
  const text = input.value;
  if (state.routing?.mode === 'adaptive' && adaptiveStore().enabled === true) {
    const preferences = adaptivePayload(), thread = state.current, revision = state.connection.revision;
    selectionBusy = true; resize();
    try {
      const preview = await api('routing-preview', {text, adaptive_preferences:preferences});
      const index = preview.routing.next_index, route = preview.routing.routes[index];
      if (!route) throw new Error('No route is available. Review usage and cooldowns.');
      if (input.value !== text || state.current !== thread || state.connection.revision !== revision) throw new Error('The draft or conversation changed. Review it and send again.');
      if (!window.confirm(`Send this message and selected context to ${chatHost(route.provider)} · ${route.model} · Key ${route.key_index + 1}?\nHeadroom ${route.score.numerator}/${route.score.denominator} · ${route.limiting.join(", ")}\n${preview.routing.next_reason}\nSignals: ${preview.shapes.join(', ')}.`)) return;
      load('send', {text, route_index:index, adaptive_preferences:preferences, adaptive_shapes:preview.shapes});
    } catch (err) { error(err); }
    finally { selectionBusy = false; resize(); }
    return;
  }
  load('send',{text});
};
$('new').onclick = () => load('new', {project:state.project?.id});
$('remove').onclick = () => popup('Delete conversation?',
  el('p','','This permanently removes the conversation, its recall index and the saved request from this app.'),
  button('danger',() => { dialog.close(); load('delete'); },'Delete conversation'));
const providers = {offline:'Recall only',local:'Local',openai:'OpenAI',anthropic:'Anthropic',google:'Google Gemini',openrouter:'OpenRouter',xai:'Grok',groq:'Groq',together:'Together AI',mistral:'Mistral',deepseek:'DeepSeek'};
let selectionBusy = false;
const hosts = {openai:'api.openai.com',anthropic:'api.anthropic.com',google:'generativelanguage.googleapis.com',openrouter:'openrouter.ai',xai:'api.grok.com',groq:'api.groq.com',together:'api.together.ai',mistral:'api.mistral.ai',deepseek:'api.deepseek.com'};
const signInLabels = {openai:'Continue with ChatGPT',anthropic:'Connect Claude billing',google:'Continue with Google',openrouter:'Continue with OpenRouter'};
function chatHost(provider, method) {
  return provider === 'google' && method === 'oauth' ? 'aiplatform.googleapis.com' : hosts[provider];
}
function embeddingDestination({model, port}) {
  return 'http://127.0.0.1:' + port + '/v1/embeddings · ' + model;
}
function planSelectionHint(c) {
  if (c?.provider !== 'openai' || c.auth_method !== 'oauth') return '';
  if (!c.model) return 'Choose a ChatGPT model in settings before sending.';
  return c.model_available === false ? 'The saved ChatGPT model is unavailable. Choose another model in settings.' : '';
}
function selectionValue() {
  const pool = state.routing;
  if (!pool) return 'single';
  return pool.mode === 'manual' ? 'manual:' + pool.manual_index : pool.mode;
}
function showChatSelection() {
  const picker = $('chatModel'), effort = $('chatEffort'), pool = state.routing;
  const choices = [];
  if (!pool) choices.push(new Option(state.connection.model || providers[state.connection.provider] || 'Choose a model', 'single'));
  if (pool || state.routing_available) {
    choices.push(new Option('Adaptive', 'adaptive'), new Option('Round robin', 'round_robin'));
    if (pool) pool.routes.forEach((route, index) => {
      const repeated = pool.routes.some((r,i) => i !== index && r.model === route.model && r.provider === route.provider);
      const key = repeated ? ' · Key ' + (route.key_index+1) : '';
      const label = route.model + ' · ' + (providers[route.provider] || route.provider) + key;
      choices.push(new Option(label + (route.enabled === false ? ' (manual only)' : ''), 'manual:' + index));
    });
  }
  choices.push(new Option(pool ? 'Manage routing…' : 'Choose a model…', 'settings'));
  picker.replaceChildren(...choices);
  picker.value = selectionValue();
  picker.disabled = busy || selectionBusy;
  const levels = [...(state.effort_choices || pool?.effort_choices || [])];
  if (!pool && state.effort && !levels.includes(state.effort)) levels.push(state.effort);
  effort.replaceChildren(new Option('Default', ''), ...levels.map(level =>
    new Option(level.charAt(0).toUpperCase() + level.slice(1), level)));
  effort.value = state.effort || pool?.effort || '';
  effort.disabled = busy || selectionBusy || !levels.length;
  if (effort.parentElement) effort.parentElement.hidden = !levels.length && !effort.value;
}
async function selectChat(value, effort) {
  if (busy || selectionBusy) return;
  if (value === 'settings') { showChatSelection(); settings(); return; }
  if (!state.routing && (value === 'adaptive' || value === 'round_robin')) {
    showChatSelection();
    routingPopup(value);
    return;
  }
  const manual = value.startsWith('manual:');
  const data = {revision:state.connection.revision, mode:manual ? 'manual' : value, effort};
  if (manual) data.index = Number(value.slice(7));
  const active = document.activeElement;
  selectionBusy = true;
  showChatSelection(); resize();
  try {
    await api('chat-selection', data);
    await load('state');
  } catch (err) { error(err); }
  finally {
    selectionBusy = false;
    showChatSelection();
    resize();
    if (document.activeElement === document.body && active?.isConnected) active.focus();
  }
}
function showConnection() {
  const c = state.connection;
  showChatSelection();
  const label = providers[c.provider];
  const required = planSelectionHint(c);
  $('modeText').textContent = required ? 'ChatGPT plan' : c.model || label;
  const account = c.provider === 'openai' && c.auth_method === 'oauth';
  $('modeHint').textContent = c.model && !required ? (account ? 'ChatGPT plan' : label) + ' · Model settings' : 'Model settings';
  $('chosen').textContent = c.model && !required ? label + ' · ' + c.model : 'Choose a model';
  const host = chatHost(c.provider, c.auth_method);
  $('hint').textContent = required || (c.model ? (host ? 'Sends selected context to ' + host : 'Using 127.0.0.1 on port ' + c.port) :
      'Recall only · Searches saved turns without generating a reply');
  $('routing').hidden = !state.routing_available;
  if (state.routing) {
    const mode = state.routing.mode === 'adaptive' ? 'Adaptive' : state.routing.mode === 'manual' ? 'Manual' : 'Round robin';
    const next = state.routing.next_index;
    const ready = next != null;
    $('modeText').textContent = ready ? c.model : 'No available key';
    $('modeHint').textContent = mode + ' · Manage API keys';
    $('chosen').textContent = ready ? mode + ' · ' + label + ' · ' + c.model : 'Review API key routing';
    $('hint').textContent = ready ? 'Next · ' + c.model + ' · Sends selected context to ' + host :
      'No available key. Open API key routing to review usage or refresh.';
    if (ready && state.routing.mode === 'adaptive' && adaptiveStore().enabled === true) {
      $('modeText').textContent = $('chosen').textContent = 'Adaptive';
      $('hint').textContent = 'Adaptive · Confirm the model and destination before sending selected context.';
    }
  }
  if (state.embedding && !state.import_linked) $('hint').textContent += ' · Embeddings to ' + embeddingDestination(state.embedding);
  if (!state.routing && state.cross_chat && !state.import_linked && ['local','offline'].includes(c.provider) &&
      !state.threads.find(t => t.id === state.current)?.sample) {
    $('hint').textContent += ' · Recall across non-sample chats';
    if (state.archive_status?.pending) $('hint').textContent += ' · ' + state.archive_status.pending + ' archive turns pending';
    if (state.archive_status?.blocked) $('hint').textContent += ' · Archive indexing blocked. Reapply embedding settings to retry.';
  }
  if (state.routing && state.routing.mode !== 'manual' && !(state.effort_choices || state.routing.effort_choices || []).length) $('hint').textContent += ' · No shared reasoning controls. Adjust the pool or choose a model.';
  if (state.project) $('hint').textContent += ' · ' + state.project.name + (host ? ' · Project context may be sent' : ' · Project context');
  if (state.local_only) $('hint').textContent += ' · Local-only chat. Start a new conversation to use a hosted provider.';
  if (state.agent_mode) $('hint').textContent += ' · Approve requests in the server terminal';
  if (state.vector_status?.blocked) $('hint').textContent += ' · Indexing blocked. Reapply embedding settings to retry.';
}
let catalogLookup = 0;
function settings(embeddingOnly = false) {
  if (busy || !state.connection) return;
  if (state.routing && embeddingOnly !== true) { closeDrawer(); routingPopup(); return; }
  let c = state.connection;
  popup('Model settings', $('configTemplate').content.cloneNode(true));
  const provider = $('provider'), model = $('model'), port = $('port'), secret = $('credential');
  const context = $('context'), target = $('target'), output = $('output'), status = $('configError');
  const auth = $('authMethod');
  const plan = () => provider.value === 'openai' && auth.value === 'oauth';
  const planModel = $('planModel'), refresh = $('refreshModels'), check = $('checkModel');
  const catalogStatus = $('catalogStatus'), checkStatus = $('checkStatus');
  let pendingSignIn = false;
  const embedding = state.embedding;
  const embeddingForm = $('embeddingConfig');
  embeddingForm.noValidate = true; // Switching off must work even with invalid draft fields.
  for (const id of ['embeddingModel','embeddingPort','embeddingRevision','embeddingThreshold']) {
    $(id).required = true;
  }
  const chatForm = $('config');
  const overrides = new Map();
  function sampling() {
    overrides.clear();
    $('overrides').replaceChildren();
    $('sampling').hidden = provider.value === 'offline' || plan();
    if ($('sampling').hidden) return;
    const same = provider.value === c.provider && model.value.trim() === c.model &&
      (provider.value !== 'local' || +port.value === c.port);
    for (const [name, support] of Object.entries(state.control_support?.[provider.value] || {})) {
      const label = el('label', '', name.replaceAll('_',' ') + ' · ' + support);
      const field = el('input');
      field.type = name === 'reasoning_effort' ? 'text' : 'number';
      if (field.type === 'number') field.step = name === 'top_k' ? '1' : 'any';
      field.disabled = support === 'unsupported';
      field.value = same ? c.controls?.[name] ?? '' : '';
      field.placeholder = 'Server default';
      label.append(field);
      $('overrides').append(label);
      overrides.set(name, field);
    }
  }
  const selectedControls = () => Object.fromEntries([...overrides]
    .filter(([,field]) => !field.disabled && field.value.trim() !== '')
    .map(([name,field]) => [name,field.type === 'number' ? field.valueAsNumber : field.value.trim()]));
  model.oninput = sampling;
  if (state.agent_mode) for (const option of provider.options)
    option.disabled = !['offline','local'].includes(option.value);
  let previousFocus;
  function applying(value) {
    if (value) previousFocus = document.activeElement;
    chatForm.inert = embeddingForm.inert = value;
    $('dismiss').disabled = value;
    dialog.oncancel = value ? event => event.preventDefault() : null;
    if (!value && dialog.open) previousFocus.focus();
  }
  $('embeddingEnabled').checked = !!embedding;
  const showEmbeddingFields = () => {
    $('embeddingFields').hidden = $('embeddingCalibration').hidden = !$('embeddingEnabled').checked;
    $('applyEmbedding').hidden = !$('embeddingEnabled').checked && !state.embedding;
  };
  $('embeddingEnabled').onchange = showEmbeddingFields;
  showEmbeddingFields();
  $('embeddingModel').value = embedding?.model || '';
  $('embeddingPort').value = embedding?.port || 1234;
  $('embeddingProfile').value = embedding?.profile || 'plain';
  $('embeddingRevision').value = embedding?.revision || 'unversioned';
  $('embeddingThreshold').value = embedding?.threshold ?? 0.5;
  const embeddingSelection = () => ({
    model:$('embeddingModel').value.trim(), port:+$('embeddingPort').value,
    profile:$('embeddingProfile').value, revision:$('embeddingRevision').value.trim(),
    threshold:+$('embeddingThreshold').value
  });
  const previewDestination = () => {
    const selection = embeddingSelection();
    $('embeddingDestination').textContent = selection.model && $('embeddingPort').value &&
      $('embeddingPort').validity.valid ? 'Local destination · ' + embeddingDestination(selection) :
      'Enter a model ID and valid local port to see the destination.';
  };
  $('embeddingModel').oninput = $('embeddingPort').oninput = previewDestination;
  previewDestination();
  let suggested = null, calibratedIdentity = null;
  $('calibrateEmbedding').onclick = async () => {
    if (!embeddingForm.reportValidity()) return;
    const control = $('calibrateEmbedding'), status = $('calibrationStatus');
    control.disabled = true; $('useCalibration').disabled = true; suggested = null;
    try {
      const selection = embeddingSelection();
      const examples = JSON.parse($('calibrationExamples').value);
      const report = await api('calibrate-embedding',{embedding:selection,examples});
      if (!dialog.open || !control.isConnected) return;
      suggested = report.threshold;
      calibratedIdentity = JSON.stringify([selection.model,selection.port,selection.profile,selection.revision]);
      const h = report.holdout;
      status.textContent = 'Suggested threshold ' + report.threshold + '. Holdout: ' + h.tp + ' true positives, ' + h.fp + ' false positives, ' + h.fn + ' false negatives, ' + h.tn + ' true negatives. Precision ' + (100*h.precision).toFixed(1) + '%, recall ' + (100*h.recall).toFixed(1) + '%. ' + report.warning;
      $('useCalibration').disabled = false;
    } catch (err) { status.textContent = err.message; }
    finally { control.disabled = false; }
  };
  $('useCalibration').onclick = () => {
    const selection = embeddingSelection();
    if (JSON.stringify([selection.model,selection.port,selection.profile,selection.revision]) !== calibratedIdentity) {
      $('calibrationStatus').textContent = 'Embedding settings changed. Calculate again for this model.';
      $('useCalibration').disabled = true; return;
    }
    $('embeddingThreshold').value = suggested;
    $('calibrationStatus').textContent += ' Threshold copied. Apply embedding settings to use it.';
    $('useCalibration').disabled = true;
  };
  embeddingForm.onsubmit = async event => {
    event.preventDefault();
    if ($('embeddingEnabled').checked && !embeddingForm.reportValidity()) return;
    const status = $('embeddingStatus');
    applying(true);
    try {
      const selection = $('embeddingEnabled').checked ? embeddingSelection() : null;
      const next = await api('embedding', {embedding:selection});
      state.embedding = next.embedding;
      state.embedding_revision = next.embedding_revision;
      state.vector_status = next.vector_status;
      showConnection();
      status.textContent = selection ? 'Enabled. Existing turns are queued after the next successful message.' : 'Disabled.';
    } catch (err) { status.textContent = err.message; }
    finally {
      applying(false);
      const applied = document.activeElement === $('applyEmbedding');
      showEmbeddingFields();
      if (applied && $('applyEmbedding').hidden) $('embeddingEnabled').focus();
    }
  };
  function loadConnection() {
    provider.value = c.provider;
    auth.value = c.auth_method || 'api_key';
    port.value = c.port;
    context.value = c.context || '';
    target.value = c.target || '';
    output.value = c.max_output;
    resetFields();
  }
  const reuse = () => c.has_key && c.provider === provider.value && (c.provider !== 'local' || +port.value === c.port) && !secret.value;
  const payload = () => ({provider:provider.value, port:provider.value === 'local' ? +port.value : 1234,
    api_key:secret.value.trim(), reuse:reuse()});
  const connected = () => provider.value === c.provider && c.auth_method === 'oauth';
  const draft = () => ({...payload(), model:plan() ? planModel.value : model.value.trim(),context:+context.value,
    max_output:+output.value,target:+target.value,controls:selectedControls(),revision:c.revision});
  function recalculate() {
    const size = +context.value;
    const estimate = +target.value || Math.min(4096,Math.max(512,Math.floor(size/10)),size - +output.value);
    $('estimate').textContent = size ? 'Target of ' + estimate.toLocaleString() + ' estimated input tokens, reserving ' + (+output.value).toLocaleString() + ' for output. Actual usage varies by model.' :
      'Enter the model’s context size in tokens for automatic budgeting. Leave it blank to use the 8,192-byte fallback.';
    if (plan()) $('estimate').textContent += ' The output reserve is for local budgeting. ChatGPT may generate more tokens.';
  }
  function update(resetControls = true) {
    const offline = provider.value === 'offline', local = provider.value === 'local';
    $('limits').hidden = $('estimate').hidden = offline;
    output.disabled = context.disabled = target.disabled = offline;
    $('localFields').hidden = !local;
    port.required = local;
    port.disabled = !local;
    $('keyLabel').textContent = local ? 'Local API key (optional)' : 'Provider API key';
    secret.placeholder = reuse() ? 'Leave blank to keep the current key' : 'Session only';
    const available = state.oauth_providers?.includes(provider.value) || connected();
    $('authChoice').hidden = !available;
    if (!available) auth.value = 'api_key';
    const account = auth.value === 'oauth';
    model.disabled = $('modelField').hidden = offline || plan();
    model.required = !model.disabled;
    $('outputLabel').textContent = plan() ? 'Output reserve' : 'Max output';
    if (resetControls) sampling();
    recalculate();
    $('destination').textContent = provider.value === 'offline' ? 'Search your conversation without generating replies.' :
      provider.value === 'local' ? 'Use a trusted local chat server. Common ports include 1234, 8000 and 11434.' :
      'Sending a message shares it and selected context with ' + chatHost(provider.value, auth.value) + '. Earlier replies may include material from other chats. Start a fresh conversation if you do not want to share that history. Provider charges may apply.';
    $('keyFields').hidden = provider.value === 'offline' || account;
    $('oauthFields').hidden = !account;
    $('connectedActions').hidden = !connected();
    const note = $('oauthNote');
    note.textContent = provider.value === 'openai' ?
      (connected() ? 'Using your ChatGPT plan. ' : 'Sign in to choose a model. Eligible requests use your ChatGPT plan or credits.') :
      connected() ? 'Connected for this browser session.' :
      provider.value === 'openrouter' ? 'OpenRouter creates a key for this session. Review its limit and expiry when you approve.' :
      provider.value === 'google' ? 'Google Cloud bills the configured project. Approval applies these model settings.' :
      'Sign in in a new tab. Approval applies these model settings.';
    if (provider.value === 'openai' && connected()) {
      const usage = el('a', '', 'Manage usage');
      usage.href = 'https://chatgpt.com/settings/usage';
      usage.target = '_blank';
      usage.rel = 'noopener noreferrer';
      note.append(usage);
    }
    $('apply').textContent = account && !connected() ? signInLabels[provider.value] : 'Apply settings';
    $('cancel').textContent = plan() && connected() && c.model ? 'Done' : 'Cancel';
    $('planFields').hidden = !plan() || !connected();
    if (!$('planFields').hidden) loadCatalog();
    else updatePlanActions();
  }
  function updatePlanActions() {
    const active = plan() && connected();
    $('apply').disabled = pendingSignIn || (active && !planModel.value);
    check.hidden = $('checkNote').hidden = !active || !c.model || planModel.value !== c.model;
    if (active && planModel.value) catalogStatus.textContent = check.hidden ?
      'Apply your selection before testing or sending.' : 'Saved model · ' + c.model;
    checkStatus.textContent = '';
  }
  async function loadCatalog() {
    const request = ++catalogLookup;
    const revision = c.revision;
    const current = () => request === catalogLookup && revision === state.connection.revision;
    const editing = () => current() && dialog.open && refresh.isConnected && plan() && connected();
    status.textContent = '';
    planModel.replaceChildren(new Option('Choose a model', ''));
    refresh.disabled = planModel.disabled = true;
    catalogStatus.textContent = 'Loading models from your ChatGPT account…';
    updatePlanActions();
    try {
      const {models, labels = {}} = await api('oauth/models', {revision});
      if (!current()) return;
      // The catalog also changes send eligibility if the dialog has closed.
      const saved = state.connection;
      if (saved.model) {
        saved.model_available = models.includes(saved.model);
        showConnection();
        resize();
        if (!state.turns.length) renderChat();
      }
      if (!editing()) return;
      planModel.append(...models.map(id => {
        const label = labels[id];
        return new Option(typeof label === 'string' && label && label !== id ? label + ' · ' + id : id, id);
      }));
      if (models.includes(c.model)) planModel.value = c.model;
      planModel.disabled = !models.length;
      catalogStatus.textContent = !models.length ? 'No models are available for this account.' :
        c.model && !planModel.value ? 'The saved model is unavailable. Choose another model to continue.' :
        'Choose a model to use with this account.';
    } catch (err) {
      if (editing()) catalogStatus.textContent = err.message;
    } finally {
      if (editing()) {
        refresh.disabled = false;
        updatePlanActions();
      }
    }
  }
  refresh.onclick = loadCatalog;
  planModel.onchange = () => {
    status.textContent = '';
    if (!planModel.value) catalogStatus.textContent = 'Choose a model to use with this account.';
    updatePlanActions();
  };
  check.onclick = async () => {
    if (pendingSignIn || check.hidden) return;
    applying(true);
    checkStatus.textContent = 'Testing ' + c.model + '…';
    try {
      const result = await api('oauth/check', {revision:c.revision});
      checkStatus.textContent = result.passed ? 'Test passed. The model answered 5.' :
        'The stream completed. The reply wasn’t exactly 5.';
    } catch (err) { checkStatus.textContent = err.message; }
    finally { applying(false); }
  };
  function resetFields() {
    status.textContent = secret.value = '';
    $('available').replaceChildren();
    model.value = provider.value === c.provider && (provider.value !== 'local' || +port.value === c.port) ? c.model : '';
    update();
  }
  provider.onchange = () => {
    port.value = c.provider === 'local' ? c.port : 1234;
    const same = provider.value === c.provider;
    auth.value = same && c.auth_method === 'oauth' ? 'oauth' : 'api_key';
    context.value = same ? c.context || '' : '';
    target.value = same ? c.target || '' : '';
    resetFields();
  };
  auth.onchange = () => { secret.value = ''; status.textContent = ''; update(provider.value === 'openai'); };
  port.oninput = resetFields;
  context.oninput = target.oninput = output.oninput = recalculate;
  $('cancel').onclick = () => { secret.value = ''; dialog.close(); };
  $('discover').onclick = async () => {
    const discover = $('discover');
    discover.disabled = true;
    status.className = '';
    status.textContent = 'Checking the local server…';
    const startPort = port.value;
    try {
      const ids = await api('models',payload());
      if (provider.value !== 'local' || port.value !== startPort || !status.isConnected) return;
      $('available').replaceChildren(...ids.map(id => new Option(id,id)));
      if (ids.length && !ids.includes(model.value)) { model.value = ids[0]; sampling(); }
      status.className = 'ok';
      status.textContent = ids.length ? 'Found ' + ids.length + '. Choose an ID in the model field.' : 'No model IDs found. Enter one manually.';
    } catch(err) { status.textContent = err.message; }
    finally { discover.disabled = false; }
  };
  function applyConnection(connection) {
    state.connection = connection;
    state.effort = connection.controls?.reasoning_effort || '';
    state.effort_choices = connection.effort_choices || [];
    state.model = connection.model;
    state.budget = connection.limit;
    showConnection();
    resize();
    renderMemory();
    if (!state.turns.length) renderChat();
  }
  async function signIn(selection) {
    const tab = window.open('about:blank', '_blank');
    if (!tab) throw new Error('Allow pop-ups for Flicker Chat and try again.');
    tab.opener = null;
    let attempt, navigated = false;
    const cancel = () => {
      if (attempt) api('oauth/cancel', {state:attempt.state}).catch(() => {});
    };
    dialog.addEventListener('close', cancel, {once:true});
    try {
      attempt = await api('oauth/start', selection);
      if (!dialog.open || !status.isConnected) {
        tab.close();
        return;
      }
      tab.location.replace(attempt.url);
      navigated = true;
      status.className = 'ok';
      status.textContent = 'Complete sign-in in the provider tab.';
      while (status.isConnected && dialog.open) {
        await new Promise(resolve => setTimeout(resolve, 1500));
        const result = await api('oauth/status', {state:attempt.state});
        if (result.status === 'connected') {
          attempt = null;
          if (state.connection.revision !== c.revision) return;
          applyConnection(result.connection);
          if (dialog.open && status.isConnected) {
            if (result.connection.provider === 'openai') {
              c = result.connection;
              loadConnection();
              auth.focus();
            } else dialog.close();
          }
          return;
        }
        if (result.status === 'failed') throw new Error('Provider sign-in did not complete. Try again.');
        if (result.status === 'expired') throw new Error('Provider sign-in expired. Start a new sign-in.');
      }
    } finally {
      if (!navigated) tab.close();
      dialog.removeEventListener('close', cancel);
      cancel();
    }
  }
  async function startSignIn(selection) {
    pendingSignIn = true;
    const apply = $('apply'), reconnect = $('reconnectOAuth');
    apply.disabled = reconnect.disabled = true;
    if (selection.provider === 'openai') selection.model = '';
    try { await signIn({...selection, auth_method:'oauth', api_key:'', reuse:false}); }
    catch (err) { status.className = ''; status.textContent = err.message; }
    finally {
      pendingSignIn = reconnect.disabled = false;
      if (apply.isConnected) updatePlanActions();
    }
  }
  $('reconnectOAuth').onclick = () => {
    if (!pendingSignIn && chatForm.reportValidity()) startSignIn(draft());
  };
  $('disconnectOAuth').onclick = async () => {
    applying(true);
    try {
      const result = await api('oauth/disconnect', {revision:c.revision});
      applyConnection(result.connection);
      dialog.close();
      if (!result.revoked) $('error').textContent =
        'Disconnected here. You can revoke the connection in your ' + providers[c.provider] + ' account.';
    } catch (err) { status.textContent = err.message; }
    finally { applying(false); }
  };
  chatForm.onsubmit = async e => {
    e.preventDefault();
    if (pendingSignIn) return;
    status.className = '';
    status.textContent = '';
    const selection = draft();
    if (selection.provider === 'offline') Object.assign(selection, {context:0, target:0, max_output:512});
    if (auth.value === 'oauth') {
      if (plan() && connected() && !selection.model) return;
      Object.assign(selection, {auth_method:'oauth', api_key:'', reuse:false});
      if (!connected()) {
        await startSignIn(selection);
        return;
      }
    }
    applying(true);
    try {
      const connection = await api('settings', selection);
      applyConnection(connection);
      if (plan()) {
        c = connection;
        model.value = c.model;
        updatePlanActions();
        status.className = 'ok';
        status.textContent = 'Settings applied. Test the saved model or choose Done to return to chat.';
        $('cancel').textContent = 'Done';
        previousFocus = planModel;
      } else {
        dialog.close();
        closeDrawer();
      }
      $('error').textContent = '';
    } catch(err) {status.textContent = err.message;}
    finally { applying(false); }
  };
  loadConnection();
  if (embeddingOnly === true) {
    chatForm.hidden = true;
    $('dialogTitle').textContent = 'Embedding settings';
    focusFirstDialogControl(true);
  }
}
$('mode').onclick = $('configure').onclick = settings;
$('chatModel').onchange = event => {
  const value = event.target.value, current = state.effort || state.routing?.effort || '';
  const route = value.startsWith('manual:') ? state.routing?.routes[Number(value.slice(7))] : null;
  const automatic = value === 'adaptive' || value === 'round_robin';
  const keep = automatic && state.routing?.routes.filter(r => r.enabled).every(r => r.effort_choices.includes(current));
  const supported = route?.effort_choices || (keep ? [current] : []);
  selectChat(value, supported?.includes(current) ? current : '');
};
$('chatEffort').onchange = event => selectChat(selectionValue(), event.target.value);
$('routing').onclick = () => { closeDrawer(); routingPopup(); };
dialog.addEventListener('close', () => {
  if ($('credential')) $('credential').value = '';
  const target = dialogReturnFocus;
  dialogReturnFocus = null;
  const active = document.activeElement;
  if (target && target.isConnected && !target.disabled &&
      (!active || active === document.body || !active.isConnected || dialog.contains(active))) {
    try { target.focus(); } catch { /* invoker may be inert after a drawer closed */ }
  }
});
$('dismiss').onclick = () => dialog.close();
const drawers = [
  {name:'nav', toggle:$('menu'), panel:$('conversations'), close:$('closeNav')},
  {name:'inspector', toggle:$('inspect'), panel:$('inspector'), close:$('closePanel')},
];
function syncDrawers(active) {
  document.querySelector('main').inert = !!active;
  for (const drawer of drawers) {
    const open = drawer === active;
    document.body.classList.toggle(drawer.name, open);
    drawer.toggle.setAttribute('aria-expanded', String(open));
    drawer.panel.inert = !open && (!!active || drawer.toggle.offsetWidth > 0);
  }
}
function closeDrawer() {
  const previous = drawers.find(d => document.body.classList.contains(d.name));
  syncDrawers(null);
  if (previous) previous.toggle.focus();
}
for (const drawer of drawers) {
  drawer.toggle.onclick = () => {
    syncDrawers(drawer);
    drawer.close.focus();
  };
  drawer.close.onclick = closeDrawer;
}
$('shade').onclick = closeDrawer;
document.addEventListener('keydown',e => { if (e.key === 'Escape' && !dialog.open) closeDrawer(); });
document.addEventListener('keydown',e => {
  if (dialog.open) return;
  const active = drawers.find(d => document.body.classList.contains(d.name));
  if (active) trapTab(e, active.panel);
});
syncDrawers(null);
window.addEventListener('resize', () => {
  if (dialog.open && dialog.contains(document.activeElement)) {
    document.activeElement.scrollIntoView({block:'nearest', inline:'nearest'});
  }
  const active = drawers.find(d => document.body.classList.contains(d.name));
  syncDrawers(active && active.toggle.offsetWidth ? active : null);
  if (scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 120) {
    scroller.scrollTop = scroller.scrollHeight;
  }
});

$('studies').onclick = async () => {
  const loading = el('p','subtle','Loading case studies…');
  popup('Case studies',loading);
  try {
    const response = await fetch('/studies.json');
    if (!response.ok) throw new Error('The case study report is unavailable.');
    const data = await response.json();
    if (!dialog.open || !loading.isConnected) return;
    const intro = el('p','subtle','Saved run · ' + data.model + ' · ' + data.cases.length + ' synthetic cases. Opening a case makes no model calls.');
    const compare = el('div','compare');
    for (const key of ['recent','tiered']) {
      const stats = data.summary[key];
      const box = el('div');
      box.append(el('strong','',key === 'recent' ? 'Recent only' : 'Tiered recall'),
        el('div','',stats.required_packed + ' / ' + stats.required_sources + ' required sources'),
        el('div','subtle',stats.false_inclusions + ' forbidden sources'));
      compare.append(box);
    }
    const select = el('select');
    select.setAttribute('aria-label','Replay case');
    const content = el('section','study');
    data.cases.forEach((item,i) => select.add(new Option(item.id.replaceAll('-',' '),String(i))));
    select.onchange = () => {
      const item = data.cases[Number(select.value)];
      content.replaceChildren(el('h3','','Question'),el('p','',item.question + (item.expected_rejection ? ' [oversized input]' : '')));
      if (item.source_notes.length) content.append(el('h3','','Required evidence'),el('p','',item.source_notes.join('\n')));
      for (const mode of ['recent','tiered']) {
        const run = item.runs[mode];
        const answer = run.generation;
        content.append(el('h3','',mode === 'recent' ? 'Recent only' : 'Tiered recall'));
        if (answer) {
          const stats = [run.required_packed.length + '/' + item.required.length + ' required sources', Math.round(answer.latency_ms) + ' ms'];
          if (answer.provider_input_tokens != null) stats.push(answer.provider_input_tokens + ' input tokens');
          content.append(el('div','subtle',stats.join(' · ')));
        }
        content.append(el('p','',run.rejected || answer?.answer || answer?.error || 'No answer recorded.'));
      }
      content.append(el('div','subtle','Source coverage measures what the model received. Read the answers to judge how it used that evidence.'));
    };
    select.onchange();
    popup('Case studies',intro,compare,select,content);
  } catch (err) {
    if (dialog.open && loading.isConnected) popup('Case studies',el('p','warning',err.message));
  }
};

// Archive reads never select a conversation or alter the next model request.
const zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
const shortTime = new Intl.DateTimeFormat(undefined, {dateStyle:'medium',timeStyle:'short',timeZone:zone});
const fullTime = new Intl.DateTimeFormat(undefined, {dateStyle:'medium',timeStyle:'medium',timeZone:zone});
function timestamp(row, full=false) {
  if (row.mode === 'sample') return 'Sample';
  if (row.started_ms == null) return 'Undated';
  return full ? fullTime.format(row.started_ms) + ' · ' + zone : shortTime.format(row.started_ms);
}
function fullTimestamp(row) {
  if (row.mode === 'sample' || row.started_ms == null || row.completed_ms == null) return timestamp(row,true);
  return fullTime.formatRange(row.started_ms,row.completed_ms) + ' · ' + zone;
}
function traceDate(hit) {
  const original = state.turns.find(t => t.seq === hit.seq);
  return timestamp(original || hit);
}
function receipt(row) {
  const details = el('details','receipt');
  details.append(el('summary','','Context · ' + row.evidence.length + (row.evidence.length === 1 ? ' passage' : ' passages')),
    el('div','subtle',row.mode === 'model' ?
      'These passages were supplied to the model. They do not verify the answer.' :
      row.mode === 'sample' ? 'These passages illustrate how the sample request was built.' :
      'These passages were packed for local recall. No model was called.'));
  for (const entry of row.evidence) {
    const label = [entry.tier === 'cross' ? 'Other chat' : entry.tier === 'hot' ? 'Hot' : 'Active','Turn ' + entry.seq,
      entry.role === 'user' ? 'You' : 'Assistant',traceDate(entry)];
    if (entry.clipped) label.push('Excerpt');
    if (entry.stale) label.push('Source changed · original excerpt unavailable');
    const chip = button('chip', () => viewOriginal(entry), icon('link'), label.join(' · '));
    if (entry.reason) {
      chip.title = entry.reason;
      chip.append(el('small','',entry.reason));
    }
    details.append(chip);
  }
  return details;
}
function archivePopup(title, content) {
  popup(title,content);
  dialog.classList.add('archive');
}
function searchArchive() {
  if (busy || !state.connection) return;
  archivePopup('Search archive', $('archiveTemplate').content.cloneNode(true));
  const panel = $('finder'), form = $('filters'), status = $('searchStatus'), results = $('results');
  const from = $('from'), through = $('through'), undated = $('undated'), scope = $('scope');
  scope.options[1].textContent = state.project ? 'All chats in this project' : 'Personal chats except samples';
  $('archiveImports').onclick = importsPopup;
  $('archiveExport').onclick = exportCurrentChat;
  $('archiveMarkdown').onclick = exportCurrentMarkdown;
  $('zone').textContent = zone + ' · Local archive only. Search makes no model calls.';
  const match = $('match'), sort = $('sort');
  match.onchange = () => {
    sort.disabled = match.value === 'literal';
    if (sort.disabled) sort.value = 'newest';
  };
  undated.onchange = () => from.disabled = through.disabled = undated.checked;
  let request = 0;
  form.oninput = () => {
    request++;
    status.textContent = '';
    results.replaceChildren();
  };
  async function search(filters, offset=0) {
    const current = ++request;
    status.textContent = 'Searching…';
    if (!offset) results.replaceChildren();
    const more = results.querySelector('.moreResults');
    if (more) more.disabled = true;
    try {
      const page = await api('search',{...filters,offset});
      if (current !== request || !panel.isConnected) return;
      more?.remove();
      const count = offset + page.results.length;
      status.textContent = !count ? 'No matches. Try other words or a wider date range.' :
        count + (count === 1 ? ' result' : ' results') + (page.more ? ' shown' : '');
      for (const result of page.results) {
        const head = el('span','flex');
        head.append(el('strong','ellipsis',result.title),el('span','space'),icon('open'));
        const meta = ['Turn ' + result.seq,result.role === 'user' ? 'You' : 'Assistant',timestamp(result)];
        const row = button('result', () => {
          const scroll = $('details').scrollTop;
          viewOriginal(result, () => {
            clearTurnHash();
            archivePopup('Search archive',panel);
            $('details').scrollTop = scroll;
            row.focus({preventScroll:true});
          });
        },head,el('span','subtle',meta.join(' · ')),el('span','snippet',result.excerpt));
        if (result.superseded_by_seq) row.append(el('span','warning','Replaced by turn ' + result.superseded_by_seq));
        results.append(row);
      }
      if (page.more) results.append(button('chip moreResults', () => search(filters,count),'Show more results'));
    } catch (err) {
      if (current === request) {
        status.textContent = err.message;
        if (more) more.disabled = false;
      }
    }
  }
  form.onsubmit = event => {
    event.preventDefault();
    if (!state.current && scope.value === 'thread') {
      status.textContent = 'Choose a conversation or search all chats in this area.';
      return;
    }
    search({query:$('query').value,scope:scope.value,match:match.value,sort:sort.value,
      zone,undated:undated.checked,date_from:undated.checked ? '' : from.value,
      date_to:undated.checked ? '' : through.value});
  };
  $('query').focus();
}
$('archive').onclick = searchArchive;
const archiveShortcut = /Mac|iPhone|iPad/.test(navigator.userAgentData?.platform || navigator.platform) ? '⌘ K' : 'Ctrl K';
document.querySelector('.archiveCommand kbd').textContent = archiveShortcut;
document.addEventListener('keydown', event => {
  if (event.defaultPrevented || event.repeat || event.isComposing || dialog.open ||
      event.key.toLowerCase() !== 'k' || (!event.metaKey && !event.ctrlKey) ||
      event.altKey || event.shiftKey) return;
  event.preventDefault();
  closeDrawer();
  $('archive').focus();
  searchArchive();
});

function turnHash({thread,seq,role,start,end}) {
  const base = '#/conversation/' + thread + '/turn/' + seq;
  return role && start != null && end != null ? base + '?' + new URLSearchParams({role,start,end}) : base;
}
function clearTurnHash() {
  if (location.hash.startsWith('#/conversation/')) history.replaceState(null,'',location.pathname + location.search);
}
function readTurnHash() {
  const hit = /^#\/conversation\/([a-f0-9]{32})\/turn\/([1-9]\d*)(?:\?role=(user|assistant)&start=(\d+)&end=(\d+))?$/.exec(location.hash);
  if (hit && Number.isSafeInteger(+hit[2])) {
    const [,thread,seq,role,start,end] = hit;
    viewOriginal({thread,seq:+seq,role,start:role ? +start : null,end:role ? +end : null});
  } else if (location.hash.startsWith('#/conversation/')) {
    archivePopup('Archive',el('div','warning','Invalid turn link.'));
  } else if (dialog.open && $('original')) dialog.close();
}
function passage(text, ref) {
  const p = el('p','',text);
  if (!ref || ref.start == null || ref.end == null) return p;
  // SQLite and Python offsets refer to Unicode code points, not JS UTF-16 units.
  const chars = Array.from(text);
  if (ref.start >= 0 && ref.end <= chars.length && ref.start < ref.end) {
    p.replaceChildren(chars.slice(0,ref.start).join(''),
      el('mark','',chars.slice(ref.start,ref.end).join('')),chars.slice(ref.end).join(''));
  } else {
    p.prepend(el('span','warning','Invalid excerpt range. Showing the complete message.\n'));
  }
  return p;
}
async function viewOriginal(ref, back=null) {
  const panel = el('div');
  panel.id = 'original';
  const toolbar = el('div','archiveTools');
  if (back) toolbar.append(button('chip',back,'← Results'));
  toolbar.append(el('strong','ellipsis','Turn ' + ref.seq),el('span','space'));
  const content = el('div','', 'Loading original…');
  panel.append(toolbar,content);
  archivePopup('Archive',panel);
  history.replaceState(null,'',turnHash(ref));
  try {
    const data = await api('around',{thread:ref.thread,seq:ref.seq});
    if (!panel.isConnected || !dialog.open) return;
    const link = location.href;
    const copy = button('chip',async () => {
      try {
        await navigator.clipboard.writeText(link);
        copy.textContent = 'Copied';
      } catch {
        const field = el('input','manualLink');
        field.readOnly = true;
        field.setAttribute('aria-label','Copy turn link');
        field.value = link;
        copy.replaceWith(field);
        field.select();
      }
    },icon('link'),'Copy link');
    toolbar.append(copy);
    $('dialogTitle').textContent = data.title;
    content.replaceChildren();
    for (const row of data.turns) {
      const selected = row.seq === ref.seq;
      const article = el('article',selected ? 'originalTurn selectedTurn' : 'originalTurn');
      const meta = ['Turn ' + row.seq,fullTimestamp(row),row.provider,row.model].filter(Boolean);
      article.append(el('div','turnMeta',meta.join(' · ')));
      if (row.superseded_by_seq) {
        article.append(button('chip replaced', () => viewOriginal({thread:data.thread,seq:row.superseded_by_seq},back),
          'Replaced by turn ' + row.superseded_by_seq,icon('open')));
      }
      for (const role of ['user','assistant']) {
        if (!row[role]) continue;
        article.append(el('h3','',role === 'user' ? 'You' : 'Assistant'),
          passage(row[role],selected && ref.role === role ? ref : null));
      }
      content.append(article);
    }
    const target = content.querySelector('mark') || content.querySelector('.selectedTurn');
    if (target) {
      const scroll = $('details');
      scroll.scrollTop += target.getBoundingClientRect().top - toolbar.getBoundingClientRect().bottom - 18;
    }
  } catch (err) { content.replaceChildren(el('div','warning',err.message)); }
}
dialog.addEventListener('close', () => { if (!dialog.open) clearTurnHash(); });
window.addEventListener('hashchange',readTurnHash);
load('state').then(readTurnHash);

// Imported records are separate from active chats until an explicit local continuation.
function downloadJSON(value, name) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], {type:'application/json'}));
  const link = el('a');
  link.href = url; link.download = name; document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
async function exportCurrentChat() {
  if (!state.current) { window.alert('Select a conversation first.'); return; }
  try { const result = await api('chat-export',{thread:state.current}); downloadJSON(result.chat,'flicker-chat.json'); }
  catch (err) { window.alert(err.message); }
}
async function exportCurrentMarkdown() {
  if (!state.current) { window.alert('Select a conversation first.'); return; }
  try {
    const {chat} = await api('chat-export',{thread:state.current});
    const parts = ['# ' + chat.title.replace(/[\r\n]+/g,' '), '', 'Exported conversation · plaintext · not an archive backup', ''];
    for (const turn of chat.turns) {
      for (const [role, label] of [['user','You'],['assistant','Assistant']]) {
        if (turn[role]) parts.push('## ' + label, '', turn[role], '');
      }
    }
    const url = URL.createObjectURL(new Blob([parts.join('\n')], {type:'text/markdown;charset=utf-8'}));
    const link = el('a'); link.href = url; link.download = 'flicker-chat.md'; document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url),1000);
  } catch (err) { window.alert(err.message); }
}
function importsPopup() {
  const panel = el('div','importsPanel');
  const intro = el('p','subtle','Imports stay read-only and outside automatic recall. Choose Continue locally on one message to use it in a new local-only chat.');
  const controls = el('div','importNav');
  controls.append(button('correct',importFilePopup,'Import chats'),button('chip',searchArchive,'Search Flicker archive'));
  const search = el('input'); search.type = 'search'; search.placeholder = 'Search imported chats';
  search.setAttribute('aria-label','Search imported chats');
  const status = el('div','subtle'); status.setAttribute('role','status');
  const results = el('div');
  panel.append(intro,controls,search,status,results);
  archivePopup('Imported chats',panel);
  let request = 0;
  async function refresh(offset=0) {
    const ticket = ++request;
    status.textContent = 'Loading…';
    try {
      const page = await api('imports',{query:search.value,offset});
      if (ticket !== request || !panel.isConnected) return;
      if (!offset) results.replaceChildren();
      results.querySelector('.moreResults')?.remove();
      const shown = offset + page.chats.length;
      status.textContent = page.total ? `${shown} of ${page.total} imported chats` : 'No imported chats found.';
      for (const chat of page.chats) {
        const row = button('result',() => importedChatPopup(chat.id),
          el('strong','',chat.title || 'Untitled'),
          el('span','subtle',[chat.provider,chat.account,`${chat.count} messages`].filter(Boolean).join(' · ')));
        results.append(row);
      }
      if (shown < page.total) results.append(button('chip moreResults',() => refresh(shown),'Show more'));
    } catch (err) { if (ticket === request && panel.isConnected) status.textContent = err.message; }
  }
  let timer;
  search.oninput = () => { clearTimeout(timer); timer = setTimeout(() => refresh(),200); };
  refresh();
}
function importFilePopup() {
  const panel = el('div','importsPanel');
  panel.append(el('p','subtle','Choose a file you have permission to use. Preview stays in memory for up to 10 minutes. Selected chats are stored unencrypted on this device. Only text is imported.'));
  const guide = el('details','importGuide');
  guide.append(el('summary','','Where to find an export'),el('p','subtle','Flicker Chat JSON exports can be imported as read-only records. Export from Open WebUI Data Controls, ChatGPT Data Controls or Claude Privacy settings. Choose a ZIP or conversation JSON file. Experimental activity support accepts English Gemini Apps prompts in Takeout JSON and labeled Copilot CSV rows with provider, role, content and optional timestamp. Activity entries stay separate.'));
  const aliasLabel = el('label','importLabel','Origin account alias (optional)');
  const alias = el('input'); alias.maxLength = 64; alias.placeholder = 'e.g. personal'; aliasLabel.append(alias);
  const picker = el('input'); picker.type = 'file'; picker.accept = '.zip,.json,.csv,application/zip,application/json,text/csv'; picker.id = 'importFile';
  const drop = el('label','importDrop'); drop.htmlFor = picker.id;
  drop.append(el('strong','','Choose a file or drop it here'),el('span','subtle','ZIP, JSON or CSV · up to 32 MiB'),picker);
  const status = el('div','warning'); status.setAttribute('role','status');
  panel.append(guide,aliasLabel,drop,status,button('chip',importsPopup,'Back to imported chats'));
  archivePopup('Import chats',panel);
  let pending = false;
  async function preview(file) {
    if (!file || pending) return;
    if (file.size > 32 * 1024 * 1024) { status.textContent = 'The file exceeds 32 MiB.'; return; }
    pending = true; picker.disabled = true; status.textContent = 'Reading and checking the file locally…';
    try {
      const {ticket} = await api('import-ticket');
      const response = await fetch('/api/import-preview',{method:'POST',headers:{'Content-Type':'application/octet-stream',
        'X-Import-Ticket':ticket,'X-Import-Session':session,'X-Import-Account':encodeURIComponent(alias.value.trim() || 'default')},body:file});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'Preview failed');
      if (!panel.isConnected || !dialog.open) { await api('import-cancel',{preview:result.preview}); return; }
      importPreviewPopup(result);
    } catch (err) { if (panel.isConnected) status.textContent = err.message; }
    finally { pending = false; picker.disabled = false; }
  }
  picker.onchange = () => preview(picker.files[0]);
  drop.ondragover = event => { event.preventDefault(); drop.classList.add('dragging'); };
  drop.ondragleave = () => drop.classList.remove('dragging');
  drop.ondrop = event => { event.preventDefault(); drop.classList.remove('dragging');
    if (event.dataTransfer.files.length !== 1) { status.textContent = 'Choose one file at a time.'; return; }
    preview(event.dataTransfer.files[0]); };
}
function importPreviewPopup(result) {
  const panel = el('div','importsPanel');
  const status = el('div','warning'); status.setAttribute('role','status');
  let live = true, saving = false;
  async function cancel() { if (!live) return; live = false; try { await api('import-cancel',{preview:result.preview}); } catch { /* expired or already removed */ } }
  const onClose = () => { cancel(); };
  dialog.addEventListener('close',onClose,{once:true});
  const counts = result.chats.reduce((a,c) => { a[c.status] = (a[c.status] || 0) + 1; return a; },{});
  panel.append(el('p','subtle',`${result.chats.length} chats · ${counts.new || 0} new · ${counts.duplicate || 0} duplicates · ${counts.conflict || 0} changed versions. Duplicates are skipped. Changed versions stay separate.`));
  const choices = [];
  const filter = el('input'); filter.type = 'search'; filter.placeholder = 'Filter by title';
  filter.setAttribute('aria-label','Filter by title');
  filter.oninput = () => {
    for (const item of choices) item.row.hidden = !item.title.toLowerCase().includes(filter.value.toLowerCase());
  };
  const selection = el('div','importNav');
  for (const [label,value] of [['Select visible',true],['Clear all',false]]) {
    selection.append(button('chip',() => {
      for (const item of choices) if (!item.check.disabled && (!value || !item.row.hidden)) item.check.checked = value;
    },label));
  }
  const tally = el('div','subtle');
  tally.setAttribute('role','status');
  const recount = () => {
    const count = choices.filter(c => !c.row.hidden && c.check.checked).length;
    tally.textContent = count + ' selected for import. Only visible checked chats will be saved.';
  };
  panel.addEventListener('change',recount);
  filter.addEventListener('input',recount);
  selection.addEventListener('click',recount);
  panel.append(filter,selection,tally);
  for (const chat of result.chats) {
    const row = el('label','importChoice');
    const check = el('input'); check.type = 'checkbox'; check.checked = chat.status !== 'duplicate'; check.disabled = chat.status === 'duplicate';
    choices.push({check,index:chat.index,title:chat.title,row});
    const text = el('span'); text.append(el('strong','',chat.title || 'Untitled'),el('span','subtle',[chat.provider,chat.account,`${chat.count} messages`,chat.status].filter(Boolean).join(' · ')));
    for (const warning of chat.warnings || []) text.append(el('span','warning',warning));
    row.append(check,text); panel.append(row);
  }
  recount();
  const authorityLabel = el('label','privacyChoice');
  const authority = el('input'); authority.type = 'checkbox';
  authorityLabel.append(authority,el('span','','I have the authority to import and store the selected chats on this device.'));
  panel.append(authorityLabel);
  const actions = el('div','importNav');
  const save = button('correct',async () => {
    if (saving) return;
    const selected = choices.filter(c => !c.row.hidden && c.check.checked).map(c => c.index);
    if (!selected.length) { status.textContent = 'Select at least one chat to import.'; return; }
    if (!authority.checked) { status.textContent = 'Confirm that you have authority to import these chats.'; authority.focus(); return; }
    saving = true; save.disabled = true; status.textContent = 'Saving selected chats…';
    try {
      const saved = await api('import-save',{preview:result.preview,selected,authorized:true});
      live = false; dialog.removeEventListener('close',onClose);
      importSavedPopup(saved);
    } catch (err) { status.textContent = err.message; save.disabled = false; saving = false; }
  },'Import selected');
  actions.append(save,button('chip',async () => { await cancel(); dialog.removeEventListener('close',onClose); importsPopup(); },'Cancel'));
  panel.append(status,actions); archivePopup('Review import',panel);
}
function importSavedPopup(saved) {
  const panel = el('div','importsPanel');
  const status = el('div','warning'); status.setAttribute('role','status');
  panel.append(el('p','',`${saved.imported} chats imported · ${saved.skipped} skipped.`),status,
    button('chip',importsPopup,'Browse imported chats'),
    button('danger',async () => {
      if (!window.confirm('Remove all chats in this import batch? This cannot be undone.')) return;
      try { const result = await api('import-delete',{batch:saved.batch}); await load('state'); status.textContent = `${result.deleted} chats removed.`; }
      catch (err) { status.textContent = err.message; }
    },'Undo this import'));
  archivePopup('Import complete',panel);
}
async function importedChatPopup(id) {
  const panel = el('div','importsPanel'); const status = el('div','subtle','Loading…'); status.setAttribute('role','status');
  panel.append(button('chip',importsPopup,'Back to imported chats'),status); archivePopup('Imported chat',panel);
  try {
    const {chat} = await api('import-read',{id});
    if (!panel.isConnected) return;
    $('dialogTitle').textContent = chat.title || 'Imported chat';
    status.textContent = [chat.provider,chat.account,'Read-only imported record'].filter(Boolean).join(' · ');
    const tools = el('div','importNav');
    tools.append(button('chip',() => downloadJSON(chat,'imported-chat.json'),'Export JSON'),button('danger',async () => {
      if (!window.confirm('Remove this imported chat? This cannot be undone.')) return;
      try { await api('import-delete',{id}); await load('state'); importsPopup(); } catch (err) { status.textContent = err.message; }
    },'Remove chat'));
    if (chat.native_chat) tools.prepend(button('chip',() => downloadJSON(chat.native_chat,'flicker-chat.json'),'Export native JSON'));
    panel.append(tools);
    for (const warning of chat.warnings || []) panel.append(el('p','warning',warning));
    if (chat.native_chat) nativeProvenance(panel,chat.native_chat);
    if (chat.active_id) panel.append(el('p','subtle','Active branch ends at ' + chat.active_id));
    const messages = chat.messages || [];
    let index = 0;
    const more = button('chip',showBatch,'Show more messages');
    function showBatch() {
      more.remove();
      const stop = Math.min(index + 100,messages.length);
      for (;index < stop;index++) {
        const message = messages[index];
        const card = el('article','importMessage');
        card.append(el('strong','',message.role || 'Unknown role'),el('div','subtle',[
          typeof message.timestamp === 'number' && Math.abs(message.timestamp) <= 8640000000000 ?
            new Date(chat.native_chat ? message.timestamp : message.timestamp * 1000).toLocaleString() : String(message.timestamp ?? 'Undated'),message.model || '',
          message.id ? 'ID ' + message.id : '',message.parent_id ? 'Parent ' + message.parent_id : 'No parent recorded'
        ].filter(Boolean).join(' · ')),el('p','',message.text || ''));
        if (message.id && message.text.trim()) card.append(button('chip',() => {
          if (!window.confirm('Create a new local-only chat with only this message attached as quoted context for future local sends? Hosted sends and automatic indexing are unavailable. Removing the import detaches the source but keeps replies.')) return;
          dialog.close(); load('import-continue',{id:chat.id,message:message.id});
        },'Continue locally'));
        panel.append(card);
      }
      if (index < messages.length) panel.append(more);
    }
    showBatch();
  } catch (err) { if (panel.isConnected) status.textContent = err.message; }
}
function nativeProvenance(panel, chat) {
  const details = el('details','importGuide');
  details.append(el('summary','','Native correction and evidence provenance'));
  const bySeq = new Map(chat.turns.map(t => [t.seq,t]));
  for (const row of chat.correction_records || [])
    details.append(el('p','',`Turn ${row.older_id} was corrected by turn ${row.newer_id}.`));
  for (const turn of chat.turns) {
    const origin = turn.origin || {};
    details.append(el('p','subtle',`Turn ${turn.id} · user: ${origin.user || 'unknown'} · assistant: ${origin.assistant || 'unknown'} · mode: ${turn.mode}`));
    for (const ref of turn.evidence || []) {
      const source = ref.thread === chat.id ? bySeq.get(ref.seq) : null;
      const label = `Answer turn ${turn.id} · source ${ref.thread}, turn sequence ${ref.seq} · ${ref.role} · ${ref.tier}`;
      if (source && !ref.stale && Number.isInteger(ref.start) && Number.isInteger(ref.end)) {
        details.append(el('p','',label + ` · span ${ref.start}–${ref.end}: ` + Array.from(source[ref.role]).slice(ref.start,ref.end).join('')));
      } else details.append(el('p','warning',label + ' · source unavailable or stale; span not verified.'));
    }
  }
  for (const note of chat.notes || []) details.append(el('p','',`Note on turn ${note.source_id} · ${note.kind} · ${note.span_verified ? note.role + ' span ' + note.start + '–' + note.end : 'unverified span'}: ${note.text}`));
  panel.append(details);
}
async function diagnosticsPopup() {
  const panel = el('div','importsPanel'); const status = el('div','subtle','Loading…'); status.setAttribute('role','status');
  panel.append(el('p','subtle','Attempt receipts and exports are plaintext. Retention and request preview settings apply to all conversations. Change them in Privacy & data.'),status);
  archivePopup('Local diagnostics',panel);
  try {
    const {attempts} = await api('traces');
    if (!panel.isConnected) return;
    status.textContent = `${attempts.length} local attempt receipts`;
    const controls = el('div','importNav');
    controls.append(button('chip',() => downloadJSON({attempts},'flicker-diagnostics.json'),'Export diagnostics'),button('danger',async () => {
      if (!window.confirm('Clear all attempt receipts and last-request previews? Saved conversations and source references remain.')) return;
      try { await api('traces-clear'); state.trace = null; render(); diagnosticsPopup(); } catch (err) { status.textContent = err.message; }
    },'Clear diagnostics'));
    panel.append(controls);
    for (const attempt of attempts) {
      const entry = el('details','importMessage');
      entry.append(el('summary','',[attempt.status,attempt.provider,attempt.model,attempt.started_ms == null ? '' : new Date(attempt.started_ms).toLocaleString()].filter(Boolean).join(' · ')),el('pre','',JSON.stringify(attempt,null,2)));
      panel.append(entry);
    }
  } catch (err) { if (panel.isConnected) status.textContent = err.message; }
}
$('imports').onclick = () => { closeDrawer(); importsPopup(); };
$('diagnostics').onclick = () => { closeDrawer(); diagnosticsPopup(); };

async function privacyPopup(message = '') {
  const panel = el('div','importsPanel');
  const status = el('div','subtle','Loading privacy settings…'); status.setAttribute('role','status');
  panel.append(el('p','', 'Chats, imports, notes and diagnostics are stored in plaintext on this device. Exports are plaintext too. Protect this device and exported files.'),
    el('p','subtle','AI-generated replies can be wrong. Hosted models receive your message and selected context. Their provider may retain or use it under its own terms. Local models receive the request on this device. Recall only does not generate a reply.'),
    el('p','subtle','Conversations and imports remain until removed. Diagnostic receipts follow the retention setting below, with a maximum of 500. Expired receipts are pruned at startup, when a new attempt starts or when diagnostics are accessed. Saved previews are separate. They remain until replaced or cleared. Backups and exported files are separate copies and are not deleted here.'),status);
  archivePopup('Privacy & data',panel);
  try {
    const {inventory,policy} = await api('privacy');
    if (!panel.isConnected || !dialog.open) return;
    status.textContent = message;
    const counts = el('p','subtle', `Conversations ${inventory.threads} · Turns ${inventory.turns} · Imports ${inventory.imports} · Projects ${inventory.projects} · Project files ${inventory.project_files} · Notes ${inventory.notes} · Attempts ${inventory.diagnostics} · Previews (including sample) ${inventory.previews}`);
    const previewLabel = el('label','privacyChoice');
    const preview = el('input'); preview.type = 'checkbox'; preview.checked = policy.request_preview;
    preview.disabled = !policy.preview_allowed;
    previewLabel.append(preview,el('span','','Store the full latest request preview for each conversation (off by default). Turning this off removes existing previews.'));
    const previewHelp = el('p','subtle',policy.preview_allowed ? 'Previews may contain complete conversation context. Settings apply to all chats.' : 'Request previews are disabled by the server configuration.');
    const retentionLabel = el('label','privacySelect','Keep diagnostics for');
    const retention = el('select');
    for (const days of [0,1,7,30]) {
      const option = el('option','',days === 0 ? 'Off — purge diagnostics' : `${days} ${days === 1 ? 'day' : 'days'}`);
      option.value = String(days); retention.append(option);
    }
    retention.value = String(policy.retention_days); retentionLabel.append(retention);
    const save = button('correct',async () => {
      const days = Number(retention.value);
      if ((days < policy.retention_days || (!preview.checked && (policy.request_preview || inventory.previews > 0))) &&
          !window.confirm('This change removes existing diagnostics outside the new retention period or stored request previews. This cannot be undone. Continue?')) return;
      save.disabled = true;
      try {
        await api('privacy-update',{request_preview:preview.checked,retention_days:days,policy_revision:policy.revision});
        await load('state');
        if (panel.isConnected && dialog.open) privacyPopup('Privacy settings saved.');
      } catch (err) { status.textContent = err.message; save.disabled = false; }
    },'Save privacy settings');
    const exportGroup = el('fieldset');
    exportGroup.append(el('legend','','Export selected data as JSON'));
    const scopes = [];
    for (const [scope,label] of [['chats','Conversations and notes'],['imports','Imported chats'],['projects','Projects, instructions and files'],['diagnostics','Diagnostic receipts only (no request previews)']]) {
      const choice = el('label','privacyChoice'); const check = el('input'); check.type = 'checkbox';
      choice.append(check,el('span','',label)); exportGroup.append(choice); scopes.push({scope,check});
    }
    const exportButton = button('chip',async () => {
      const selected = scopes.filter(item => item.check.checked).map(item => item.scope);
      if (!selected.length) { status.textContent = 'Select at least one category to export.'; return; }
      exportButton.disabled = true;
      try { const {bundle} = await api('privacy-export',{scopes:selected}); downloadJSON(bundle,'flicker-data.json'); status.textContent = 'Export downloaded. Store the plaintext file securely.'; }
      catch (err) { status.textContent = err.message; }
      finally { exportButton.disabled = false; }
    },'Export selected');
    exportGroup.append(exportButton);
    const removal = el('div','importNav');
    removal.append(button('chip',diagnosticsPopup,'View or clear diagnostics'),button('chip',importsPopup,'View or remove imports'),
      button('chip',() => { dialog.close(); $('remove').click(); },'Delete current conversation'));
    panel.append(counts,previewLabel,previewHelp,retentionLabel,save,exportGroup,el('p','subtle','Remove data'),removal);
  } catch (err) { if (panel.isConnected) status.textContent = err.message; }
}
$('privacy').onclick = () => { closeDrawer(); privacyPopup(); };
