"use strict";

// The server owns session credentials and usage; this view never repopulates keys.
function routingPopup(preferredMode) {
  if (busy) return;
  const panel = el('div', 'routingPanel');
  const status = el('p', 'routingStatus');
  status.setAttribute('role', 'status');
  status.setAttribute('aria-live', 'polite');
  const clearSecrets = () => panel.querySelectorAll('input[type=password]').forEach(field => { field.value = ''; });

  if (state.routing) {
    const pool = state.routing;
    panel.append(el('p', '', `Routing is active in ${pool.mode === 'adaptive' ? 'adaptive' : pool.mode === 'manual' ? 'manual' : 'round robin'} mode. Usage is for this session.`));
    panel.append(el('p', 'subtle', 'Reported usage is counted when available. Held tokens are estimates reserved for unavailable or uncertain usage. Provider limits are hints and may change.'));
    panel.append(el('p', '', `Next choice · ${pool.next_reason}`));
    panel.append(el('p', 'subtle', `Latency tie-break ${pool.latency_tiebreak ? 'enabled' : 'disabled'} for this pool. It uses successful observed request times only when all tied routes have at least 3 samples.`));
    const savedPreferences = adaptiveStore();
    const preferences = el('section');
    preferences.append(el('h3', '', 'Optional content preferences'));
    const enabledLabel = el('label', 'routingMember'), enabled = el('input');
    enabled.type = 'checkbox'; enabled.checked = savedPreferences.enabled === true;
    enabledLabel.append(enabled, el('span', '', 'Use my content preferences in Adaptive mode'));
    preferences.append(enabledLabel, el('p','subtle','Only routes with at least 98% of the best available headroom can be preferred. Choose strengths for each model and rate answers in each conversation. Ratings and preferences stay in this browser, scoped to this archive. A destination confirmation appears before every preference-based send.'));
    const strengthInputs = [], models = new Set();
    pool.routes.forEach(route => {
      const id = JSON.stringify([route.provider,route.model]);
      if (models.has(id)) return;
      models.add(id);
      const group = el('fieldset'); group.append(el('legend','',`${route.provider} · ${route.model}`));
      adaptiveShapes.forEach(shape => {
        const label = el('label','',shape + ' strength '), select = el('select');
        for (const [value, text] of [[0,'None'],[1,'Preferred'],[2,'Strong']]) select.append(new Option(text,value));
        select.value = String(savedPreferences.strengths?.[id]?.[shape] || 0);
        label.append(select); group.append(label); strengthInputs.push({id,shape,select});
      });
      preferences.append(group);
    });
    const savePreferences = button('chip', () => {
      try {
        const saved = adaptiveStore(); saved.enabled = enabled.checked; saved.strengths ||= {};
        for (const {id,shape,select} of strengthInputs) { saved.strengths[id] ||= {}; saved.strengths[id][shape] = Number(select.value); }
        saveAdaptiveStore(saved); showConnection(); status.textContent = 'Adaptive preferences saved in this browser.';
      } catch (err) { status.textContent = err.message; }
    }, 'Save content preferences');
    const resetOutcomes = button('chip', () => {
      try { const saved = adaptiveStore(); saved.ratings ||= {}; delete saved.ratings[state.current]; saveAdaptiveStore(saved); renderChat(); status.textContent = 'Answer outcomes cleared for this conversation.'; }
      catch (err) { status.textContent = err.message; }
    }, 'Clear this conversation’s answer outcomes');
    preferences.append(savePreferences,resetOutcomes);
    const list = el('ol', 'routingSummary');
    const amount = value => value == null ? 'unknown' : Number(value).toLocaleString();
    const members = [];
    pool.routes.forEach((route, index) => {
      const item = el('li', 'routingSummaryItem');
      item.append(el('h3', '', `${route.provider} · ${route.model}${pool.next_index === index ? ' · Next' : ''}`));
      const memberLabel = el('label', 'routingMember');
      const member = el('input'); member.type = 'checkbox'; member.checked = route.enabled !== false;
      memberLabel.append(member, el('span', '', `Include ${route.provider} · ${route.model} in automatic routing`));
      item.append(memberLabel); members.push(member);
      if (route.key_index !== index && Number.isInteger(route.key_index)) {
        item.append(el('p', 'subtle', 'Shares the key and usage totals of model ' + (route.key_index+1) + '.'));
      }
      const labels = {ready:'Ready',budget:'Insufficient session budget',cooldown:'Cooling down',blocked:'Check credentials or credits',busy:'Request in progress'};
      item.append(el('p', '', `${labels[route.status]} · ${amount(route.token_limit)} session tokens · ${amount(route.reserve_tokens)} required to start`));
      item.append(el('p', '', `${amount(route.used_tokens)} reported tokens · ${amount(route.held_tokens)} held for uncertain usage`));
      const factorLabels = {session:'session budget', tokens:'token window', requests:'request window'};
      item.append(el('p', '', `Adaptive score ${route.score.numerator}/${route.score.denominator} · Limited by ${route.limiting.map(name => factorLabels[name]).join(', ')}`));
      for (const resource of ['tokens', 'requests']) {
        const remaining = route['remaining_' + resource], limit = route['rate_limit_' + resource];
        const expiry = route['expires_' + resource + '_seconds'];
        item.append(el('p', '', `Provider ${resource} · ${amount(remaining)} remaining of ${amount(limit)} · ${expiry == null ? 'no active window' : 'expires in ' + amount(expiry) + ' seconds'}`));
      }
      item.append(el('p', 'subtle', `Successful timing samples · ${amount(route.latency_samples)}${route.latency_mean_ms == null ? '' : ' · mean ' + route.latency_mean_ms.toFixed(1) + ' ms'}`));
      if (route.wait_seconds) item.append(el('p','','Refresh in ' + amount(route.wait_seconds) + ' seconds.'));
      item.append(el('p', 'subtle', `Context ${route.context ? amount(route.context) : 'unknown'} · Input target ${route.target ? amount(route.target) : 'automatic'} · Max output ${amount(route.max_output)}`));
      list.append(item);
    });
    const refresh = button('chip', async () => {
      refresh.disabled = true;
      await load('state');
      if (panel.isConnected && dialog.open) routingPopup();
    }, 'Refresh usage');
    const disable = button('danger', async () => {
      disable.disabled = refresh.disabled = true;
      try {
        await api('routing-disable');
        await load('state');
        if (panel.isConnected && dialog.open) routingPopup();
      } catch (_) {
        status.textContent = 'Could not disable routing. Please try again.';
        disable.disabled = refresh.disabled = false;
      }
    }, 'Disable routing');
    const saveMembers = button('correct', async () => {
      if (!members.some(member => member.checked)) { status.textContent = 'Select at least one model for automatic routing.'; return; }
      saveMembers.disabled = true;
      try {
        await api('routing-members', {revision:state.connection.revision, enabled:members.map(member => member.checked)});
        await load('state');
        if (panel.isConnected && dialog.open) routingPopup();
      } catch (err) {
        status.textContent = err.message || 'Could not update automatic routing. Please try again.';
        saveMembers.disabled = false;
      }
    }, 'Save automatic routing models');
    const embeddings = button('chip', () => settings(true), 'Local embedding settings');
    panel.append(el('p', 'subtle', 'Choose which models participate in Adaptive and Round robin. Unchecked models remain available in the chat model picker. Changing membership resets effort to its default.'), list, saveMembers, preferences, el('p', 'subtle', 'Disable routing to return to recall only. To start a new pool or reset its session budgets, disable this pool first.'), refresh, embeddings, disable, status);
    popup('Chat routing', panel);
    return;
  }

  dialog.addEventListener('close', clearSecrets, {once:true});
  panel.append(el('p', '', 'Choose 2–6 hosted models for chat. Each route has a model and session token budget. This replaces your current model settings. Disabling routing returns to recall only.'));
  panel.append(el('p', 'subtle', 'You may reuse a key for different models from the same provider. Shared keys must use the same session token budget and share usage and rate limits.'));
  panel.append(el('p','subtle','Round robin takes turns. Adaptive favors the largest remaining share of the session budget and reported rate limits. A failed send is never retried automatically.'));
  panel.append(el('p', 'subtle', 'Each selected provider can receive your messages and selected conversation context and may retain them under its terms. Requests may cost money. Providers and keys may not share a prompt cache, so rotation can reduce cache savings.'));
  panel.append(el('p','subtle','To start a request, the budget must cover the full input allowance plus maximum output. Unknown context reserves 8,192 input tokens for this check. Session budgets are estimates, not provider spending caps.'));
  panel.append(el('p', 'subtle', 'Choose models for automatic routing below. Unchecked models remain available in the chat model picker. Changing membership later resets effort to its default.'));
  const form = el('form', 'routingForm');
  const modeLabel = el('label', '', 'Routing mode');
  const mode = el('select');
  for (const [value, label] of [['round_robin', 'Round robin'], ['adaptive', 'Adaptive']]) {
    const option = el('option', '', label); option.value = value; mode.append(option);
  }
  if (preferredMode === 'adaptive' || preferredMode === 'round_robin') mode.value = preferredMode;
  modeLabel.append(mode);
  const latencyLabel = el('label', 'routingMember');
  const latency = el('input'); latency.type = 'checkbox';
  latencyLabel.append(latency, el('span', '', 'Use observed latency to break exact adaptive headroom ties (after 3 successful samples per tied model)'));
  const routes = el('div', 'routingRoutes');
  const entries = [];
  const consent = el('input'); consent.type = 'checkbox'; consent.required = true;
  form.oninput = event => { if (event.target !== consent) consent.checked = false; };
  const add = button('chip', () => addRoute(), 'Add another model'); add.type = 'button';
  function updateControls() {
    consent.checked = false;
    add.disabled = entries.length >= 6;
    entries.forEach((entry, index) => {
      entry.legend.textContent = `Model ${index + 1}`;
      entry.remove.disabled = entries.length <= 2;
      entry.remove.setAttribute('aria-label', `Remove model ${index + 1}`);
    });
  }
  function addRoute() {
    if (entries.length >= 6) return;
    const group = el('fieldset', 'routingRoute');
    const legend = el('legend'); group.append(legend);
    function field(labelText, type, placeholder = '') {
      const label = el('label', '', labelText), input = el('input');
      input.type = type; input.required = true; input.placeholder = placeholder;
      if (type === 'number') { input.min = '1'; input.step = '1'; input.inputMode = 'numeric'; }
      label.append(input); group.append(label); return input;
    }
    const providerLabel = el('label', '', 'Provider');
    const provider = el('select');
    for (const [value, label] of [['openai','OpenAI'],['openrouter','OpenRouter'],['anthropic','Anthropic'],['google','Google'],['xai','xAI'],['groq','Groq'],['together','Together'],['mistral','Mistral'],['deepseek','DeepSeek']]) {
      const option = el('option', '', label); option.value = value; provider.append(option);
    }
    if (entries.length === 1) provider.value = 'openrouter';
    providerLabel.append(provider); group.append(providerLabel);
    const model = field('Model ID', 'text', 'Provider model ID');
    const key = field('API key', 'password', 'Paste API key');
    key.autocomplete = 'off'; key.spellcheck = false;
    const context = field('Model context in tokens (0 if unknown)', 'number');
    const target = field('Target input in tokens (0 for automatic)', 'number');
    const output = field('Maximum output (tokens)', 'number');
    const limit = field('Session token budget for this key', 'number');
    context.min = target.min = '0';
    context.max = target.max = output.max = '10000000'; limit.max = '1000000000000';
    context.value = target.value = '0'; output.value = '512'; limit.value = '100000';
    key.minLength = 8; key.maxLength = 4096; model.maxLength = 256; output.min = '64';
    provider.onchange = () => { key.value = ''; model.value = ''; };
    const memberLabel = el('label', 'routingMember');
    const member = el('input'); member.type = 'checkbox'; member.checked = true;
    memberLabel.append(member, el('span', '', 'Include this model in automatic routing')); group.append(memberLabel);
    const remove = button('chip', () => {
      key.value = '';
      entries.splice(entries.indexOf(entry), 1); group.remove(); updateControls(); add.focus();
    }, 'Remove model');
    remove.type = 'button'; group.append(remove);
    const entry = {group, legend, provider, model, key, context, target, output, limit, member, remove};
    entries.push(entry); routes.append(group); updateControls();
    if (entries.length > 2) provider.focus();
  }
  addRoute(); addRoute();
  const consentLabel = el('label', 'routingConsent');
  consentLabel.append(consent, el('span', '', 'I authorize sending this session’s ordinary chats and selected context to all providers and models listed above.'));
  const submit = el('button', 'correct', 'Enable routing'); submit.type = 'submit';
  form.append(modeLabel, latencyLabel, routes, add, consentLabel, submit, status);
  form.onsubmit = async event => {
    event.preventDefault();
    if (!form.reportValidity() || !consent.checked || submit.disabled) return;
    const selected = entries.map(entry => ({provider:entry.provider.value, model:entry.model.value.trim(), api_key:entry.key.value.trim(), context:Number(entry.context.value), target:Number(entry.target.value), max_output:Number(entry.output.value), token_limit:Number(entry.limit.value), enabled:entry.member.checked}));
    if (!selected.some(route => route.enabled)) { status.textContent = 'Select at least one model for automatic routing.'; return; }
    if (selected.some(route => !route.model || route.api_key.length < 8)) { status.textContent = 'Enter a model ID and an API key of at least 8 characters for each route.'; return; }
    for (let i = 0; i < selected.length; i++) {
      for (let j = 0; j < i; j++) {
        const a = selected[i], b = selected[j];
        if (a.api_key === b.api_key && (a.provider !== b.provider || a.model === b.model || a.token_limit !== b.token_limit)) {
          status.textContent = 'A shared key needs the same provider and session budget, with a different model for each route.'; return;
        }
      }
    }
    for (const route of selected) {
      if (route.context && (route.max_output >= route.context || route.target > route.context - route.max_output)) {
        status.textContent = 'For each known context, output and target must fit within the context.'; return;
      }
      const allowance = route.context ? (route.target || Math.min(Math.max(512, Math.floor(route.context / 10)), 4096, route.context - route.max_output)) : 8192;
      if (route.token_limit < allowance + route.max_output) { status.textContent = 'Each session budget must cover the full input allowance and maximum output for one request.'; return; }
    }
    submit.disabled = add.disabled = true;
    try {
      await api('routing', {mode:mode.value, latency_tiebreak:latency.checked, authorized:true, routes:selected});
      clearSecrets();
      await load('state');
      if (panel.isConnected && dialog.open) routingPopup();
    } catch (err) {
      status.textContent = err.message || 'Could not enable routing. Check the settings and try again.';
      submit.disabled = false; updateControls();
    }
  };
  panel.append(form);
  popup('Chat routing', panel);
}
