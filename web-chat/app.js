(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const form = $('form'), input = $('prompt'), messagesEl = $('messages'), scroll = $('scroll');
  const send = $('send'), stop = $('stop'), newChat = $('newChat'), welcome = $('welcome');
  const dialog = $('settingsDialog'), modelSelect = $('modelSelect'), context = $('contextSize');
  const maxOutput = $('maxOutput'), temperature = $('temperature'), apply = $('applySettings');
  let history = [], controller = null, requestId = null, models = [];
  let state = {phase:'connecting', context:4096}, preferences = {maxOutput:768, temperature:0.8};
  try {
    const saved = JSON.parse(localStorage.getItem('kasalix-generation-settings'));
    if (Number.isInteger(saved?.maxOutput) && saved.maxOutput > 0) preferences.maxOutput = saved.maxOutput;
    if (typeof saved?.temperature === 'number' && saved.temperature >= 0 && saved.temperature <= 2) preferences.temperature = saved.temperature;
  } catch (_) {}

  async function api(path, body) {
    const options = body === undefined ? {cache:'no-store'} : {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)
    };
    const response = await fetch(path, options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error?.message || data.error || 'The local server returned an error.');
    return data;
  }

  function canSend() {
    return state.phase === 'ready' && !state.generating && !controller;
  }

  function renderStatus() {
    const names = {idle:'Choose a model', loading:'Loading model', ready:'On device', error:'Model failed', disconnected:'Disconnected', connecting:'Connecting'};
    const ready = state.phase === 'ready';
    const contextSize = state.activeContext || state.context;
    $('connectionStatus').textContent = names[state.phase];
    $('sideStatus').textContent = names[state.phase];
    $('statusCheck').textContent = ready ? '✓' : '·';
    for (const id of ['connectionDot','sideDot']) $(id).classList.toggle('offline', !ready);
    $('modelName').textContent = state.model?.label || 'Model settings';
    $('contextSummary').textContent = ready
      ? `${contextSize.toLocaleString()} context · up to ${Math.min(preferences.maxOutput, contextSize - 1).toLocaleString()} output tokens` : '';
    const notice = $('modelNotice');
    notice.textContent = {
      idle:'Choose a local model in Model settings to start chatting.',
      loading:`Loading ${state.model?.label || 'model'}…`,
      error:state.error,
      disconnected:'The local chat server is disconnected.',
    }[state.phase] || '';
    notice.hidden = !notice.textContent;
    notice.classList.toggle('failed', state.phase === 'error' || state.phase === 'disconnected');
    send.disabled = !canSend();
    input.disabled = Boolean(controller);
    $('modelSettings').disabled = Boolean(controller);
    newChat.disabled = $('mobileNew').disabled = Boolean(controller);
    stop.hidden = !controller;
  }

  async function refreshStatus() {
    try { state = await api('/api/status'); }
    catch (_) { state = {...state, phase:'disconnected'}; }
    renderStatus();
  }

  function settingsError(message = '') {
    const error = $('settingsError');
    error.textContent = message;
    error.hidden = !message;
  }

  function modelDetail() {
    const model = models.find(item => item.id === modelSelect.value);
    $('modelDetail').textContent = model?.error || (model
      ? `${model.id} · ${(model.bytes / 1024 ** 3).toFixed(1)} GiB`
      : 'Add a supported GGUF to the Model folder, then rescan.');
    apply.disabled = !model || Boolean(model.error);
  }

  async function loadModels(selected) {
    const refresh = $('refreshModels');
    apply.disabled = refresh.disabled = true;
    settingsError();
    try {
      ({models} = await api('/api/models'));
      modelSelect.replaceChildren(...models.map(model => {
        const option = new Option(model.label + (model.error ? ' (unavailable)' : ''), model.id);
        option.disabled = Boolean(model.error);
        return option;
      }));
      const available = models.filter(model => !model.error);
      modelSelect.value = available.find(model => model.id === selected)?.id ||
        available.find(model => model.label === 'MiniCPM-V 4.7 · 4-bit')?.id || available[0]?.id || '';
      modelDetail();
    } catch (error) { settingsError(error.message); }
    finally { refresh.disabled = false; }
  }

  function openSettings() {
    context.value = state.context;
    maxOutput.value = preferences.maxOutput;
    temperature.value = preferences.temperature;
    dialog.showModal();
    loadModels(state.model?.id);
  }

  $('modelSettings').addEventListener('click', openSettings);
  $('closeSettings').addEventListener('click', () => dialog.close());
  $('refreshModels').addEventListener('click', () => loadModels(modelSelect.value));
  modelSelect.addEventListener('change', modelDetail);
  $('settingsForm').addEventListener('submit', async event => {
    event.preventDefault();
    settingsError();
    const selected = modelSelect.value;
    const contextSize = context.valueAsNumber;
    const output = maxOutput.valueAsNumber;
    if (output >= contextSize) {
      settingsError('Maximum output must be smaller than context size.');
      return;
    }
    apply.disabled = true;
    try {
      if (state.phase !== 'ready' || selected !== state.model?.id || contextSize !== state.context) {
        state = await api('/api/model', {model:selected, context:contextSize});
      }
      preferences = {maxOutput:output, temperature:temperature.valueAsNumber};
      try { localStorage.setItem('kasalix-generation-settings', JSON.stringify(preferences)); } catch (_) {}
      dialog.close();
      renderStatus();
    } catch (error) {
      settingsError(error.message);
    } finally { modelDetail(); }
  });

  async function poll(first = false) {
    await refreshStatus();
    if (first && state.phase === 'idle' && !dialog.open) openSettings();
    setTimeout(poll, 1500);
  }
  renderStatus();
  poll(true);
  function renderText(target, text) {
    target.replaceChildren();
    const chunks = text.split('```');
    chunks.forEach((chunk, i) => {
      if (i % 2 === 0) { target.append(document.createTextNode(chunk)); return; }
      const newline = chunk.indexOf('\n');
      const content = newline >= 0 ? chunk.slice(newline + 1) : chunk;
      const pre = document.createElement('pre'), code = document.createElement('code');
      code.textContent = content; pre.append(code); target.append(pre);
    });
  }
  function addMessage(role, text = '') {
    welcome.hidden = true; welcome.style.display = 'none';
    const row = document.createElement('div'), avatar = document.createElement('div');
    const bubble = document.createElement('div'), label = document.createElement('span');
    row.className = 'message ' + role; avatar.className = 'avatar'; bubble.className = 'bubble';
    avatar.textContent = role === 'user' ? 'YOU' : '✳';
    if (role === 'assistant') { label.className = 'message-label'; label.textContent = state.model?.label || 'Assistant'; bubble.append(label); }
    const content = document.createElement('div'); bubble.append(content);
    if (text) renderText(content, text);
    row.append(avatar, bubble); messagesEl.append(row);
    return {row, bubble, content};
  }
  function nearBottom() { return scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 150; }
  function scrollDown() { scroll.scrollTop = scroll.scrollHeight; }
  function resize() { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 180) + 'px'; }
  function reset() { if (controller) return; history = []; messagesEl.replaceChildren(); welcome.hidden = false; welcome.style.display = ''; input.value = ''; resize(); input.focus(); }
  newChat.addEventListener('click', reset);
  $('mobileNew').addEventListener('click', reset);
  input.addEventListener('input', resize);
  input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); } });
  document.querySelectorAll('[data-prompt]').forEach(button => button.addEventListener('click', () => { input.value = button.dataset.prompt; input.focus(); resize(); }));
  stop.addEventListener('click', () => {
    if (!controller) return;
    const id = requestId;
    controller.abort();
    api('/api/stop', {id}).catch(() => {});
  });
  form.addEventListener('submit', async e => {
    e.preventDefault(); const prompt = input.value.trim(); if (!prompt || !canSend()) return;
    addMessage('user', prompt); history.push({role:'user', content:prompt}); input.value = ''; resize();
    const answer = addMessage('assistant'); answer.content.className = 'waiting'; answer.content.textContent = 'Thinking'; scrollDown();
    controller = new AbortController();
    requestId = crypto.randomUUID();
    renderStatus();
    let full = '', reasoning = '', complete = false, reasoningEl = null, finishReason;
    try {
      const response = await fetch('/v1/chat/completions', {method:'POST', signal:controller.signal,
        headers:{'Content-Type':'application/json'}, body:JSON.stringify({model:state.model.id, requestId, messages:history,
          stream:true, max_tokens:Math.min(preferences.maxOutput, state.activeContext - 1), temperature:preferences.temperature,
          chat_template_kwargs:{enable_thinking:$('thinking').checked}})});
      if (!response.ok) {
        const info = await response.json();
        throw new Error(info.error?.message || info.error || `Server error ${response.status}`);
      }
      if (!response.body) throw new Error('The browser did not receive a response stream.');
      const reader = response.body.getReader(), decoder = new TextDecoder(); let buffer = '';
      while (true) {
        const part = await reader.read(); buffer += decoder.decode(part.value || new Uint8Array(), {stream:!part.done});
        let boundary;
        while ((boundary = buffer.indexOf('\n')) !== -1) {
          const line = buffer.slice(0,boundary).replace(/\r$/, ''); buffer = buffer.slice(boundary+1);
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trimStart(); if (data === '[DONE]') { complete = true; continue; } if (!data) continue;
          const event = JSON.parse(data); if (event.error) throw new Error(event.error.message || JSON.stringify(event.error));
          const choice = event.choices?.[0];
          finishReason = choice?.finish_reason || finishReason;
          const delta = choice?.delta || {}; const shouldScroll = nearBottom();
          if (delta.reasoning_content) {
            reasoning += delta.reasoning_content;
            if (!reasoningEl) { reasoningEl = document.createElement('div'); reasoningEl.className = 'thinking-output'; answer.bubble.insertBefore(reasoningEl,answer.content); }
            reasoningEl.textContent = reasoning;
          }
          if (delta.content) { full += delta.content; answer.content.className = ''; renderText(answer.content, full); }
          if (shouldScroll) scrollDown();
        }
        if (part.done) break;
      }
      if (!complete) throw new Error('The response ended unexpectedly. Please try again.');
      if (!full) throw new Error('The model returned no visible answer. Try a shorter prompt or disable thinking.');
      history.push({role:'assistant',content:full});
      if (finishReason === 'length') {
        const note = document.createElement('div');
        note.className = 'message-error';
        note.textContent = 'Reply reached the output or context limit.';
        answer.bubble.append(note);
      }
    } catch (error) {
      history.pop(); answer.content.className = ''; if (!full) answer.content.textContent = '';
      const note = document.createElement('div'); note.className = 'message-error';
      note.textContent = error.name === 'AbortError' ? 'Stopped. This partial response is not included in the conversation.' : `${error.message} This turn was not saved.`;
      answer.bubble.append(note); scrollDown();
    } finally { controller = null; requestId = null; await refreshStatus(); input.focus(); }
  });
})();
