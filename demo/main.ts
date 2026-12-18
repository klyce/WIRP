import {
  BackendKind,
  ChatMessage,
  clearModelCache,
  createWirpEngine,
  detectCapabilities,
  PRESET_MODELS,
} from '@wirp/index';

const engine = createWirpEngine();
let history: ChatMessage[] = [
  { role: 'system', content: 'You are a helpful, concise AI assistant running locally via WIRP.' },
];
let abortCtrl: AbortController | null = null;

// DOM refs
const capsList = document.getElementById('caps-list')!;
const presetSelect = document.getElementById('preset-select') as HTMLSelectElement;
const customUrlInput = document.getElementById('custom-url') as HTMLInputElement;
const localFileInput = document.getElementById('local-file') as HTMLInputElement;
const backendSelect = document.getElementById('backend-select') as HTMLSelectElement;
const ctxSelect = document.getElementById('ctx-select') as HTMLSelectElement;
const loadBtn = document.getElementById('load-btn') as HTMLButtonElement;
const clearCacheBtn = document.getElementById('clear-cache-btn') as HTMLButtonElement;
const progressWrap = document.getElementById('progress-wrap')!;
const progressFill = document.getElementById('progress-fill')!;
const progressText = document.getElementById('progress-text')!;
const tempInput = document.getElementById('temp-input') as HTMLInputElement;
const tempVal = document.getElementById('temp-val')!;
const maxTokensInput = document.getElementById('max-tokens-input') as HTMLInputElement;

const mDecode = document.getElementById('m-decode')!;
const mPrefill = document.getElementById('m-prefill')!;
const mTtft = document.getElementById('m-ttft')!;
const mLoad = document.getElementById('m-load')!;
const mBackend = document.getElementById('m-backend')!;

const modelTitle = document.getElementById('model-title')!;
const modelSubtitle = document.getElementById('model-subtitle')!;
const messagesEl = document.getElementById('messages')!;
const chatForm = document.getElementById('chat-form') as HTMLFormElement;
const promptInput = document.getElementById('prompt-input') as HTMLTextAreaElement;
const sendBtn = document.getElementById('send-btn') as HTMLButtonElement;
const stopBtn = document.getElementById('stop-btn') as HTMLButtonElement;
const benchBtn = document.getElementById('bench-btn') as HTMLButtonElement;
const resetBtn = document.getElementById('reset-btn') as HTMLButtonElement;

// Populate presets
for (const preset of PRESET_MODELS) {
  const opt = document.createElement('option');
  opt.value = preset.source;
  opt.textContent = `${preset.label} (~${preset.sizeMB} MB)`;
  if (preset.id === 'klyce-300m-q4km') opt.selected = true;
  presetSelect.appendChild(opt);
}

tempInput.addEventListener('input', () => {
  tempVal.textContent = tempInput.value;
});

function pill(text: string, on: boolean): HTMLElement {
  const span = document.createElement('span');
  span.className = `cap-pill${on ? '' : ' off'}`;
  span.textContent = text;
  return span;
}

async function initCaps() {
  const caps = await detectCapabilities();
  capsList.innerHTML = '';
  capsList.appendChild(pill(caps.webgpu ? `WebGPU ✓` : 'WebGPU ✕', caps.webgpu));
  capsList.appendChild(pill(caps.wasmSimd ? 'WASM SIMD128 ✓' : 'WASM SIMD ✕', caps.wasmSimd));
  capsList.appendChild(
    pill(caps.sharedArrayBuffer ? `SAB ${caps.hardwareConcurrency}T ✓` : 'SAB ✕', caps.sharedArrayBuffer),
  );
  capsList.appendChild(pill(caps.opfs ? 'OPFS Cache ✓' : 'OPFS ✕', caps.opfs));
  if (caps.deviceMemoryGB) {
    capsList.appendChild(pill(`RAM ~${caps.deviceMemoryGB}GB`, true));
  }
  capsList.appendChild(pill(`Best: ${caps.recommendedBackend}`, true));
}

function appendMessage(role: 'user' | 'assistant' | 'system', text: string): HTMLElement {
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  div.textContent = text;
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

function formatMB(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

loadBtn.addEventListener('click', async () => {
  const localFile = localFileInput.files?.[0];
  const custom = customUrlInput.value.trim();
  const source = localFile ?? (custom || presetSelect.value);

  loadBtn.disabled = true;
  progressWrap.classList.remove('hidden');
  progressFill.style.width = '0%';
  progressText.textContent = 'Starting...';

  try {
    const stats = await engine.loadModel(source, {
      backend: backendSelect.value as 'auto' | BackendKind,
      maxContextLength: parseInt(ctxSelect.value, 10),
      onProgress(p) {
        progressFill.style.width = `${Math.round(p.percent)}%`;
        if (p.phase === 'downloading') {
          progressText.textContent = p.fromCache
            ? `OPFS Cache hit (${formatMB(p.totalBytes)})`
            : `Downloading ${formatMB(p.loadedBytes)} / ${formatMB(p.totalBytes)} (${Math.round(p.percent)}%)`;
        } else if (p.phase === 'uploading') {
          progressText.textContent = `Loading tensors ${p.tensorIndex}/${p.tensorCount} (${p.tensorName ?? ''})`;
        } else {
          progressText.textContent = `${p.phase}...`;
        }
      },
    });

    const cfg = engine.modelConfig!;
    modelTitle.textContent = stats.modelName;
    modelSubtitle.textContent = `${cfg.architecture.toUpperCase()} • ${cfg.nLayers}L • ${cfg.hiddenSize}d • ${cfg.vocabSize} vocab • ${formatMB(stats.totalBytes)} (${stats.fromCache ? 'OPFS Cache' : 'Network'})`;
    mLoad.textContent = `${(stats.loadMs / 1000).toFixed(2)}s`;
    mBackend.textContent = `${stats.backend} — ${stats.deviceLabel}`;
    progressText.textContent = `Ready in ${(stats.loadMs / 1000).toFixed(2)}s`;

    promptInput.disabled = false;
    promptInput.placeholder = 'Ask anything... (Shift+Enter for newline)';
    sendBtn.disabled = false;
    benchBtn.disabled = false;
    resetBtn.disabled = false;

    history = [
      { role: 'system', content: 'You are a helpful, concise AI assistant running locally via WIRP.' },
    ];
    appendMessage(
      'system',
      `Loaded ${stats.modelName} on ${stats.deviceLabel} in ${(stats.loadMs / 1000).toFixed(2)}s.`,
    );
  } catch (err) {
    progressText.textContent = `Error: ${(err as Error).message}`;
    appendMessage('system', `Load failed: ${(err as Error).message}`);
  } finally {
    loadBtn.disabled = false;
  }
});

clearCacheBtn.addEventListener('click', async () => {
  await clearModelCache();
  appendMessage('system', 'OPFS model cache cleared.');
});

resetBtn.addEventListener('click', () => {
  engine.resetConversation();
  history = [
    { role: 'system', content: 'You are a helpful, concise AI assistant running locally via WIRP.' },
  ];
  messagesEl.innerHTML = '';
  appendMessage('system', 'KV cache & conversation reset.');
});

async function runGeneration(userText: string) {
  history.push({ role: 'user', content: userText });
  appendMessage('user', userText);
  const assistantDiv = appendMessage('assistant', '');

  abortCtrl = new AbortController();
  sendBtn.classList.add('hidden');
  stopBtn.classList.remove('hidden');
  promptInput.disabled = true;
  benchBtn.disabled = true;

  try {
    const res = await engine.chat(history, {
      temperature: parseFloat(tempInput.value),
      maxTokens: parseInt(maxTokensInput.value, 10) || 256,
      signal: abortCtrl.signal,
      onToken(piece) {
        assistantDiv.textContent += piece;
        messagesEl.scrollTop = messagesEl.scrollHeight;
      },
    });

    history.push({ role: 'assistant', content: res.text });

    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = `${res.stats.generatedTokens} tok • ${res.stats.decodeTokPerSec.toFixed(1)} tok/s decode • ${res.stats.prefillTokPerSec.toFixed(1)} tok/s prefill • TTFT ${res.stats.ttftMs.toFixed(0)}ms`;
    assistantDiv.appendChild(meta);

    mDecode.textContent = `${res.stats.decodeTokPerSec.toFixed(1)} t/s`;
    mPrefill.textContent = `${res.stats.prefillTokPerSec.toFixed(1)} t/s`;
    mTtft.textContent = `${res.stats.ttftMs.toFixed(0)} ms`;
  } catch (err) {
    if ((err as Error).name !== 'AbortError') {
      assistantDiv.textContent += `\n[Error: ${(err as Error).message}]`;
    }
  } finally {
    abortCtrl = null;
    sendBtn.classList.remove('hidden');
    stopBtn.classList.add('hidden');
    promptInput.disabled = false;
    benchBtn.disabled = false;
    promptInput.focus();
  }
}

chatForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const text = promptInput.value.trim();
  if (!text || !engine.isLoaded) return;
  promptInput.value = '';
  void runGeneration(text);
});

promptInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});

stopBtn.addEventListener('click', () => {
  abortCtrl?.abort();
});

benchBtn.addEventListener('click', async () => {
  if (!engine.isLoaded) return;
  engine.resetConversation();
  const benchPrompt =
    'Write a concise 3-bullet explanation of how WebGPU compute shaders accelerate quantized large language models.';
  history = [{ role: 'system', content: 'You are a concise technical assistant.' }];
  await runGeneration(benchPrompt);
});

void initCaps();

// Register Cross-Origin Isolation service worker on static hosts (e.g., GitHub Pages)
// so SharedArrayBuffer multi-threaded WASM workers activate automatically.
if (
  typeof window !== 'undefined' &&
  !window.crossOriginIsolated &&
  window.isSecureContext &&
  'serviceWorker' in navigator
) {
  const key = 'wirp_coi_reloaded';
  navigator.serviceWorker
    .register('./coi-sw.js')
    .then((reg) => {
      if (reg.active && !navigator.serviceWorker.controller && !sessionStorage.getItem(key)) {
        sessionStorage.setItem(key, '1');
        window.location.reload();
      }
      reg.addEventListener('updatefound', () => {
        const nw = reg.installing;
        nw?.addEventListener('statechange', () => {
          if (nw.state === 'activated' && !window.crossOriginIsolated && !sessionStorage.getItem(key)) {
            sessionStorage.setItem(key, '1');
            window.location.reload();
          }
        });
      });
    })
    .catch(() => {
      // Fall back gracefully to WebGPU or single-threaded WASM
    });
}
