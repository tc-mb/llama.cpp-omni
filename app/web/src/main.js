// The shell: one conversation, history in a drawer, settings behind the gear.
// The layout is LComni's (app/ios): the bar carries the product name, a reply
// carries no bubble, and every finished answer ends with a quiet measurement line.

import { brandMark } from './brand.js';
import { toHtml } from './markdown.js';
import { prepareImage } from './image.js';
import { Engine, MODEL, IS_IOS, ensureCrossOriginIsolation, probeWebGPU, formatEngine } from './engine.js';
import {
  loadConversations, saveConversations, createConversation, newMessage,
  titleFrom, formatWhen,
} from './store.js';

const $ = id => document.getElementById(id);

/* The product name in the bar, as on the phone: the app's, never the model's.
   The model is named where the answer is, which is the only place it matters. */
const BRAND = 'LComni';

const SUGGESTIONS = [
  ['这是什么', '这是什么？用一两句话说明。'],
  ['翻译文字', '翻译图里的文字，先给原文，再给译文。'],
  ['提取文字', '把图里的文字原样提取出来，保留分行。'],
  ['总结内容', '用几句话总结这张图的内容。'],
];

const SETTING_KEYS = ['source', 'backend', 'ctx', 'imageSize', 'maxTokens'];

const clampNum = (raw, lo, hi, fallback) => {
  const n = Number(raw);
  return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : fallback;
};
const storedImageSize = (() => {
  const raw = localStorage.getItem('minicpmv.imageSize');
  if (raw === null) return 448;
  const n = Number(raw);
  return [0, 448, 896].includes(n) ? n : 448;
})();

const settings = {
  source: ['modelscope', 'hfmirror'].includes(localStorage.getItem('minicpmv.source'))
    ? localStorage.getItem('minicpmv.source') : 'modelscope',
  backend: ['auto', 'gpu', 'cpu'].includes(localStorage.getItem('minicpmv.backend'))
    ? localStorage.getItem('minicpmv.backend') : 'auto',
  ctx: clampNum(localStorage.getItem('minicpmv.ctx') ?? 4096, 1024, 16384, 4096),
  imageSize: storedImageSize,
  maxTokens: clampNum(localStorage.getItem('minicpmv.maxTokens') ?? 512, 32, 2048, 512),
};

const state = {
  conversations: loadConversations(),
  currentId: null,
  sending: false,
  abort: null,
  draft: null,          // { data, thumb, url }
  backend: null,        // 'gpu' | 'cpu' | null
  loading: false,
  stage: '',
  blocked: '',          // set on devices that cannot run the model (iPhone / iPad)
};

const logLines = [];
const engine = new Engine({ log });

// ---------- small helpers ----------

function log(...parts) {
  const line = parts.map(p => (typeof p === 'string' ? p : JSON.stringify(p))).join(' ');
  logLines.push(`${new Date().toLocaleTimeString('zh-CN', { hour12: false })}  ${line}`);
  if (logLines.length > 300) logLines.splice(0, logLines.length - 300);
  const pre = $('log');
  if (pre) pre.textContent = logLines.join('\n');
  noteLoadStage(line);
}

// ---------- loading stage / elapsed time / screen wake lock ----------

// Loading a model takes 40-120 s on a phone (start wasm, read weights, upload
// to the GPU, compile shaders); a single "正在加载模型…" looks frozen. Map the
// engine log milestones to a stage with the elapsed seconds. Log order is not
// strictly monotonic — the vision projector repeats llama_model_loader /
// load_hparams — so the stage only moves forward.
const LOAD_STAGES = [
  [/Calling wllamaStart|Loading "wllama\.wasm"/, '启动推理引擎'],
  [/Loading model|llama_model_loader|load_hparams|llama_model_load/, '读取模型权重'],
  [/load_tensors|WebGPU model buffer/, '上传权重到显卡'],
  [/llama_kv_cache|llama_memory_recurrent|sched_reserve/, '分配显存与计算图'],
  [/clip_ctx|clip_model_loader/, '加载视觉编码器'],
  [/warmup:|reserve_compute_meta/, '预热计算图（编译着色器）'],
];
let loadStartedAt = 0;
let loadTicker = 0;
let loadStage = '';
let loadStageRank = -1;

function paintLoadElapsed() {
  if (!state.loading || state.stage !== 'load' || !loadStage) return;
  const seconds = Math.max(0, Math.floor((performance.now() - loadStartedAt) / 1000));
  const hint = $('empty-hint');
  if (hint) hint.textContent = `${loadStage} · 已用 ${seconds} 秒…`;
}

function noteLoadStage(line) {
  if (!state.loading || state.stage !== 'load') return;
  let rank = -1;
  for (let i = 0; i < LOAD_STAGES.length; i += 1) {
    if (LOAD_STAGES[i][0].test(line)) rank = i;
  }
  if (rank < 0 || rank < loadStageRank) return;
  loadStageRank = rank;
  loadStage = LOAD_STAGES[rank][1];
  paintLoadElapsed();
}

function startLoadTicker() {
  loadStartedAt = performance.now();
  loadStage = '';
  loadStageRank = -1;
  clearInterval(loadTicker);
  loadTicker = setInterval(paintLoadElapsed, 1000);
}

function stopLoadTicker() {
  clearInterval(loadTicker);
  loadTicker = 0;
  loadStage = '';
  loadStageRank = -1;
}

// Keep the screen awake while loading or generating: on a phone a lock or a
// suspended background tab interrupts the minute-long load.
let wakeLock = null;
async function acquireWakeLock() {
  if (!navigator.wakeLock || wakeLock || document.visibilityState !== 'visible') return;
  try {
    const lock = await navigator.wakeLock.request('screen');
    wakeLock = lock;
    lock.addEventListener('release', () => { if (wakeLock === lock) wakeLock = null; });
  } catch { /* unsupported or refused: not fatal */ }
}
async function releaseWakeLock() {
  const lock = wakeLock;
  wakeLock = null;
  try { await lock?.release(); } catch { /* ignore */ }
}
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && (state.loading || state.sending)) acquireWakeLock();
});

let toastTimer = 0;
function toast(text, ms = 2600) {
  const el = $('toast');
  el.textContent = text;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), ms);
}

const current = () => state.conversations.find(c => c.id === state.currentId) ?? null;

function persist() {
  saveConversations(state.conversations);
  renderConversations();
  renderCounts();
}

// ---------- empty state / thread ----------

function render() {
  const thread = $('thread');
  const conversation = current();

  if (!conversation || (!conversation.messages.length && !state.sending)) {
    thread.replaceChildren(emptyState());
    return;
  }

  const last = conversation.messages.length - 1;
  thread.replaceChildren(...conversation.messages.map((message, index) =>
    messageNode(message, { streaming: state.sending && index === last && message.role === 'assistant' })));
  requestAnimationFrame(scrollToEnd);
}

function emptyState() {
  const wrap = document.createElement('div');
  wrap.className = 'empty';
  wrap.innerHTML = `
    <div class="mark">${brandMark(56)}</div>
    <h2>想聊点什么？</h2>
    <p>打字，或者把图片给它看。</p>
    <div id="empty-progress" hidden>
      <div class="progress"><i></i></div>
    </div>
    <button class="primary" id="btn-start">开始使用</button>
    <p class="hint" id="empty-hint">首次使用需要下载约 1.6 GB 的权重</p>
  `;

  const startButton = wrap.querySelector('#btn-start');
  const hint = wrap.querySelector('#empty-hint');

  if (state.blocked) {
    startButton.disabled = true;
    startButton.textContent = '当前设备暂不支持';
    hint.textContent = state.blocked;
  } else if (state.loading) {
    startButton.disabled = true;
    startButton.textContent = '准备中…';
    wrap.querySelector('#empty-progress').hidden = false;
    hint.textContent = stageText();
  } else if (engine.ready) {
    startButton.remove();
    wrap.querySelector('#empty-progress').remove();
    hint.remove();
  } else {
    startButton.addEventListener('click', startEngine);
  }

  return wrap;
}

function stageText() {
  switch (state.stage) {
    case 'isolate': return '正在启用跨源隔离…';
    case 'gpu': return '正在检查 WebGPU…';
    case 'download': return '正在下载模型（只需一次）…';
    case 'download-retry': return '下载中断，正在自动重试…';
    case 'cached': return '已找到浏览器缓存，正在加载…';
    case 'load': return '正在加载模型…';
    case 'fallback': return 'GPU 加载失败，改用 CPU 重试…';
    default: return '正在准备…';
  }
}

function messageNode(message, { streaming = false } = {}) {
  if (message.role === 'user') {
    const node = document.createElement('div');
    node.className = 'msg user';
    node.dataset.id = message.id;

    if (message.thumb) {
      const photo = document.createElement('img');
      photo.className = 'photo';
      photo.src = message.thumb;
      photo.alt = '发送的图片';
      node.append(photo);
    }

    if (message.text) {
      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.textContent = message.text;
      node.append(bubble);

      // Reached from the bubble rather than the bar, so the row itself stays quiet
      // until you point at it — the phone puts the same menu behind a long press.
      // A picture with no words has nothing to edit, so it gets no pencil.
      const tools = document.createElement('div');
      tools.className = 'msg-tools';
      tools.append(iconAction('i-compose', '编辑', () => editMessage(message.id)));
      node.append(tools);
    }

    return node;
  }

  const node = document.createElement('div');
  node.className = 'msg assistant';
  node.dataset.id = message.id;
  node.innerHTML = `
    <div class="who"><span class="mark">${brandMark(18)}</span><span class="name"></span></div>
    <div class="body"></div>
    <div class="live mono" hidden></div>
  `;
  node.querySelector('.name').textContent = MODEL.label;

  const body = node.querySelector('.body');
  body.innerHTML = toHtml(message.text);
  if (streaming) body.classList.add('caret');

  if (!streaming) node.append(statsNode(message));
  return node;
}

function statsNode(message) {
  const line = document.createElement('div');
  line.className = 'stats';

  if (message.stopped) {
    const stopped = document.createElement('span');
    stopped.textContent = '已停止 · ';
    line.append(stopped);
  }

  const measure = document.createElement('span');
  const stats = message.stats;
  measure.textContent = stats
    ? `${MODEL.label} · ${Math.round(stats.tokensPerSecond)} tok/s · ${stats.seconds.toFixed(1)} 秒`
    : MODEL.label;
  line.append(measure);

  const copy = iconAction('i-copy', '复制', async () => {
    try {
      await navigator.clipboard.writeText(message.text);
      toast('已复制');
    } catch {
      toast('复制失败，请手动选中');
    }
  });

  const again = iconAction('i-refresh', '重新生成', () => regenerate(message.id));

  line.append(copy, again);
  return line;
}

function iconAction(icon, label, onClick) {
  const button = document.createElement('button');
  button.className = 'action';
  button.type = 'button';
  button.title = label;
  button.setAttribute('aria-label', label);
  button.innerHTML = `<svg><use href="#${icon}"/></svg>`;
  button.addEventListener('click', onClick);
  return button;
}

// ---------- sending ----------

async function startEngine() {
  if (state.loading || engine.ready) return;
  if (state.blocked) { toast(state.blocked); return; }
  state.loading = true;
  startLoadTicker();
  acquireWakeLock();
  render();
  log('开始加载', settings);

  try {
    const result = await engine.load({
      source: settings.source,
      backend: settings.backend,
      ctx: settings.ctx,
      maxTokens: settings.maxTokens,
      onProgress: ({ loaded, total }) => progress(loaded, total),
      onStage: stage => {
        state.stage = stage;
        // A GPU failure restarts the load on the CPU; stage progress starts over.
        if (stage === 'fallback') { loadStage = ''; loadStageRank = -1; }
        const hint = $('empty-hint');
        if (hint) hint.textContent = stageText();
      },
    });

    state.backend = result.backend;
    state.loading = false;
    state.stage = '';
    updateChrome();
    render();

    if (!result.vision) {
      toast('没有检测到视觉能力（mmproj 未生效），只能文字对话');
    }
    $('input')?.focus();
  } catch (error) {
    state.loading = false;
    state.stage = '';
    render();
    toast(String(error.message ?? error), 5200);
    log('加载失败', String(error.stack ?? error));
  } finally {
    stopLoadTicker();
    releaseWakeLock();
  }
}

function progress(loaded, total) {
  const bar = document.querySelector('#empty-progress i');
  const hint = $('empty-hint');
  if (!bar) return;

  const mb = n => (n / 1e6).toFixed(0);
  if (total > 0) {
    bar.classList.remove('unknown');
    bar.style.width = `${Math.min(100, (loaded / total) * 100).toFixed(1)}%`;
    if (hint) hint.textContent = `正在下载模型 ${mb(loaded)} / ${mb(total)} MB（只需一次）`;
  } else {
    bar.classList.add('unknown');
    if (hint) hint.textContent = `正在下载模型 ${mb(loaded)} MB…`;
  }
}

function setSending(value) {
  state.sending = value;
  const send = $('btn-send');
  send.disabled = !value && (!engine.ready || !hasInput());
  send.classList.toggle('stopping', value);
  send.innerHTML = `<svg><use href="#${value ? 'i-stop' : 'i-arrow-up'}"/></svg>`;
  send.title = value ? '停止生成' : '发送';
  send.setAttribute('aria-label', send.title);
  $('btn-attach').disabled = value || !engine.ready;
  $('input').disabled = value;
}

const hasInput = () => {
  const text = $('input').value.trim();
  return Boolean(text || state.draft);
};

async function send() {
  if (state.sending || !engine.ready) return;

  const input = $('input');
  const text = input.value.trim();
  if (!text && !state.draft) return;

  const draft = state.draft;
  const conversation = current();
  const userText = text || '请描述这张图片。';

  conversation.messages.push(newMessage('user', userText, draft ? { thumb: draft.thumb } : {}));
  input.value = '';
  autogrow();
  clearDraft();
  state.sending = true;
  render();
  setSending(true);

  await streamAnswer(conversation, userText, draft?.data);
}

/* Ask again for the same turn: drop this answer and everything after it, keep
   the question. The picture is not re-sent — only the thumbnail survives a
   reload, so a vision turn degrades to its text. */
function regenerate(messageId) {
  if (state.sending) return toast('正在生成，先停止当前回答');
  const conversation = current();
  const at = conversation.messages.findIndex(m => m.id === messageId);
  if (at < 0) return;

  let userAt = -1;
  for (let i = at - 1; i >= 0; i -= 1) {
    if (conversation.messages[i].role === 'user') { userAt = i; break; }
  }
  if (userAt < 0) return;

  const question = conversation.messages[userAt].text;
  conversation.messages.splice(userAt + 1);
  state.sending = true;
  render();
  setSending(true);
  streamAnswer(conversation, question, null);
}

/* Change a question that has already been sent. Everything after it stops being
   a valid history the moment the words change, so those turns are dropped and the
   reply is produced again from the edit — which is why there is a confirmation
   whenever there is anything to lose.

   The picture is not re-sent: only the thumbnail survives a reload, so editing a
   vision turn turns it back into text. That is stated in the toast rather than
   silently swallowing the image. */
function editMessage(messageId) {
  if (state.sending) return toast('正在生成，先停止当前回答');
  // Editing only matters because the answer is rebuilt, which needs the model —
  // the same reason the send button stays disabled until it is loaded.
  if (!engine.ready) return toast('模型还没准备好，稍后再编辑');

  const conversation = current();
  const index = conversation.messages.findIndex(m => m.id === messageId);
  if (index < 0) return;
  const message = conversation.messages[index];

  const node = $('thread').querySelector(`.msg[data-id="${messageId}"]`);
  const bubble = node?.querySelector('.bubble');
  if (!bubble) return;

  const editor = document.createElement('div');
  editor.className = 'bubble editing';
  editor.innerHTML = `
    <textarea class="edit-field" aria-label="编辑消息"></textarea>
    <div class="edit-actions">
      <button class="ghost" type="button" data-act="cancel">取消</button>
      <button class="primary" type="button" data-act="save">保存</button>
    </div>
  `;

  const field = editor.querySelector('.edit-field');
  field.value = message.text;

  // Grows with its text. Done here rather than with `field-sizing: content` so the
  // field behaves the same wherever the page is opened.
  const autosize = () => {
    field.style.height = 'auto';
    field.style.height = `${field.scrollHeight}px`;
  };
  field.addEventListener('input', autosize);

  const close = () => {
    editor.replaceWith(bubble);
    $('input')?.focus();
  };

  const save = () => {
    const text = field.value.trim();
    if (!text) return toast('消息不能为空');

    // Nothing after it means nothing to lose, so no prompt.
    const later = conversation.messages.length - index - 1;
    if (later > 0 && !confirm(`保存后，这条之后的 ${later} 条消息会被删除，模型会重新回答。继续？`)) return;

    message.text = text;
    conversation.messages.splice(index + 1);
    conversation.updatedAt = Date.now();
    conversation.title = titleFrom(conversation.messages);
    persist();

    state.sending = true;
    render();
    setSending(true);
    streamAnswer(conversation, text, null);

    if (message.thumb) toast('图片只保留了缩略图，这轮按纯文字重答');
  };

  bubble.replaceWith(editor);

  autosize();
  field.focus();
  field.setSelectionRange(field.value.length, field.value.length);

  editor.querySelector('[data-act="cancel"]').addEventListener('click', close);
  editor.querySelector('[data-act="save"]').addEventListener('click', save);

  field.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      event.preventDefault();
      close();
    }
    // Return inserts a line break here, unlike the composer: a question that has
    // already been sent has no reason to be one line, and losing it to a stray
    // Return would be the opposite of what this control is for.
    if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      save();
    }
  });
}

async function streamAnswer(conversation, userText, imageData) {
  acquireWakeLock();
  const answer = newMessage('assistant', '');
  conversation.messages.push(answer);
  render();

  const node = $('thread').lastElementChild;
  const body = node.querySelector('.body');
  const live = node.querySelector('.live');
  body.classList.add('caret');

  state.abort = new AbortController();
  let firstAt = null;
  let fullText = '';

  try {
    const stats = await engine.ask({
      messages: modelMessages(conversation, userText, imageData),
      maxTokens: settings.maxTokens,
      signal: state.abort.signal,
      onDelta: (_, full, tokens) => {
        fullText = full;
        // Repainting on every token is wasteful; the eye cannot read faster than this.
        const now = performance.now();
        if (now - lastPaint < 60) return;
        lastPaint = now;
        body.innerHTML = toHtml(full);
        if (firstAt === null) firstAt = now;
        const seconds = (now - firstAt) / 1000;
        if (seconds > 0.2) {
          live.hidden = false;
          live.textContent = `${Math.round(tokens / seconds)} tok/s`;
        }
        if (nearEnd()) scrollToEnd();
      },
      onProgress: p => {
        if (p.total && p.processed < p.total) {
          live.hidden = false;
          live.textContent = `读图中 ${p.processed}/${p.total}`;
        }
      },
    });

    answer.text = stats.text;
    answer.stats = stats;
    body.classList.remove('caret');
    body.innerHTML = toHtml(stats.text);
    live.remove();
    node.append(statsNode(answer));

    conversation.updatedAt = Date.now();
    conversation.title = titleFrom(conversation.messages);
    persist();
  } catch (error) {
    if (state.abort?.signal.aborted) stopTurn(conversation, answer, body, live, fullText);
    else failTurn(error, answer, body, live, node);
  } finally {
    state.abort = null;
    state.sending = false;
    setSending(false);
    if (!state.loading) releaseWakeLock();
    if (nearEnd()) scrollToEnd();
    $('input')?.focus();
  }
}

let lastPaint = 0;

function stopTurn(conversation, answer, body, live, fullText) {
  body.classList.remove('caret');
  live.remove();

  if (fullText) {
    answer.text = `${fullText} …`;
    answer.stopped = true;
    body.innerHTML = toHtml(answer.text);
  } else {
    answer.text = '';
    answer.stopped = true;
    body.textContent = '已停止。';
  }

  conversation.updatedAt = Date.now();
  conversation.title = titleFrom(conversation.messages);
  persist();
}

function failTurn(error, answer, body, live, node) {
  body.classList.remove('caret');
  body.classList.add('is-error');
  live.remove();
  if (engine.handleDeviceLoss(error)) {
    body.textContent = '出错了：显卡设备被系统回收（多半是显存不够）。关掉占显卡的程序，再刷新页面。';
    updateChrome();
    toast('显卡设备被系统回收，刷新页面后可恢复', 6000);
  } else {
    body.textContent = `出错了：${error.message ?? error}`;
  }
  log('生成失败', String(error.stack ?? error));
}

// A browser tab has no tokenizer, so budget the history with character counts.
// Without this, a long conversation (or one long paste) overflows n_ctx and the
// engine fails instead of simply dropping the oldest turns.
const CJK_RE = /[\u2e80-\u9fff\uf900-\ufaff\uff00-\uff60\uffe0-\uffe6]/;
function estimateTokens(text) {
  let cjk = 0, other = 0;
  for (const ch of String(text || '')) (CJK_RE.test(ch) ? cjk++ : other++);
  return cjk * 0.6 + other / 3.6;
}

function fitHistory(history, budget) {
  if (!(budget > 0)) return [];
  let used = 0, keep = 0;
  for (let i = history.length - 1; i >= 0; i -= 1) {
    const cost = estimateTokens(history[i].content) + 8;   // per-message template overhead
    if (used + cost > budget) break;
    used += cost;
    keep += 1;
  }
  let start = history.length - keep;
  // The retained suffix must start with a user turn, or the model sees half a pair.
  while (start < history.length && history[start].role !== 'user') start += 1;
  return history.slice(start);
}

/** Text history plus the picture, which only ever rides on the current turn. */
function modelMessages(conversation, userText, imageData) {
  // The last two stored turns are the question being asked and the empty reply
  // streamAnswer has just appended, so the question must not be counted again.
  const raw = conversation.messages
    .slice(0, -2)
    .map(m => ({ role: m.role, content: m.text }));

  // Leave room for the reply and the picture (448 px ≈ 66 image tokens; scale the
  // estimate up for larger settings). 32 tokens covers the chat template.
  const imageEstimate = imageData
    ? (settings.imageSize === 0 ? 2048 : settings.imageSize >= 896 ? 1024 : 640)
    : 0;
  const budget = settings.ctx - 32 - estimateTokens(userText) - imageEstimate - settings.maxTokens;
  const history = fitHistory(raw, budget);

  const last = imageData
    ? [{ type: 'image', data: imageData }, { type: 'text', text: userText }]
    : userText;

  return [...history, { role: 'user', content: last }];
}

// ---------- composer ----------

function autogrow() {
  const el = $('input');
  el.style.height = 'auto';
  el.style.height = `${Math.min(168, el.scrollHeight)}px`;
}

function clearDraft() {
  if (state.draft?.url) URL.revokeObjectURL(state.draft.url);
  state.draft = null;
  $('attachments').replaceChildren();
  renderSuggestions();
}

async function attach(file) {
  if (!file || !file.type.startsWith('image/')) return;
  try {
    const prepared = await prepareImage(file, settings.imageSize);
    if (state.draft?.url) URL.revokeObjectURL(state.draft.url);
    state.draft = prepared;

    const thumb = document.createElement('div');
    thumb.className = 'thumb';
    thumb.innerHTML = `<img alt="待发送的图片"><button type="button" aria-label="移除图片">×</button>`;
    thumb.querySelector('img').src = prepared.url;
    thumb.querySelector('button').addEventListener('click', () => {
      clearDraft();
      setSending(false);
    });
    $('attachments').replaceChildren(thumb);
    renderSuggestions();
    setSending(false);
    $('input').focus();
  } catch (error) {
    toast(`图片读取失败：${error.message ?? error}`);
  }
}

/* A picture with nothing typed is where the question is the hard part, so the
   row offers the few a photo can answer. Typing dismisses it: the draft is now
   the user's own words. */
function renderSuggestions() {
  const row = $('suggestions');
  const typed = $('input')?.value.trim() ?? '';
  if (!state.draft || typed || state.sending) {
    row.hidden = true;
    row.replaceChildren();
    return;
  }

  row.replaceChildren(...SUGGESTIONS.map(([label, prompt]) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.innerHTML = `${label}<svg><use href="#i-arrow-right"/></svg>`;
    button.addEventListener('click', () => {
      // Picking a suggestion is a decision, not a draft: it goes.
      $('input').value = prompt;
      autogrow();
      send();
    });
    return button;
  }));
  row.hidden = false;
}

// ---------- drawer ----------

function openDrawer() {
  renderConversations();
  $('drawer').classList.add('open');
  $('drawer').setAttribute('aria-hidden', 'false');
  document.body.classList.add('drawer-open');
  $('scrim').hidden = false;
  requestAnimationFrame(() => $('scrim').classList.add('open'));
  $('search').focus();
}

function closeDrawer() {
  $('drawer').classList.remove('open');
  $('drawer').setAttribute('aria-hidden', 'true');
  document.body.classList.remove('drawer-open');
  $('scrim').classList.remove('open');
  setTimeout(() => { if (!$('scrim').classList.contains('open')) $('scrim').hidden = true; }, 240);
}

function renderConversations() {
  const query = ($('search')?.value ?? '').trim().toLowerCase();
  const list = state.conversations
    .filter(c => c.messages.length)
    .filter(c => !query || (c.title || '').toLowerCase().includes(query))
    .sort((a, b) => b.updatedAt - a.updatedAt);

  const box = $('conversations');
  box.replaceChildren();

  const clear = $('btn-search-clear');
  if (clear) clear.hidden = !query;

  if (!list.length) {
    const empty = document.createElement('div');
    empty.className = 'conv-empty';
    empty.innerHTML = query
      ? '<p class="note">没有找到</p><p class="note">换个词试试。</p>'
      : '<p class="note">还没有对话</p><p class="note">开始一段新对话后，它会留在这里。</p>';
    box.append(empty);
    return;
  }

  // 置顶 / 今天 / 更早: a record of conversations reads better by day than as one
  // undifferentiated list. Pinned chats sit above both days and keep their own
  // order, which is the only place recency does not decide.
  const midnight = new Date();
  midnight.setHours(0, 0, 0, 0);
  const pinned = [];
  const today = [];
  const earlier = [];
  for (const conversation of list) {
    if (conversation.pinned) pinned.push(conversation);
    else if (conversation.updatedAt >= midnight.getTime()) today.push(conversation);
    else earlier.push(conversation);
  }

  if (pinned.length) {
    box.append(groupTitle('置顶'));
    for (const conversation of pinned) box.append(conversationRow(conversation));
  }
  if (today.length) {
    box.append(groupTitle('今天'));
    for (const conversation of today) box.append(conversationRow(conversation));
  }
  if (earlier.length) {
    box.append(groupTitle('更早'));
    for (const conversation of earlier) box.append(conversationRow(conversation));
  }
}

function groupTitle(text) {
  const head = document.createElement('p');
  head.className = 'group-title';
  head.textContent = text;
  return head;
}

function conversationRow(conversation) {
  const row = document.createElement('div');
  row.className = 'conv';
  row.classList.toggle('pinned', Boolean(conversation.pinned));
  row.tabIndex = 0;
  row.setAttribute('aria-current', String(conversation.id === state.currentId));
  row.innerHTML = `
    <span class="text">
      <span class="title-row">
        <span class="pin-mark" aria-label="已置顶"><svg><use href="#i-pin"/></svg></span>
        <span class="title"></span>
      </span>
      <span class="when"></span>
    </span>
    <span class="current-mark" aria-label="当前对话">✓</span>
    <span class="row-actions">
      <button class="pin" type="button"><svg><use href="#i-pin"/></svg></button>
      <button class="rename" type="button" aria-label="重命名" title="重命名"><svg><use href="#i-compose"/></svg></button>
      <button class="remove" type="button" aria-label="删除" title="删除"><svg><use href="#i-trash"/></svg></button>
    </span>
  `;
  row.querySelector('.title').textContent = conversation.title || '新对话';
  row.querySelector('.when').textContent = formatWhen(conversation.updatedAt);

  // One control that reads as 置顶 or 取消置顶, labelled the same way for a
  // screen reader as for a pointer.
  const pinLabel = conversation.pinned ? '取消置顶' : '置顶';
  const pin = row.querySelector('.row-actions .pin');
  pin.title = pinLabel;
  pin.setAttribute('aria-label', pinLabel);

  pin.addEventListener('click', event => { event.stopPropagation(); togglePin(conversation); });
  row.querySelector('.rename').addEventListener('click', event => {
    event.stopPropagation();
    renameConversation(conversation, row);
  });
  row.querySelector('.remove').addEventListener('click', event => {
    event.stopPropagation();
    deleteConversation(conversation);
  });

  row.addEventListener('click', () => {
    if (state.sending) return toast('正在生成，先停止当前回答');
    state.currentId = conversation.id;
    closeDrawer();
    render();
    renderConversations();
    updateChrome();
  });
  row.addEventListener('keydown', event => {
    if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); row.click(); }
  });

  return row;
}

/* Pinning is about where a conversation sits, not when it was last spoken to, so
   `updatedAt` is left alone — otherwise pinning would also rewrite its timestamp. */
function togglePin(conversation) {
  conversation.pinned = !conversation.pinned;
  persist();
  toast(conversation.pinned ? '已置顶' : '已取消置顶');
}

function renameConversation(conversation, row) {
  const title = row.querySelector('.title');
  const field = document.createElement('input');
  field.value = conversation.title || '';
  field.setAttribute('aria-label', '对话名称');
  field.style.cssText = 'width:100%;border:1px solid var(--control);border-radius:6px;padding:2px 6px;font:inherit;font-size:13px;background:var(--raised);color:var(--ink)';
  title.replaceWith(field);
  field.focus();
  field.select();

  const commit = () => {
    const value = field.value.trim();
    if (value) conversation.title = value.slice(0, 40);
    conversation.updatedAt = Date.now();
    persist();
  };

  field.addEventListener('keydown', event => {
    if (event.key === 'Enter') { event.preventDefault(); commit(); }
    if (event.key === 'Escape') { event.preventDefault(); renderConversations(); }
  });
  field.addEventListener('blur', commit, { once: true });
}

function deleteConversation(conversation) {
  if (!confirm(`删除「${conversation.title || '新对话'}」？这个操作无法撤销。`)) return;
  state.conversations = state.conversations.filter(c => c.id !== conversation.id);
  if (state.currentId === conversation.id) {
    state.currentId = state.conversations[0]?.id ?? null;
    if (!state.currentId) startNewConversation();
  }
  persist();
  render();
  updateChrome();
}

function startNewConversation() {
  if (state.sending) return toast('正在生成，先停止当前回答');

  // Already on a blank one? Reuse it instead of stacking empty threads.
  const blank = current();
  if (blank && !blank.messages.length) {
    clearDraft();
    render();
    updateChrome();
    return $('input').focus();
  }

  const conversation = createConversation();
  state.conversations.unshift(conversation);
  state.currentId = conversation.id;
  clearDraft();
  render();
  persist();
  updateChrome();
  $('input').focus();
}

// ---------- settings ----------

function fillSettings() {
  $('sel-source').value = settings.source;
  $('sel-backend').value = settings.backend;
  $('sel-imgsize').value = String(settings.imageSize);
  $('num-ctx').value = settings.ctx;
  $('num-maxtok').value = settings.maxTokens;
  $('log').textContent = logLines.join('\n');
  renderCounts();
}

function openSettings() {
  fillSettings();
  $('settings').classList.add('open');
  $('settings').setAttribute('aria-hidden', 'false');
  $('scrim').hidden = false;
  requestAnimationFrame(() => $('scrim').classList.add('open'));
  engine.runtime().then(runtime => {
    $('about-engine').textContent = formatEngine(runtime);
  });
  probeWebGPU().then(probe => {
    $('about-backend').textContent = engine.deviceLost
      ? '显卡设备已丢失（刷新页面恢复）'
      : engine.ready
        ? (engine.backend === 'gpu' ? 'WebGPU' : 'CPU')
        : (probe.ok ? `WebGPU 可用（${probe.name}）` : `不可用：${probe.reason}`);
  });
}

function closeSettings() {
  $('settings').classList.remove('open');
  $('settings').setAttribute('aria-hidden', 'true');
  $('scrim').classList.remove('open');
  setTimeout(() => { if (!$('scrim').classList.contains('open')) $('scrim').hidden = true; }, 240);
}

async function renderCounts() {
  const count = state.conversations.filter(c => c.messages.length).length;
  $('conv-count').textContent = count ? `${count} 段` : '—';
  const bytes = await engine.cachedBytes().catch(() => 0);
  $('cache-size').textContent = bytes > 0 ? `${(bytes / 1e6).toFixed(0)} MB` : '未缓存';
}

function applySettings() {
  settings.source = $('sel-source').value;
  settings.backend = $('sel-backend').value;
  const imageSize = Number($('sel-imgsize').value);
  settings.imageSize = [0, 448, 896].includes(imageSize) ? imageSize : 448;
  settings.ctx = clampNum($('num-ctx').value, 1024, 16384, 4096);
  settings.maxTokens = clampNum($('num-maxtok').value, 32, 2048, 512);

  for (const key of SETTING_KEYS) localStorage.setItem(`minicpmv.${key}`, String(settings[key]));
  // Engine options are baked in at load time; the honest way to apply them is a reload.
  location.reload();
}

// ---------- chrome ----------

function updateChrome() {
  $('footnote-backend').textContent = state.blocked
    ? '当前设备暂不支持'
    : engine.deviceLost
      ? '后端：显卡设备已丢失（刷新页面恢复）'
      : engine.ready
        ? `后端：${engine.backend === 'gpu' ? 'WebGPU' : 'CPU'}`
        : '模型：尚未加载';
}

function nearEnd() {
  const main = $('main');
  return main.scrollHeight - main.scrollTop - main.clientHeight < 120;
}

function scrollToEnd() {
  $('main').scrollTop = $('main').scrollHeight;
  $('jump').hidden = true;
}

// ---------- wiring ----------

$('brand-small').innerHTML = brandMark(20);

/* The jump button and the toast sit above the composer, and the composer grows
   with the draft. One measurement, kept current, places both at any height. */
new ResizeObserver(entries => {
  const entry = entries[0];
  // Border box, not the content box: the footer's padding is part of what it takes.
  const height = Math.round(entry.borderBoxSize?.[0]?.blockSize ?? entry.target.getBoundingClientRect().height);
  document.documentElement.style.setProperty('--composer-h', `${height}px`);
}).observe(document.querySelector('footer'));

$('btn-history').addEventListener('click', openDrawer);
$('btn-drawer-close').addEventListener('click', closeDrawer);
$('btn-settings').addEventListener('click', openSettings);
$('btn-settings-close').addEventListener('click', closeSettings);
$('btn-settings-cancel').addEventListener('click', closeSettings);
$('btn-new').addEventListener('click', startNewConversation);
$('btn-apply').addEventListener('click', applySettings);

$('scrim').addEventListener('click', () => { closeDrawer(); closeSettings(); });

$('search').addEventListener('input', renderConversations);
$('btn-search-clear').addEventListener('click', () => {
  $('search').value = '';
  renderConversations();
  $('search').focus();
});

$('btn-send').addEventListener('click', () => {
  if (state.sending) state.abort?.abort();
  else send();
});

$('btn-attach').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', () => {
  attach($('file').files?.[0]);
  $('file').value = '';
});

$('input').addEventListener('input', () => { autogrow(); setSending(false); renderSuggestions(); });
$('input').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    send();
  }
});

document.addEventListener('keydown', event => {
  if (event.key !== 'Escape') return;
  closeDrawer();
  closeSettings();
});

$('input').addEventListener('paste', event => {
  const file = [...(event.clipboardData?.files ?? [])].find(f => f.type.startsWith('image/'));
  if (!file) return;
  event.preventDefault();
  attach(file);
});

document.addEventListener('dragover', event => {
  if (!event.dataTransfer?.types.includes('Files')) return;
  event.preventDefault();
});

document.addEventListener('drop', event => {
  const file = [...(event.dataTransfer?.files ?? [])].find(f => f.type.startsWith('image/'));
  if (!file) return;
  event.preventDefault();
  attach(file);
});

$('main').addEventListener('scroll', () => {
  $('jump').hidden = nearEnd();
});
$('jump').addEventListener('click', scrollToEnd);

$('btn-clear-models').addEventListener('click', async () => {
  const bytes = await engine.cachedBytes().catch(() => 0);
  if (!bytes) return toast('当前没有缓存的模型');
  if (!confirm(`清除已缓存的 ${(bytes / 1e6).toFixed(0)} MB 模型？下次使用需要重新下载。`)) return;
  try {
    await engine.clearCache();
    toast('已清除模型缓存');
    renderCounts();
  } catch (error) {
    toast(`清除失败：${error.message ?? error}`);
  }
});

$('btn-clear-convs').addEventListener('click', () => {
  if (!confirm('清除这台设备上的全部对话记录？')) return;
  state.conversations = [];
  startNewConversation();
  renderCounts();
  toast('对话记录已清除');
});

// ---------- boot ----------

async function boot() {
  setSending(false);
  autogrow();
  updateChrome();

  if (IS_IOS) {
    state.blocked = 'iPhone / iPad 的浏览器内核（WebKit）缺少 WebGPU 必需的 subgroups 支持，内存也装不下约 1.8 GB 权重。请改用电脑上的 Chrome 或 Edge 打开本页。';
  }

  // Isolation first: it reloads the page, and nothing else should run twice.
  if (!globalThis.crossOriginIsolated) {
    const isolated = await ensureCrossOriginIsolation();
    if (!isolated) toast('无法启用跨源隔离，推理可能不可用。请用 Chrome / Edge 或 npm start。', 6000);
  }

  if (!state.conversations.length) {
    state.conversations.unshift(createConversation());
  }
  state.currentId = state.conversations[0]?.id ?? null;
  if (!state.currentId) startNewConversation();

  render();
  renderConversations();
  renderCounts();
  $('input').focus();

  // Already downloaded? Then there is nothing to ask permission for: load it.
  if (state.blocked) return;
  const cached = await engine.cachedBytes().catch(() => 0);
  if (cached > 0 && !engine.ready) startEngine();
}

boot();
