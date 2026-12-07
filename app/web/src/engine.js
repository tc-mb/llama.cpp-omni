// The WebGPU path.
//
// llama.cpp runs inside the page as WebAssembly (wllama 3.13.0) and, when the
// browser offers WebGPU, the transformer layers are pushed onto the GPU. Three
// things have to line up:
//
//   1. crossOriginIsolated — WebGPU plus the pthread pool need COOP/COEP. Hosts
//      that cannot set headers (GitHub Pages) get them from a Service Worker.
//   2. An adapter with `shader-f16` — the kernels are half precision.
//   3. A load with every layer offloaded, `offload_kqv` on and `mmproj_offload`
//      on, so the vision projector rides the GPU too.
//
// If the GPU refuses, the same weights load on the CPU and the UI is told which
// one answered. Nothing binary is in the repository: `npm run setup` copies the
// wasm out of node_modules into vendor/ (git-ignored).

export const MODEL = {
  id: 'minicpm-v-4_7-1b',
  label: 'MiniCPM-V 4.7 1B',
  weights: 'MiniCPM-V-4_7-1B-Q4_K_M.gguf',
  mmproj: 'mmproj-model-f16.gguf',
  approxBytes: 1.63e9,
  sources: {
    modelscope: {
      label: '魔搭 ModelScope',
      base: 'https://modelscope.cn/models/openbmb/MiniCPM-V-4.7-1B-gguf/resolve/master/',
    },
    hfmirror: {
      label: 'HuggingFace 镜像',
      base: 'https://hf-mirror.com/openbmb/MiniCPM-V-4.7-1B-gguf/resolve/main/',
    },
  },
};

const VENDOR_JS = new URL('../vendor/wllama.js', import.meta.url).href;
const VENDOR_WASM = new URL('../vendor/wllama.wasm', import.meta.url).href;
const VENDOR_MANIFEST = new URL('../vendor/manifest.json', import.meta.url).href;

const SETUP_HINT = '缺少 vendor/wllama.js。请在 app/web 目录下先运行 npm install && npm run setup。';

/** Add the COOP/COEP headers a static host cannot set, then reload once. */
export async function ensureCrossOriginIsolation() {
  if (globalThis.crossOriginIsolated) {
    clearCooldownParam();
    return true;
  }
  if (!('serviceWorker' in navigator)) return false;

  const url = new URL(location.href);
  const tries = Number(url.searchParams.get('coi') || 0);
  // A refresh counter, not storage: if isolation still fails we must not loop.
  if (tries >= 3) return false;

  try {
    await navigator.serviceWorker.register(new URL('../sw.js', import.meta.url).href);
    await navigator.serviceWorker.ready;
    // The reload has to happen after the worker controls this page, or the next
    // document is served straight from the network and comes back unisolated.
    if (!navigator.serviceWorker.controller) {
      await new Promise(resolve => {
        navigator.serviceWorker.addEventListener('controllerchange', resolve, { once: true });
        setTimeout(resolve, 1500);
      });
    }
  } catch {
    return false;
  }

  url.searchParams.set('coi', String(tries + 1));
  location.replace(url.href);
  return new Promise(() => {});   // the page is going away
}

function clearCooldownParam() {
  const url = new URL(location.href);
  if (!url.searchParams.has('coi')) return;
  url.searchParams.delete('coi');
  window.history.replaceState(null, '', url);
}

/** Is WebGPU usable here, and what is it? */
export async function probeWebGPU() {
  if (!navigator.gpu) return { ok: false, reason: '浏览器不支持 WebGPU' };
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return { ok: false, reason: '没有可用的 GPU' };
    if (!adapter.features.has('shader-f16')) return { ok: false, reason: 'GPU 不支持 shader-f16' };
    const info = adapter.info ?? {};
    return { ok: true, name: `${info.vendor ?? ''} ${info.architecture ?? ''}`.trim() || 'WebGPU' };
  } catch (error) {
    return { ok: false, reason: String(error.message ?? error) };
  }
}

/** Local files win over the CDN: it is what a developer expects from `npm start`. */
async function localFiles() {
  try {
    const response = await fetch('./__models', { cache: 'no-store' });
    if (!response.ok) return null;
    const list = await response.json();
    if (!Array.isArray(list)) return null;
    const weights = list.find(f => f.name === MODEL.weights) ?? list.find(f => /Q4_K_M/.test(f.name));
    if (!weights) return null;
    const mmproj = list.find(f => f.name === MODEL.mmproj) ?? list.find(f => /mmproj/.test(f.name));
    return {
      url: new URL(weights.url, location.href).href,
      mmprojUrl: mmproj ? new URL(mmproj.url, location.href).href : undefined,
      local: true,
      bytes: weights.bytes + (mmproj?.bytes ?? 0),
    };
  } catch {
    return null;
  }
}

export class Engine {
  #wllama = null;
  #mod = null;
  #ready = false;
  #backend = 'cpu';
  #vision = false;
  #source = null;
  #log;

  constructor({ log } = {}) {
    this.#log = log ?? (() => {});
  }

  get ready() { return this.#ready; }
  get backend() { return this.#backend; }
  get vision() { return this.#vision; }
  get source() { return this.#source; }

  async #vendor() {
    if (this.#mod) return this.#mod;
    try {
      this.#mod = await import(VENDOR_JS);
    } catch {
      throw new Error(SETUP_HINT);
    }
    return this.#mod;
  }

  async #compat() {
    try {
      const manifest = await (await fetch(VENDOR_MANIFEST, { cache: 'no-store' })).json();
      return manifest?.compat ? manifest : null;
    } catch {
      return null;
    }
  }

  /** Build an instance without loading weights — enough to ask about the cache. */
  async #instance() {
    const { Wllama } = await this.#vendor();
    const instance = new Wllama(
      { default: VENDOR_WASM },
      { logger: { log: this.#log, debug: this.#log, warn: this.#log, error: this.#log } }
    );

    // The default compat build is for Safari/Firefox WebGPU. Only wire it up when
    // setup actually copied it; otherwise a missing file would break Chrome too.
    const compat = await this.#compat();
    instance.setCompat(compat ? {
      wasm: new URL('compat.wasm', VENDOR_MANIFEST).href,
      worker: new URL('compat.js', VENDOR_MANIFEST).href,
    } : null);
    return instance;
  }

  async cachedBytes() {
    if (this.#ready && this.#wllama) return sumBytes(await this.#wllama.modelManager.getModels());
    try {
      const instance = await this.#instance();
      return sumBytes(await instance.modelManager.getModels());
    } catch {
      return 0;
    }
  }

  async clearCache() {
    const instance = this.#ready ? this.#wllama : await this.#instance();
    const models = await instance.modelManager.getModels();
    for (const model of models) await model.remove();
    return models.length;
  }

  /**
   * Load the weights, on the GPU when asked and possible.
   * Resolves with `{ backend, vision }`; throws if even the CPU path fails.
   */
  async load({
    source = 'modelscope',
    backend = 'auto',
    ctx = 4096,
    maxTokens = 512,
    onProgress = () => {},
    onStage = () => {},
  } = {}) {
    if (this.#ready) return { backend: this.#backend, vision: this.#vision };

    onStage('isolate');
    const isolated = await ensureCrossOriginIsolation();
    if (!isolated) {
      throw new Error('这个页面无法启用跨源隔离（需要 Service Worker 与 HTTPS）。请用 Chrome / Edge 打开，或改用 npm start 的本地服务。');
    }

    onStage('gpu');
    let useGpu = backend === 'gpu';
    if (backend === 'auto') {
      const probe = await probeWebGPU();
      useGpu = probe.ok;
      this.#log('webgpu', probe.ok ? probe.name : `不可用：${probe.reason}`);
    }

    const files = (await localFiles()) ?? {
      url: MODEL.sources[source].base + MODEL.weights,
      mmprojUrl: MODEL.sources[source].base + MODEL.mmproj,
      local: false,
      bytes: MODEL.approxBytes,
    };
    this.#source = files;
    this.#log('模型来源', files.local ? '本地 /models' : MODEL.sources[source].label);

    this.#wllama ??= await this.#instance();

    let entry = (await this.#wllama.modelManager.getModels()).find(m => sameSource(m, files)) ?? null;
    if (entry && entry.size < 0) entry = null;   // the cache was evicted

    if (!entry) {
      onStage('download');
      entry = await this.#wllama.modelManager.downloadModel(
        { url: files.url, mmprojUrl: files.mmprojUrl },
        { progressCallback: ({ loaded, total }) => onProgress({ loaded, total }) }
      );
    } else {
      this.#log('缓存命中', `${(entry.size / 1e6).toFixed(0)} MB`);
      onStage('cached');
    }

    const options = {
      n_ctx: ctx,
      n_threads: 1,
      n_batch: 2048,
      n_ubatch: 512,
      n_gpu_layers: useGpu ? 99999 : 0,
      offload_kqv: useGpu,
      mmproj_offload: useGpu,
      jinja: true,
      reasoning: false,
      log_level: 2,
    };

    onStage('load');
    try {
      await this.#wllama.loadModel(entry, options);
      this.#backend = useGpu ? 'gpu' : 'cpu';
    } catch (error) {
      if (!useGpu) throw error;
      // A GPU failure is not fatal: the same file runs on the CPU, just slower.
      this.#log('GPU 加载失败，回退 CPU', String(error.message ?? error));
      onStage('fallback');
      try { await this.#wllama.exit(); } catch { /* already gone */ }
      this.#wllama = await this.#instance();
      await this.#wllama.loadModel(entry, { ...options, n_gpu_layers: 0, offload_kqv: false, mmproj_offload: false });
      this.#backend = 'cpu';
    }

    this.#vision = this.#wllama.supportInputModality('image');
    this.#ready = true;
    return { backend: this.#backend, vision: this.#vision };
  }

  /**
   * One turn. `onDelta` is called with each piece of text, `onProgress` with the
   * prefill counter while a picture is being read.
   */
  async ask({ messages, maxTokens = 512, signal, onDelta = () => {}, onProgress = () => {} }) {
    if (!this.#ready) throw new Error('模型还没有加载。');

    const started = performance.now();
    let firstTokenAt = null;
    let text = '';
    let tokens = 0;

    const stream = await this.#wllama.createChatCompletion({
      messages,
      max_tokens: maxTokens,
      temperature: 0.3,
      stream: true,
      cache_prompt: true,
      abortSignal: signal,
    });

    for await (const chunk of stream) {
      if (chunk.prompt_progress) onProgress(chunk.prompt_progress);

      const delta = chunk.choices?.[0]?.delta?.content ?? '';
      if (!delta) continue;

      if (firstTokenAt === null) firstTokenAt = performance.now();
      tokens += 1;
      text += delta;
      // The count rides along so a caller can show a live rate without guessing.
      onDelta(delta, text, tokens);
    }

    const finishedAt = performance.now();
    const seconds = (finishedAt - started) / 1000;
    const decodeSeconds = firstTokenAt === null ? seconds : (finishedAt - firstTokenAt) / 1000;

    return {
      text,
      tokens,
      seconds,
      ttft: firstTokenAt === null ? null : (firstTokenAt - started) / 1000,
      // Measured over decoding only: prefill time is the picture, not the speed.
      tokensPerSecond: decodeSeconds > 0 ? tokens / decodeSeconds : 0,
    };
  }

  async release() {
    if (!this.#wllama) return;
    try { await this.#wllama.exit(); } catch { /* already gone */ }
    this.#wllama = null;
    this.#ready = false;
  }
}

function sameSource(entry, files) {
  return entry.url === files.url && (entry.mmprojUrl ?? '') === (files.mmprojUrl ?? '');
}

function sumBytes(models) {
  return (models ?? []).reduce((total, model) => total + Math.max(0, model.size ?? 0), 0);
}
