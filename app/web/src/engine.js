// The WebGPU path.
//
// llama.cpp-omni runs inside the page as WebAssembly and, when the browser
// offers WebGPU, the transformer layers are pushed onto the GPU. Three things
// have to line up:
//
//   1. crossOriginIsolated — WebGPU plus the pthread pool need COOP/COEP. Hosts
//      that cannot set headers (GitHub Pages) get them from a Service Worker.
//   2. An adapter with `shader-f16` — the kernels are half precision.
//   3. A load with every layer offloaded, `offload_kqv` on and `mmproj_offload`
//      on, so the vision projector rides the GPU too.
//
// The runtime in vendor/ is NOT the stock @wllama/wllama npm package: it is
// wllama compiled against llama.cpp-omni (omni/build.json pins the commits,
// tools/vendor.mjs verifies the hashes). Stock wllama tracks upstream llama.cpp
// and would silently fall back to the CPU for the CLIP graph because the WebGPU
// vision ops are missing.
//
// If the GPU refuses, the same weights load on the CPU and the UI is told which
// one answered. Nothing binary is loose in the repository: `npm install` unpacks
// omni/*.tgz and `tools/vendor.mjs` copies the verified wasm into vendor/.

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

// One tab per GPU. Two tabs loading two copies of MiniCPM-V on the same card
// still fit (measured ~6.1 GB of 8 GB) but each runs ~1.7x slower during
// compute; an exclusive Web Lock turns that silent slowdown into a clear hint.
const GPU_LOCK = 'lcomni:webgpu';

// Phones need smaller batches than a desktop GPU. Measured on a Redmi K70E
// (Mali-G615, Chrome 156, MiniCPM-V 4.7 1B): with 2048/256 the first token
// took 27.4 s; 1024/128 cut it to 9.9 s and uses a smaller compute buffer;
// 64 was slower again (39.3 s). Desktop keeps 2048/256.
export const IS_ANDROID = /Android/i.test(navigator.userAgent || '');
export const BATCH_DEFAULTS = IS_ANDROID
  ? { n_batch: 1024, n_ubatch: 128 }
  : { n_batch: 2048, n_ubatch: 256 };

// iPhone / iPad run WebKit, whose WebGPU lacks the `subgroups` builtins the
// ggml-webgpu shaders need (the shader fails to compile), and the CPU fallback
// cannot hold ~1.8 GB of weights in one tab's wasm memory (measured: 1 GiB
// crashes the tab, 768 MB barely fits). Every iOS browser is WebKit, so block
// before downloading instead of fetching 1.8 GB and crashing.
export const IS_IOS = /iPad|iPhone|iPod/.test(navigator.userAgent || '') ||
  (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);

// WebGPU drops the whole device when VRAM runs out; the error surfaces as
// `(ABORT)` / `device lost` rather than a catchable OOM.
export function isDeviceLoss(error) {
  const s = `${error?.name ?? ''} ${error?.message ?? error ?? ''}`;
  return /\(ABORT\)|device\s*lost|external instance|out of memory|\bOOM\b/i.test(s);
}

export function formatEngine(manifest) {
  if (!manifest) return '—';
  const short = ref => (ref ? String(ref).slice(0, 7) : '?');
  const name = manifest.engine ?? 'llama.cpp-omni';
  const binding = manifest.binding ? `${manifest.binding.split('/').pop()} ${manifest.version ?? ''}`.trim() : '';
  return `${name} @ ${short(manifest.engineRef)}${binding ? ` · ${binding} @ ${short(manifest.bindingRef)}` : ''}`;
}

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

// Can this adapter actually compile the ggml-webgpu shaders? Prefer the
// `subgroups` feature flag (recent Chrome / Edge), but some versions do not
// list it while still compiling the shader, so compiling a minimal module is
// the fallback check — WebKit fails it.
async function adapterCanRunShaders(adapter) {
  if (adapter.features.has('subgroups')) return true;
  let device;
  try {
    device = await adapter.requestDevice();
    const module = device.createShaderModule({ code: 'enable subgroups; @compute @workgroup_size(1) fn main() {}' });
    const info = await module.getCompilationInfo();
    return !(info.messages || []).some(m => m.type === 'error');
  } catch {
    return false;
  } finally {
    try { device?.destroy(); } catch { /* ignore */ }
  }
}

/** Is WebGPU usable here, and what is it? */
export async function probeWebGPU() {
  if (!navigator.gpu) return { ok: false, reason: '浏览器不支持 WebGPU' };
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return { ok: false, reason: '没有可用的 GPU' };
    if (!adapter.features.has('shader-f16')) return { ok: false, reason: 'GPU 不支持 shader-f16' };
    if (!(await adapterCanRunShaders(adapter))) return { ok: false, reason: 'GPU 不支持 subgroups 着色器' };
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
  #runtime = null;
  #log;
  #gpuLockHeld = false;
  #gpuLockRelease = null;
  #deviceLost = false;

  constructor({ log } = {}) {
    this.#log = log ?? (() => {});
    if (typeof window !== 'undefined') window.addEventListener('pagehide', () => this.release());
  }

  get ready() { return this.#ready; }
  get backend() { return this.#backend; }
  get vision() { return this.#vision; }
  get source() { return this.#source; }
  get deviceLost() { return this.#deviceLost; }

  async runtime() {
    if (this.#runtime) return this.#runtime;
    try {
      this.#runtime = await (await fetch(VENDOR_MANIFEST, { cache: 'no-store' })).json();
    } catch {
      this.#runtime = null;
    }
    return this.#runtime;
  }

  async #vendor() {
    if (this.#mod) return this.#mod;
    try {
      this.#mod = await import(VENDOR_JS);
    } catch {
      throw new Error(SETUP_HINT);
    }
    return this.#mod;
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
    const manifest = await this.runtime();
    instance.setCompat(manifest?.compat ? {
      wasm: new URL('compat.wasm', VENDOR_MANIFEST).href,
      worker: new URL('compat.js', VENDOR_MANIFEST).href,
    } : null);
    return instance;
  }

  // Downloads break when the phone locks its screen, switches networks, or the
  // browser closes the OPFS sync handle (`AccessHandle is closed`). Retry
  // instead of dropping the user back on the start screen.
  async #downloadWithRetry(files, onProgress, onStage) {
    const retries = 2;
    let lastError;
    for (let attempt = 0; attempt <= retries; attempt += 1) {
      const controller = new AbortController();
      try {
        return await this.#wllama.modelManager.downloadModel(
          { url: files.url, mmprojUrl: files.mmprojUrl },
          {
            progressCallback: ({ loaded, total }) => onProgress({ loaded, total }),
            signal: controller.signal,
          }
        );
      } catch (error) {
        lastError = error;
        if (attempt === retries) break;
        // Both files download in parallel; only one coroutine failed while the
        // other may still be writing OPFS. Abort it and give the worker time to
        // exit, or the retry will fight it over the same file handle.
        try { controller.abort(); } catch { /* ignore */ }
        const why = String(error?.message ?? error).replace(/\s+/g, ' ').slice(0, 120);
        this.#log('下载中断', `第 ${attempt + 1} 次失败：${why}；${attempt + 2} 秒后自动重试`);
        onProgress({ loaded: 0, total: 0 });
        onStage('download-retry');
        await new Promise(resolve => setTimeout(resolve, 1000 * (attempt + 2)));
        onStage('download');
      }
    }
    throw lastError;
  }

  async #acquireGpuLock() {
    if (!navigator.locks) return true;   // 老浏览器没有 Web Locks，只能放过
    if (this.#gpuLockHeld) return true;
    let got = false;
    let ran;
    const started = new Promise(resolve => { ran = resolve; });
    this.#gpuLockRelease = null;
    const request = navigator.locks.request(GPU_LOCK, { mode: 'exclusive', ifAvailable: true }, lock => {
      ran();
      if (!lock) return;                 // another tab holds it; callback returns at once
      got = true;
      this.#gpuLockHeld = true;
      // Hold the lock for as long as this tab owns the model.
      return new Promise(resolve => { this.#gpuLockRelease = resolve; });
    });
    request.catch(() => ran());
    // The callback is scheduled asynchronously; yield until it has actually run.
    await Promise.race([started, new Promise(resolve => setTimeout(resolve, 2000))]);
    if (!got) this.#gpuLockRelease = null;
    return got;
  }

  #releaseGpuLock() {
    this.#gpuLockHeld = false;
    const done = this.#gpuLockRelease;
    this.#gpuLockRelease = null;
    if (done) done();
  }

  /** Called after an inference error; turns a device loss into a state change. */
  handleDeviceLoss(error) {
    if (!isDeviceLoss(error)) return false;
    this.#deviceLost = true;
    this.#ready = false;
    this.#backend = 'cpu';
    this.#releaseGpuLock();
    this.#wllama = null;   // the device is gone; only a page reload rebuilds it
    return true;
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
    if (this.#deviceLost) throw new Error('显卡设备已被系统回收，刷新页面后才能重新加载模型。');
    if (IS_IOS) {
      throw new Error('iPhone / iPad 的浏览器内核（WebKit）缺少 WebGPU 必需的 subgroups 支持，内存也装不下约 1.8 GB 权重。请改用电脑上的 Chrome 或 Edge 打开本页。');
    }

    onStage('isolate');
    const isolated = await ensureCrossOriginIsolation();
    if (!isolated) {
      throw new Error('这个页面无法启用跨源隔离（需要 Service Worker 与 HTTPS）。请用 Chrome / Edge 打开，或改用 npm start 的本地服务。');
    }

    const runtime = await this.runtime();
    this.#log('推理引擎', formatEngine(runtime));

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
      entry = await this.#downloadWithRetry(files, onProgress, onStage);
    } else {
      this.#log('缓存命中', `${(entry.size / 1e6).toFixed(0)} MB`);
      onStage('cached');
    }

    // Match the configuration used by the LComni WebGPU client:
    //   n_batch 2048 / n_ubatch 256 on desktop (256 keeps the compute buffer at
    //     ~244 MiB instead of ~489 MiB for 512, with the same prefill latency);
    //     1024/128 on Android, where small batches are both faster and lighter.
    //   checkpoint_min_step 0 — keep hybrid-attention context checkpoints so
    //     long conversations reuse the prefix instead of re-prefilling.
    //   n_threads — half the cores, leaving the rest to the page/compositor.
    const threads = Math.max(1, Math.floor((navigator.hardwareConcurrency || 4) / 2));
    const options = {
      n_ctx: ctx,
      n_threads: threads,
      n_batch: BATCH_DEFAULTS.n_batch,
      n_ubatch: BATCH_DEFAULTS.n_ubatch,
      checkpoint_min_step: 0,
      n_gpu_layers: useGpu ? 99999 : 0,
      offload_kqv: useGpu,
      mmproj_offload: useGpu,
      jinja: true,
      reasoning: false,
      log_level: 2,
    };

    let gpuLocked = false;
    if (useGpu) {
      if (!(await this.#acquireGpuLock())) {
        const busy = new Error('另一个标签页正在用这块显卡跑模型。同一块显卡跑两份会明显变慢，关掉那个页面后再点重试。');
        busy.code = 'GPU_BUSY';
        throw busy;
      }
      gpuLocked = true;
    }

    this.#log('批量参数', `n_batch ${options.n_batch} / n_ubatch ${options.n_ubatch}${IS_ANDROID ? '（安卓）' : ''}`);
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
      try {
        await this.#wllama.loadModel(entry, { ...options, n_gpu_layers: 0, offload_kqv: false, mmproj_offload: false });
      } catch (cpuError) {
        if (gpuLocked) this.#releaseGpuLock();
        throw cpuError;
      }
      this.#backend = 'cpu';
      if (gpuLocked) this.#releaseGpuLock();   // on the CPU we do not hold the GPU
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
    if (!this.#ready) throw new Error(this.#deviceLost ? '显卡设备已被系统回收，请刷新页面。' : '模型还没有加载。');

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
    this.#releaseGpuLock();   // synchronous: matters on pagehide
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
