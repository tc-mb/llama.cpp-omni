# app/web

MiniCPM-V 4.7 1B in a browser tab: the weights are downloaded once, cached by the
browser, and every token after that is produced on the machine you are sitting at.
No server, no upload, no account.

This is the web client for `llama.cpp-omni`, laid out the way `app/ios` is: one
folder per platform, self-contained, and following the same product design.

## Engine: llama.cpp-omni, not stock wllama

`app/ios` links `llama.xcframework` and calls the engine directly. A page cannot,
so the same `llama.cpp-omni` is compiled to WebAssembly through
[wllama](https://github.com/ngxson/wllama) — specifically the `feat/omni-backend`
fork whose `llama.cpp` submodule points at this repository, not the stock
`@wllama/wllama` npm package (which tracks upstream llama.cpp).

The difference is visible: stock wllama has no WebGPU vision kernels, so the CLIP
graph is split back onto the CPU and a 448 px image costs ~90 s to encode. The
build in `omni/` carries the llama.cpp-omni WebGPU work — `CONV_2D_DW`,
`GROUP_NORM`, `ARANGE`, `MEAN`, `DUP`, bf16 matmul, f16 flash attention, device
memory accounting and checkpoint forwarding — and a 448 px image encodes in ~2 s
on the GPU.

Everything is pinned by `omni/build.json` (engine commit, binding commit, CI run,
SHA-256 of both wasm binaries). `tools/vendor.mjs` verifies those hashes before
copying into `vendor/` and refuses to run if `node_modules` was swapped for an
upstream wllama build. The settings sheet shows the active engine and commit.

| Piece | Where it lives | What it does |
|---|---|---|
| Engine runtime | `omni/*.tgz`, `tools/vendor.mjs` | llama.cpp-omni compiled to WASM by wllama `feat/omni-backend`; unpacked from `file:` dependencies, hash-checked against `omni/build.json`. |
| Cross-origin isolation | `sw.js`, `src/engine.js` | WebGPU and the pthread pool need `crossOriginIsolated`. A static host cannot send COOP/COEP, so a Service Worker adds them and the page reloads once. `npm start` sends the real headers instead. |
| WebGPU probe | `src/engine.js` → `probeWebGPU()` | Asks for an adapter and requires `shader-f16`; the kernels are half precision. |
| GPU offload | `src/engine.js` → `load()` | `n_gpu_layers = 99999`, `offload_kqv`, and `mmproj_offload` so the vision projector rides the GPU with the text layers. |
| WebGPU settings | `src/engine.js` → `load()` | Matches the LComni client: desktop `n_batch = 2048`, `n_ubatch = 256` (compute buffer ~244 MiB instead of ~489 MiB); Android `1024 / 128` (measured on a Redmi K70E / Mali-G615: first token 27.4 s → 9.9 s, smaller buffer); `checkpoint_min_step = 0` for hybrid-attention prefix reuse, `n_threads = cores / 2`. |
| Mobile | `src/engine.js`, `src/main.js` | iPhone / iPad are stopped before download: WebKit's WebGPU lacks the `subgroups` shaders the kernels need, and one tab cannot hold ~1.8 GB of weights in wasm memory (1 GiB crashes). The WebGPU probe also compiles a minimal `subgroups` shader. Interrupted downloads retry twice; loading shows the current stage with elapsed seconds; the screen Wake Lock is held while loading or generating. |
| GPU exclusivity | `src/engine.js` | One tab per GPU via an exclusive Web Lock (`navigator.locks`); a second tab gets a clear hint instead of silently running ~1.7x slower. |
| Device loss | `src/engine.js`, `src/main.js` | Detects WebGPU device loss / OOM (`(ABORT)`, `device lost`, …), releases the lock and asks for a reload instead of leaving a dead engine looking ready. |
| Fallback | `src/engine.js` → `load()` | A GPU that refuses is not fatal — the same file loads on the CPU and the UI is told which one answered. |

## Quick start

```bash
cd app/web
npm install          # unpacks omni/*.tgz, verifies hashes, copies into vendor/
npm start            # http://localhost:8787
```

`package.json` points both dependencies at the pinned tarballs in `omni/`, so a
fresh install always gets the llama.cpp-omni runtime. `npm install` runs
`tools/vendor.mjs`, which copies `wllama.js`, `wllama.wasm` and the compat build
out of `node_modules` into `vendor/` after checking their SHA-256 against
`omni/build.json`. The ~21 MB of extracted wasm is git-ignored; the compressed
runtime tarballs (8.3 MB) are what the repository carries. Re-run `npm run setup`
to re-verify and re-copy.

## Models

Two options, and the local one wins:

1. **Nothing.** The first load downloads `MiniCPM-V-4_7-1B-Q4_K_M.gguf` and
   `mmproj-model-f16.gguf` (about 1.6 GB) from ModelScope or the HuggingFace mirror,
   then wllama keeps them in the browser's OPFS cache.
2. **Offline.** Drop the two `.gguf` files in `app/web/models/`. `serve.mjs` lists
   them at `/__models` and the page uses them without touching the network.

Weights, `models/` and `vendor/` are all ignored by git.

## What is in here

```
index.html          the shell: bar, thread, composer, drawer, settings
src/tokens.css      colour, radius, type scale, motion — from the design system
src/app.css         layout and components
src/engine.js       the WebGPU path: isolation, probe, load, stream, cache
src/main.js         the shell: conversations, drawer, settings, sending
src/markdown.js     the reply renderer (escaping first, then Markdown)
src/store.js        conversations, in this browser only
src/image.js        what the model is shown, and what the history keeps
sw.js               COOP/COEP for static hosts
serve.mjs           dev server: headers, ranges, gzip, local weights
omni/build.json     llama.cpp-omni + wllama commit, CI run and wasm hashes
omni/*.tgz          pinned llama.cpp-omni wasm build (core + compat)
tools/vendor.mjs    verifies omni/build.json hashes, copies runtime into vendor/
```

## Design

The interface follows the MiniCPM design system
([IceblueSakura/minicpm-design](https://github.com/IceblueSakura/minicpm-design)) and
mirrors the shipped iOS client in `app/ios` (LComni), so the two platforms read as
one product:

- **Celadon (青瓷)** is the theme: `tokens/light.json` and `tokens/dark.json` are
  copied verbatim into `src/tokens.css`. Dark mode follows the system.
- **Jade is the model, ink is you, cinnabar is real capture or an error, amber is
  waiting.** Cinnabar never marks a stop: ending a reply is a pause, not a failure,
  so that circle drops to a quiet fill with a primary-coloured glyph. Download
  progress is amber, never red.
- The **brand mark** is the two-track waveform, drawn from the same coordinates as
  `LComni/Shared/BrandMark.swift` — five bars per track, 2 units wide, butt caps.
- A reply **carries no bubble**: a small mark, the model name, the text, and at the
  end one quiet line — `MiniCPM-V 4.7 1B · 12 tok/s · 11.9 秒`. Numbers are tabular.
  Next to it are copy and regenerate. While the reply is being written the same
  line shows the live rate, because that number moving is the only sign the page
  is working.
- **One saturated thing per screen.** The send button is the only filled circle; the
  attach button beside it is outlined, with the same diameter and glyph weight.
- The **composer is one pill**: the field on the top edge, the two circles on a row
  underneath, both trailing. Nothing sits at the field's leading edge.
- The **drawer has no title**: the search field takes the top slot, rows are grouped
  置顶 / 今天 / 更早, and the toggle rides the panel's trailing edge, outside it. A
  pin sits in front of the title rather than in a column of its own.
- **A sent question can be edited.** The pencil appears under your bubble on hover —
  the phone keeps the same action behind a long press. Saving drops everything after
  that turn, because those replies no longer answer anything, and asks once before
  doing it. The edit field grows with its text and Return breaks the line; ⌘/Ctrl+Return
  saves. A vision turn degrades to its text: only the thumbnail survives a reload, so
  there is no picture to send again, and the toast says so.
- `prefers-reduced-motion` stops the caret and the download shimmer.

## Not in this version

- A theme picker (celadon only; the other five themes are a token swap).
- Batch selection in the drawer (pin/rename/delete are per row).
- The performance lab that the first prototype had; it needs its own design pass
  before it belongs in this shell.

## Browsers

Chrome / Edge 113+ for the GPU path. Safari 18+ and Firefox get there through the
compat build (`@wllama/wllama-compat`), at a lower frame rate. Without WebGPU
everything still runs on the CPU — slower, but the same answers.
