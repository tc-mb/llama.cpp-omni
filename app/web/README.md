# app/web

MiniCPM-V 4.7 1B in a browser tab: the weights are downloaded once, cached by the
browser, and every token after that is produced on the machine you are sitting at.
No server, no upload, no account.

This is the web client for `llama.cpp-omni`, laid out the way `app/ios` is: one
folder per platform, self-contained, and following the same product design.

## Why a browser build looks different from the iOS one

`app/ios` links `llama.xcframework` and calls the engine directly. A page cannot.
Here the same `llama.cpp` runs as WebAssembly — [wllama](https://github.com/ngxson/wllama)
3.13.0 — and WebGPU is what makes it fast enough to use:

| Piece | Where it lives | What it does |
|---|---|---|
| Cross-origin isolation | `sw.js`, `src/engine.js` | WebGPU and the pthread pool need `crossOriginIsolated`. A static host cannot send COOP/COEP, so a Service Worker adds them and the page reloads once. `npm start` sends the real headers instead. |
| WebGPU probe | `src/engine.js` → `probeWebGPU()` | Asks for an adapter and requires `shader-f16`; the kernels are half precision. |
| GPU offload | `src/engine.js` → `load()` | `n_gpu_layers = 99999`, `offload_kqv`, and `mmproj_offload` so the vision projector rides the GPU with the text layers. |
| Fallback | `src/engine.js` → `load()` | A GPU that refuses is not fatal — the same file loads on the CPU and the UI is told which one answered. |

## Quick start

```bash
cd app/web
npm install          # also copies the wasm runtime into vendor/
npm start            # http://localhost:8787
```

`npm install` runs `tools/vendor.mjs`, which copies `wllama.js`, `wllama.wasm` and
the compat build out of `node_modules` into `vendor/`. Those ~28 MB are git-ignored:
the repository carries the integration, not the binaries. Re-run `npm run setup`
after changing the wllama version in `package.json`.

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
tools/vendor.mjs    copies the wllama runtime out of node_modules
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
