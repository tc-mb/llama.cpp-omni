# LComni iOS

On-device client for `llama.cpp-omni`. The Apple app lives in the engine repository so a
change to `llama`/`mtmd` and the client that calls it can land together. Other platforms go
next to this folder under `app/`.

The product rules, states and copy still come from
[IceblueSakura/minicpm-design](https://github.com/IceblueSakura/minicpm-design). The
interface does not: it follows the DeepSeek app instead — one chat, the history in a drawer from
the left, and settings on a page of its own. The design repo is reference, not a template.

Current stage: vision and text models run for real. The app downloads GGUFs into its own
container, verifies them, loads one at a time and streams answers. Search, reminders, backup
and the other system services are still the design's stubs.

**Phone layout only.** One chat, and the history in a drawer from the left:

| Where | What |
|---|---|
| Top bar | Left: hamburger, which pulls the history drawer out. Middle: the brand mark and `LComni`. Right: 设置 (gear) and 新对话. |
| Drawer | Full height, its leading edge flush with the screen edge, widening to 86% of the screen. Opening **reveals** the panel to the right of that edge rather than sliding a slab in: the contents are laid out at full width from the first frame and the panel unfolds around them, so nothing flies in on the last frames. Then a search field, then 置顶 / 今天 / 更早. 选择 turns on selection mode. |
| Drawer toggle | The toggle rides the panel's **trailing edge**, always 27pt outside it: a drawer's pull belongs on the outside, and it stays out over the chat where it is still part of the home page. It travels right with the panel (measured 27 → 60 → 307 → 340 → 349pt over one open animation) and lands back on the chat bar's leading slot when closed, so `ChatView` can hand its own copy over at that moment with no jump. While the drawer is out the bar also drops its trailing buttons, which the toggle would otherwise sit on. |
| Settings | Pushed in the same navigation stack. **模型 has its own page** and holds nothing but models: filter chips (全部 / 视觉 / 文本), then 视觉模型 / 文本模型 sections, one compact row each. Generation and connection settings are separate pages. |

There are no bottom tabs, no conversation title in the bar, and no per-conversation settings
panel. Renaming, exporting and deleting a chat are in the drawer's context menu. There is no
temporary-conversation switch: every chat is kept.

Pinning and batch actions: the `checkmark.circle` toggle sits on the **今天 heading row**, right
aligned and vertically centred on the caption (both centres measured at y = 244.6pt in a 402pt
window). It is an icon, not the word 选择 — a glyph lines up with the caption where a label would
not. If there is no 今天 group the toggle moves to the topmost group that exists, so it never
disappears from a list of older chats. Tapping it again — or the xmark that appears in the header,
which does not scroll — leaves selection mode. Tick rows, then 置顶 / 删除 in a bar at the bottom.
The context menu on a single row offers the same pin toggle. A pinned chat sorts above the day
groups regardless of age; a batch delete is one undo.

The empty chat is only the mark and "想聊点什么？" — no example questions,
because a guessed prompt is worse than an empty composer.

Composer, following DeepSeek: one bordered box with the field on top and a button row underneath.
That row is **right-aligned** — attach (`+`) and the round send button. Nothing sits at the leading
edge of the field, and there is no mic: dictation was never implemented, and a button that cannot
work is worse than no button.

Both circles come from one set (`ComposerCircle.size`, 34pt), so the row reads as a group rather
than a glyph next to a button: `+` is outlined only and send is the one filled. The fill encodes
state — accent when there is something to send, `fill.tertiary` when empty, and `fill.tertiary`
again while answering, when the glyph becomes `stop.fill`. Stop is deliberately **not** red: it is a
pause, not a failure, and a red control in the composer reads as an error while the model is simply
talking.

**Return sends.** `TextField(axis: .vertical)` turns every Return into a newline and never calls
`onSubmit`, so the button was the only way to send. The field is a `UITextView` behind
`ComposerField` instead:

- Return → send. Shift+Return → line break. A pasted block keeps its newlines.
- While a Chinese IME has a candidate open (`markedTextRange != nil`) Return belongs to the input
  method, so nothing is sent.
- Grows from one to six lines, then scrolls. The height comes from an explicit
  `sizeThatFits(_:uiView:context:)`: SwiftUI's default for a `UIViewRepresentable` returns the
  *proposal*, which made the field 835pt tall and pushed the whole chat off screen.
- Soft keyboard and hardware keyboard take the same path: both arrive as an inserted `"\n"` in
  `textView(_:shouldChangeTextIn:replacementText:)`, which is the one hook that covers iPhone and
  Mac.

The empty chat shows only the mark and "想聊点什么？". The privacy claim lives in 设置 → 隐私与数据,
not on the chat screen.

**加号 opens a tray, not a menu.** Under the field: a strip of the 24 newest photos, then three large
tiles — 拍照 / 相册 / 文件. A `Menu` was the wrong shape: it opens away from the control, cannot
show previews, and reads as a context menu rather than a set of destinations. The `+` turns into ✕
while the tray is open, the tray closes on send, and each destination closes it before presenting a
cover (a cover over a still-animating tray leaves it visible underneath).

- **The strip is the shortcut.** Tapping a thumbnail reads that asset and attaches it — no picker,
  no modal. It needs photo-library access, requested on the first open; **denied is not an error**
  and only means the strip is absent. The three tiles work either way, because
  `PHPickerViewController` needs no permission at all.
- **相册** still opens the full library picker, which is where you go when the photo is not recent.
- Thumbnails load at the size they are drawn (`PhotoThumbnail`), so a strip of 24 is 24 small
  requests. `requestImage` can deliver a degraded image and then the final one, so the continuation
  is guarded to resume once — resuming twice traps.

**Every picture is re-encoded to JPEG** at the app layer (`Files.storeImage`). The photo library hands
back the *original* format, which on any modern iPhone is HEIC, and the engine's image loader reads
JPEG and PNG but not HEIC. Storing the bytes verbatim named `.jpg` meant a library photo failed at
generation time as `notInstalled`, so the message went red with 没有发出去 and nothing was sent —
the exact symptom reported. Re-encoding also bakes EXIF orientation into the pixels (the loader
ignores the tag) and caps the long edge at 1600px, since each slice the model reads is 448px.
A picture that still cannot be decoded raises `EngineError.unreadableImage`, which is separate from
`notInstalled` so the screen can say which of the two is wrong.

Attachments behave differently by kind, because a photo and a PDF are not the same thing:

- **Photos** are shown at size in the sent message — up to 280×340pt, `scaledToFit` so the whole
  frame is visible rather than a `fill` crop the model never saw. Several attach as a 116pt row.
  Tapping opens the full-screen viewer (pinch or double-tap zooms).
- **Documents and videos** stay a 40pt chip, since expanding a PDF page would push the caption off
  the screen.
- In the composer, everything stays a chip with an ✕.

**Suggestions come with a picture.** While a photo is attached and the field is empty, a row of
questions appears above the field. Tapping one sends it.

| Label | Prompt sent | Task |
|---|---|---|
| 这是什么 | 这是什么？用一两句话说明。 | identify |
| 翻译文字 | 翻译图里的文字，先给原文，再给译文。 | translate |
| 提取文字 | 把图里的文字原样提取出来，保留分行。 | OCR |
| 总结内容 | 用几句话总结这张图的内容。 | summarise |

Four characters each and four different tasks. An earlier set had 这是什么 next to 图里有什么, which
is the same question twice — a set of four has to be four choices, not four phrasings.

The label and the prompt are deliberately different: a suggestion is a tap, not a sentence to read,
but "翻译一下" alone leaves the model guessing whether it is the sign, the caption, or every word in
the frame that should be translated. Each label is a different *task*, not four phrasings of one.

The set is fixed rather than model-generated: generating them would need a full pass over the image
first, which on this hardware costs more than typing the question.

Messages follow the same reference: the user gets a bubble with one tight corner pointing back
at them; the assistant gets no bubble, just a small mark, the model name, full-width text, and a
quiet row of actions underneath.

### Reply typography

`MarkdownView` renders blocks, because `Text` only understands inline markdown. The spacing is
tuned against the reference app rather than left at SwiftUI's defaults:

| Block | Treatment |
|---|---|
| Paragraph | body, `lineSpacing` +6 (≈1.6 line box) |
| Heading | h1 `title2.bold`, h2 `title3.semibold`, h3 `headline.semibold`; 12/8/4pt above |
| Quote | one `Capsule` bar (`secondary` at 45%, 3pt) for the **whole** quote, paragraphs split on blank `>` lines, text at 86% |
| List | consecutive lines grouped into one block; 8pt between items, 16pt around the block |
| Code | monospaced with a fill; inline spans get a background so they read as code |
| Table | grid in a horizontal scroller, header row semibold, cells wrap at 220pt |

Block spacing is 16 and the thread keeps **20pt** of side air (16 made a long reply touch both
edges, which reads as dense however good the line height is). Headings carry their own top padding
rather than relying on the block gap, so the space between sections stays larger than the space
inside one. A `.quaternary` quote bar was almost invisible in dark mode, which is why the bar is
`secondary` — a reading aid that cannot be seen is not one.

`-markdown-selftest` renders a sample covering every block with no model and no download, so the
typography can be checked by looking at it:

```sh
xcrun simctl launch booted com.tianchi.Comni -markdown-selftest
```

Anything that sets `AppModel.settingsRoute` — a banner, a model error, the gear — pushes that page
in the chat's navigation stack. iPad and macOS layouts come later, so nothing branches on
`horizontalSizeClass`.

## Getting a model in, fastest loop

While the engine or the UI is being worked on, skip the download entirely:

```sh
app/ios/scripts/install-model.sh -d "iPhone 18 Pro"        # MiniCPM-V 4.7 1B from ~/model
app/ios/scripts/install-model.sh ~/some/other/gguf-folder  # any folder of .gguf files
```

It copies one GGUF to `model.gguf` and the projector to `mmproj.gguf` inside the container, so
the app starts with that model already installed. Re-run it after swapping weights.

Folders holding several quants are the normal case, and picking blindly gets it wrong: the
`LCO-MiniCPM-V-4.7-35B-A3B-gguf` folder has a 21 GB stock `Q4_K_M` next to the 15.5 GB repack
whose experts are expert-major, so only the repack streams. The script therefore prefers the
files carrying `les.moe.layout` (the marker the streaming loader looks for) and takes the
smallest of those, prints which it picked, and takes `--file`, `--id`, `--name`, `--spec` to
override. `--dry-run` resolves the choice and stops before copying 15 GB.

A folder the catalog already knows installs under that id, so a hand-copied model shows up in
the picker as the entry it is. `info.json` is per model: writing the 1B's names into a copied
35B labels it as the wrong model and gives two entries the same `modelID`.

For a zero-copy loop, point the app at a folder on the Mac instead:

```sh
xcrun simctl launch booted com.tianchi.Comni -model-dir ~/model/MiniCPM/MiniCPM-V-4.7-1B-gguf
```

Both the container layout (`model.gguf` + `mmproj.gguf`) and a raw Hub folder
(`MiniCPM-V-4_7-1B-Q4_K_M.gguf` + `mmproj-model-f16.gguf`) are understood. Folders named
this way are read-only: the app never deletes from them.

## Build and run

Requires Xcode 27 on an Apple-silicon Mac.

**Development runs on the Mac itself, as a Mac Catalyst app.** One window, real Metal, no
simulator to boot. Device builds are not wired up: this is development.

```sh
# 1. Build the engine framework (once, and after engine changes)
app/ios/scripts/build-xcframework.sh        # all three slices, ~50s

# 2. Build, install and launch
app/ios/scripts/run.sh                      # Mac
app/ios/scripts/run.sh --sim                # iOS simulator instead
```

`run.sh` builds into `app/ios/build/DerivedData`, then launches. The Mac app lands at
`build/DerivedData/Build/Products/Debug-maccatalyst/LComni.app`.

```sh
app/ios/scripts/run.sh --build-only        # compile only
app/ios/scripts/run.sh --sim "iPhone 17e"  # a named simulator
app/ios/scripts/run.sh --list              # available iOS 26 / 27 simulators
app/ios/scripts/run.sh --release           # Release instead of Debug
app/ios/scripts/run.sh -- -open-history    # launch arguments after `--`
```

The full xcodebuild log of the last run is at `app/ios/build/last-build.log`.

### Mac Catalyst

The app target has `SUPPORTS_MACCATALYST = YES` and lists `macosx` in `SUPPORTED_PLATFORMS`, so
Xcode offers "My Mac (Mac Catalyst)" as a destination. `build-xcframework.sh` builds a
`maccatalyst` slice with `-target arm64-apple-ios${CATALYST_OS}-macabi` (default 27.0); without it
the app links fine and then fails at load time.

`SLICES` picks which engine slices to build, and the default is all three:

```sh
SLICES=maccatalyst app/ios/scripts/build-xcframework.sh   # Mac only, ~20s
SLICES="ios-sim maccatalyst" app/ios/scripts/build-xcframework.sh
```

Running the binary directly prints the `SELFTEST` hooks, which is how the Mac build is checked:

```sh
"app/ios/build/DerivedData/Build/Products/Debug-maccatalyst/LComni.app/Contents/MacOS/LComni" \
    -model-dir ~/model/MiniCPM/MiniCPM-V-4.7-1B-gguf -engine-selftest
```

### iOS simulator

`run.sh --sim` picks a booted iOS 26 or 27 simulator, booting one if none is up. It refuses a
booted simulator on an older runtime, because the app targets iOS 26 and would fail to install.

Tests and the Xcode project still work as before:

```sh
(cd app/ios/Packages/LComniCore && swift test)
open app/ios/LComni.xcodeproj
```

`build-xcframework.sh` configures cmake for `iphoneos` and `iphonesimulator`, builds the
`mtmd` target (which pulls `llama`, `ggml`, `ggml-metal`, `ggml-blas`), merges the static
libraries per slice and writes `app/ios/thirdparty/llama.xcframework` with headers and a
module map. Static, so there is nothing to embed or sign.

Bundle identifier: `com.tianchi.Comni`. Display name: `LComni`.

The identifier matches the existing App Store Connect record (`Comni - com.tianchi.Comni`), because the
`LComni` app name is unique per account and already belongs to that record. Note the capital `C`:
bundle identifiers are case-sensitive, so `com.tianchi.comni` is a different app.

**It must carry `com.apple.developer.kernel.increased-memory-limit`.** The team itself is already
approved for the entitlement — its `com.tianchi.lcomni` App ID has it — but this App ID does not, and
until the capability is ticked on the identifier a device build fails with "Provisioning profile
doesn't include the Increased Memory Limit capability". That error is the signal, not a bug: without
the entitlement the 35B streaming path cannot map its 14.4 GB file at all.

## Models

The catalog is built into the app (`LComni/Engine/ModelCatalog.swift`):

| Option id | Kind | Files | Size |
|---|---|---|---|
| `minicpm-v-4.7-1b-q4` | vision | `MiniCPM-V-4_7-1B-Q4_K_M.gguf` + `mmproj-model-f16.gguf` | 1.78 GB |
| `minicpm-v-4.7-1b-q8` | vision | `MiniCPM-V-4_7-1B-Q8_0.gguf` + `mmproj-model-f16.gguf` | 2.19 GB |
| `qwen3-0.6b-q8` | text | `Qwen3-0.6B-Q8_0.gguf` | 0.64 GB |

There are three hosts, and the downloader does not guess which one to use — it asks all of them at
once.

Each host is probed with a one-byte `Range: bytes=0-0` request. The first to answer with the file's
real size wins and the rest are cancelled before any of the file is transferred; the winner is then
streamed, and if it dies mid-download the next host continues from the bytes already on disk.

An earlier version ordered the hosts by `Locale.current.region` and fell back sequentially. That
guess is wrong often enough to matter — a phone bought abroad, a VPN, an English interface on a
Chinese connection — and every wrong guess cost a 15s stall. The probe answers the same question
with evidence instead of a setting.

Rejecting a wrong size is what makes this safe: an error page or a redirect body can answer quickly
with 200, and without the check it would win the race and fail halfway through.

ModelScope exists for readers in mainland China, where `huggingface.co` has no PoP and therefore
stalls rather than fails. The Hub still leads the list as a tie-break, because when it works it is
the one host that is not a third party — an app whose claim is that content stays on the device
should not default to a proxy or to another platform's mirror.

ModelScope keeps every model in one repo (`zerg13/LComni`), one folder per model, named after the
**Hub repo's short name** — not `org/repo`. Every LCO repack is published under `LComni/` on the Hub,
so dropping the organisation segment covers them; a model republished under a different folder name
declares it through `modelScopePath` instead of relying on the rule.

```
LCO-MiniCPM-V-4.7-35B-A3B-gguf/mmproj-model-f16.gguf
LCO-MiniCPM5-15B-A2.5B-gguf/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf
```

Files are fetched through the API, **not** through `resolve/master`:

```
https://modelscope.cn/api/v1/models/zerg13/LComni/repo?Revision=master&FilePath=<folder>%2F<file>
```

`resolve/master` answers **404 for a file inside a subdirectory**, while working for a top-level one.
It looks like it works because the redirect it issues carries a `Content-Range` header, so a probe sent
without following redirects reports 206 and then the body 404s. The API form returns 206 with the
correct `Content-Range` for both. The revision is `master`, not `main`: ModelScope keeps git's default
branch name.

Each file is fetched with an HTTP `Range` request, so pausing keeps the partial file and resuming
continues from its last byte. The file is then checked against the LFS SHA-256 published by the Hub
before it is moved into place.

`-download-base <url>` replaces the whole list while debugging. The URL shape differs per host, so the
kind is inferred from the string rather than assumed — a base pointed at a local `Range` server wants
the Hub shape, one containing `modelscope.cn` wants the `/resolve/master/` shape.

Entries that need more memory than the device has are filtered out of the picker
(`memoryGB ≈ sizeGB × 1.35 + 0.9`, compared with 60% of physical memory).

Installed models live in one folder per option:

```
<Application Support>/LComni/Models/<option-id>/
    model.gguf      text model
    mmproj.gguf     vision projector, absent for text-only models
    info.json       display names and spec labels
```

Hand-copied folders are picked up too as long as they follow that layout and are not in the
built-in catalog. There is no download step needed for them:

```sh
DATA=$(xcrun simctl get_app_container booted com.tianchi.Comni data)
DEST="$DATA/Library/Application Support/LComni/Models/minicpm-v-4.7-1b-q4"
mkdir -p "$DEST"
cp MiniCPM-V-4_7-1B-Q4_K_M.gguf "$DEST/model.gguf"
cp mmproj-model-f16.gguf        "$DEST/mmproj.gguf"
```

**Skipping the model.** A model is 1.8 GB at the smallest and 16.6 GB at the largest, so first
run cannot end at a download wall: the picker's last row is 先不下载，先进去看看, which enters the
app with nothing installed. Then the thread — not a silent disabled send button — says 还没有模型
and offers 去选模型, and 知道啦 quiets it for the session. Skipping is stored like any other
onboarding answer, so the next launch goes straight in. A model already on disk shows 已在这台设备上
in the list and 直接用这个 instead of a download, which is what the side-loading loop below relies on.

`-stub` replaces the engine with the design stub, for walking screens with no weights at all.

## Checking it without the UI

Every hook prints `SELFTEST ...` lines to stderr.

```sh
# Load a model and generate one answer (vision too, with -engine-selftest-image)
xcrun simctl launch --console-pty booted com.tianchi.Comni -engine-selftest
xcrun simctl launch --console-pty booted com.tianchi.Comni \
    -engine-selftest -engine-selftest-model qwen3-0.6b-q8 \
    -engine-selftest-image /path/in/container/pic.jpg

# Real download with a pause and resume in the middle
xcrun simctl launch --console-pty booted com.tianchi.Comni -download-selftest qwen3-0.6b-q8

# Drive AppModel once: load on demand, send, stream, print the reply
xcrun simctl launch --console-pty booted com.tianchi.Comni -autosend

# What the rules layer loaded: onboarding, catalog, installed, conversations
xcrun simctl launch --console-pty booted com.tianchi.Comni -dump-state

# Open the history drawer, or go straight to a settings page
xcrun simctl launch booted com.tianchi.Comni -open-history

# Fill the composer instead of typing, e.g. to screenshot the send button's enabled state
xcrun simctl launch booted com.tianchi.Comni -stub -draft "帮我看看这张单据"

# Drive the composer's Return path through the live text view: finds the UITextView, asks its
# delegate the question UIKit asks on Return, and reports whether the message actually went out
xcrun simctl launch --console-pty booted com.tianchi.Comni -stub -enter-selftest

# Switch to an installed model and answer once; prints the load time and the answer
xcrun simctl launch --console-pty booted com.tianchi.Comni -use-model minicpm-v-4.7-35b-a3b-whole \
  -engine-selftest-text "用一句话介绍你自己。"

# Load a streamed-expert gguf through the real engine path (header probe, slot bank, packed region)
xcrun simctl launch --console-pty booted com.tianchi.Comni -les-selftest /path/to/model.gguf

# Open the attachment tray on launch, for layout screenshots
xcrun simctl launch booted com.tianchi.Comni -stub -open-tray

# Read the newest library asset and attach it, which is what tapping a thumbnail does
xcrun simctl launch --console-pty booted com.tianchi.Comni -stub -photos-selftest

# Attach N pictures through the tray's path and send, printing what reached the engine
xcrun simctl launch --console-pty booted com.tianchi.Comni -stub -attach-selftest 3

# Same, from files on disk, which is how a HEIC regression is caught (repeatable flag)
xcrun simctl launch --console-pty booted com.tianchi.Comni -stub -attach-selftest 2 \
  -engine-selftest-image /tmp/photo.heic -engine-selftest-image /tmp/photo.jpg

# Seed the simulator's library so the strip has something in it
xcrun simctl addmedia booted ~/Pictures/one.jpg
xcrun simctl launch booted com.tianchi.Comni -open-settings

# Replay the drawer's motion on its own: open at 1.5 s, close at 3.3 s. `-slow-anim` stretches
# the 0.26 s transition to 2 s so a burst of `simctl io screenshot` can catch single frames.
xcrun simctl launch booted com.tianchi.Comni -demo-drawer -slow-anim
```

Motion is worth measuring rather than eyeballing, because `onGeometryChange` reports the state an
animation is heading to, not the frame being drawn. To check the drawer's travel, log
`layer.presentation()` from a `CADisplayLink` (`-demo-drawer` exists for exactly that). The
numbers that matter: the header button must stay put in the window while the panel's right edge
advances.

Two debug switches exist for networks the app cannot use directly:

- `-download-base <url>` replaces the endpoint list, e.g. a local `Range` server.
- `-direct-network` sets `connectionProxyDictionary = [:]`. A local HTTP proxy that cannot
  tunnel HTTPS otherwise fails the TLS handshake inside the simulator (`-1200`).

Headless screenshots from `simctl` are unreliable on this simulator: glass surfaces render as
flat white in light appearance. Take the shot in dark appearance and invert it, or threshold a
light shot to keep only the ink. `-dump-state` also prints the live UIKit tree (windows, bars,
buttons with frames). For anything visual, run the app in Xcode.

## Architectures

The engine is arm64-only: every slice of `thirdparty/llama.xcframework` is a non-fat arm64 archive.
Debug gets away with it because `ONLY_ACTIVE_ARCH = YES` compiles just the host arch. **Release
does not**, so a plain Release simulator build asks the linker for x86_64, ignores every object in
the archive, and fails with a wall of `found architecture 'arm64', required architecture 'x86_64'`
followed by `linker command failed`. The project therefore excludes x86_64 for the simulator and
Catalyst SDKs:

```
"EXCLUDED_ARCHS[sdk=iphonesimulator*]" = x86_64;
"EXCLUDED_ARCHS[sdk=macosx*]" = x86_64;
```

Keep those if you ever regenerate the project, or build the framework as a universal binary. Note
the quotes: an unquoted `EXCLUDED_ARCHS[sdk=...]` key makes `xcodebuild` refuse to read the project
at all ("Unable to read project").

`SUPPORTED_PLATFORMS` is `"iphoneos iphonesimulator"` on purpose — **no `macosx`**. Adding it makes
the target a *native* macOS app as well as a Catalyst one, and Xcode's "My Mac" then resolves to
`platform:macOS` instead of `platform:macOS, variant:Mac Catalyst`. The native build needs a
`macosx` slice the framework does not have, so it fails with:

```
While building for macOS, no library for this platform was found in '.../llama.xcframework'
```

alongside a `frameworkSigningMismatch` diagnostic about the framework being unsigned. The unsigned
part is a red herring: the archive is static, is linked rather than embedded, and there is no Embed
Frameworks phase to sign. `SUPPORTS_MACCATALYST = YES` alone is what puts the app on the Mac.
Verify with `xcodebuild -showdestinations`: "My Mac" must read
`platform:macOS, arch:arm64, variant:Mac Catalyst`.

## Simulator notes

The simulator's Metal shim caps shared-memory buffers below what CLIP and the compute graph
ask for, so `LlamaEngine` runs with `n_gpu_layers = 0`, `use_gpu = false` for the projector
and no warmup under `targetEnvironment(simulator)`. Device builds use Metal. Expect slow
vision turns on the simulator; they are not representative.

## Layout

| Path | Contents |
|---|---|
| `LComni/App/` | Entry point, root view, the history drawer |
| `scripts/make-icons.py` | Draws the 1024pt app icon from the brand mark |
| `LComni/Chat/` | Chat, composer, attachments, banners |
| `LComni/Onboarding/` | Welcome, model choice, download |
| `LComni/Settings/` | All settings pages |
| `LComni/Engine/` | Catalog, downloader, `LlamaEngine`, model store, launch wiring, self tests |
| `LComni/Shared/` | Typed state to copy, brand mark, styles, preview data |
| `Packages/LComniCore/` | Rules and state, no SwiftUI, `swift test` |
| `scripts/build-xcframework.sh` | Engine framework build (iOS, simulator, Mac Catalyst) |
| `scripts/run.sh` | Build and launch: Mac by default, `--sim` for the simulator |
| `scripts/install-model.sh` | Copy a GGUF into the container |
| `thirdparty/llama.xcframework` | Generated, ignored |

`Engine` and `ModelStore` in `Packages/LComniCore/Sources/LComniCore/Engine.swift` are the
only seam for inference:

- `load` → model + mmproj init; `ContextSizedEngine.setContextLength` carries the
  运行方式 preset's `n_ctx` in right before it
- `prepareImage` → durable copy (the bitmap is decoded at generation)
- `generate` → render the ChatML prompt, `mtmd_helper_eval_chunks` for vision or a batched
  `llama_decode` for text, then sample token by token
- cancelling the consuming task stops generation; text already produced stays
- `unload` frees both contexts

The assistant prefix comes from the model's own chat template: the converted MiniCPM-V
GGUFs close an empty `<think>` block unconditionally, Qwen3 only opens one behind
`enable_thinking`.

Launch arguments still drive the design's states, e.g. `-stub offline,oom`
(see `StubOptions(arguments:)`).

## Settings, and why each page exists

The list is three bands, in the order a reader thinks about them — which model, how it answers,
then the app around it:

| Band | Page | What it holds |
|---|---|---|
| 这台设备 | 模型 | the install/switch/remove list |
| 回答 | 回答与人设 | 回答语言, 回答长度, 称呼, 人设 — what an answer says |
| | 生成与性能 | 运行方式, 高清细节, 显示技术信息 — how much work one answer costs |
| | 生成参数 | 采样, 上下文与设备, 恢复默认 — the llama.cpp numbers |
| LComni | 通用 | 界面语言, 打开时进入, 只在 Wi-Fi 下下载 — the app itself |
| | 隐私与数据 | 权限, 隐藏内容, 清除对话 — what is stored and who can see it |

通用 sits in the **LComni** band rather than at the top: its settings are the interface language,
what opens on launch, and how downloads may use the network — all facts about the app, not about a
model or a reply. Putting it above 模型 implied it was the first thing to configure, and it is not.

Two moves came out of this review:

- **只在 Wi-Fi 下下载 left 生成与性能 for 通用.** It was never about generation — and it is not
  about a model either: it applies to every download whichever model is picked, so by the rule the
  rest of this list follows it belongs with 界面语言 and 打开时进入, which are also facts about the
  app rather than about a model or a reply. The move also fixed a reachability bug: on 模型 the
  section sat inside `if !model.catalog.isEmpty`, so with the catalog unreachable — offline, or an
  endpoint down — the toggle disappeared exactly when someone would go looking for it. What a
  download is doing is still reported where it happens, on the model row and in the chat banner.
- **高级 became 生成参数.** A page titled "advanced" tells a reader nothing about whether they
  want it; every row on it is a generation parameter, so the title says that. The 显示技术信息
  toggle moved out of it to 生成与性能, where the speed it displays is already the subject; on
  the parameters page it was the one row that was neither a parameter nor about generating.
  "显卡加速层数" also became "GPU 加速层数" — there is no discrete graphics card on an iPhone.

## Licensing

**No in-app acknowledgements page, on purpose.** The reference app has none, and neither do
llama.cpp's own `llama.swiftui` and `llama.android` samples (the Android one only *reads* an optional
`general.license` out of the GGUF metadata, and most GGUFs do not carry one). More to the point, the
list would grow with every model added and every backend integrated — a per-model declaration is a
maintenance tax that buys nothing here, since the weights are MIT or Apache-2.0 and the reader
fetches them from the Hub, where the licence is already on the model card.

**What does carry the terms is the repository.** `app/ios` is part of `llama.cpp-omni` and covered by
its root `LICENSE` (MIT, including `Copyright (c) 2026 tc-mb`), so no separate licence file is
needed. The only obligation that survives into the shipped binary is MIT's notice clause for the
statically linked engine, which the repository-level notice satisfies for anyone reading the source.
If this directory ever moves to its own repository, it needs its own `LICENSE`.

## Localisation

Four languages — `zh-Hans` (source), `zh-Hant-HK`, `zh-Hant-TW`, `en` — in
`LComni/Localizable.xcstrings`, plus `InfoPlist.xcstrings` for the permission prompts.

The catalogue is checked against what the compiler actually extracts, not against a grep:
`SWIFT_EMIT_LOC_STRINGS=YES` writes `.stringsdata` for every Swift file, and those hold the real key
set (they also carry `comment:` prose, so a key is matched on its literal segments with `%@` / `%lld`
placeholders flattened). Cleaning it that way removed 287 entries left behind by features that no
longer exist — iCloud backup, scheduled reminders, an online-search toggle — and filled in 44 live
strings that had been extracted but never translated, which meant an English reader saw Chinese.

Verified in the built bundle rather than on screen: `en.lproj/Localizable.strings` holds 248 keys,
`zh-Hans`/`zh-Hant-HK`/`zh-Hant-TW` hold 250 each, and the two-key difference is the pluralised
import notice that lives in `en.lproj/Localizable.stringsdict`.

## Not there yet

- **No assistants, at all.** Scenes (生活/工作/游戏/社区助手) were a label in the history row and
  nothing else: `SceneID` never reached the prompt, so all four produced identical output. Deleted
  outright — `SceneID`, `Conversation.scene`, `Prefs.defaultScene`, 设置 → 应用场景, and the
  "新对话的场景" picker. There is one assistant, and its behaviour is 回答与人设's `persona`.
- **No cloud, at all.** There is one engine and it runs on the device. The remote-server path
  (`Place`, `PlaceMark`, the address/token fields, 运行位置), the iCloud backup path
  (`BackupService`, 备份 and 联网记录) and the offline switch that gated them are deleted rather
  than hidden behind a flag: none of it was ever connected, and a dead seam is a thing to
  maintain. `PrivacyStatement` now has exactly one case, `onDevice`. There is no custom backup code
  either: the conversations and their attachments are left to the *system* backup, and the model
  folder is marked as excluded, so a restore brings the chats back without dragging tens of
  gigabytes of weights through iCloud. See `AppPaths.excludeFromBackup`.
- **思考模式 is off.** The engine can open a real `<think>` block (`GenerateRequest.thinking`)
  and streams it as `.reasoning`, and the thread can draw a collapsible trace, but the shipped
  MiniCPM-V GGUFs close the think block in their own template, so the model never emits
  `</think>` and the answer ends up empty. Kept dormant until a `thinking/` GGUF is installed.

### Settings that were shown but did nothing (removed)

Every row below existed, saved a value, and changed nothing — no consumer anywhere in the code.
A switch that pretends to protect you is worse than no switch, so they are gone rather than
disabled: `haptics`, `encrypt` (加密保存), `idleRelease` (空闲后释放), `thermal` (发热时降低负载),
`retention` (自动清理), `crashReports` / `updates` / `analytics` (联网), plus the two pages that
existed only to be empty — 定时通知 and the 资源服务 page that used to hang off 高级.

The 联网 section was the worst of them: it claimed 「只有版本号、使用统计和崩溃报告会联网」 while
the app has no networking code at all. The privacy page now says what is true — everything stays
on the device, nothing goes online.

Also removed: the 导出 menu item in history. `ArchiveService` is unconnected in the live app, so
tapping it could only produce 「这项还没接入」. The implementation and its test are still there
(`export` / `importFile` / `DemoServices`), so wiring a local JSON export back into the UI is a
one-line change when wanted.

**Still unimplemented, and now stated as such:**

| Feature | State |
|---|---|
| 定时通知 (scheduled reminders) | Engine never emits `.action`; `scheduleNotification` throws `notConnected`; no notification permission is ever requested |
| 记住我的偏好 (memories) | Engine never emits `.memory`, so `memories` can never gain an entry. Storage and prompt injection stay (tested, and harmless when empty) |
| 应用锁 (app lock) | `AppLockService` has no implementation, so `isAvailable` is false and the app never locks. The 隐私 page footer says so outright |
| 导出 / 导入 | Implemented behind `ArchiveService`, not reachable from the UI |

## Streamed-expert MoE (the `LCO-` file)

`MiniCPM-V 4.7 35B-A3B` is a 256-expert MoE that activates 8. The ordinary GGUF of it is 15.5 GB and
must be resident to run. The Hub has a second artifact —
[`LComni/LCO-MiniCPM-V-4.7-35B-A3B-gguf`](https://huggingface.co/LComni/LCO-MiniCPM-V-4.7-35B-A3B-gguf) —
holding the *same weights* in a different arrangement: each expert's `gate|up|down` is contiguous, so
one `preadv` fetches one expert and the 12.9 GB of experts never has to be resident. Only the ~1.55 GiB
of non-expert weights plus a slot bank stay in memory (~2.75 GB with the projector).

That is not something the app can decide per file — the loader requires agreement in both directions
(a file declaring a layout is rejected with `moe_slot_bank == 0`; a file without one is rejected with a
non-zero bank). So:

- `LlamaEngine.streamsExperts(path)` reads `les.moe.layout` / `les.moe.descriptor` out of the gguf
  header (`no_alloc`, so the 15 GB is not touched) and only then sets `moe_slot_bank`.
- The bank is **one whole expert set** (`<arch>.expert_count`, 256 here → 330 MiB resident), not 32.
  Every slot is also prompt-eval capacity: one ubatch of 512 tokens fans out over all 256 experts,
  and a 32-slot bank throws `layer 0 requires more than 32 unique experts in one graph` on the very
  first prefill. `llama_model_loader` reports the cost when it clamps a bank.
- A streamed file can be run two ways, and the app exposes both as 设置 → 生成与性能 → 专家读取方式:

  | Mode | `moe_slot_bank` | How experts are reached | Source |
  |---|---|---|---|
  | 快速 (`fast`) | 0 | strided view into the mapped file; the OS page cache caches them | `680a4777f` |
  | 省内存 (`saver`) | one whole expert set | `preadv` through a resident bank + per-layer window + prefetch | this tree |

  The app always uses the streaming path for an LES file. The mapped path exists in the engine but
  is restricted by the loader to `minicpm5_moe`, and MiniCPM-V 4.7 is `qwen35moe`, so it is not an
  option here — and there is no "load it all into memory" alternative either: 15.5 GB of experts is
  the entire reason LES exists.
- `ModelOption.expertLayout` records which packing a catalog entry needs. `LocalModelStore` drops the
  entry unless the linked binary reads it, so a build that cannot open the file never offers a 15 GB
  download. The binary's capabilities come from `Config/Engine.xcconfig`, written by
  `scripts/build-xcframework.sh` as a Swift compilation condition (`LCOMNI_EXPERTS_LAYOUT`) — a
  compile condition rather than an `Info.plist` key because Xcode only injects `INFOPLIST_KEY_` names
  it recognises.
- `LLAMA_SRC=<path>` lets that script build from another engine checkout, for the day the newer
  `les.moe.descriptor` packing ships. The current Hub file uses `les.moe.layout`, which this tree
  already reads.

Measured on an M4 Max, whole-file 15.5 GB Q3_K via the local model folder: **load 2.6 s**, and the
answer is the same weights, so quality is identical to the non-LES file.

Measured on iPhone (`CiPhone18pm`, the 14.44 GiB `mix_q3gud_im` file, `-autosend`): load ~2 min from
the app container, `moe_slot_bank=256`, then a normal answer —
「我是一个人工智能助手，致力于通过自然语言交互为用户提供高效、准确的信息支持与问题解决服务。」

Measured after the entitlement landed, `mix_q3gud_im` on `CiPhone18pm` (12 GB): `bank=256`,
`window=56`, `K=8`, steady state **~20 tok/s** (peak 20.6), whole-answer average 14.3 tok/s including
the cold cache. The reference app's 24.4 t/s memory-saver figure is the same engine on a 12 GB Pro
Max with `c=64`; the remaining gap is window width, which is what the entitlement's ceiling allows
on this particular phone.

> Engine commits after `350a835d` are what make this path work at all (`680a4777f` mapped experts,
> `62da88e75` bank/ubatch guard, `eefebf4e3` trained predictor). Before catching up, this tree could
> not run the file at all, which is why an earlier revision of this file blamed iOS for it.

### Decode cache and prefetch: the difference between usable and half speed

Streaming alone still reads every token's experts on the critical path. The engine has two
mechanisms for that, both read from the environment **once at load**, so the app sets them right
before `llama_model_load_from_file`:

| Variable | Value | Effect |
|---|---|---|
| `LLAMA_MOE_DECODE_WINDOW` | `c` slots/layer | Per-layer LRU of recently used experts; without it every token pays a `preadv` |
| `LLAMA_MOE_LOOKAHEAD_PREFETCH` | `1` | Predicts the next layer's experts and reads them while the current layer runs on GPU |
| `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` | `8` | One whole top-k; deeper only shrinks the cache because prefetch and cache share one LRU |

### The entitlement that made all of this possible

`LComni/LComni.entitlements` carries `com.apple.developer.kernel.increased-memory-limit`, scoped to
the iOS SDKs so Mac Catalyst keeps building without a profile. Without it iOS caps this app at
**3.5 GB** no matter how much RAM the phone has:

| | no entitlement | with entitlement |
|---|---|---|
| `os_proc_available_memory()` at load | 3.49 GB | 6.39 GB |
| `mmap` of the 14.4 GB file | `Cannot allocate memory` | succeeds |
| decode window computed | 0 (cache off) | 56 slots + K=8 |
| measured decode | — (jetsam) | ~20 tok/s steady, 20.6 peak |

So the earlier conclusions in this file — "iOS cannot map 15 GB", "the window does not fit" — were
symptoms of a missing entitlement, not of the device. The reference app has carried
`increased-memory-limit` all along, which is why its numbers were unreachable here.

`c` is still computed rather than hard-coded, because the entitlement raises the ceiling without
making it infinite: `decodeWindowSlots()` takes the smaller of `os_proc_available_memory()` and the
device tier minus footprint, subtracts the 2400 MiB baseline (projector, compute graph, 2k KV) and,
when the file is read instead of mapped, its non-expert weights. A mapped file's non-expert weights
are clean file-backed pages the system can evict, so they are not charged. The result is rounded
down to 8 and clamped to 64; below 16 slots the cache is turned off rather than half-on. Expert
geometry comes from `llama_moe_experts_geometry_from_file`, not from hard-coded strides.

`n_ubatch` is 1024 and the engine caps it itself when a small bank cannot hold one chunk's expert
fan-out (`62da88e75`). The app deliberately does **not** duplicate that arithmetic: it had a copy,
which is how a stale `bank / top_k` formula ended up fighting the engine's own guard.

The engine's own log is the source of truth for whether any of this took: `[les] decode-cache:
on cache=… prefetch=…` versus `decode-cache: off`. The app mirrors that log to
`Library/Application Support/LComni/engine.log` (`startMirroringLogs`), because on a phone a crash
otherwise takes the reason with it.

## Speed readout

Two numbers, deliberately separate:

- **Live, while streaming** — a `speed` event every ~0.15 s carrying a trailing 8-token window of
  decode-only throughput, shown under the streaming reply as `NN tok/s`. Trailing rather than
  cumulative so the first tokens after a long prefill do not pin it low.
- **Finished** — `ReplyStats.tokensPerSecond` is decode tokens over **decode** time. It used to be
  over prefill + decode, which is why a phone generating 20 tok/s reported half that whenever an
  image or a long prompt preceded the answer.

`GenerationEvent.speed` is a general event, so the rules layer only has to copy it onto
`AssistantMessage.liveSpeed`; the live value is cleared when `stats` arrives so a finished message
shows one number.

## Model page

Many models, few rows. The layout follows what community runners do (LM Studio's capability
chips over one list, LLMxRay's capability column and filters):

- **One entry per model, never per quantization.** Q4_K_M is what ships; the picker is not a
  place to choose a format. `Qwen3-0.6B-GGUF` only publishes Q8_0, so that one stays Q8_0.
- **Filter chips with counts** — 全部 / 视觉 / 文本. Only capabilities this build can run; no
  embedding or tool-use chip, because there is no support behind it.
- **Sections by capability** — 视觉模型, then 文本模型, each with one line saying what it means.
- **One compact row per model** — an eye or text glyph, the name, the trailing state
  (下载 / 换用 / 使用中 / progress), and a second line with size and capabilities. Removing a model
  is in the row's context menu, so the row never carries two buttons.
- **Nothing else on the page.** How the model generates (运行方式, 高清细节, 电量与发热) is
  设置 → 生成与性能. It applies to every model, so it was only making the list long.

## Language

Two separate settings, because wanting English answers and a Chinese interface is a normal pair.

- **界面语言** — 设置 → 通用. 跟随系统 (default), 简体中文, 繁體中文（台灣／香港）, English. Switching
  writes `AppleLanguages` into the app's own defaults, which iOS reads when the process starts, so
  the new language shows on the **next launch**; the page says so. `跟随系统` removes the key rather
  than writing an empty array. `LComniApp` re-applies the stored value at every launch so the
  preference and the OS copy cannot drift apart after a reinstall.
- **回答语言 / 回答长度** — 设置 → 回答与人设. These two used to be saved and never used. They now
  reach the model as one line of system prompt (`AppModel.replyGuidance`), so `跟随界面语言` really
  follows whatever the interface is in. The instruction is written in Chinese regardless: the model
  follows a Chinese instruction in any language, and that leaves one wording to maintain.

## The vision tower on the Neural Engine

The vision encoder can run through CoreML on the Neural Engine instead of on the GPU.
It is optional at every level — no model file, a model for a different projector, or a
CoreML failure all fall back to the ggml graph, which is always correct.

`scripts/build-vision-coreml.sh` builds `LComni/VisionCoreML/MiniCPMV47Vision.mlmodelc`
from the HF weights. The folder is gitignored: it is about 1 GB and derived.

**What is inside the model.** The whole visual tower — patch embedding, the 27 SigLIP
layers, the window-attention merger and the final projection — so one CoreML call
replaces the entire ggml vision graph.

```
in   pixels [1, 3, 14, 14*1024]   the patch strip, scaled to [-1, 1]
out  output [1, 64, 2048]         image embeddings, ready for the LLM
```

Only the pixel input crosses the boundary. Position ids, window indices and the 4→1
merging are all inside the model, which is why the caller needs to know nothing about
the architecture — and why a new backbone means a new model file, not a new code path.

**Where the split is.** `clip_coreml/clip_coreml.mm` packs pixels into the strip and
calls CoreML; `clip.cpp` hooks it at the top of `clip_image_batch_encode`, exactly where
the QNN/Hexagon path hooks in. Both accelerators share that shape: return non-zero and
the ggml graph runs instead.

**Fixed grid.** `patch_h * patch_w` is baked into the model, so a picture with fewer
patches is zero-padded and a larger one truncated. That is the price of a fixed input
shape, and it is the same trade the earlier LCO CoreML models made.

**Float16, and how to tell whether the Neural Engine is really being used.** fp32 never
reaches it: CoreML leaves a float32 graph on the CPU rather than convert it, so
`CPU_AND_NE` and `CPU_ONLY` time identically (121 ms vs 122 ms). Any fp32 export is a CPU
encoder, whatever it is called. With fp16 the same graph runs in 105 ms — faster than
the CPU, which is the evidence that it is on the accelerator.

That comparison is the only reliable check on macOS. `MLComputePlan` is not: it reports
"unknown" for about 60% of a program's ops and CPU for most of the rest, including for
graphs that demonstrably run on the Neural Engine.

**On a device.** An iPhone 18 Pro Max encodes the full tower in 54 ms/frame on the
Neural Engine, against 124 ms for the ggml graph on its GPU, at roughly the same power
draw (34 vs 36.5 %/hr including the display) — so about 2.4x less energy per image, and
the GPU stays free for the LLM. For a single image the energy is tiny either way (about
0.34 J, a third of one decoded token); the difference only matters when frames are
encoded back to back.

**Accuracy.** The Neural Engine path is the less accurate one, 3.7% relative L2 error
against 0.28% on the GPU, while quantising the input to 8 bits — which the phone does
anyway — moves the embedding by only 0.65%. The cause is specific: CoreML fuses each
projection with the activation after it into one kernel that accumulates in fp16. The
projection alone and the activation alone are both as accurate as the GPU; the pair is
26x worse, and stays that way if the activation is rewritten, the projection is chunked
or written as a 1x1 convolution, or a barrier is inserted between them.

`mtmd_context_params.coreml_compute_units` picks the path (`clip_coreml_units` in
`clip_coreml.h`). In the app it is a launch argument:

| Argument | Units | Meaning |
|---|---|---|
| `-vision-ne` (default) | Neural Engine + CPU | least GPU contention, least accurate |
| `-vision-gpu` | GPU + CPU | most accurate; currently crashes on device, see below |
| `-vision-auto` | all | CoreML places each op (it picks the Neural Engine here) |

**Known issue.** `-vision-gpu` returns a SIGSEGV on the second prediction on a device.
The first succeeds (237 ms), so the model and shape are fine; the likely cause is the
bridge's zero-copy `MLMultiArray`, whose buffer a GPU-executed model does not read
synchronously. To price the GPU path meanwhile, run the ggml graph with `-no-coreml`.

**Why the reference implementation cannot be exported directly.** It reorders tokens
into window-major order with `index_select`, using indices computed from the patch grid
at run time; coremltools needs compile-time indices and fails lowering the dependent
integer arithmetic.

The window attention is the other half of it. `vit_merger` is 2x2 window attention,
which the reference runs as one short sequence per window. Run that way it is 256
batches of 16 heads of 4x4 matrices, and CoreML cannot schedule it: on a 7-layer slice
it cost 642 ms against 80 ms for the same maths expressed as one masked full-length
sequence, with identical CPU time. Expressed as a block-diagonal mask the two are
bit-identical on the real weights, and the whole tower drops from 995 ms to 105 ms.
`export_v47_ane.py` in the CoreML workspace does both and verifies against
`transformers` before saving.

**Verify it is actually in use.** The first vision encode logs

```
clip_init: CoreML vision encoder: 1024 patches -> 64 tokens
```

and every encode after that goes through CoreML. Without a model the line is absent and
the ggml graph runs.

## Reading images

**高清细节** (设置 → 生成与性能) is the only thing that controls image resolution, and it is a slice
cap, not an upscale:

| Setting | Slice cap | Sent to the encoder | Effect |
|---|---|---|---|
| 开 (default) | 9 | up to a 3×3 grid of tiles **plus** the whole image as an overview | small text and fine detail survive; slower, more memory |
| 关 | 1 | the overview only | fastest, least memory; small text is lost |

The cap comes from the GGUF (`clip.vision.max_slice_nums`, 9 for MiniCPM-V 4.7) and is applied with
`mtmd_set_image_max_slice_nums` before `mtmd_tokenize`, which is where the grid is chosen. Nine is a
**ceiling, not a fixed count**: a square image gets 3×3, a tall one gets 1×9 or 3×3 by aspect, and a
small one gets cut up less. `LlamaEngine` logs `image slice cap=N` with the request.

**The cap is 1 on an iPhone regardless of the toggle.** Slicing is one ViT forward per tile
(~140 ms each on the 18 Pro Max), which does not fit a 1-second duplex unit, and the tower's 1 GiB
competes with the expert window. Only the Mac build honours the toggle and reaches 9.
`-vision-slices <n>` overrides the cap on any platform, so the cost of slicing stays measurable on a
device.

The toggle was inert until this pass — it only travelled as far as `GenerateRequest.highDetail`.
On the Mac its default is now on, matching what the engine always did, so turning it *off* is the saving.
On an iPhone the toggle no longer changes anything: the cap is 1 either way.

## App icon

`LComni/Assets.xcassets/AppIcon.appiconset/AppIcon-1024.png` is the brand mark on the light
theme's paper grey: ink for you on the upper track, celadon for the model below. It is a
placeholder, drawn by `scripts/make-icons.py`; change the coordinates there and keep them in
sync with `BrandMark.swift`.

## Not tracked

`build/`, `thirdparty/`, `DerivedData/`, `.build/` and `.swiftpm/` are ignored. Compiled
artefacts are produced locally; never commit them.
