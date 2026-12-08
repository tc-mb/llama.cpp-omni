# Vision encoder: what is hosted, where, and how it is verified

The compiled CoreML vision encoder is 1.0 GB, so it is not in this repository and does not
belong in the app bundle — that would add a gigabyte to every install and to every rebuild
during development. It is published to the model hub and downloaded on demand, the way the
earlier MiniCPM-V apps did it.

## Layout

The encoder lives **beside the model it feeds**, not in a folder of its own: the two are
useless apart, and a reader looking at `LCO-MiniCPM-V-4.7-35B-A3B-gguf/` should find
everything that model needs in one place. Same file name in every model folder, so the app
can derive the URL from the model it just downloaded:

```
LCO-MiniCPM-V-4.7-1B-gguf/
    LCO-MiniCPM-V-4_7-1B-Q4_K_M.gguf
    mmproj-model-f16.gguf
    coreml_minicpmv47_vit_f16.aar       843,597,157   output width 1024
LCO-MiniCPM-V-4.7-35B-A3B-gguf/
    LCO-MiniCPM-V-4_7-35B-A3B-mix_q3gud_im.gguf
    mmproj-model-f16.gguf
    coreml_minicpmv47_vit_f16.aar       852,108,086   output width 2048
```

One encoder per **text model width**. The vision tower is identical between the 1B and 35B
`mmproj` files (both 27 layers, dim 1152, ffn 4304); the only tensor that differs is the
final merger's down-projection, 1024 against 2048. That width is the encoder's output width
and has to match the projector it feeds, so the two are separate artefacts:

| artefact | output width | for |
|---|---|---|
| `coreml_minicpmv47_vit_1b_f16.aar` | 1024 | MiniCPM-V 4.7 1B |
| `coreml_minicpmv47_vit_35b_f16.aar` | 2048 | MiniCPM-V 4.7 35B-A3B |

## Host

| | |
|---|---|
| ModelScope | `zerg13/LComni`, inside each model's own folder |
| format | AppleArchive (`.aar`), LZFSE |
| 1B | 843,597,157 bytes, md5 `e0c5a3172cde000e7e42c0969afb4fea` |
| 35B | 852,108,086 bytes, md5 `6c20c1555a5d582572ce6325b3a43ccf` |

URL form, the same `api/v1` spelling the GGUF downloads use (see `DownloadHost.url` — the
friendlier `resolve/master` path 404s for files inside a subdirectory):

```
https://modelscope.cn/api/v1/models/zerg13/LComni/repo?Revision=master&FilePath=<model-folder>%2Fcoreml_minicpmv47_vit_f16.aar
```

Range requests work (verified 206 on a 1 KB range), so the downloader's resume path applies
unchanged.

## Why AppleArchive and not zip

`.mlmodelc` is one large `weights/weight.bin` plus three files of a few hundred KB, so the
only thing worth compressing is that one binary, and it is fp16 weights — about 22%
redundant either way:

| | size |
|---|---|
| uncompressed | 1000 MB |
| AppleArchive / LZFSE | 805 MB |
| zip | 798 MB |

The sizes are within 1% of each other. AppleArchive wins on dependencies: it is part of the
system (`libcompression` / the `AppleArchive` framework), where zip would mean adding
SSZipArchive to the app. The earlier app shipped SSZipArchive, so that is the proven
alternative if the Swift-side extraction turns out to be trouble — see "left to do".

## How these were produced

```bash
# one per text model width; the second argument only changes the output name
python3 export_v47_ane.py \
    --mmproj ~/model/MiniCPM/MiniCPM-V-4.7-1B-gguf/mmproj-model-f16.gguf \
    --out /tmp/vit-1b.mlpackage --pos-mode input --verify

xcrun coremlcompiler compile /tmp/vit-1b.mlpackage /tmp/
aa archive -d /tmp/vit-1b.mlmodelc -o coreml_minicpmv47_vit_1b_f16.aar
```

The exporter reads the tower straight out of the `mmproj` GGUF rather than a HuggingFace
checkout: it is the same file the phone ships, so the encoder cannot be built from weights
the runtime would not use, and the text-model width is read from `mm.down.weight` instead of
being assumed.

Note `aa archive -d <dir>` stores the *contents* of the directory, not the directory itself.
Extracting into an empty folder therefore reproduces the `.mlmodelc` tree directly, and the
app has to put it back under a directory named `<something>.mlmodelc` before `MLModel` will
load it.

## Verification

Done end to end, not just on the local file:

1. `aa archive` then `aa extract` into an empty directory, `diff -r` against the original —
   identical, `weight.bin` md5 `3b912210f21940299da5247b07724437` both sides.
2. Uploaded to ModelScope, then downloaded back through the public URL, md5 matched the local
   archive exactly.
3. Extracted the downloaded copy and `diff -r` against the original — identical again.

So the bytes survive the round trip through the hub unchanged.

4. **Device-side decode**, through the `AppleArchive` framework rather than `aa`: 8 entries in
   0.7 s, `diff -r` against the original identical. This was the only step that could have
   failed silently between macOS and iOS, so it is worth having run.

**Device timings, 853x640 and 480x640**, one tile (the burn test times a single chunk):

```
overview + slices all on the encoder, no "encode failed" line
landscape  54.2 / 54.4 / 54.4 / 54.2 / 54.3 ms   mean 56.6 (first round 65.8 is warm-up)
portrait   54.8 / 54.7 / 54.1 / 54.5 ms           mean 59.2 (77.9 warm-up)
```

That is the same 54 ms the encoder ran at before positions were supplied, so keeping the real
patch grid costs nothing on the phone — while on the Mac the same change moved the in-model
gather to 177 ms, which is why it was worth doing on the host.

## End-to-end correctness

Timings and checksums do not prove the picture is being read correctly, so the same question
was put to both paths on the device, with a picture whose answer is unambiguous: three red
circles on white, "how many red circles? answer with one number".

| run | answer | notes |
|---|---|---|
| CoreML on the Neural Engine | **3** | `embed=1024 pos=1152 f16`, no fallback line |
| ggml graph (`-no-coreml`) | **3** | no `[ane] loaded` line, so CoreML really was off |
| CoreML, high detail (multi-slice) | **3** | see below |

The high-detail run is the one that matters most, because it is the case the previous design
could not handle at all:

```
slice 392x560  ->  grid 28x40 = 1120 patches   (over the 1024-slot strip: must crop)
cropped to 32x32                                  keeps 28x32 = 896 patches
positions computed from grid 28x40                not from a square 32x32
3 slices encoded in 57-71 ms each, 0 "encode failed"
```

A 28x40 grid is exactly what a square-only encoder rejects, and answering "3" from it means
the crop and the position gather are both right: cropped tokens are dropped by count, and the
retained ones carry the positions of the grid they were cut from rather than a square grid's.

## It is not in the app bundle

The encoder used to be copied into `LComni/VisionCoreML/`, which made the app 1.0 GB
(2.0 GB when it was still float32) for a 6.6 MB engine. That folder is inside the target's
synced group, so everything under it ships; the artefact now lives at `app/ios/VisionCoreML/`,
outside the group, and the app is **13 MB**.

`LlamaEngine.coremlModelURL(beside:)` therefore looks for the encoder **beside the model**
first, then in the bundle. That is the right place for it in any case: it is derived from that
model's own projector and the 1B and 35B need different output widths, so one bundled copy
could only ever serve one of them.

Verified on the iPad with the encoder moved out of the bundle and placed in the model folder:

```
vision CoreML model: coreml_minicpmv47_vit_f16.mlmodelc, compute units 0
[ane] loaded .../Models/minicpm-v-4.7-35b-a3b/coreml_minicpmv47_vit_f16.mlmodelc/: ... embed=2048 pos=1152 f16
encoder covers the vision tower; 1035.6 MB of ggml vision weights not loaded, 84.0 MB allocated
vision encode  105.6 / 105.7 / 105.8 ms
```

## The tower is not loaded twice

The ggml copies of the tower and the encoder are the same weights. Loading both would spend a
gigabyte for nothing, which is most of the budget on the phones this runs on, so when the
encoder covers the tower its ggml copies are skipped at load time.

`clip_init` therefore loads the encoder **before** the tensors: the encoder's output width is
compared against `clip.vision.projection_dim` from the metadata — known before any tensor is
read, which is what makes skipping safe — and if they match, the tower is not read.

Two things are deliberately kept, because the host half of the encoder path needs them:

- `v.position_embd` (22.6 MB): the position table, gathered per tile;
- everything under `mm.` : the merger, which shape queries such as `clip_n_mmproj_embd` read.

Measured on the Mac, loading the 1B model:

```
encoder covers the vision tower; 1035.5 MB of ggml vision weights not loaded, 74.5 MB allocated
```

`ggml_vision_absent` records the decision, and the encode path refuses to fall back to ggml
when it is set — the tensors a fallback would read are null, so falling back would be a crash
rather than a slow path. A mismatched encoder (the 1B one against the 35B projector) is
detected by width and simply not used, leaving the ggml path intact.

## Measured on both devices

Full tower, one tile, sustained. The `ggml` column is the same image with `-no-coreml`.

| device | model | Neural Engine | ggml / GPU | speed-up |
|---|---|---|---|---|
| iPhone 18 Pro Max | 4.7 1B (width 1024) | 54 ms | 124 ms | 2.3x |
| iPad Pro M4 | 4.7 35B-A3B (width 2048) | 105 ms | 213 ms | 2.0x |

And the memory side, which matters more for the 35B: with the encoder in place the ggml
tower is never loaded, so the vision weights go from about 1.1 GB to 84 MB — which on a
phone is memory the expert window and the KV cache get to keep.

```
[ane] loaded ... embed=2048 pos=1152 f16
les.moe.layout = expert_major_packed
encoder covers the vision tower; 1035.6 MB of ggml vision weights not loaded, 84.0 MB allocated
```

The 35B needs the LES packing in its GGUF (`les.moe.layout`) to stream at all; a
non-LES copy of the same weights has to be mapped whole and does not fit, which is a
property of the file, not of this encoder.

## Heat

Two 4-minute sustained runs on the iPad, same model, same image, `Power Profiler`
attached; the encoder path against `-no-coreml`.

**Both stayed at `Nominal` thermal state for the whole run**, so the tablet has enough
headroom that this load does not throttle either way, and the coarse four-level thermal
state cannot quantify a difference. The trace's power channels were also empty because the
iPad was on USB and therefore not discharging — battery `%/hr` reads zero while charging,
and `ProcessSubsystemPowerImpact` came back all zeros for the same reason.

What the runs do establish is the time each path spends producing heat:

| path | per tile | tiles in a 4-minute run |
|---|---|---|
| Neural Engine | 105 ms | about 2200 |
| ggml / GPU | 213 ms | about 1100 |

So the same number of images costs the GPU roughly twice the wall time, and at comparable
power draw — the iPhone measurement was 34 against 36.5 %/hr — about twice the energy.
To measure the iPad's own numbers rather than infer them, the device has to be off the
charger, which needs a wireless `devicectl` pairing; not done here.

## The three ways to run the tower

| option | one tile, iPad M4 | accuracy | GPU |
|---|---|---|---|
| `-vision-ne` (default) | 105 ms | 3.7% relative L2 | free |
| `-vision-gpu` | 159 ms | 0.28% | shared with the LLM |
| `-no-coreml` (ggml) | 213 ms | reference | shared |

The GPU option is not the fast one — the accelerator is — but it is both more accurate and
faster than the ggml fallback, so it is the right choice when a frame is encoded once and
the accuracy matters. It compiles the same model with `MLComputeUnitsCPUAndGPU`; nothing
else differs.

It previously crashed on the second prediction on a device. That was two bugs elsewhere,
both fixed since (the position input was sized by the embedding width rather than the
tower's, and the tiling was changed before the encoder had been accepted). Re-tested on
iPad and Mac: five rounds each, and the same picture gives the same answer on all three
paths.

## Left to do

- Device-side extraction (`AppleArchive` framework, or `compression_decode_buffer` for the
  LZFSE stream alone).
- Move the bundled copy out of the app: `LComni/VisionCoreML/` should stop being shipped, and
  `LlamaEngine.coremlModelURL()` should look in the model's own directory first, the bundle
  second, so a downloaded encoder and a bundled one both work during the transition. Until
  this is done the bundle can hold only one encoder, so the 35B model has no accelerator.
- Pick the artefact by the loaded model's width, and fall back to the ggml graph when the
  matching one is not present. The engine already checks the width before calling CoreML and
  falls back, so a missing or mismatched encoder degrades instead of crashing.
- Publish the same two files to the Hub mirror for readers outside mainland China.
