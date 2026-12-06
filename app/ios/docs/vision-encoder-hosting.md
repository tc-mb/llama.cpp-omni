# Vision encoder: what is hosted, where, and how it is verified

The compiled CoreML vision encoder is 1.0 GB, so it is not in this repository and does not
belong in the app bundle — that would add a gigabyte to every install and to every rebuild
during development. It is published to the model hub and downloaded on demand, the way the
earlier MiniCPM-V apps did it.

## Layout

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
| ModelScope | `zerg13/LComni`, folder `vision-ane/` |
| format | AppleArchive (`.aar`), LZFSE |
| 1B | 843,597,157 bytes, md5 `e0c5a3172cde000e7e42c0969afb4fea` |
| 35B | 852,108,086 bytes, md5 `6c20c1555a5d582572ce6325b3a43ccf` |

URL form, the same `api/v1` spelling the GGUF downloads use (see `DownloadHost.url` — the
friendlier `resolve/master` path 404s for files inside a subdirectory):

```
https://modelscope.cn/api/v1/models/zerg13/LComni/repo?Revision=master&FilePath=vision-ane%2F<name>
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

## Left to do

- Device-side extraction (`AppleArchive` framework, or `compression_decode_buffer` for the
  LZFSE stream alone).
- Move the bundled copy out of the app: `LComni/VisionCoreML/` should stop being shipped, and
  `LlamaEngine.coremlModelURL()` should look in the model's own directory first, the bundle
  second, so a downloaded encoder and a bundled one both work during the transition.
- Pick the artefact by the loaded model's width, and fall back to the ggml graph when the
  matching one is not present. The engine already checks the width before calling CoreML and
  falls back, so a missing or mismatched encoder degrades instead of crashing.
- Publish the same two files to the Hub mirror for readers outside mainland China.
