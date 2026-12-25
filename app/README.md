# app/

On-device clients for `llama.cpp-omni`. One folder per platform; each is self-contained and
builds against this repository's engine, so engine work and client work land together.

| Path | Contents |
|---|---|
| `ios/` | Apple client: SwiftUI, iOS 27, `llama` + `mtmd` through `llama.xcframework` |
| [`macos/`](macos/README.md) | LComni: SwiftUI, native arm64 macOS 26, MiniCPM-o-5_5 full-duplex voice/vision/text and in-process MiniCPM specialists via a static `llama.xcframework` |

`app/` at the repository root also holds the upstream unified CLI (`llama.cpp` +
`CMakeLists.txt`, target `llama-app`). That is unrelated to these clients and is left alone.

Planned: `android/`, `harmonyos/`.
