import Foundation
import LComniCore

/// A model the app can fetch from the Hub. `id` is also the folder name under `Models/`.
nonisolated struct RemoteModel: Hashable, Sendable {
    struct File: Hashable, Sendable {
        var name: String
        var bytes: Int64
        /// LFS object id from the Hub. Checked after the download, so a truncated or swapped body is rejected.
        var sha256: String
    }

    var id: String
    var name: String
    var shortName: String
    var modelID: String
    var repo: String
    var modelFile: File
    var mmprojFile: File?
    var kind: ModelKind
    var capabilities: [Capability]
    var specLabel: String
    var specTag: String
    var loadSeconds: Int
    var isRecommended: Bool
    /// Set when the routed experts are packed for on-demand reading, which needs an engine that
    /// reads this exact packing. The Hub file below uses `les.moe.layout`, the packing this tree's
    /// loader implements; see `ExpertLayout`.
    var expertLayout: ExpertLayout?
    /// Memory the model needs resident, when that is not `sizeGB`: streaming keeps only the
    /// non-expert weights warm, so a 15 GB file can run in a few GB.
    var residentGB: Double?

    var bytes: Int64 { modelFile.bytes + (mmprojFile?.bytes ?? 0) }
    var sizeGB: Double { Double(bytes) / 1_000_000_000 }
    /// Resident weights plus the runtime the graph needs, rounded up because a too-small estimate
    /// crashes on load. For a streamed model the file size is irrelevant: only the resident part and
    /// the decode window are held.
    var memoryGB: Double { (residentGB ?? sizeGB) * 1.35 + 0.9 }
    /// In download order: the text model first, so a partially fetched pair is still a usable text model.
    var files: [File] { [modelFile] + (mmprojFile.map { [$0] } ?? []) }

    var option: ModelOption {
        ModelOption(
            id: id,
            modelID: modelID,
            name: name,
            shortName: shortName,
            kind: kind,
            capabilities: capabilities,
            specLabel: specLabel,
            specTag: specTag,
            sizeGB: sizeGB,
            memoryGB: memoryGB,
            isRecommended: isRecommended,
            loadSeconds: loadSeconds,
            expertLayout: expertLayout
        )
    }
}

/// The built-in catalog. Sizes are the real byte counts on the Hub, so the download estimate matches.
nonisolated enum ModelCatalog {
    /// Tried in order, official host first.
    ///
    /// The mirror used to lead, because in mainland China it is the difference between a download
    /// and a timeout. But it is a third party: whoever runs it sees the reader's address and which
    /// model they are fetching, for an app whose whole claim is that content stays on the device.
    /// So the official host is asked first and the mirror is only the fallback — a slow first byte
    /// for some readers in exchange for never making the proxy the default path. `-download-base`
    /// replaces the list entirely while debugging.
    nonisolated(unsafe) static var endpoints = ["https://huggingface.co", "https://hf-mirror.com"]

    /// One entry per model. The users do not pick a quantization: Q4_K_M is the default for
    /// everything that ships, because it is the size/quality point that fits a phone. Adding a
    /// second quant for the same model would turn the picker into a spreadsheet.
    static var all: [RemoteModel] { [streamingMoE, streamingTextMoE] + smaller }

    /// The models small enough to run whole. Listed after the MoE one because the MoE one is only
    /// offered when the engine can stream it.
    static let smaller: [RemoteModel] = [
        RemoteModel(
            id: "minicpm-v-4.7-1b",
            name: "MiniCPM-V 4.7 1B",
            shortName: "V 4.7 1B",
            modelID: "minicpm-v-4.7-1b",
            repo: "openbmb/MiniCPM-V-4.7-1B-gguf",
            modelFile: .init(
                name: "MiniCPM-V-4_7-1B-Q4_K_M.gguf",
                bytes: 672_003_680,
                sha256: "f18f594747e5317ab490cff9c06339c9cfb89acbe2f02ebc48a4e167bc23576d"
            ),
            mmprojFile: .init(
                name: "mmproj-model-f16.gguf",
                bytes: 1_110_117_984,
                sha256: "fb9cc047a3cdad5317fd8433a4aeda2d22f00f02ca4bd93b34ad84165b25a900"
            ),
            kind: .vision,
            capabilities: [.image, .video],
            specLabel: "轻量",
            specTag: "Q4_K_M",
            loadSeconds: 6,
            isRecommended: true
        ),
        RemoteModel(
            id: "qwen3-0.6b",
            name: "Qwen3 0.6B",
            shortName: "Qwen3 0.6B",
            modelID: "qwen3-0.6b",
            repo: "Qwen/Qwen3-0.6B-GGUF",
            // This repo only publishes Q8_0, so this one is what it is.
            modelFile: .init(
                name: "Qwen3-0.6B-Q8_0.gguf",
                bytes: 639_446_688,
                sha256: "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
            ),
            mmprojFile: nil,
            kind: .text,
            capabilities: [],
            specLabel: "轻量",
            specTag: "Q8_0",
            loadSeconds: 3,
            isRecommended: false
        ),
        // MiniCPM5-15B-A2.5B: text-only thinking MoE, 15B total / 2.5B active, 160 routed experts
        // (top-16). Routed experts stream from disk like the V4.7 entry below, which is what lets a
        // 6.8 GB file run in about 4 GB of app memory.
        //
        // Served from openbmb's release repo, the same file the iOS demo downloads. The LComni
        // repo of the same weights is an older repack whose header (not its tensors) differs.
        RemoteModel(
            id: "minicpm5-15b-a2.5b",
            name: "MiniCPM5-15B-A2.5B",
            shortName: "MiniCPM5 15B",
            modelID: "minicpm5-15b-a2.5b",
            repo: "openbmb/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF",
            modelFile: .init(
                name: "MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf",
                bytes: 6_819_610_624,
                sha256: "c47bec6e93292727e45392cf140285f704affbf3666f381b196bd93bcf6d2255"
            ),
            mmprojFile: nil,
            kind: .text,
            capabilities: [],
            specLabel: "MoE",
            specTag: "Q3_K · 2.5B 激活",
            loadSeconds: 15,
            isRecommended: false,
            expertLayout: .layout,
            // Non-expert weights (~0.95 GiB) plus the per-layer decode window; measured at
            // about 4.2 GiB of Metal memory with the default window.
            residentGB: 2.7
        ),
    ]

    /// The MoE model whose experts stream from disk, so a 35B runs where a 35B could not be loaded
    /// whole. Every byte below is the real one on the Hub.
    ///
    /// `residentGB` is the non-expert part (~1.55 GiB) plus the 1.12 GB projector; the 12.9 GB of
    /// packed experts is read per token and never held, which is the whole point of this file.
    ///
    /// Note this is a *different* file from `MiniCPM-V-4.7-35B-A3B-gguf`'s Q3_K: same weights, but
    /// the experts are stored expert-major (`gate|up|down` contiguous per expert) so one `preadv` can
    /// fetch one expert. A stock GGUF is family-major and has to be loaded whole.
    static let streamingMoE = RemoteModel(
        id: "minicpm-v-4.7-35b-a3b",
        name: "MiniCPM-V 4.7 35B-A3B",
        shortName: "V 4.7 35B-A3B",
        modelID: "minicpm-v-4.7-35b-a3b",
        repo: "LComni/LCO-MiniCPM-V-4.7-35B-A3B-gguf",
        modelFile: .init(
            name: "LCO-MiniCPM-V-4_7-35B-A3B-mix_q3gud_im.gguf",
            bytes: 15_504_371_712,
            // The 2026-11-28 repack. Its only difference from the earlier upload is the header:
            // `quantize.imatrix.file` / `.dataset` (the quantizer's own absolute paths) are gone.
            // All 653 tensors are byte-identical, so the size did not change.
            sha256: "9ad86afa0e2191127ae527548c125b01960b1f10ef10b4de14352da3872a58ba"
        ),
        mmprojFile: .init(
            name: "mmproj-model-f16.gguf",
            bytes: 1_119_575_840,
            sha256: "bff3b688e14c300eca273092c37c50a0ddfcc2054e079af1a0480edeed5d20f1"
        ),
        kind: .vision,
        capabilities: [.image, .video],
        specLabel: "MoE",
        specTag: "Q3_K · 3B 激活",
        loadSeconds: 20,
        isRecommended: false,
        expertLayout: .layout,
        residentGB: 2.75
    )

    /// Qwen4 35B-A3B: text-only streaming MoE, 35B total / 3B active, 256 routed experts (top-8).
    ///
    /// A hybrid rather than a plain transformer: three of every four blocks are SSM (recurrent) and
    /// every fourth keeps full attention, with a sparse-attention indexer scoring pools of 2048 keys.
    /// The engine handles all of that; from this side it is another LES file with an expert packing.
    ///
    /// Two sizes make it look impossible and are not resident. The routed experts are 12.9 GB and go
    /// through the slot bank; the PLE table — a per-layer embedding gathered by token id — is 11.5 GB
    /// and is read by row out of the mapping.
    ///
    /// Q3_K, not Q4_K. Both quantise correctly, but at 1.35 MB per expert against 1.69 MB, Q3_K reads
    /// 48 misses' worth (62 MiB) per token instead of 71 (120 MiB), and the memory it saves lets
    /// `decodeWindowSlots` raise the window from 40 slots to 56 — which lifts the hit rate from 78%
    /// to 85%. Measured on a phone: 28 ms of pread per token instead of 59 ms.
    ///
    /// Measured `phys_footprint` through this engine during decode is **4.4 GB** including the
    /// window, which is what `residentGB` carries (the non-expert weights alone are 3.3 GB).
    ///
    /// It also means the file has to stay mapped: reading it instead would pull the PLE table in
    /// whole. `LlamaEngine.canReadWithoutMapping` refuses that retry for a file this much larger than
    /// the budget rather than trying it slowly.
    static let streamingTextMoE = RemoteModel(
        id: "qwen4-35b-a3b",
        name: "Qwen4 35B-A3B",
        shortName: "Qwen4 35B-A3B",
        modelID: "qwen4-35b-a3b",
        repo: "LComni/LCO-Qwen4-35B-A3B-Q3-gguf",
        modelFile: .init(
            name: "LCO-Qwen4-35B-A3B-Q3_K.gguf",
            bytes: 27_020_738_560,
            sha256: "48abb5227e3889aed876eb537c11b3d3ab0da8584af902df712a13d54de676a0"
        ),
        mmprojFile: nil,
        kind: .text,
        capabilities: [],
        specLabel: "MoE",
        specTag: "Q3_K · 3B 激活",
        loadSeconds: 15,
        isRecommended: false,
        expertLayout: .layout,
        residentGB: 3.3
    )

    static func find(_ id: String) -> RemoteModel? {
        all.first { $0.id == id }
    }

    /// Every URL that could serve one file, best first.
    static func urls(for model: RemoteModel, file: RemoteModel.File) -> [URL] {
        endpoints.compactMap { base in
            URL(string: "\(base)/\(model.repo)/resolve/main/\(file.name)")
        }
    }
}
