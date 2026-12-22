import AVFoundation
import CoreMedia
import Foundation
import SidelampDuplexCore
import Speech

/// I1: uses local assets that are already installed, never requests installation or online recognition.
@MainActor
public final class OfflineSpeechTranscriber {
    public enum TranscriptionError: LocalizedError, Equatable, Sendable {
        case localeUnsupported
        case offlineAssetNotInstalled(localeIdentifier: String)
        case incompatibleAudioFormat

        public var errorDescription: String? {
            switch self {
            case .localeUnsupported: MediaL10n.string("本机不支持此语言的离线语音转写。")
            case .offlineAssetNotInstalled(let locale):
                MediaL10n.string("本机的 \(locale) 离线语音资源尚未就绪。请先在 macOS 中安装相应语言的语音资源；Sidelamp 不会联网转写。")
            case .incompatibleAudioFormat: MediaL10n.string("无法将录音转换为离线转写所需的音频格式。")
            }
        }
    }

    private let recordingsDirectory: URL
    private let workspace: ConversationPersistenceStore

    public init(recordingsDirectory: URL, conversationsDirectory: URL? = nil) {
        self.recordingsDirectory = recordingsDirectory
        workspace = ConversationPersistenceStore(directory: conversationsDirectory)
    }

    public func transcribe(_ recording: DualTrackRecordingRef, preferredLocale: Locale = Locale(identifier: "zh-Hans-CN")) async throws -> [UserTranscriptSegment] {
        let directory = try DualTrackAudioPlayer.resolveTrackDirectory(for: recording, recordingsDirectory: recordingsDirectory,
                                                                      workspace: workspace)
        return try await Self.analyze(directory: directory, filename: recording.userTrackFilename, preferredLocale: preferredLocale)
    }

    @concurrent
    private static func analyze(directory: URL, filename: String, preferredLocale: Locale) async throws -> [UserTranscriptSegment] {
        // Do not silently send Chinese speech to an English recognizer on an English Mac.
        guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: preferredLocale) else {
            throw TranscriptionError.localeUnsupported
        }
        let module = SpeechTranscriber(locale: locale, preset: .timeIndexedTranscriptionWithAlternatives)
        try checkAssetStatus(await AssetInventory.status(forModules: [module]), localeIdentifier: locale.identifier)
        try Task.checkCancellation()

        let source = try PCM16Track(directory: LocalMediaDirectory(directory), filename: filename, rate: 16_000)
        guard source.remaining > 0 else { return [] }
        guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [module], considering: source.format) else {
            throw TranscriptionError.incompatibleAudioFormat
        }
        let reader = try SpeechPCMInput(source: source, outputFormat: format)
        // Pull one buffer at a time instead of enqueuing a whole recording. The throwing
        // stream preserves PCM/format errors rather than reporting a truncated transcript.
        let input = AsyncThrowingStream<AnalyzerInput, any Error>(unfolding: { try await reader.next() })
        let analyzer = SpeechAnalyzer(modules: [module])

        return try await withTaskCancellationHandler {
            try await withThrowingTaskGroup(of: [UserTranscriptSegment]?.self) { group in
                group.addTask { try await collect(module) }
                group.addTask {
                    let last = try await analyzer.analyzeSequence(input)
                    try Task.checkCancellation()
                    if let last {
                        try await analyzer.finalizeAndFinish(through: last)
                    } else {
                        await analyzer.cancelAndFinishNow()
                    }
                    return nil
                }
                do {
                    var segments: [UserTranscriptSegment] = []
                    for try await result in group { if let result { segments = result } }
                    try Task.checkCancellation()
                    return segments
                } catch {
                    group.cancelAll()
                    await analyzer.cancelAndFinishNow()
                    throw error
                }
            }
        } onCancel: {
            Task { await analyzer.cancelAndFinishNow() }
        }
    }

    nonisolated static func checkAssetStatus(_ status: AssetInventory.Status, localeIdentifier: String) throws {
        switch status {
        case .installed: return
        case .supported, .downloading: throw TranscriptionError.offlineAssetNotInstalled(localeIdentifier: localeIdentifier)
        case .unsupported: throw TranscriptionError.localeUnsupported
        @unknown default: throw TranscriptionError.offlineAssetNotInstalled(localeIdentifier: localeIdentifier)
        }
    }

    private nonisolated static func collect(_ module: SpeechTranscriber) async throws -> [UserTranscriptSegment] {
        var segments: [UserTranscriptSegment] = []
        for try await result in module.results where result.isFinal {
            let start = result.range.start.seconds
            let end = result.range.end.seconds
            let text = String(result.text.characters).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty, start.isFinite, end.isFinite, start >= 0, end >= start else { continue }
            segments.append(UserTranscriptSegment(startSeconds: start, endSeconds: end, text: text))
        }
        return segments.sorted { $0.startSeconds < $1.startSeconds }
    }
}

actor SpeechPCMInput {
    private let source: PCM16Track
    private let converter: AVAudioConverter?
    private let outputFormat: AVAudioFormat
    private var finished = false
    private static let chunkFrames = 4096

    init(source: sending PCM16Track, outputFormat: AVAudioFormat) throws {
        self.source = source
        self.outputFormat = outputFormat
        if source.format == outputFormat { converter = nil }
        else if let conversion = AVAudioConverter(from: source.format, to: outputFormat) { converter = conversion }
        else { throw OfflineSpeechTranscriber.TranscriptionError.incompatibleAudioFormat }
    }

    func next() throws -> AnalyzerInput? {
        try Task.checkCancellation()
        guard !finished else { return nil }
        guard let converter else {
            return try source.readBuffer(maxFrames: Self.chunkFrames).map { AnalyzerInput(buffer: $0) }
        }
        guard let converted = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: AVAudioFrameCount(Self.chunkFrames)) else {
            throw OfflineSpeechTranscriber.TranscriptionError.incompatibleAudioFormat
        }

        var readError: (any Error)?
        var conversionError: NSError?
        let status = converter.convert(to: converted, error: &conversionError) { packets, inputStatus in
            do {
                if packets > 0, let buffer = try self.source.readBuffer(maxFrames: min(Int(packets), Self.chunkFrames)) {
                    inputStatus.pointee = .haveData
                    return buffer
                }
            } catch { readError = error }
            inputStatus.pointee = .endOfStream
            return nil
        }
        if let readError { throw readError }
        switch status {
        case .haveData, .endOfStream, .inputRanDry:
            finished = status == .endOfStream
            if converted.frameLength > 0 { return AnalyzerInput(buffer: converted) }
            if finished { return nil }
            throw OfflineSpeechTranscriber.TranscriptionError.incompatibleAudioFormat
        case .error: throw conversionError ?? OfflineSpeechTranscriber.TranscriptionError.incompatibleAudioFormat
        @unknown default: throw OfflineSpeechTranscriber.TranscriptionError.incompatibleAudioFormat
        }
    }
}
