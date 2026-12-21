import AVFoundation
import Darwin
import Foundation
import SidelampDuplexCore
import Observation

/// Streams the recorder's two raw PCM tracks through a shared playback clock.
@MainActor
@Observable
public final class DualTrackAudioPlayer {
    private final class Track {
        let pcm: PCM16Track
        let node = AVAudioPlayerNode()
        var finished: Bool

        init(_ pcm: PCM16Track) {
            self.pcm = pcm
            finished = pcm.remaining == 0
        }
    }

    public private(set) var isPlaying = false
    public private(set) var playingRecordingID: UUID?
    public private(set) var elapsedSeconds: Double = 0
    public private(set) var durationSeconds: Double = 0
    public private(set) var lastError: (any Error)?

    public var currentProgress: RecordingPlaybackProgress? {
        guard let playingRecordingID else { return nil }
        return RecordingPlaybackProgress(recordingID: playingRecordingID, isPlaying: isPlaying,
                                         elapsedSeconds: elapsedSeconds, durationSeconds: durationSeconds)
    }

    @ObservationIgnored private let directory: URL
    @ObservationIgnored private let workspace: ConversationPersistenceStore
    @ObservationIgnored private var engine: AVAudioEngine?
    @ObservationIgnored private var tracks: [Track] = []
    @ObservationIgnored private var generation: UInt64 = 0
    @ObservationIgnored private var progressTask: Task<Void, Never>?
    @ObservationIgnored private var clock: (baseElapsed: Double, anchor: Date)?

    public init(recordingsDirectory: URL, conversationsDirectory: URL? = nil) {
        directory = recordingsDirectory
        workspace = ConversationPersistenceStore(directory: conversationsDirectory)
    }

    public func togglePlayPause(_ ref: DualTrackRecordingRef) throws {
        if playingRecordingID == ref.id, tracks.contains(where: { !$0.finished }) {
            if isPlaying { pause() } else { try play() }
        } else {
            try play(ref)
        }
    }

    public func play(_ ref: DualTrackRecordingRef) throws {
        try seek(to: 0, for: ref, startPlaying: true)
    }

    /// A seek invalidates callbacks and discards scheduled audio before starting the new position.
    /// A paused seek positions the descriptors without activating the hardware graph.
    public func seek(to seconds: Double, for ref: DualTrackRecordingRef, startPlaying: Bool? = nil) throws {
        let shouldPlay = startPlaying ?? isPlaying
        let source = try LocalMediaDirectory(resolveTrackDirectory(for: ref))
        var opened: [PCM16Track] = []
        if let user = try Self.openOptionalTrack(directory: source, filename: ref.userTrackFilename, rate: 16_000) {
            opened.append(user)
        }
        if let model = try Self.openOptionalTrack(directory: source, filename: ref.modelTrackFilename, rate: 24_000) {
            opened.append(model)
        }
        let systemFilename = DualTrackRecorder.systemTrackName(ref.id, inWorkspace: ref.conversationID != nil)
        if let system = try Self.openOptionalTrack(directory: source, filename: systemFilename, rate: 16_000) {
            opened.append(system)
        }
        guard !opened.isEmpty else { throw POSIXError(.ENOENT) }

        let maxTrackDuration = opened.map(\.duration).max() ?? 0
        let duration = max(Double(ref.durationSeconds), maxTrackDuration)
        let target = min(duration, max(0, seconds.isNaN ? 0 : seconds))
        for track in opened {
            try track.seek(to: target)
        }

        tearDownGraph()
        tracks = opened.map(Track.init)
        playingRecordingID = ref.id
        durationSeconds = duration
        elapsedSeconds = target
        lastError = nil
        if shouldPlay { try play() }
    }

    private static func openOptionalTrack(directory: LocalMediaDirectory, filename: String, rate: Double) throws -> PCM16Track? {
        do {
            return try PCM16Track(directory: directory, filename: filename, rate: rate)
        } catch let error as POSIXError where error.code == .ENOENT {
            return nil
        }
    }

    public func play() throws {
        guard !isPlaying, tracks.contains(where: { !$0.finished }) else { return }
        if let engine {
            try engine.start()
            startProgressTimer()
            return
        }

        let engine = AVAudioEngine()
        self.engine = engine
        let activeCount = max(1, tracks.count(where: { !$0.finished }))
        let trackVolume = Float(1.0 / Double(activeCount))
        do {
            for (index, track) in tracks.enumerated() where !track.finished {
                engine.attach(track.node)
                engine.connect(track.node, to: engine.mainMixerNode, format: track.pcm.format)
                track.node.volume = trackVolume
                try schedule(index)
                try schedule(index)
            }
            try engine.start()
            let lead = 0.025
            let start = AVAudioTime(hostTime: mach_absolute_time() + AVAudioTime.hostTime(forSeconds: lead))
            let anchor = Date().addingTimeInterval(lead)
            for track in tracks where !track.finished { track.node.play(at: start) }
            startProgressTimer(anchor: anchor)
        } catch {
            stop()
            throw error
        }
    }

    public func pause() {
        guard isPlaying else { return }
        updateElapsed()
        engine?.pause()
        stopProgressTimer()
    }

    public func stop() {
        tearDownGraph()
        tracks = []
        playingRecordingID = nil
        elapsedSeconds = 0
        durationSeconds = 0
    }

    isolated deinit {
        progressTask?.cancel()
        engine?.stop()
    }

    public func resolveTrackDirectory(for ref: DualTrackRecordingRef) throws -> URL {
        try Self.resolveTrackDirectory(for: ref, recordingsDirectory: directory, workspace: workspace)
    }

    static func resolveTrackDirectory(for ref: DualTrackRecordingRef, recordingsDirectory: URL,
                                      workspace: ConversationPersistenceStore) throws -> URL {
        try DualTrackRecorder.validateRelativeFilename(ref.userTrackFilename)
        try DualTrackRecorder.validateRelativeFilename(ref.modelTrackFilename)
        let location: URL
        if let conversationID = ref.conversationID {
            guard DualTrackRecorder.trackNames(ref.id, inWorkspace: true) == (ref.userTrackFilename, ref.modelTrackFilename),
                  let session = workspace.sessionDirectory(conversationID: conversationID, sessionID: ref.liveSessionID) else {
                throw RecordingStorageError.invalidFilename
            }
            location = session
        } else {
            location = recordingsDirectory
        }
        return try LocalMediaDirectory(location).url
    }

    public func waveformSamples(for ref: DualTrackRecordingRef, barCount: Int = 72) -> [WaveLevelSample] {
        guard barCount > 0 else { return [] }
        if let peaks = ref.waveformPeaks, !peaks.isEmpty {
            guard peaks.count != barCount else { return peaks }
            return (0..<barCount).map { index in
                let start = index * peaks.count / barCount
                let end = max(start + 1, (index + 1) * peaks.count / barCount)
                let bucket = peaks[start..<end]
                let you = bucket.map(\.you).max() ?? 0
                let model = bucket.map(\.model).max() ?? 0
                return WaveLevelSample(you: you, model: model, overlap: bucket.contains { $0.overlap },
                                       frameTick: bucket.contains { $0.frameTick })
            }
        }
        guard let location = try? resolveTrackDirectory(for: ref) else { return [] }
        return Self.readWaveform(at: location, for: ref, barCount: barCount)
    }

    public func loadWaveformSamples(for ref: DualTrackRecordingRef, barCount: Int = 72) async -> [WaveLevelSample] {
        guard barCount > 0, !Task.isCancelled else { return [] }
        if ref.waveformPeaks?.isEmpty == false { return waveformSamples(for: ref, barCount: barCount) }
        guard let location = try? resolveTrackDirectory(for: ref) else { return [] }
        return await Self.loadLegacyWaveform(at: location, for: ref, barCount: barCount)
    }

    @concurrent
    private static func loadLegacyWaveform(at location: URL, for ref: DualTrackRecordingRef, barCount: Int) async -> [WaveLevelSample] {
        guard !Task.isCancelled else { return [] }
        return readWaveform(at: location, for: ref, barCount: barCount)
    }

    private nonisolated static func readWaveform(at location: URL, for ref: DualTrackRecordingRef, barCount: Int) -> [WaveLevelSample] {
        guard let source = try? LocalMediaDirectory(location) else { return [] }
        return (try? PCM16Track.waveform(in: source, user: ref.userTrackFilename, model: ref.modelTrackFilename,
                                        barCount: barCount)) ?? []
    }

    private func startProgressTimer(anchor: Date = .now) {
        stopProgressTimer()
        clock = (elapsedSeconds, anchor)
        isPlaying = true
        let token = generation
        progressTask = Task { [weak self] in
            while !Task.isCancelled {
                do { try await Task.sleep(for: .milliseconds(100)) } catch { return }
                guard let self, self.generation == token, self.isPlaying else { return }
                self.updateElapsed()
            }
        }
    }

    private func updateElapsed(now: Date = .now) {
        guard let clock else { return }
        elapsedSeconds = min(durationSeconds, clock.baseElapsed + max(0, now.timeIntervalSince(clock.anchor)))
    }

    private func stopProgressTimer() {
        isPlaying = false
        clock = nil
        progressTask?.cancel()
        progressTask = nil
    }

    private func tearDownGraph() {
        generation &+= 1
        stopProgressTimer()
        if let engine {
            engine.stop()
            for track in tracks where track.node.engine === engine { engine.detach(track.node) }
            self.engine = nil
        }
    }

    private func schedule(_ index: Int) throws {
        let track = tracks[index]
        guard let buffer = try track.pcm.readBuffer(maxFrames: Int(track.pcm.format.sampleRate)) else { return }
        let isFinal = track.pcm.remaining == 0
        let token = generation
        track.node.scheduleBuffer(buffer, completionCallbackType: isFinal ? .dataPlayedBack : .dataConsumed) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.generation == token else { return }
                if isFinal {
                    self.tracks[index].finished = true
                    if self.tracks.allSatisfy(\.finished) {
                        self.elapsedSeconds = self.durationSeconds
                        self.tearDownGraph()
                    }
                } else {
                    do { try self.schedule(index) } catch {
                        self.lastError = error
                        self.stop()
                    }
                }
            }
        }
    }
}
