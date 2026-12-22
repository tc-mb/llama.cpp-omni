import CoreAudio
import CoreGraphics
import Foundation
import ImageIO
import SidelampDuplexCore
import Testing
import UniformTypeIdentifiers
@testable import SidelampMacMedia

@MainActor
@Suite("SidelampMacMedia Route & I5/I9 Storage Guarantees")
struct MacMediaTests {
    private func render(_ ring: PlaybackRingBuffer, _ count: Int) -> [Float] {
        var samples = [Float](repeating: .nan, count: count)
        _ = samples.withUnsafeMutableBufferPointer { ring.renderInto($0.baseAddress!, frameCount: count) }
        return samples
    }

    private enum Start {
        case production
        // Test only: withhold the first chunk until the deadline or the next enqueue.
        case hold(ms: Int)
    }

    // One virtual callback per millisecond. Use distinct nonzero PCM per unit so
    // leading/trailing silence, mid-turn padding and content changes are separable.
    private func replay(_ chunks: [(ms: Int, frames: Int)], policy: Start) throws
        -> (start: Int, firstGap: Int, laterGaps: [Int]) {
        let ring = PlaybackRingBuffer()
        var output: [Float] = []
        var expected: [Float] = []
        for (index, chunk) in chunks.enumerated() {
            let release: Int
            let final: Bool
            switch policy {
            case .production:
                release = chunk.ms
                final = index == chunks.count - 1
            case .hold(let ms):
                release = index == 0 && chunks.count > 1 ? min(ms, chunks[1].ms) : chunk.ms
                final = true // bypass the built-in wait; never pay both
            }
            while output.count < release * 24 { output += render(ring, 24) }
            let value = UInt8(index % 120 + 1)
            let data = Data(repeating: value, count: chunk.frames * 2)
            expected += Array(repeating: Float(Int(value) * 257) / 32768, count: chunk.frames)
            ring.enqueue(data, unitSeq: UInt64(index), epoch: 1, isFinal: final)
        }
        let limit = output.count + expected.count + 3840
        while output.count < limit { output += render(ring, 24) }
        let advances = ring.drain().advances
        #expect(advances.map(\.unitSeq) == chunks.indices.map { UInt64($0) })
        #expect(advances.map(\.playedFrames) == chunks.map { UInt64($0.frames) })
        let content = output.filter { $0 != 0 }
        #expect(content.elementsEqual(expected))
        let start = try #require(output.firstIndex { $0 != 0 })
        let end = try #require(output.lastIndex { $0 != 0 })
        let afterFirst = output[start...end].dropFirst(chunks[0].frames)
        let firstGap = afterFirst.prefix { $0 == 0 }.count
        let later = afterFirst.dropFirst(firstGap).split(whereSeparator: { $0 != 0 }).map(\.count)
        return (start, firstGap, later)
    }

    @Test func shortFirstChunkContinuity() throws {
        let chunks = zip([0, 949, 1823, 2957, 3854, 4957], [840, 1000, 1000, 1000, 1000, 840]).map { ($0, $1 * 24) }
        let immediate = try replay(chunks, policy: .hold(ms: 0))
        #expect(immediate.start == 0)
        #expect(immediate.firstGap == 109 * 24)
        #expect(immediate.laterGaps == [8 * 24])
        let bounded = try replay(chunks, policy: .production)
        #expect(bounded.start == 3840)
        #expect(bounded.firstGap == 0 && bounded.laterGaps.isEmpty)
    }

    @Test func startupDelayCannotRemoveALateGapForFree() throws {
        let chunks = [(0, 880 * 24), (950, 24000), (2040, 12000)]
        let bounded = try replay(chunks, policy: .production)
        #expect(bounded.start == 120 * 24 && bounded.firstGap == 0)
        #expect(bounded.laterGaps == [40 * 24])
        let delayed = try replay(chunks, policy: .hold(ms: 160))
        #expect(delayed.start == 160 * 24 && delayed.firstGap == 0 && delayed.laterGaps.isEmpty)
        let single = try replay([(0, 480)], policy: .hold(ms: 320))
        #expect(single.start == 0)
        let early = try replay([(0, 6720), (50, 480)], policy: .hold(ms: 320))
        #expect(early.start == 50 * 24 && early.firstGap == 0)
    }

    @Test func playbackStartBoundaries() {
        let ring = PlaybackRingBuffer(recordsPlayback: true)
        func push(_ seq: UInt64, _ frames: Int, final: Bool = false) {
            ring.enqueue(Data(repeating: 1, count: frames * 2), unitSeq: seq, epoch: 1, isFinal: final)
        }
        push(1, 6720)
        #expect(render(ring, 3800).allSatisfy { $0 == 0 })
        #expect(ring.drain().advances.isEmpty)
        #expect(ring.flush() == nil)
        #expect(!ring.hasPendingAudio)
        push(2, 4, final: true)
        #expect(render(ring, 8).filter { $0 != 0 }.count == 4)
        push(3, 6720)
        let first = render(ring, 3840 + 3360)
        #expect(first.firstIndex { $0 != 0 } == 3840)
        #expect(ring.flush()?.playedFrames == 3360)
        #expect(render(ring, 10).allSatisfy { $0 == 0 })
        push(4, 8)
        _ = render(ring, 20)
        push(5, 2, final: true)
        #expect(render(ring, 9).allSatisfy { $0 != 0 })
        push(6, 4) // previous tail still draining
        #expect(render(ring, 6).filter { $0 != 0 }.count == 5)
        push(7, 3) // dry mid-turn; no new delay
        #expect(render(ring, 3).allSatisfy { $0 != 0 })
        push(8, 2, final: true)
        _ = render(ring, 2)
        push(9, 21120)
        #expect(render(ring, 2881).firstIndex { $0 != 0 } == 2880)
        _ = ring.flush()
        push(10, 20160)
        push(11, 24000)
        #expect(render(ring, 1)[0] != 0)
    }

    @Test("Screen frame JPEG caps both resolution and byte count in memory")
    func testBoundedScreenJPEG() throws {
        let context = try #require(CGContext(data: nil, width: 1920, height: 960, bitsPerComponent: 8, bytesPerRow: 0,
                                            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.setFillColor(red: 0.25, green: 0.5, blue: 0.75, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: 1920, height: 960))
        let image = try #require(context.makeImage())

        let jpeg = try ScreenFrameCapture.encodeBoundedJPEG(image)
        #expect(jpeg.count <= 4 * 1024 * 1024)
        let source = try #require(CGImageSourceCreateWithData(jpeg as CFData, nil))
        #expect(CGImageSourceGetType(source) as String? == UTType.jpeg.identifier)
        let decoded = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
        #expect(decoded.width == 1600 && decoded.height == 800)
        for edge in VisionSampling.edges {
            let frame = try ScreenFrameCapture.encodeBoundedJPEG(image, edgeLimit: edge)
            let frames = try #require(CGImageSourceCreateWithData(frame as CFData, nil))
            let reduced = try #require(CGImageSourceCreateImageAtIndex(frames, 0, nil))
            #expect(reduced.width == edge && reduced.height == edge / 2)
        }
        #expect(VisionSampling(seconds: 0, edge: -1) == VisionSampling())

        let compressed = try ScreenFrameCapture.encodeBoundedJPEG(image, maxBytes: 2048)
        #expect(jpeg.count > 2048 && compressed.count <= 2048)
        let compressedSource = try #require(CGImageSourceCreateWithData(compressed as CFData, nil))
        #expect(CGImageSourceCreateImageAtIndex(compressedSource, 0, nil) != nil)
        #expect(throws: ScreenFrameCapture.CaptureError.byteLimitTooSmall) {
            try ScreenFrameCapture.encodeBoundedJPEG(image, maxBytes: 1)
        }
    }

    @Test("L3 route classification distinguishes private headphones from speakers")
    func testRouteClassification() {
        #expect(CoreAudioRouteInspector.classify(name: "AirPods Pro", transportType: kAudioDeviceTransportTypeBluetooth) == .privateHeadphones)
        #expect(CoreAudioRouteInspector.classify(name: "MacBook Pro Speakers", transportType: kAudioDeviceTransportTypeBuiltIn) == .builtInSpeaker)
        #expect(AudioRouteTransition.classify(from: .privateHeadphones, to: .builtInSpeaker) == .privateToPublic(from: .privateHeadphones, to: .builtInSpeaker))
        #expect(AudioRouteTransition.classify(from: .builtInSpeaker, to: .privateHeadphones) == .publicToPrivate(from: .builtInSpeaker, to: .privateHeadphones))
    }

    @Test func workspaceTracksAreScopedByCallAndReadableByThePlayer() throws {
        let dir = makeTestTempDir("minicpm-media-workspace")
        defer { try? FileManager.default.removeItem(at: dir) }
        let workspace = dir.appendingPathComponent("Conversations")
        let legacy = dir.appendingPathComponent("Recordings")
        let recorder = DualTrackRecorder(baseDirectory: legacy, conversationsDirectory: workspace)
        let persistence = ConversationPersistenceStore(directory: workspace)
        let conversation = UUID()
        let first = UUID()
        let second = UUID()
        let voiced = Data([0, 0x40, 0, 0x80])
        let silence = Data(repeating: 0, count: 4)

        try recorder.begin(isTemporary: false, conversationID: conversation, sessionID: first)
        recorder.appendUserPCM16k(voiced)
        recorder.pause()
        recorder.resume()
        recorder.appendModelPCM24k(silence)
        let a = try #require(recorder.finalize())
        try recorder.begin(isTemporary: false, conversationID: conversation, sessionID: second)
        recorder.appendUserPCM16k(silence)
        recorder.appendModelPCM24k(voiced)
        let b = try #require(recorder.finalize())

        #expect(a.id == first && b.id == second && a.conversationID == conversation && b.conversationID == conversation)
        let sessionA = try #require(persistence.sessionDirectory(conversationID: conversation, sessionID: first))
        let sessionB = try #require(persistence.sessionDirectory(conversationID: conversation, sessionID: second))
        #expect(try Data(contentsOf: sessionA.appendingPathComponent("user-16k.pcm")) == voiced)
        #expect(try Data(contentsOf: sessionA.appendingPathComponent("model-24k.pcm")) == silence)
        #expect(try Data(contentsOf: sessionB.appendingPathComponent("user-16k.pcm")) == silence)
        #expect(try Data(contentsOf: sessionB.appendingPathComponent("model-24k.pcm")) == voiced)
        #expect(!FileManager.default.fileExists(atPath: legacy.path))

        let player = DualTrackAudioPlayer(recordingsDirectory: legacy, conversationsDirectory: workspace)
        let peaksA = try #require(player.waveformSamples(for: a, barCount: 1).first)
        let peaksB = try #require(player.waveformSamples(for: b, barCount: 1).first)
        #expect(peaksA.you > 0 && peaksA.model == 0 && peaksB.you == 0 && peaksB.model > 0)
        try persistence.deleteWorkspace(id: conversation)
        #expect(!FileManager.default.fileExists(atPath: sessionA.path) && !FileManager.default.fileExists(atPath: sessionB.path))
    }

    @Test("Capture assembles exact PCM16LE units across Float32 and Int16 buffers")
    func testAudioChunkingAndLevel() throws {
        var input = AudioChunkAccumulator()
        let first = [Float](repeating: 0.5, count: 15_999).withUnsafeBufferPointer { input.append($0) }
        #expect(first.isEmpty)
        #expect(input.rms == 0.5)
        let second = [Int16.min, 0].withUnsafeBufferPointer { input.append($0) }
        let chunk = try #require(second.first)
        #expect(second.count == 1)
        #expect(chunk.count == 32_000)
        #expect(chunk.prefix(2) == Data([0, 0x40]))
        #expect(chunk.suffix(2) == Data([0, 0x80]))
        #expect(input.rms == 0.5.squareRoot())
        let next = [Int16](repeating: 1, count: 15_999).withUnsafeBufferPointer { input.append($0) }
        #expect(next.first?.prefix(4) == Data([0, 0, 1, 0]))
    }

    @Test("Muting drops pending microphone samples and silences the meter")
    func testMuteDropsPartialCapture() {
        var input = AudioChunkAccumulator()
        _ = [Int16.max].withUnsafeBufferPointer { input.append($0) }
        input.isMuted = true
        let muted = [Float](repeating: 1, count: 16_000).withUnsafeBufferPointer { input.append($0) }
        #expect(muted.isEmpty)
        #expect(input.rms == 0)
        input.isMuted = false
        let resumed = [Int16](repeating: 0, count: 15_999).withUnsafeBufferPointer { input.append($0) }
        #expect(resumed.isEmpty)
        let chunk = [Int16(0)].withUnsafeBufferPointer { input.append($0) }.first
        #expect(chunk == Data(repeating: 0, count: 32_000))
    }

    @Test("A render spanning segments and units accounts for every earlier unit before advancing")
    func testPlaybackFramesAndOrder() {
        let ring = PlaybackRingBuffer(recordsPlayback: true)
        ring.enqueue(Data([0, 0x40, 0, 0x80]), unitSeq: 7, epoch: 3)
        ring.enqueue(Data([0, 0x40]), unitSeq: 7, epoch: 3)
        ring.enqueue(Data([0, 0x80]), unitSeq: 8, epoch: 3)
        var samples = [Float](repeating: 1, count: 5)
        let first = samples.withUnsafeMutableBufferPointer { ring.renderInto($0.baseAddress!, frameCount: 1) }
        #expect(first.rms == 0.5)
        #expect(first.advanced?.playedFrames == 1)
        let second = samples.withUnsafeMutableBufferPointer { ring.renderInto($0.baseAddress!, frameCount: $0.count) }
        #expect(samples == [-1, 0.5, -1, 0, 0])
        #expect(second.advanced?.unitSeq == 8)
        #expect(second.advanced?.epoch == 3)
        #expect(second.advanced?.playedFrames == 1)
        let output = ring.drain()
        #expect(output.advances.map(\.unitSeq) == [7, 8])
        #expect(output.advances.map(\.playedFrames) == [3, 1])
        #expect(output.recording == Data([0, 0x40, 0, 0x80, 0, 0x40, 0, 0x80, 0, 0, 0, 0]))
    }

    @Test("Flush returns the actual playback head and drops all unplayed samples")
    func testPlaybackFlush() {
        let ring = PlaybackRingBuffer()
        ring.enqueue(Data(repeating: 0x40, count: 8), unitSeq: 2, epoch: 9)
        ring.enqueue(Data(repeating: 0x40, count: 4), unitSeq: 3, epoch: 9)
        var samples = [Float](repeating: 1, count: 2)
        _ = samples.withUnsafeMutableBufferPointer { ring.renderInto($0.baseAddress!, frameCount: $0.count) }
        let final = ring.flush()
        #expect(final?.unitSeq == 2)
        #expect(final?.epoch == 9)
        #expect(final?.playedFrames == 2)
        let next = samples.withUnsafeMutableBufferPointer { ring.renderInto($0.baseAddress!, frameCount: $0.count) }
        #expect(samples == [0, 0])
        #expect(next.advanced == nil)
        #expect(ring.flush() == nil)
        ring.enqueue(Data([1, 0]), unitSeq: 2, epoch: 10)
        let newEpoch = samples.withUnsafeMutableBufferPointer { ring.renderInto($0.baseAddress!, frameCount: $0.count) }
        #expect(newEpoch.advanced?.epoch == 10)
        #expect(newEpoch.advanced?.playedFrames == 1)
    }

    @Test("Temporary recording leaves existing ordinary PCM and directory entries untouched")
    func testTemporaryDoesNotTouchExistingRecording() throws {
        let directory = makeTestTempDir("minicpm-media-temp-keep")
        defer { try? FileManager.default.removeItem(at: directory) }
        let recorder = DualTrackRecorder(baseDirectory: directory)
        try recorder.begin(isTemporary: false)
        let userBytes = Data([1, 2])
        let modelBytes = Data([3, 4])
        recorder.appendUserPCM16k(userBytes)
        recorder.appendModelPCM24k(modelBytes)
        let ordinary = try #require(recorder.finalize())

        try recorder.begin(isTemporary: true)
        recorder.appendUserPCM16k(Data([9, 9]))
        recorder.appendModelPCM24k(Data([9, 9]))
        #expect(recorder.finalize() == nil)
        #expect(try Data(contentsOf: directory.appendingPathComponent(ordinary.userTrackFilename)) == userBytes)
        #expect(try Data(contentsOf: directory.appendingPathComponent(ordinary.modelTrackFilename)) == modelBytes)
        #expect(try Set(FileManager.default.contentsOfDirectory(atPath: directory.path)) == [ordinary.userTrackFilename, ordinary.modelTrackFilename])
    }

    @Test("Reclaim ignores corrupt/traversal/mismatched refs and never removes a substituted directory")
    func testReclaimOnlyOwnedTrackFiles() throws {
        let directory = makeTestTempDir("minicpm-media-reclaim")
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(throws: RecordingStorageError.invalidFilename) {
            try DualTrackRecorder.validateRelativeFilename("../escape.pcm")
        }
        #expect(throws: RecordingStorageError.invalidFilename) {
            try DualTrackRecorder.validateRelativeFilename("/etc/passwd")
        }
        let recorder = DualTrackRecorder(baseDirectory: directory)
        try recorder.begin(isTemporary: false)
        let ref = try #require(recorder.finalize())
        let user = directory.appendingPathComponent(ref.userTrackFilename)
        let model = directory.appendingPathComponent(ref.modelTrackFilename)

        recorder.reclaim(DualTrackRecordingRef(id: ref.id, userTrackFilename: ".", modelTrackFilename: ref.modelTrackFilename, durationSeconds: 1))
        recorder.reclaim(DualTrackRecordingRef(userTrackFilename: ref.userTrackFilename, modelTrackFilename: ref.modelTrackFilename, durationSeconds: 1))
        #expect(FileManager.default.fileExists(atPath: user.path))
        #expect(FileManager.default.fileExists(atPath: model.path))

        try FileManager.default.removeItem(at: user)
        try FileManager.default.createDirectory(at: user, withIntermediateDirectories: false)
        let unrelated = user.appendingPathComponent("unrelated")
        try Data([1]).write(to: unrelated)
        recorder.reclaim(ref)
        #expect(FileManager.default.fileExists(atPath: unrelated.path))
        #expect(!FileManager.default.fileExists(atPath: model.path))
    }

    @Test("Pause and resume keep the same dual-track recording files intact and provide replay samples")
    func testPauseResumeDualTrackRecordingAndWaveform() throws {
        let dir = makeTestTempDir("minicpm-media-pause")
        defer { try? FileManager.default.removeItem(at: dir) }

        let recorder = DualTrackRecorder(baseDirectory: dir)
        try recorder.begin(isTemporary: false)
        recorder.appendUserPCM16k(Data(repeating: 0x10, count: 640))
        recorder.appendModelPCM24k(Data(repeating: 0x20, count: 960))
        recorder.pause()
        #expect(recorder.hasActiveSession)

        recorder.resume()
        recorder.appendUserPCM16k(Data(repeating: 0x11, count: 640))
        recorder.appendModelPCM24k(Data(repeating: 0x21, count: 960))
        let ref = try #require(recorder.finalize())

        let userBytes = try Data(contentsOf: dir.appendingPathComponent(ref.userTrackFilename))
        let modelBytes = try Data(contentsOf: dir.appendingPathComponent(ref.modelTrackFilename))
        #expect(userBytes.count == 1280)
        #expect(modelBytes.count == 1920)
        #expect(userBytes.prefix(640) == Data(repeating: 0x10, count: 640))
        #expect(userBytes.suffix(640) == Data(repeating: 0x11, count: 640))

        let player = DualTrackAudioPlayer(recordingsDirectory: dir)
        let samples = player.waveformSamples(for: ref, barCount: 16)
        #expect(samples.count == 16)
        #expect(samples.contains { $0.you > 0 || $0.model > 0 })
    }
}
