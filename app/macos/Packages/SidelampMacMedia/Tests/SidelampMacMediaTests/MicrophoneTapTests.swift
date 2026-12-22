import AVFoundation
import CoreAudioTypes
import Foundation
import Testing
@testable import SidelampMacMedia

@Test("Release transfers pending speech exactly once; recording remains separate", arguments: [true, false])
func testReleaseDrainsAuthorizedSamples(records: Bool) throws {
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    let tap = try #require(MicrophoneTap(format: format, muted: false, recordsMicrophone: records))
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 1600))
    buffer.frameLength = 1600
    let channel = try #require(buffer.floatChannelData?[0])
    channel.update(repeating: 0.25, count: 1600)
    for _ in 0..<12 { tap.receive(buffer) }
    let speech = tap.setMuted(true, returningLiveAudio: true)
    #expect(speech.map(\.count) == [32_000, 6400])
    #expect(speech.allSatisfy { $0.contains { $0 != 0 } })
    tap.receive(buffer)
    #expect(tap.setMuted(true, returningLiveAudio: true).isEmpty)
    let drained = tap.drain(includeRecordingTail: true)
    #expect(drained.live.isEmpty && drained.rms == 0)
    let recorded = drained.recording.reduce(Data(), +)
    #expect(recorded == (records ? speech.reduce(Data(), +) + Data(count: 3200) : Data()))

    tap.setMuted(false)
    tap.receive(buffer)
    tap.setMuted(true) // Cancellation is not submission, even with a recording track.
    tap.setMuted(false)
    #expect(tap.setMuted(true, returningLiveAudio: true).isEmpty)
}

@Test("Native Float32 stereo at 48 kHz downmixes to one second of mono PCM16LE at 16 kHz")
func testNativeTapConversion() throws {
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 2))
    let tap = try #require(MicrophoneTap(format: format, muted: false, recordsMicrophone: false))
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4800))
    let channels = try #require(buffer.floatChannelData)
    buffer.frameLength = 4800
    channels[0].update(repeating: 0.25, count: 4800)
    channels[1].update(repeating: 0.25, count: 4800)
    for _ in 0..<11 { tap.receive(buffer) }
    let captured = tap.drain()
    #expect(captured.live.map(\.count) == [32_000])
    #expect(captured.rms > 0.20 && captured.rms < 0.50)
    #expect(captured.recording.isEmpty)
}

@Test("9-channel Unknown-layout VoiceProcessingIO format preserves full-scale mono voice instead of zeroing")
func testVoiceProcessingNineChannelUnknownLayoutConversion() throws {
    let layout = try #require(AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_Unknown | 9))
    let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48_000, interleaved: false, channelLayout: layout)
    let tap = try #require(MicrophoneTap(format: format, muted: false, recordsMicrophone: true, isVoiceProcessing: true))
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4800))
    let channels = try #require(buffer.floatChannelData)
    buffer.frameLength = 4800

    for c in 0..<9 {
        let dst = channels[c]
        for i in 0..<4800 {
            // Replicate a 440 Hz sine wave identically across all 9 channels like Apple Silicon VPIO.
            dst[i] = Float(0.5 * sin(2.0 * .pi * 440.0 * Double(i) / 48_000.0))
        }
    }
    for _ in 0..<11 { tap.receive(buffer) }

    let captured = tap.drain()
    #expect(captured.live.map(\.count) == [32_000])
    #expect(captured.recording.map(\.count) == [32_000])
    // Sine of amplitude 0.5 has RMS ~0.3535; before the fix AVAudioConverter returned exact 0.0.
    #expect(captured.rms > 0.30 && captured.rms < 0.40)

    // Verify VPIO extraction uses channel 0 at unity gain even if channels 1..8 are silent.
    let tapCh0Only = try #require(MicrophoneTap(format: format, muted: false, recordsMicrophone: false, isVoiceProcessing: true))
    for c in 1..<9 { channels[c].update(repeating: 0, count: 4800) }
    for _ in 0..<11 { tapCh0Only.receive(buffer) }
    let ch0Captured = tapCh0Only.drain()
    #expect(ch0Captured.live.map(\.count) == [32_000])
    #expect(ch0Captured.rms > 0.30 && ch0Captured.rms < 0.40)
}

@Test("Non-VPIO stereo and interleaved 44.1 kHz formats preserve audio when only one channel carries signal")
func testStereoAndInterleavedFallbackDownmix() throws {
    let stereo = try #require(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 2))
    let tap = try #require(MicrophoneTap(format: stereo, muted: false, recordsMicrophone: false, isVoiceProcessing: false))
    let buf = try #require(AVAudioPCMBuffer(pcmFormat: stereo, frameCapacity: 4800))
    let ch = try #require(buf.floatChannelData)
    buf.frameLength = 4800
    ch[0].update(repeating: 0, count: 4800)
    ch[1].update(repeating: 0.6, count: 4800)
    for _ in 0..<11 { tap.receive(buf) }
    let out = tap.drain()
    #expect(out.live.map(\.count) == [32_000])
    // (0 + 0.6) / 2 = 0.3
    #expect(out.rms > 0.25 && out.rms < 0.35)

    let interleaved = try #require(AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 44_100, channels: 2, interleaved: true))
    let tapInterleaved = try #require(MicrophoneTap(format: interleaved, muted: false, recordsMicrophone: false, isVoiceProcessing: false))
    let ibuf = try #require(AVAudioPCMBuffer(pcmFormat: interleaved, frameCapacity: 4410))
    ibuf.frameLength = 4410
    let raw = try #require(ibuf.audioBufferList.pointee.mBuffers.mData?.assumingMemoryBound(to: Float.self))
    for i in 0..<4410 {
        raw[i * 2] = 0.4
        raw[i * 2 + 1] = 0.4
    }
    for _ in 0..<11 { tapInterleaved.receive(ibuf) }
    let iout = tapInterleaved.drain()
    #expect(iout.live.map(\.count) == [32_000])
    #expect(iout.rms > 0.35 && iout.rms < 0.45)
}
