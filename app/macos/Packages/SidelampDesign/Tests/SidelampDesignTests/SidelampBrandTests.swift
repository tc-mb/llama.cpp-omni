import AppKit
import CoreGraphics
import Foundation
import SwiftUI
import Testing
@testable import SidelampDesign

private struct BitmapStats {
    let width: Int
    let height: Int
    let opaquePixelCount: Int
    let topRightCinnabarPixels: Int
    let totalCinnabarPixels: Int
}

@MainActor
private func inspectRenderedView<V: View>(
    _ view: V,
    scale: CGFloat = 2
) -> BitmapStats? {
    let renderer = ImageRenderer(content: view)
    renderer.scale = scale
    guard let cgImage = renderer.cgImage else { return nil }

    let width = cgImage.width
    let height = cgImage.height
    guard width > 0, height > 0 else { return nil }

    var bytes = [UInt8](repeating: 0, count: width * height * 4)
    guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
          let ctx = CGContext(
              data: &bytes,
              width: width,
              height: height,
              bitsPerComponent: 8,
              bytesPerRow: width * 4,
              space: colorSpace,
              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
          ) else {
        return nil
    }
    ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

    var opaqueCount = 0
    var totalCinnabar = 0
    var topRightCinnabar = 0

    for y in 0..<height {
        for x in 0..<width {
            let offset = (y * width + x) * 4
            let r = Int(bytes[offset])
            let g = Int(bytes[offset + 1])
            let b = Int(bytes[offset + 2])
            let a = Int(bytes[offset + 3])
            if a > 20 {
                opaqueCount += 1
            }
            // Detect vivid cinnabar pixels (unpremultiply-safe strong red dominance with meaningful alpha).
            if a > 80, r > 120, r - max(g, b) > 55 {
                totalCinnabar += 1
                if x >= width / 2 && y < height / 2 {
                    topRightCinnabar += 1
                }
            }
        }
    }

    return BitmapStats(
        width: width,
        height: height,
        opaquePixelCount: opaqueCount,
        topRightCinnabarPixels: topRightCinnabar,
        totalCinnabarPixels: totalCinnabar
    )
}

@MainActor
@Suite("Sidelamp BrandMark, MenuBarIcon & Rounded Waveform")
struct SidelampBrandTests {
    @Test("BrandMark vector paths stay within normalized 24x24 bounds")
    func testVectorGeometryBounds() {
        let bounds = CGRect(x: 0, y: 0, width: 24, height: 24)
        let paths: [Path] = [
            SidelampVectorGeometry.lampDomePath(origin: .zero, scale: 1),
            SidelampVectorGeometry.lampLightConePath(origin: .zero, scale: 1),
            SidelampVectorGeometry.lampDiffuserPath(origin: .zero, scale: 1),
            SidelampVectorGeometry.diagonalConePath(origin: .zero, scale: 1),
        ]
        for path in paths {
            let rect = path.boundingRect
            #expect(!rect.isEmpty)
            #expect(rect.minX >= bounds.minX && rect.maxX <= bounds.maxX)
            #expect(rect.minY >= bounds.minY && rect.maxY <= bounds.maxY)
        }
    }

    @Test("BrandMark renders non-empty pixels across sampled concepts, surfaces, accents, and appearances")
    func testBrandMarkRenderingMatrix() {
        let samples: [(surfaceID: String, accentID: String, appearance: AppAppearance)] = [
            ("plain", "celadon", .light),
            ("plain", "indigo", .dark),
            ("xuan", "wisteria", .light),
            ("xuan", "cerulean", .dark),
            ("lab", "celadon", .dark),
            ("lab", "indigo", .light),
        ]
        for concept in BrandMark.Concept.allCases {
            for sample in samples {
                let view = BrandMark(concept: concept)
                    .frame(width: 24, height: 24)
                    .sidelampTheme(surfaceID: sample.surfaceID, accentID: sample.accentID, appearance: sample.appearance)
                    .environment(\.colorScheme, sample.appearance == .dark ? .dark : .light)
                let stats = inspectRenderedView(view)
                #expect(stats != nil)
                #expect((stats?.opaquePixelCount ?? 0) > 100)
            }
        }
    }

    @Test("SidelampMenuBarIcon enforces L1 invariant on showsCaptureDot and renderingMode")
    func testMenuBarIconL1StateContract() {
        let standby = SidelampMenuBarIcon.PresenceState.standby
        let wake = SidelampMenuBarIcon.PresenceState.wake
        let continuousIdle = SidelampMenuBarIcon.PresenceState.continuous(isCapturing: false)
        let continuousCapturing = SidelampMenuBarIcon.PresenceState.continuous(isCapturing: true)
        let callIdle = SidelampMenuBarIcon.PresenceState.liveCall(isCapturing: false)
        let callCapturing = SidelampMenuBarIcon.PresenceState.liveCall(isCapturing: true)
        let all = [standby, wake, continuousIdle, continuousCapturing, callIdle, callCapturing]

        #expect(!standby.showsCaptureDot)
        #expect(!wake.showsCaptureDot)
        #expect(!continuousIdle.showsCaptureDot)
        #expect(continuousCapturing.showsCaptureDot)
        #expect(!callIdle.showsCaptureDot)
        #expect(callCapturing.showsCaptureDot)

        #expect(standby.renderingMode == .template)
        #expect(wake.renderingMode == .template)
        #expect(continuousIdle.renderingMode == .template)
        #expect(continuousCapturing.renderingMode == .original)
        #expect(callIdle.renderingMode == .template)
        #expect(callCapturing.renderingMode == .original)

        let labels = all.map { String(localized: $0.accessibilityDescription) }
        #expect(Set(labels).count == all.count)
        for label in labels {
            #expect(label.hasPrefix("Sidelamp"))
        }

        let enLocale = Locale(identifier: "en")
        let zhLocale = Locale(identifier: "zh-Hans")
        for state in all {
            #expect(state.localizedAccessibilityDescription(locale: enLocale) != state.localizedAccessibilityDescription(locale: zhLocale))
        }
    }

    @Test("SidelampMenuBarIcon pixel verification: L1 cinnabar dot appears ONLY when isCapturing == true")
    func testMenuBarIconPixelL1Invariant() throws {
        for concept in BrandMark.Concept.allCases {
            for appearance in [AppAppearance.light, AppAppearance.dark] {
                let scheme: ColorScheme = appearance == .dark ? .dark : .light
                let standbyStats = try #require(inspectRenderedView(
                    SidelampMenuBarIcon(state: .standby, concept: concept)
                        .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: appearance)
                        .environment(\.colorScheme, scheme)
                ))
                let wakeStats = try #require(inspectRenderedView(
                    SidelampMenuBarIcon(state: .wake, concept: concept)
                        .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: appearance)
                        .environment(\.colorScheme, scheme)
                ))
                let continuousIdleStats = try #require(inspectRenderedView(
                    SidelampMenuBarIcon(state: .continuous(isCapturing: false), concept: concept)
                        .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: appearance)
                        .environment(\.colorScheme, scheme)
                ))
                let continuousCapturingStats = try #require(inspectRenderedView(
                    SidelampMenuBarIcon(state: .continuous(isCapturing: true), concept: concept)
                        .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: appearance)
                        .environment(\.colorScheme, scheme)
                ))

                #expect(standbyStats.opaquePixelCount > 40)
                #expect(wakeStats.opaquePixelCount > standbyStats.opaquePixelCount)
                #expect(continuousIdleStats.opaquePixelCount > wakeStats.opaquePixelCount)
                #expect(continuousCapturingStats.opaquePixelCount > 40)

                // L1 strict pixel invariant: zero cinnabar pixels unless isCapturing == true.
                #expect(standbyStats.totalCinnabarPixels == 0)
                #expect(wakeStats.totalCinnabarPixels == 0)
                #expect(continuousIdleStats.totalCinnabarPixels == 0)
                #expect(continuousCapturingStats.topRightCinnabarPixels > 10)
                #expect(continuousCapturingStats.totalCinnabarPixels == continuousCapturingStats.topRightCinnabarPixels)

                for isCapturing in [false, true] {
                    let callStats = try #require(inspectRenderedView(
                        SidelampMenuBarIcon(state: .liveCall(isCapturing: isCapturing), concept: concept)
                            .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: appearance)
                            .environment(\.colorScheme, scheme)
                    ))
                    #expect(callStats.opaquePixelCount > wakeStats.opaquePixelCount)
                    if isCapturing {
                        #expect(callStats.topRightCinnabarPixels > 10)
                        #expect(callStats.totalCinnabarPixels == callStats.topRightCinnabarPixels)
                    } else {
                        #expect(callStats.totalCinnabarPixels == 0)
                    }
                }
            }
        }
    }

    @Test("DualTrackWaveformView rounded pill endpoints stay clear of center axis and outer bounds")
    func testWaveformRoundedBarGeometryInvariants() {
        struct GeometryCase {
            let height: CGFloat
            let gap: CGFloat
            let topMargin: CGFloat
            let barWidth: CGFloat
        }

        let cases = [
            GeometryCase(height: 28, gap: 1.5, topMargin: 2, barWidth: 2.5), // compact
            GeometryCase(height: 54, gap: 2.5, topMargin: 5, barWidth: 3.0), // regular
            GeometryCase(height: 96, gap: 2.5, topMargin: 5, barWidth: 4.0), // stage
            GeometryCase(height: 36, gap: 2.5, topMargin: 5, barWidth: 3.0), // replay
        ]
        let amplitudes: [Double] = [-0.5, 0.0, 0.15, 0.5, 0.85, 1.0, 1.8, .nan, .infinity]

        for geom in cases {
            let midY = geom.height / 2
            let maxAmp = max(3, midY - geom.gap - geom.topMargin)
            let capRadius = geom.barWidth / 2

            var previousUpperSpan: CGFloat = 0
            for amp in [0.0, 0.25, 0.5, 0.75, 1.0] {
                let upper = DualTrackWaveformView.barStrokeEndpoints(
                    midY: midY, gap: geom.gap, maxAmp: maxAmp, barWidth: geom.barWidth, amplitude: amp, isUpper: true
                )
                let span = upper.startY - upper.endY
                #expect(span >= previousUpperSpan - 0.001)
                previousUpperSpan = span
            }

            for amp in amplitudes {
                let upper = DualTrackWaveformView.barStrokeEndpoints(
                    midY: midY, gap: geom.gap, maxAmp: maxAmp, barWidth: geom.barWidth, amplitude: amp, isUpper: true
                )
                let upperVisualBottom = upper.startY + capRadius
                let upperVisualTop = upper.endY - capRadius
                #expect(upperVisualBottom <= midY - geom.gap + 0.001)
                #expect(upperVisualTop >= geom.topMargin - 0.15)
                #expect(upper.startY > upper.endY)

                let lower = DualTrackWaveformView.barStrokeEndpoints(
                    midY: midY, gap: geom.gap, maxAmp: maxAmp, barWidth: geom.barWidth, amplitude: amp, isUpper: false
                )
                let lowerVisualTop = lower.startY - capRadius
                let lowerVisualBottom = lower.endY + capRadius
                #expect(lowerVisualTop >= midY + geom.gap - 0.001)
                #expect(lowerVisualBottom <= geom.height - geom.topMargin + 0.15)
                #expect(lower.endY > lower.startY)
            }
        }
    }

    @Test("DualTrackWaveformView renders across live, paused, stage, and replay styles")
    func testWaveformRendersAcrossStyles() {
        let samples: [WaveBarSample] = [
            WaveBarSample(you: 0.1, model: 0.0),
            WaveBarSample(you: 0.6, model: 0.2, frameTick: true),
            WaveBarSample(you: 0.85, model: 0.75, overlap: true),
            WaveBarSample(you: 0.0, model: 0.9),
            WaveBarSample(you: 0.35, model: 0.45),
        ]

        let styles: [DualTrackWaveformView.Style] = [.compact, .regular, .stage, .replay(progress: 0.5)]
        for style in styles {
            let view = DualTrackWaveformView(samples: samples, style: style, isPaused: false)
                .frame(width: 140)
                .sidelampTheme(surfaceID: "xuan", accentID: "celadon", appearance: .light)
            let stats = inspectRenderedView(view)
            #expect(stats != nil)
            #expect((stats?.opaquePixelCount ?? 0) > 100)
        }
    }

    @Test("Theme palette falls back safely for unknown surface and accent IDs")
    func testThemePaletteResolution() {
        let fallback = SidelampThemePalette.palette(surfaceID: "unknown", accentID: "unknown")
        #expect(fallback.surfaceTheme.id == "plain")
        #expect(fallback.modelAccent.id == "celadon")
    }
}
