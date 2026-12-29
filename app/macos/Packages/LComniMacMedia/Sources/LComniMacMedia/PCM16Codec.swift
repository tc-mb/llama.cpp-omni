import Accelerate
import Foundation

/// Vectorized little-endian PCM16 <-> Float32 conversion and RMS helpers for real-time media paths.
enum PCM16Codec {
    private static let pcmScale: Float = 1.0 / 32_768.0
    private static let pcmInverseScale: Float = 32_768.0
    private static let minPCMFloat: Float = -32_768.0
    private static let maxPCMFloat: Float = 32_767.0

    /// Converts little-endian PCM16 bytes into Float32 samples in [-1, 1] and returns sum of squares.
    static func decodeLE(_ bytes: UnsafeRawBufferPointer, byteOffset: Int, into output: UnsafeMutablePointer<Float>,
                         frameCount: Int) -> Double {
        guard frameCount > 0 else { return 0 }
        let rawPtr = bytes.baseAddress!.advanced(by: byteOffset)
        if Int(bitPattern: rawPtr) & 1 == 0 {
            let int16Ptr = rawPtr.assumingMemoryBound(to: Int16.self)
            var scale = pcmScale
            vDSP_vflt16(int16Ptr, 1, output, 1, vDSP_Length(frameCount))
            vDSP_vsmul(output, 1, &scale, output, 1, vDSP_Length(frameCount))
            var sumSquares: Float = 0
            vDSP_svesq(output, 1, &sumSquares, vDSP_Length(frameCount))
            return Double(sumSquares)
        }
        var sumSquares = 0.0
        for i in 0..<frameCount {
            let bits = bytes.loadUnaligned(fromByteOffset: byteOffset + i * 2, as: Int16.self)
            let value = Float(Int16(littleEndian: bits)) * pcmScale
            output[i] = value
            sumSquares += Double(value) * Double(value)
        }
        return sumSquares
    }

    /// Computes RMS of native Int16 samples normalized to [-1, 1].
    static func rms(_ samples: UnsafeBufferPointer<Int16>) -> Double {
        guard let base = samples.baseAddress, !samples.isEmpty else { return 0 }
        let count = samples.count
        let sumSquares: Float = withUnsafeTemporaryAllocation(of: Float.self, capacity: count) { scratch in
            guard let scratchBase = scratch.baseAddress else { return 0 }
            vDSP_vflt16(base, 1, scratchBase, 1, vDSP_Length(count))
            var scale = pcmScale
            vDSP_vsmul(scratchBase, 1, &scale, scratchBase, 1, vDSP_Length(count))
            var sq: Float = 0
            vDSP_svesq(scratchBase, 1, &sq, vDSP_Length(count))
            return sq
        }
        return (Double(sumSquares) / Double(count)).squareRoot()
    }

    /// Quantizes normalized Float32 samples into Int16 matching `Int16(clamping: Int((clamped * 32768).rounded()))`.
    static func quantize(_ samples: UnsafeBufferPointer<Float>, into destination: UnsafeMutablePointer<Int16>) {
        guard let base = samples.baseAddress, !samples.isEmpty else { return }
        let count = samples.count
        withUnsafeTemporaryAllocation(of: Float.self, capacity: count) { scratch in
            guard let tmp = scratch.baseAddress else { return }
            var scale = pcmInverseScale
            vDSP_vsmul(base, 1, &scale, tmp, 1, vDSP_Length(count))
            for i in 0..<count where !tmp[i].isFinite {
                tmp[i] = 0
            }
            var low = minPCMFloat
            var high = maxPCMFloat
            vDSP_vclip(tmp, 1, &low, &high, tmp, 1, vDSP_Length(count))
            vDSP_vfixr16(tmp, 1, destination, 1, vDSP_Length(count))
        }
    }
}
