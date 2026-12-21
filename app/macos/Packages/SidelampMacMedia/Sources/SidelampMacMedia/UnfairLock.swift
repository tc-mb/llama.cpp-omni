import os

/// Minimal heap-allocated `os_unfair_lock` wrapper safe for Swift 6 ownership rules and RT audio threads.
final class UnfairLock: @unchecked Sendable {
    private let lockPtr: UnsafeMutablePointer<os_unfair_lock_s>

    init() {
        lockPtr = UnsafeMutablePointer<os_unfair_lock_s>.allocate(capacity: 1)
        lockPtr.initialize(to: os_unfair_lock_s())
    }

    deinit {
        lockPtr.deinitialize(count: 1)
        lockPtr.deallocate()
    }

    @inline(__always)
    func withLock<R>(_ body: () throws -> R) rethrows -> R {
        os_unfair_lock_lock(lockPtr)
        defer { os_unfair_lock_unlock(lockPtr) }
        return try body()
    }
}
