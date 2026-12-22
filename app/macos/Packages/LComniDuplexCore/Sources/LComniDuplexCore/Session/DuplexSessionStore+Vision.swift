import Foundation

extension DuplexSessionStore {
    /// Push to talk keeps a share open between holds; frames still pair only with held speech.
    public var canShareVision: Bool {
        live.lifecycle == .active && (live.usesPushToListen || isMicListening)
            && !live.liveClosing && !live.isTerminating && !live.isScreenLocked && !reminders.isAppLocked
            && !live.isYieldedForAudioContention && !isBatteryCritical
            && live.currentPressure != .serious && live.currentPressure != .critical
    }

    private var isMicListening: Bool { live.micOn && live.hardwareCapture.micCapturing }

    public func stopVisionSharing() {
        guard live.visionChannel.isSendingFrames else { return }
        live.visionChannel = .off
        discardChannelFrames()
        onVisionStopped?()
    }

    public func setVisionChannel(_ channel: LiveVisionChannel) throws {
        if channel.isSendingFrames {
            let capability: RuntimeCapability = channel == .screen ? .screenSharing : .visionStillFrame
            guard modelSlot.capabilities.allows(capability) else { throw StoreActionRejection.capabilityUnavailable(capability) }
            let toolChannel: LocalToolChannel = channel == .screen ? .screen : .camera
            guard isToolChannelEnabled(toolChannel), live.currentPressure != .serious,
                  channel != .camera || live.cameraBorrow == nil else { throw StoreActionRejection.invalidState }
        }
        // A push-to-talk call opens its capture graph on the first hold; sharing needs it running.
        if channel.isSendingFrames, live.lifecycle == .active, !liveCaptureStarted { try startLiveAudioCapture() }
        let previous = live.visionChannel
        if channel == .camera, live.presenceDesired {
            try? setPresenceSensingEnabled(false)
        }
        if channel != previous { stopVisionSharing() }
        live.visionChannel = channel
        if previous == .camera && channel != .camera {
            reconcileCameraPresence()
        }
    }

    public func updateVisionFrame(_ jpeg: Data, from channel: LiveVisionChannel) {
        guard canShareVision, isMicListening, channel == live.visionChannel, isSendingVisionFrames,
              !jpeg.isEmpty, jpeg.count <= 4 * 1024 * 1024 else { return }
        // A backlogged audio unit must not retain a superseded continuous frame.
        discardChannelFrames()
        live.pendingImageJPEG = jpeg
    }

    func discardChannelFrames() {
        live.frameRevision &+= 1
        live.pendingImageJPEG = nil
        for index in live.captured.indices where live.captured[index].frameRevision != nil {
            live.captured[index].image = nil
        }
    }

    var isSendingVisionFrames: Bool {
        switch live.visionChannel {
        case .screen: live.hardwareCapture.screenSending && modelSlot.capabilities.allows(.screenSharing)
        case .camera: live.hardwareCapture.cameraSending && modelSlot.capabilities.allows(.visionStillFrame)
        case .off, .previewOnly: false
        }
    }

    public func setVisionEnabled(_ enabled: Bool) async throws {
        if enabled { try requireVisionCapability() }
        try await runtime.setVisionEnabled(enabled)
    }

    public func setVisionTier(_ tier: VisionTier, stride: Int? = nil) async throws {
        if tier != .audioOnly { try requireVisionCapability() }
        guard stride.map({ $0 > 0 }) ?? true else { throw StoreActionRejection.invalidState }
        try await runtime.setVisionTier(tier, stride: stride)
        if tier == .audioOnly, live.pendingDirectUnit?.imageJPEG != nil {
            live.pendingDirectUnit = nil
            scheduleInputPush()
        }
    }

    public func setVisionPolicy(_ policy: VisionPolicyConfig) async throws {
        try requireVisionCapability()
        guard policy.throttledStride > 0 else { throw StoreActionRejection.invalidState }
        try await runtime.setVisionPolicy(policy)
    }

    private func requireVisionCapability() throws {
        guard modelSlot.capabilities.allows(.visionStillFrame) || modelSlot.capabilities.allows(.screenSharing) else {
            throw StoreActionRejection.capabilityUnavailable(.visionStillFrame)
        }
    }
}
