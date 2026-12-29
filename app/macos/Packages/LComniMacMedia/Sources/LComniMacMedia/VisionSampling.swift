public struct VisionSampling: Sendable, Equatable {
    public static let intervals = [1, 2, 5]
    public static let edges = [1280, 960, 640]
    public let seconds: Int
    public let edge: Int

    public init(seconds: Int = 1, edge: Int = 1280) {
        self.seconds = Self.intervals.contains(seconds) ? seconds : 1
        self.edge = Self.edges.contains(edge) ? edge : 1280
    }
}
