import CoreMotion
import Foundation

/// Tracks device motion (gyro + attitude) so the camera can:
///  - shoot each burst frame only when the phone is steady (sharp, not blurred)
///  - tag each frame with the angle (attitude) it was captured at, so multi-frame
///    fusion knows "which angle is which".
final class MotionTracker {
    private let manager = CMMotionManager()
    private(set) var rotationRateMagnitude: Double = 0   // rad/s; low = steady
    private(set) var roll: Double = 0
    private(set) var pitch: Double = 0
    private(set) var yaw: Double = 0

    /// Considered steady enough for a sharp shot.
    var isSteady: Bool { rotationRateMagnitude < 0.35 }

    func start() {
        guard manager.isDeviceMotionAvailable, !manager.isDeviceMotionActive else { return }
        manager.deviceMotionUpdateInterval = 1.0 / 50.0
        manager.startDeviceMotionUpdates(to: .main) { [weak self] motion, _ in
            guard let self, let m = motion else { return }
            let r = m.rotationRate
            self.rotationRateMagnitude = (r.x * r.x + r.y * r.y + r.z * r.z).squareRoot()
            self.roll = m.attitude.roll
            self.pitch = m.attitude.pitch
            self.yaw = m.attitude.yaw
        }
    }

    func stop() {
        if manager.isDeviceMotionActive { manager.stopDeviceMotionUpdates() }
    }

    /// Snapshot of the current angle, e.g. to tag a captured frame.
    var attitude: (roll: Double, pitch: Double, yaw: Double) { (roll, pitch, yaw) }
}
