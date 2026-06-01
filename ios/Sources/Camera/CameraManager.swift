import AVFoundation
import CoreImage
import UIKit

/// Owns the capture session AND the preview layer, so rotation is managed in one
/// place via iOS 17's RotationCoordinator. This keeps the preview, the analysis
/// buffer, and the captured still all upright relative to the horizon — which is
/// what makes recognition work in BOTH portrait and landscape.
final class CameraManager: NSObject, ObservableObject {
    @Published var isAuthorized = false
    @Published var isRunning = false

    let session = AVCaptureSession()
    let previewLayer = AVCaptureVideoPreviewLayer()

    private let videoOutput = AVCaptureVideoDataOutput()
    private let photoOutput = AVCapturePhotoOutput()
    private let sessionQueue = DispatchQueue(label: "camera.session")
    private let context = CIContext()
    private var photoCompletion: ((UIImage) -> Void)?
    private var rotationCoordinator: AVCaptureDevice.RotationCoordinator?
    private var rotationObservers: [NSKeyValueObservation] = []

    var onFrame: ((CVPixelBuffer) -> Void)?
    private var captureRequest: ((UIImage) -> Void)?

    // Multi-frame burst of FULL-RESOLUTION photos for consensus recognition.
    private var burstImages: [UIImage] = []
    private var burstTarget = 0
    private var burstCompletion: (([UIImage]) -> Void)?
    private var inBurst = false

    static var isSimulator: Bool {
        #if targetEnvironment(simulator)
        return true
        #else
        return false
        #endif
    }

    func requestAccessAndConfigure() {
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            DispatchQueue.main.async { self?.isAuthorized = granted }
            guard granted else { return }
            self?.configure()
        }
    }

    private func configure() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.session.beginConfiguration()
            self.session.sessionPreset = .hd1920x1080

            guard let device = AVCaptureDevice.default(.builtInWideAngleCamera,
                                                       for: .video, position: .back),
                  let input = try? AVCaptureDeviceInput(device: device),
                  self.session.canAddInput(input) else {
                self.session.commitConfiguration(); return
            }
            self.session.addInput(input)

            // Force luma-bearing YUV so the analyzer can read plane 0 after rotation.
            self.videoOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String:
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            ]
            self.videoOutput.alwaysDiscardsLateVideoFrames = true
            self.videoOutput.setSampleBufferDelegate(self, queue: DispatchQueue(label: "camera.frames"))
            if self.session.canAddOutput(self.videoOutput) {
                self.session.addOutput(self.videoOutput)
            }
            // Full-resolution still capture for the actual recognition image.
            if self.session.canAddOutput(self.photoOutput) {
                self.session.addOutput(self.photoOutput)
                self.photoOutput.maxPhotoQualityPrioritization = .quality
                // Request the sensor's full resolution (else photos default small).
                if let maxDim = device.activeFormat.supportedMaxPhotoDimensions.last {
                    self.photoOutput.maxPhotoDimensions = maxDim
                }
            }

            // Continuous autofocus on the page for sharp captures.
            if (try? device.lockForConfiguration()) != nil {
                if device.isFocusModeSupported(.continuousAutoFocus) {
                    device.focusMode = .continuousAutoFocus
                }
                device.unlockForConfiguration()
            }

            self.session.commitConfiguration()

            DispatchQueue.main.async {
                self.previewLayer.session = self.session
                self.previewLayer.videoGravity = .resizeAspectFill
                self.setupRotation(device: device)
            }
        }
    }

    // MARK: - Rotation (portrait + landscape, horizon-aware)
    private func setupRotation(device: AVCaptureDevice) {
        let coord = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: previewLayer)
        rotationCoordinator = coord
        applyPreviewRotation()
        applyCaptureRotation()
        rotationObservers = [
            coord.observe(\.videoRotationAngleForHorizonLevelPreview, options: [.new]) { [weak self] _, _ in
                DispatchQueue.main.async { self?.applyPreviewRotation() }
            },
            coord.observe(\.videoRotationAngleForHorizonLevelCapture, options: [.new]) { [weak self] _, _ in
                self?.sessionQueue.async { self?.applyCaptureRotation() }
            },
        ]
    }

    private func applyPreviewRotation() {
        guard let coord = rotationCoordinator, let conn = previewLayer.connection else { return }
        let a = coord.videoRotationAngleForHorizonLevelPreview
        if conn.isVideoRotationAngleSupported(a) { conn.videoRotationAngle = a }
    }

    private func applyCaptureRotation() {
        guard let coord = rotationCoordinator,
              let conn = videoOutput.connection(with: .video) else { return }
        let a = coord.videoRotationAngleForHorizonLevelCapture
        if conn.isVideoRotationAngleSupported(a) { conn.videoRotationAngle = a }
    }

    // MARK: - Run control
    func start() {
        guard !Self.isSimulator else { return }
        sessionQueue.async { [weak self] in
            guard let self, !self.session.isRunning else { return }
            self.session.startRunning()
            DispatchQueue.main.async { self.isRunning = true }
        }
    }

    func stop() {
        sessionQueue.async { [weak self] in
            guard let self, self.session.isRunning else { return }
            self.session.stopRunning()
            DispatchQueue.main.async { self.isRunning = false }
        }
    }

    /// Capture a high-resolution still for recognition. Falls back to a video
    /// frame if the photo pipeline isn't ready.
    /// Capture `count` FULL-RESOLUTION photos in sequence for multi-frame consensus.
    /// The small natural delay between shots gives slight motion (good for moiré).
    func captureBurst(count: Int, completion: @escaping ([UIImage]) -> Void) {
        guard !Self.isSimulator, photoOutput.connection(with: .video) != nil else {
            completion([]); return
        }
        burstImages = []
        burstTarget = count
        burstCompletion = completion
        inBurst = true
        shootBurstPhoto()
    }

    private func shootBurstPhoto() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if let conn = self.photoOutput.connection(with: .video),
               let coord = self.rotationCoordinator {
                let a = coord.videoRotationAngleForHorizonLevelCapture
                if conn.isVideoRotationAngleSupported(a) { conn.videoRotationAngle = a }
            }
            let settings = AVCapturePhotoSettings()
            settings.photoQualityPrioritization = .quality
            settings.maxPhotoDimensions = self.photoOutput.maxPhotoDimensions
            self.photoOutput.capturePhoto(with: settings, delegate: self)
        }
    }

    func capture(_ completion: @escaping (UIImage) -> Void) {
        guard !Self.isSimulator, photoOutput.connection(with: .video) != nil else {
            captureRequest = completion
            return
        }
        photoCompletion = completion
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if let conn = self.photoOutput.connection(with: .video),
               let coord = self.rotationCoordinator {
                let a = coord.videoRotationAngleForHorizonLevelCapture
                if conn.isVideoRotationAngleSupported(a) { conn.videoRotationAngle = a }
            }
            let settings = AVCapturePhotoSettings()
            settings.photoQualityPrioritization = .quality
            settings.maxPhotoDimensions = self.photoOutput.maxPhotoDimensions
            self.photoOutput.capturePhoto(with: settings, delegate: self)
        }
    }
}

extension CameraManager: AVCapturePhotoCaptureDelegate {
    func photoOutput(_ output: AVCapturePhotoOutput,
                     didFinishProcessingPhoto photo: AVCapturePhoto,
                     error: Error?) {
        let image = photo.fileDataRepresentation().flatMap { UIImage(data: $0) }

        if inBurst {
            if let image { burstImages.append(image) }
            if burstImages.count >= burstTarget {
                inBurst = false
                let done = burstCompletion; let imgs = burstImages
                burstCompletion = nil; burstImages = []
                DispatchQueue.main.async { done?(imgs) }
            } else {
                shootBurstPhoto()
            }
            return
        }

        guard let completion = photoCompletion else { return }
        photoCompletion = nil
        if let image {
            DispatchQueue.main.async { completion(image) }
        } else {
            DispatchQueue.main.async { [weak self] in self?.captureRequest = completion }
        }
    }
}

extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        onFrame?(pixelBuffer)

        if let request = captureRequest {
            captureRequest = nil
            if let img = image(from: pixelBuffer) {
                DispatchQueue.main.async { request(img) }
            }
        }
    }

    private func image(from pixelBuffer: CVPixelBuffer) -> UIImage? {
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        guard let cg = context.createCGImage(ciImage, from: ciImage.extent) else { return nil }
        return UIImage(cgImage: cg)
    }
}
