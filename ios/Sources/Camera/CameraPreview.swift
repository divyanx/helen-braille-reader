import SwiftUI
import AVFoundation

/// Hosts the CameraManager's preview layer and draws the detected document
/// outline on top. Coordinate conversion goes through that same layer, so the
/// outline matches what the camera shows in any orientation.
struct CameraPreview: UIViewRepresentable {
    let manager: CameraManager
    var docBox: CGRect?

    func makeUIView(context: Context) -> PreviewHostView {
        let view = PreviewHostView()
        view.attach(manager.previewLayer)
        return view
    }

    func updateUIView(_ uiView: PreviewHostView, context: Context) {
        uiView.update(docBox: docBox)
    }

    final class PreviewHostView: UIView {
        private weak var preview: AVCaptureVideoPreviewLayer?
        private let outline = CAShapeLayer()

        func attach(_ layer: AVCaptureVideoPreviewLayer) {
            preview = layer
            layer.frame = bounds
            self.layer.addSublayer(layer)
            outline.fillColor = UIColor.clear.cgColor
            outline.strokeColor = UIColor.systemGreen.cgColor
            outline.lineWidth = 4
            outline.lineJoin = .round
            self.layer.addSublayer(outline)
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            preview?.frame = bounds
        }

        func update(docBox: CGRect?) {
            guard let preview, let bb = docBox else { outline.path = nil; return }
            let metadataRect = CGRect(x: bb.minX, y: 1 - bb.maxY,
                                      width: bb.width, height: bb.height)
            let rect = preview.layerRectConverted(fromMetadataOutputRect: metadataRect)
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            outline.path = UIBezierPath(roundedRect: rect, cornerRadius: 8).cgPath
            CATransaction.commit()
        }
    }
}
