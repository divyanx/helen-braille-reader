import SwiftUI

/// Draws the captured page with an Apple-Intelligence-style reveal: an overall
/// glowing gradient box around the Braille region, and each recognized cell
/// outlined in a colour swept along a blue→purple→pink→orange gradient.
struct BrailleOverlayView: View {
    let image: UIImage
    let cells: [Cell]
    var orientation: Int = 0   // degrees the backend rotated to upright

    private var displayImage: UIImage { image.rotatedClockwise(orientation) }

    var body: some View {
        Image(uiImage: displayImage)
            .resizable()
            .aspectRatio(contentMode: .fit)   // view bounds hug the image (no letterbox)
            .overlay(
                // (cell/region boxes removed — show the clean captured page)
                EmptyView()
            )
            .clipShape(RoundedRectangle(cornerRadius: 14))
            .accessibilityHidden(true)   // decorative; the text is read separately
    }

    private func rect(_ bbox: [Double], _ size: CGSize) -> CGRect {
        CGRect(x: bbox[0] * size.width, y: bbox[1] * size.height,
               width: bbox[2] * size.width, height: bbox[3] * size.height)
    }

    private func drawRegion(_ ctx: GraphicsContext, _ size: CGSize) {
        var minX = 1.0, minY = 1.0, maxX = 0.0, maxY = 0.0
        for c in cells {
            minX = min(minX, c.bbox[0]); minY = min(minY, c.bbox[1])
            maxX = max(maxX, c.bbox[0] + c.bbox[2]); maxY = max(maxY, c.bbox[1] + c.bbox[3])
        }
        let pad = 0.012
        let r = CGRect(x: (minX - pad) * size.width, y: (minY - pad) * size.height,
                       width: (maxX - minX + 2 * pad) * size.width,
                       height: (maxY - minY + 2 * pad) * size.height)
        let path = Path(roundedRect: r, cornerRadius: 16)
        let shading = GraphicsContext.Shading.linearGradient(
            Gradient(colors: Self.aiStops),
            startPoint: CGPoint(x: r.minX, y: r.minY),
            endPoint: CGPoint(x: r.maxX, y: r.maxY))
        // soft outer glow
        var glow = ctx
        glow.addFilter(.blur(radius: 6))
        glow.stroke(path, with: shading, lineWidth: 6)
        ctx.stroke(path, with: shading, style: StrokeStyle(lineWidth: 2.5))
    }

    private func drawCells(_ ctx: GraphicsContext, _ size: CGSize) {
        let n = max(cells.count - 1, 1)
        for (i, cell) in cells.enumerated() {
            let r = rect(cell.bbox, size).insetBy(dx: -2, dy: -2)
            let color = Self.gradientColor(CGFloat(i) / CGFloat(n))
            let path = Path(roundedRect: r, cornerRadius: 4)
            // translucent glow fill + crisp stroke => vivid highlight on any page
            ctx.fill(path, with: .color(color.opacity(0.28)))
            ctx.stroke(path, with: .color(color.opacity(0.95)),
                       lineWidth: max(1.4, r.width * 0.08))
        }
    }

    // Apple-Intelligence-ish palette.
    static let aiStops: [Color] = [
        Color(red: 0.00, green: 0.48, blue: 1.00),  // blue
        Color(red: 0.45, green: 0.34, blue: 0.95),  // indigo
        Color(red: 0.69, green: 0.32, blue: 0.87),  // purple
        Color(red: 1.00, green: 0.40, blue: 0.78),  // pink
        Color(red: 1.00, green: 0.58, blue: 0.20),  // orange
    ]

    // (palette helpers below)

    /// Interpolate along the AI palette by fraction 0…1.
    static func gradientColor(_ t: CGFloat) -> Color {
        let stops = aiStops
        let scaled = max(0, min(1, t)) * CGFloat(stops.count - 1)
        let i = min(Int(scaled), stops.count - 2)
        let f = scaled - CGFloat(i)
        let a = UIColor(stops[i]), b = UIColor(stops[i + 1])
        var ar: CGFloat = 0, ag: CGFloat = 0, ab: CGFloat = 0, aa: CGFloat = 0
        var br: CGFloat = 0, bg: CGFloat = 0, bb: CGFloat = 0, ba: CGFloat = 0
        a.getRed(&ar, green: &ag, blue: &ab, alpha: &aa)
        b.getRed(&br, green: &bg, blue: &bb, alpha: &ba)
        return Color(red: Double(ar + (br - ar) * f),
                     green: Double(ag + (bg - ag) * f),
                     blue: Double(ab + (bb - ab) * f))
    }
}

extension UIImage {
    /// Rotate the pixels clockwise by 0/90/180/270 degrees (returns upright image).
    func rotatedClockwise(_ degrees: Int) -> UIImage {
        let d = ((degrees % 360) + 360) % 360
        guard d != 0, let cg = cgImage else { return self }
        let radians = CGFloat(d) * .pi / 180
        let swap = (d == 90 || d == 270)
        let newSize = swap ? CGSize(width: size.height, height: size.width) : size
        let renderer = UIGraphicsImageRenderer(size: newSize)
        return renderer.image { ctx in
            let c = ctx.cgContext
            c.translateBy(x: newSize.width / 2, y: newSize.height / 2)
            c.rotate(by: radians)
            c.scaleBy(x: 1, y: -1)   // flip for CG coordinate space
            c.draw(cg, in: CGRect(x: -size.width / 2, y: -size.height / 2,
                                  width: size.width, height: size.height))
        }
    }
}
