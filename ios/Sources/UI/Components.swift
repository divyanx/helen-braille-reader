import SwiftUI

/// The Helen brand gradient, reused across hero elements.
extension LinearGradient {
    static let brand = LinearGradient(
        colors: [Color(red: 0.04, green: 0.35, blue: 1.0),
                 Color(red: 0.45, green: 0.30, blue: 0.92),
                 Color(red: 1.0, green: 0.35, blue: 0.66),
                 Color(red: 1.0, green: 0.58, blue: 0.24)],
        startPoint: .topLeading, endPoint: .bottomTrailing)
}

/// The braille-cell logo (matches the app icon), drawn in SwiftUI.
struct BrailleLogo: View {
    var size: CGFloat = 64
    var body: some View {
        let r = size * 0.13
        let colGap = size * 0.34
        let rowGap = size * 0.27
        ZStack {
            RoundedRectangle(cornerRadius: size * 0.22, style: .continuous)
                .fill(LinearGradient.brand)
            ForEach(0..<6, id: \.self) { i in
                let col = i < 3 ? -1.0 : 1.0
                let row = Double(i % 3) - 1.0
                Circle().fill(.white)
                    .frame(width: r * 2, height: r * 2)
                    .offset(x: col * colGap / 2, y: row * rowGap)
            }
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}

/// A tappable action card: icon, title, subtitle. Large and accessible.
struct ActionCard: View {
    let title: String
    let subtitle: String
    let systemImage: String
    var prominent: Bool = false

    var body: some View {
        HStack(spacing: 16) {
            Image(systemName: systemImage)
                .font(.title2.weight(.semibold))
                .frame(width: 44, height: 44)
                .foregroundStyle(prominent ? AnyShapeStyle(.white) : AnyShapeStyle(LinearGradient.brand))
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.headline)
                    .foregroundStyle(prominent ? .white : .primary)
                Text(subtitle).font(.subheadline)
                    .foregroundStyle(prominent ? .white.opacity(0.9) : .secondary)
                    .multilineTextAlignment(.leading)
            }
            Spacer(minLength: 0)
            Image(systemName: "chevron.right")
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(prominent ? AnyShapeStyle(.white.opacity(0.8)) : AnyShapeStyle(.tertiary))
        }
        .padding(18)
        .frame(maxWidth: .infinity, minHeight: 76, alignment: .leading)
        .background {
            if prominent {
                RoundedRectangle(cornerRadius: 20, style: .continuous).fill(LinearGradient.brand)
            } else {
                RoundedRectangle(cornerRadius: 20, style: .continuous).fill(Color(.secondarySystemBackground))
            }
        }
        .contentShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
        .accessibilityHint(subtitle)
        .accessibilityAddTraits(.isButton)
    }
}

/// A consistent section card wrapper.
struct Card<Content: View>: View {
    @ViewBuilder var content: Content
    var body: some View {
        content
            .padding(18)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 20, style: .continuous)
                .fill(Color(.secondarySystemBackground)))
    }
}
