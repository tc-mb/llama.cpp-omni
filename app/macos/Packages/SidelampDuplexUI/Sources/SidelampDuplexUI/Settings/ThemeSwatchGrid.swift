import SidelampDesign
import SwiftUI

/// Orthogonal visual picker: 3 Surfaces (Native / Xuan Paper / Lab) × 4 Model Accents (Celadon / Indigo / Wisteria / Cerulean).
public struct ThemeSwatchGrid: View {
    @Binding private var surfaceID: String
    @Binding private var accentID: String

    public init(surfaceID: Binding<String>, accentID: Binding<String>) {
        _surfaceID = surfaceID
        _accentID = accentID
    }

    public var body: some View {
        let currentSurface = SurfaceCatalog.resolve(surfaceID)
        let currentAccent = ModelAccentCatalog.resolve(accentID)

        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 8) {
                Text(L("界面表面"))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 12), count: 3), spacing: 12) {
                    ForEach(SurfaceCatalog.all) { surface in
                        let palette = SidelampThemePalette(surfaceTheme: surface, modelAccent: currentAccent)
                        let isSelected = surface.id == currentSurface.id
                        Button { surfaceID = surface.id } label: {
                            VStack(alignment: .leading, spacing: 7) {
                                ZStack(alignment: .topLeading) {
                                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                                        .fill(surface.surfaces == .theme ? palette.surface : Color(nsColor: .textBackgroundColor))
                                    VStack(alignment: .leading, spacing: 5) {
                                        Capsule().fill(palette.jade).frame(width: 34, height: 5)
                                        Capsule().fill(palette.ink2).frame(width: 52, height: 4)
                                        HStack {
                                            Spacer(minLength: 0)
                                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                                .fill(palette.userBubble)
                                                .frame(width: 42, height: 14)
                                        }
                                    }
                                    .padding(10)
                                }
                                .frame(height: 60)
                                .overlay {
                                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                                        .strokeBorder(isSelected ? palette.jade : palette.line, lineWidth: isSelected ? 1.5 : 1)
                                }

                                HStack(spacing: 5) {
                                    Text(surface.name)
                                        .font(.subheadline.weight(isSelected ? .semibold : .regular))
                                        .foregroundStyle(Color.primary)
                                    // One quiet descriptor per surface; the model accent stays on model elements only.
                                    if let note = Self.surfaceNote(surface.id) {
                                        Text(note)
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                    }
                                    Spacer(minLength: 0)
                                    if isSelected {
                                        Image(systemName: "checkmark.circle.fill")
                                            .foregroundStyle(palette.jade)
                                    }
                                }
                            }
                            .padding(4)
                            .sidelampHoverHighlight(cornerRadius: 11)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }

            VStack(alignment: .leading, spacing: 8) {
                Text(L("模型强调色（独立于系统强调色，避开朱砂采集信号）"))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 10), count: 4), spacing: 10) {
                    ForEach(ModelAccentCatalog.all) { accent in
                        let palette = SidelampThemePalette(surfaceTheme: currentSurface, modelAccent: accent)
                        let isSelected = accent.id == currentAccent.id
                        Button { accentID = accent.id } label: {
                            HStack(spacing: 7) {
                                Circle()
                                    .fill(palette.jadeFill)
                                    .frame(width: 14, height: 14)
                                    .overlay {
                                        if isSelected {
                                            Image(systemName: "checkmark")
                                                .font(.system(size: 8, weight: .bold))
                                                .foregroundStyle(palette.onJade)
                                        }
                                    }
                                Text(accent.name)
                                    .font(.callout.weight(isSelected ? .semibold : .regular))
                                    .foregroundStyle(Color.primary)
                                Spacer(minLength: 0)
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 7)
                            .sidelampCard(
                                cornerRadius: 9,
                                fill: isSelected ? palette.jadeSoft : palette.raised,
                                borderColor: isSelected ? palette.jade.opacity(0.6) : palette.line
                            )
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
    }

    private static func surfaceNote(_ id: String) -> LocalizedStringResource? {
        switch id {
        case SurfaceCatalog.defaultID: L("默认")
        case "xuan": L("护眼暖纸")
        case "lab": L("冷调石墨")
        default: nil
        }
    }
}

#if DEBUG
#Preview("主题选择", traits: .sizeThatFitsLayout) {
    @Previewable @State var surfaceID = SurfaceCatalog.defaultID
    @Previewable @State var accentID = ModelAccentCatalog.defaultID
    ThemeSwatchGrid(surfaceID: $surfaceID, accentID: $accentID)
        .sidelampTheme(surfaceID: surfaceID, accentID: accentID, appearance: .system)
        .padding()
}
#endif
