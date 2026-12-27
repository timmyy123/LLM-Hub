import SwiftUI

// MARK: - PremiumScreen

/// The Premium purchase sheet in the app's Apollo look: the liquid background, the features on Liquid Glass with their
/// Home card colours, and glass buttons in the app's accent (material before iOS 26).
struct PremiumScreen: View {
    @EnvironmentObject var settings: AppSettings
    @StateObject private var purchases = PurchaseManager.shared
    @Environment(\.dismiss) private var dismiss
    /// A wide window (iPhone Duo unfolded, iPad): the features in a grid and the buttons in one row, so it all fits.
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    private var isWide: Bool { horizontalSizeClass == .regular }
    /// The window's width: three feature columns only where they have room (Duo unfolded sideways, iPad), two when
    /// it is held upright.
    @State private var windowWidth: CGFloat = 0
    private var featureColumns: Int { windowWidth >= 880 ? 3 : 2 }
    private var contentMaxWidth: CGFloat { isWide ? 980 : 560 }

    @State private var isRestoring = false
    @State private var restoreMessage: String? = nil
    @State private var showPurchaseErrorAlert = false

    /// A feature as on its Home card (HomeScreen.swift): icon, gradient, name and description.
    private struct Feature: Identifiable {
        let icon: String
        let gradient: [Color]
        let titleKey: String
        var descriptionKey: String? = nil
        var id: String { titleKey }
    }

    /// Rows that are not a Home card use the app's accent.
    private static let accentGradient = [ApolloPalette.accentSoft, ApolloPalette.accentMuted]

    private static let features: [Feature] = [
        Feature(icon: "chevron.left.slash.chevron.right", gradient: [Color(hex: "a8bcff"), Color(hex: "5f76be")], titleKey: "feature_vibe_coder", descriptionKey: "feature_vibe_coder_desc"),
        Feature(icon: "paintpalette.fill", gradient: [Color(hex: "9cc3ff"), Color(hex: "5b86d2")], titleKey: "feature_image_generator", descriptionKey: "feature_image_generator_desc"),
        Feature(icon: "eraser.fill", gradient: [Color(hex: "ffc7a8"), Color(hex: "e0786a")], titleKey: "feature_image_inpainting", descriptionKey: "feature_image_inpainting_desc"),
        Feature(icon: "person.and.background.dotted", gradient: [Color(hex: "a8e6cf"), Color(hex: "3fa58a")], titleKey: "feature_bg_removal", descriptionKey: "feature_bg_removal_desc"),
        Feature(icon: "video.fill", gradient: [Color(hex: "ff99c8"), Color(hex: "fc4b93")], titleKey: "feature_video_generator", descriptionKey: "feature_video_generator_desc"),
        Feature(icon: "music.note", gradient: [Color(hex: "ff9a9e"), Color(hex: "fecfef")], titleKey: "feature_music_generator", descriptionKey: "feature_music_generator_desc"),
        Feature(icon: "waveform.circle.fill", gradient: [Color(hex: "89d3f7"), Color(hex: "3a68cc")], titleKey: "feature_vibevoice", descriptionKey: "feature_vibevoice_desc"),
        Feature(icon: "camera.viewfinder", gradient: [Color(hex: "9be7c4"), Color(hex: "2f8f83")], titleKey: "feature_live_camera", descriptionKey: "feature_live_camera_desc"),
        Feature(icon: "cpu.fill", gradient: [Color(hex: "a78bfa"), Color(hex: "ec4899")], titleKey: "feature_agent", descriptionKey: "feature_agent_desc"),
        Feature(icon: "square.and.arrow.down.fill", gradient: accentGradient, titleKey: "premium_feature_import_models"),
        Feature(icon: "arrow.up.forward.app.fill", gradient: accentGradient, titleKey: "open_at_launch", descriptionKey: "open_at_launch_desc"),
        Feature(icon: "clock.arrow.circlepath", gradient: accentGradient, titleKey: "premium_feature_future"),
    ]

    var body: some View {
        NavigationStack {
            ZStack {
                ApolloLiquidBackground()
                    .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { windowWidth = $0 }

                VStack(spacing: 0) {
                ScrollView {
                    VStack(spacing: 24) {
                        header
                        // Premium users see the same list as what their Premium unlocks.
                        featureList
                        if purchases.isPremium {
                            Button { dismiss() } label: {
                                Text(settings.localized("close"))
                                    .font(.headline)
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 14)
                            }
                            .buttonStyle(.plain)
                            .premiumGlassButton(prominent: true)
                        }
                    }
                    .padding(.horizontal, 20)
                    .padding(.bottom, 24)
                    .frame(maxWidth: contentMaxWidth)
                    .frame(maxWidth: .infinity)
                }
                .apolloTopScrollEdgeFade()

                // Below the list, not over it: the list never shows through the buttons.
                if !purchases.isPremium { purchaseBar }
                }
            }
            .navigationBarTitleDisplayMode(.inline)
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button { dismiss() } label: {
                        Image(systemName: "xmark")
                    }
                    .accessibilityLabel(settings.localized("close"))
                }
            }
        }
        .task {
            if purchases.product == nil {
                await purchases.loadProduct()
            }
        }
        .alert(restoreMessage ?? "", isPresented: Binding(
            get: { restoreMessage != nil },
            set: { if !$0 { restoreMessage = nil } }
        )) {
            Button(settings.localized("ok")) { restoreMessage = nil }
        }
        .alert(settings.localized("premium_purchase_failed"), isPresented: $showPurchaseErrorAlert) {
            Button(settings.localized("ok")) {}
        }
    }

    // MARK: - Header

    @ViewBuilder
    private var header: some View {
        if isWide {
            HStack(spacing: 16) {
                // Premium users see only the list of what Premium includes: no crown.
                if !purchases.isPremium { headerIcon(size: 56) }
                VStack(alignment: .leading, spacing: 4) {
                    headerTitle
                    headerSubtitle
                }
                Spacer(minLength: 0)
            }
        } else {
            VStack(spacing: 10) {
                if !purchases.isPremium { headerIcon(size: 72).padding(.bottom, 6) }
                headerTitle.multilineTextAlignment(.center)
                headerSubtitle.multilineTextAlignment(.center)
            }
            .padding(.top, 8)
        }
    }

    private func headerIcon(size: CGFloat) -> some View {
        RoundedRectangle(cornerRadius: size * 0.28, style: .continuous)
            .fill(LinearGradient(colors: Self.accentGradient, startPoint: .topLeading, endPoint: .bottomTrailing))
            .frame(width: size, height: size)
            .overlay {
                Image(systemName: "crown.fill")
                    .font(.system(size: size * 0.44, weight: .semibold))
                    .foregroundStyle(.white)
            }
    }

    private var headerTitle: some View {
        Text(settings.localized(purchases.isPremium ? "premium_active_title" : "premium_title"))
            .font(.title2.bold())
            .foregroundStyle(.white)
    }

    private var headerSubtitle: some View {
        Text(settings.localized(purchases.isPremium ? "premium_active_subtitle" : "premium_subtitle"))
            .font(.subheadline)
            .foregroundStyle(.white.opacity(0.7))
    }

    // MARK: - Features

    @ViewBuilder
    private var featureList: some View {
        if isWide {
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 12, alignment: .top), count: featureColumns), spacing: 12) {
                ForEach(Self.features) { feature in
                    featureRow(feature)
                        .frame(maxWidth: .infinity, minHeight: 64, alignment: .leading)
                        .premiumGlassCard(cornerRadius: 18)
                }
            }
        } else {
            featureColumn
        }
    }

    private var featureColumn: some View {
        VStack(spacing: 0) {
            ForEach(Array(Self.features.enumerated()), id: \.element.id) { index, feature in
                if index > 0 {
                    Divider()
                        .overlay(Color.white.opacity(0.08))
                        .padding(.leading, 62)
                }
                featureRow(feature)
            }
        }
        .padding(.vertical, 6)
        .premiumGlassCard()
    }

    private func featureRow(_ feature: Feature) -> some View {
        HStack(spacing: 14) {
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(LinearGradient(colors: feature.gradient, startPoint: .topLeading, endPoint: .bottomTrailing))
                .frame(width: 32, height: 32)
                .overlay {
                    Image(systemName: feature.icon)
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(.white)
                }

            VStack(alignment: .leading, spacing: 2) {
                Text(settings.localized(feature.titleKey))
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(.white)
                if let descriptionKey = feature.descriptionKey {
                    Text(settings.localized(descriptionKey))
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.65))
                }
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
    }

    // MARK: - Purchase

    private var purchaseBar: some View {
        VStack(spacing: 10) {
            if isWide {
                HStack(spacing: 10) {
                    // Half and half: a priority on the buy button squeezed Restore and Maybe later to nothing.
                    buyButton.frame(maxWidth: .infinity)
                    secondaryButtons.frame(maxWidth: .infinity)
                }
            } else {
                buyButton
                secondaryButtons
            }

            Text(settings.localized("premium_payment_note_ios"))
                .font(.caption2)
                .foregroundStyle(.white.opacity(0.55))
                .multilineTextAlignment(.center)
        }
        .padding(.horizontal, 20)
        .padding(.top, 10)
        .padding(.bottom, 6)
        .frame(maxWidth: contentMaxWidth)
        .frame(maxWidth: .infinity)
    }

    private var buyButton: some View {
            Button {
                Task {
                    let success = await purchases.purchase()
                    if !success && !purchases.isPremium { showPurchaseErrorAlert = true }
                }
            } label: {
                HStack(spacing: 8) {
                    if purchases.isPurchasing || purchases.formattedPrice == nil {
                        ProgressView().tint(.white)
                    } else {
                        Text(settings.localized("premium_button_unlock"))
                        if let price = purchases.formattedPrice { Text(price) }
                    }
                }
                .font(.headline)
                .frame(maxWidth: .infinity)
                .frame(minHeight: 50)
            }
            .buttonStyle(.plain)
            .premiumGlassButton(prominent: true)
            .disabled(purchases.isPurchasing || purchases.isLoadingProduct || purchases.formattedPrice == nil)
    }

    private var secondaryButtons: some View {
            HStack(spacing: 10) {
                Button {
                    Task {
                        isRestoring = true
                        let found = await purchases.restorePurchases()
                        isRestoring = false
                        restoreMessage = settings.localized(found ? "premium_restore_success" : "premium_restore_nothing")
                    }
                } label: {
                    HStack(spacing: 6) {
                        if isRestoring { ProgressView().tint(.white).controlSize(.small) }
                        Text(settings.localized("premium_button_restore"))
                    }
                    .font(.subheadline.weight(.medium))
                    .frame(maxWidth: .infinity)
                    .frame(minHeight: 50)
                }
                .buttonStyle(.plain)
                .premiumGlassButton(prominent: false)
                .disabled(isRestoring || purchases.isPurchasing)

                Button { dismiss() } label: {
                    Text(settings.localized("premium_button_later"))
                        .font(.subheadline.weight(.medium))
                        .frame(maxWidth: .infinity)
                        .frame(minHeight: 50)
                }
                .buttonStyle(.plain)
                .premiumGlassButton(prominent: false)
            }
    }
}

// MARK: - Glass

private extension View {

    @ViewBuilder
    func premiumGlassCard(cornerRadius: CGFloat = 22) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        if #available(iOS 26.0, *) {
            glassEffect(.regular, in: shape)
        } else {
            background(.ultraThinMaterial, in: shape)
                .overlay(shape.stroke(Color.white.opacity(0.16), lineWidth: 1))
        }
    }

    /// The purchase button is glass tinted with the app's accent; the others are clear glass.
    @ViewBuilder
    func premiumGlassButton(prominent: Bool) -> some View {
        let shape = Capsule()
        if #available(iOS 26.0, *) {
            foregroundStyle(.white)
                .glassEffect(prominent ? .regular.tint(ApolloPalette.accent.opacity(0.75)).interactive() : .regular.interactive(), in: shape)
        } else {
            foregroundStyle(.white)
                .background(prominent ? AnyShapeStyle(ApolloPalette.accent.opacity(0.6)) : AnyShapeStyle(.ultraThinMaterial), in: shape)
                .overlay(shape.stroke(Color.white.opacity(prominent ? 0.22 : 0.16), lineWidth: 1))
        }
    }
}
