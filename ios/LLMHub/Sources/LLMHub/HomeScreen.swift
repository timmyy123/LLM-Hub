import Foundation
import SwiftUI

struct FeatureCard {
    let titleKey: String
    let descriptionKey: String
    let iconSystemName: String
    let gradient: [Color]
    let route: String
}

/// iPhone Duo moves Home's buttons into the system navigation bar. Everywhere else the bar
/// stays hidden with no title settings at all: a large-title mode on the hidden bar re-ran
/// its layout when the app became active, so the cards visibly unfolded on a warm open.
private struct HomeNavigationBar<Items: ToolbarContent>: ViewModifier {
    let usesSystemBar: Bool
    let bar: () -> (title: String, items: Items)

    func body(content: Content) -> some View {
        if usesSystemBar {
            let bar = bar()
            content
                .toolbar(.visible, for: .navigationBar)
                .navigationTitle(bar.title)
                .toolbarTitleDisplayMode(.inlineLarge)
                .toolbar { bar.items }
        } else {
            content.toolbar(.hidden, for: .navigationBar)
        }
    }
}

private extension View {
    /// The soft top edge effect blurs content that starts at the screen's top edge,
    /// which Home does when the iPhone Duo vertical bar holds its buttons.
    @ViewBuilder
    func apolloHomeTopScrollEdge(hidden: Bool) -> some View {
        if hidden {
            apolloTopScrollEdgeHidden()
        } else {
            apolloTopScrollEdgeFade()
        }
    }
}

/// True while a navigation transition brings Home back into view. During a pop the pushed
/// screen's navigation bar is still on screen until the animation ends, and Home's soft top
/// edge sizes itself to that bar, blurring Home's own title row for the length of the animation.
private struct HomeReturnTransitionReader: UIViewControllerRepresentable {
    @Binding var isReturning: Bool

    func makeUIViewController(context: Context) -> ReaderController {
        let controller = ReaderController()
        controller.view.backgroundColor = .clear
        controller.view.isUserInteractionEnabled = false
        controller.onChange = { returning in
            if isReturning != returning { isReturning = returning }
        }
        return controller
    }

    func updateUIViewController(_ uiViewController: ReaderController, context: Context) {
        uiViewController.onChange = { returning in
            if isReturning != returning { isReturning = returning }
        }
    }

    final class ReaderController: UIViewController {
        var onChange: ((Bool) -> Void)?

        override func viewWillAppear(_ animated: Bool) {
            super.viewWillAppear(animated)
            guard let coordinator = transitionCoordinator ?? navigationController?.transitionCoordinator else { return }
            onChange?(true)
            coordinator.animate(alongsideTransition: nil) { [weak self] _ in
                self?.onChange?(false)
            }
        }
    }
}

struct HomeScreen: View {
    /// Stand-in for `.ultraThinMaterial` on the cards, matched to the material's colour measured
    /// on device. Cards are drawn into images (ApolloStaticRender), where a live material can't render.
    static let glassFill = Color(red: 134 / 255, green: 127 / 255, blue: 114 / 255).opacity(0.2)

    @Environment(\.openURL) private var openURL
    @Environment(\.displayScale) private var displayScale
    @EnvironmentObject var settings: AppSettings
    var onNavigateToChat: () -> Void
    var onNavigateToModels: () -> Void
    var onNavigateToSettings: () -> Void
    var onNavigateToRoute: (String) -> Void
    @State private var githubStars: Int? = nil
    @ObservedObject private var purchases = PurchaseManager.shared
    @State private var showPremium = false
    @State private var hasHinge = false
    @State private var isReturning = false

    static var heroFeature: FeatureCard {
        FeatureCard(titleKey: "feature_ai_chat", descriptionKey: "feature_ai_chat_desc", iconSystemName: "bubble.left.and.bubble.right.fill", gradient: [Color(hex: "7ea3ff"), Color(hex: "5e79da")], route: "chat")
    }

    static var toolsFeatures: [FeatureCard] {
        [
            FeatureCard(titleKey: "feature_writing_aid", descriptionKey: "feature_writing_aid_desc", iconSystemName: "pencil.line", gradient: [Color(hex: "91d4ff"), Color(hex: "4e86d5")], route: "writing_aid"),
            FeatureCard(titleKey: "feature_translator", descriptionKey: "feature_translator_desc", iconSystemName: "network", gradient: [Color(hex: "84f1cf"), Color(hex: "4aa897")], route: "translator"),
            FeatureCard(titleKey: "feature_transcriber", descriptionKey: "feature_transcriber_desc", iconSystemName: "mic.fill", gradient: [Color(hex: "b4b2ff"), Color(hex: "6f77cf")], route: "transcriber"),
            FeatureCard(titleKey: "feature_scam_detector", descriptionKey: "feature_scam_detector_desc", iconSystemName: "shield.fill", gradient: [Color(hex: "ffb08a"), Color(hex: "d77c59")], route: "scam_detector"),
            FeatureCard(titleKey: "feature_image_generator", descriptionKey: "feature_image_generator_desc", iconSystemName: "paintpalette.fill", gradient: [Color(hex: "9cc3ff"), Color(hex: "5b86d2")], route: "image_generator"),
            FeatureCard(titleKey: "feature_video_generator", descriptionKey: "feature_video_generator_desc", iconSystemName: "video.fill", gradient: [Color(hex: "ff99c8"), Color(hex: "fc4b93")], route: "video_generator"),
            FeatureCard(titleKey: "feature_vibe_coder", descriptionKey: "feature_vibe_coder_desc", iconSystemName: "chevron.left.slash.chevron.right", gradient: [Color(hex: "a8bcff"), Color(hex: "5f76be")], route: "vibe_coder"),
            FeatureCard(titleKey: "feature_image_upscaler", descriptionKey: "feature_image_upscaler_desc", iconSystemName: "wand.and.stars", gradient: [Color(hex: "8fd3ff"), Color(hex: "3f7dd8")], route: "image_upscaler")
        ]
    }

    static var utilityFeatures: [FeatureCard] {
        [
            FeatureCard(titleKey: "feature_image_inpainting", descriptionKey: "feature_image_inpainting_desc", iconSystemName: "eraser.fill", gradient: [Color(hex: "ffc7a8"), Color(hex: "e0786a")], route: "image_inpainting"),
            FeatureCard(titleKey: "feature_bg_removal", descriptionKey: "feature_bg_removal_desc", iconSystemName: "person.and.background.dotted", gradient: [Color(hex: "a8e6cf"), Color(hex: "3fa58a")], route: "bg_removal"),
            FeatureCard(titleKey: "feature_vibevoice", descriptionKey: "feature_vibevoice_desc", iconSystemName: "waveform.circle.fill", gradient: [Color(hex: "89d3f7"), Color(hex: "3a68cc")], route: "vibe_voice"),
            FeatureCard(titleKey: "feature_live_camera", descriptionKey: "feature_live_camera_desc", iconSystemName: "camera.viewfinder", gradient: [Color(hex: "9be7c4"), Color(hex: "2f8f83")], route: "live_camera"),
            FeatureCard(titleKey: "feature_agent", descriptionKey: "feature_agent_desc", iconSystemName: "cpu.fill", gradient: [Color(hex: "a78bfa"), Color(hex: "ec4899")], route: "agent"),
            FeatureCard(titleKey: "feature_text_to_speech", descriptionKey: "feature_text_to_speech_desc", iconSystemName: "speaker.wave.2.fill", gradient: [Color(hex: "9ee6f0"), Color(hex: "4a96d4")], route: "text_to_speech"),
            FeatureCard(titleKey: "feature_music_generator", descriptionKey: "feature_music_generator_desc", iconSystemName: "music.note", gradient: [Color(hex: "ff9a9e"), Color(hex: "fecfef")], route: "music_generator"),
            FeatureCard(titleKey: "feature_photo_search", descriptionKey: "feature_photo_search_desc", iconSystemName: "photo.on.rectangle.angled", gradient: [Color(hex: "7fb6ff"), Color(hex: "8e7cff")], route: "photo_search"),
            FeatureCard(titleKey: "feature_video_moment", descriptionKey: "feature_video_moment_desc", iconSystemName: "film.stack", gradient: [Color(hex: "6fe3c1"), Color(hex: "3a7bd5")], route: "video_moment")
        ]
    }

    /// Every feature on Home, in its order there.
    static var features: [FeatureCard] { [heroFeature] + toolsFeatures + utilityFeatures }

    /// Features that need Premium.
    static let lockedRoutes: Set<String> = ["agent", "vibe_voice", "live_camera", "vibe_coder", "image_generator", "video_generator", "music_generator", "image_inpainting", "bg_removal"]

    /// Saved in place of a feature's route when the app opens the feature used last.
    static let lastUsedRoute = "last_used"

    /// The feature the app opens at launch (Settings > Open at launch, a Premium setting) for the saved `route`, or nil
    /// for Home: nothing chosen, no such feature any more, or no Premium. `lastUsed` is the feature opened last.
    static func launchFeature(route: String, lastUsed: String, isPremium: Bool) -> FeatureCard? {
        let opened = route == lastUsedRoute ? lastUsed : route
        return isPremium ? features.first { $0.route == opened } : nil
    }

    /// What Settings shows for the saved `route`: a feature's title, "Last used feature" or "Home screen".
    static func launchTitleKey(route: String) -> String {
        if route == lastUsedRoute { return "open_at_launch_last_used" }
        return features.first { $0.route == route }?.titleKey ?? "open_at_launch_home"
    }

    var body: some View {
        ApolloVerticalBarReader { hasVerticalBar in
            content(hasVerticalBar: hasVerticalBar, usesSystemBar: hasVerticalBar || hasHinge)
        }
        .apolloDetectsHinge($hasHinge)
    }

    /// On iPhone Duo (any posture), the top bar's buttons move into the system
    /// navigation bar and the inline title is dropped. `hasVerticalBar` is true when
    /// that bar sits on the side edge rather than the top.
    private func content(hasVerticalBar: Bool, usesSystemBar: Bool) -> some View {
        GeometryReader { geo in
            let horizontalPadding: CGFloat = 16
            let rawUsableWidth = geo.size.width - (horizontalPadding * 2)
            let usableWidth = max(1, rawUsableWidth)
            let topPadding: CGFloat = 10
            let isLandscape = geo.size.width > geo.size.height
            let spacing: CGFloat = {
                if isLandscape {
                    return min(max(usableWidth * 0.020, 12), 16)
                }
                return min(max(usableWidth * 0.014, 8), 12)
            }()

            let toolsColumnsCount = isLandscape ? 4 : 2
            let cardHeight: CGFloat = isLandscape ? 85 : 100
            let gridBottomPadding: CGFloat = 12

            ZStack(alignment: .top) {
                ScrollView {
                    VStack(alignment: .leading, spacing: 20) {
                        // Top Bar (now inside ScrollView so it scrolls away)
                        if !usesSystemBar {
                            HStack(spacing: 12) {
                                Text(settings.localized("app_name"))
                                    .font(.title.bold())
                                    .foregroundColor(.white)

                                Spacer()

                                if !purchases.isPremium {
                                    Button {
                                        showPremium = true
                                    } label: {
                                        Image(systemName: "crown.fill")
                                            .font(.system(size: 18, weight: .semibold))
                                            .foregroundStyle(Color(hex: "FFD700"))
                                            .padding(8)
                                            .background(.ultraThinMaterial, in: Circle())
                                            .overlay(
                                                Circle()
                                                    .stroke(
                                                        LinearGradient(
                                                            colors: [Color.white.opacity(0.35), Color.white.opacity(0.08)],
                                                            startPoint: .top,
                                                            endPoint: .bottom
                                                        ),
                                                        lineWidth: 1
                                                    )
                                            )
                                            .shadow(color: .black.opacity(0.2), radius: 6, x: 0, y: 3)
                                    }
                                    .buttonStyle(.plain)
                                }

                                HStack(spacing: 10) {
                                    if let githubStars, githubStars > 0 {
                                        Button {
                                            openGithubRepository()
                                        } label: {
                                            HStack(spacing: 4) {
                                                Image("GitHubMark")
                                                    .renderingMode(.template)
                                                    .resizable()
                                                    .scaledToFit()
                                                    .frame(width: 20, height: 20)
                                                Text("\(githubStars)")
                                                    .font(.subheadline.bold())
                                                    .lineLimit(1)
                                                    .fixedSize(horizontal: true, vertical: false)
                                            }
                                            .padding(.horizontal, 8)
                                            .padding(.vertical, 5)
                                        }
                                        .buttonStyle(.plain)
                                    }

                                    Button {
                                        onNavigateToModels()
                                    } label: {
                                        Image(systemName: "arrow.down.circle")
                                            .font(.system(size: 22))
                                    }
                                    .buttonStyle(ApolloIconButtonStyle())
                                    .accessibilityIdentifier("home_models_button")

                                    Button {
                                        onNavigateToSettings()
                                    } label: {
                                        Image(systemName: "gearshape")
                                            .font(.system(size: 22))
                                    }
                                    .buttonStyle(ApolloIconButtonStyle())
                                    .accessibilityIdentifier("home_settings_button")
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 7)
                                .background(.ultraThinMaterial, in: Capsule())
                                .overlay(
                                    Capsule()
                                        .stroke(
                                            LinearGradient(
                                                colors: [Color.white.opacity(0.35), Color.white.opacity(0.08)],
                                                startPoint: .top,
                                                endPoint: .bottom
                                            ),
                                            lineWidth: 1
                                        )
                                )
                                .shadow(color: .black.opacity(0.32), radius: 10, x: 0, y: 6)
                                .clipShape(Capsule())
                                .fixedSize(horizontal: true, vertical: false)
                            }
                            .padding(.top, topPadding)
                        }

                        // Hero Card for Chat
                        Button {
                            onNavigateToChat()
                        } label: {
                            ApolloStaticRender(key: "hero|\(settings.selectedLanguage)") {
                                HomeHeroCardView(feature: Self.heroFeature)
                                    .environmentObject(settings)
                            }
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(settings.localized(Self.heroFeature.titleKey))
                        .accessibilityIdentifier("home_feature_\(Self.heroFeature.route)")
                        
                        // Tools section
                        VStack(alignment: .leading, spacing: 10) {
                            Text(settings.localized("home_section_tools"))
                                .font(.title2.bold())
                                .foregroundColor(.white)
                                .padding(.horizontal, 4)
                            
                            // Eager grid: a LazyVGrid builds its cells in batches, so on a warm open the
                            // first rows appeared before the rest. All cards now render in one pass.
                            let features = Self.toolsFeatures + Self.utilityFeatures
                            Grid(horizontalSpacing: spacing, verticalSpacing: spacing) {
                                ForEach(Array(stride(from: 0, to: features.count, by: toolsColumnsCount)), id: \.self) { rowStart in
                                    GridRow {
                                        ForEach(rowStart..<min(rowStart + toolsColumnsCount, features.count), id: \.self) { index in
                                            let feature = features[index]
                                            let isLocked = !purchases.isPremium && Self.lockedRoutes.contains(feature.route)
                                            Button {
                                                if isLocked {
                                                    showPremium = true
                                                } else {
                                                    onNavigateToRoute(feature.route)
                                                }
                                            } label: {
                                                ApolloStaticRender(key: "card|\(feature.route)|\(isLocked)|\(settings.selectedLanguage)") {
                                                    SmallFeatureCardView(feature: feature, isLocked: isLocked)
                                                        .environmentObject(settings)
                                                }
                                                .frame(height: cardHeight)
                                            }
                                            .buttonStyle(.plain)
                                            .accessibilityLabel(settings.localized(feature.titleKey))
                                            .accessibilityIdentifier("home_feature_\(feature.route)")
                                        }
                                    }
                                }
                            }

                        }
                    }
                    .padding(.horizontal, horizontalPadding)
                    .padding(.top, usesSystemBar ? horizontalPadding : 0)
                    .padding(.bottom, gridBottomPadding)
                }
                // With the buttons in the vertical bar, the navigation bar still reserves
                // an empty top inset; start the content at the top edge instead.
                .ignoresSafeArea(.container, edges: hasVerticalBar ? [.top, .bottom] : .bottom)
                // Coming back from a pushed screen, its navigation bar stays until the
                // animation ends and the soft top edge, sized to that bar, blurs the title
                // row. The edge effect is off only for that animation.
                .apolloHomeTopScrollEdge(hidden: hasVerticalBar || (!usesSystemBar && isReturning))
                .background(HomeReturnTransitionReader(isReturning: $isReturning))
            }
            .onAppear {
                if githubStars == nil {
                    Task {
                        await loadGithubStars()
                    }
                }
            }
        }
        .ignoresSafeArea(.container, edges: hasVerticalBar ? .top : [])
        .apolloScreenBackground()
        .apolloNavigationBackground()
        .modifier(HomeNavigationBar(usesSystemBar: usesSystemBar) {
            // The top bar shows the app name as a leading title; the vertical bar has no
            // room for one.
            (title: hasVerticalBar ? "" : settings.localized("app_name"), items: systemBarItems(hasVerticalBar: hasVerticalBar))
        })
        .apolloSheet(isPresented: $showPremium) {
            PremiumScreen()
                .environmentObject(settings)
        }
    }

    /// Home's buttons in the system bar on iPhone Duo, in the trailing placement the
    /// Human Interface Guidelines reserve for actions. The system positions them in
    /// the top bar or the vertical bar.
    @ToolbarContentBuilder
    private func systemBarItems(hasVerticalBar: Bool) -> some ToolbarContent {
        let placement: ToolbarItemPlacement = .topBarTrailing

        // In the narrow vertical bar, GitHub is its own button with the star count on
        // a row under the logo. The vertical bar moves any item containing text out
        // into a horizontal bar, so that label is drawn as a single image.
        if hasVerticalBar, let githubStars, githubStars > 0 {
            ToolbarItem(placement: placement) {
                Button {
                    openGithubRepository()
                } label: {
                    stackedGithubBadge(stars: githubStars)
                }
                .accessibilityLabel("GitHub, \(githubStars) stars")
            }
            if #available(iOS 26.0, *) {
                ToolbarSpacer(.fixed, placement: placement)
            }
        }

        if hasVerticalBar {
            ToolbarItemGroup(placement: placement) {
                premiumButton
                modelsButton
                settingsButton
            }
        } else {
            if !purchases.isPremium {
                ToolbarItem(placement: placement) {
                    premiumButton
                }
                if #available(iOS 26.0, *) {
                    ToolbarSpacer(.fixed, placement: placement)
                }
            }
            // One item with the same tight 10pt spacing as the top bar capsule on
            // other iPhones, rather than the wider per-item spacing of a group.
            ToolbarItem(placement: placement) {
                HStack(spacing: 10) {
                    if let githubStars, githubStars > 0 {
                        githubButton(stars: githubStars, showsCount: true)
                    }
                    modelsButton
                    settingsButton
                }
                .font(.system(size: 20))
                .padding(.horizontal, 4)
            }
        }
    }

    @ViewBuilder
    private var premiumButton: some View {
        if !purchases.isPremium {
            Button {
                showPremium = true
            } label: {
                Image(systemName: "crown.fill")
                    .foregroundStyle(Color(hex: "FFD700"))
            }
        }
    }

    private var modelsButton: some View {
        Button {
            onNavigateToModels()
        } label: {
            Image(systemName: "arrow.down.circle")
        }
        .accessibilityIdentifier("home_models_button")
    }

    private var settingsButton: some View {
        Button {
            onNavigateToSettings()
        } label: {
            Image(systemName: "gearshape")
        }
        .accessibilityIdentifier("home_settings_button")
    }

    private func githubButton(stars: Int, showsCount: Bool) -> some View {
        Button {
            openGithubRepository()
        } label: {
            HStack(spacing: 4) {
                Image("GitHubMark")
                    .renderingMode(.template)
                    .resizable()
                    .scaledToFit()
                    .frame(width: 20, height: 20)
                if showsCount {
                    Text("\(stars)")
                        .font(.subheadline.bold())
                        .lineLimit(1)
                        .fixedSize()
                }
            }
        }
        .accessibilityLabel("GitHub, \(stars) stars")
    }

    /// GitHub logo with the star count on a row below, rendered at screen scale as a
    /// template image so the toolbar tints it like a symbol.
    private func stackedGithubBadge(stars: Int) -> Image {
        let renderer = ImageRenderer(content:
            VStack(spacing: 3) {
                Image("GitHubMark")
                    .renderingMode(.template)
                    .resizable()
                    .scaledToFit()
                    .frame(width: 22, height: 22)
                Text("\(stars)")
                    .font(.caption.bold())
                    .lineLimit(1)
                    .fixedSize()
            }
            .foregroundStyle(.white)
        )
        renderer.scale = displayScale
        guard let image = renderer.uiImage else {
            return Image("GitHubMark").renderingMode(.template)
        }
        return Image(uiImage: image).renderingMode(.template)
    }

    private func loadGithubStars() async {
        guard let url = URL(string: "https://api.github.com/repos/timmyy123/LLM-Hub") else { return }
        var request = URLRequest(url: url)
        request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")

        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else { return }
            if let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                let stars = obj["stargazers_count"] as? Int
            {
                await MainActor.run {
                    githubStars = stars
                }
            }
        } catch {
            // Keep UI clean if network call fails.
        }
    }

    private func openGithubRepository() {
        guard let url = URL(string: "https://github.com/timmyy123/LLM-Hub") else { return }
        openURL(url)
    }
}

struct SmallFeatureCardView: View {
    @EnvironmentObject var settings: AppSettings
    let feature: FeatureCard
    var isLocked: Bool = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                ZStack {
                    Circle()
                        .fill(HomeScreen.glassFill)
                        .frame(width: 36, height: 36)
                        .overlay(
                            Circle()
                                .stroke(Color.white.opacity(0.24), lineWidth: 1)
                        )

                    Image(systemName: feature.iconSystemName)
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundColor(.white)
                }

                Spacer()

                if isLocked {
                    Image(systemName: "lock.fill")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundColor(Color(hex: "FFD700"))
                        .padding(6)
                        .background(Color.black.opacity(0.4), in: Circle())
                }
            }

            Text(settings.localized(feature.titleKey))
                .font(.subheadline)
                .fontWeight(.bold)
                .foregroundColor(.white)
                .lineLimit(1)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(
            LinearGradient(
                gradient: Gradient(colors: feature.gradient),
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            .opacity(0.18)
        )
        .background(HomeScreen.glassFill)
        .clipShape(RoundedRectangle(cornerRadius: 16))
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(
                    LinearGradient(
                        colors: [Color.white.opacity(0.35), Color.white.opacity(0.06)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    ),
                    lineWidth: 1
                )
        )
        .shadow(color: .black.opacity(0.25), radius: 6, x: 0, y: 4)
    }
}


struct HomeHeroCardView: View {
    @EnvironmentObject var settings: AppSettings
    let feature: FeatureCard
    
    var body: some View {
        ZStack(alignment: .trailing) {
            // Background Image/Icon decoration
            Image(systemName: "bubble.left.and.bubble.right.fill")
                .font(.system(size: 140))
                .foregroundColor(.white.opacity(0.08))
                .offset(x: 20, y: 10)
                .allowsHitTesting(false)
            
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 12) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 14)
                            .fill(HomeScreen.glassFill)
                            .frame(width: 50, height: 50)
                            .overlay(
                                RoundedRectangle(cornerRadius: 14)
                                    .stroke(Color.white.opacity(0.24), lineWidth: 1)
                            )
                        Image(systemName: feature.iconSystemName)
                            .font(.system(size: 24, weight: .bold))
                            .foregroundColor(.white)
                    }
                    Text(settings.localized(feature.titleKey))
                        .font(.title2.bold())
                        .foregroundColor(.white)
                }
                
                Text(settings.localized(feature.descriptionKey))
                    .font(.subheadline)
                    .foregroundColor(.white.opacity(0.9))
                    .lineLimit(2)
                    .multilineTextAlignment(.leading)
                
                HStack {
                    Text(settings.localized("chat_now"))
                        .font(.caption.bold())
                        .foregroundColor(Color(hex: "233E88"))
                        .padding(.horizontal, 18)
                        .padding(.vertical, 8)
                        .background(Color.white.opacity(0.75))
                        .cornerRadius(20)
                    Spacer()
                }
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(
            LinearGradient(
                gradient: Gradient(colors: feature.gradient),
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            .opacity(0.3)
        )
        .background(HomeScreen.glassFill)
        .clipShape(RoundedRectangle(cornerRadius: 24))
        .overlay(
            RoundedRectangle(cornerRadius: 24)
                .stroke(
                    LinearGradient(
                        colors: [Color.white.opacity(0.35), Color.white.opacity(0.06)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    ),
                    lineWidth: 1
                )
        )
        .shadow(color: .black.opacity(0.3), radius: 8, x: 0, y: 6)
    }
}

extension Color {
    init(hex: String) {
        let hex = hex.trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
        var int: UInt64 = 0
        Scanner(string: hex).scanHexInt64(&int)
        let a, r, g, b: UInt64
        switch hex.count {
        case 3: (a, r, g, b) = (255, (int >> 8) * 17, (int >> 4 & 0xF) * 17, (int & 0xF) * 17)
        case 6: (a, r, g, b) = (255, int >> 16, int >> 8 & 0xFF, int & 0xFF)
        case 8: (a, r, g, b) = (int >> 24, int >> 16 & 0xFF, int >> 8 & 0xFF, int & 0xFF)
        default: (a, r, g, b) = (1, 1, 1, 0)
        }
        self.init(.sRGB, red: Double(r) / 255, green: Double(g) / 255, blue: Double(b) / 255, opacity: Double(a) / 255)
    }
}
