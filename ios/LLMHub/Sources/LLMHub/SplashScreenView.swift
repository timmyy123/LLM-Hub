import SwiftUI

/// Launch animation, drawn over Home, which is already built underneath. The static launch
/// screen is the plain `LaunchBackground` colour, and this view starts from the same empty
/// screen, so the hand-off is invisible. Then, in about one second:
///  1. the logo's ribbon triangle spins into place as it draws itself in one continuous stroke,
///     while its ring sweeps closed,
///  2. the logo's glow swells once,
///  3. the logo eases forward and the splash fades into Home.
struct SplashScreenView: View {
    var onFinished: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var time = 0.0
    @State private var fadedOut = false

    var body: some View {
        SplashArtwork(
            // Reduce Motion: the finished logo, no drawing and no zoom.
            time: reduceMotion ? SplashArtwork.pulseEnd : time,
            logo: Image("SplashLogo"),
            background: Color("LaunchBackground")
        )
        .ignoresSafeArea()
        .opacity(fadedOut ? 0 : 1)
        .accessibilityHidden(true)
        .task { await run() }
    }

    private func run() async {
        if reduceMotion {
            guard await wait(0.4) else { return }
            withAnimation(.easeOut(duration: 0.3)) { fadedOut = true }
            guard await wait(0.3) else { return }
            onFinished()
            return
        }
        withAnimation(.linear(duration: SplashArtwork.total)) {
            time = SplashArtwork.total
        }
        guard await wait(SplashArtwork.total) else { return }
        // The splash has fully faded by now.
        onFinished()
    }

    /// False when the splash was removed early (a shared file or link opened the app).
    private func wait(_ seconds: Double) async -> Bool {
        (try? await Task.sleep(for: .seconds(seconds))) != nil
    }
}

/// One frame of the launch animation at `time` seconds. Everything is a function of `time`, so
/// a single linear animation of it plays the whole sequence.
struct SplashArtwork: View, @MainActor Animatable {
    var time: Double
    var logo: Image
    var background: Color

    var animatableData: Double {
        get { time }
        set { time = newValue }
    }

    static let drawEnd = 0.5
    static let pulseEnd = 0.7
    static let total = 1.0

    private static let logoSize: CGFloat = 180
    /// Radius of the logo's ring, as a fraction of the logo size.
    private static let ringRadius: CGFloat = 0.403
    private static let brand = [
        Color(hex: "1EE3FF"), Color(hex: "2F4BFF"), Color(hex: "A44BFF"),
        Color(hex: "FF5CF0"), Color(hex: "A44BFF"), Color(hex: "2F4BFF"), Color(hex: "1EE3FF"),
    ]

    var body: some View {
        GeometryReader { proxy in
            let size = proxy.size
            let side = Self.logoSize

            let draw = Self.smooth(time / Self.drawEnd)
            let ringDraw = Self.smooth((time - 0.1) / (Self.drawEnd - 0.1))
            let pulse = Self.phase(time, Self.drawEnd, Self.pulseEnd)
            let open = Self.phase(time, Self.pulseEnd, Self.total)

            let swell = 1 + 0.05 * sin(pulse * .pi)
            let logoScale = (0.92 + 0.08 * draw) * swell
            // The whole splash fades into Home while the logo eases forward.
            let leave = Self.smooth(open)

            ZStack {
                background

                // Bloom in the logo's own colours, behind it.
                Circle()
                    .fill(AngularGradient(colors: Self.brand, center: .center, angle: .degrees(150 + 40 * draw)))
                    .frame(width: side * 1.15, height: side * 1.15)
                    .blur(radius: 60)
                    .scaleEffect(0.9 + 0.2 * draw + 0.25 * sin(pulse * .pi))
                    .opacity(0.3 * draw + 0.3 * sin(pulse * .pi))

                // The ribbon triangle: revealed along its own path as it spins a third of a turn
                // into place.
                logo
                    .resizable()
                    .frame(width: side, height: side)
                    .mask {
                        RibbonPath()
                            .trim(from: 0, to: draw)
                            .stroke(style: StrokeStyle(lineWidth: side * 0.25, lineCap: .round, lineJoin: .round))
                    }
                    .rotationEffect(.degrees(-120 * (1 - draw)), anchor: UnitPoint(x: 0.5, y: 0.53))
                    .scaleEffect(logoScale)

                // The logo's ring, swept closed from the top.
                logo
                    .resizable()
                    .frame(width: side, height: side)
                    .mask {
                        Circle()
                            .trim(from: 0, to: ringDraw)
                            .stroke(style: StrokeStyle(lineWidth: side * 0.2, lineCap: .round))
                            .rotationEffect(.degrees(-90))
                            .frame(width: side * Self.ringRadius * 2, height: side * Self.ringRadius * 2)
                    }
                    .scaleEffect(logoScale)

            }
            .frame(width: size.width, height: size.height)
            .scaleEffect(1 + 0.1 * leave)
            .opacity(1 - leave)
        }
    }

    private static func phase(_ value: Double, _ start: Double, _ end: Double) -> Double {
        min(max((value - start) / (end - start), 0), 1)
    }

    private static func smooth(_ value: Double) -> Double {
        let x = min(max(value, 0), 1)
        return x * x * (3 - 2 * x)
    }
}

/// Centre line of the logo's ribbon "A" in the logo's unit square: from the tip of the bottom
/// fold, to the left corner, over the apex and down the right leg.
private struct RibbonPath: Shape {
    func path(in rect: CGRect) -> Path {
        func point(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            CGPoint(x: rect.minX + x * rect.width, y: rect.minY + y * rect.height)
        }
        var path = Path()
        path.move(to: point(0.52, 0.61))
        path.addLine(to: point(0.29, 0.65))
        path.addLine(to: point(0.50, 0.29))
        path.addLine(to: point(0.71, 0.65))
        return path
    }
}
