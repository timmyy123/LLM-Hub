import SwiftUI
import AVKit
import ImageIO

// MARK: - Where generated media is kept

/// Folders for what the Image Generator, Image Upscaler and Video Generator make, so Settings > Storage can list,
/// play and export it. Music Generator keeps its tracks in Documents (generated_music_*).
enum GeneratedMediaStore {
    private static var appSupport: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
    }

    static var imagesFolder: URL { appSupport.appendingPathComponent("GeneratedImages", isDirectory: true) }
    static var videosFolder: URL { appSupport.appendingPathComponent("GeneratedVideos", isDirectory: true) }

    private static func fileName(_ prefix: String, _ ext: String) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyyMMdd_HHmmss"
        return "\(prefix)_\(formatter.string(from: Date()))_\(UUID().uuidString.prefix(8)).\(ext)"
    }

    /// A new file in the videos folder for a finished video. The temporary folder is used if the folder cannot be made.
    static func newVideoURL() -> URL {
        let folder = videosFolder
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            return folder.appendingPathComponent(fileName("video", "mp4"))
        } catch {
            return FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".mp4")
        }
    }

    /// Keeps a PNG copy of a generated or upscaled image. Runs off the main thread; a failed write only means
    /// the image is not listed in Storage (it stays on screen and can still be saved to Photos).
    static func saveImage(_ image: UIImage, prefix: String) {
        Task.detached(priority: .utility) {
            guard let data = image.pngData() else { return }
            let folder = imagesFolder
            try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try? data.write(to: folder.appendingPathComponent(fileName(prefix, "png")), options: .atomic)
        }
    }
}

// MARK: - File details

/// Length or pixel size and a small preview of a generated file, read when its row is shown.
struct GeneratedMediaInfo: Sendable {
    var detail: String?
    var thumbnail: UIImage?

    static func load(_ url: URL, kind: StorageMediaKind) async -> GeneratedMediaInfo {
        switch kind {
        case .audio:
            let duration = try? await AVURLAsset(url: url).load(.duration)
            return GeneratedMediaInfo(detail: duration.map { formatTime($0.seconds) })
        case .video:
            let asset = AVURLAsset(url: url)
            let duration = try? await asset.load(.duration)
            let generator = AVAssetImageGenerator(asset: asset)
            generator.appliesPreferredTrackTransform = true
            generator.maximumSize = CGSize(width: 120, height: 120)
            let frame = try? await generator.image(at: .zero).image
            return GeneratedMediaInfo(detail: duration.map { formatTime($0.seconds) },
                                      thumbnail: frame.map { UIImage(cgImage: $0) })
        case .image:
            return await Task.detached(priority: .utility) {
                guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return GeneratedMediaInfo() }
                var info = GeneratedMediaInfo()
                if let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
                   let width = properties[kCGImagePropertyPixelWidth] as? Int,
                   let height = properties[kCGImagePropertyPixelHeight] as? Int {
                    info.detail = "\(width) × \(height)"
                }
                let options: [CFString: Any] = [
                    kCGImageSourceCreateThumbnailFromImageAlways: true,
                    kCGImageSourceCreateThumbnailWithTransform: true,
                    kCGImageSourceThumbnailMaxPixelSize: 120,
                ]
                if let thumb = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) {
                    info.thumbnail = UIImage(cgImage: thumb)
                }
                return info
            }.value
        }
    }

    static func formatTime(_ seconds: Double) -> String {
        guard seconds.isFinite, seconds > 0 else { return "0:00" }
        let total = Int(seconds.rounded())
        if total >= 3600 {
            return String(format: "%d:%02d:%02d", total / 3600, (total % 3600) / 60, total % 60)
        }
        return String(format: "%d:%02d", total / 60, total % 60)
    }
}

/// Plays through the silent switch, like the Music Generator's track player.
private func activatePlaybackSession() async {
    try? await Task.detached(priority: .userInitiated) {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playback, mode: .default)
        try session.setActive(true)
    }.value
}

// MARK: - Viewer

/// Opens a generated file inside the app: audio in a player, video in the system video player, images full screen
/// with pinch to zoom. Export goes through the share sheet (Save to Photos or Files); Delete asks first.
struct GeneratedMediaViewer: View {
    let file: StorageMediaFile
    let title: String
    let onDelete: () -> Void
    let onClose: () -> Void

    @EnvironmentObject var settings: AppSettings
    @State private var confirmDelete = false

    var body: some View {
        NavigationStack {
            ZStack {
                switch file.kind {
                case .audio:
                    ApolloLiquidBackground()
                    GeneratedAudioPlayerView(url: file.url)
                case .video:
                    Color.black.ignoresSafeArea()
                    GeneratedVideoView(url: file.url)
                case .image:
                    Color.black.ignoresSafeArea()
                    GeneratedImageView(url: file.url, failedText: settings.localized("storage_media_open_failed"))
                }
            }
            .navigationTitle(Text(verbatim: title))
            .navigationBarTitleDisplayMode(.inline)
            .toolbarBackground(.hidden, for: .navigationBar)
            .toolbarColorScheme(.dark, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(action: onClose) {
                        Image(systemName: "xmark")
                    }
                    .accessibilityLabel(settings.localized("close"))
                    .accessibilityIdentifier("media_viewer_close")
                }
                ToolbarItem(placement: .primaryAction) {
                    ShareLink(item: file.url) {
                        Image(systemName: "square.and.arrow.up")
                    }
                    .accessibilityLabel(settings.localized("export"))
                    .accessibilityIdentifier("media_viewer_export")
                }
                ToolbarItem(placement: .primaryAction) {
                    Button(role: .destructive) {
                        confirmDelete = true
                    } label: {
                        Image(systemName: "trash")
                    }
                    .accessibilityLabel(settings.localized("delete"))
                    .accessibilityIdentifier("media_viewer_delete")
                }
            }
        }
        .environment(\.colorScheme, .dark)
        .alert(String(format: settings.localized("storage_confirm_title"), title), isPresented: $confirmDelete) {
            Button(settings.localized("delete"), role: .destructive, action: onDelete)
            Button(settings.localized("cancel"), role: .cancel) {}
        } message: {
            Text(String(format: settings.localized("storage_confirm_files"),
                        ByteCountFormatter.string(fromByteCount: file.bytes, countStyle: .file)))
        }
    }
}

// MARK: - Audio

@MainActor
private final class GeneratedAudioPlayer: ObservableObject {
    @Published var isPlaying = false
    @Published var current: Double = 0
    @Published var duration: Double = 0
    @Published var failed = false

    private let player: AVPlayer
    private var timeObserver: Any?
    private var endObserver: NSObjectProtocol?
    private var isScrubbing = false

    init(url: URL) {
        player = AVPlayer(url: url)
    }

    func start() async {
        timeObserver = player.addPeriodicTimeObserver(forInterval: CMTime(seconds: 0.25, preferredTimescale: 600),
                                                      queue: .main) { [weak self] time in
            MainActor.assumeIsolated { self?.tick(time) }
        }
        endObserver = NotificationCenter.default.addObserver(forName: AVPlayerItem.didPlayToEndTimeNotification,
                                                             object: player.currentItem, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.finished() }
        }
        guard let asset = player.currentItem?.asset,
              let length = try? await asset.load(.duration), length.seconds.isFinite, length.seconds > 0 else {
            failed = true
            return
        }
        duration = length.seconds
        await activatePlaybackSession()
        // Closed while loading: stop() already ran, so do not start playing.
        guard !Task.isCancelled else { return }
        play()
    }

    func toggle() {
        if isPlaying { pause() } else { play() }
    }

    private func play() {
        if current >= duration - 0.05 { seek(to: 0) }
        player.play()
        isPlaying = true
    }

    private func pause() {
        player.pause()
        isPlaying = false
    }

    func scrubbing(_ editing: Bool) {
        isScrubbing = editing
        if !editing { seek(to: current) }
    }

    private func seek(to seconds: Double) {
        current = seconds
        player.seek(to: CMTime(seconds: seconds, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
    }

    private func tick(_ time: CMTime) {
        guard !isScrubbing, time.seconds.isFinite else { return }
        current = min(time.seconds, duration)
    }

    private func finished() {
        isPlaying = false
        current = duration
    }

    func stop() {
        player.pause()
        isPlaying = false
        if let timeObserver { player.removeTimeObserver(timeObserver) }
        if let endObserver { NotificationCenter.default.removeObserver(endObserver) }
        timeObserver = nil
        endObserver = nil
    }
}

private struct GeneratedAudioPlayerView: View {
    @StateObject private var player: GeneratedAudioPlayer
    @EnvironmentObject var settings: AppSettings

    init(url: URL) {
        _player = StateObject(wrappedValue: GeneratedAudioPlayer(url: url))
    }

    var body: some View {
        VStack(spacing: 22) {
            Image(systemName: "waveform")
                .font(.system(size: 64, weight: .semibold))
                .foregroundStyle(ApolloPalette.accentStrong)
                .symbolEffect(.variableColor.iterative, isActive: player.isPlaying)
                .frame(height: 90)

            if player.failed {
                Text(settings.localized("storage_media_open_failed"))
                    .font(.subheadline)
                    .foregroundStyle(.white.opacity(0.8))
            } else {
                VStack(spacing: 6) {
                    Slider(value: $player.current, in: 0...max(player.duration, 0.1)) { editing in
                        player.scrubbing(editing)
                    }
                    .tint(ApolloPalette.accentStrong)
                    .disabled(player.duration <= 0)
                    .accessibilityIdentifier("media_audio_scrubber")
                    HStack {
                        Text(verbatim: GeneratedMediaInfo.formatTime(player.current))
                        Spacer()
                        Text(verbatim: GeneratedMediaInfo.formatTime(player.duration))
                    }
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.white.opacity(0.7))
                }

                Button {
                    player.toggle()
                } label: {
                    Image(systemName: player.isPlaying ? "pause.fill" : "play.fill")
                        .font(.system(size: 28, weight: .bold))
                        .foregroundStyle(.white)
                        .frame(width: 72, height: 72)
                        .mediaGlassCircle()
                }
                .buttonStyle(.plain)
                .disabled(player.duration <= 0)
                .accessibilityLabel(settings.localized(player.isPlaying ? "media_pause" : "media_play"))
                .accessibilityIdentifier("media_audio_play")
            }
        }
        .padding(24)
        .mediaGlassCard()
        .padding(.horizontal, 24)
        .frame(maxWidth: 520)
        .task { await player.start() }
        .onDisappear { player.stop() }
    }
}

// MARK: - Video

private struct GeneratedVideoView: View {
    let url: URL
    @State private var player: AVPlayer?

    var body: some View {
        Group {
            if let player {
                VideoPlayer(player: player)
                    .accessibilityIdentifier("media_video_player")
            } else {
                ProgressView().tint(.white)
            }
        }
        .task {
            await activatePlaybackSession()
            guard !Task.isCancelled else { return }
            let next = AVPlayer(url: url)
            player = next
            next.play()
        }
        .onDisappear { player?.pause() }
    }
}

// MARK: - Image

private struct GeneratedImageView: View {
    let url: URL
    let failedText: String
    @State private var image: UIImage?
    @State private var failed = false
    @State private var scale: CGFloat = 1
    @State private var offset: CGSize = .zero
    @State private var scaleAtStart: CGFloat?
    @State private var offsetAtStart: CGSize?

    var body: some View {
        Group {
            if let image {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFit()
                    .scaleEffect(scale)
                    .offset(offset)
                    .gesture(zoomGesture)
                    .onTapGesture(count: 2) {
                        withAnimation(.spring()) {
                            if scale > 1 {
                                scale = 1
                                offset = .zero
                            } else {
                                scale = 2.5
                            }
                        }
                    }
                    .accessibilityIdentifier("media_image")
            } else if failed {
                Text(verbatim: failedText)
                    .font(.subheadline)
                    .foregroundStyle(.white.opacity(0.8))
            } else {
                ProgressView().tint(.white)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .task {
            let loaded = await Task.detached(priority: .userInitiated) { UIImage(contentsOfFile: url.path) }.value
            image = loaded
            failed = loaded == nil
        }
    }

    private var zoomGesture: some Gesture {
        SimultaneousGesture(
            MagnifyGesture()
                .onChanged { value in
                    if scaleAtStart == nil { scaleAtStart = scale }
                    scale = min(max((scaleAtStart ?? 1) * value.magnification, 1), 8)
                    if scale == 1 { offset = .zero }
                }
                .onEnded { _ in
                    scaleAtStart = nil
                    if scale == 1 { offset = .zero }
                },
            DragGesture()
                .onChanged { value in
                    guard scale > 1 else { return }
                    if offsetAtStart == nil { offsetAtStart = offset }
                    let start = offsetAtStart ?? .zero
                    offset = CGSize(width: start.width + value.translation.width,
                                    height: start.height + value.translation.height)
                }
                .onEnded { _ in offsetAtStart = nil }
        )
    }
}

// MARK: - Glass

private extension View {
    @ViewBuilder
    func mediaGlassCard() -> some View {
        let shape = RoundedRectangle(cornerRadius: 24, style: .continuous)
        if #available(iOS 26.0, *) {
            glassEffect(.regular, in: shape)
        } else {
            background(.ultraThinMaterial, in: shape)
                .overlay(shape.stroke(Color.white.opacity(0.16), lineWidth: 1))
        }
    }

    @ViewBuilder
    func mediaGlassCircle() -> some View {
        if #available(iOS 26.0, *) {
            glassEffect(.regular.tint(ApolloPalette.accent.opacity(0.35)).interactive(), in: Circle())
        } else {
            background(.ultraThinMaterial, in: Circle())
                .overlay(Circle().stroke(Color.white.opacity(0.2), lineWidth: 1))
        }
    }
}
