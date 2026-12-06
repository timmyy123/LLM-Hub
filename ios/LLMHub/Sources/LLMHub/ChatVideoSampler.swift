import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import UIKit
import UniformTypeIdentifiers

/// A video for a vision model in AI Chat, sampled on the device (as on Android's VideoSampler): frames at a fixed rate
/// from the start of the video, upright and scaled, and optionally its soundtrack.
/// - llama.cpp (GGUF): `rawVideo` is the "LHVID001" file that the voice core's lhv_raw_video_decoder hands to mtmd, which
///   lays the frames out in its model's video template (LFM3 Omni also hears the soundtrack).
/// - LiteRT-LM (Gemma 4, Gemma 3n): its released API has no video type, so the frames go in as images.
enum ChatVideoSampler {
    /// The longest stretch of a video a model sees: its frames must fit the chat's context.
    static let maxSeconds = 20

    static func isVideo(_ url: URL) -> Bool {
        guard let type = UTType(filenameExtension: url.pathExtension.lowercased()) else { return false }
        return type.conforms(to: .movie) || type.conforms(to: .video)
    }

    /// Frames at `fps` over the first `seconds` (at least one), upright, longest side at most `maxSide`.
    static func frames(url: URL, fps: Double, seconds: Int, maxSide: CGFloat) async -> [CGImage] {
        let asset = AVURLAsset(url: url)
        let duration = (try? await asset.load(.duration).seconds) ?? 0
        let span = min(duration, Double(seconds))
        let count = max(1, Int(span * fps))
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: maxSide, height: maxSide)
        let tolerance = CMTime(seconds: 0.25 / fps, preferredTimescale: 600)
        generator.requestedTimeToleranceBefore = tolerance
        generator.requestedTimeToleranceAfter = tolerance
        var frames: [CGImage] = []
        for i in 0..<count {
            let time = CMTime(seconds: Double(i) / fps, preferredTimescale: 600)
            if let image = try? await generator.image(at: time).image { frames.append(image) }
        }
        return frames
    }

    /// The video's soundtrack as 16 kHz mono floats, cut to `seconds`; nil without one.
    static func soundtrack16k(url: URL, seconds: Double) async -> [Float]? {
        let asset = AVURLAsset(url: url)
        guard let track = try? await asset.loadTracks(withMediaType: .audio).first,
              let reader = try? AVAssetReader(asset: asset) else { return nil }
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: 16000,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsNonInterleaved: false,
            AVLinearPCMIsBigEndianKey: false,
        ])
        guard reader.canAdd(output) else { return nil }
        reader.add(output)
        reader.timeRange = CMTimeRange(start: .zero, duration: CMTime(seconds: seconds, preferredTimescale: 600))
        guard reader.startReading() else { return nil }
        var samples: [Float] = []
        while let buffer = output.copyNextSampleBuffer(), let block = CMSampleBufferGetDataBuffer(buffer) {
            let length = CMBlockBufferGetDataLength(block)
            var chunk = [Float](repeating: 0, count: length / 4)
            _ = chunk.withUnsafeMutableBytes { CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: length, destination: $0.baseAddress!) }
            samples.append(contentsOf: chunk)
        }
        let keep = min(samples.count, Int(seconds * 16000))
        return keep > 0 ? Array(samples.prefix(keep)) : nil
    }

    /// `frames` (scaled to the first frame's size) at `fps` and the optional 16 kHz `audio` as an "LHVID001" file.
    static func rawVideo(frames: [CGImage], fps: Float, audio: [Float]?) -> Data? {
        guard let first = frames.first else { return nil }
        let width = first.width, height = first.height
        var data = Data("LHVID001".utf8)
        func put<T>(_ value: T) { withUnsafeBytes(of: value) { data.append(contentsOf: $0) } }
        put(UInt32(width).littleEndian)
        put(UInt32(height).littleEndian)
        put(fps.bitPattern.littleEndian)
        put(UInt32(frames.count).littleEndian)
        put(UInt32(audio == nil ? 0 : 16000).littleEndian)
        put(UInt32(audio?.count ?? 0).littleEndian)
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for frame in frames {
            rgba.withUnsafeMutableBytes { buffer in
                guard let context = CGContext(data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                              bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                              bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return }
                context.draw(frame, in: CGRect(x: 0, y: 0, width: width, height: height))
            }
            for i in 0..<(width * height) {
                rgb[i * 3] = rgba[i * 4]
                rgb[i * 3 + 1] = rgba[i * 4 + 1]
                rgb[i * 3 + 2] = rgba[i * 4 + 2]
            }
            data.append(contentsOf: rgb)
        }
        if let audio { audio.withUnsafeBytes { data.append(contentsOf: $0) } }
        return data
    }

    /// The frames as JPEG files in the temporary folder (LiteRT-LM takes images as files).
    static func jpegFiles(_ frames: [CGImage]) -> [URL] {
        let stamp = Int(Date().timeIntervalSince1970 * 1000)
        return frames.enumerated().compactMap { index, frame in
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("chat_video_\(stamp)_\(index).jpg")
            guard let data = UIImage(cgImage: frame).jpegData(compressionQuality: 0.9), (try? data.write(to: url)) != nil else { return nil }
            return url
        }
    }

    /// 16 kHz mono floats as a 16-bit WAV file in the temporary folder (the chat's audio input).
    static func wavFile(_ samples: [Float]) -> URL? {
        var data = Data()
        func put<T>(_ value: T) { withUnsafeBytes(of: value) { data.append(contentsOf: $0) } }
        let bytes = samples.count * 2
        data.append(contentsOf: Array("RIFF".utf8)); put(UInt32(36 + bytes).littleEndian)
        data.append(contentsOf: Array("WAVEfmt ".utf8)); put(UInt32(16).littleEndian)
        put(UInt16(1).littleEndian); put(UInt16(1).littleEndian); put(UInt32(16000).littleEndian)
        put(UInt32(32000).littleEndian); put(UInt16(2).littleEndian); put(UInt16(16).littleEndian)
        data.append(contentsOf: Array("data".utf8)); put(UInt32(bytes).littleEndian)
        for s in samples { put(Int16(max(-1, min(1, s)) * 32767).littleEndian) }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("chat_video_\(Int(Date().timeIntervalSince1970 * 1000)).wav")
        return (try? data.write(to: url)) != nil ? url : nil
    }

    /// A still from the video, for the chat's attachment preview.
    static func thumbnail(url: URL, maxSide: CGFloat = 640) -> UIImage? {
        let generator = AVAssetImageGenerator(asset: AVURLAsset(url: url))
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: maxSide, height: maxSide)
        guard let image = try? generator.copyCGImage(at: .zero, actualTime: nil) else { return nil }
        return UIImage(cgImage: image)
    }
}

extension AIModel {
    /// Takes a video in AI Chat (with its vision on): GGUF vision models through llama.cpp's video helper, Gemma 4 and
    /// Gemma 3n on LiteRT-LM as frames (same rule as Android's LLMModel.takesVideo).
    var takesVideo: Bool {
        guard supportsVision else { return false }
        if modelFormat == .gguf { return true }
        let n = name.lowercased()
        return modelFormat == .litertlm && (n.contains("gemma-4") || n.contains("gemma 4") || n.contains("gemma-3n") || n.contains("gemma 3n"))
    }
}
