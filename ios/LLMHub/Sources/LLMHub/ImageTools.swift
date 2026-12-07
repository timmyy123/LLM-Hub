import SwiftUI
import UIKit
import Photos
import ImageIO
import CoreGraphics
import UniformTypeIdentifiers
import MagentaRuntime
import os

// Shared parts of the LiteRT image tools (Object Eraser, Background Remover): photo pixels, model loading with the
// GPU-to-CPU fallback, saving and sharing, and the settings sheet. Same models and processing as Android.

private let imageToolLog = Logger(subsystem: "com.llmhub.llmhub", category: "ImageTools")

/// The image tool models loaded right now (Storage keeps them from being deleted while in use).
@MainActor
final class ImageToolModelState: ObservableObject {
    static let shared = ImageToolModelState()
    @Published var loadedModelIds: Set<String> = []
    private init() {}
}

// MARK: - Model files and loading

enum ImageToolModels {
    /// The downloaded models of [category], in catalog order.
    @MainActor static func installed(_ category: ModelCategory) -> [AIModel] {
        ModelData.allModels().filter { $0.category == category && ModelDownloadViewModel.shared.isDownloaded($0) }
    }

    /// The .tflite file of a downloaded model: Models/<id>/<file name>.
    static func fileURL(for model: AIModel) -> URL? {
        guard let folder = SimplifiedFileManager.shared.existingModelFolderURL(modelId: model.id, framework: model.inferenceFramework),
              let name = model.requiredFileNames.first else { return nil }
        let url = folder.appendingPathComponent(name)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// Compiles [url] on the GPU (Metal), falling back to the CPU when the GPU cannot compile it, or on the CPU when
    /// [useGpu] is false. Slow: call off the main thread.
    static func load(_ url: URL, useGpu: Bool) throws -> LiteRTImageModel {
        if !useGpu {
            imageToolLog.info("\(url.lastPathComponent, privacy: .public): CPU (chosen)")
            return try LiteRTImageModel(modelURL: url, accelerator: .cpu)
        }
        do {
            let model = try LiteRTImageModel(modelURL: url, accelerator: .gpu)
            imageToolLog.info("\(url.lastPathComponent, privacy: .public): GPU")
            return model
        } catch {
            imageToolLog.warning("GPU compile failed for \(url.lastPathComponent, privacy: .public), using the CPU: \(error.localizedDescription, privacy: .public)")
            return try LiteRTImageModel(modelURL: url, accelerator: .cpu)
        }
    }
}

// MARK: - Pixels

/// An upright photo as premultiplied RGBA8 pixels, row 0 at the top.
struct RGBAImage: Sendable {
    let width: Int
    let height: Int
    var pixels: [UInt8]

    /// Picked photos are decoded with neither side above this (as on Android).
    static let maxPickedSide = 4096

    private static let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
    private static let rgbaInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue

    /// Decodes picked photo data upright (EXIF orientation applied), at most [maxPickedSide] on its longer side.
    static func decode(_ data: Data) -> RGBAImage? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let pixelWidth = properties[kCGImagePropertyPixelWidth] as? Int,
              let pixelHeight = properties[kCGImagePropertyPixelHeight] as? Int else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: min(maxPickedSide, max(pixelWidth, pixelHeight)),
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let cgImage = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
        return RGBAImage(cgImage: cgImage)
    }

    init(width: Int, height: Int, pixels: [UInt8]) {
        self.width = width
        self.height = height
        self.pixels = pixels
    }

    init?(cgImage: CGImage) {
        let w = cgImage.width
        let h = cgImage.height
        guard w > 0, h > 0 else { return nil }
        var pixels = [UInt8](repeating: 0, count: w * h * 4)
        let drawn = pixels.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(data: buffer.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                          bytesPerRow: w * 4, space: Self.colorSpace, bitmapInfo: Self.rgbaInfo) else { return false }
            context.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drawn else { return nil }
        self.init(width: w, height: h, pixels: pixels)
    }

    func cgImage() -> CGImage? {
        Self.makeCGImage(pixels, width: width, height: height)
    }

    func uiImage() -> UIImage? {
        cgImage().map { UIImage(cgImage: $0) }
    }

    func pngData() -> Data? { uiImage()?.pngData() }
    func jpegData() -> Data? { uiImage()?.jpegData(compressionQuality: 0.95) }

    static func makeCGImage(_ pixels: [UInt8], width: Int, height: Int) -> CGImage? {
        guard let provider = CGDataProvider(data: Data(pixels) as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                       space: colorSpace, bitmapInfo: CGBitmapInfo(rawValue: rgbaInfo), provider: provider,
                       decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }

    /// RGBA pixels scaled to [toWidth] x [toHeight] with filtering (like Android's createScaledBitmap(filter = true)).
    static func scaled(_ pixels: [UInt8], width: Int, height: Int, toWidth: Int, toHeight: Int) -> [UInt8] {
        guard let image = makeCGImage(pixels, width: width, height: height) else {
            return [UInt8](repeating: 0, count: toWidth * toHeight * 4)
        }
        var out = [UInt8](repeating: 0, count: toWidth * toHeight * 4)
        out.withUnsafeMutableBytes { buffer in
            guard let context = CGContext(data: buffer.baseAddress, width: toWidth, height: toHeight, bitsPerComponent: 8,
                                          bytesPerRow: toWidth * 4, space: colorSpace, bitmapInfo: rgbaInfo) else { return }
            context.interpolationQuality = .medium
            context.setBlendMode(.copy)
            context.draw(image, in: CGRect(x: 0, y: 0, width: toWidth, height: toHeight))
        }
        return out
    }

    /// One-channel pixels scaled to [toWidth] x [toHeight] with filtering.
    static func scaledGray(_ gray: [UInt8], width: Int, height: Int, toWidth: Int, toHeight: Int) -> [UInt8] {
        let space = CGColorSpaceCreateDeviceGray()
        let info = CGImageAlphaInfo.none.rawValue
        var out = [UInt8](repeating: 0, count: toWidth * toHeight)
        guard let provider = CGDataProvider(data: Data(gray) as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: width,
                                  space: space, bitmapInfo: CGBitmapInfo(rawValue: info), provider: provider,
                                  decode: nil, shouldInterpolate: true, intent: .defaultIntent) else { return out }
        out.withUnsafeMutableBytes { buffer in
            guard let context = CGContext(data: buffer.baseAddress, width: toWidth, height: toHeight, bitsPerComponent: 8,
                                          bytesPerRow: toWidth, space: space, bitmapInfo: info) else { return }
            context.interpolationQuality = .medium
            context.draw(image, in: CGRect(x: 0, y: 0, width: toWidth, height: toHeight))
        }
        return out
    }
}

// MARK: - Object Eraser engine

/// Which network an Object Eraser model file holds; each has its own input layout.
enum InpaintKind: Sendable {
    case migan
    case lama

    static func of(_ model: AIModel) -> InpaintKind { model.id == "big_lama_512_hd" ? .lama : .migan }
}

/// One brush stroke in photo pixels.
struct BrushStroke: Sendable {
    var points: [CGPoint]
    var radius: CGFloat
}

/**
 * Object Eraser: on-device inpainting with LiteRT CompiledModel, GPU first with automatic CPU fallback (at load and if
 * a GPU run throws). A port of Android's LiteRtInpainter.
 *
 * - MI-GAN 512 (Places2): one input [1,4,512,512] = concat(mask - 0.5, rgb * mask), rgb in [-1,1], mask 1 = keep,
 *   0 = erase. Output [1,3,512,512] in [-1,1].
 * - Big LaMa 512: input 0 image [1,3,512,512] RGB 0..1 with the hole zeroed, input 1 mask [1,1,512,512] 1 = fill.
 *   Output [1,3,512,512] RGB 0..1.
 *
 * Each separately painted region (4-connected) is erased on its own: a square crop around it (MI-GAN 1.4x the region,
 * LaMa 2x, at least 512 px, clamped to the photo) is scaled to 512, filled, scaled back, and only that region's painted
 * pixels are replaced in the full-resolution photo. Not thread-safe: its owner serializes calls.
 */
final class LiteRTInpainter: @unchecked Sendable {
    static let n = 512
    private static let plane = n * n
    /// Painted pixels the 512 mask grows by, so object edges blended in by the downscale are filled too.
    private static let maskGrow = 2

    let kind: InpaintKind
    let modelId: String
    private let modelURL: URL
    private var model: LiteRTImageModel
    /// False once the model runs on the CPU (GPU compile or run failed).
    private(set) var isGpu: Bool

    init(modelURL: URL, modelId: String, kind: InpaintKind, useGpu: Bool) throws {
        let model = try ImageToolModels.load(modelURL, useGpu: useGpu)
        self.model = model
        self.modelURL = modelURL
        self.modelId = modelId
        self.kind = kind
        self.isGpu = model.accelerator == .gpu
    }

    /// Erases the painted pixels of [mask] (w*h bytes, non-zero = erase) from [source]. [onProgress] gets
    /// (regions done, regions in all). Checks for cancellation between regions.
    func inpaint(_ source: RGBAImage, mask: [UInt8], onProgress: (Int, Int) -> Void) throws -> RGBAImage {
        let w = source.width
        let h = source.height
        precondition(mask.count == w * h, "Mask size \(mask.count) does not match \(w)x\(h)")
        var result = source
        let n = Self.n

        let regions = Self.labelRegions(mask, w: w, h: h)
        onProgress(0, regions.boxes.count)
        let factor: Float = kind == .lama ? 2 : 1.4
        for (index, box) in regions.boxes.enumerated() {
            try Task.checkCancellation()
            let regionId = Int32(index + 1)
            let extent = max(box.right - box.left, box.bottom - box.top) + 1
            let side = max(n, Int(Float(extent) * factor))
            // Square when the photo allows it; a region wider than the photo is short gets a rectangle instead.
            let cropW = min(side, w)
            let cropH = min(side, h)
            let cx = min(max((box.left + box.right) / 2 - cropW / 2, 0), w - cropW)
            let cy = min(max((box.top + box.bottom) / 2 - cropH / 2, 0), h - cropH)

            var cropPx = [UInt8](repeating: 0, count: cropW * cropH * 4)
            var cropMask = [UInt8](repeating: 0, count: cropW * cropH)
            result.pixels.withUnsafeBufferPointer { src in
                regions.label.withUnsafeBufferPointer { label in
                    cropPx.withUnsafeMutableBufferPointer { dst in
                        cropMask.withUnsafeMutableBufferPointer { m in
                            for yy in 0..<cropH {
                                let row = (cy + yy) * w + cx
                                for xx in 0..<cropW {
                                    let s = (row + xx) * 4
                                    let d = (yy * cropW + xx) * 4
                                    dst[d] = src[s]; dst[d + 1] = src[s + 1]; dst[d + 2] = src[s + 2]; dst[d + 3] = src[s + 3]
                                    m[yy * cropW + xx] = label[row + xx] == regionId ? 255 : 0
                                }
                            }
                        }
                    }
                }
            }
            let small = RGBAImage.scaled(cropPx, width: cropW, height: cropH, toWidth: n, toHeight: n)
            let smallMask = RGBAImage.scaledGray(cropMask, width: cropW, height: cropH, toWidth: n, toHeight: n)
            let hole = Self.grow(smallMask.map { $0 > 127 })

            let generated = try run(small, hole: hole)
            let back = RGBAImage.scaled(generated, width: n, height: n, toWidth: cropW, toHeight: cropH)

            result.pixels.withUnsafeMutableBufferPointer { dst in
                regions.label.withUnsafeBufferPointer { label in
                    back.withUnsafeBufferPointer { src in
                        for yy in 0..<cropH {
                            let row = (cy + yy) * w + cx
                            for xx in 0..<cropW where label[row + xx] == regionId {
                                let s = (yy * cropW + xx) * 4
                                let d = (row + xx) * 4
                                dst[d] = src[s]; dst[d + 1] = src[s + 1]; dst[d + 2] = src[s + 2]; dst[d + 3] = 255
                            }
                        }
                    }
                }
            }
            onProgress(index + 1, regions.boxes.count)
        }
        return result
    }

    /// One 512 pass: [pixels] RGBA, [hole] true = fill. Returns RGBA pixels.
    private func run(_ pixels: [UInt8], hole: [Bool]) throws -> [UInt8] {
        let plane = Self.plane
        let feeds: [[Float]]
        switch kind {
        case .migan:
            var x = [Float](repeating: 0, count: 4 * plane)
            for i in 0..<plane {
                let keep: Float = hole[i] ? 0 : 1
                x[i] = keep - 0.5
                x[plane + i] = (Float(pixels[i * 4]) / 127.5 - 1) * keep
                x[2 * plane + i] = (Float(pixels[i * 4 + 1]) / 127.5 - 1) * keep
                x[3 * plane + i] = (Float(pixels[i * 4 + 2]) / 127.5 - 1) * keep
            }
            feeds = [x]
        case .lama:
            var image = [Float](repeating: 0, count: 3 * plane)
            var m = [Float](repeating: 0, count: plane)
            for i in 0..<plane {
                let fill: Float = hole[i] ? 1 : 0
                let keep = 1 - fill
                m[i] = fill
                image[i] = Float(pixels[i * 4]) / 255 * keep
                image[plane + i] = Float(pixels[i * 4 + 1]) / 255 * keep
                image[2 * plane + i] = Float(pixels[i * 4 + 2]) / 255 * keep
            }
            // Image first, mask second, as on Android; matched by size in case a file lists them the other way round.
            feeds = model.inputSizes.first == plane ? [m, image] : [image, m]
        }
        let out: [Float]
        do {
            out = try model.run(feeds)
        } catch {
            guard isGpu else { throw error }
            imageToolLog.warning("GPU run failed, reloading on the CPU: \(error.localizedDescription, privacy: .public)")
            model = try LiteRTImageModel(modelURL: modelURL, accelerator: .cpu)
            isGpu = false
            out = try model.run(feeds)
        }
        guard out.count >= 3 * plane else { throw LiteRTImageModel.ModelError.inferenceFailed(-20) }
        var rgba = [UInt8](repeating: 255, count: plane * 4)
        for i in 0..<plane {
            let r: Float, g: Float, b: Float
            if kind == .migan {
                r = (out[i] + 1) * 127.5
                g = (out[plane + i] + 1) * 127.5
                b = (out[2 * plane + i] + 1) * 127.5
            } else {
                r = out[i] * 255
                g = out[plane + i] * 255
                b = out[2 * plane + i] * 255
            }
            rgba[i * 4] = UInt8(min(max(r.rounded(), 0), 255))
            rgba[i * 4 + 1] = UInt8(min(max(g.rounded(), 0), 255))
            rgba[i * 4 + 2] = UInt8(min(max(b.rounded(), 0), 255))
        }
        return rgba
    }

    /// Grows the hole by [maskGrow] pixels (square neighbourhood).
    private static func grow(_ hole: [Bool]) -> [Bool] {
        var grown = hole
        for y in 0..<n {
            for x in 0..<n where hole[y * n + x] {
                for dy in -maskGrow...maskGrow {
                    let yy = y + dy
                    guard yy >= 0, yy < n else { continue }
                    for dx in -maskGrow...maskGrow {
                        let xx = x + dx
                        if xx >= 0, xx < n { grown[yy * n + xx] = true }
                    }
                }
            }
        }
        return grown
    }

    private struct Box {
        var left: Int, top: Int, right: Int, bottom: Int
    }

    private struct Regions {
        let label: [Int32]
        let boxes: [Box]
    }

    /// Labels the painted pixels into 4-connected regions (1, 2, ...) with their bounding boxes.
    private static func labelRegions(_ mask: [UInt8], w: Int, h: Int) -> Regions {
        var label = [Int32](repeating: 0, count: w * h)
        var boxes: [Box] = []
        var stack: [Int] = []
        stack.reserveCapacity(1024)
        mask.withUnsafeBufferPointer { mask in
            label.withUnsafeMutableBufferPointer { label in
                for start in 0..<(w * h) {
                    if mask[start] == 0 || label[start] != 0 { continue }
                    let id = Int32(boxes.count + 1)
                    var box = Box(left: start % w, top: start / w, right: start % w, bottom: start / w)
                    stack.removeAll(keepingCapacity: true)
                    stack.append(start)
                    label[start] = id
                    while let q = stack.popLast() {
                        let qx = q % w
                        let qy = q / w
                        if qx < box.left { box.left = qx }
                        if qx > box.right { box.right = qx }
                        if qy < box.top { box.top = qy }
                        if qy > box.bottom { box.bottom = qy }
                        if qx > 0 { let n = q - 1; if label[n] == 0 && mask[n] != 0 { label[n] = id; stack.append(n) } }
                        if qx < w - 1 { let n = q + 1; if label[n] == 0 && mask[n] != 0 { label[n] = id; stack.append(n) } }
                        if qy > 0 { let n = q - w; if label[n] == 0 && mask[n] != 0 { label[n] = id; stack.append(n) } }
                        if qy < h - 1 { let n = q + w; if label[n] == 0 && mask[n] != 0 { label[n] = id; stack.append(n) } }
                    }
                    boxes.append(box)
                }
            }
        }
        return Regions(label: label, boxes: boxes)
    }

    /// Draws the strokes into a w*h byte mask, non-zero = erase (no anti-aliasing, as on Android).
    static func rasterize(_ strokes: [BrushStroke], width w: Int, height h: Int) -> [UInt8] {
        var mask = [UInt8](repeating: 0, count: w * h)
        mask.withUnsafeMutableBytes { buffer in
            guard let context = CGContext(data: buffer.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                                          space: CGColorSpaceCreateDeviceGray(),
                                          bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return }
            // Row 0 of the buffer is the top of the photo: draw in top-left coordinates.
            context.translateBy(x: 0, y: CGFloat(h))
            context.scaleBy(x: 1, y: -1)
            context.setShouldAntialias(false)
            context.setFillColor(gray: 1, alpha: 1)
            context.setStrokeColor(gray: 1, alpha: 1)
            context.setLineCap(.round)
            context.setLineJoin(.round)
            for stroke in strokes {
                guard let first = stroke.points.first else { continue }
                if stroke.points.count == 1 {
                    context.fillEllipse(in: CGRect(x: first.x - stroke.radius, y: first.y - stroke.radius,
                                                   width: stroke.radius * 2, height: stroke.radius * 2))
                } else {
                    context.setLineWidth(stroke.radius * 2)
                    context.beginPath()
                    context.move(to: first)
                    for point in stroke.points.dropFirst() { context.addLine(to: point) }
                    context.strokePath()
                }
            }
        }
        return mask
    }
}

// MARK: - Background Remover engine

/**
 * Background Remover: ormbg (ISNet) with LiteRT CompiledModel, GPU first with automatic CPU fallback (at load and if
 * a GPU run throws). Input [1,3,1024,1024] RGB x/255 (the whole photo stretched to 1024 x 1024), output
 * [1,1,1024,1024] alpha: min-max normalized, scaled back to the photo's size and used as its transparency.
 * Not thread-safe: its owner serializes calls.
 */
final class LiteRTBackgroundRemover: @unchecked Sendable {
    static let n = 1024
    private static let plane = n * n

    let modelId: String
    private let modelURL: URL
    private var model: LiteRTImageModel
    private(set) var isGpu: Bool

    init(modelURL: URL, modelId: String, useGpu: Bool) throws {
        let model = try ImageToolModels.load(modelURL, useGpu: useGpu)
        self.model = model
        self.modelURL = modelURL
        self.modelId = modelId
        self.isGpu = model.accelerator == .gpu
    }

    /// The photo with its background made transparent.
    func removeBackground(_ source: RGBAImage) throws -> RGBAImage {
        let n = Self.n
        let plane = Self.plane
        let small = RGBAImage.scaled(source.pixels, width: source.width, height: source.height, toWidth: n, toHeight: n)
        var x = [Float](repeating: 0, count: 3 * plane)
        small.withUnsafeBufferPointer { px in
            x.withUnsafeMutableBufferPointer { x in
                for i in 0..<plane {
                    x[i] = Float(px[i * 4]) / 255
                    x[plane + i] = Float(px[i * 4 + 1]) / 255
                    x[2 * plane + i] = Float(px[i * 4 + 2]) / 255
                }
            }
        }
        try Task.checkCancellation()
        let out: [Float]
        do {
            out = try model.run([x])
        } catch {
            guard isGpu else { throw error }
            imageToolLog.warning("GPU run failed, reloading on the CPU: \(error.localizedDescription, privacy: .public)")
            model = try LiteRTImageModel(modelURL: modelURL, accelerator: .cpu)
            isGpu = false
            out = try model.run([x])
        }
        guard out.count >= plane else { throw LiteRTImageModel.ModelError.inferenceFailed(-20) }
        try Task.checkCancellation()

        var lo = Float.greatestFiniteMagnitude
        var hi = -Float.greatestFiniteMagnitude
        for i in 0..<plane {
            let v = out[i]
            if v < lo { lo = v }
            if v > hi { hi = v }
        }
        let range = hi - lo > 1e-6 ? hi - lo : 1
        var alpha = [UInt8](repeating: 0, count: plane)
        for i in 0..<plane {
            alpha[i] = UInt8(min(max(((out[i] - lo) / range * 255).rounded(), 0), 255))
        }
        let fullAlpha = RGBAImage.scaledGray(alpha, width: n, height: n, toWidth: source.width, toHeight: source.height)

        var result = source
        result.pixels.withUnsafeMutableBufferPointer { px in
            fullAlpha.withUnsafeBufferPointer { a in
                for i in 0..<(source.width * source.height) {
                    let k = Int(a[i])
                    let d = i * 4
                    // Premultiplied pixels: colour and alpha both scale by the mask.
                    px[d] = UInt8((Int(px[d]) * k + 127) / 255)
                    px[d + 1] = UInt8((Int(px[d + 1]) * k + 127) / 255)
                    px[d + 2] = UInt8((Int(px[d + 2]) * k + 127) / 255)
                    px[d + 3] = UInt8((Int(px[d + 3]) * k + 127) / 255)
                }
            }
        }
        return result
    }
}

// MARK: - Saving and sharing

enum PhotoLibrarySaver {
    /// Adds an image file (PNG keeps the transparency) to Photos. Asks for add-only access first.
    static func save(_ data: Data, type: UTType) async -> Bool {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else { return false }
        do {
            try await PHPhotoLibrary.shared().performChanges {
                let options = PHAssetResourceCreationOptions()
                options.uniformTypeIdentifier = type.identifier
                PHAssetCreationRequest.forAsset().addResource(with: .photo, data: data, options: options)
            }
            return true
        } catch {
            imageToolLog.error("Save to Photos failed: \(error.localizedDescription, privacy: .public)")
            return false
        }
    }
}

/// A result for the share sheet, encoded only when it is shared.
struct ShareableImage: Transferable {
    let image: RGBAImage
    let png: Bool

    static var transferRepresentation: some TransferRepresentation {
        DataRepresentation(exportedContentType: .png) { item in
            guard let data = item.image.pngData() else { throw CocoaError(.fileWriteUnknown) }
            return data
        }
        .exportingCondition { $0.png }
        .suggestedFileName("LLMHub.png")
        DataRepresentation(exportedContentType: .jpeg) { item in
            guard let data = item.image.jpegData() else { throw CocoaError(.fileWriteUnknown) }
            return data
        }
        .exportingCondition { !$0.png }
        .suggestedFileName("LLMHub.jpg")
    }
}

// MARK: - Shared views

extension View {
    /// Liquid Glass card on iOS 26 and later, material before.
    @ViewBuilder
    func imageToolGlassCard(cornerRadius: CGFloat = 16) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        if #available(iOS 26.0, *) {
            glassEffect(.regular, in: shape)
        } else {
            background(.ultraThinMaterial, in: shape)
                .overlay(shape.stroke(Color.white.opacity(0.16), lineWidth: 1))
        }
    }

    /// Liquid Glass circle on iOS 26 and later, material before. Not interactive glass: the hold-to-compare button
    /// that uses it needs its own press gesture, and interactive glass takes the touch first.
    @ViewBuilder
    func imageToolGlassCircle() -> some View {
        if #available(iOS 26.0, *) {
            glassEffect(.regular, in: Circle())
        } else {
            background(.ultraThinMaterial, in: Circle())
                .overlay(Circle().stroke(Color.white.opacity(0.18), lineWidth: 1))
        }
    }
}

/// Shown when no model of the feature is downloaded yet.
struct ImageToolGateView: View {
    @EnvironmentObject var settings: AppSettings
    let icon: String
    let titleKey: String
    let descriptionKey: String
    let onDownload: () -> Void

    var body: some View {
        VStack(spacing: 20) {
            Image(systemName: icon)
                .font(.system(size: 56, weight: .semibold))
                .foregroundStyle(.secondary)
            Text(settings.localized(titleKey))
                .font(.title3.bold())
                .multilineTextAlignment(.center)
            Text(settings.localized(descriptionKey))
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
            Button(action: onDownload) {
                Text(settings.localized("download_models"))
                    .frame(maxWidth: .infinity)
                    .frame(height: 52)
            }
            .foregroundStyle(.white)
            .liquidGlassPrimaryButton(cornerRadius: 12)
            .padding(.horizontal, 32)
            .accessibilityIdentifier("image_tool_download_models")
        }
        .padding()
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

/// The transparency checkerboard behind a cut-out.
struct CheckerboardBackground: View {
    var square: CGFloat = 12

    var body: some View {
        Canvas { context, size in
            context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(Color(white: 0.85)))
            let columns = Int((size.width / square).rounded(.up))
            let rows = Int((size.height / square).rounded(.up))
            var path = Path()
            for row in 0..<rows {
                for column in 0..<columns where (row + column) % 2 == 0 {
                    path.addRect(CGRect(x: CGFloat(column) * square, y: CGFloat(row) * square, width: square, height: square))
                }
            }
            context.fill(path, with: .color(Color(white: 0.65)))
        }
    }
}

/// A round "hold to compare" button: shows the photo before the latest change while pressed.
struct HoldToCompareButton: View {
    @EnvironmentObject var settings: AppSettings
    let labelKey: String
    @Binding var isPressed: Bool

    var body: some View {
        Image(systemName: "square.split.2x1")
            .font(.system(size: 18, weight: .semibold))
            .foregroundStyle(.white)
            .frame(width: 44, height: 44)
            .imageToolGlassCircle()
            .contentShape(Circle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { _ in if !isPressed { isPressed = true } }
                    .onEnded { _ in isPressed = false }
            )
            .accessibilityLabel(settings.localized(labelKey))
            .accessibilityAddTraits(.isButton)
    }
}

/// A short message over the bottom of a screen that hides itself.
struct ImageToolToast: View {
    @Binding var message: String?

    var body: some View {
        if let message {
            Text(message)
                .font(.subheadline)
                .foregroundStyle(.white)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 16)
                .padding(.vertical, 10)
                .imageToolGlassCard(cornerRadius: 14)
                .padding(.horizontal, 24)
                .padding(.bottom, 96)
                .onTapGesture { self.message = nil }
                .task(id: message) {
                    try? await Task.sleep(nanoseconds: 3_500_000_000)
                    if self.message == message { self.message = nil }
                }
                .transition(.opacity)
        }
    }
}

/// Settings for an image tool: the model, where it runs (GPU with CPU fallback, or CPU) and Load / Unload.
struct ImageToolSettingsSheet: View {
    @EnvironmentObject var settings: AppSettings
    @Environment(\.dismiss) private var dismiss
    let models: [AIModel]
    @Binding var selectedModelId: String
    @Binding var useGpu: Bool
    let isLoaded: Bool
    let isLoading: Bool
    let isBusy: Bool
    let onLoad: () -> Void
    let onUnload: () -> Void

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 20) {
                    VStack(alignment: .leading, spacing: 12) {
                        Text(settings.localized("select_model_title"))
                            .font(.headline)
                        Picker(settings.localized("select_model_title"), selection: $selectedModelId) {
                            ForEach(models) { model in
                                Text(model.name).tag(model.id)
                            }
                        }
                        .pickerStyle(.menu)
                        .tint(ApolloPalette.accentStrong)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .disabled(isBusy || isLoading)
                        .accessibilityIdentifier("image_tool_model_picker")

                        Text(settings.localized("image_tool_backend"))
                            .font(.headline)
                            .padding(.top, 4)
                        Picker(settings.localized("image_tool_backend"), selection: $useGpu) {
                            Text(verbatim: "GPU").tag(true)
                            Text(verbatim: "CPU").tag(false)
                        }
                        .pickerStyle(.segmented)
                        .disabled(isBusy || isLoading)
                        .accessibilityIdentifier("image_tool_backend_picker")
                    }
                    .padding()
                    .imageToolGlassCard(cornerRadius: 14)

                    VStack(spacing: 12) {
                        Button {
                            onLoad()
                            dismiss()
                        } label: {
                            Text(settings.localized(isLoading ? "model_loading" : (isLoaded ? "reload_model" : "load_model")))
                                .frame(maxWidth: .infinity)
                                .frame(height: 50)
                        }
                        .liquidGlassPrimaryButton(cornerRadius: 12)
                        .disabled(models.isEmpty || isLoading || isBusy)

                        if isLoaded {
                            Button(role: .destructive) {
                                onUnload()
                                dismiss()
                            } label: {
                                Text(settings.localized("unload_model"))
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 50)
                            }
                            .background(
                                RoundedRectangle(cornerRadius: 12)
                                    .fill(ApolloPalette.destructive.opacity(0.10))
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 12)
                                    .stroke(ApolloPalette.destructive.opacity(0.9), lineWidth: 1)
                            )
                            .foregroundStyle(ApolloPalette.destructive.opacity(0.98))
                            .disabled(isBusy)
                        }
                    }
                }
                .padding()
            }
            .apolloScreenBackground()
            .navigationTitle(settings.localized("feature_settings_title"))
            .navigationBarTitleDisplayMode(.inline)
            .apolloNavigationBackground()
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(settings.localized("close")) { dismiss() }
                }
            }
        }
    }
}
