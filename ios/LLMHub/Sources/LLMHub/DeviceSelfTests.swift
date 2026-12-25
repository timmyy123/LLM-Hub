#if DEBUG
import AVFoundation
import CryptoKit
import Foundation
import LlamaCppRuntime
import ModelZoo
import SQLite3
import UIKit

/// Device checks that download real models and run them on this device's GPU. ImageExtrasDeviceTests runs them
/// through XCTest. Launching a Debug build with `-LLMHubSelfTest encoders,llama` (or `lfm3,lfm3-vl`) runs them without XCTest, e.g. on a
/// Mac as "Designed for iPad", where hosted test bundles do not bootstrap. `gemma4` runs Gemma 4 E2B on LiteRT-LM. Results go to stdout and
/// Documents/llmhub-self-test.log, ending with `SELF_TEST PASS` or `SELF_TEST FAIL`.
@MainActor
enum DeviceSelfTests {
    private static var documents: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    static func runFromLaunchArguments() {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: "-LLMHubSelfTest"), index + 1 < arguments.count else { return }
        let checks = arguments[index + 1].split(separator: ",").map(String.init)
        let logFile = documents.appendingPathComponent("llmhub-self-test.log")
        try? FileManager.default.removeItem(at: logFile)
        Task { @MainActor in
            var failures = [String]()
            for check in checks {
                do {
                    switch check {
                    case "encoders": failures += try await checkImportedClipGAndT5(download: true)
                    case "llama": failures += try await checkGgufOnMetal()
                    case "lfm3": failures += try await checkLfm3Text()
                    case "lfm3-vl": failures += try await checkLfm3Vision()
                    case "gemma4": failures += try await checkGemma4LiteRT()
                    case "aion-gguf": failures += try await checkAionGguf()
                    case "aion": failures += try await checkAionLiteRT(gpu: true)
                    case "aion-cpu": failures += try await checkAionLiteRT(gpu: false)
                    case "aion-clean":
                        // Staged and catalog test copies, plus downloads an interrupted run left in tmp.
                        let fm = FileManager.default
                        try? fm.removeItem(at: documents.appendingPathComponent("aion.litertlm"))
                        try? fm.removeItem(at: documents.appendingPathComponent("llmhub-test-Aion-1.0-Instruct-2.3B_q8_ekv4096.litertlm"))
                        for name in (try? fm.contentsOfDirectory(atPath: NSTemporaryDirectory())) ?? [] where name.hasPrefix("CFNetworkDownload") {
                            try? fm.removeItem(atPath: (NSTemporaryDirectory() as NSString).appendingPathComponent(name))
                        }
                    case "aion-catalog": failures += try await checkAionCatalogLiteRT()
                    case "whisper": failures += try await checkWhisper()
                    case "scopes": failures += try await checkSettingsScopes()
                    case "flash-moe": failures += try await checkFlashStreamingMoe()
                    case "flash-moe-gpu": failures += try await checkFlashStreamingGpuPrefill()
                    case "lfm3-audio-voice": failures += try await checkLfm3Speech(omni: false)
                    case "lfm3-omni-voice": failures += try await checkLfm3Speech(omni: true)
                    case "chat-video": failures += try await checkChatVideo()
                    case "chat-video-long": failures += try await checkChatVideo(long: true)
                    case "inkling": failures += try await checkInkling()
                    case "inkling-clean": removeInklingTestModel()
                    default: failures.append("Unknown self-test \(check)")
                    }
                } catch {
                    failures.append("\(check) threw \(error)")
                }
            }
            failures.forEach { log("FAILURE: \($0)") }
            log(failures.isEmpty ? "SELF_TEST PASS" : "SELF_TEST FAIL")
            exit(failures.isEmpty ? 0 : 1)
        }
    }

    static func log(_ line: String) {
        print(line)
        NSLog("%@", line)
        let file = documents.appendingPathComponent("llmhub-self-test.log")
        let data = Data((line + "\n").utf8)
        if let handle = try? FileHandle(forWritingTo: file) {
            handle.seekToEndOfFile(); handle.write(data); try? handle.close()
        } else {
            try? data.write(to: file)
        }
    }

    // MARK: - Imported CLIP-G and T5

    /// SDXL (CLIP-G) and SD3.5 (CLIP-G and T5) through the import path: importing the model's own encoder file keeps
    /// the output, and an altered copy changes it. Returns failures; models that are not downloaded fail unless
    /// [download] is set, which downloads SSD-1B and SD3.5 Medium (about 11.5 GB).
    static func checkImportedClipGAndT5(download: Bool) async throws -> [String] {
        var failures = [String]()
        let models = ModelStorage.root
        let store = ImageExtrasStore.shared
        let backend = StableDiffusionBackend.shared
        let original = store.options
        defer {
            backend.unloadModel()
            for asset in store.options.assets { store.remove(asset.id) }
            store.options = original
        }
        let cases: [(String, [ImageExtra.Kind])] = [("ssd_1b_q6p_q8p.ckpt", [.clipG]), ("sd3_medium_3.5_q8p.ckpt", [.clipG, .textEncoder])]
        for (modelID, kinds) in cases {
            guard let model = ModelData.allModels().first(where: { $0.id == modelID }),
                  let specification = ModelZoo.specificationForModel(modelID) else {
                failures.append("No model \(modelID)"); continue
            }
            if !StableDiffusionBackend.isModelDownloaded(modelId: modelID) {
                guard download else { failures.append("\(model.name) is not downloaded"); continue }
                let started = Date()
                try await ModelDownloader.shared.downloadModel(model, hfToken: nil, destinationDir: models) { _ in }
                log("ENCODER_TEST: downloaded \(model.name) in \(Int(Date().timeIntervalSince(started))) s")
            }
            backend.unloadModel()
            for asset in store.options.assets { store.remove(asset.id) }
            store.options = ImageGenerationOptions()
            try await backend.loadModel(model)
            let baseline = try await render("\(model.name) baseline")

            for kind in kinds {
                // The encoder file this model downloaded (CLIP-G is OpenCLIP bigG; T5 is T5-XXL), at Draw Things' own path.
                let downloaded = ModelZoo.filesToDownload(specification).map(\.file)
                guard let file = downloaded.first(where: { kind == .textEncoder ? $0.hasPrefix("t5_") : $0.contains("bigg14") }) else {
                    failures.append("No \(kind.rawValue) among \(downloaded)"); continue
                }
                let source = URL(fileURLWithPath: ModelZoo.filePathForModelDownloaded(file))
                guard FileManager.default.fileExists(atPath: source.path) else {
                    let listing = (try? FileManager.default.contentsOfDirectory(atPath: models.path)) ?? []
                    failures.append("\(file) is not at \(source.path); Models contains \(listing.sorted())"); continue
                }
                let altered = documents.appendingPathComponent("llmhub-test-altered-\(kind.rawValue).ckpt")
                defer { try? FileManager.default.removeItem(at: altered) }
                try? FileManager.default.removeItem(at: altered)
                try FileManager.default.copyItem(at: source, to: altered)
                try alterEncoder(altered, kind: kind)

                // The identical encoder is the model's own file, imported as a user would pick it.
                try await store.importFile(source, kind: kind, modelID: modelID)
                let same = try await render("\(model.name) identical \(kind.rawValue)")
                store.options.assets[store.options.assets.count - 1].enabled = false
                try await store.importFile(altered, kind: kind, modelID: modelID)
                let changed = try await render("\(model.name) altered \(kind.rawValue)")
                for asset in store.options.assets where asset.kind == kind { store.remove(asset.id) }

                let sameDistance = try pixelDistance(same, baseline)
                let changedDistance = try pixelDistance(changed, baseline)
                log("ENCODER_TEST: \(model.name) \(kind.rawValue) identical=\(sameDistance) altered=\(changedDistance)")
                if changedDistance <= 0.01 { failures.append("An altered \(kind.rawValue) must change \(model.name) (distance \(changedDistance))") }
                if sameDistance >= changedDistance * 0.25 {
                    failures.append("An identical \(kind.rawValue) must keep \(model.name)'s output (identical \(sameDistance), altered \(changedDistance))")
                }
            }
            backend.unloadModel()
        }
        return failures
    }

    private static func render(_ label: String) async throws -> Data {
        let started = Date()
        let image = try await StableDiffusionBackend.shared.generateImage(prompt: "a red ceramic teapot on a wooden table", steps: 2, seed: 12345)
        guard let png = image?.pngData() else { throw CocoaError(.fileReadCorruptFile) }
        try? png.write(to: documents.appendingPathComponent("llmhub-self-test-\(label.replacingOccurrences(of: " ", with: "_")).png"))
        log("ENCODER_TEST: \(label) rendered in \(Int(Date().timeIntervalSince(started))) s, bytes=\(png.count)")
        return png
    }

    /// Zeroes CLIP-G's text projection (as the Android SDXL test does), or sets T5's final RMSNorm scale to 1.
    static func alterEncoder(_ file: URL, kind: ImageExtra.Kind) throws {
        var database: OpaquePointer?
        guard sqlite3_open(file.path, &database) == SQLITE_OK else { throw CocoaError(.fileReadCorruptFile) }
        defer { sqlite3_close(database) }
        let sql: String
        if kind == .textEncoder {
            // The quantized checkpoint compresses this vector; an uncompressed f16 row (type 1) of the same shape replaces it.
            let ones = String(repeating: "003C", count: 4096) // f16 1.0, little-endian
            sql = "UPDATE tensors SET type = 1, data = X'\(ones)' WHERE name = '__text_model__[t-final_norm-0-0]'"
        } else {
            sql = "UPDATE tensors SET data = zeroblob(length(data)) WHERE name = 'text_projection'"
        }
        guard sqlite3_exec(database, sql, nil, nil, nil) == SQLITE_OK, sqlite3_changes(database) == 1 else {
            throw CocoaError(.fileWriteUnknown)
        }
    }

    /// Mean absolute RGB difference of two PNGs, from 0 to 1.
    static func pixelDistance(_ a: Data, _ b: Data) throws -> Double {
        func pixels(_ data: Data) throws -> [UInt8] {
            guard let image = UIImage(data: data)?.cgImage else { throw CocoaError(.fileReadCorruptFile) }
            var buffer = [UInt8](repeating: 0, count: image.width * image.height * 4)
            guard let context = CGContext(data: &buffer, width: image.width, height: image.height, bitsPerComponent: 8,
                                          bytesPerRow: image.width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { throw CocoaError(.fileReadCorruptFile) }
            context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
            return buffer
        }
        let (x, y) = (try pixels(a), try pixels(b))
        guard x.count == y.count else { return 1 }
        var total = 0
        for i in stride(from: 0, to: x.count, by: 4) { for c in 0..<3 { total += abs(Int(x[i + c]) - Int(y[i + c])) } }
        return Double(total) / Double(x.count / 4 * 3 * 255)
    }

    // MARK: - llama.cpp on Metal

    /// Downloads LFM-2.5 1.2B Q4_0 (pinned, SHA-256 checked), loads every layer on the GPU, and asks a one-word question
    /// through the model's chat template. Returns failures.
    static func checkGgufOnMetal() async throws -> [String] {
        let file = documents.appendingPathComponent("llmhub-test-LFM2.5-1.2B-Instruct-Q4_0.gguf")
        defer { try? FileManager.default.removeItem(at: file) }
        let url = URL(string: "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/8ed288026e23958ad9dfa92d53ed773a8eee7125/LFM2.5-1.2B-Instruct-Q4_0.gguf")!
        let (temporary, _) = try await URLSession.shared.download(from: url)
        try? FileManager.default.removeItem(at: file)
        try FileManager.default.moveItem(at: temporary, to: file)
        let digest = try sha256(file)
        guard digest == "2ea801949d760cdf1a2cc04a54262c22c3c0c54f0769d57760c9adeb0e59233f" else { return ["GGUF SHA-256 mismatch: \(digest)"] }

        let backend = DirectLlamaCppBackend.shared
        let started = Date()
        try await backend.load(path: file.path, projector: nil, contextSize: 2048, gpuLayers: 99)
        defer { Task { await backend.unload() } }
        guard let prompt = await backend.applyChatTemplate(systemPrompt: nil, userPrompt: "What is the capital of France? Answer in one word.") else {
            return ["No chat template"]
        }
        var reply = ""
        for try await update in await backend.stream(prompt: prompt, maxTokens: 32, temperature: 0, topK: 1, topP: 1, stopSequences: []) {
            reply = update.text
        }
        log("LLAMA_TEST: reply=\(reply.prefix(200)) seconds=\(Int(Date().timeIntervalSince(started)))")
        return reply.localizedCaseInsensitiveContains("Paris") ? [] : ["Unexpected answer: \(reply)"]
    }

    // MARK: - LFM3 (llama.cpp b11946)

    private static let lfm3TextURL = "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-QAD-Q4_0.gguf"
    private static let lfm3TextSHA256 = "43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452"
    private static let lfm3VisionURL = "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/LFM3-VL-2B-QAD-Q4_0.gguf"
    private static let lfm3VisionSHA256 = "621c455376cb96a20891697deb9975c6fb47dd5ea98ed3ad1f3b7e8f24f0b1e6"
    private static let lfm3ProjectorURL = "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/7c3b4a43c9023e80bf234fec5e826a3365c8dda8/mmproj-LFM3-VL-2B-Q8_0.gguf"
    private static let lfm3ProjectorSHA256 = "c5c5b58d544a18da919172d2d0368090ea1a4a351b6feb7f8a326a264a5918ab"
    /// llama.cpp's own vision test photo: the New York Times front page of July 21, 1969 ("MEN WALK ON MOON").
    private static let newspaperURL = "https://raw.githubusercontent.com/ggml-org/llama.cpp/8ca4060b7e30e76baaa5670ee1ec1b760b7f8552/tools/mtmd/test-1.jpeg"
    private static let newspaperSHA256 = "2dff664c0c8aaea18aff8cbe7e868845b775e90cdd7a0bac98df709b131deaa3"

    /// Downloads LFM3 1.7B Q4_0 (pinned, SHA-256 checked, about 1.05 GB), loads every layer on the GPU, and checks
    /// answers through the app's LFM3 prompt format: a direct answer, a chat history in the app's ChatML shape, and an
    /// answer after `<think>` reasoning. Returns failures.
    static func checkLfm3Text() async throws -> [String] {
        let model = try await downloadPinned(lfm3TextURL, sha256: lfm3TextSHA256)
        defer { try? FileManager.default.removeItem(at: model) }
        let backend = DirectLlamaCppBackend.shared
        let started = Date()
        try await backend.load(path: model.path, projector: nil, contextSize: 4096, gpuLayers: 99)
        defer { Task { await backend.unload() } }

        var failures = [String]()
        let question = "What is the capital of France? Answer in one word."
        let direct = try await lfm3Reply(
            LLMBackend.buildLfm3Prompt(prompt: question, systemPrompt: nil, thinkingEnabled: false), maxTokens: 32)
        log("LFM3_TEST: direct reply=\(direct.prefix(200))")
        if !direct.localizedCaseInsensitiveContains("Paris") { failures.append("LFM3 direct answer: \(direct)") }

        // The shape ChatScreen builds for every "lfm" model, normalized by LLMBackend for LFM3.
        let chat = "<|startoftext|>\n<|im_start|>user\nMy name is Ada.<|im_end|>\n<|im_start|>assistant\nNice to meet you, Ada!<|im_end|>\n<|im_start|>user\nWhat is my name? Answer in one word.<|im_end|>\n<|im_start|>assistant\n"
        let remembered = try await lfm3Reply(
            LLMBackend.buildLfm3Prompt(prompt: chat, systemPrompt: nil, thinkingEnabled: false), maxTokens: 32)
        log("LFM3_TEST: history reply=\(remembered.prefix(200))")
        if !remembered.localizedCaseInsensitiveContains("Ada") { failures.append("LFM3 history answer: \(remembered)") }

        let reasoned = try await lfm3Reply(
            LLMBackend.buildLfm3Prompt(prompt: question, systemPrompt: nil, thinkingEnabled: true), maxTokens: 2048)
        let answer = reasoned.components(separatedBy: "</think>").dropFirst().joined(separator: "</think>")
        log("LFM3_TEST: reasoning chars=\(reasoned.count) answer=\(answer.prefix(200)) seconds=\(Int(Date().timeIntervalSince(started)))")
        if !reasoned.contains("</think>") {
            failures.append("LFM3 reasoning did not reach </think> in 2048 tokens: \(reasoned.suffix(200))")
        } else if !answer.localizedCaseInsensitiveContains("Paris") {
            failures.append("LFM3 answer after reasoning: \(answer)")
        }
        return failures
    }

    /// Downloads LFM3-VL 2B Q4_0 and its Q8_0 projector (pinned, SHA-256 checked, about 1.25 GB), loads every layer on
    /// the GPU, and asks for the color of a drawn red circle and the headline of a photographed newspaper, with the
    /// image inside the user turn. Returns failures.
    static func checkLfm3Vision() async throws -> [String] {
        let model = try await downloadPinned(lfm3VisionURL, sha256: lfm3VisionSHA256)
        defer { try? FileManager.default.removeItem(at: model) }
        let projector = try await downloadPinned(lfm3ProjectorURL, sha256: lfm3ProjectorSHA256)
        defer { try? FileManager.default.removeItem(at: projector) }
        let backend = DirectLlamaCppBackend.shared
        let started = Date()
        try await backend.load(path: model.path, projector: projector.path, contextSize: 4096, gpuLayers: 99)
        defer { Task { await backend.unload() } }

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let image = UIGraphicsImageRenderer(size: CGSize(width: 448, height: 448), format: format).image { context in
            UIColor.white.setFill()
            context.fill(CGRect(x: 0, y: 0, width: 448, height: 448))
            UIColor.red.setFill()
            context.cgContext.fillEllipse(in: CGRect(x: 74, y: 74, width: 300, height: 300))
        }
        guard let jpeg = image.jpegData(compressionQuality: 0.95) else { return ["Could not encode the test image"] }
        let prompt = LLMBackend.insertingLfm3ImageMarker(
            DirectLlamaCppBackend.mediaMarker,
            into: LLMBackend.buildLfm3Prompt(
                prompt: "What color is the circle in this image? Answer in one word.",
                systemPrompt: nil, thinkingEnabled: false))
        let reply = try await lfm3Reply(prompt, imageData: jpeg, maxTokens: 32)
        log("LFM3_VL_TEST: reply=\(reply.prefix(200)) seconds=\(Int(Date().timeIntervalSince(started)))")
        var failures = reply.localizedCaseInsensitiveContains("red") ? [String]() : ["LFM3-VL answer: \(reply)"]

        let photo = try await downloadPinned(newspaperURL, sha256: newspaperSHA256)
        defer { try? FileManager.default.removeItem(at: photo) }
        let headlinePrompt = LLMBackend.insertingLfm3ImageMarker(
            DirectLlamaCppBackend.mediaMarker,
            into: LLMBackend.buildLfm3Prompt(
                prompt: "What is the main headline of this newspaper? Reply with the headline only.",
                systemPrompt: nil, thinkingEnabled: false))
        let headline = try await lfm3Reply(headlinePrompt, imageData: try Data(contentsOf: photo), maxTokens: 48)
        log("LFM3_VL_TEST: headline=\(headline.prefix(200)) seconds=\(Int(Date().timeIntervalSince(started)))")
        if !headline.localizedCaseInsensitiveContains("moon") { failures.append("LFM3-VL headline: \(headline)") }
        return failures
    }

    // MARK: - AI Chat video

    /// AI Chat's video input through LLMBackend.generate, as the chat sends it (the question as typed, the video as the
    /// attachment), for the video models already downloaded here (LFM3 Omni GGUF, Gemma 4 / 3n LiteRT-LM); nothing is
    /// downloaded. Documents/chat_test_video.mp4: 8 s, a red circle for 4 s then a blue square, "The secret word is
    /// banana." spoken from 1 s.
    /// `long`: chat_test_video_long.mp4 (25 s: the circle for 12 s, then the square), so the chat's 20 s cap applies,
    /// for the GGUF video models here (LFM3 VL and LFM3 Omni).
    static func checkChatVideo(long: Bool = false) async throws -> [String] {
        let name = long ? "chat_test_video_long.mp4" : "chat_test_video.mp4"
        let video = documents.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: video.path) else { return ["No \(name) in Documents"] }
        let llm = LLMBackend.shared
        let models = ModelData.models.filter { model in
            !model.isDependencyOnly && model.takesVideo && llm.isModelAvailableLocally(model) && (long
                ? (model.name == "LFM3 Omni 2B (Q4_0)" || model.name == "LFM3 VL 2B (Q4_0)")
                : (model.name == "LFM3 Omni 2B (Q4_0)" || model.modelFormat == .litertlm))
        }
        log("CHAT_VIDEO: models \(models.map(\.name))")
        if models.isEmpty { return ["No downloaded video model"] }
        var failures = [String]()
        for model in models {
            llm.settingsScope = nil
            llm.contextWindow = 8192
            llm.maxTokens = 8192
            llm.enableVision = true
            llm.enableAudio = true
            llm.enableThinking = false
            let loadStart = Date()
            do {
                try await llm.loadModel(model)
            } catch {
                failures.append("\(model.name): load failed \(error.localizedDescription)")
                continue
            }
            log("CHAT_VIDEO: \(model.name) loaded in \(Int(Date().timeIntervalSince(loadStart) * 1000)) ms")
            let question = "What shapes and colors appear in this video, in order? What secret word is spoken?"
            let started = Date()
            var reply = ""
            var firstToken: Double = -1
            do {
                try await llm.generate(prompt: question, imageURL: video, maxTokensOverride: 160) { text, _, _ in
                    if firstToken < 0 && !text.isEmpty { firstToken = Date().timeIntervalSince(started) }
                    reply = text
                }
            } catch {
                failures.append("\(model.name): \(error.localizedDescription)")
            }
            let clean = reply.replacingOccurrences(of: "\n", with: " ")
            log(String(format: "CHAT_VIDEO: %@ first token %.1f s, total %.1f s, footprint %d MB, reply: %@",
                       model.name, firstToken, Date().timeIntervalSince(started), footprintMB(), String(clean.prefix(400))))
            for word in ["red", "blue"] where !reply.localizedCaseInsensitiveContains(word) {
                failures.append("\(model.name) did not mention \(word)")
            }
            if !reply.localizedCaseInsensitiveContains("banana") { failures.append("\(model.name) did not hear the secret word") }
            llm.unloadModel()
        }
        return failures
    }

    // MARK: - Gemma 4 (LiteRT-LM)

    private static let gemma4URL = "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/a4a831c060880f3733135ad22f10e0e9f758f45d/gemma-4-E2B-it.litertlm"
    private static let gemma4SHA256 = "181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c"

    /// Downloads Gemma 4 E2B (pinned, SHA-256 checked, about 2.6 GB), loads it on the GPU with MTP as the app does,
    /// and checks a direct answer and one after thinking. Returns failures.
    static func checkGemma4LiteRT() async throws -> [String] {
        let model = try await downloadPinned(gemma4URL, sha256: gemma4SHA256)
        defer { try? FileManager.default.removeItem(at: model) }
        let backend = LiteRTLMBackend.shared
        let started = Date()
        try await backend.loadModel(
            at: model.path, modelName: "Gemma 4 E2B (LiteRT-LM)", supportsVision: true, supportsAudio: false, maxTokens: 4096)
        log("GEMMA4_TEST: loaded in \(Int(Date().timeIntervalSince(started))) s")

        var failures = [String]()
        for thinking in [false, true] {
            var reply = ""
            var speed = 0.0
            try await backend.generateStream(
                prompt: "What is the capital of France? Answer in one word.", imageURL: nil, audioURL: nil, systemPrompt: nil,
                temperature: 0, topK: 1, topP: 1, useThinking: thinking, enableAgentTools: false
            ) { text, _, tokensPerSecond in reply = text; speed = tokensPerSecond }
            log("GEMMA4_TEST: thinking=\(thinking) tok/s=\(Int(speed)) reply=\(reply.suffix(200))")
            if !reply.localizedCaseInsensitiveContains("Paris") { failures.append("Gemma 4 thinking=\(thinking): \(reply.suffix(200))") }
        }
        await backend.unload()
        return failures
    }

    // MARK: - Whisper (whisper.cpp)

    /// Speaks a sentence with the system synthesizer into a file and transcribes it with the downloaded Whisper model
    /// through the app's Whisper backend, as the Transcriber loads it. Checks the words come back.
    static func checkWhisper() async throws -> [String] {
        guard let model = ModelData.allModels().first(where: { $0.isWhisperModel && ModelData.isModelFullyAvailableLocally($0) }) else {
            return ["Download a Whisper model in the app first"]
        }
        let modelDir = try SimplifiedFileManager.shared.getModelFolderURL(modelId: model.id, framework: .llamaCpp)
        let fileName = URL(string: model.url)?.lastPathComponent ?? "ggml-model.bin"
        let started = Date()
        try await WhisperBackend.shared.load(modelPath: modelDir.appendingPathComponent(fileName).path, modelName: model.name)
        log("WHISPER: \(model.name) loaded in \(String(format: "%.1f", Date().timeIntervalSince(started))) s")
        defer { WhisperBackend.shared.unload() }

        let sentence = "The quick brown fox jumps over the lazy dog near the river bank."
        let audio = FileManager.default.temporaryDirectory.appendingPathComponent("llmhub-whisper-test.caf")
        try? FileManager.default.removeItem(at: audio)
        defer { try? FileManager.default.removeItem(at: audio) }
        try await synthesize(sentence, to: audio)

        let t0 = Date()
        let text = try await WhisperBackend.shared.transcribeFile(url: audio)
        log("WHISPER: \(String(format: "%.1f", Date().timeIntervalSince(t0))) s text=\(text.prefix(200))")
        let words = ["quick", "brown", "fox", "lazy", "dog"]
        let missing = words.filter { !text.localizedCaseInsensitiveContains($0) }
        return missing.count <= 1 ? [] : ["Whisper transcript missing \(missing): \(text.prefix(200))"]
    }

    private static func synthesize(_ text: String, to url: URL) async throws {
        let synthesizer = AVSpeechSynthesizer()
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = AVSpeechSynthesisVoice(language: "en-US")
        var file: AVAudioFile?
        var writeError: Error?
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            var finished = false
            synthesizer.write(utterance) { buffer in
                guard let pcm = buffer as? AVAudioPCMBuffer else { return }
                if pcm.frameLength == 0 {
                    if !finished { finished = true; done.resume() }
                    return
                }
                do {
                    if file == nil { file = try AVAudioFile(forWriting: url, settings: pcm.format.settings) }
                    try file?.write(from: pcm)
                } catch { writeError = error }
            }
        }
        file = nil
        if let writeError { throw writeError }
    }

    // MARK: - Per-feature settings (ModelSettingsScope)

    /// AI Chat and Writing Aid keep their own GPU layers, flash streaming and thinking level for the same model; each
    /// load uses its own feature's values, switching feature reloads the model, and a feature load starts from the
    /// default sampling. Uses the downloaded LFM3 1.7B (and LFM2.5-8B-A1B, a MoE, for flash streaming if present).
    /// The user's own values for these keys are restored afterwards.
    static func checkSettingsScopes() async throws -> [String] {
        let backend = LLMBackend.shared
        guard let model = ModelData.allModels().first(where: { $0.name == "LFM3 1.7B (Q4_0)" && backend.isModelAvailableLocally($0) }) else {
            return ["Download LFM3 1.7B (Q4_0) in the app first"]
        }
        let writing = ModelSettingsScope.writingAid
        let defaults = UserDefaults.standard
        let moe = ModelData.allModels().first(where: { $0.name.hasPrefix("LFM2.5-8B-A1B") && backend.isModelAvailableLocally($0) })
        var keys = [LLMBackend.gpuLayersKey(for: model, scope: nil), LLMBackend.gpuLayersKey(for: model, scope: writing),
                    ModelSettingsScope.key("thinking_effort_muse", nil), ModelSettingsScope.key("thinking_effort_muse", writing)]
        if let moe { keys += [LLMBackend.flashStreamingKey(for: moe, scope: nil), LLMBackend.flashStreamingKey(for: moe, scope: writing)] }
        let saved = keys.map { defaults.object(forKey: $0) }
        defer {
            for (key, value) in zip(keys, saved) {
                if let value { defaults.set(value, forKey: key) } else { defaults.removeObject(forKey: key) }
            }
            backend.settingsScope = nil
        }
        var failures = [String]()
        let maxLayers = backend.modelMaxGpuLayers(for: model)
        defaults.set(maxLayers, forKey: LLMBackend.gpuLayersKey(for: model, scope: nil))
        defaults.set(5, forKey: LLMBackend.gpuLayersKey(for: model, scope: writing))

        func ask(_ label: String) async throws {
            var reply = ""
            try await backend.generate(prompt: "What is the capital of France? Answer in one word.", maxTokensOverride: 64) { text, _, _ in reply = text }
            log("SCOPES: \(label) reply=\(reply.prefix(120))")
            if !reply.localizedCaseInsensitiveContains("Paris") { failures.append("\(label) answer: \(reply.prefix(120))") }
        }

        // AI Chat: all layers on the GPU.
        backend.settingsScope = nil
        backend.selectedBackend = "GPU"
        backend.contextWindow = 2048
        backend.enableThinking = false
        try await backend.loadModel(model)
        let chatSignature = backend.loadedSignature ?? ""
        log("SCOPES: chat signature \(chatSignature)")
        if !chatSignature.hasPrefix("chat|") || !chatSignature.hasSuffix("|\(maxLayers)|false") {
            failures.append("AI Chat load did not use AI Chat's \(maxLayers) layers: \(chatSignature)")
        }
        try await ask("chat")

        // Writing Aid: same model, its own 5 layers; the loaded model must be reloaded, and sampling reset.
        backend.topK = 5
        backend.temperature = 0.2
        backend.prepareFeatureLoad(scope: writing)
        if backend.topK != 64 || backend.temperature != 1.0 || backend.enableAgentTools {
            failures.append("Feature load kept another feature's sampling or agent tools")
        }
        backend.contextWindow = 2048
        backend.enableThinking = false
        if !backend.needsLoad(model) { failures.append("Writing Aid would reuse AI Chat's load") }
        try await backend.loadModel(model)
        let writingSignature = backend.loadedSignature ?? ""
        log("SCOPES: writing signature \(writingSignature)")
        if !writingSignature.hasPrefix(writing + "|") || !writingSignature.hasSuffix("|5|false") {
            failures.append("Writing Aid load did not use its own 5 layers: \(writingSignature)")
        }
        if backend.needsLoad(model) { failures.append("Writing Aid reloads its own load") }
        try await ask("writing")

        // Thinking level: one value per feature.
        ThinkingLevels.setSavedEffort(.muse, ThinkingLevels.low, scope: nil)
        ThinkingLevels.setSavedEffort(.muse, ThinkingLevels.high, scope: writing)
        if ThinkingLevels.savedEffort(.muse, scope: nil) == ThinkingLevels.savedEffort(.muse, scope: writing) {
            failures.append("Thinking level shared between AI Chat and Writing Aid")
        }
        // Flash streaming: one switch per feature (MoE only).
        if let moe, let path = try? backend.resolveModelGGUFPath(for: moe) {
            defaults.set(false, forKey: LLMBackend.flashStreamingKey(for: moe, scope: nil))
            defaults.set(true, forKey: LLMBackend.flashStreamingKey(for: moe, scope: writing))
            let chatFlash = LLMBackend.flashStreamingEnabled(for: moe, path: path, scope: nil)
            let writingFlash = LLMBackend.flashStreamingEnabled(for: moe, path: path, scope: writing)
            log("SCOPES: flash streaming chat=\(chatFlash) writing=\(writingFlash)")
            if chatFlash || !writingFlash { failures.append("Flash streaming shared between AI Chat and Writing Aid") }
        }
        // Back to AI Chat: reloaded with AI Chat's layers again.
        backend.settingsScope = nil
        if !backend.needsLoad(model) { failures.append("AI Chat would reuse Writing Aid's load") }
        try await backend.loadModel(model)
        if backend.loadedSignature != chatSignature { failures.append("AI Chat reload differs: \(backend.loadedSignature ?? "")") }
        backend.unloadModel()
        return failures
    }

    // MARK: - Aion (llama.cpp b13708 with llmhub-aion.patch)

    private static let aionURL = "https://huggingface.co/timmyboy26/aion-1.0-instruct-2.3b-q4_0-gguf/resolve/b783c0eec446e1c4f02b60d2ca7a6e60e0533d7f/Aion-1.0-Instruct-2.3B-Q4_0.gguf"
    private static let aionSHA256 = "82a71c2311e3803a166aa11da844d4b547839ed2d941c1384e812e29070519be"

    /// Downloads Aion 1.0 Instruct 2.3B Q4_0 (pinned, SHA-256 checked, about 1.4 GB), which needs the `aion`
    /// chat template from llmhub-aion.patch, loads every layer on the GPU and asks a one-word question and for a
    /// paragraph, in Aion's chat format. Logs the decode speed. Returns failures.
    static func checkAionGguf() async throws -> [String] {
        // A copy already placed in Documents (devicectl) is used when its SHA-256 matches.
        let local = documents.appendingPathComponent("llmhub-test-Aion-1.0-Instruct-2.3B-Q4_0.gguf")
        let model = FileManager.default.fileExists(atPath: local.path) && (try? sha256(local)) == aionSHA256
            ? local : try await downloadPinned(aionURL, sha256: aionSHA256)
        defer { try? FileManager.default.removeItem(at: model) }
        let backend = DirectLlamaCppBackend.shared
        let started = Date()
        try await backend.load(path: model.path, projector: nil, contextSize: 4096, gpuLayers: 99)
        defer { Task { await backend.unload() } }
        log("AION_TEST: loaded in \(Int(Date().timeIntervalSince(started) * 1000)) ms")

        // LLMBackend formats GGUF prompts with the model's template (applyChatTemplate), which must resolve to the
        // `aion` built-in template from llmhub-aion.patch rather than Phi-3's.
        var failures = [String]()
        func aionPrompt(_ user: String) async -> String {
            await backend.applyChatTemplate(systemPrompt: nil, userPrompt: user) ?? ""
        }
        let templated = await aionPrompt("Hi")
        log("AION_TEST: template=\(templated.debugDescription)")
        if !templated.hasPrefix("<|system|>You are Aion Instruct, a large language model trained by Microsoft.\nKnowledge cutoff: 2025-12")
            || !templated.hasSuffix("<|end|><|user|>Hi<|end|><|assistant|>") {
            failures.append("Aion chat template: \(templated.debugDescription)")
        }
        func reply(_ user: String, maxTokens: Int) async throws -> (String, Double) {
            var text = ""
            var rate = 0.0
            let stream = await backend.stream(
                prompt: await aionPrompt(user), imageData: nil, maxTokens: maxTokens,
                temperature: 0, topK: 1, topP: 1, stopSequences: ["<|end|>"])
            for try await update in stream { text = update.text; rate = update.tokensPerSecond }
            return (text, rate)
        }

        let (answer, _) = try await reply("What is the capital of France? Answer in one word.", maxTokens: 32)
        log("AION_TEST: direct reply=\(answer.prefix(200))")
        if !answer.localizedCaseInsensitiveContains("Paris") { failures.append("Aion answer: \(answer)") }

        let (paragraph, rate) = try await reply(
            "Write one paragraph of about 150 words about the history of the Eiffel Tower.", maxTokens: 400)
        log("AION_TEST: paragraph tokPerSec=\(String(format: "%.1f", rate)) text=\(paragraph.prefix(800))")
        if !paragraph.localizedCaseInsensitiveContains("Eiffel") { failures.append("Aion paragraph: \(paragraph.prefix(300))") }
        return failures
    }

    /// Aion 1.0 Instruct 2.3B as LiteRT-LM int8 (timmyboy26/aion-1.0-instruct-2.3b-litert-lm) staged as Documents/aion.litertlm.
    /// The recall prompt puts a code before ~2,800 tokens of filler, past Aion's 2,048-token sliding window, so only its
    /// full-attention layers can still see it.
    static func checkAionLiteRT(gpu: Bool) async throws -> [String] {
        let model = documents.appendingPathComponent("aion.litertlm")
        // The app's container is sandboxed, so `-AionModelURL http://127.0.0.1:PORT/aion.litertlm` fetches it once.
        let arguments = ProcessInfo.processInfo.arguments
        if gpu, let i = arguments.firstIndex(of: "-AionModelURL"), i + 1 < arguments.count, let url = URL(string: arguments[i + 1]) {
            let (temp, _) = try await URLSession.shared.download(from: url)
            try? FileManager.default.removeItem(at: model)
            try FileManager.default.moveItem(at: temp, to: model)
            log("AION_TEST: fetched \(url) to Documents")
        }
        guard FileManager.default.fileExists(atPath: model.path) else { return ["Stage \(model.path) first"] }
        let tag = "AION_TEST[\(gpu ? "gpu" : "cpu")]"
        let backend = LiteRTLMBackend.shared
        let started = Date()
        try await backend.loadModel(
            at: model.path, modelName: "Aion 1.0 Instruct 2.3B (LiteRT-LM test)", supportsVision: false, supportsAudio: false,
            supportsGpu: gpu, supportsMtp: false, maxTokens: 4096)
        log("\(tag): loaded in \(String(format: "%.1f", Date().timeIntervalSince(started))) s")
        let filler = (1...200).map { "Log entry \($0): the routine inspection of section \($0) found nothing unusual." }.joined(separator: " ")
        let cases: [(String, String, String?)] = [
            ("capital", "What is the capital of France? Answer in one word.", "Paris"),
            ("explain", "Explain in three sentences why the sky is blue.", nil),
            ("recall", "Remember this: the access code for the archive is BLUE-HERON-4417.\n\n\(filler)\n\n" +
                "What is the access code for the archive? Reply with the code only.", "4417"),
            ("german", "Wie heißt die Hauptstadt von Deutschland? Antworte mit einem Wort.", "Berlin"),
        ]
        var failures = [String]()
        for (label, prompt, expected) in cases {
            var reply = ""
            var speed = 0.0
            let t0 = Date()
            try await backend.generateStream(
                prompt: prompt, imageURL: nil, audioURL: nil, systemPrompt: nil,
                temperature: 0, topK: 1, topP: 1, useThinking: false, enableAgentTools: false
            ) { text, _, tokensPerSecond in reply = text; speed = tokensPerSecond }
            log("\(tag) \(label): \(String(format: "%.1f", Date().timeIntervalSince(t0))) s decode tok/s=\(String(format: "%.1f", speed)) reply=\(reply.prefix(800))")
            if let expected, !reply.localizedCaseInsensitiveContains(expected) { failures.append("\(tag) \(label): \(reply.prefix(300))") }
        }
        await backend.unload()
        return failures
    }

    /// The catalog's "Aion 1.0 Instruct 2.3B (LiteRT-LM)" entry: downloads its pinned Hugging Face file (SHA-256 checked,
    /// 2.33 GB), loads it as the app does (GPU, the entry's MTP and context settings) and chats in the plain
    /// "User: ... / Assistant:" form ChatScreen builds for Aion, including a follow-up that needs the history.
    static func checkAionCatalogLiteRT() async throws -> [String] {
        guard let entry = ModelData.allModels().first(where: { $0.name == "Aion 1.0 Instruct 2.3B (LiteRT-LM)" }) else {
            return ["No Aion LiteRT-LM catalog entry"]
        }
        let model = try await downloadPinned(entry.url.replacingOccurrences(of: "?download=true", with: ""),
                                             sha256: "ac4a1d75a948123c7365a50cb75fb27d28da5aad670d22e8ff3f91714749bc1f")
        defer { try? FileManager.default.removeItem(at: model) }
        let backend = LiteRTLMBackend.shared
        try await backend.loadModel(
            at: model.path, modelName: entry.name, supportsVision: entry.supportsVision, supportsAudio: entry.supportsAudio,
            supportsGpu: entry.supportsGpu, supportsMtp: entry.supportsMtp, maxTokens: entry.contextWindowSize)
        func chat(_ prompt: String) async throws -> String {
            var reply = ""
            var speed = 0.0
            try await backend.generateStream(
                prompt: prompt, imageURL: nil, audioURL: nil, systemPrompt: nil,
                temperature: 0, topK: 1, topP: 1, useThinking: false, enableAgentTools: false
            ) { text, _, tokensPerSecond in reply = text; speed = tokensPerSecond }
            log("AION_CATALOG: decode tok/s=\(String(format: "%.1f", speed)) reply=\(reply.prefix(300))")
            return reply
        }
        var failures = [String]()
        let first = try await chat("User: What is the capital of France? Answer in one word.\nAssistant:")
        if !first.localizedCaseInsensitiveContains("Paris") { failures.append("Aion catalog answer: \(first.prefix(200))") }
        let second = try await chat("User: What is the capital of France? Answer in one word.\nAssistant: \(first)\n" +
            "User: And what river runs through it? Answer in one word.\nAssistant:")
        if !second.localizedCaseInsensitiveContains("Seine") { failures.append("Aion catalog follow-up: \(second.prefix(200))") }
        await backend.unload()
        return failures
    }

    /// MoE flash streaming with LFM2.5-24B-A2B (Q2_K_L 9.5 GB or Q4_0 13.6 GB, whichever the app downloaded), through
    /// LLMBackend as the app loads it. Uses the app's download in place; never downloads or copies the model.
    static func checkFlashStreamingMoe() async throws -> [String] {
        let backend = LLMBackend.shared
        guard let model = ModelData.allModels().first(where: {
            $0.name.hasPrefix("LFM2.5-24B-A2B") && backend.isModelAvailableLocally($0)
        }), let path = try? backend.resolveModelGGUFPath(for: model) else {
            return ["Download an LFM2.5-24B-A2B build in the app first"]
        }
        log("FLASH_MOE: \(model.name)")
        guard LLMBackend.flashStreamingEnabled(for: model, path: path) else {
            return ["Flash streaming is off or the GGUF is not MoE: \(path)"]
        }
        backend.selectedBackend = "CPU"
        var started = Date()
        try await backend.loadModel(model)
        log("FLASH_MOE: loaded in \(String(format: "%.1f", Date().timeIntervalSince(started))) s")
        func ask(_ prompt: String) async throws -> String {
            var reply = ""
            var speed = 0.0
            started = Date()
            try await backend.generate(prompt: prompt, maxTokensOverride: 256) { text, _, tokensPerSecond in
                reply = text
                speed = tokensPerSecond
            }
            log("FLASH_MOE: \(String(format: "%.1f", Date().timeIntervalSince(started))) s, decode tok/s=\(String(format: "%.2f", speed)) reply=\(reply.prefix(400))")
            return reply
        }
        var failures = [String]()
        let first = try await ask("What is the capital of France? Answer in one word.")
        if !first.localizedCaseInsensitiveContains("Paris") { failures.append("Flash MoE answer: \(first.prefix(200))") }
        let second = try await ask("Write three sentences about the history of the Eiffel Tower.")
        if !second.localizedCaseInsensitiveContains("Eiffel") { failures.append("Flash MoE paragraph: \(second.prefix(200))") }
        backend.unloadModel()
        return failures
    }

    /// Flash streaming on the CPU, then with the GPU backend (the prompt on Metal, decode on the CPU), on the same long
    /// prompt, logging prompt and decode tok/s. Same download rules as flash-moe.
    static func checkFlashStreamingGpuPrefill() async throws -> [String] {
        let backend = LLMBackend.shared
        guard let model = ModelData.allModels().first(where: {
            $0.name.hasPrefix("LFM2.5-24B-A2B") && backend.isModelAvailableLocally($0)
        }) else { return ["Download an LFM2.5-24B-A2B build in the app first"] }
        let facts = [
            "The Eiffel Tower was built for the 1889 World's Fair in Paris, which marked the centenary of the French Revolution.",
            "Gustave Eiffel's company designed and built it, with the engineers Maurice Koechlin and Emile Nouguier drawing the first plans.",
            "Construction began in January 1887 and the tower opened on 31 March 1889 after about two years, two months and five days of work.",
            "It is made of about 18,000 wrought iron parts joined by roughly 2.5 million rivets.",
            "At 300 metres it was the tallest man-made structure in the world until the Chrysler Building was finished in 1930.",
            "Many artists signed a protest against it in 1887, calling it useless and monstrous.",
            "The city's permit was for twenty years, and the tower was saved partly because it proved useful for radio transmission.",
            "It is repainted about every seven years, and each repainting uses around sixty tonnes of paint.",
        ]
        let document = (0..<5).map { round in facts.map { "Part \(round + 1). \($0)" }.joined(separator: " ") }.joined(separator: "\n\n")
        let prompt = document + "\n\nUsing only the text above, in which year did the Eiffel Tower open? Answer in one short sentence."
        var failures = [String]()
        for gpu in [false, true] {
            backend.selectedBackend = gpu ? "GPU" : "CPU"
            var started = Date()
            try await backend.loadModel(model)
            let label = gpu ? "GPU" : "CPU"
            log("FLASH_GPU: \(model.name) \(label) loaded in \(String(format: "%.1f", Date().timeIntervalSince(started))) s")
            var reply = ""
            var speed = 0.0
            var firstWord: TimeInterval?
            started = Date()
            try await backend.generate(prompt: prompt, maxTokensOverride: 160) { text, _, tokensPerSecond in
                if firstWord == nil, !text.isEmpty { firstWord = Date().timeIntervalSince(started) }
                reply = text
                speed = tokensPerSecond
            }
            let promptRead = await DirectLlamaCppBackend.shared.lastFlashPrompt
            let promptSpeed = promptRead.map { $0.seconds > 0 ? Double($0.tokens) / $0.seconds : 0 } ?? 0
            log("FLASH_GPU: \(label) prompt \(promptRead?.tokens ?? 0) tokens in \(String(format: "%.2f", promptRead?.seconds ?? 0)) s, prompt tok/s=\(String(format: "%.1f", promptSpeed)), decode tok/s=\(String(format: "%.2f", speed)), first word \(String(format: "%.1f", firstWord ?? -1)) s reply=\(reply.suffix(200))")
            if !reply.contains("1889") { failures.append("\(label) answer: \(reply.suffix(200))") }
            backend.unloadModel()
            try await Task.sleep(nanoseconds: 2_000_000_000)
        }
        return failures
    }

    /// The Inkling 2 Mini quant under test: `-InklingQuant UD-IQ2_XXS` or LLMHUB_INKLING_QUANT (default UD-Q2_K_XL).
    /// LLMHUB_TEST_MODEL and LLMHUB_TEST_PROJECTOR run the same checks on another vision catalog model by name.
    private static func inklingTestModel() -> AIModel? {
        if let name = ProcessInfo.processInfo.environment["LLMHUB_TEST_MODEL"] {
            return ModelData.allModels().first { $0.name == name }
        }
        let arguments = ProcessInfo.processInfo.arguments
        let quant = arguments.firstIndex(of: "-InklingQuant").flatMap { $0 + 1 < arguments.count ? arguments[$0 + 1] : nil }
            ?? ProcessInfo.processInfo.environment["LLMHUB_INKLING_QUANT"] ?? "UD-Q2_K_XL"
        return ModelData.allModels().first { $0.name == "Inkling 2 Mini (\(quant), GGUF)" }
    }

    private static func inklingProjector() -> AIModel? {
        if let name = ProcessInfo.processInfo.environment["LLMHUB_TEST_PROJECTOR"] {
            return ModelData.allModels().first { $0.name == name }
        }
        return ModelData.allModels().first { $0.name == "Inkling 2 Mini (Vision Projector, Q8_0)" }
    }

    /// Deletes the quant and the vision projector checkInkling downloaded.
    static func removeInklingTestModel() {
        for model in [inklingTestModel(), inklingProjector()].compactMap({ $0 }) {
            if let folder = try? SimplifiedFileManager.shared.getModelFolderURL(modelId: model.id, framework: .llamaCpp) {
                try? FileManager.default.removeItem(at: folder)
            }
        }
        try? FileManager.default.removeItem(at: documents.appendingPathComponent("llmhub-test-inkling-circle.jpg"))
    }

    // MARK: - LFM3 speech models (VibeVoice / Live Camera)

    /// LFM3 Audio 2B (VibeVoice) or LFM3 Omni 2B (Live Camera), through the app's own path (LLMBackend.loadModel,
    /// openVoiceConversation, DirectLlamaCppBackend.voiceRespond, as the screens call them). The spoken questions are
    /// made on the phone with AVSpeechSynthesizer. Audio: three turns, the later ones must remember the first. Omni: a
    /// question about a red circle frame, then one about a blue square frame, then the latency of 1, 2 and 4 frames.
    /// The models stay in their folders for the screens. Logs LFM3_VOICE lines.
    static func checkLfm3Speech(omni: Bool) async throws -> [String] {
        let name = omni ? "LFM3 Omni 2B" : "LFM3 Audio 2B"
        guard let model = ModelData.models.first(where: { $0.name == "\(name) (Q4_0)" }),
              let projector = ModelData.models.first(where: { $0.name.hasPrefix(name) && $0.isDependencyOnly }) else {
            return ["No \(name) catalog entries"]
        }
        let llm = LLMBackend.shared
        if !llm.isModelAvailableLocally(model) { try await downloadIntoModelFolder(model) }
        if !llm.isModelAvailableLocally(projector) { try await downloadIntoModelFolder(projector) }
        llm.prepareFeatureLoad(scope: omni ? ModelSettingsScope.liveCamera : ModelSettingsScope.vibeVoice)
        llm.contextWindow = 8192
        llm.maxTokens = 8192
        llm.enableAudio = true
        llm.enableVision = omni
        llm.enableThinking = false
        let started = Date()
        try await llm.loadModel(model)
        let prompt = omni ? LiveCameraScreen.systemPrompt : IOS17VibeVoiceScreenPrompt.speech
        try await llm.openVoiceConversation(systemPrompt: prompt, model: model)
        log("LFM3_VOICE: loaded \(name) in \(Int(Date().timeIntervalSince(started) * 1000)) ms, footprint \(footprintMB()) MB")
        defer { llm.unloadModel() }

        var failures = [String]()
        func expect(_ reply: String, _ words: [String]) {
            if !words.contains(where: { reply.localizedCaseInsensitiveContains($0) }) { failures.append("\(name): \(reply)") }
        }
        if omni {
            expect(try await speechTurn("What color is the shape you can see?", frames: [testFrame(.red, circle: true)], prompt: prompt), ["red"])
            expect(try await speechTurn("What shape is it now?", frames: [testFrame(.blue, circle: false)], prompt: prompt), ["square", "rectangle"])
            // It answers what the user says, not what it sees: questions that have nothing to do with the picture.
            await DirectLlamaCppBackend.shared.resetVoice(systemPrompt: prompt)
            expect(try await speechTurn("What is the capital of France?", frames: [testFrame(.red, circle: true)], prompt: prompt), ["paris"])
            _ = try await speechTurn("Hi! My name is Daniel, and my favorite fruit is mango.", frames: [testFrame(.blue, circle: false)], prompt: prompt)
            expect(try await speechTurn("What is my favorite fruit?", frames: [testFrame(.red, circle: true)], prompt: prompt), ["mango"])
            let looking = try await speechTurn("What am I looking at?", frames: [testFrame(.red, circle: true)], prompt: prompt)
            if !looking.localizedCaseInsensitiveContains("you") || ["i am looking", "i'm looking", "i see"].contains(where: { looking.localizedCaseInsensitiveContains($0) }) {
                failures.append("\(name) second person (back camera): \(looking)")
            }
            // The front camera shows the user: it talks to them as "you", not about "the person" in the picture.
            let front = LiveCameraScreen.systemPrompt
            await DirectLlamaCppBackend.shared.resetVoice(systemPrompt: front)
            let thirdWords = ["the person", "the user", "this person", "a person", "the man", "a man", "the woman", " he ", " she ", " his ", " her "]
            let seen = try await speechTurn("Can you see me? Tell me what I look like.", frames: [testFace()], prompt: front)
            if !seen.localizedCaseInsensitiveContains("you") || thirdWords.contains(where: { " \(seen) ".localizedCaseInsensitiveContains($0) }) {
                failures.append("\(name) second person: \(seen)")
            }
            let seenAgain = try await speechTurn("What color is my shirt?", frames: [testFace()], prompt: front)
            if thirdWords.contains(where: { " \(seenAgain) ".localizedCaseInsensitiveContains($0) }) { failures.append("\(name) second person: \(seenAgain)") }
            // Speed: a long reply, generated against real time (the voice chokes below 1x).
            await DirectLlamaCppBackend.shared.resetVoice(systemPrompt: prompt)
            _ = try await speechTurn("Tell me a short story about a cat, in five sentences.", frames: [testFrame(.red, circle: true)], prompt: prompt, transcribeReply: false)
            for count in [1, 2, 4] {
                await DirectLlamaCppBackend.shared.resetVoice(systemPrompt: prompt)
                let frames = (0..<count).map { _ in testFrame(.red, circle: true) }
                _ = try await speechTurn("What color is the shape you can see?", frames: frames, prompt: prompt, transcribeReply: false)
            }
        } else {
            _ = try await speechTurn("Hi! My name is Daniel, and my favorite fruit is mango.", prompt: prompt)
            expect(try await speechTurn("What is my favorite fruit?", prompt: prompt), ["mango"])
            expect(try await speechTurn("And what is my name?", prompt: prompt), ["daniel"])
        }
        return failures
    }

    /// One spoken turn; returns the reply's text.
    private static func speechTurn(_ question: String, frames: [DirectLlamaCppBackend.VoiceFrame] = [], prompt: String,
                                   transcribeReply: Bool = true) async throws -> String {
        let pcm = await spoken(question)
        let backend = DirectLlamaCppBackend.shared
        let rate = await backend.voiceSampleRate
        var text = ""
        var speech = [Float]()
        let timing = TimingBox()
        for try await event in await backend.voiceRespond(pcm: pcm, frames: frames, systemPrompt: prompt, onTiming: { timing.value = $0 }) {
            switch event {
            case .text(let piece): text += piece
            case .audio(let samples): speech += samples
            }
        }
        let heard = await backend.transcribeVoice(pcm: pcm) ?? ""
        let spokenBack = transcribeReply && !speech.isEmpty ? await backend.transcribeVoice(pcm: resample(speech, from: rate, to: 16000)) ?? "" : ""
        let t = timing.value
        // Speech made per second of generating it, after the first audio: below 1 the voice runs dry and chokes.
        let speechSeconds = Double(speech.count) / Double(rate)
        let generating = Double((t?.replyMs ?? 0) - (t?.firstAudioMs ?? 0)) / 1000
        let realtime = generating > 0 ? speechSeconds / generating : 0
        log("LFM3_VOICE: realtime=\(String(format: "%.2f", realtime))x turn frames=\(frames.count) audio=\(String(format: "%.1f", Double(pcm.count) / 16000)) s heard='\(heard)' reply='\(text.trimmingCharacters(in: .whitespacesAndNewlines))' "
            + "speech=\(String(format: "%.1f", Double(speech.count) / Double(rate))) s spoken='\(spokenBack)' prefill=\(t?.prefillMs ?? -1) ms "
            + "firstAudio=\(t?.firstAudioMs ?? -1) ms reply=\(t?.replyMs ?? -1) ms context=\(t?.contextUsed ?? -1)/\(t?.contextSize ?? -1) footprint=\(footprintMB()) MB")
        if speech.isEmpty { throw NSError(domain: "LFM3_VOICE", code: 1, userInfo: [NSLocalizedDescriptionKey: "No speech in the reply to: \(question)"]) }
        return text
    }

    private final class TimingBox: @unchecked Sendable { var value: DirectLlamaCppBackend.VoiceTiming? }

    /// `text` read by the system voice, as 16 kHz mono float samples.
    private static func spoken(_ text: String) async -> [Float] {
        let synthesizer = AVSpeechSynthesizer()
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = AVSpeechSynthesisVoice(language: "en-US")
        var samples = [Float]()
        var sourceRate = 22050.0
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            var finished = false
            synthesizer.write(utterance) { buffer in
                guard let pcm = buffer as? AVAudioPCMBuffer else { return }
                if pcm.frameLength == 0 {
                    if !finished { finished = true; done.resume() }
                    return
                }
                sourceRate = pcm.format.sampleRate
                if let floats = pcm.floatChannelData {
                    samples += UnsafeBufferPointer(start: floats[0], count: Int(pcm.frameLength))
                } else if let ints = pcm.int16ChannelData {
                    samples += UnsafeBufferPointer(start: ints[0], count: Int(pcm.frameLength)).map { Float($0) / 32768 }
                }
            }
        }
        _ = synthesizer
        return resample(samples, from: Int(sourceRate), to: 16000)
    }

    private static func resample(_ pcm: [Float], from: Int, to: Int) -> [Float] {
        guard from != to, !pcm.isEmpty else { return pcm }
        let n = pcm.count * to / from
        return (0..<n).map { i in
            let x = Double(i) * Double(from) / Double(to)
            let j = min(Int(x), pcm.count - 1), k = min(j + 1, pcm.count - 1)
            return pcm[j] + (pcm[k] - pcm[j]) * Float(x - Double(j))
        }
    }

    /// A 512x384 camera-like frame with one coloured shape on a light background, RGB24.
    private static func testFrame(_ color: UIColor, circle: Bool) -> DirectLlamaCppBackend.VoiceFrame {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let image = UIGraphicsImageRenderer(size: CGSize(width: 512, height: 384), format: format).image { context in
            UIColor(white: 0.92, alpha: 1).setFill()
            context.fill(CGRect(x: 0, y: 0, width: 512, height: 384))
            color.setFill()
            if circle { context.cgContext.fillEllipse(in: CGRect(x: 136, y: 72, width: 240, height: 240)) }
            else { context.cgContext.fill(CGRect(x: 146, y: 82, width: 220, height: 220)) }
        }
        var rgba = [UInt8](repeating: 0, count: 512 * 384 * 4)
        let ctx = CGContext(data: &rgba, width: 512, height: 384, bitsPerComponent: 8, bytesPerRow: 512 * 4,
                            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.draw(image.cgImage!, in: CGRect(x: 0, y: 0, width: 512, height: 384))
        var rgb = Data(count: 512 * 384 * 3)
        for i in 0..<(512 * 384) { rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2] }
        return DirectLlamaCppBackend.VoiceFrame(rgb: rgb, width: 512, height: 384)
    }

    /// A simple drawn face and shoulders, standing in for the user on the front camera.
    private static func testFace() -> DirectLlamaCppBackend.VoiceFrame {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let image = UIGraphicsImageRenderer(size: CGSize(width: 512, height: 384), format: format).image { context in
            let c = context.cgContext
            UIColor(red: 0.80, green: 0.85, blue: 0.90, alpha: 1).setFill(); c.fill(CGRect(x: 0, y: 0, width: 512, height: 384))
            UIColor(red: 0.20, green: 0.35, blue: 0.70, alpha: 1).setFill(); c.fillEllipse(in: CGRect(x: 136, y: 280, width: 240, height: 200))
            UIColor(red: 0.93, green: 0.76, blue: 0.62, alpha: 1).setFill(); c.fillEllipse(in: CGRect(x: 186, y: 90, width: 140, height: 180))
            UIColor(red: 0.25, green: 0.15, blue: 0.10, alpha: 1).setFill(); c.fillEllipse(in: CGRect(x: 180, y: 70, width: 152, height: 70))
            UIColor.black.setFill()
            c.fillEllipse(in: CGRect(x: 222, y: 160, width: 14, height: 14)); c.fillEllipse(in: CGRect(x: 276, y: 160, width: 14, height: 14))
            UIColor(red: 0.70, green: 0.25, blue: 0.25, alpha: 1).setStroke(); c.setLineWidth(5)
            c.addArc(center: CGPoint(x: 256, y: 205), radius: 28, startAngle: 0.3, endAngle: .pi - 0.3, clockwise: false); c.strokePath()
        }
        var rgba = [UInt8](repeating: 0, count: 512 * 384 * 4)
        let ctx = CGContext(data: &rgba, width: 512, height: 384, bitsPerComponent: 8, bytesPerRow: 512 * 4,
                            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.draw(image.cgImage!, in: CGRect(x: 0, y: 0, width: 512, height: 384))
        var rgb = Data(count: 512 * 384 * 3)
        for i in 0..<(512 * 384) { rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2] }
        return DirectLlamaCppBackend.VoiceFrame(rgb: rgb, width: 512, height: 384)
    }

    /// The app's memory footprint (what iOS counts against its limit), in MB.
    private static func footprintMB() -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        return result == KERN_SUCCESS ? Int(info.phys_footprint >> 20) : -1
    }

    /// Downloads a catalog GGUF into its model folder, as the app's downloader names it.
    private static func downloadIntoModelFolder(_ model: AIModel) async throws {
        let folder = try SimplifiedFileManager.shared.getModelFolderURL(modelId: model.id, framework: .llamaCpp)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        log("DOWNLOAD: \(model.name)")
        let (temporary, _) = try await URLSession.shared.download(from: URL(string: model.url)!)
        let target = folder.appendingPathComponent(model.requiredFileNames[0])
        try? FileManager.default.removeItem(at: target)
        try FileManager.default.moveItem(at: temporary, to: target)
    }

    /// Inkling 2 Mini on the GPU backend with flash streaming on (the prompt on Metal, decode on the CPU) and off (every
    /// layer on Metal), each with thinking on and off. Thinking on
    /// shows a thinking block and then the answer; thinking off shows the answer alone. Downloads the quant into the
    /// app's model folder when it is missing (inkling-clean deletes it). Logs prompt and decode tok/s.
    static func checkInkling() async throws -> [String] {
        let backend = LLMBackend.shared
        guard let model = inklingTestModel() else { return ["No Inkling 2 Mini catalog entry for that quant"] }
        guard let projector = inklingProjector() else { return ["No Inkling 2 Mini vision projector entry"] }
        if !backend.isModelAvailableLocally(model) { try await downloadIntoModelFolder(model) }
        if !backend.isModelAvailableLocally(projector) { try await downloadIntoModelFolder(projector) }
        // A red circle on white, for image input.
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let circle = UIGraphicsImageRenderer(size: CGSize(width: 448, height: 448), format: format).image { context in
            UIColor.white.setFill()
            context.fill(CGRect(x: 0, y: 0, width: 448, height: 448))
            UIColor.red.setFill()
            context.cgContext.fillEllipse(in: CGRect(x: 74, y: 74, width: 300, height: 300))
        }
        let imageFile = documents.appendingPathComponent("llmhub-test-inkling-circle.jpg")
        guard let jpeg = circle.jpegData(compressionQuality: 0.95) else { return ["Could not encode the test image"] }
        try jpeg.write(to: imageFile)
        guard let path = try? backend.resolveModelGGUFPath(for: model) else { return ["\(model.name) is not on disk"] }
        log("INKLING: \(model.name) at \((path as NSString).lastPathComponent)")
        backend.selectedBackend = "GPU"
        let thinkingBefore = backend.enableThinking
        let visionBefore = backend.enableVision
        backend.enableVision = true
        let flashKey = LLMBackend.flashStreamingKey(for: model, scope: nil)
        let flashBefore = UserDefaults.standard.object(forKey: flashKey)
        defer {
            backend.enableThinking = thinkingBefore
            backend.enableVision = visionBefore
            UserDefaults.standard.set(flashBefore, forKey: flashKey)
        }
        var failures = [String]()
        // Flash streaming on (the prompt on Metal, decode on the CPU), then off (every layer on Metal); with
        // LLMHUB_INKLING_CPU=1 also off on the CPU backend.
        // LLMHUB_INKLING_FLASH_ONLY=1 skips the all-layers runs (a phone cannot hold the whole model).
        var configs: [(flash: Bool, backend: String)] = [(true, "GPU")]
        if ProcessInfo.processInfo.environment["LLMHUB_INKLING_FLASH_ONLY"] != "1" { configs.append((false, "GPU")) }
        if ProcessInfo.processInfo.environment["LLMHUB_INKLING_CPU"] == "1" { configs.append((false, "CPU")) }
        for (flash, backendName) in configs {
            backend.selectedBackend = backendName
            UserDefaults.standard.set(flash, forKey: flashKey)
            let mode = flash ? "flash streaming" : backendName == "CPU" ? "all layers on the CPU" : "all layers on the GPU"
            guard LLMBackend.flashStreamingEnabled(for: model, path: path) == flash else {
                failures.append("Flash streaming setting \(flash) not applied"); continue
            }
            var started = Date()
            try await backend.loadModel(model)
            log("INKLING: \(mode): loaded in \(String(format: "%.1f", Date().timeIntervalSince(started))) s")
            for thinking in [true, false] {
                backend.enableThinking = thinking
                var reply = ""
                var speed = 0.0
                started = Date()
                try await backend.generate(prompt: "What is the capital of France? Answer in one word.", maxTokensOverride: 1024) { text, _, tokensPerSecond in
                    reply = text
                    speed = tokensPerSecond
                }
                let promptRead = flash ? await DirectLlamaCppBackend.shared.lastFlashPrompt : await DirectLlamaCppBackend.shared.lastPrompt
                let promptSpeed = promptRead.map { $0.seconds > 0 ? Double($0.tokens) / $0.seconds : 0 } ?? 0
                let shown = reply.replacingOccurrences(of: "\u{200B}", with: "")
                log("INKLING: \(mode), thinking \(thinking ? "on" : "off"): prompt \(promptRead?.tokens ?? 0) tokens at \(String(format: "%.1f", promptSpeed)) tok/s, decode \(String(format: "%.2f", speed)) tok/s, reply=\(shown.prefix(500))")
                let label = "\(mode), thinking \(thinking ? "on" : "off")"
                let answer = shown.components(separatedBy: "ENDTHINK").last ?? shown
                if !answer.localizedCaseInsensitiveContains("Paris") { failures.append("\(label): \(shown.suffix(200))") }
                if shown.contains("<|") { failures.append("\(label) shows block tokens: \(shown.prefix(200))") }
                // Off asks for effort 0; Inkling may still think there, and that thought is shown, not hidden.
                if thinking && !shown.contains("THINK") { failures.append("\(label): no thinking block") }
            }
            // Image input: the vision projector loads with the model and the image is its own user block.
            backend.enableThinking = false
            var imageReply = ""
            try await backend.generate(prompt: "What color is the circle in this image? Answer in one word.",
                                       imageURL: imageFile, maxTokensOverride: 256) { text, _, _ in imageReply = text }
            let imagePrompt = flash ? await DirectLlamaCppBackend.shared.lastFlashPrompt : await DirectLlamaCppBackend.shared.lastPrompt
            let imageShown = imageReply.replacingOccurrences(of: "\u{200B}", with: "")
            log("INKLING: \(mode), image: prompt \(imagePrompt?.tokens ?? 0) tokens, reply=\(imageShown.prefix(300))")
            if !imageShown.localizedCaseInsensitiveContains("red") { failures.append("\(mode) image: \(imageShown.prefix(200))") }
            backend.unloadModel()
            try await Task.sleep(nanoseconds: 2_000_000_000)
        }
        return failures
    }

    /// The model under LLMHUB_TEST_MODEL (catalog name) at every thinking level of its picker (ThinkingLevels): Off
    /// None with thinking off, the rest with it on. Asks the bat-and-ball question once per level and
    /// logs the thought's length, the answer and decode tok/s. Downloads the model when missing.
    static func checkThinkingLevels() async throws -> [String] {
        let backend = LLMBackend.shared
        guard let name = ProcessInfo.processInfo.environment["LLMHUB_TEST_MODEL"],
              let model = ModelData.allModels().first(where: { $0.name == name }) else { return ["LLMHUB_TEST_MODEL names no catalog model"] }
        guard let family = ThinkingLevels.family(model.name) else { return ["\(model.name) has no thinking levels"] }
        if !backend.isModelAvailableLocally(model) { try await downloadIntoModelFolder(model) }
        let thinkingBefore = backend.enableThinking
        let effortBefore = UserDefaults.standard.object(forKey: family == .inkling ? InklingFormat.effortKey : "thinking_effort_\(family.rawValue)")
        defer {
            backend.enableThinking = thinkingBefore
            UserDefaults.standard.set(effortBefore, forKey: family == .inkling ? InklingFormat.effortKey : "thinking_effort_\(family.rawValue)")
        }
        backend.selectedBackend = "GPU"
        var started = Date()
        try await backend.loadModel(model)
        log("LEVELS: \(model.name) loaded in \(String(format: "%.1f", Date().timeIntervalSince(started))) s")
        let question = "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Give the final answer in cents."
        var failures = [String]()
        for (index, level) in ThinkingLevels.levels(family).enumerated() {
            backend.enableThinking = index > 0
            if index > 0 { ThinkingLevels.setSavedEffort(family, level.effort, scope: nil) }
            var reply = ""
            var speed = 0.0
            started = Date()
            try await backend.generate(prompt: question, maxTokensOverride: 2048) { text, _, tokensPerSecond in
                reply = text
                speed = tokensPerSecond
            }
            // The thought is between the app's sentinels, or between <think> tags (the UI reads both).
            let shown = reply.replacingOccurrences(of: "\u{200B}", with: "")
                .replacingOccurrences(of: "<think>", with: "THINK").replacingOccurrences(of: "</think>", with: "ENDTHINK")
            let closed = shown.contains("ENDTHINK")
            let thought = shown.components(separatedBy: "THINK").dropFirst().first.map { $0.replacingOccurrences(of: "END", with: "") } ?? ""
            let answer = closed || !shown.contains("THINK") ? (shown.components(separatedBy: "ENDTHINK").last ?? shown) : ""
            let flat = { (text: String) in text.replacingOccurrences(of: "\n", with: " ").trimmingCharacters(in: .whitespaces) }
            log("LEVELS: \(level.labelKey) thinking=\(index > 0) thoughtChars=\(thought.count) thoughtClosed=\(closed) decode \(String(format: "%.2f", speed)) tok/s in \(String(format: "%.0f", Date().timeIntervalSince(started))) s answer=\(flat(String(answer.suffix(300)))) | thought end=\(flat(String(thought.suffix(300))))")
            if !answer.contains("5") { failures.append("\(level.labelKey): \(answer.suffix(200))") }
            if shown.contains("<|") || shown.contains("{reasoning effort") { failures.append("\(level.labelKey) shows prompt tokens") }
        }
        backend.unloadModel()
        return failures
    }

    /// Deletes the model checkThinkingLevels downloaded.
    static func removeThinkingLevelsTestModel() {
        guard let name = ProcessInfo.processInfo.environment["LLMHUB_TEST_MODEL"],
              let model = ModelData.allModels().first(where: { $0.name == name }),
              let folder = try? SimplifiedFileManager.shared.getModelFolderURL(modelId: model.id, framework: .llamaCpp) else { return }
        try? FileManager.default.removeItem(at: folder)
    }

    private static func lfm3Reply(_ prompt: String, imageData: Data? = nil, maxTokens: Int) async throws -> String {
        var reply = ""
        let stream = await DirectLlamaCppBackend.shared.stream(
            prompt: prompt, imageData: imageData, maxTokens: maxTokens,
            temperature: 0, topK: 1, topP: 1, stopSequences: [])
        for try await update in stream { reply = update.text }
        return reply
    }

    private struct ChecksumMismatch: LocalizedError {
        let file: String
        let digest: String
        var errorDescription: String? { "\(file) SHA-256 mismatch: \(digest)" }
    }

    /// Downloads a pinned file to Documents/llmhub-test-<name> and checks its SHA-256. The caller deletes it.
    private static func downloadPinned(_ urlString: String, sha256 expected: String) async throws -> URL {
        let url = URL(string: urlString)!
        let file = documents.appendingPathComponent("llmhub-test-" + url.lastPathComponent)
        try? FileManager.default.removeItem(at: file)
        let (temporary, _) = try await URLSession.shared.download(from: url)
        try FileManager.default.moveItem(at: temporary, to: file)
        let digest = try sha256(file)
        guard digest == expected else {
            try? FileManager.default.removeItem(at: file)
            throw ChecksumMismatch(file: url.lastPathComponent, digest: digest)
        }
        return file
    }

    private static func sha256(_ file: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        var hasher = SHA256()
        while let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty { hasher.update(data: chunk) }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
#endif
