import Foundation
import MagentaLiteRTBridge

/// A .tflite image model (Object Eraser, Background Remover) run with LiteRT's compiled-model API on the GPU (Metal)
/// or the CPU, through the LiteRT runtime LiteRT-LM already links. Float32 inputs and outputs, signature 0.
/// One instance owns one compiled graph; calls must be serialized by its owner.
public final class LiteRTImageModel: @unchecked Sendable {
    public enum Accelerator: Sendable {
        case cpu
        case gpu

        var flag: Int32 {
            switch self {
            case .cpu: Int32(kLiteRTImageAcceleratorCpu)
            case .gpu: Int32(kLiteRTImageAcceleratorGpu)
            }
        }
    }

    public enum ModelError: Error, LocalizedError {
        case loadFailed(Int32)
        case inputMismatch(Int)
        case inferenceFailed(Int32)

        public var errorDescription: String? {
            switch self {
            case .loadFailed(let code): "LiteRT model load failed (status \(code))"
            case .inputMismatch(let index): "LiteRT model input \(index) has an unexpected size"
            case .inferenceFailed(let code): "LiteRT inference failed (status \(code))"
            }
        }
    }

    private let handle: UnsafeMutableRawPointer
    public let accelerator: Accelerator
    /// Float element counts of each input and output, in signature order.
    public let inputSizes: [Int]
    public let outputSizes: [Int]

    /// Compiles the model on [accelerator]. Slow: call off the main thread.
    public init(modelURL: URL, accelerator: Accelerator) throws {
        var status: Int32 = 0
        guard let handle = modelURL.path.withCString({ LiteRTImageModelCreate($0, accelerator.flag, &status) }) else {
            throw ModelError.loadFailed(status)
        }
        self.handle = handle
        self.accelerator = accelerator
        inputSizes = (0..<LiteRTImageModelInputCount(handle)).map { Int(LiteRTImageModelInputElements(handle, $0)) }
        outputSizes = (0..<LiteRTImageModelOutputCount(handle)).map { Int(LiteRTImageModelOutputElements(handle, $0)) }
    }

    deinit { LiteRTImageModelDestroy(handle) }

    /// Runs the model on [inputs] (one array per signature input, in order) and returns output 0.
    public func run(_ inputs: [[Float]]) throws -> [Float] {
        guard inputs.count == inputSizes.count else { throw ModelError.inputMismatch(inputs.count) }
        for (index, data) in inputs.enumerated() {
            guard data.count == inputSizes[index] else { throw ModelError.inputMismatch(index) }
            let status = data.withUnsafeBufferPointer {
                LiteRTImageModelWriteInput(handle, Int32(index), $0.baseAddress, $0.count)
            }
            guard status == 0 else { throw ModelError.inferenceFailed(status) }
        }
        let status = LiteRTImageModelRun(handle)
        guard status == 0 else { throw ModelError.inferenceFailed(status) }
        var output = [Float](repeating: 0, count: outputSizes.first ?? 0)
        let read = output.withUnsafeMutableBufferPointer {
            LiteRTImageModelReadOutput(handle, 0, $0.baseAddress, $0.count)
        }
        guard read == 0 else { throw ModelError.inferenceFailed(read) }
        return output
    }
}
