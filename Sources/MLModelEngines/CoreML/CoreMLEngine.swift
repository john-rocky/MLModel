import Foundation
import CoreML
import MLModelCore

#if canImport(CoreML)

/// CoreML-based inference engine
///
/// Uses Apple's CoreML framework for hardware-accelerated inference
/// on Neural Engine, GPU, and CPU.
///
/// ## Supported Models
///
/// - CoreML models (.mlmodel, .mlmodelc, .mlpackage)
/// - Automatically compiled if needed
/// - Supports all CoreML feature types
///
/// ## Example
///
/// ```swift
/// let engine = CoreMLEngine()
/// try await engine.load(from: modelURL, configuration: config)
/// let outputs = try await engine.predict(inputs: ["image": cgImage])
/// ```
public actor CoreMLEngine: MLEngine {
    // MARK: - Properties

    public let type: EngineType = .coreML

    public private(set) var isLoaded: Bool = false

    public private(set) var configuration: (any ModelConfiguration)?

    /// The loaded CoreML model
    private var model: MLModel?

    /// Model metadata
    private var modelDescription: MLModelDescription?

    // MARK: - Lifecycle

    public init() {}

    public func load(from url: URL, configuration: any ModelConfiguration) async throws {
        // Find the CoreML model file
        let modelURL = try findCoreMLModel(in: url)

        // Compile if needed
        let compiledURL = try compileIfNeeded(modelURL)

        // Configure CoreML
        let mlConfig = MLModelConfiguration()
        mlConfig.computeUnits = .all // Use Neural Engine, GPU, and CPU

        // Load the model
        do {
            let loadedModel = try await MLModel.load(contentsOf: compiledURL, configuration: mlConfig)
            self.model = loadedModel
            self.modelDescription = loadedModel.modelDescription
            self.configuration = configuration
            self.isLoaded = true
        } catch {
            throw MLModelError.loadFailed(reason: "CoreML model load failed: \(error.localizedDescription)")
        }
    }

    public func unload() async {
        self.model = nil
        self.modelDescription = nil
        self.configuration = nil
        self.isLoaded = false
    }

    // MARK: - Inference

    public func predict(inputs: [String: Any]) async throws -> [String: Any] {
        guard let model = model else {
            throw MLModelError.modelNotLoaded
        }

        // Convert inputs to CoreML feature provider
        let inputProvider = try CoreMLFeatureProvider.from(inputs)

        // Run prediction
        do {
            let output = try model.prediction(from: inputProvider)
            return CoreMLFeatureProvider.toDictionary(output)
        } catch {
            throw MLModelError.inferenceFailed(reason: "CoreML prediction failed: \(error.localizedDescription)")
        }
    }

    // MARK: - Metadata

    public func inputFeatures() throws -> [FeatureDescription] {
        guard let description = modelDescription else {
            throw MLModelError.modelNotLoaded
        }

        return description.inputDescriptionsByName.map { name, mlFeature in
            FeatureDescription(
                name: name,
                type: convertFeatureType(mlFeature.type),
                shape: extractShape(from: mlFeature),
                isOptional: mlFeature.isOptional
            )
        }
    }

    public func outputFeatures() throws -> [FeatureDescription] {
        guard let description = modelDescription else {
            throw MLModelError.modelNotLoaded
        }

        return description.outputDescriptionsByName.map { name, mlFeature in
            FeatureDescription(
                name: name,
                type: convertFeatureType(mlFeature.type),
                shape: extractShape(from: mlFeature),
                isOptional: mlFeature.isOptional
            )
        }
    }

    public func memoryUsage() -> Int64 {
        // Estimate based on model description
        // This is a rough estimate
        guard let description = modelDescription else {
            return 0
        }

        var totalSize: Int64 = 0

        // Estimate from input/output features
        for feature in description.inputDescriptionsByName.values {
            totalSize += estimateFeatureSize(feature)
        }

        for feature in description.outputDescriptionsByName.values {
            totalSize += estimateFeatureSize(feature)
        }

        // CoreML models typically use 10-100x more memory than just I/O
        return totalSize * 50
    }

    // MARK: - Private Helpers

    private func findCoreMLModel(in directory: URL) throws -> URL {
        let fileManager = FileManager.default

        // Check for .mlpackage (preferred format)
        let mlpackagePath = directory.appendingPathComponent("model.mlpackage")
        if fileManager.fileExists(atPath: mlpackagePath.path) {
            return mlpackagePath
        }

        // Check for .mlmodelc (compiled)
        let mlmodelcPath = directory.appendingPathComponent("model.mlmodelc")
        if fileManager.fileExists(atPath: mlmodelcPath.path) {
            return mlmodelcPath
        }

        // Check for .mlmodel (uncompiled)
        let mlmodelPath = directory.appendingPathComponent("model.mlmodel")
        if fileManager.fileExists(atPath: mlmodelPath.path) {
            return mlmodelPath
        }

        // Search for any .mlpackage, .mlmodelc, or .mlmodel file
        let contents = try fileManager.contentsOfDirectory(atPath: directory.path)
        for file in contents {
            if file.hasSuffix(".mlpackage") || file.hasSuffix(".mlmodelc") || file.hasSuffix(".mlmodel") {
                return directory.appendingPathComponent(file)
            }
        }

        throw MLModelError.missingRequiredFile("CoreML model (.mlmodel, .mlmodelc, or .mlpackage)")
    }

    private func compileIfNeeded(_ url: URL) throws -> URL {
        // If already compiled, return as-is
        if url.pathExtension == "mlmodelc" || url.pathExtension == "mlpackage" {
            return url
        }

        // Compile .mlmodel
        do {
            let compiledURL = try MLModel.compileModel(at: url)
            return compiledURL
        } catch {
            throw MLModelError.loadFailed(reason: "CoreML compilation failed: \(error.localizedDescription)")
        }
    }

    private func convertFeatureType(_ type: MLFeatureType) -> FeatureType {
        switch type {
        case .int64:
            return .int64
        case .double:
            return .double
        case .string:
            return .string
        case .image:
            return .image
        case .multiArray:
            return .multiArray
        case .dictionary:
            return .dictionary
        case .sequence:
            return .sequence
        default:
            return .multiArray
        }
    }

    private func extractShape(from feature: MLFeatureDescription) -> [Int]? {
        if let constraint = feature.multiArrayConstraint {
            return constraint.shape.map { $0.intValue }
        }
        if let constraint = feature.imageConstraint {
            return [constraint.pixelsHigh, constraint.pixelsWide, 3]
        }
        return nil
    }

    private func estimateFeatureSize(_ feature: MLFeatureDescription) -> Int64 {
        switch feature.type {
        case .multiArray:
            if let constraint = feature.multiArrayConstraint {
                let elements = constraint.shape.reduce(1) { $0 * $1.int64Value }
                let bytesPerElement: Int64 = {
                    switch constraint.dataType {
                    case .double:
                        return 8
                    case .float32:
                        return 4
                    case .int32:
                        return 4
                    case .float16:
                        return 2
                    case .int8:
                        return 1
                    @unknown default:
                        return 4
                    }
                }()
                return elements * bytesPerElement
            }
            return 1024 // Default estimate

        case .image:
            if let constraint = feature.imageConstraint {
                return Int64(constraint.pixelsHigh * constraint.pixelsWide * 4) // RGBA
            }
            return 224 * 224 * 4 // Default image size

        case .int64:
            return 8
        case .double:
            return 8
        case .string:
            return 256 // Estimate
        default:
            return 256
        }
    }
}

#endif
