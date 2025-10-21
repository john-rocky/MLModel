import Foundation
import MLModelCore
import MLModelEngines

/// Protocol for all ML models
///
/// Models encapsulate the logic for specific ML tasks like image classification,
/// text generation, etc. They handle loading, configuration, and inference.
///
/// ## Example
///
/// ```swift
/// let model = try await ImageClassificationModel.load("apple/mobilenet-v3")
/// let output = try await model.predict(image: cgImage)
/// print(output.label)  // "golden retriever"
/// ```
public protocol Model: Actor {
    /// Task type this model performs
    var task: TaskType { get }

    /// Model configuration
    var configuration: any ModelConfiguration { get }

    /// Underlying inference engine
    var engine: any MLEngine { get }

    /// Whether the model is loaded and ready
    var isLoaded: Bool { get }

    /// Load model from model ID
    ///
    /// - Parameters:
    ///   - modelID: HuggingFace model ID (e.g., "apple/mobilenet-v3")
    ///   - revision: Git revision (branch, tag, or commit)
    ///   - engineType: Engine type to use (default: .auto)
    /// - Throws: ``MLModelError`` if loading fails
    static func load(
        _ modelID: String,
        revision: String?,
        engineType: EngineType
    ) async throws -> Self

    /// Unload model and free resources
    func unload() async
}

// MARK: - Default Implementations

extension Model {
    /// Load model with default parameters
    public static func load(_ modelID: String) async throws -> Self {
        try await load(modelID, revision: nil, engineType: .auto)
    }

    /// Load model with specific engine
    public static func load(_ modelID: String, engineType: EngineType) async throws -> Self {
        try await load(modelID, revision: nil, engineType: engineType)
    }
}

// MARK: - Model Info

/// Information about a loaded model
public struct ModelInfo: Sendable {
    /// Model identifier
    public let modelID: String

    /// Git revision
    public let revision: String

    /// Task type
    public let task: TaskType

    /// Model type (e.g., "vit", "bert")
    public let modelType: String

    /// Engine being used
    public let engine: EngineType

    /// Model size in bytes
    public let size: Int64

    /// Number of parameters (if available)
    public let numParameters: Int?

    public init(
        modelID: String,
        revision: String,
        task: TaskType,
        modelType: String,
        engine: EngineType,
        size: Int64,
        numParameters: Int? = nil
    ) {
        self.modelID = modelID
        self.revision = revision
        self.task = task
        self.modelType = modelType
        self.engine = engine
        self.size = size
        self.numParameters = numParameters
    }
}
