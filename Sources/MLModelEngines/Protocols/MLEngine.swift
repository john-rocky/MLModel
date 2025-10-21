import Foundation
import MLModelCore

/// Protocol for ML inference engines
///
/// An MLEngine is responsible for:
/// - Loading compiled model files
/// - Running inference with input tensors
/// - Managing model lifecycle
/// - Optimizing for specific hardware
///
/// ## Implementing a New Engine
///
/// ```swift
/// final class MyCustomEngine: MLEngine {
///     let type: EngineType = .custom
///
///     func load(from url: URL, configuration: any ModelConfiguration) async throws {
///         // Load model files
///     }
///
///     func predict(inputs: [String: Any]) async throws -> [String: Any] {
///         // Run inference
///     }
/// }
/// ```
public protocol MLEngine: Actor {
    /// Type of this engine
    var type: EngineType { get }

    /// Whether the engine is currently loaded and ready
    var isLoaded: Bool { get }

    /// Model configuration
    var configuration: (any ModelConfiguration)? { get }

    // MARK: - Lifecycle

    /// Loads a model from disk
    ///
    /// - Parameters:
    ///   - url: URL to the model directory
    ///   - configuration: Model configuration
    /// - Throws: ``MLModelError`` if loading fails
    func load(from url: URL, configuration: any ModelConfiguration) async throws

    /// Unloads the model and frees resources
    func unload() async

    // MARK: - Inference

    /// Runs inference with the given inputs
    ///
    /// Input format depends on the model type:
    /// - Vision: `["image": CGImage]` or `["pixel_values": MLMultiArray]`
    /// - Language: `["input_ids": [Int]]` or `["text": String]`
    /// - Audio: `["audio": [Float]]` or `["waveform": MLMultiArray]`
    ///
    /// - Parameter inputs: Dictionary of input tensors
    /// - Returns: Dictionary of output tensors
    /// - Throws: ``MLModelError`` if inference fails
    func predict(inputs: [String: Any]) async throws -> [String: Any]

    // MARK: - Metadata

    /// Gets the input feature names and types
    func inputFeatures() throws -> [FeatureDescription]

    /// Gets the output feature names and types
    func outputFeatures() throws -> [FeatureDescription]

    /// Gets memory usage in bytes
    func memoryUsage() -> Int64
}

// MARK: - Feature Description

/// Describes an input or output feature
public struct FeatureDescription: Sendable {
    /// Name of the feature
    public let name: String

    /// Type of the feature
    public let type: FeatureType

    /// Shape of the feature (for arrays/tensors)
    public let shape: [Int]?

    /// Whether this feature is optional
    public let isOptional: Bool

    public init(name: String, type: FeatureType, shape: [Int]? = nil, isOptional: Bool = false) {
        self.name = name
        self.type = type
        self.shape = shape
        self.isOptional = isOptional
    }
}

/// Type of a feature
public enum FeatureType: String, Sendable {
    case int64
    case double
    case string
    case image
    case multiArray
    case dictionary
    case sequence
}

// MARK: - Default Implementations

extension MLEngine {
    /// Default memory usage (returns 0 if not implemented)
    public func memoryUsage() -> Int64 {
        return 0
    }
}

// MARK: - Engine Factory

/// Factory for creating engine instances
public actor EngineFactory {
    /// Shared singleton instance
    public static let shared = EngineFactory()

    private init() {}

    /// Creates an engine of the specified type
    ///
    /// - Parameter type: Engine type to create
    /// - Returns: Engine instance
    /// - Throws: ``MLModelError`` if engine type is not available
    public func makeEngine(type: EngineType, for task: TaskType) throws -> any MLEngine {
        let resolvedType = type.resolved(for: task)

        guard resolvedType.isAvailable else {
            throw MLModelError.engineNotAvailable(resolvedType.rawValue)
        }

        switch resolvedType {
        case .coreML:
            return CoreMLEngine()

        case .mlx:
            throw MLModelError.engineNotAvailable("MLX engine not yet implemented")

        case .cpu:
            throw MLModelError.engineNotAvailable("CPU engine not yet implemented")

        case .auto:
            // This should never happen due to resolved()
            throw MLModelError.engineNotAvailable("Auto engine cannot be instantiated")
        }
    }
}

// MARK: - Engine Errors

extension MLModelError {
    /// Creates an engine not available error
    static func engineNotAvailable(_ engineType: String) -> MLModelError {
        .loadFailed(reason: "Engine '\(engineType)' is not available on this platform")
    }
}
