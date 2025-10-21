import Foundation
import MLModelCore
import MLModelModels

/// Protocol for ML pipelines
///
/// Pipelines provide a high-level, task-specific interface for ML inference.
/// They combine preprocessing, model inference, and postprocessing into a single call.
///
/// ## Example
///
/// ```swift
/// let pipeline = try await ImageClassificationPipeline(model: "apple/mobilenet-v3")
/// let result = try await pipeline(image: myImage)
/// print(result.label)
/// ```
public protocol Pipeline: Actor {
    /// Input type for the pipeline
    associatedtype Input

    /// Output type for the pipeline
    associatedtype Output

    /// Task type this pipeline performs
    var task: TaskType { get }

    /// Run inference on input
    ///
    /// - Parameter input: Input data
    /// - Returns: Inference output
    /// - Throws: ``MLModelError`` if inference fails
    func callAsFunction(_ input: Input) async throws -> Output

    /// Run inference on multiple inputs
    ///
    /// - Parameter inputs: Array of input data
    /// - Returns: Array of inference outputs
    /// - Throws: ``MLModelError`` if inference fails
    func callAsFunction(_ inputs: [Input]) async throws -> [Output]
}

// MARK: - Default Implementations

extension Pipeline {
    /// Default batch inference implementation
    public func callAsFunction(_ inputs: [Input]) async throws -> [Output] {
        var results: [Output] = []
        for input in inputs {
            let output = try await callAsFunction(input)
            results.append(output)
        }
        return results
    }
}

// MARK: - Pipeline Factory

/// Factory for creating pipelines
public actor PipelineFactory {
    /// Shared singleton instance
    public static let shared = PipelineFactory()

    private init() {}

    /// Create a pipeline for a specific task
    ///
    /// - Parameters:
    ///   - task: Task type
    ///   - model: Model ID (e.g., "apple/mobilenet-v3")
    ///   - revision: Git revision (optional)
    ///   - engineType: Engine type to use (default: .auto)
    /// - Returns: Pipeline instance
    /// - Throws: ``MLModelError`` if creation fails
    public func create(
        task: TaskType,
        model: String,
        revision: String? = nil,
        engineType: EngineType = .auto
    ) async throws -> any Pipeline {
        switch task {
        case .imageClassification:
            return try await ImageClassificationPipeline(
                model: model,
                revision: revision,
                engineType: engineType
            )

        default:
            throw MLModelError.unsupportedModelType("Pipeline for task '\(task.rawValue)' not yet implemented")
        }
    }
}
