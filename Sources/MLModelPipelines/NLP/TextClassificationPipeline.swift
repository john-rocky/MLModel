import Foundation
import MLModelCore
import MLModelModels

/// Pipeline for text classification
///
/// Provides a simple interface for classifying text (sentiment, topic, etc.).
///
/// ## Example
///
/// ```swift
/// // Create pipeline
/// let pipeline = try await TextClassificationPipeline(
///     model: "distilbert-base-uncased-finetuned-sst-2-english"
/// )
///
/// // Classify text
/// let result = try await pipeline("I love this product!")
/// print("Label: \(result.label)")
/// print("Confidence: \(result.confidence * 100)%")
///
/// // Top K predictions
/// for (label, score) in result.topK(2) {
///     print("\(label): \(score * 100)%")
/// }
/// ```
public actor TextClassificationPipeline: Pipeline {
    // MARK: - Types

    public typealias Input = String
    public typealias Output = TextClassificationOutput

    // MARK: - Properties

    public let task: TaskType = .textClassification

    /// Underlying model
    private let model: TextClassificationModel

    // MARK: - Initialization

    /// Create a new text classification pipeline
    ///
    /// - Parameters:
    ///   - model: Model ID (e.g., "distilbert-base-uncased-finetuned-sst-2-english")
    ///   - revision: Git revision (optional)
    ///   - engineType: Engine type to use (default: .auto)
    /// - Throws: ``MLModelError`` if pipeline creation fails
    public init(
        model modelID: String,
        revision: String? = nil,
        engineType: EngineType = .auto
    ) async throws {
        self.model = try await TextClassificationModel.load(
            modelID,
            revision: revision,
            engineType: engineType
        )
    }

    /// Create a pipeline with an existing model
    ///
    /// - Parameter model: Pre-loaded text classification model
    public init(model: TextClassificationModel) {
        self.model = model
    }

    // MARK: - Inference

    /// Classify a single text
    ///
    /// - Parameter text: Input text
    /// - Returns: Classification result
    /// - Throws: ``MLModelError`` if classification fails
    public func callAsFunction(_ text: String) async throws -> TextClassificationOutput {
        try await model.predict(text: text)
    }

    /// Classify multiple texts
    ///
    /// - Parameter texts: Array of input texts
    /// - Returns: Array of classification results
    /// - Throws: ``MLModelError`` if classification fails
    public func callAsFunction(_ texts: [String]) async throws -> [TextClassificationOutput] {
        try await model.predict(texts: texts)
    }

    // MARK: - Lifecycle

    /// Unload the model and free resources
    public func unload() async {
        await model.unload()
    }
}

// MARK: - Convenience Initializers

extension TextClassificationPipeline {
    /// Create a pipeline for sentiment analysis
    public static func sentiment(engineType: EngineType = .auto) async throws -> TextClassificationPipeline {
        // Default sentiment analysis model
        try await TextClassificationPipeline(
            model: "distilbert-base-uncased-finetuned-sst-2-english",
            engineType: engineType
        )
    }
}
