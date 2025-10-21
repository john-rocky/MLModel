import Foundation
import MLModelCore
import MLModelModels

/// Pipeline for token classification (NER, POS tagging, etc.)
///
/// Provides a simple interface for classifying tokens in text.
///
/// ## Example
///
/// ```swift
/// // Create pipeline for NER
/// let pipeline = try await TokenClassificationPipeline(
///     model: "dslim/bert-base-NER"
/// )
///
/// // Extract entities
/// let result = try await pipeline("Apple is looking at buying U.K. startup")
/// print("Found \(result.count) entities")
///
/// for entity in result.entities {
///     print("\(entity.word): \(entity.label) (\(entity.confidence * 100)%)")
/// }
/// // Output:
/// // Apple: ORG (95%)
/// // U.K.: LOC (92%)
/// ```
public actor TokenClassificationPipeline: Pipeline {
    // MARK: - Types

    public typealias Input = String
    public typealias Output = TokenClassificationOutput

    // MARK: - Properties

    public let task: TaskType = .tokenClassification

    /// Underlying model
    private let model: TokenClassificationModel

    // MARK: - Initialization

    /// Create a new token classification pipeline
    ///
    /// - Parameters:
    ///   - model: Model ID (e.g., "dslim/bert-base-NER")
    ///   - revision: Git revision (optional)
    ///   - engineType: Engine type to use (default: .auto)
    ///   - aggregationStrategy: How to aggregate subword tokens (default: .simple)
    /// - Throws: ``MLModelError`` if pipeline creation fails
    public init(
        model modelID: String,
        revision: String? = nil,
        engineType: EngineType = .auto,
        aggregationStrategy: TokenClassificationModel.AggregationStrategy = .simple
    ) async throws {
        self.model = try await TokenClassificationModel.load(
            modelID,
            revision: revision,
            engineType: engineType,
            aggregationStrategy: aggregationStrategy
        )
    }

    /// Create a pipeline with an existing model
    ///
    /// - Parameter model: Pre-loaded token classification model
    public init(model: TokenClassificationModel) {
        self.model = model
    }

    // MARK: - Inference

    /// Extract entities from a single text
    ///
    /// - Parameter text: Input text
    /// - Returns: Token classification result with entities
    /// - Throws: ``MLModelError`` if classification fails
    public func callAsFunction(_ text: String) async throws -> TokenClassificationOutput {
        try await model.predict(text: text)
    }

    /// Extract entities from multiple texts
    ///
    /// - Parameter texts: Array of input texts
    /// - Returns: Array of token classification results
    /// - Throws: ``MLModelError`` if classification fails
    public func callAsFunction(_ texts: [String]) async throws -> [TokenClassificationOutput] {
        try await model.predict(texts: texts)
    }

    // MARK: - Lifecycle

    /// Unload the model and free resources
    public func unload() async {
        await model.unload()
    }
}

// MARK: - Convenience Initializers

extension TokenClassificationPipeline {
    /// Create a pipeline for Named Entity Recognition (NER)
    public static func ner(engineType: EngineType = .auto) async throws -> TokenClassificationPipeline {
        // Default NER model
        try await TokenClassificationPipeline(
            model: "dslim/bert-base-NER",
            engineType: engineType
        )
    }

    /// Create a pipeline for Part-of-Speech (POS) tagging
    public static func pos(engineType: EngineType = .auto) async throws -> TokenClassificationPipeline {
        // Default POS model (would need actual model ID)
        try await TokenClassificationPipeline(
            model: "vblagoje/bert-english-uncased-finetuned-pos",
            engineType: engineType
        )
    }
}
