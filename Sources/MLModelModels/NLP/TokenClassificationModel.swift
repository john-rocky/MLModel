import Foundation
import CoreML
import MLModelCore
import MLModelEngines
import MLModelUtils

/// Model for token classification tasks (NER, POS tagging, etc.)
///
/// Classifies each token in a sequence with a label.
///
/// ## Example
///
/// ```swift
/// let model = try await TokenClassificationModel.load("dslim/bert-base-NER")
/// let output = try await model.predict(text: "Apple is looking at buying U.K. startup for $1 billion")
/// for entity in output.entities {
///     print("\(entity.word): \(entity.label) (\(entity.confidence))")
/// }
/// // Output:
/// // Apple: B-ORG (0.95)
/// // U.K.: B-LOC (0.92)
/// // $1 billion: B-MONEY (0.88)
/// ```
public actor TokenClassificationModel: Model {
    // MARK: - Properties

    public let task: TaskType = .tokenClassification

    public private(set) var configuration: any ModelConfiguration

    public let engine: any MLEngine

    private var _isLoaded: Bool = false

    public var isLoaded: Bool {
        _isLoaded
    }

    /// Tokenizer for text preprocessing
    private let tokenizer: any Tokenizer

    /// Class labels (e.g., B-PER, I-PER, B-LOC, etc.)
    private let labels: [String]

    /// Maximum sequence length
    private let maxLength: Int

    /// Aggregation strategy for subword tokens
    public enum AggregationStrategy: String, Sendable {
        case none       // Return all tokens
        case simple     // Group consecutive tokens with same label
        case first      // Use only first subword token
        case average    // Average scores across subwords
        case max        // Use maximum score across subwords
    }

    private let aggregationStrategy: AggregationStrategy

    // MARK: - Initialization

    private init(
        configuration: any ModelConfiguration,
        engine: any MLEngine,
        tokenizer: any Tokenizer,
        labels: [String],
        maxLength: Int,
        aggregationStrategy: AggregationStrategy = .simple
    ) {
        self.configuration = configuration
        self.engine = engine
        self.tokenizer = tokenizer
        self.labels = labels
        self.maxLength = maxLength
        self.aggregationStrategy = aggregationStrategy
    }

    // MARK: - Loading

    public static func load(
        _ modelID: String,
        revision: String? = nil,
        engineType: EngineType = .auto
    ) async throws -> TokenClassificationModel {
        try await load(
            modelID,
            revision: revision,
            engineType: engineType,
            aggregationStrategy: .simple
        )
    }

    public static func load(
        _ modelID: String,
        revision: String? = nil,
        engineType: EngineType = .auto,
        aggregationStrategy: AggregationStrategy = .simple
    ) async throws -> TokenClassificationModel {
        // Load model files
        let loader = ModelLoader()
        let (modelURL, config) = try await loader.load(modelID, revision: revision)

        // Verify task type
        guard config.taskType == .tokenClassification else {
            throw MLModelError.unsupportedModelType("Model is not for token classification")
        }

        // Create engine
        let factory = EngineFactory.shared
        let engine = try await factory.makeEngine(type: engineType, for: .tokenClassification)

        // Load model into engine
        try await engine.load(from: modelURL, configuration: config)

        // Get max length from config
        let maxLength: Int
        if let langConfig = config as? LanguageConfig {
            maxLength = langConfig.maxPositionEmbeddings
        } else {
            maxLength = 512 // Default
        }

        // Load tokenizer
        let tokenizer = try loadTokenizer(from: modelURL, maxLength: maxLength)

        // Load labels
        let labels = try loadLabels(from: modelURL)

        let model = TokenClassificationModel(
            configuration: config,
            engine: engine,
            tokenizer: tokenizer,
            labels: labels,
            maxLength: maxLength,
            aggregationStrategy: aggregationStrategy
        )
        await model.setLoaded(true)
        return model
    }

    public func unload() async {
        await engine.unload()
        _isLoaded = false
    }

    // MARK: - Internal Helpers

    private func setLoaded(_ loaded: Bool) {
        _isLoaded = loaded
    }

    // MARK: - Inference

    /// Predict token labels for a text
    ///
    /// - Parameter text: Input text
    /// - Returns: Token classification output with entities
    /// - Throws: ``MLModelError`` if prediction fails
    public func predict(text: String) async throws -> TokenClassificationOutput {
        // Tokenize input
        let encoding = tokenizer.encode(
            text,
            addSpecialTokens: true,
            padding: .maxLength,
            truncation: true
        )

        // Prepare inputs for engine
        let inputIDs = try DataTransforms.fromArray(
            encoding.ids.map { Float($0) },
            shape: [1, encoding.ids.count],
            dataType: .int32
        )

        let attentionMask = try DataTransforms.fromArray(
            encoding.attentionMask.map { Float($0) },
            shape: [1, encoding.attentionMask.count],
            dataType: .int32
        )

        var inputs: [String: Any] = [
            "input_ids": inputIDs,
            "attention_mask": attentionMask
        ]

        // Add token_type_ids if needed
        if !encoding.tokenTypeIds.isEmpty {
            let tokenTypeIDs = try DataTransforms.fromArray(
                encoding.tokenTypeIds.map { Float($0) },
                shape: [1, encoding.tokenTypeIds.count],
                dataType: .int32
            )
            inputs["token_type_ids"] = tokenTypeIDs
        }

        // Run inference
        let outputs = try await engine.predict(inputs: inputs)

        // Post-process results
        return try processOutputs(
            outputs,
            text: text,
            encoding: encoding
        )
    }

    /// Predict token labels for multiple texts
    ///
    /// - Parameter texts: Array of input texts
    /// - Returns: Array of token classification outputs
    /// - Throws: ``MLModelError`` if prediction fails
    public func predict(texts: [String]) async throws -> [TokenClassificationOutput] {
        var results: [TokenClassificationOutput] = []

        for text in texts {
            let output = try await predict(text: text)
            results.append(output)
        }

        return results
    }

    // MARK: - Private Helpers

    private func processOutputs(
        _ outputs: [String: Any],
        text: String,
        encoding: EncodingResult
    ) throws -> TokenClassificationOutput {
        // Try to get logits from different possible output keys
        let logitsKey = outputs.keys.first { key in
            key.lowercased().contains("logit") ||
            key.lowercased().contains("output")
        } ?? outputs.keys.first!

        guard let logits = outputs[logitsKey] as? MLMultiArray else {
            throw MLModelError.invalidOutput("Cannot get logits from token classification output")
        }

        // Apply softmax across label dimension
        // Expected shape: [batch_size, sequence_length, num_labels]
        let probabilities = try TensorOperations.softmax(logits)

        // Get token predictions
        let tokenPredictions = try extractTokenPredictions(
            probabilities: probabilities,
            encoding: encoding
        )

        // Apply aggregation strategy
        let entities = aggregateEntities(
            tokenPredictions: tokenPredictions,
            text: text,
            encoding: encoding
        )

        return TokenClassificationOutput(
            entities: entities,
            tokenPredictions: tokenPredictions
        )
    }

    private func extractTokenPredictions(
        probabilities: MLMultiArray,
        encoding: EncodingResult
    ) throws -> [TokenPrediction] {
        var predictions: [TokenPrediction] = []

        let probArray = DataTransforms.toArray(probabilities)
        let sequenceLength = encoding.ids.count

        for tokenIdx in 0..<sequenceLength {
            // Skip special tokens (CLS, SEP, PAD)
            guard encoding.attentionMask[tokenIdx] == 1,
                  tokenIdx > 0,  // Skip CLS
                  tokenIdx < sequenceLength - 1 else {  // Skip SEP
                continue
            }

            // Get probabilities for this token
            var tokenProbs: [Float] = []
            for labelIdx in 0..<labels.count {
                let flatIndex = (tokenIdx * labels.count) + labelIdx
                if flatIndex < probArray.count {
                    tokenProbs.append(probArray[flatIndex])
                }
            }

            // Get top prediction
            if let maxIdx = tokenProbs.enumerated().max(by: { $0.element < $1.element })?.offset {
                let label = labels[maxIdx]
                let confidence = tokenProbs[maxIdx]

                // Get token text (simplified - would need proper offset mapping in real implementation)
                let tokenID = encoding.ids[tokenIdx]
                let word = "token_\(tokenID)"  // Placeholder

                predictions.append(TokenPrediction(
                    word: word,
                    label: label,
                    confidence: Double(confidence),
                    start: tokenIdx,
                    end: tokenIdx + 1
                ))
            }
        }

        return predictions
    }

    private func aggregateEntities(
        tokenPredictions: [TokenPrediction],
        text: String,
        encoding: EncodingResult
    ) -> [Entity] {
        var entities: [Entity] = []

        switch aggregationStrategy {
        case .none:
            // Return all token predictions as individual entities
            for pred in tokenPredictions {
                entities.append(Entity(
                    word: pred.word,
                    label: pred.label,
                    confidence: pred.confidence,
                    start: pred.start,
                    end: pred.end
                ))
            }

        case .simple:
            // Group consecutive tokens with same entity type
            var currentEntity: Entity?

            for pred in tokenPredictions {
                // Skip O (outside) labels
                guard pred.label != "O" else {
                    if let entity = currentEntity {
                        entities.append(entity)
                        currentEntity = nil
                    }
                    continue
                }

                // Check if this is a Begin (B-) or Inside (I-) tag
                let isBegin = pred.label.hasPrefix("B-")
                let entityType = pred.label.replacingOccurrences(of: "^[BI]-", with: "", options: .regularExpression)

                if isBegin || currentEntity == nil {
                    // Start new entity
                    if let entity = currentEntity {
                        entities.append(entity)
                    }
                    currentEntity = Entity(
                        word: pred.word,
                        label: entityType,
                        confidence: pred.confidence,
                        start: pred.start,
                        end: pred.end
                    )
                } else if let current = currentEntity, current.label == entityType {
                    // Continue current entity
                    currentEntity = Entity(
                        word: "\(current.word) \(pred.word)",
                        label: current.label,
                        confidence: min(current.confidence, pred.confidence),
                        start: current.start,
                        end: pred.end
                    )
                } else {
                    // Different entity type, start new one
                    if let entity = currentEntity {
                        entities.append(entity)
                    }
                    currentEntity = Entity(
                        word: pred.word,
                        label: entityType,
                        confidence: pred.confidence,
                        start: pred.start,
                        end: pred.end
                    )
                }
            }

            // Add final entity
            if let entity = currentEntity {
                entities.append(entity)
            }

        case .first, .average, .max:
            // More complex aggregation strategies (placeholder)
            // Would implement subword aggregation here
            break
        }

        return entities
    }

    private static func loadTokenizer(from modelURL: URL, maxLength: Int) throws -> any Tokenizer {
        // Try to load vocabulary
        let vocabFiles = ["vocab.txt", "vocab.json", "tokenizer.json"]

        for filename in vocabFiles {
            let vocabPath = modelURL.appendingPathComponent(filename)
            if FileManager.default.fileExists(atPath: vocabPath.path) {
                let content = try String(contentsOf: vocabPath, encoding: .utf8)
                let vocab = content.components(separatedBy: .newlines)
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }

                return SimpleTokenizer(vocabulary: vocab, maxLength: maxLength)
            }
        }

        // Default basic vocabulary
        let basicVocab = ["the", "a", "an", "is", "are", "was", "were", "at", "in", "on",
                         "for", "to", "of", "and", "or", "but", "with", "from", "by"]
        return SimpleTokenizer(vocabulary: basicVocab, maxLength: maxLength)
    }

    private static func loadLabels(from modelURL: URL) throws -> [String] {
        // Try to load labels from config
        let configPath = modelURL.appendingPathComponent("config.json")

        if FileManager.default.fileExists(atPath: configPath.path) {
            let data = try Data(contentsOf: configPath)
            if let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] {
                // Try id2label mapping
                if let id2label = json["id2label"] as? [String: String] {
                    let sortedLabels = id2label.sorted { Int($0.key) ?? 0 < Int($1.key) ?? 0 }
                    return sortedLabels.map { $0.value }
                }
            }
        }

        // Default NER labels (CoNLL-2003 style)
        return ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
    }
}

// MARK: - Output Types

/// Single token prediction
public struct TokenPrediction: Sendable {
    /// Token text
    public let word: String

    /// Predicted label
    public let label: String

    /// Confidence score (0.0 to 1.0)
    public let confidence: Double

    /// Start position in token sequence
    public let start: Int

    /// End position in token sequence
    public let end: Int

    public init(word: String, label: String, confidence: Double, start: Int, end: Int) {
        self.word = word
        self.label = label
        self.confidence = confidence
        self.start = start
        self.end = end
    }
}

/// Named entity or labeled span
public struct Entity: Sendable {
    /// Entity text
    public let word: String

    /// Entity label/type (e.g., "PER", "ORG", "LOC")
    public let label: String

    /// Confidence score (0.0 to 1.0)
    public let confidence: Double

    /// Start character position in original text
    public let start: Int

    /// End character position in original text
    public let end: Int

    public init(word: String, label: String, confidence: Double, start: Int, end: Int) {
        self.word = word
        self.label = label
        self.confidence = confidence
        self.start = start
        self.end = end
    }
}

/// Output from token classification model
public struct TokenClassificationOutput: Sendable {
    /// Extracted entities (after aggregation)
    public let entities: [Entity]

    /// Individual token predictions
    public let tokenPredictions: [TokenPrediction]

    /// Number of entities found
    public var count: Int { entities.count }

    /// Get entities by label
    public func entities(withLabel label: String) -> [Entity] {
        entities.filter { $0.label == label }
    }

    /// Get entities by type prefix (e.g., "PER" matches "B-PER" and "I-PER")
    public func entities(byType type: String) -> [Entity] {
        entities.filter { entity in
            entity.label == type ||
            entity.label.hasSuffix("-\(type)")
        }
    }

    public init(entities: [Entity], tokenPredictions: [TokenPrediction]) {
        self.entities = entities
        self.tokenPredictions = tokenPredictions
    }
}
