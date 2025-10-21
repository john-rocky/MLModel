import Foundation
import CoreML
import MLModelCore
import MLModelEngines
import MLModelUtils

/// Model for text classification tasks
///
/// Classifies text into predefined categories (sentiment, topic, etc.).
///
/// ## Example
///
/// ```swift
/// let model = try await TextClassificationModel.load("distilbert-base-uncased-finetuned-sst-2-english")
/// let output = try await model.predict(text: "I love this product!")
/// print("Label: \(output.label)")
/// print("Confidence: \(output.confidence)")
/// ```
public actor TextClassificationModel: Model {
    // MARK: - Properties

    public let task: TaskType = .textClassification

    public private(set) var configuration: any ModelConfiguration

    public let engine: any MLEngine

    private var _isLoaded: Bool = false

    public var isLoaded: Bool {
        _isLoaded
    }

    /// Tokenizer for text preprocessing
    private let tokenizer: any Tokenizer

    /// Class labels
    private let labels: [String]

    /// Maximum sequence length
    private let maxLength: Int

    // MARK: - Initialization

    private init(
        configuration: any ModelConfiguration,
        engine: any MLEngine,
        tokenizer: any Tokenizer,
        labels: [String],
        maxLength: Int
    ) {
        self.configuration = configuration
        self.engine = engine
        self.tokenizer = tokenizer
        self.labels = labels
        self.maxLength = maxLength
    }

    // MARK: - Loading

    public static func load(
        _ modelID: String,
        revision: String? = nil,
        engineType: EngineType = .auto
    ) async throws -> TextClassificationModel {
        // Load model files
        let loader = ModelLoader()
        let (modelURL, config) = try await loader.load(modelID, revision: revision)

        // Verify task type
        guard config.taskType == .textClassification else {
            throw MLModelError.unsupportedModelType("Model is not for text classification")
        }

        // Create engine
        let factory = EngineFactory.shared
        let engine = try await factory.makeEngine(type: engineType, for: .textClassification)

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

        let model = TextClassificationModel(
            configuration: config,
            engine: engine,
            tokenizer: tokenizer,
            labels: labels,
            maxLength: maxLength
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

    /// Predict class for a text
    ///
    /// - Parameter text: Input text
    /// - Returns: Classification output with label and confidence
    /// - Throws: ``MLModelError`` if prediction fails
    public func predict(text: String) async throws -> TextClassificationOutput {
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
        return try processOutputs(outputs)
    }

    /// Predict classes for multiple texts
    ///
    /// - Parameter texts: Array of input texts
    /// - Returns: Array of classification outputs
    /// - Throws: ``MLModelError`` if prediction fails
    public func predict(texts: [String]) async throws -> [TextClassificationOutput] {
        var results: [TextClassificationOutput] = []

        for text in texts {
            let output = try await predict(text: text)
            results.append(output)
        }

        return results
    }

    // MARK: - Private Helpers

    private func processOutputs(_ outputs: [String: Any]) throws -> TextClassificationOutput {
        // Try to get logits/predictions from different possible output keys
        let predictionKey = outputs.keys.first { key in
            key.lowercased().contains("logit") ||
            key.lowercased().contains("prediction") ||
            key.lowercased().contains("output")
        } ?? outputs.keys.first!

        let prediction = outputs[predictionKey]

        // Handle different output formats
        if let probabilities = prediction as? MLMultiArray {
            return try processProbabilities(probabilities)
        } else if let label = prediction as? String {
            return TextClassificationOutput(label: label, confidence: 1.0, scores: [:])
        } else if let classIndex = prediction as? Int {
            let label = classIndex < labels.count ? labels[classIndex] : "LABEL_\(classIndex)"
            return TextClassificationOutput(label: label, confidence: 1.0, scores: [:])
        }

        throw MLModelError.invalidOutput("Cannot parse text classification output")
    }

    private func processProbabilities(_ probabilities: MLMultiArray) throws -> TextClassificationOutput {
        // Apply softmax
        let probs = try TensorOperations.softmax(probabilities)

        // Get top prediction
        let topIndex = TensorOperations.argmax(probs)
        let topLabel = topIndex < labels.count ? labels[topIndex] : "LABEL_\(topIndex)"

        // Get all scores
        let probArray = DataTransforms.toArray(probs)
        var scores: [String: Float] = [:]
        for (index, score) in probArray.enumerated() {
            let label = index < labels.count ? labels[index] : "LABEL_\(index)"
            scores[label] = score
        }

        let confidence = probArray[topIndex]

        return TextClassificationOutput(
            label: topLabel,
            confidence: Double(confidence),
            scores: scores
        )
    }

    private static func loadTokenizer(from modelURL: URL, maxLength: Int) throws -> any Tokenizer {
        // Try to load vocabulary
        let vocabFiles = ["vocab.txt", "vocab.json", "tokenizer.json"]

        for filename in vocabFiles {
            let vocabPath = modelURL.appendingPathComponent(filename)
            if FileManager.default.fileExists(atPath: vocabPath.path) {
                // For now, create a simple tokenizer with basic vocabulary
                // In a real implementation, you would parse the vocab file
                let content = try String(contentsOf: vocabPath, encoding: .utf8)
                let vocab = content.components(separatedBy: .newlines)
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }

                return SimpleTokenizer(vocabulary: vocab, maxLength: maxLength)
            }
        }

        // If no vocab file found, create a simple tokenizer with basic English words
        let basicVocab = ["the", "a", "an", "is", "are", "was", "were", "good", "bad",
                         "positive", "negative", "love", "hate", "great", "terrible",
                         "amazing", "awful", "excellent", "poor", "best", "worst"]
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

                // Try label2id mapping
                if let label2id = json["label2id"] as? [String: Int] {
                    let sortedLabels = label2id.sorted { $0.value < $1.value }
                    return sortedLabels.map { $0.key }
                }
            }
        }

        // Default labels for binary classification (sentiment)
        return ["NEGATIVE", "POSITIVE"]
    }
}

// MARK: - Output

/// Output from text classification model
public struct TextClassificationOutput: Sendable {
    /// Predicted class label
    public let label: String

    /// Confidence score (0.0 to 1.0)
    public let confidence: Double

    /// Scores for all classes
    public let scores: [String: Float]

    /// Top K predictions
    public func topK(_ k: Int) -> [(label: String, confidence: Float)] {
        scores.sorted { $0.value > $1.value }
            .prefix(k)
            .map { ($0.key, $0.value) }
    }

    public init(label: String, confidence: Double, scores: [String: Float]) {
        self.label = label
        self.confidence = confidence
        self.scores = scores
    }
}
