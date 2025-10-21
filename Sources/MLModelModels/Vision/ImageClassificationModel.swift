import Foundation
import CoreGraphics
import CoreML
import MLModelCore
import MLModelEngines
import MLModelUtils

/// Model for image classification tasks
///
/// Classifies images into predefined categories.
///
/// ## Example
///
/// ```swift
/// let model = try await ImageClassificationModel.load("apple/mobilenet-v3")
/// let output = try await model.predict(image: myImage)
/// print("Label: \(output.label)")
/// print("Confidence: \(output.confidence)")
/// ```
public actor ImageClassificationModel: Model {
    // MARK: - Properties

    public let task: TaskType = .imageClassification

    public private(set) var configuration: any ModelConfiguration

    public let engine: any MLEngine

    private var _isLoaded: Bool = false

    public var isLoaded: Bool {
        _isLoaded
    }

    /// Image processor for preprocessing
    private let processor: ImageProcessor

    /// Class labels
    private let labels: [String]

    // MARK: - Initialization

    private init(
        configuration: any ModelConfiguration,
        engine: any MLEngine,
        processor: ImageProcessor,
        labels: [String]
    ) {
        self.configuration = configuration
        self.engine = engine
        self.processor = processor
        self.labels = labels
    }

    // MARK: - Loading

    public static func load(
        _ modelID: String,
        revision: String? = nil,
        engineType: EngineType = .auto
    ) async throws -> ImageClassificationModel {
        // Load model files
        let loader = ModelLoader()
        let (modelURL, config) = try await loader.load(modelID, revision: revision)

        // Verify task type
        guard config.taskType == .imageClassification else {
            throw MLModelError.unsupportedModelType("Model is not for image classification")
        }

        // Create engine
        let factory = EngineFactory.shared
        let engine = try await factory.makeEngine(type: engineType, for: .imageClassification)

        // Load model into engine
        try await engine.load(from: modelURL, configuration: config)

        // Create image processor
        let imageSize: Int
        if let visionConfig = config as? VisionConfig {
            imageSize = visionConfig.imageSize
        } else {
            imageSize = 224 // Default
        }

        let processor = ImageProcessor(
            targetSize: CGSize(width: imageSize, height: imageSize),
            normalization: .imagenet,
            maintainAspectRatio: false,
            outputFormat: .pixelBuffer
        )

        // Load labels
        let labels = try loadLabels(from: modelURL)

        let model = ImageClassificationModel(
            configuration: config,
            engine: engine,
            processor: processor,
            labels: labels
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

    /// Predict class for an image
    ///
    /// - Parameter image: Input image
    /// - Returns: Classification output with label and confidence
    /// - Throws: ``MLModelError`` if prediction fails
    public func predict(image: CGImage) async throws -> ImageClassificationOutput {
        // Preprocess image
        let input = try processor.process(image: image)

        // Run inference
        let outputs = try await engine.predict(inputs: ["image": input])

        // Post-process results
        return try processOutputs(outputs)
    }

    /// Predict classes for multiple images
    ///
    /// - Parameter images: Array of input images
    /// - Returns: Array of classification outputs
    /// - Throws: ``MLModelError`` if prediction fails
    public func predict(images: [CGImage]) async throws -> [ImageClassificationOutput] {
        var results: [ImageClassificationOutput] = []

        for image in images {
            let output = try await predict(image: image)
            results.append(output)
        }

        return results
    }

    // MARK: - Private Helpers

    private func processOutputs(_ outputs: [String: Any]) throws -> ImageClassificationOutput {
        // Try to get predictions from different possible output keys
        let predictionKey = outputs.keys.first { key in
            key.lowercased().contains("class") || key.lowercased().contains("label") || key.lowercased().contains("prediction")
        } ?? outputs.keys.first!

        let prediction = outputs[predictionKey]

        // Handle different output formats
        if let classLabel = prediction as? String {
            // Direct string label
            return ImageClassificationOutput(label: classLabel, confidence: 1.0, scores: [:])
        } else if let classIndex = prediction as? Int {
            // Class index
            let label = classIndex < labels.count ? labels[classIndex] : "class_\(classIndex)"
            return ImageClassificationOutput(label: label, confidence: 1.0, scores: [:])
        } else if let probabilities = prediction as? MLMultiArray {
            // Probability distribution
            return try processProbabilities(probabilities)
        } else if let dict = prediction as? [String: Any] {
            // Dictionary with label and confidence
            if let label = dict["label"] as? String ?? dict["class"] as? String,
               let confidence = dict["confidence"] as? Double ?? dict["score"] as? Double {
                return ImageClassificationOutput(label: label, confidence: confidence, scores: [:])
            }
        }

        throw MLModelError.invalidOutput("Cannot parse classification output")
    }

    private func processProbabilities(_ probabilities: MLMultiArray) throws -> ImageClassificationOutput {
        // Apply softmax if needed
        let probs = try TensorOperations.softmax(probabilities)

        // Get top prediction
        let topIndex = TensorOperations.argmax(probs)
        let topLabel = topIndex < labels.count ? labels[topIndex] : "class_\(topIndex)"

        // Get all scores
        let probArray = DataTransforms.toArray(probs)
        var scores: [String: Float] = [:]
        for (index, score) in probArray.enumerated() {
            let label = index < labels.count ? labels[index] : "class_\(index)"
            scores[label] = score
        }

        let confidence = probArray[topIndex]

        return ImageClassificationOutput(
            label: topLabel,
            confidence: Double(confidence),
            scores: scores
        )
    }

    private static func loadLabels(from modelURL: URL) throws -> [String] {
        // Try to load labels from various files
        let possibleFiles = ["labels.txt", "imagenet_labels.txt", "classes.txt"]

        for filename in possibleFiles {
            let labelPath = modelURL.appendingPathComponent(filename)
            if FileManager.default.fileExists(atPath: labelPath.path) {
                let content = try String(contentsOf: labelPath, encoding: .utf8)
                let labels = content.components(separatedBy: .newlines)
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
                return labels
            }
        }

        // If no label file found, generate generic labels
        // Assuming 1000 classes (ImageNet default)
        return (0..<1000).map { "class_\($0)" }
    }
}

// MARK: - Output

/// Output from image classification model
public struct ImageClassificationOutput: Sendable {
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
