import Foundation
import CoreGraphics
import CoreML
import MLModelCore
import MLModelEngines
import MLModelUtils

/// Model for object detection tasks
///
/// Detects objects in images and returns bounding boxes with labels.
///
/// ## Example
///
/// ```swift
/// let model = try await ObjectDetectionModel.load("facebook/detr-resnet-50")
/// let output = try await model.predict(image: myImage)
/// for detection in output.detections {
///     print("\(detection.label): \(detection.confidence)")
///     print("Box: \(detection.box)")
/// }
/// ```
public actor ObjectDetectionModel: Model {
    // MARK: - Properties

    public let task: TaskType = .objectDetection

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

    /// Confidence threshold
    private let confidenceThreshold: Float

    /// IoU threshold for NMS
    private let iouThreshold: Float

    // MARK: - Initialization

    private init(
        configuration: any ModelConfiguration,
        engine: any MLEngine,
        processor: ImageProcessor,
        labels: [String],
        confidenceThreshold: Float = 0.5,
        iouThreshold: Float = 0.5
    ) {
        self.configuration = configuration
        self.engine = engine
        self.processor = processor
        self.labels = labels
        self.confidenceThreshold = confidenceThreshold
        self.iouThreshold = iouThreshold
    }

    // MARK: - Loading

    /// Load model with protocol-conforming signature
    public static func load(
        _ modelID: String,
        revision: String? = nil,
        engineType: EngineType = .auto
    ) async throws -> ObjectDetectionModel {
        try await load(
            modelID,
            revision: revision,
            engineType: engineType,
            confidenceThreshold: 0.5,
            iouThreshold: 0.5
        )
    }

    /// Load model with custom thresholds
    public static func load(
        _ modelID: String,
        revision: String? = nil,
        engineType: EngineType = .auto,
        confidenceThreshold: Float = 0.5,
        iouThreshold: Float = 0.5
    ) async throws -> ObjectDetectionModel {
        // Load model files
        let loader = ModelLoader()
        let (modelURL, config) = try await loader.load(modelID, revision: revision)

        // Verify task type
        guard config.taskType == .objectDetection else {
            throw MLModelError.unsupportedModelType("Model is not for object detection")
        }

        // Create engine
        let factory = EngineFactory.shared
        let engine = try await factory.makeEngine(type: engineType, for: .objectDetection)

        // Load model into engine
        try await engine.load(from: modelURL, configuration: config)

        // Create image processor
        let imageSize: Int
        if let visionConfig = config as? VisionConfig {
            imageSize = visionConfig.imageSize
        } else {
            imageSize = 800 // Default for object detection
        }

        let processor = ImageProcessor(
            targetSize: CGSize(width: imageSize, height: imageSize),
            normalization: .imagenet,
            maintainAspectRatio: true,
            outputFormat: .pixelBuffer
        )

        // Load labels
        let labels = try loadLabels(from: modelURL)

        let model = ObjectDetectionModel(
            configuration: config,
            engine: engine,
            processor: processor,
            labels: labels,
            confidenceThreshold: confidenceThreshold,
            iouThreshold: iouThreshold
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

    /// Detect objects in an image
    ///
    /// - Parameter image: Input image
    /// - Returns: Object detection output with bounding boxes and labels
    /// - Throws: ``MLModelError`` if prediction fails
    public func predict(image: CGImage) async throws -> ObjectDetectionOutput {
        // Store original image size for coordinate conversion
        let originalWidth = image.width
        let originalHeight = image.height

        // Preprocess image
        let input = try processor.process(image: image)

        // Run inference
        let outputs = try await engine.predict(inputs: ["image": input])

        // Post-process results
        return try processOutputs(
            outputs,
            originalWidth: originalWidth,
            originalHeight: originalHeight
        )
    }

    /// Detect objects in multiple images
    ///
    /// - Parameter images: Array of input images
    /// - Returns: Array of object detection outputs
    /// - Throws: ``MLModelError`` if prediction fails
    public func predict(images: [CGImage]) async throws -> [ObjectDetectionOutput] {
        var results: [ObjectDetectionOutput] = []

        for image in images {
            let output = try await predict(image: image)
            results.append(output)
        }

        return results
    }

    // MARK: - Private Helpers

    private func processOutputs(
        _ outputs: [String: Any],
        originalWidth: Int,
        originalHeight: Int
    ) throws -> ObjectDetectionOutput {
        var detections: [Detection] = []

        // Try different output formats
        if let boxes = outputs["boxes"] as? MLMultiArray,
           let scores = outputs["scores"] as? MLMultiArray,
           let labels = outputs["labels"] as? MLMultiArray {
            // Format 1: Separate boxes, scores, labels
            detections = try parseDetections(
                boxes: boxes,
                scores: scores,
                labels: labels,
                originalWidth: originalWidth,
                originalHeight: originalHeight
            )
        } else if let predictions = outputs["predictions"] as? MLMultiArray {
            // Format 2: Combined predictions array
            detections = try parseCombinedPredictions(
                predictions,
                originalWidth: originalWidth,
                originalHeight: originalHeight
            )
        }

        // Apply NMS
        let filteredDetections = applyNMS(detections)

        return ObjectDetectionOutput(detections: filteredDetections)
    }

    private func parseDetections(
        boxes: MLMultiArray,
        scores: MLMultiArray,
        labels: MLMultiArray,
        originalWidth: Int,
        originalHeight: Int
    ) throws -> [Detection] {
        let boxesArray = DataTransforms.toArray(boxes)
        let scoresArray = DataTransforms.toArray(scores)
        let labelsArray = DataTransforms.toArray(labels)

        let numDetections = scoresArray.count
        var detections: [Detection] = []

        for i in 0..<numDetections {
            let score = scoresArray[i]

            // Filter by confidence threshold
            guard score >= confidenceThreshold else { continue }

            // Get box coordinates (assuming [x, y, width, height] or [x1, y1, x2, y2])
            let boxOffset = i * 4
            let x1 = boxesArray[boxOffset]
            let y1 = boxesArray[boxOffset + 1]
            let x2 = boxesArray[boxOffset + 2]
            let y2 = boxesArray[boxOffset + 3]

            // Convert to [x, y, width, height] format
            let box = BoundingBox(
                x: Double(x1) * Double(originalWidth),
                y: Double(y1) * Double(originalHeight),
                width: Double(x2 - x1) * Double(originalWidth),
                height: Double(y2 - y1) * Double(originalHeight)
            )

            // Get label
            let labelIndex = Int(labelsArray[i])
            let label = labelIndex < self.labels.count ? self.labels[labelIndex] : "object_\(labelIndex)"

            detections.append(Detection(
                box: box,
                label: label,
                confidence: Double(score)
            ))
        }

        return detections
    }

    private func parseCombinedPredictions(
        _ predictions: MLMultiArray,
        originalWidth: Int,
        originalHeight: Int
    ) throws -> [Detection] {
        // Placeholder for combined format parsing
        // Would need to know the specific model's output format
        return []
    }

    private func applyNMS(_ detections: [Detection]) -> [Detection] {
        // Simple NMS implementation
        var filtered: [Detection] = []
        var remaining = detections.sorted { $0.confidence > $1.confidence }

        while !remaining.isEmpty {
            let current = remaining.removeFirst()
            filtered.append(current)

            // Remove overlapping boxes
            remaining = remaining.filter { detection in
                let iou = calculateIoU(current.box, detection.box)
                return iou < Double(iouThreshold)
            }
        }

        return filtered
    }

    private func calculateIoU(_ box1: BoundingBox, _ box2: BoundingBox) -> Double {
        // Calculate intersection
        let x1 = max(box1.x, box2.x)
        let y1 = max(box1.y, box2.y)
        let x2 = min(box1.x + box1.width, box2.x + box2.width)
        let y2 = min(box1.y + box1.height, box2.y + box2.height)

        guard x2 > x1 && y2 > y1 else { return 0.0 }

        let intersection = (x2 - x1) * (y2 - y1)
        let area1 = box1.width * box1.height
        let area2 = box2.width * box2.height
        let union = area1 + area2 - intersection

        return intersection / union
    }

    private static func loadLabels(from modelURL: URL) throws -> [String] {
        // Try to load labels from config
        let configPath = modelURL.appendingPathComponent("config.json")

        if FileManager.default.fileExists(atPath: configPath.path) {
            let data = try Data(contentsOf: configPath)
            if let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if let id2label = json["id2label"] as? [String: String] {
                    let sortedLabels = id2label.sorted { Int($0.key) ?? 0 < Int($1.key) ?? 0 }
                    return sortedLabels.map { $0.value }
                }
            }
        }

        // Try labels file
        let labelsPath = modelURL.appendingPathComponent("labels.txt")
        if FileManager.default.fileExists(atPath: labelsPath.path) {
            let content = try String(contentsOf: labelsPath, encoding: .utf8)
            return content.components(separatedBy: .newlines)
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
        }

        // Default COCO labels
        return ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
                "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
                "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
                "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee"]
    }
}

// MARK: - Output Types

/// Bounding box in image coordinates
public struct BoundingBox: Sendable {
    /// X coordinate (left)
    public let x: Double

    /// Y coordinate (top)
    public let y: Double

    /// Width
    public let width: Double

    /// Height
    public let height: Double

    /// Center X coordinate
    public var centerX: Double { x + width / 2 }

    /// Center Y coordinate
    public var centerY: Double { y + height / 2 }

    /// Area
    public var area: Double { width * height }

    public init(x: Double, y: Double, width: Double, height: Double) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }
}

/// Single object detection
public struct Detection: Sendable {
    /// Bounding box
    public let box: BoundingBox

    /// Class label
    public let label: String

    /// Confidence score (0.0 to 1.0)
    public let confidence: Double

    public init(box: BoundingBox, label: String, confidence: Double) {
        self.box = box
        self.label = label
        self.confidence = confidence
    }
}

/// Output from object detection model
public struct ObjectDetectionOutput: Sendable {
    /// Detected objects
    public let detections: [Detection]

    /// Number of detections
    public var count: Int { detections.count }

    /// Get detections filtered by label
    public func detections(withLabel label: String) -> [Detection] {
        detections.filter { $0.label == label }
    }

    /// Get top K detections by confidence
    public func topK(_ k: Int) -> [Detection] {
        Array(detections.sorted { $0.confidence > $1.confidence }.prefix(k))
    }

    public init(detections: [Detection]) {
        self.detections = detections
    }
}
