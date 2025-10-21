import Foundation
import CoreGraphics
import MLModelCore
import MLModelModels

#if canImport(UIKit)
import UIKit
#elseif canImport(AppKit)
import AppKit
#endif

/// Pipeline for object detection
///
/// Provides a simple interface for detecting objects in images.
///
/// ## Example
///
/// ```swift
/// // Create pipeline
/// let pipeline = try await ObjectDetectionPipeline(
///     model: "facebook/detr-resnet-50"
/// )
///
/// // Detect objects
/// let result = try await pipeline(myImage)
/// print("Found \(result.count) objects")
///
/// for detection in result.detections {
///     print("\(detection.label): \(detection.confidence * 100)%")
///     print("  Box: x=\(detection.box.x), y=\(detection.box.y)")
/// }
/// ```
public actor ObjectDetectionPipeline: Pipeline {
    // MARK: - Types

    public typealias Input = CGImage
    public typealias Output = ObjectDetectionOutput

    // MARK: - Properties

    public let task: TaskType = .objectDetection

    /// Underlying model
    private let model: ObjectDetectionModel

    // MARK: - Initialization

    /// Create a new object detection pipeline
    ///
    /// - Parameters:
    ///   - model: Model ID (e.g., "facebook/detr-resnet-50")
    ///   - revision: Git revision (optional)
    ///   - engineType: Engine type to use (default: .auto)
    ///   - confidenceThreshold: Minimum confidence for detections (default: 0.5)
    ///   - iouThreshold: IoU threshold for NMS (default: 0.5)
    /// - Throws: ``MLModelError`` if pipeline creation fails
    public init(
        model modelID: String,
        revision: String? = nil,
        engineType: EngineType = .auto,
        confidenceThreshold: Float = 0.5,
        iouThreshold: Float = 0.5
    ) async throws {
        self.model = try await ObjectDetectionModel.load(
            modelID,
            revision: revision,
            engineType: engineType,
            confidenceThreshold: confidenceThreshold,
            iouThreshold: iouThreshold
        )
    }

    /// Create a pipeline with an existing model
    ///
    /// - Parameter model: Pre-loaded object detection model
    public init(model: ObjectDetectionModel) {
        self.model = model
    }

    // MARK: - Inference

    /// Detect objects in a single image
    ///
    /// - Parameter image: Input image
    /// - Returns: Object detection result
    /// - Throws: ``MLModelError`` if detection fails
    public func callAsFunction(_ image: CGImage) async throws -> ObjectDetectionOutput {
        try await model.predict(image: image)
    }

    /// Detect objects in multiple images
    ///
    /// - Parameter images: Array of input images
    /// - Returns: Array of object detection results
    /// - Throws: ``MLModelError`` if detection fails
    public func callAsFunction(_ images: [CGImage]) async throws -> [ObjectDetectionOutput] {
        try await model.predict(images: images)
    }

    #if canImport(UIKit)
    /// Detect objects in a UIImage
    ///
    /// - Parameter image: UIImage to process
    /// - Returns: Object detection result
    /// - Throws: ``MLModelError`` if detection fails
    public func callAsFunction(uiImage: UIImage) async throws -> ObjectDetectionOutput {
        guard let cgImage = uiImage.cgImage else {
            throw MLModelError.invalidInput("Cannot get CGImage from UIImage")
        }
        return try await callAsFunction(cgImage)
    }
    #endif

    #if canImport(AppKit)
    /// Detect objects in an NSImage
    ///
    /// - Parameter image: NSImage to process
    /// - Returns: Object detection result
    /// - Throws: ``MLModelError`` if detection fails
    public func callAsFunction(nsImage: NSImage) async throws -> ObjectDetectionOutput {
        guard let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            throw MLModelError.invalidInput("Cannot get CGImage from NSImage")
        }
        return try await callAsFunction(cgImage)
    }
    #endif

    // MARK: - Lifecycle

    /// Unload the model and free resources
    public func unload() async {
        await model.unload()
    }
}
