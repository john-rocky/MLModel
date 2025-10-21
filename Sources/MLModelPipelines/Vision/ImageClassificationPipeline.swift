import Foundation
import CoreGraphics
import MLModelCore
import MLModelModels

#if canImport(UIKit)
import UIKit
#elseif canImport(AppKit)
import AppKit
#endif

/// Pipeline for image classification
///
/// Provides a simple interface for classifying images.
///
/// ## Example
///
/// ```swift
/// // Create pipeline
/// let pipeline = try await ImageClassificationPipeline(model: "apple/mobilenet-v3")
///
/// // Classify image
/// let result = try await pipeline(image: cgImage)
/// print("Label: \(result.label)")
/// print("Confidence: \(result.confidence * 100)%")
///
/// // Top 5 predictions
/// for (label, score) in result.topK(5) {
///     print("\(label): \(score * 100)%")
/// }
/// ```
public actor ImageClassificationPipeline: Pipeline {
    // MARK: - Types

    public typealias Input = CGImage
    public typealias Output = ImageClassificationOutput

    // MARK: - Properties

    public let task: TaskType = .imageClassification

    /// Underlying model
    private let model: ImageClassificationModel

    // MARK: - Initialization

    /// Create a new image classification pipeline
    ///
    /// - Parameters:
    ///   - model: Model ID (e.g., "apple/mobilenet-v3")
    ///   - revision: Git revision (optional)
    ///   - engineType: Engine type to use (default: .auto)
    /// - Throws: ``MLModelError`` if pipeline creation fails
    public init(
        model modelID: String,
        revision: String? = nil,
        engineType: EngineType = .auto
    ) async throws {
        self.model = try await ImageClassificationModel.load(
            modelID,
            revision: revision,
            engineType: engineType
        )
    }

    /// Create a pipeline with an existing model
    ///
    /// - Parameter model: Pre-loaded image classification model
    public init(model: ImageClassificationModel) {
        self.model = model
    }

    // MARK: - Inference

    /// Classify a single image
    ///
    /// - Parameter image: Input image
    /// - Returns: Classification result
    /// - Throws: ``MLModelError`` if classification fails
    public func callAsFunction(_ image: CGImage) async throws -> ImageClassificationOutput {
        try await model.predict(image: image)
    }

    /// Classify multiple images
    ///
    /// - Parameter images: Array of input images
    /// - Returns: Array of classification results
    /// - Throws: ``MLModelError`` if classification fails
    public func callAsFunction(_ images: [CGImage]) async throws -> [ImageClassificationOutput] {
        try await model.predict(images: images)
    }

    #if canImport(UIKit)
    /// Classify a UIImage
    ///
    /// - Parameter image: UIImage to classify
    /// - Returns: Classification result
    /// - Throws: ``MLModelError`` if classification fails
    public func callAsFunction(uiImage: UIImage) async throws -> ImageClassificationOutput {
        guard let cgImage = uiImage.cgImage else {
            throw MLModelError.invalidInput("Cannot get CGImage from UIImage")
        }
        return try await callAsFunction(cgImage)
    }
    #endif

    #if canImport(AppKit)
    /// Classify an NSImage
    ///
    /// - Parameter image: NSImage to classify
    /// - Returns: Classification result
    /// - Throws: ``MLModelError`` if classification fails
    public func callAsFunction(nsImage: NSImage) async throws -> ImageClassificationOutput {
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

// MARK: - Convenience Initializers

extension ImageClassificationPipeline {
    /// Create a pipeline using the default ImageNet model
    public static func imagenet(engineType: EngineType = .auto) async throws -> ImageClassificationPipeline {
        // This would use a default ImageNet model
        // For now, users need to provide their own model ID
        throw MLModelError.unsupportedModelType("Default ImageNet model not configured. Please provide a model ID.")
    }
}
