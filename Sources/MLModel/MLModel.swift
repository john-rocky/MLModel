/// MLModel - Swift ML Framework
///
/// A Swift framework for machine learning that provides a simple,
/// HuggingFace-like API for running ML models on Apple platforms.
///
/// Inspired by HuggingFace's transformers and diffusers libraries.
///
/// ## Overview
///
/// MLModel provides a high-level API for working with machine learning models
/// on Apple platforms, with automatic model downloading, caching, and
/// inference powered by CoreML and MLX.
///
/// ## Quick Start
///
/// ```swift
/// import MLModel
///
/// // Text classification in 3 lines
/// let classifier = try await Pipeline.textClassification(
///     model: "distilbert-base-uncased-finetuned-sst-2-english"
/// )
/// let result = try await classifier("I love this!")
/// print(result.label) // "POSITIVE"
/// ```
///
/// ## Supported Tasks
///
/// - **NLP**: Text classification, generation, QA, summarization, translation
/// - **Vision**: Image classification, object detection, segmentation, OCR
/// - **Audio**: Speech recognition, TTS, audio classification
/// - **Multimodal**: Image captioning, VQA, CLIP
/// - **Diffusion**: Stable Diffusion, ControlNet, Inpainting
///
/// ## Architecture
///
/// ```
/// Pipeline Layer  ←  User-facing API
///     ↓
/// Model Layer     ←  Task-specific models
///     ↓
/// Engine Layer    ←  CoreML, MLX inference
///     ↓
/// Foundation      ←  Download, cache, config
/// ```
///
/// ## Topics
///
/// ### Pipelines
/// - ``Pipeline``
///
/// ### Configuration
/// - ``ModelConfiguration``
/// - ``TaskType``
///
/// ### Engines
/// - ``MLEngine``
/// - ``EngineType``

@_exported import MLModelCore
@_exported import MLModelEngines
@_exported import MLModelUtils
@_exported import MLModelModels
@_exported import MLModelPipelines

/// Version information for the MLModel framework
public enum MLModelVersion {
    /// Current version of MLModel
    public static let current = "0.1.0"

    /// Minimum supported Swift version
    public static let swiftVersion = "5.9"

    /// Minimum supported platform versions
    public static let platforms = [
        "macOS": "13.0",
        "iOS": "16.0",
        "tvOS": "16.0",
        "watchOS": "9.0"
    ]
}
