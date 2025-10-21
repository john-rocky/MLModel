import Foundation

/// Base protocol for model configurations
///
/// All model configurations must conform to this protocol. It provides
/// the basic structure for model metadata and settings.
///
/// Example:
/// ```swift
/// struct MyModelConfig: ModelConfiguration {
///     let modelType: String = "my-model"
///     let taskType: TaskType? = .textClassification
///     let numLabels: Int
///     let hiddenSize: Int
/// }
/// ```
public protocol ModelConfiguration: Codable, Sendable {
    /// The type of model (e.g., "bert", "vit", "clip")
    var modelType: String { get }

    /// The primary task this model is designed for
    var taskType: TaskType? { get }
}

// MARK: - Vision Configuration

/// Configuration for vision models
public struct VisionConfig: ModelConfiguration {
    public let modelType: String
    public let taskType: TaskType?

    /// Image size expected by the model (width and height)
    public let imageSize: Int

    /// Number of output classes (for classification tasks)
    public let numClasses: Int?

    /// Label mapping (for classification tasks)
    public let id2label: [String: String]?
    public let label2id: [String: Int]?

    /// Architecture details
    public let hiddenSize: Int?
    public let numHiddenLayers: Int?
    public let numAttentionHeads: Int?

    /// Additional vision-specific parameters
    public let patchSize: Int?
    public let numChannels: Int?

    public init(
        modelType: String,
        taskType: TaskType? = nil,
        imageSize: Int,
        numClasses: Int? = nil,
        id2label: [String: String]? = nil,
        label2id: [String: Int]? = nil,
        hiddenSize: Int? = nil,
        numHiddenLayers: Int? = nil,
        numAttentionHeads: Int? = nil,
        patchSize: Int? = nil,
        numChannels: Int? = 3
    ) {
        self.modelType = modelType
        self.taskType = taskType
        self.imageSize = imageSize
        self.numClasses = numClasses
        self.id2label = id2label
        self.label2id = label2id
        self.hiddenSize = hiddenSize
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.patchSize = patchSize
        self.numChannels = numChannels
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case taskType = "task"
        case imageSize = "image_size"
        case numClasses = "num_classes"
        case id2label = "id2label"
        case label2id = "label2id"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case patchSize = "patch_size"
        case numChannels = "num_channels"
    }
}

// MARK: - Language Configuration

/// Configuration for language models
public struct LanguageConfig: ModelConfiguration {
    public let modelType: String
    public let taskType: TaskType?

    /// Vocabulary size
    public let vocabSize: Int

    /// Hidden layer size
    public let hiddenSize: Int

    /// Number of hidden layers
    public let numHiddenLayers: Int

    /// Number of attention heads
    public let numAttentionHeads: Int

    /// Maximum sequence length
    public let maxPositionEmbeddings: Int

    /// Label mapping (for classification tasks)
    public let id2label: [String: String]?
    public let label2id: [String: Int]?
    public let numLabels: Int?

    /// Architecture-specific parameters
    public let intermediateSize: Int?
    public let hiddenDropoutProb: Float?
    public let attentionDropoutProb: Float?

    public init(
        modelType: String,
        taskType: TaskType? = nil,
        vocabSize: Int,
        hiddenSize: Int,
        numHiddenLayers: Int,
        numAttentionHeads: Int,
        maxPositionEmbeddings: Int,
        id2label: [String: String]? = nil,
        label2id: [String: Int]? = nil,
        numLabels: Int? = nil,
        intermediateSize: Int? = nil,
        hiddenDropoutProb: Float? = nil,
        attentionDropoutProb: Float? = nil
    ) {
        self.modelType = modelType
        self.taskType = taskType
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.id2label = id2label
        self.label2id = label2id
        self.numLabels = numLabels
        self.intermediateSize = intermediateSize
        self.hiddenDropoutProb = hiddenDropoutProb
        self.attentionDropoutProb = attentionDropoutProb
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case taskType = "task"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case maxPositionEmbeddings = "max_position_embeddings"
        case id2label = "id2label"
        case label2id = "label2id"
        case numLabels = "num_labels"
        case intermediateSize = "intermediate_size"
        case hiddenDropoutProb = "hidden_dropout_prob"
        case attentionDropoutProb = "attention_probs_dropout_prob"
    }
}

// MARK: - Audio Configuration

/// Configuration for audio models
public struct AudioConfig: ModelConfiguration {
    public let modelType: String
    public let taskType: TaskType?

    /// Sample rate
    public let sampleRate: Int

    /// Number of mel bins (for spectrogram-based models)
    public let numMelBins: Int?

    /// Architecture parameters
    public let hiddenSize: Int?
    public let numHiddenLayers: Int?

    /// Vocabulary size (for ASR models)
    public let vocabSize: Int?

    public init(
        modelType: String,
        taskType: TaskType? = nil,
        sampleRate: Int,
        numMelBins: Int? = nil,
        hiddenSize: Int? = nil,
        numHiddenLayers: Int? = nil,
        vocabSize: Int? = nil
    ) {
        self.modelType = modelType
        self.taskType = taskType
        self.sampleRate = sampleRate
        self.numMelBins = numMelBins
        self.hiddenSize = hiddenSize
        self.numHiddenLayers = numHiddenLayers
        self.vocabSize = vocabSize
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case taskType = "task"
        case sampleRate = "sample_rate"
        case numMelBins = "num_mel_bins"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case vocabSize = "vocab_size"
    }
}

// MARK: - Multimodal Configuration

/// Configuration for multimodal models (e.g., CLIP, BLIP)
public struct MultimodalConfig: ModelConfiguration {
    public let modelType: String
    public let taskType: TaskType?

    /// Vision encoder configuration
    public let visionConfig: VisionConfig?

    /// Text encoder configuration
    public let textConfig: LanguageConfig?

    /// Projection dimension (for vision-language models)
    public let projectionDim: Int?

    public init(
        modelType: String,
        taskType: TaskType? = nil,
        visionConfig: VisionConfig? = nil,
        textConfig: LanguageConfig? = nil,
        projectionDim: Int? = nil
    ) {
        self.modelType = modelType
        self.taskType = taskType
        self.visionConfig = visionConfig
        self.textConfig = textConfig
        self.projectionDim = projectionDim
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case taskType = "task"
        case visionConfig = "vision_config"
        case textConfig = "text_config"
        case projectionDim = "projection_dim"
    }
}

// MARK: - Configuration Loader

/// Loads model configuration from JSON files
public struct ConfigurationLoader {
    /// Load configuration from a config.json file
    ///
    /// - Parameter url: URL to the config.json file
    /// - Returns: A model configuration instance
    /// - Throws: DecodingError if the JSON cannot be parsed
    public static func load(from url: URL) throws -> any ModelConfiguration {
        let data = try Data(contentsOf: url)
        let decoder = JSONDecoder()

        // Try to decode as a generic dictionary first to determine the type
        let json = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        let modelType = json?["model_type"] as? String ?? ""

        // Determine configuration type based on model_type or architectures
        // This is a simplified version - in production, you'd need more robust type detection
        if modelType.contains("bert") || modelType.contains("gpt") || modelType.contains("llama") {
            return try decoder.decode(LanguageConfig.self, from: data)
        } else if modelType.contains("vit") || modelType.contains("resnet") || modelType.contains("mobilenet") {
            return try decoder.decode(VisionConfig.self, from: data)
        } else if modelType.contains("clip") || modelType.contains("blip") {
            return try decoder.decode(MultimodalConfig.self, from: data)
        } else if modelType.contains("whisper") || modelType.contains("wav2vec") {
            return try decoder.decode(AudioConfig.self, from: data)
        }

        // Default to trying each type
        if let config = try? decoder.decode(LanguageConfig.self, from: data) {
            return config
        } else if let config = try? decoder.decode(VisionConfig.self, from: data) {
            return config
        } else if let config = try? decoder.decode(MultimodalConfig.self, from: data) {
            return config
        } else if let config = try? decoder.decode(AudioConfig.self, from: data) {
            return config
        }

        throw ConfigurationError.unsupportedModelType(modelType)
    }
}

// MARK: - Errors

public enum ConfigurationError: Error, LocalizedError {
    case unsupportedModelType(String)
    case missingRequiredField(String)
    case invalidConfiguration(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedModelType(let type):
            return "Unsupported model type: \(type)"
        case .missingRequiredField(let field):
            return "Missing required field: \(field)"
        case .invalidConfiguration(let message):
            return "Invalid configuration: \(message)"
        }
    }
}
