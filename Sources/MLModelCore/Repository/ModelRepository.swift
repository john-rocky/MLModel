import Foundation

/// Protocol for model repositories that can download and cache models
///
/// A model repository is responsible for managing model files, including
/// downloading from remote sources and caching locally.
///
/// ## Topics
/// ### Downloading Models
/// - ``download(modelID:revision:progressHandler:)``
///
/// ### Cache Management
/// - ``cached(modelID:revision:)``
/// - ``clearCache(modelID:)``
/// - ``cacheSize()``
public protocol ModelRepository: Sendable {
    /// Downloads a model from the repository
    ///
    /// This method will first check if the model is already cached locally.
    /// If not, it will download the model from the remote repository.
    ///
    /// - Parameters:
    ///   - modelID: The model identifier (e.g., "bert-base-uncased")
    ///   - revision: Optional git revision (branch, tag, or commit hash). Defaults to "main"
    ///   - progressHandler: Optional closure called with progress updates
    /// - Returns: URL to the local model directory
    /// - Throws: ``MLModelError`` if download fails
    func download(
        modelID: String,
        revision: String?,
        progressHandler: (@Sendable (OperationProgress) -> Void)?
    ) async throws -> URL

    /// Checks if a model is cached locally
    ///
    /// - Parameters:
    ///   - modelID: The model identifier
    ///   - revision: Optional git revision
    /// - Returns: URL to the cached model directory, or nil if not cached
    func cached(modelID: String, revision: String?) -> URL?

    /// Clears the cache for a specific model or all models
    ///
    /// - Parameter modelID: The model to clear, or nil to clear all models
    /// - Throws: ``MLModelError/cacheError(_:)`` if clearing fails
    func clearCache(modelID: String?) throws

    /// Returns the total size of the cache in bytes
    ///
    /// - Returns: Total cache size in bytes
    /// - Throws: ``MLModelError/cacheError(_:)`` if size calculation fails
    func cacheSize() throws -> Int64

    /// Lists all cached models
    ///
    /// - Returns: Array of cached model IDs
    func cachedModels() -> [String]
}

// MARK: - Default Implementation

extension ModelRepository {
    /// Downloads a model without progress tracking
    public func download(
        modelID: String,
        revision: String? = nil
    ) async throws -> URL {
        try await download(modelID: modelID, revision: revision, progressHandler: nil)
    }

    /// Checks if a model is cached (default revision)
    public func cached(modelID: String) -> URL? {
        cached(modelID: modelID, revision: nil)
    }
}

// MARK: - Model File Structure

/// Standard file names in a model directory
public enum ModelFile: String {
    case config = "config.json"
    case model = "model.mlpackage"
    case safetensors = "model.safetensors"
    case tokenizer = "tokenizer.json"
    case tokenizerConfig = "tokenizer_config.json"
    case specialTokens = "special_tokens_map.json"
    case vocab = "vocab.json"
    case merges = "merges.txt"
    case preprocessor = "preprocessor_config.json"
}

/// Information about a model in a repository
public struct ModelInfo: Sendable, Codable {
    /// Model identifier
    public let modelID: String

    /// Git revision (branch, tag, or commit)
    public let revision: String

    /// List of files in the model
    public let files: [String]

    /// Model size in bytes
    public let size: Int64?

    /// When the model was last modified
    public let lastModified: Date?

    /// Additional metadata
    public let metadata: [String: String]?

    public init(
        modelID: String,
        revision: String,
        files: [String],
        size: Int64? = nil,
        lastModified: Date? = nil,
        metadata: [String: String]? = nil
    ) {
        self.modelID = modelID
        self.revision = revision
        self.files = files
        self.size = size
        self.lastModified = lastModified
        self.metadata = metadata
    }
}
