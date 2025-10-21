import Foundation

/// Loads models from repositories and initializes them
///
/// The ModelLoader is responsible for:
/// - Downloading models from repositories
/// - Loading configuration files
/// - Selecting appropriate engines
/// - Initializing model instances
///
/// ## Usage
///
/// ```swift
/// let model = try await ModelLoader.load(
///     "bert-base-uncased",
///     type: TextClassificationModel.self
/// )
/// ```
public actor ModelLoader {
    // MARK: - Properties

    /// Default repository for model downloads
    public static let defaultRepository: ModelRepository = HuggingFaceRepository.shared

    /// Repository to use for downloads
    private let repository: ModelRepository

    /// Cache manager
    private let cacheManager: CacheManager?

    // MARK: - Initialization

    public init(
        repository: ModelRepository = defaultRepository,
        cacheStrategy: CacheStrategy = .lru(maxSize: 10 * 1024 * 1024 * 1024) // 10GB default
    ) {
        self.repository = repository

        // Initialize cache manager if strategy is not .none
        if case .none = cacheStrategy {
            self.cacheManager = nil
        } else {
            let cacheDir: URL
            if let hfRepo = repository as? HuggingFaceRepository {
                // Use repository's cache directory
                let homeDir = FileManager.default.homeDirectoryForCurrentUser
                cacheDir = homeDir
                    .appendingPathComponent(".mlmodel")
                    .appendingPathComponent("hub")
            } else {
                // Use default cache directory
                let homeDir = FileManager.default.homeDirectoryForCurrentUser
                cacheDir = homeDir
                    .appendingPathComponent(".mlmodel")
                    .appendingPathComponent("cache")
            }

            self.cacheManager = CacheManager(strategy: cacheStrategy, cacheDirectory: cacheDir)
        }
    }

    // MARK: - Loading Methods

    /// Loads a model from a model ID
    ///
    /// This method handles the complete model loading pipeline:
    /// 1. Downloads the model if not cached
    /// 2. Loads the configuration
    /// 3. Selects the appropriate engine
    /// 4. Returns the model path for further initialization
    ///
    /// - Parameters:
    ///   - modelID: Model identifier (e.g., "bert-base-uncased")
    ///   - revision: Git revision (branch, tag, or commit)
    ///   - progressHandler: Optional progress callback
    /// - Returns: Tuple of (model directory URL, configuration)
    /// - Throws: ``MLModelError`` if loading fails
    public func load(
        _ modelID: String,
        revision: String? = nil,
        progressHandler: (@Sendable (OperationProgress) -> Void)? = nil
    ) async throws -> (url: URL, config: any ModelConfiguration) {
        // Download or get from cache
        let modelURL = try await repository.download(
            modelID: modelID,
            revision: revision,
            progressHandler: progressHandler
        )

        // Mark as accessed in cache
        if let cacheManager = cacheManager {
            await cacheManager.markAccessed(modelID: modelID, revision: revision ?? "main")
        }

        // Load configuration
        let config = try loadConfiguration(from: modelURL)

        return (modelURL, config)
    }

    /// Loads a model from a local path
    ///
    /// - Parameter path: URL to the model directory
    /// - Returns: Model configuration
    /// - Throws: ``MLModelError`` if configuration cannot be loaded
    public func loadLocal(_ path: URL) throws -> any ModelConfiguration {
        try loadConfiguration(from: path)
    }

    // MARK: - Configuration Loading

    /// Loads model configuration from a directory
    ///
    /// - Parameter directory: Model directory URL
    /// - Returns: Model configuration
    /// - Throws: ``MLModelError`` if configuration file is missing or invalid
    private func loadConfiguration(from directory: URL) throws -> any ModelConfiguration {
        let configPath = directory.appendingPathComponent(ModelFile.config.rawValue)

        guard FileManager.default.fileExists(atPath: configPath.path) else {
            throw MLModelError.missingRequiredFile(ModelFile.config.rawValue)
        }

        do {
            return try ConfigurationLoader.load(from: configPath)
        } catch let error as ConfigurationError {
            throw MLModelError.configurationError(error.localizedDescription)
        } catch {
            throw MLModelError.configurationError("Failed to parse config.json: \(error.localizedDescription)")
        }
    }

    // MARK: - Helper Methods

    /// Checks if required files exist in model directory
    ///
    /// - Parameters:
    ///   - directory: Model directory URL
    ///   - files: Required file names
    /// - Returns: True if all files exist
    public func hasRequiredFiles(in directory: URL, files: [String]) -> Bool {
        let fileManager = FileManager.default
        return files.allSatisfy { file in
            let path = directory.appendingPathComponent(file).path
            return fileManager.fileExists(atPath: path)
        }
    }

    /// Gets model info from a directory
    ///
    /// - Parameter directory: Model directory URL
    /// - Returns: Model information
    /// - Throws: ``MLModelError`` if info cannot be retrieved
    public func getModelInfo(from directory: URL) throws -> ModelInfo {
        let fileManager = FileManager.default

        // Get list of files
        let files = try fileManager.contentsOfDirectory(atPath: directory.path)

        // Calculate size
        var totalSize: Int64 = 0
        let enumerator = fileManager.enumerator(at: directory, includingPropertiesForKeys: [.fileSizeKey])
        while let fileURL = enumerator?.nextObject() as? URL {
            if let size = try? fileURL.resourceValues(forKeys: [.fileSizeKey]).fileSize {
                totalSize += Int64(size)
            }
        }

        // Get last modified date
        let attributes = try fileManager.attributesOfItem(atPath: directory.path)
        let lastModified = attributes[.modificationDate] as? Date

        // Extract model ID from path
        let pathComponents = directory.pathComponents
        let modelID: String
        if pathComponents.count >= 3 {
            // Assuming structure: .../org/model/revision
            let org = pathComponents[pathComponents.count - 3]
            let model = pathComponents[pathComponents.count - 2]
            modelID = "\(org)/\(model)"
        } else {
            modelID = directory.lastPathComponent
        }

        let revision = directory.lastPathComponent

        return ModelInfo(
            modelID: modelID,
            revision: revision,
            files: files,
            size: totalSize,
            lastModified: lastModified
        )
    }
}

// MARK: - Convenience Methods

extension ModelLoader {
    /// Static convenience method to load a model
    ///
    /// - Parameters:
    ///   - modelID: Model identifier
    ///   - revision: Optional git revision
    ///   - repository: Optional custom repository
    /// - Returns: Tuple of (model URL, configuration)
    public static func load(
        _ modelID: String,
        revision: String? = nil,
        from repository: ModelRepository = defaultRepository
    ) async throws -> (url: URL, config: any ModelConfiguration) {
        let loader = ModelLoader(repository: repository)
        return try await loader.load(modelID, revision: revision)
    }
}
