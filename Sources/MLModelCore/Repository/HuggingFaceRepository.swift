import Foundation

/// Repository for downloading models from HuggingFace Hub
///
/// This repository handles downloading models from the HuggingFace Model Hub,
/// caching them locally, and managing the cache directory.
///
/// ## Cache Structure
///
/// Models are cached in `~/.mlmodel/hub/` with the following structure:
/// ```
/// ~/.mlmodel/hub/
/// ├── organization/
/// │   └── model-name/
/// │       └── revision/
/// │           ├── config.json
/// │           ├── model.mlpackage/
/// │           └── ...
/// ```
///
/// ## Usage
///
/// ```swift
/// let repo = HuggingFaceRepository.shared
/// let url = try await repo.download(modelID: "bert-base-uncased")
/// ```
public final class HuggingFaceRepository: ModelRepository, @unchecked Sendable {
    // MARK: - Singleton

    /// Shared instance of the repository
    public static let shared = HuggingFaceRepository()

    // MARK: - Properties

    /// Base URL for HuggingFace Hub
    private let baseURL = "https://huggingface.co"

    /// Cache directory path
    private let cacheDirectory: URL

    /// URL session for downloads
    private let session: URLSession

    /// File manager
    private let fileManager = FileManager.default

    /// Authentication token (optional, for private models)
    private let authToken: String?

    // MARK: - Initialization

    /// Initialize with custom cache directory
    ///
    /// - Parameters:
    ///   - cacheDirectory: Custom cache directory. If nil, uses ~/.mlmodel/hub/
    ///   - authToken: HuggingFace API token for private models
    public init(cacheDirectory: URL? = nil, authToken: String? = nil) {
        // Set cache directory
        if let customDir = cacheDirectory {
            self.cacheDirectory = customDir
        } else {
            let homeDir = fileManager.homeDirectoryForCurrentUser
            self.cacheDirectory = homeDir
                .appendingPathComponent(".mlmodel")
                .appendingPathComponent("hub")
        }

        // Configure URL session
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 300 // 5 minutes
        config.timeoutIntervalForResource = 3600 // 1 hour
        self.session = URLSession(configuration: config)

        // Get auth token from environment or parameter
        self.authToken = authToken ?? ProcessInfo.processInfo.environment["HUGGINGFACE_TOKEN"]

        // Create cache directory if needed
        try? fileManager.createDirectory(
            at: self.cacheDirectory,
            withIntermediateDirectories: true
        )
    }

    // MARK: - ModelRepository Protocol

    public func download(
        modelID: String,
        revision: String? = nil,
        progressHandler: (@Sendable (OperationProgress) -> Void)? = nil
    ) async throws -> URL {
        // Validate model ID
        guard isValidModelID(modelID) else {
            throw MLModelError.invalidModelID(modelID)
        }

        let rev = revision ?? "main"

        // Check cache first
        if let cachedURL = cached(modelID: modelID, revision: rev) {
            return cachedURL
        }

        // Create model directory
        let modelDir = modelDirectory(for: modelID, revision: rev)
        try fileManager.createDirectory(
            at: modelDir,
            withIntermediateDirectories: true
        )

        // Get list of files to download
        let files = try await fetchModelFiles(modelID: modelID, revision: rev)

        // Download each file
        var totalSize: Int64 = 0
        var downloadedSize: Int64 = 0

        // Calculate total size (rough estimate)
        totalSize = Int64(files.count * 10_000_000) // Estimate 10MB per file

        for (index, file) in files.enumerated() {
            let fileURL = try await downloadFile(
                modelID: modelID,
                revision: rev,
                filename: file,
                to: modelDir
            )

            // Update progress
            downloadedSize += (try? fileURL.resourceValues(forKeys: [.fileSizeKey]).fileSize.map(Int64.init)) ?? 0

            if let handler = progressHandler {
                let progress = OperationProgress(
                    totalBytes: totalSize,
                    completedBytes: downloadedSize,
                    description: "Downloading \(file) (\(index + 1)/\(files.count))"
                )
                handler(progress)
            }
        }

        return modelDir
    }

    public func cached(modelID: String, revision: String? = nil) -> URL? {
        let rev = revision ?? "main"
        let modelDir = modelDirectory(for: modelID, revision: rev)

        // Check if config.json exists (minimal requirement)
        let configFile = modelDir.appendingPathComponent(ModelFile.config.rawValue)
        guard fileManager.fileExists(atPath: configFile.path) else {
            return nil
        }

        return modelDir
    }

    public func clearCache(modelID: String? = nil) throws {
        if let modelID = modelID {
            // Clear specific model
            let components = modelID.split(separator: "/")
            guard components.count == 2 else {
                throw MLModelError.invalidModelID(modelID)
            }

            let orgDir = cacheDirectory
                .appendingPathComponent(String(components[0]))
                .appendingPathComponent(String(components[1]))

            if fileManager.fileExists(atPath: orgDir.path) {
                try fileManager.removeItem(at: orgDir)
            }
        } else {
            // Clear all cache
            if fileManager.fileExists(atPath: cacheDirectory.path) {
                try fileManager.removeItem(at: cacheDirectory)
                try fileManager.createDirectory(
                    at: cacheDirectory,
                    withIntermediateDirectories: true
                )
            }
        }
    }

    public func cacheSize() throws -> Int64 {
        guard fileManager.fileExists(atPath: cacheDirectory.path) else {
            return 0
        }

        var totalSize: Int64 = 0
        let enumerator = fileManager.enumerator(at: cacheDirectory, includingPropertiesForKeys: [.fileSizeKey])

        while let fileURL = enumerator?.nextObject() as? URL {
            if let size = try? fileURL.resourceValues(forKeys: [.fileSizeKey]).fileSize {
                totalSize += Int64(size)
            }
        }

        return totalSize
    }

    public func cachedModels() -> [String] {
        var models: [String] = []

        guard let orgs = try? fileManager.contentsOfDirectory(atPath: cacheDirectory.path) else {
            return []
        }

        for org in orgs where !org.hasPrefix(".") {
            let orgPath = cacheDirectory.appendingPathComponent(org)
            guard let modelNames = try? fileManager.contentsOfDirectory(atPath: orgPath.path) else {
                continue
            }

            for modelName in modelNames where !modelName.hasPrefix(".") {
                models.append("\(org)/\(modelName)")
            }
        }

        return models.sorted()
    }

    // MARK: - Private Methods

    /// Returns the directory path for a model
    private func modelDirectory(for modelID: String, revision: String) -> URL {
        let components = modelID.split(separator: "/")
        guard components.count == 2 else {
            fatalError("Invalid model ID: \(modelID)")
        }

        return cacheDirectory
            .appendingPathComponent(String(components[0]))
            .appendingPathComponent(String(components[1]))
            .appendingPathComponent(revision)
    }

    /// Validates model ID format (organization/model-name)
    private func isValidModelID(_ modelID: String) -> Bool {
        let components = modelID.split(separator: "/")
        guard components.count == 2 else { return false }
        guard !components[0].isEmpty, !components[1].isEmpty else { return false }
        return true
    }

    /// Fetches list of files in a model from HuggingFace API
    private func fetchModelFiles(modelID: String, revision: String) async throws -> [String] {
        let urlString = "\(baseURL)/api/models/\(modelID)/tree/\(revision)"
        guard let url = URL(string: urlString) else {
            throw MLModelError.invalidModelID(modelID)
        }

        var request = URLRequest(url: url)
        if let token = authToken {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }

        let (data, response) = try await session.data(for: request)

        guard let httpResponse = response as? HTTPURLResponse else {
            throw MLModelError.downloadFailed(modelID: modelID, reason: "Invalid response")
        }

        switch httpResponse.statusCode {
        case 200:
            // Parse file list from response
            // This is a simplified version - real implementation would parse JSON
            // For now, return essential files
            return [
                ModelFile.config.rawValue,
                // Add more files based on model type
            ]
        case 401:
            throw MLModelError.authenticationRequired("Model '\(modelID)' requires authentication")
        case 404:
            throw MLModelError.modelNotFound(modelID)
        default:
            throw MLModelError.downloadFailed(
                modelID: modelID,
                reason: "HTTP \(httpResponse.statusCode)"
            )
        }
    }

    /// Downloads a single file from HuggingFace
    private func downloadFile(
        modelID: String,
        revision: String,
        filename: String,
        to directory: URL
    ) async throws -> URL {
        // Construct download URL
        let urlString = "\(baseURL)/\(modelID)/resolve/\(revision)/\(filename)"
        guard let url = URL(string: urlString) else {
            throw MLModelError.downloadFailed(modelID: modelID, reason: "Invalid URL")
        }

        var request = URLRequest(url: url)
        if let token = authToken {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }

        // Download file
        let (tempURL, response) = try await session.download(for: request)

        guard let httpResponse = response as? HTTPURLResponse,
              httpResponse.statusCode == 200 else {
            throw MLModelError.downloadFailed(
                modelID: modelID,
                reason: "Failed to download \(filename)"
            )
        }

        // Move to final location
        let finalURL = directory.appendingPathComponent(filename)

        // Remove if exists
        if fileManager.fileExists(atPath: finalURL.path) {
            try fileManager.removeItem(at: finalURL)
        }

        try fileManager.moveItem(at: tempURL, to: finalURL)

        return finalURL
    }
}
