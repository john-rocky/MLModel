import Foundation

/// Strategy for managing cache eviction
public enum CacheStrategy: Sendable {
    /// No automatic eviction
    case none

    /// Least Recently Used - evict least recently accessed items
    case lru(maxSize: Int64)

    /// Time To Live - evict items after a duration
    case ttl(duration: TimeInterval)

    /// Combined LRU and TTL
    case combined(maxSize: Int64, duration: TimeInterval)
}

/// Entry in the cache with metadata
struct CacheEntry: Codable {
    /// Model identifier
    let modelID: String

    /// Git revision
    let revision: String

    /// When the entry was created
    let createdAt: Date

    /// When the entry was last accessed
    var lastAccessedAt: Date

    /// Size in bytes
    let size: Int64

    /// Number of times accessed
    var accessCount: Int

    mutating func markAccessed() {
        lastAccessedAt = Date()
        accessCount += 1
    }
}

/// Manages cache metadata and eviction
actor CacheManager {
    // MARK: - Properties

    /// Cache strategy
    private let strategy: CacheStrategy

    /// Cache entries
    private var entries: [String: CacheEntry] = [:]

    /// File manager
    private let fileManager = FileManager.default

    /// Cache directory
    private let cacheDirectory: URL

    /// Metadata file path
    private var metadataPath: URL {
        cacheDirectory.appendingPathComponent(".cache_metadata.json")
    }

    // MARK: - Initialization

    init(strategy: CacheStrategy, cacheDirectory: URL) {
        self.strategy = strategy
        self.cacheDirectory = cacheDirectory

        // Load existing metadata
        Task {
            await loadMetadata()
        }
    }

    // MARK: - Cache Management

    /// Records a new cache entry
    func recordEntry(modelID: String, revision: String, size: Int64) async {
        let key = cacheKey(modelID: modelID, revision: revision)
        let entry = CacheEntry(
            modelID: modelID,
            revision: revision,
            createdAt: Date(),
            lastAccessedAt: Date(),
            size: size,
            accessCount: 1
        )
        entries[key] = entry

        await saveMetadata()
        await evictIfNeeded()
    }

    /// Marks an entry as accessed
    func markAccessed(modelID: String, revision: String) async {
        let key = cacheKey(modelID: modelID, revision: revision)
        entries[key]?.markAccessed()
        await saveMetadata()
    }

    /// Removes an entry from cache
    func removeEntry(modelID: String, revision: String) async {
        let key = cacheKey(modelID: modelID, revision: revision)
        entries.removeValue(forKey: key)
        await saveMetadata()
    }

    /// Gets total cache size
    func totalSize() -> Int64 {
        entries.values.reduce(0) { $0 + $1.size }
    }

    /// Gets all cached model IDs
    func cachedModels() -> [String] {
        Array(Set(entries.values.map { $0.modelID })).sorted()
    }

    // MARK: - Private Methods

    /// Generates cache key
    private func cacheKey(modelID: String, revision: String) -> String {
        "\(modelID)@\(revision)"
    }

    /// Evicts entries based on strategy
    private func evictIfNeeded() async {
        switch strategy {
        case .none:
            break

        case .lru(let maxSize):
            await evictLRU(maxSize: maxSize)

        case .ttl(let duration):
            await evictExpired(duration: duration)

        case .combined(let maxSize, let duration):
            await evictExpired(duration: duration)
            await evictLRU(maxSize: maxSize)
        }
    }

    /// Evicts least recently used entries
    private func evictLRU(maxSize: Int64) async {
        var currentSize = totalSize()

        guard currentSize > maxSize else { return }

        // Sort by last accessed (oldest first)
        let sortedEntries = entries.values.sorted { $0.lastAccessedAt < $1.lastAccessedAt }

        for entry in sortedEntries {
            guard currentSize > maxSize else { break }

            // Remove entry
            await removeModelFiles(modelID: entry.modelID, revision: entry.revision)
            let key = cacheKey(modelID: entry.modelID, revision: entry.revision)
            entries.removeValue(forKey: key)

            currentSize -= entry.size
        }

        await saveMetadata()
    }

    /// Evicts expired entries
    private func evictExpired(duration: TimeInterval) async {
        let now = Date()
        let expiredKeys = entries.filter { _, entry in
            now.timeIntervalSince(entry.lastAccessedAt) > duration
        }.map { $0.key }

        for key in expiredKeys {
            if let entry = entries[key] {
                await removeModelFiles(modelID: entry.modelID, revision: entry.revision)
                entries.removeValue(forKey: key)
            }
        }

        if !expiredKeys.isEmpty {
            await saveMetadata()
        }
    }

    /// Removes model files from disk
    private func removeModelFiles(modelID: String, revision: String) async {
        let components = modelID.split(separator: "/")
        guard components.count == 2 else { return }

        let modelDir = cacheDirectory
            .appendingPathComponent(String(components[0]))
            .appendingPathComponent(String(components[1]))
            .appendingPathComponent(revision)

        try? fileManager.removeItem(at: modelDir)
    }

    /// Loads metadata from disk
    private func loadMetadata() async {
        guard fileManager.fileExists(atPath: metadataPath.path) else {
            return
        }

        do {
            let data = try Data(contentsOf: metadataPath)
            let decoder = JSONDecoder()
            decoder.dateDecodingStrategy = .iso8601
            let loadedEntries = try decoder.decode([String: CacheEntry].self, from: data)
            entries = loadedEntries
        } catch {
            // Failed to load metadata, start fresh
            entries = [:]
        }
    }

    /// Saves metadata to disk
    private func saveMetadata() async {
        do {
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .iso8601
            encoder.outputFormatting = .prettyPrinted
            let data = try encoder.encode(entries)
            try data.write(to: metadataPath, options: .atomic)
        } catch {
            // Failed to save metadata - not critical
        }
    }
}
