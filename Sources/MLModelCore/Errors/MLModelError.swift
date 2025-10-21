import Foundation

/// Errors that can occur in MLModel operations
public enum MLModelError: Error, LocalizedError, Sendable {
    // MARK: - Download Errors

    /// Failed to download model from remote repository
    case downloadFailed(modelID: String, reason: String)

    /// Network is unavailable
    case networkUnavailable

    /// Invalid model ID format
    case invalidModelID(String)

    /// Model file is corrupted or incomplete
    case corruptedModel(String)

    /// Hash verification failed
    case hashVerificationFailed(expected: String, actual: String)

    // MARK: - Loading Errors

    /// Model not found in cache or remote repository
    case modelNotFound(String)

    /// Model load failed
    case loadFailed(reason: String)

    /// Model is not loaded
    case modelNotLoaded

    /// Invalid model format (not CoreML, MLX, etc.)
    case invalidModelFormat(String)

    /// Unsupported model type
    case unsupportedModelType(String)

    /// Configuration file error
    case configurationError(String)

    /// Missing required file in model directory
    case missingRequiredFile(String)

    // MARK: - Inference Errors

    /// Error during model inference
    case inferenceError(String)

    /// Inference failed
    case inferenceFailed(reason: String)

    /// Invalid input provided to model
    case invalidInput(String)

    /// Engine-specific error
    case engineError(String)

    /// Model output cannot be processed
    case invalidOutput(String)

    // MARK: - Cache Errors

    /// Error accessing or managing cache
    case cacheError(String)

    /// Insufficient disk space
    case diskSpaceInsufficient(required: Int64, available: Int64)

    /// Cache directory is not accessible
    case cacheDirectoryUnavailable(String)

    // MARK: - Authorization Errors

    /// Authentication required for private model
    case authenticationRequired(String)

    /// Access denied to model
    case accessDenied(String)

    // MARK: - Resource Errors

    /// Out of memory
    case outOfMemory

    /// Timeout occurred
    case timeout(operation: String, duration: TimeInterval)

    // MARK: - LocalizedError Conformance

    public var errorDescription: String? {
        switch self {
        // Download Errors
        case .downloadFailed(let id, let reason):
            return "Failed to download model '\(id)': \(reason)"
        case .networkUnavailable:
            return "Network is unavailable. Please check your internet connection."
        case .invalidModelID(let id):
            return "Invalid model ID: '\(id)'. Expected format: 'organization/model-name'"
        case .corruptedModel(let path):
            return "Model file is corrupted: \(path)"
        case .hashVerificationFailed(let expected, let actual):
            return "Hash verification failed. Expected: \(expected), Got: \(actual)"

        // Loading Errors
        case .modelNotFound(let id):
            return "Model not found: '\(id)'. Make sure the model ID is correct and the model exists."
        case .loadFailed(let reason):
            return "Failed to load model: \(reason)"
        case .modelNotLoaded:
            return "Model is not loaded. Call load() before running inference."
        case .invalidModelFormat(let format):
            return "Invalid model format: '\(format)'. Supported formats: CoreML (.mlpackage), MLX (.safetensors)"
        case .unsupportedModelType(let type):
            return "Unsupported model type: '\(type)'"
        case .configurationError(let msg):
            return "Configuration error: \(msg)"
        case .missingRequiredFile(let file):
            return "Missing required file: \(file)"

        // Inference Errors
        case .inferenceError(let msg):
            return "Inference error: \(msg)"
        case .inferenceFailed(let reason):
            return "Inference failed: \(reason)"
        case .invalidInput(let msg):
            return "Invalid input: \(msg)"
        case .engineError(let msg):
            return "Engine error: \(msg)"
        case .invalidOutput(let msg):
            return "Invalid output: \(msg)"

        // Cache Errors
        case .cacheError(let msg):
            return "Cache error: \(msg)"
        case .diskSpaceInsufficient(let required, let available):
            let reqMB = Double(required) / 1024 / 1024
            let availMB = Double(available) / 1024 / 1024
            return "Insufficient disk space. Required: \(String(format: "%.2f", reqMB))MB, Available: \(String(format: "%.2f", availMB))MB"
        case .cacheDirectoryUnavailable(let path):
            return "Cache directory unavailable: \(path)"

        // Authorization Errors
        case .authenticationRequired(let msg):
            return "Authentication required: \(msg)"
        case .accessDenied(let msg):
            return "Access denied: \(msg)"

        // Resource Errors
        case .outOfMemory:
            return "Out of memory. Try using a smaller model or closing other applications."
        case .timeout(let operation, let duration):
            return "Operation '\(operation)' timed out after \(duration) seconds"
        }
    }

    public var failureReason: String? {
        switch self {
        case .downloadFailed(_, let reason):
            return reason
        case .networkUnavailable:
            return "No internet connection"
        case .diskSpaceInsufficient:
            return "Not enough free disk space"
        case .outOfMemory:
            return "Insufficient memory"
        default:
            return nil
        }
    }

    public var recoverySuggestion: String? {
        switch self {
        case .networkUnavailable:
            return "Check your internet connection and try again."
        case .invalidModelID:
            return "Use format: 'organization/model-name' (e.g., 'apple/mobilenet-v3')"
        case .modelNotFound:
            return "Verify the model ID at https://huggingface.co/models"
        case .diskSpaceInsufficient:
            return "Free up disk space and try again."
        case .outOfMemory:
            return "Close other applications or use a smaller model."
        case .authenticationRequired:
            return "Set HUGGINGFACE_TOKEN environment variable or use a public model."
        default:
            return nil
        }
    }
}

// MARK: - Progress Tracking

/// Progress information for long-running operations
public struct OperationProgress: Sendable {
    /// Total number of bytes to process
    public let totalBytes: Int64

    /// Number of bytes processed so far
    public let completedBytes: Int64

    /// Progress as a percentage (0.0 to 1.0)
    public var fractionCompleted: Double {
        guard totalBytes > 0 else { return 0 }
        return Double(completedBytes) / Double(totalBytes)
    }

    /// Description of current operation
    public let description: String

    public init(
        totalBytes: Int64,
        completedBytes: Int64,
        description: String = "Processing..."
    ) {
        self.totalBytes = totalBytes
        self.completedBytes = completedBytes
        self.description = description
    }
}
