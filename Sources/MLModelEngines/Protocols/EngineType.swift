import Foundation

/// Type of ML inference engine
///
/// Different engines have different performance characteristics:
/// - CoreML: Optimized for Apple Neural Engine, best for on-device inference
/// - MLX: Optimized for Apple Silicon GPU, best for large models
/// - CPU: Fallback option, works everywhere but slower
public enum EngineType: String, Codable, Sendable {
    /// Apple CoreML framework (Neural Engine + GPU)
    case coreML = "coreml"

    /// Apple MLX framework (GPU-optimized for Apple Silicon)
    case mlx = "mlx"

    /// CPU-based inference (fallback)
    case cpu = "cpu"

    /// Automatically select the best engine for the device
    case auto = "auto"

    // MARK: - Engine Capabilities

    /// Whether this engine is available on the current platform
    public var isAvailable: Bool {
        switch self {
        case .coreML:
            #if os(macOS) || os(iOS) || os(tvOS) || os(watchOS)
            return true
            #else
            return false
            #endif

        case .mlx:
            #if os(macOS)
            // MLX is only available on macOS with Apple Silicon
            if #available(macOS 13.0, *) {
                // Check if running on Apple Silicon
                var sysinfo = utsname()
                uname(&sysinfo)
                let machine = withUnsafePointer(to: &sysinfo.machine) {
                    $0.withMemoryRebound(to: CChar.self, capacity: 1) {
                        String(validatingUTF8: $0)
                    }
                }
                return machine?.hasPrefix("arm") ?? false
            }
            return false
            #else
            return false
            #endif

        case .cpu:
            return true

        case .auto:
            return true
        }
    }

    /// Performance tier of the engine (higher is better)
    public var performanceTier: Int {
        switch self {
        case .coreML:
            return 10 // Best for most on-device tasks
        case .mlx:
            return 9  // Great for large models on Apple Silicon
        case .cpu:
            return 1  // Slowest but most compatible
        case .auto:
            return 0  // Not a real engine
        }
    }

    /// Whether this engine supports the given task type
    public func supports(task: TaskType) -> Bool {
        switch self {
        case .coreML:
            // CoreML supports most tasks
            return true

        case .mlx:
            // MLX is better for generative tasks
            return task.isGenerative

        case .cpu:
            // CPU supports everything (as fallback)
            return true

        case .auto:
            return true
        }
    }

    // MARK: - Auto Selection

    /// Selects the best available engine for the given task
    ///
    /// Selection strategy:
    /// 1. If task is generative and MLX is available → MLX
    /// 2. If CoreML is available → CoreML
    /// 3. Fallback to CPU
    ///
    /// - Parameter task: The ML task type
    /// - Returns: The best engine type for this task
    public static func selectBest(for task: TaskType) -> EngineType {
        // For generative tasks on Apple Silicon, prefer MLX
        if task.isGenerative && EngineType.mlx.isAvailable {
            return .mlx
        }

        // For most tasks, prefer CoreML
        if EngineType.coreML.isAvailable {
            return .coreML
        }

        // Fallback to CPU
        return .cpu
    }

    /// Resolves auto to a concrete engine type
    public func resolved(for task: TaskType) -> EngineType {
        if self == .auto {
            return Self.selectBest(for: task)
        }
        return self
    }
}

// MARK: - TaskType Extension

extension TaskType {
    /// Returns the recommended engine for this task type
    public var recommendedEngine: EngineType {
        EngineType.selectBest(for: self)
    }
}
