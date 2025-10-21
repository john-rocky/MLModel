// MLModelModels - Model implementations for various ML tasks

import Foundation
import MLModelCore
import MLModelEngines
import MLModelUtils

// Re-export core types
@_exported import enum MLModelCore.TaskType
@_exported import protocol MLModelCore.ModelConfiguration

/// MLModelModels module version information
public enum MLModelModels {
    public static let version = "0.1.0"

    /// Supported model types
    public enum ModelType {
        case vision
        case language
        case audio
        case multimodal
    }
}
