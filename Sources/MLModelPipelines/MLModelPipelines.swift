// MLModelPipelines - High-level pipeline API for easy ML inference

import Foundation
import MLModelCore
import MLModelModels

// Re-export core types
@_exported import enum MLModelCore.TaskType
@_exported import enum MLModelEngines.EngineType

/// MLModelPipelines module version information
public enum MLModelPipelines {
    public static let version = "0.1.0"

    /// Available pipeline types
    public enum PipelineType {
        case imageClassification
        case textClassification
        case textGeneration
        case objectDetection
    }
}
