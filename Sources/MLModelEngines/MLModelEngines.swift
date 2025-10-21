// MLModelEngines - Inference engine implementations

import Foundation
import MLModelCore

// Re-export public types
@_exported import enum MLModelCore.TaskType
@_exported import protocol MLModelCore.ModelConfiguration
@_exported import struct MLModelCore.VisionConfig
@_exported import struct MLModelCore.LanguageConfig
@_exported import struct MLModelCore.AudioConfig
@_exported import struct MLModelCore.MultimodalConfig

// Version info
public enum MLModelEngines {
    public static let version = "0.1.0"
}
