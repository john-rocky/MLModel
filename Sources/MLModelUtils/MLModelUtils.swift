// MLModelUtils - Utility functions for ML preprocessing and postprocessing

import Foundation
import CoreML

// Re-export public utilities
// Image processing utilities are available directly
// Text processing utilities are available directly
// Tensor operations are available directly

/// MLModelUtils module version information
public enum MLModelUtils {
    public static let version = "0.1.0"

    /// Supported utility types
    public enum UtilityType {
        case image
        case text
        case tensor
    }
}
