import Foundation
import CoreML
import Accelerate

/// Tensor operations for ML preprocessing and postprocessing
///
/// Provides common operations on MLMultiArray tensors:
/// - Arithmetic operations
/// - Reduction operations
/// - Reshaping
/// - Normalization
public enum TensorOperations {
    // MARK: - Creation

    /// Create a tensor filled with zeros
    public static func zeros(shape: [Int], dataType: MLMultiArrayDataType = .float32) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape as [NSNumber], dataType: dataType)
        let count = shape.reduce(1, *)

        switch dataType {
        case .float32, .float16:
            let ptr = array.dataPointer.assumingMemoryBound(to: Float.self)
            vDSP_vclr(ptr, 1, vDSP_Length(count))
        case .double:
            let ptr = array.dataPointer.assumingMemoryBound(to: Double.self)
            vDSP_vclrD(ptr, 1, vDSP_Length(count))
        case .int32:
            let ptr = array.dataPointer.assumingMemoryBound(to: Int32.self)
            memset(ptr, 0, count * MemoryLayout<Int32>.stride)
        @unknown default:
            break
        }

        return array
    }

    /// Create a tensor filled with ones
    public static func ones(shape: [Int], dataType: MLMultiArrayDataType = .float32) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape as [NSNumber], dataType: dataType)
        let count = shape.reduce(1, *)

        switch dataType {
        case .float32, .float16:
            let ptr = array.dataPointer.assumingMemoryBound(to: Float.self)
            var one: Float = 1.0
            vDSP_vfill(&one, ptr, 1, vDSP_Length(count))
        case .double:
            let ptr = array.dataPointer.assumingMemoryBound(to: Double.self)
            var one: Double = 1.0
            vDSP_vfillD(&one, ptr, 1, vDSP_Length(count))
        case .int32:
            let ptr = array.dataPointer.assumingMemoryBound(to: Int32.self)
            for i in 0..<count {
                ptr[i] = 1
            }
        @unknown default:
            break
        }

        return array
    }

    /// Create a tensor filled with a constant value
    public static func fill(shape: [Int], value: Float, dataType: MLMultiArrayDataType = .float32) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape as [NSNumber], dataType: dataType)
        let count = shape.reduce(1, *)

        switch dataType {
        case .float32, .float16:
            let ptr = array.dataPointer.assumingMemoryBound(to: Float.self)
            var v = value
            vDSP_vfill(&v, ptr, 1, vDSP_Length(count))
        case .double:
            let ptr = array.dataPointer.assumingMemoryBound(to: Double.self)
            var v = Double(value)
            vDSP_vfillD(&v, ptr, 1, vDSP_Length(count))
        case .int32:
            let ptr = array.dataPointer.assumingMemoryBound(to: Int32.self)
            let intValue = Int32(value)
            for i in 0..<count {
                ptr[i] = intValue
            }
        @unknown default:
            break
        }

        return array
    }

    // MARK: - Arithmetic Operations

    /// Add two tensors element-wise
    public static func add(_ a: MLMultiArray, _ b: MLMultiArray) throws -> MLMultiArray {
        guard a.shape == b.shape else {
            throw TensorError.shapeMismatch("Cannot add tensors with different shapes")
        }

        let result = try MLMultiArray(shape: a.shape, dataType: a.dataType)
        let count = a.count

        switch a.dataType {
        case .float32, .float16:
            let ptrA = a.dataPointer.assumingMemoryBound(to: Float.self)
            let ptrB = b.dataPointer.assumingMemoryBound(to: Float.self)
            let ptrResult = result.dataPointer.assumingMemoryBound(to: Float.self)
            vDSP_vadd(ptrA, 1, ptrB, 1, ptrResult, 1, vDSP_Length(count))
        case .double:
            let ptrA = a.dataPointer.assumingMemoryBound(to: Double.self)
            let ptrB = b.dataPointer.assumingMemoryBound(to: Double.self)
            let ptrResult = result.dataPointer.assumingMemoryBound(to: Double.self)
            vDSP_vaddD(ptrA, 1, ptrB, 1, ptrResult, 1, vDSP_Length(count))
        default:
            throw TensorError.unsupportedDataType("Add operation not supported for this data type")
        }

        return result
    }

    /// Multiply two tensors element-wise
    public static func multiply(_ a: MLMultiArray, _ b: MLMultiArray) throws -> MLMultiArray {
        guard a.shape == b.shape else {
            throw TensorError.shapeMismatch("Cannot multiply tensors with different shapes")
        }

        let result = try MLMultiArray(shape: a.shape, dataType: a.dataType)
        let count = a.count

        switch a.dataType {
        case .float32, .float16:
            let ptrA = a.dataPointer.assumingMemoryBound(to: Float.self)
            let ptrB = b.dataPointer.assumingMemoryBound(to: Float.self)
            let ptrResult = result.dataPointer.assumingMemoryBound(to: Float.self)
            vDSP_vmul(ptrA, 1, ptrB, 1, ptrResult, 1, vDSP_Length(count))
        case .double:
            let ptrA = a.dataPointer.assumingMemoryBound(to: Double.self)
            let ptrB = b.dataPointer.assumingMemoryBound(to: Double.self)
            let ptrResult = result.dataPointer.assumingMemoryBound(to: Double.self)
            vDSP_vmulD(ptrA, 1, ptrB, 1, ptrResult, 1, vDSP_Length(count))
        default:
            throw TensorError.unsupportedDataType("Multiply operation not supported for this data type")
        }

        return result
    }

    /// Multiply tensor by scalar
    public static func multiplyScalar(_ tensor: MLMultiArray, _ scalar: Float) throws -> MLMultiArray {
        let result = try MLMultiArray(shape: tensor.shape, dataType: tensor.dataType)
        let count = tensor.count

        switch tensor.dataType {
        case .float32, .float16:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Float.self)
            let ptrResult = result.dataPointer.assumingMemoryBound(to: Float.self)
            var s = scalar
            vDSP_vsmul(ptr, 1, &s, ptrResult, 1, vDSP_Length(count))
        case .double:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Double.self)
            let ptrResult = result.dataPointer.assumingMemoryBound(to: Double.self)
            var s = Double(scalar)
            vDSP_vsmulD(ptr, 1, &s, ptrResult, 1, vDSP_Length(count))
        default:
            throw TensorError.unsupportedDataType("Multiply scalar operation not supported for this data type")
        }

        return result
    }

    // MARK: - Reduction Operations

    /// Sum all elements in tensor
    public static func sum(_ tensor: MLMultiArray) -> Float {
        let count = tensor.count
        var result: Float = 0

        switch tensor.dataType {
        case .float32, .float16:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Float.self)
            vDSP_sve(ptr, 1, &result, vDSP_Length(count))
        case .double:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Double.self)
            var doubleResult: Double = 0
            vDSP_sveD(ptr, 1, &doubleResult, vDSP_Length(count))
            result = Float(doubleResult)
        case .int32:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Int32.self)
            result = Float((0..<count).reduce(0) { $0 + Int(ptr[$1]) })
        @unknown default:
            break
        }

        return result
    }

    /// Compute mean of all elements
    public static func mean(_ tensor: MLMultiArray) -> Float {
        let s = sum(tensor)
        return s / Float(tensor.count)
    }

    /// Find maximum value in tensor
    public static func max(_ tensor: MLMultiArray) -> Float {
        let count = tensor.count
        var result: Float = 0

        switch tensor.dataType {
        case .float32, .float16:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Float.self)
            vDSP_maxv(ptr, 1, &result, vDSP_Length(count))
        case .double:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Double.self)
            var doubleResult: Double = 0
            vDSP_maxvD(ptr, 1, &doubleResult, vDSP_Length(count))
            result = Float(doubleResult)
        default:
            break
        }

        return result
    }

    /// Find minimum value in tensor
    public static func min(_ tensor: MLMultiArray) -> Float {
        let count = tensor.count
        var result: Float = 0

        switch tensor.dataType {
        case .float32, .float16:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Float.self)
            vDSP_minv(ptr, 1, &result, vDSP_Length(count))
        case .double:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Double.self)
            var doubleResult: Double = 0
            vDSP_minvD(ptr, 1, &doubleResult, vDSP_Length(count))
            result = Float(doubleResult)
        default:
            break
        }

        return result
    }

    // MARK: - Normalization

    /// Normalize tensor to mean=0, std=1
    public static func normalize(_ tensor: MLMultiArray) throws -> MLMultiArray {
        let m = mean(tensor)
        let count = tensor.count

        // Calculate standard deviation manually
        let ptr = tensor.dataPointer.assumingMemoryBound(to: Float.self)
        var sumSquaredDiff: Float = 0
        for i in 0..<count {
            let diff = ptr[i] - m
            sumSquaredDiff += diff * diff
        }
        let variance = sumSquaredDiff / Float(count)
        let std = sqrt(variance)

        // Normalize: (x - mean) / std
        let result = try MLMultiArray(shape: tensor.shape, dataType: tensor.dataType)
        let ptrResult = result.dataPointer.assumingMemoryBound(to: Float.self)

        var negMean = -m
        vDSP_vsadd(ptr, 1, &negMean, ptrResult, 1, vDSP_Length(count))

        var invStd = 1.0 / std
        vDSP_vsmul(ptrResult, 1, &invStd, ptrResult, 1, vDSP_Length(count))

        return result
    }

    /// Apply softmax to tensor (assumes last dimension is the class dimension)
    public static func softmax(_ tensor: MLMultiArray) throws -> MLMultiArray {
        let result = try MLMultiArray(shape: tensor.shape, dataType: tensor.dataType)
        let count = tensor.count

        let ptr = tensor.dataPointer.assumingMemoryBound(to: Float.self)
        let ptrResult = result.dataPointer.assumingMemoryBound(to: Float.self)

        // Find max for numerical stability
        var maxValue: Float = 0
        vDSP_maxv(ptr, 1, &maxValue, vDSP_Length(count))

        // Subtract max and exp
        var negMax = -maxValue
        vDSP_vsadd(ptr, 1, &negMax, ptrResult, 1, vDSP_Length(count))

        for i in 0..<count {
            ptrResult[i] = exp(ptrResult[i])
        }

        // Sum
        var sumExp: Float = 0
        vDSP_sve(ptrResult, 1, &sumExp, vDSP_Length(count))

        // Divide by sum
        var invSum = 1.0 / sumExp
        vDSP_vsmul(ptrResult, 1, &invSum, ptrResult, 1, vDSP_Length(count))

        return result
    }

    // MARK: - Argmax

    /// Find index of maximum value
    public static func argmax(_ tensor: MLMultiArray) -> Int {
        let count = tensor.count
        var maxValue: Float = -.infinity
        var maxIndex: vDSP_Length = 0

        switch tensor.dataType {
        case .float32, .float16:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Float.self)
            vDSP_maxvi(ptr, 1, &maxValue, &maxIndex, vDSP_Length(count))
        case .double:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Double.self)
            var doubleMax: Double = 0
            vDSP_maxviD(ptr, 1, &doubleMax, &maxIndex, vDSP_Length(count))
        default:
            break
        }

        return Int(maxIndex)
    }
}

// MARK: - Errors

public enum TensorError: Error, LocalizedError {
    case shapeMismatch(String)
    case unsupportedDataType(String)
    case invalidOperation(String)

    public var errorDescription: String? {
        switch self {
        case .shapeMismatch(let msg):
            return "Shape mismatch: \(msg)"
        case .unsupportedDataType(let msg):
            return "Unsupported data type: \(msg)"
        case .invalidOperation(let msg):
            return "Invalid operation: \(msg)"
        }
    }
}
