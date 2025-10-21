import Foundation
import CoreML

/// Data transformation utilities for ML pipelines
///
/// Provides utilities for transforming and batching data for model input.
public enum DataTransforms {
    // MARK: - Batching

    /// Batch multiple tensors into a single tensor
    ///
    /// - Parameter tensors: Array of tensors with same shape
    /// - Returns: Batched tensor with shape [batch_size, ...original_shape]
    /// - Throws: Error if shapes don't match
    public static func batch(_ tensors: [MLMultiArray]) throws -> MLMultiArray {
        guard !tensors.isEmpty else {
            throw DataTransformError.emptyInput("Cannot batch empty array")
        }

        let firstShape = tensors[0].shape
        let dataType = tensors[0].dataType

        // Verify all tensors have the same shape
        for (index, tensor) in tensors.enumerated() {
            guard tensor.shape == firstShape else {
                throw DataTransformError.shapeMismatch("Tensor at index \(index) has different shape")
            }
        }

        // Create batched tensor
        let batchSize = tensors.count
        let batchShape = [batchSize as NSNumber] + firstShape
        let batched = try MLMultiArray(shape: batchShape, dataType: dataType)

        let elementCount = firstShape.map { $0.intValue }.reduce(1, *)
        let elementSize = MemoryLayout<Float>.stride // Assuming float32

        // Copy each tensor into the batch
        for (batchIndex, tensor) in tensors.enumerated() {
            let sourcePtr = tensor.dataPointer
            let destPtr = batched.dataPointer.advanced(by: batchIndex * elementCount * elementSize)
            memcpy(destPtr, sourcePtr, elementCount * elementSize)
        }

        return batched
    }

    /// Unbatch a batched tensor into individual tensors
    ///
    /// - Parameter batched: Batched tensor
    /// - Returns: Array of individual tensors
    /// - Throws: Error if unbatching fails
    public static func unbatch(_ batched: MLMultiArray) throws -> [MLMultiArray] {
        guard batched.shape.count > 1 else {
            throw DataTransformError.invalidShape("Cannot unbatch tensor with single dimension")
        }

        let batchSize = batched.shape[0].intValue
        let elementShape = Array(batched.shape.dropFirst())
        let dataType = batched.dataType

        var result: [MLMultiArray] = []
        let elementCount = elementShape.map { $0.intValue }.reduce(1, *)
        let elementSize = MemoryLayout<Float>.stride

        for batchIndex in 0..<batchSize {
            let tensor = try MLMultiArray(shape: elementShape, dataType: dataType)
            let sourcePtr = batched.dataPointer.advanced(by: batchIndex * elementCount * elementSize)
            let destPtr = tensor.dataPointer
            memcpy(destPtr, sourcePtr, elementCount * elementSize)
            result.append(tensor)
        }

        return result
    }

    // MARK: - Reshaping

    /// Reshape tensor to new shape
    ///
    /// - Parameters:
    ///   - tensor: Input tensor
    ///   - newShape: New shape (must have same total elements)
    /// - Returns: Reshaped tensor
    /// - Throws: Error if shapes are incompatible
    public static func reshape(_ tensor: MLMultiArray, to newShape: [Int]) throws -> MLMultiArray {
        let oldCount = tensor.shape.map { $0.intValue }.reduce(1, *)
        let newCount = newShape.reduce(1, *)

        guard oldCount == newCount else {
            throw DataTransformError.invalidShape("Cannot reshape: element count mismatch")
        }

        let reshaped = try MLMultiArray(shape: newShape as [NSNumber], dataType: tensor.dataType)
        let byteCount = oldCount * MemoryLayout<Float>.stride
        memcpy(reshaped.dataPointer, tensor.dataPointer, byteCount)

        return reshaped
    }

    /// Flatten tensor to 1D
    public static func flatten(_ tensor: MLMultiArray) throws -> MLMultiArray {
        let count = tensor.shape.map { $0.intValue }.reduce(1, *)
        return try reshape(tensor, to: [count])
    }

    /// Squeeze dimensions of size 1
    public static func squeeze(_ tensor: MLMultiArray) throws -> MLMultiArray {
        let newShape = tensor.shape.compactMap { $0.intValue > 1 ? $0.intValue : nil }
        guard !newShape.isEmpty else {
            return tensor // If all dimensions are 1, return as-is
        }
        return try reshape(tensor, to: newShape)
    }

    /// Add dimension of size 1 at specified axis
    public static func unsqueeze(_ tensor: MLMultiArray, axis: Int) throws -> MLMultiArray {
        var shape = tensor.shape.map { $0.intValue }
        guard axis >= 0 && axis <= shape.count else {
            throw DataTransformError.invalidAxis("Axis \(axis) out of bounds")
        }
        shape.insert(1, at: axis)
        return try reshape(tensor, to: shape)
    }

    // MARK: - Transposition

    /// Transpose 2D tensor (swap dimensions)
    public static func transpose2D(_ tensor: MLMultiArray) throws -> MLMultiArray {
        guard tensor.shape.count == 2 else {
            throw DataTransformError.invalidShape("Transpose2D requires 2D tensor")
        }

        let rows = tensor.shape[0].intValue
        let cols = tensor.shape[1].intValue

        let transposed = try MLMultiArray(shape: [cols, rows] as [NSNumber], dataType: tensor.dataType)

        switch tensor.dataType {
        case .float32, .float16:
            let srcPtr = tensor.dataPointer.assumingMemoryBound(to: Float.self)
            let dstPtr = transposed.dataPointer.assumingMemoryBound(to: Float.self)

            for i in 0..<rows {
                for j in 0..<cols {
                    dstPtr[j * rows + i] = srcPtr[i * cols + j]
                }
            }
        case .double:
            let srcPtr = tensor.dataPointer.assumingMemoryBound(to: Double.self)
            let dstPtr = transposed.dataPointer.assumingMemoryBound(to: Double.self)

            for i in 0..<rows {
                for j in 0..<cols {
                    dstPtr[j * rows + i] = srcPtr[i * cols + j]
                }
            }
        default:
            throw DataTransformError.unsupportedDataType("Transpose not supported for this data type")
        }

        return transposed
    }

    // MARK: - Concatenation

    /// Concatenate tensors along specified axis
    public static func concatenate(_ tensors: [MLMultiArray], axis: Int) throws -> MLMultiArray {
        guard !tensors.isEmpty else {
            throw DataTransformError.emptyInput("Cannot concatenate empty array")
        }

        let firstShape = tensors[0].shape.map { $0.intValue }
        let dataType = tensors[0].dataType

        guard axis >= 0 && axis < firstShape.count else {
            throw DataTransformError.invalidAxis("Axis \(axis) out of bounds")
        }

        // Verify shapes match except at concatenation axis
        for tensor in tensors.dropFirst() {
            let shape = tensor.shape.map { $0.intValue }
            for (dim, size) in shape.enumerated() {
                if dim != axis && size != firstShape[dim] {
                    throw DataTransformError.shapeMismatch("Shapes don't match at dimension \(dim)")
                }
            }
        }

        // Calculate new shape
        var newShape = firstShape
        newShape[axis] = tensors.map { $0.shape[axis].intValue }.reduce(0, +)

        let result = try MLMultiArray(shape: newShape as [NSNumber], dataType: dataType)

        // This is a simplified implementation for axis=0
        // A full implementation would handle arbitrary axes
        if axis == 0 {
            let elementCount = firstShape.dropFirst().reduce(1, *)
            let elementSize = MemoryLayout<Float>.stride
            var offset = 0

            for tensor in tensors {
                let tensorElements = tensor.shape[0].intValue * elementCount
                let byteCount = tensorElements * elementSize
                memcpy(result.dataPointer.advanced(by: offset), tensor.dataPointer, byteCount)
                offset += byteCount
            }
        } else {
            throw DataTransformError.unsupportedOperation("Concatenation only supported for axis=0 currently")
        }

        return result
    }

    // MARK: - Splitting

    /// Split tensor into chunks along specified axis
    public static func split(_ tensor: MLMultiArray, chunks: Int, axis: Int) throws -> [MLMultiArray] {
        let shape = tensor.shape.map { $0.intValue }

        guard axis >= 0 && axis < shape.count else {
            throw DataTransformError.invalidAxis("Axis \(axis) out of bounds")
        }

        guard shape[axis] % chunks == 0 else {
            throw DataTransformError.unsupportedOperation("Cannot split dimension \(shape[axis]) into \(chunks) equal chunks")
        }

        let chunkSize = shape[axis] / chunks
        var result: [MLMultiArray] = []

        // Simplified implementation for axis=0
        if axis == 0 {
            var newShape = shape
            newShape[0] = chunkSize

            let elementCount = newShape.reduce(1, *)
            let elementSize = MemoryLayout<Float>.stride

            for chunkIndex in 0..<chunks {
                let chunk = try MLMultiArray(shape: newShape as [NSNumber], dataType: tensor.dataType)
                let offset = chunkIndex * elementCount * elementSize
                memcpy(chunk.dataPointer, tensor.dataPointer.advanced(by: offset), elementCount * elementSize)
                result.append(chunk)
            }
        } else {
            throw DataTransformError.unsupportedOperation("Split only supported for axis=0 currently")
        }

        return result
    }

    // MARK: - Conversion

    /// Convert MLMultiArray to Swift array
    public static func toArray(_ tensor: MLMultiArray) -> [Float] {
        let count = tensor.count
        var result: [Float] = []
        result.reserveCapacity(count)

        switch tensor.dataType {
        case .float32, .float16:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<count {
                result.append(ptr[i])
            }
        case .double:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Double.self)
            for i in 0..<count {
                result.append(Float(ptr[i]))
            }
        case .int32:
            let ptr = tensor.dataPointer.assumingMemoryBound(to: Int32.self)
            for i in 0..<count {
                result.append(Float(ptr[i]))
            }
        @unknown default:
            break
        }

        return result
    }

    /// Convert Swift array to MLMultiArray
    public static func fromArray(_ array: [Float], shape: [Int], dataType: MLMultiArrayDataType = .float32) throws -> MLMultiArray {
        let expectedCount = shape.reduce(1, *)
        guard array.count == expectedCount else {
            throw DataTransformError.invalidShape("Array size doesn't match shape")
        }

        let tensor = try MLMultiArray(shape: shape as [NSNumber], dataType: dataType)
        let ptr = tensor.dataPointer.assumingMemoryBound(to: Float.self)

        for (index, value) in array.enumerated() {
            ptr[index] = value
        }

        return tensor
    }
}

// MARK: - Errors

public enum DataTransformError: Error, LocalizedError {
    case emptyInput(String)
    case shapeMismatch(String)
    case invalidShape(String)
    case invalidAxis(String)
    case unsupportedDataType(String)
    case unsupportedOperation(String)

    public var errorDescription: String? {
        switch self {
        case .emptyInput(let msg):
            return "Empty input: \(msg)"
        case .shapeMismatch(let msg):
            return "Shape mismatch: \(msg)"
        case .invalidShape(let msg):
            return "Invalid shape: \(msg)"
        case .invalidAxis(let msg):
            return "Invalid axis: \(msg)"
        case .unsupportedDataType(let msg):
            return "Unsupported data type: \(msg)"
        case .unsupportedOperation(let msg):
            return "Unsupported operation: \(msg)"
        }
    }
}
