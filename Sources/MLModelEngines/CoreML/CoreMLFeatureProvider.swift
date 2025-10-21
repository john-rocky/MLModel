import Foundation
import CoreML

#if canImport(CoreML)

/// Feature provider for CoreML models
///
/// Converts Swift dictionaries to CoreML feature values
final class CoreMLFeatureProvider: MLFeatureProvider {
    // MARK: - Properties

    /// Feature values
    private let features: [String: MLFeatureValue]

    /// Feature names
    var featureNames: Set<String> {
        Set(features.keys)
    }

    // MARK: - Initialization

    init(features: [String: MLFeatureValue]) {
        self.features = features
    }

    /// Creates a feature provider from a dictionary
    ///
    /// Supported input types:
    /// - Int/Int64 → MLFeatureValue.int64
    /// - Double/Float → MLFeatureValue.double
    /// - String → MLFeatureValue.string
    /// - [Int] → MLFeatureValue.sequence (of int64)
    /// - [Double] → MLFeatureValue.sequence (of double)
    /// - MLMultiArray → MLFeatureValue.multiArray
    /// - CGImage → MLFeatureValue.image
    /// - CVPixelBuffer → MLFeatureValue.image
    ///
    /// - Parameter dictionary: Input dictionary
    /// - Returns: Feature provider
    /// - Throws: Error if conversion fails
    static func from(_ dictionary: [String: Any]) throws -> CoreMLFeatureProvider {
        var features: [String: MLFeatureValue] = [:]

        for (key, value) in dictionary {
            let featureValue = try convertToFeatureValue(value)
            features[key] = featureValue
        }

        return CoreMLFeatureProvider(features: features)
    }

    // MARK: - MLFeatureProvider

    func featureValue(for featureName: String) -> MLFeatureValue? {
        features[featureName]
    }

    // MARK: - Conversion Helpers

    private static func convertToFeatureValue(_ value: Any) throws -> MLFeatureValue {
        switch value {
        case let int as Int:
            return MLFeatureValue(int64: Int64(int))

        case let int64 as Int64:
            return MLFeatureValue(int64: int64)

        case let double as Double:
            return MLFeatureValue(double: double)

        case let float as Float:
            return MLFeatureValue(double: Double(float))

        case let string as String:
            return MLFeatureValue(string: string)

        case let intArray as [Int]:
            // For arrays, create MLMultiArray instead of sequence
            let shape = [intArray.count] as [NSNumber]
            let multiArray = try MLMultiArray(shape: shape, dataType: .int32)
            for (index, value) in intArray.enumerated() {
                multiArray[index] = NSNumber(value: value)
            }
            return MLFeatureValue(multiArray: multiArray)

        case let int64Array as [Int64]:
            let shape = [int64Array.count] as [NSNumber]
            let multiArray = try MLMultiArray(shape: shape, dataType: .int32)
            for (index, value) in int64Array.enumerated() {
                multiArray[index] = NSNumber(value: value)
            }
            return MLFeatureValue(multiArray: multiArray)

        case let doubleArray as [Double]:
            let shape = [doubleArray.count] as [NSNumber]
            let multiArray = try MLMultiArray(shape: shape, dataType: .double)
            for (index, value) in doubleArray.enumerated() {
                multiArray[index] = NSNumber(value: value)
            }
            return MLFeatureValue(multiArray: multiArray)

        case let floatArray as [Float]:
            let shape = [floatArray.count] as [NSNumber]
            let multiArray = try MLMultiArray(shape: shape, dataType: .float32)
            for (index, value) in floatArray.enumerated() {
                multiArray[index] = NSNumber(value: value)
            }
            return MLFeatureValue(multiArray: multiArray)

        case let multiArray as MLMultiArray:
            return MLFeatureValue(multiArray: multiArray)

        case let cgImage as CGImage:
            // For CGImage, use pixelBuffer conversion
            let pixelBuffer = try convertCGImageToPixelBuffer(cgImage)
            return MLFeatureValue(pixelBuffer: pixelBuffer)

        case let pixelBuffer as CVPixelBuffer:
            return MLFeatureValue(pixelBuffer: pixelBuffer)

        case let dict as [String: Any]:
            var convertedDict: [AnyHashable: NSNumber] = [:]
            for (k, v) in dict {
                // For dictionaries, only support numeric values
                if let num = v as? NSNumber {
                    convertedDict[k] = num
                } else if let int = v as? Int {
                    convertedDict[k] = NSNumber(value: int)
                } else if let double = v as? Double {
                    convertedDict[k] = NSNumber(value: double)
                }
            }
            return try MLFeatureValue(dictionary: convertedDict)

        case let featureValue as MLFeatureValue:
            return featureValue

        default:
            throw NSError(
                domain: "CoreMLFeatureProvider",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Unsupported value type: \(type(of: value))"]
            )
        }
    }

    /// Converts MLFeatureValue back to Swift type
    static func convertFromFeatureValue(_ featureValue: MLFeatureValue) -> Any? {
        switch featureValue.type {
        case .int64:
            return featureValue.int64Value

        case .double:
            return featureValue.doubleValue

        case .string:
            return featureValue.stringValue

        case .multiArray:
            return featureValue.multiArrayValue

        case .image:
            return featureValue.imageBufferValue

        case .dictionary:
            return featureValue.dictionaryValue

        case .sequence:
            return featureValue.sequenceValue

        case .state:
            return nil // State features are not supported

        case .invalid:
            return nil

        @unknown default:
            return nil
        }
    }

    /// Converts CGImage to CVPixelBuffer
    private static func convertCGImageToPixelBuffer(_ image: CGImage) throws -> CVPixelBuffer {
        let width = image.width
        let height = image.height

        let attributes: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
        ]

        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32ARGB,
            attributes as CFDictionary,
            &pixelBuffer
        )

        guard status == kCVReturnSuccess, let buffer = pixelBuffer else {
            throw NSError(
                domain: "CoreMLFeatureProvider",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Failed to create pixel buffer"]
            )
        }

        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }

        let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer),
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
        )

        context?.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

        return buffer
    }

    /// Converts output features to dictionary
    static func toDictionary(_ provider: MLFeatureProvider) -> [String: Any] {
        var result: [String: Any] = [:]

        for name in provider.featureNames {
            if let value = provider.featureValue(for: name) {
                if let converted = convertFromFeatureValue(value) {
                    result[name] = converted
                }
            }
        }

        return result
    }
}

#endif
