import Foundation
import CoreGraphics
import CoreML

#if canImport(UIKit)
import UIKit
#elseif canImport(AppKit)
import AppKit
#endif

/// Processes images for model input
///
/// The ImageProcessor handles common image preprocessing tasks:
/// - Resizing to target dimensions
/// - Normalization (mean/std)
/// - Color space conversion
/// - Format conversion (CGImage, CVPixelBuffer, MLMultiArray)
///
/// ## Example
///
/// ```swift
/// let processor = ImageProcessor(
///     targetSize: CGSize(width: 224, height: 224),
///     normalization: .imagenet
/// )
///
/// let input = try processor.process(image: cgImage)
/// ```
public struct ImageProcessor: Sendable {
    // MARK: - Properties

    /// Target size for resizing
    public let targetSize: CGSize

    /// Normalization parameters
    public let normalization: Normalization

    /// Whether to maintain aspect ratio when resizing
    public let maintainAspectRatio: Bool

    /// Output format
    public let outputFormat: OutputFormat

    // MARK: - Normalization

    /// Normalization strategy for image preprocessing
    public enum Normalization: Sendable {
        /// No normalization (0-255 range)
        case none

        /// Scale to 0-1 range
        case scale01

        /// Scale to -1 to 1 range
        case scaleMinus1To1

        /// ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        case imagenet

        /// Custom mean and standard deviation
        case custom(mean: [Float], std: [Float])

        var mean: [Float] {
            switch self {
            case .none, .scale01, .scaleMinus1To1:
                return [0, 0, 0]
            case .imagenet:
                return [0.485, 0.456, 0.406]
            case .custom(let mean, _):
                return mean
            }
        }

        var std: [Float] {
            switch self {
            case .none:
                return [1, 1, 1]
            case .scale01:
                return [255, 255, 255]
            case .scaleMinus1To1:
                return [127.5, 127.5, 127.5]
            case .imagenet:
                return [0.229, 0.224, 0.225]
            case .custom(_, let std):
                return std
            }
        }

        var offset: [Float] {
            switch self {
            case .none, .scale01, .imagenet, .custom:
                return [0, 0, 0]
            case .scaleMinus1To1:
                return [1, 1, 1]
            }
        }
    }

    /// Output format for processed images
    public enum OutputFormat: Sendable {
        /// CGImage
        case cgImage

        /// CVPixelBuffer
        case pixelBuffer

        /// MLMultiArray (channels-first: [C, H, W])
        case multiArrayCHW

        /// MLMultiArray (channels-last: [H, W, C])
        case multiArrayHWC
    }

    // MARK: - Initialization

    public init(
        targetSize: CGSize,
        normalization: Normalization = .imagenet,
        maintainAspectRatio: Bool = false,
        outputFormat: OutputFormat = .pixelBuffer
    ) {
        self.targetSize = targetSize
        self.normalization = normalization
        self.maintainAspectRatio = maintainAspectRatio
        self.outputFormat = outputFormat
    }

    // MARK: - Processing

    /// Process an image for model input
    ///
    /// - Parameter image: Input image
    /// - Returns: Processed output in the specified format
    /// - Throws: Error if processing fails
    public func process(image: CGImage) throws -> Any {
        // Resize
        let resized = try resize(image: image)

        // Convert based on output format
        switch outputFormat {
        case .cgImage:
            return resized

        case .pixelBuffer:
            return try convertToPixelBuffer(resized)

        case .multiArrayCHW:
            let pixelBuffer = try convertToPixelBuffer(resized)
            return try convertToMultiArray(pixelBuffer, channelsFirst: true)

        case .multiArrayHWC:
            let pixelBuffer = try convertToPixelBuffer(resized)
            return try convertToMultiArray(pixelBuffer, channelsFirst: false)
        }
    }

    #if canImport(UIKit)
    /// Process a UIImage
    public func process(uiImage: UIImage) throws -> Any {
        guard let cgImage = uiImage.cgImage else {
            throw ImageProcessorError.invalidImage("Cannot get CGImage from UIImage")
        }
        return try process(image: cgImage)
    }
    #endif

    #if canImport(AppKit)
    /// Process an NSImage
    public func process(nsImage: NSImage) throws -> Any {
        guard let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            throw ImageProcessorError.invalidImage("Cannot get CGImage from NSImage")
        }
        return try process(image: cgImage)
    }
    #endif

    // MARK: - Private Helpers

    private func resize(image: CGImage) throws -> CGImage {
        let width = Int(targetSize.width)
        let height = Int(targetSize.height)

        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            throw ImageProcessorError.resizeFailed("Failed to create graphics context")
        }

        context.interpolationQuality = .high

        if maintainAspectRatio {
            // Calculate aspect-fit rect
            let imageAspect = Double(image.width) / Double(image.height)
            let targetAspect = Double(width) / Double(height)

            let destRect: CGRect
            if imageAspect > targetAspect {
                // Image is wider
                let scaledHeight = Double(width) / imageAspect
                let yOffset = (Double(height) - scaledHeight) / 2
                destRect = CGRect(x: 0, y: yOffset, width: Double(width), height: scaledHeight)
            } else {
                // Image is taller or same aspect
                let scaledWidth = Double(height) * imageAspect
                let xOffset = (Double(width) - scaledWidth) / 2
                destRect = CGRect(x: xOffset, y: 0, width: scaledWidth, height: Double(height))
            }

            context.draw(image, in: destRect)
        } else {
            // Stretch to fill
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }

        guard let resizedImage = context.makeImage() else {
            throw ImageProcessorError.resizeFailed("Failed to create resized image")
        }

        return resizedImage
    }

    private func convertToPixelBuffer(_ image: CGImage) throws -> CVPixelBuffer {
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
            throw ImageProcessorError.conversionFailed("Failed to create pixel buffer")
        }

        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }

        guard let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer),
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
        ) else {
            throw ImageProcessorError.conversionFailed("Failed to create context for pixel buffer")
        }

        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

        return buffer
    }

    private func convertToMultiArray(_ pixelBuffer: CVPixelBuffer, channelsFirst: Bool) throws -> MLMultiArray {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)

        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw ImageProcessorError.conversionFailed("Cannot get pixel buffer base address")
        }

        let shape: [NSNumber]
        if channelsFirst {
            shape = [3, height, width] as [NSNumber]
        } else {
            shape = [height, width, 3] as [NSNumber]
        }

        let multiArray = try MLMultiArray(shape: shape, dataType: .float32)

        let mean = normalization.mean
        let std = normalization.std
        let offset = normalization.offset

        let buffer = baseAddress.assumingMemoryBound(to: UInt8.self)

        for y in 0..<height {
            for x in 0..<width {
                let pixelOffset = y * bytesPerRow + x * 4

                // ARGB format
                let r = Float(buffer[pixelOffset + 1])
                let g = Float(buffer[pixelOffset + 2])
                let b = Float(buffer[pixelOffset + 3])

                // Normalize
                let rNorm = (r / std[0]) - mean[0] + offset[0]
                let gNorm = (g / std[1]) - mean[1] + offset[1]
                let bNorm = (b / std[2]) - mean[2] + offset[2]

                if channelsFirst {
                    // CHW format: [C, H, W]
                    multiArray[[0, y, x] as [NSNumber]] = NSNumber(value: rNorm)
                    multiArray[[1, y, x] as [NSNumber]] = NSNumber(value: gNorm)
                    multiArray[[2, y, x] as [NSNumber]] = NSNumber(value: bNorm)
                } else {
                    // HWC format: [H, W, C]
                    multiArray[[y, x, 0] as [NSNumber]] = NSNumber(value: rNorm)
                    multiArray[[y, x, 1] as [NSNumber]] = NSNumber(value: gNorm)
                    multiArray[[y, x, 2] as [NSNumber]] = NSNumber(value: bNorm)
                }
            }
        }

        return multiArray
    }
}

// MARK: - Errors

public enum ImageProcessorError: Error, LocalizedError {
    case invalidImage(String)
    case resizeFailed(String)
    case conversionFailed(String)

    public var errorDescription: String? {
        switch self {
        case .invalidImage(let msg):
            return "Invalid image: \(msg)"
        case .resizeFailed(let msg):
            return "Resize failed: \(msg)"
        case .conversionFailed(let msg):
            return "Conversion failed: \(msg)"
        }
    }
}
