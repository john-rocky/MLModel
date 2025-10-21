import Foundation
import CoreGraphics

#if canImport(UIKit)
import UIKit
#elseif canImport(AppKit)
import AppKit
#endif

/// Common image transformations for data augmentation and preprocessing
public enum ImageTransforms {
    // MARK: - Resize

    /// Resize image to specified size
    public static func resize(
        _ image: CGImage,
        to size: CGSize,
        maintainAspectRatio: Bool = false
    ) throws -> CGImage {
        let width = Int(size.width)
        let height = Int(size.height)

        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            throw ImageTransformError.transformFailed("Failed to create resize context")
        }

        context.interpolationQuality = .high

        let destRect: CGRect
        if maintainAspectRatio {
            let imageAspect = Double(image.width) / Double(image.height)
            let targetAspect = Double(width) / Double(height)

            if imageAspect > targetAspect {
                let scaledHeight = Double(width) / imageAspect
                let yOffset = (Double(height) - scaledHeight) / 2
                destRect = CGRect(x: 0, y: yOffset, width: Double(width), height: scaledHeight)
            } else {
                let scaledWidth = Double(height) * imageAspect
                let xOffset = (Double(width) - scaledWidth) / 2
                destRect = CGRect(x: xOffset, y: 0, width: scaledWidth, height: Double(height))
            }
        } else {
            destRect = CGRect(x: 0, y: 0, width: width, height: height)
        }

        context.draw(image, in: destRect)

        guard let resized = context.makeImage() else {
            throw ImageTransformError.transformFailed("Failed to create resized image")
        }

        return resized
    }

    // MARK: - Crop

    /// Center crop image to specified size
    public static func centerCrop(_ image: CGImage, to size: CGSize) throws -> CGImage {
        let width = image.width
        let height = image.height

        let cropWidth = min(Int(size.width), width)
        let cropHeight = min(Int(size.height), height)

        let x = (width - cropWidth) / 2
        let y = (height - cropHeight) / 2

        let cropRect = CGRect(x: x, y: y, width: cropWidth, height: cropHeight)

        guard let cropped = image.cropping(to: cropRect) else {
            throw ImageTransformError.transformFailed("Failed to crop image")
        }

        return cropped
    }

    /// Crop image to specified rectangle
    public static func crop(_ image: CGImage, rect: CGRect) throws -> CGImage {
        guard let cropped = image.cropping(to: rect) else {
            throw ImageTransformError.transformFailed("Failed to crop image to rect")
        }
        return cropped
    }

    // MARK: - Flip

    /// Flip image horizontally
    public static func flipHorizontal(_ image: CGImage) throws -> CGImage {
        let width = image.width
        let height = image.height

        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            throw ImageTransformError.transformFailed("Failed to create flip context")
        }

        context.translateBy(x: CGFloat(width), y: 0)
        context.scaleBy(x: -1, y: 1)
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

        guard let flipped = context.makeImage() else {
            throw ImageTransformError.transformFailed("Failed to flip image")
        }

        return flipped
    }

    /// Flip image vertically
    public static func flipVertical(_ image: CGImage) throws -> CGImage {
        let width = image.width
        let height = image.height

        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            throw ImageTransformError.transformFailed("Failed to create flip context")
        }

        context.translateBy(x: 0, y: CGFloat(height))
        context.scaleBy(x: 1, y: -1)
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

        guard let flipped = context.makeImage() else {
            throw ImageTransformError.transformFailed("Failed to flip image")
        }

        return flipped
    }

    // MARK: - Rotate

    /// Rotate image by specified angle (in radians)
    public static func rotate(_ image: CGImage, by radians: CGFloat) throws -> CGImage {
        let width = image.width
        let height = image.height

        // Calculate new size after rotation
        let newWidth = abs(CGFloat(width) * cos(radians)) + abs(CGFloat(height) * sin(radians))
        let newHeight = abs(CGFloat(width) * sin(radians)) + abs(CGFloat(height) * cos(radians))

        guard let context = CGContext(
            data: nil,
            width: Int(newWidth),
            height: Int(newHeight),
            bitsPerComponent: 8,
            bytesPerRow: Int(newWidth) * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            throw ImageTransformError.transformFailed("Failed to create rotation context")
        }

        context.translateBy(x: newWidth / 2, y: newHeight / 2)
        context.rotate(by: radians)
        context.draw(image, in: CGRect(x: -CGFloat(width) / 2, y: -CGFloat(height) / 2, width: CGFloat(width), height: CGFloat(height)))

        guard let rotated = context.makeImage() else {
            throw ImageTransformError.transformFailed("Failed to rotate image")
        }

        return rotated
    }

    // MARK: - Padding

    /// Add padding to image
    public static func pad(
        _ image: CGImage,
        top: Int = 0,
        right: Int = 0,
        bottom: Int = 0,
        left: Int = 0,
        color: CGColor = CGColor(gray: 0, alpha: 1)
    ) throws -> CGImage {
        let width = image.width + left + right
        let height = image.height + top + bottom

        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            throw ImageTransformError.transformFailed("Failed to create padding context")
        }

        context.setFillColor(color)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))

        context.draw(image, in: CGRect(x: left, y: top, width: image.width, height: image.height))

        guard let padded = context.makeImage() else {
            throw ImageTransformError.transformFailed("Failed to pad image")
        }

        return padded
    }

    // MARK: - Color Space

    /// Convert image to grayscale
    public static func grayscale(_ image: CGImage) throws -> CGImage {
        let width = image.width
        let height = image.height

        let colorSpace = CGColorSpaceCreateDeviceGray()

        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else {
            throw ImageTransformError.transformFailed("Failed to create grayscale context")
        }

        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

        guard let grayscaleImage = context.makeImage() else {
            throw ImageTransformError.transformFailed("Failed to create grayscale image")
        }

        return grayscaleImage
    }

    // MARK: - Composition

    /// Compose multiple transforms
    public static func compose(_ transforms: [(CGImage) throws -> CGImage]) -> (CGImage) throws -> CGImage {
        return { image in
            var result = image
            for transform in transforms {
                result = try transform(result)
            }
            return result
        }
    }
}

// MARK: - Transform Builder

/// Builder for composing image transforms
public struct ImageTransformBuilder {
    private var transforms: [(CGImage) throws -> CGImage] = []

    public init() {}

    public mutating func resize(to size: CGSize, maintainAspectRatio: Bool = false) {
        transforms.append { image in
            try ImageTransforms.resize(image, to: size, maintainAspectRatio: maintainAspectRatio)
        }
    }

    public mutating func centerCrop(to size: CGSize) {
        transforms.append { image in
            try ImageTransforms.centerCrop(image, to: size)
        }
    }

    public mutating func flipHorizontal() {
        transforms.append { image in
            try ImageTransforms.flipHorizontal(image)
        }
    }

    public mutating func rotate(by radians: CGFloat) {
        transforms.append { image in
            try ImageTransforms.rotate(image, by: radians)
        }
    }

    public mutating func grayscale() {
        transforms.append { image in
            try ImageTransforms.grayscale(image)
        }
    }

    public mutating func custom(_ transform: @escaping (CGImage) throws -> CGImage) {
        transforms.append(transform)
    }

    public func build() -> (CGImage) throws -> CGImage {
        ImageTransforms.compose(transforms)
    }
}

// MARK: - Errors

public enum ImageTransformError: Error, LocalizedError {
    case transformFailed(String)

    public var errorDescription: String? {
        switch self {
        case .transformFailed(let msg):
            return "Transform failed: \(msg)"
        }
    }
}
