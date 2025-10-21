import Foundation

/// Text preprocessing utilities
///
/// Provides common text preprocessing operations for NLP tasks.
public enum TextProcessor {
    // MARK: - Cleaning

    /// Remove extra whitespace from text
    public static func removeExtraWhitespace(_ text: String) -> String {
        text.components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
    }

    /// Remove punctuation from text
    public static func removePunctuation(_ text: String) -> String {
        text.components(separatedBy: .punctuationCharacters)
            .joined()
    }

    /// Remove numbers from text
    public static func removeNumbers(_ text: String) -> String {
        text.components(separatedBy: .decimalDigits)
            .joined()
    }

    /// Remove special characters (keep only alphanumeric and spaces)
    public static func removeSpecialCharacters(_ text: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(.whitespaces)
        return text.unicodeScalars
            .filter { allowed.contains($0) }
            .map { String($0) }
            .joined()
    }

    // MARK: - Case Conversion

    /// Convert text to lowercase
    public static func lowercase(_ text: String) -> String {
        text.lowercased()
    }

    /// Convert text to uppercase
    public static func uppercase(_ text: String) -> String {
        text.uppercased()
    }

    /// Capitalize first letter of each word
    public static func titleCase(_ text: String) -> String {
        text.capitalized
    }

    // MARK: - Normalization

    /// Normalize unicode text (NFC normalization)
    public static func normalizeUnicode(_ text: String) -> String {
        text.precomposedStringWithCanonicalMapping
    }

    /// Normalize whitespace (replace all whitespace with single space)
    public static func normalizeWhitespace(_ text: String) -> String {
        removeExtraWhitespace(text)
    }

    /// Strip accents from text
    public static func stripAccents(_ text: String) -> String {
        text.folding(options: .diacriticInsensitive, locale: .current)
    }

    // MARK: - Truncation

    /// Truncate text to maximum length
    public static func truncate(_ text: String, maxLength: Int, suffix: String = "...") -> String {
        if text.count <= maxLength {
            return text
        }

        let truncated = String(text.prefix(maxLength - suffix.count))
        return truncated + suffix
    }

    /// Truncate text to maximum number of words
    public static func truncateWords(_ text: String, maxWords: Int, suffix: String = "...") -> String {
        let words = text.components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }

        if words.count <= maxWords {
            return text
        }

        let truncated = words.prefix(maxWords).joined(separator: " ")
        return truncated + suffix
    }

    // MARK: - Tokenization

    /// Split text into words
    public static func splitWords(_ text: String) -> [String] {
        text.components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
    }

    /// Split text into sentences (simple split on ., !, ?)
    public static func splitSentences(_ text: String) -> [String] {
        let pattern = "[.!?]+"
        guard let regex = try? NSRegularExpression(pattern: pattern) else {
            return [text]
        }

        let nsText = text as NSString
        let matches = regex.matches(in: text, range: NSRange(location: 0, length: nsText.length))

        var sentences: [String] = []
        var lastEnd = 0

        for match in matches {
            let sentenceRange = NSRange(location: lastEnd, length: match.range.location - lastEnd + match.range.length)
            let sentence = nsText.substring(with: sentenceRange).trimmingCharacters(in: .whitespacesAndNewlines)
            if !sentence.isEmpty {
                sentences.append(sentence)
            }
            lastEnd = match.range.location + match.range.length
        }

        // Add remaining text
        if lastEnd < nsText.length {
            let remaining = nsText.substring(from: lastEnd).trimmingCharacters(in: .whitespacesAndNewlines)
            if !remaining.isEmpty {
                sentences.append(remaining)
            }
        }

        return sentences
    }

    // MARK: - Stopwords

    /// Common English stopwords
    public static let englishStopwords: Set<String> = [
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
        "to", "was", "will", "with", "the", "this", "but", "they", "have",
        "had", "what", "when", "where", "who", "which", "why", "how"
    ]

    /// Remove stopwords from text
    public static func removeStopwords(_ text: String, stopwords: Set<String> = englishStopwords) -> String {
        splitWords(text)
            .filter { !stopwords.contains($0.lowercased()) }
            .joined(separator: " ")
    }

    // MARK: - Statistics

    /// Count words in text
    public static func wordCount(_ text: String) -> Int {
        splitWords(text).count
    }

    /// Count characters in text (excluding whitespace)
    public static func characterCount(_ text: String, excludingWhitespace: Bool = false) -> Int {
        if excludingWhitespace {
            return text.filter { !$0.isWhitespace }.count
        }
        return text.count
    }

    /// Count sentences in text
    public static func sentenceCount(_ text: String) -> Int {
        splitSentences(text).count
    }

    // MARK: - Composition

    /// Compose multiple text transforms
    public static func compose(_ transforms: [(String) -> String]) -> (String) -> String {
        return { text in
            var result = text
            for transform in transforms {
                result = transform(result)
            }
            return result
        }
    }
}

// MARK: - Text Transform Builder

/// Builder for composing text transformations
public struct TextTransformBuilder {
    private var transforms: [(String) -> String] = []

    public init() {}

    public mutating func lowercase() {
        transforms.append(TextProcessor.lowercase)
    }

    public mutating func normalizeWhitespace() {
        transforms.append(TextProcessor.normalizeWhitespace)
    }

    public mutating func removePunctuation() {
        transforms.append(TextProcessor.removePunctuation)
    }

    public mutating func removeStopwords(_ stopwords: Set<String> = TextProcessor.englishStopwords) {
        transforms.append { TextProcessor.removeStopwords($0, stopwords: stopwords) }
    }

    public mutating func stripAccents() {
        transforms.append(TextProcessor.stripAccents)
    }

    public mutating func truncate(maxLength: Int, suffix: String = "...") {
        transforms.append { TextProcessor.truncate($0, maxLength: maxLength, suffix: suffix) }
    }

    public mutating func custom(_ transform: @escaping (String) -> String) {
        transforms.append(transform)
    }

    public func build() -> (String) -> String {
        TextProcessor.compose(transforms)
    }
}

// MARK: - String Extensions

extension String {
    /// Preprocess text with common NLP preprocessing steps
    public func preprocessForNLP() -> String {
        var builder = TextTransformBuilder()
        builder.lowercase()
        builder.normalizeWhitespace()
        builder.stripAccents()
        return builder.build()(self)
    }

    /// Clean text for basic processing
    public func clean() -> String {
        TextProcessor.normalizeWhitespace(self)
    }
}
