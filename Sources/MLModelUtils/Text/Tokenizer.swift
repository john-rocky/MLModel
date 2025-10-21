import Foundation

/// Protocol for text tokenizers
///
/// Tokenizers convert text to token IDs and vice versa.
/// Different models use different tokenization schemes:
/// - BERT: WordPiece
/// - GPT: BPE (Byte Pair Encoding)
/// - T5: SentencePiece
///
/// ## Example
///
/// ```swift
/// let tokenizer = BertTokenizer(vocabFile: vocabURL)
/// let tokens = tokenizer.encode("Hello world!")
/// print(tokens.ids)  // [101, 7592, 2088, 999, 102]
/// ```
public protocol Tokenizer: Sendable {
    /// Special tokens
    var padToken: String { get }
    var unkToken: String { get }
    var clsToken: String { get }
    var sepToken: String { get }
    var maskToken: String { get }

    /// Special token IDs
    var padTokenId: Int { get }
    var unkTokenId: Int { get }
    var clsTokenId: Int { get }
    var sepTokenId: Int { get }
    var maskTokenId: Int { get }

    /// Vocabulary size
    var vocabSize: Int { get }

    /// Maximum sequence length
    var maxLength: Int { get }

    /// Encode text to token IDs
    ///
    /// - Parameters:
    ///   - text: Input text
    ///   - addSpecialTokens: Whether to add [CLS] and [SEP] tokens
    ///   - padding: Padding strategy
    ///   - truncation: Whether to truncate to maxLength
    /// - Returns: Encoding result with token IDs, attention mask, etc.
    func encode(
        _ text: String,
        addSpecialTokens: Bool,
        padding: PaddingStrategy,
        truncation: Bool
    ) -> EncodingResult

    /// Encode a pair of texts (for tasks like NLI)
    func encode(
        _ text1: String,
        _ text2: String,
        addSpecialTokens: Bool,
        padding: PaddingStrategy,
        truncation: Bool
    ) -> EncodingResult

    /// Decode token IDs back to text
    ///
    /// - Parameters:
    ///   - ids: Token IDs
    ///   - skipSpecialTokens: Whether to skip special tokens
    /// - Returns: Decoded text
    func decode(_ ids: [Int], skipSpecialTokens: Bool) -> String

    /// Convert token to ID
    func tokenToId(_ token: String) -> Int?

    /// Convert ID to token
    func idToToken(_ id: Int) -> String?
}

// MARK: - Encoding Result

/// Result of tokenization
public struct EncodingResult: Sendable {
    /// Token IDs
    public let ids: [Int]

    /// Attention mask (1 for real tokens, 0 for padding)
    public let attentionMask: [Int]

    /// Token type IDs (0 for first sequence, 1 for second sequence)
    public let tokenTypeIds: [Int]

    /// Special tokens mask (1 for special tokens, 0 for regular tokens)
    public let specialTokensMask: [Int]

    /// Offset mapping (start, end) for each token
    public let offsets: [(Int, Int)]

    public init(
        ids: [Int],
        attentionMask: [Int],
        tokenTypeIds: [Int],
        specialTokensMask: [Int],
        offsets: [(Int, Int)]
    ) {
        self.ids = ids
        self.attentionMask = attentionMask
        self.tokenTypeIds = tokenTypeIds
        self.specialTokensMask = specialTokensMask
        self.offsets = offsets
    }
}

// MARK: - Padding Strategy

/// Padding strategy for variable-length sequences
public enum PaddingStrategy: Sendable {
    /// No padding
    case none

    /// Pad to maximum length
    case maxLength

    /// Pad to longest sequence in batch
    case longest
}

// MARK: - Default Implementations

extension Tokenizer {
    /// Encode with default parameters
    public func encode(_ text: String) -> EncodingResult {
        encode(text, addSpecialTokens: true, padding: .maxLength, truncation: true)
    }

    /// Encode pair with default parameters
    public func encode(_ text1: String, _ text2: String) -> EncodingResult {
        encode(text1, text2, addSpecialTokens: true, padding: .maxLength, truncation: true)
    }

    /// Decode with default parameters
    public func decode(_ ids: [Int]) -> String {
        decode(ids, skipSpecialTokens: true)
    }
}

// MARK: - Simple Tokenizer Implementation

/// Simple whitespace tokenizer for testing and basic use cases
public final class SimpleTokenizer: Tokenizer, @unchecked Sendable {
    public let padToken = "[PAD]"
    public let unkToken = "[UNK]"
    public let clsToken = "[CLS]"
    public let sepToken = "[SEP]"
    public let maskToken = "[MASK]"

    public let padTokenId = 0
    public let unkTokenId = 1
    public let clsTokenId = 2
    public let sepTokenId = 3
    public let maskTokenId = 4

    private let tokenToIdMap: [String: Int]
    private let idToTokenMap: [Int: String]

    public let vocabSize: Int
    public let maxLength: Int

    public init(vocabulary: [String], maxLength: Int = 512) {
        var tokenToId: [String: Int] = [:]
        var idToToken: [Int: String] = [:]

        // Add special tokens first
        tokenToId[padToken] = padTokenId
        tokenToId[unkToken] = unkTokenId
        tokenToId[clsToken] = clsTokenId
        tokenToId[sepToken] = sepTokenId
        tokenToId[maskToken] = maskTokenId

        idToToken[padTokenId] = padToken
        idToToken[unkTokenId] = unkToken
        idToToken[clsTokenId] = clsToken
        idToToken[sepTokenId] = sepToken
        idToToken[maskTokenId] = maskToken

        // Add vocabulary
        var currentId = 5
        for token in vocabulary {
            if tokenToId[token] == nil {
                tokenToId[token] = currentId
                idToToken[currentId] = token
                currentId += 1
            }
        }

        self.tokenToIdMap = tokenToId
        self.idToTokenMap = idToToken
        self.vocabSize = tokenToId.count
        self.maxLength = maxLength
    }

    public func encode(
        _ text: String,
        addSpecialTokens: Bool,
        padding: PaddingStrategy,
        truncation: Bool
    ) -> EncodingResult {
        // Simple whitespace tokenization
        var tokens = text.lowercased().components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }

        // Convert to IDs
        var ids = tokens.map { tokenToId($0) ?? unkTokenId }

        // Add special tokens
        if addSpecialTokens {
            ids = [clsTokenId] + ids + [sepTokenId]
        }

        // Truncate
        if truncation && ids.count > maxLength {
            ids = Array(ids.prefix(maxLength - 1))
            if addSpecialTokens {
                ids.append(sepTokenId)
            }
        }

        // Pad
        let targetLength: Int
        switch padding {
        case .none:
            targetLength = ids.count
        case .maxLength:
            targetLength = maxLength
        case .longest:
            targetLength = ids.count // For single sequence
        }

        let paddingLength = max(0, targetLength - ids.count)
        let attentionMask = Array(repeating: 1, count: ids.count) + Array(repeating: 0, count: paddingLength)
        ids += Array(repeating: padTokenId, count: paddingLength)

        let tokenTypeIds = Array(repeating: 0, count: ids.count)
        let specialTokensMask = ids.map { id in
            [padTokenId, unkTokenId, clsTokenId, sepTokenId, maskTokenId].contains(id) ? 1 : 0
        }

        let offsets = Array(repeating: (0, 0), count: ids.count)

        return EncodingResult(
            ids: ids,
            attentionMask: attentionMask,
            tokenTypeIds: tokenTypeIds,
            specialTokensMask: specialTokensMask,
            offsets: offsets
        )
    }

    public func encode(
        _ text1: String,
        _ text2: String,
        addSpecialTokens: Bool,
        padding: PaddingStrategy,
        truncation: Bool
    ) -> EncodingResult {
        // Tokenize both sequences
        let tokens1 = text1.lowercased().components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }
        let tokens2 = text2.lowercased().components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }

        var ids1 = tokens1.map { tokenToId($0) ?? unkTokenId }
        var ids2 = tokens2.map { tokenToId($0) ?? unkTokenId }

        // Add special tokens: [CLS] text1 [SEP] text2 [SEP]
        var ids: [Int] = []
        var tokenTypeIds: [Int] = []

        if addSpecialTokens {
            ids.append(clsTokenId)
            tokenTypeIds.append(0)
        }

        ids += ids1
        tokenTypeIds += Array(repeating: 0, count: ids1.count)

        if addSpecialTokens {
            ids.append(sepTokenId)
            tokenTypeIds.append(0)
        }

        ids += ids2
        tokenTypeIds += Array(repeating: 1, count: ids2.count)

        if addSpecialTokens {
            ids.append(sepTokenId)
            tokenTypeIds.append(1)
        }

        // Truncate
        if truncation && ids.count > maxLength {
            ids = Array(ids.prefix(maxLength))
            tokenTypeIds = Array(tokenTypeIds.prefix(maxLength))
        }

        // Pad
        let targetLength = (padding == .maxLength) ? maxLength : ids.count
        let paddingLength = max(0, targetLength - ids.count)
        let attentionMask = Array(repeating: 1, count: ids.count) + Array(repeating: 0, count: paddingLength)

        ids += Array(repeating: padTokenId, count: paddingLength)
        tokenTypeIds += Array(repeating: 0, count: paddingLength)

        let specialTokensMask = ids.map { id in
            [padTokenId, unkTokenId, clsTokenId, sepTokenId, maskTokenId].contains(id) ? 1 : 0
        }

        let offsets = Array(repeating: (0, 0), count: ids.count)

        return EncodingResult(
            ids: ids,
            attentionMask: attentionMask,
            tokenTypeIds: tokenTypeIds,
            specialTokensMask: specialTokensMask,
            offsets: offsets
        )
    }

    public func decode(_ ids: [Int], skipSpecialTokens: Bool) -> String {
        let tokens = ids.compactMap { id -> String? in
            guard let token = idToToken(id) else { return nil }

            if skipSpecialTokens {
                let specialTokens = [padToken, unkToken, clsToken, sepToken, maskToken]
                if specialTokens.contains(token) {
                    return nil
                }
            }

            return token
        }

        return tokens.joined(separator: " ")
    }

    public func tokenToId(_ token: String) -> Int? {
        tokenToIdMap[token]
    }

    public func idToToken(_ id: Int) -> String? {
        idToTokenMap[id]
    }
}
