# MLModel - Swift ML Framework Specification

## 概要

MLModelは、HuggingFaceの`transformers`や`diffusers`に触発された、Swift向けの統合機械学習フレームワークです。シンプルなAPIで、モデルのダウンロード、読み込み、推論を自動化し、CoreMLやMLXなどのApple最適化エンジンを活用します。

## 設計原則

### 1. シンプルさ優先
```swift
// 3行で推論実行
let classifier = try await Pipeline.textClassification(model: "bert-base-uncased")
let result = try await classifier("I love this!")
print(result.label) // "POSITIVE"
```

### 2. 型安全性
- Swift Genericsを活用した型安全なAPI
- Compile-time型チェック
- Protocol-oriented design

### 3. Apple ecosystem最適化
- CoreML（Neural Engine活用）
- MLX Swift（Apple Silicon最適化）
- Metal Performance Shaders
- 既存フレームワーク統合（Vision, NaturalLanguage）

### 4. 自動化
- モデルファイルの自動ダウンロード
- 依存関係の自動解決
- キャッシング管理
- 前処理/後処理の自動化

---

## アーキテクチャ

### レイヤー構造

```
┌─────────────────────────────────────────────┐
│         Pipeline Layer (User API)           │
│  TextClassification, ImageGeneration, etc.  │
└─────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────┐
│            Model Layer                      │
│   Vision, Language, Audio, Multimodal       │
└─────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────┐
│            Engine Layer                     │
│     CoreML, MLX, ONNX Runtime              │
└─────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────┐
│         Foundation Layer                    │
│  ModelLoader, Cache, Download, Config       │
└─────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────┐
│            Utils Layer                      │
│  Tokenizer, ImageProcessor, AudioProcessor  │
└─────────────────────────────────────────────┘
```

---

## 1. Foundation Layer (MLModel.Core)

### 1.1 Model Repository

モデルの保存先とダウンロード管理。

```swift
public protocol ModelRepository {
    /// モデルをダウンロード
    func download(modelID: String, revision: String?) async throws -> URL

    /// ローカルキャッシュから取得
    func cached(modelID: String) -> URL?

    /// キャッシュをクリア
    func clearCache(modelID: String?) throws
}

public class HuggingFaceRepository: ModelRepository {
    public static let shared = HuggingFaceRepository()

    // ~/.mlmodel/hub/ にキャッシュ
    private let cacheDirectory: URL

    // バックグラウンドダウンロード対応
    private let downloadSession: URLSession
}
```

#### ダウンロード仕様
- **キャッシュパス**: `~/.mlmodel/hub/{org}/{model_name}/{revision}/`
- **並列ダウンロード**: 複数ファイルを並行ダウンロード
- **進捗通知**: AsyncStream経由で進捗を通知
- **中断・再開**: URLSessionのレジューム機能活用
- **検証**: SHA256ハッシュ検証

### 1.2 Model Configuration

モデルの設定情報管理。

```swift
public protocol ModelConfiguration: Codable {
    var modelType: String { get }
    var taskType: TaskType? { get }
}

public struct VisionConfig: ModelConfiguration {
    public let modelType: String
    public let taskType: TaskType?
    public let imageSize: Int
    public let numClasses: Int?
    public let labels: [String]?
}

public struct LanguageConfig: ModelConfiguration {
    public let modelType: String
    public let taskType: TaskType?
    public let vocabSize: Int
    public let hiddenSize: Int
    public let maxPositionEmbeddings: Int
}
```

#### 設定ファイル仕様
- **ファイル名**: `config.json`
- **フォーマット**: JSON
- **必須フィールド**: `model_type`, `architectures`
- **互換性**: HuggingFace config.jsonと互換

### 1.3 Model Loader

モデルのロードと初期化。

```swift
public class ModelLoader {
    /// モデルIDからロード
    public static func load<T: MLModelProtocol>(
        _ modelID: String,
        type: T.Type,
        engine: EngineType = .auto,
        revision: String? = nil
    ) async throws -> T

    /// ローカルパスからロード
    public static func load<T: MLModelProtocol>(
        localPath: URL,
        type: T.Type,
        engine: EngineType = .auto
    ) async throws -> T
}
```

#### ロード処理フロー
1. キャッシュ確認
2. 未キャッシュの場合ダウンロード
3. config.json読み込み
4. 適切なエンジン選択
5. モデルファイルロード
6. 初期化完了

---

## 2. Engine Layer (MLModel.Engines)

### 2.1 Engine Protocol

```swift
public protocol MLEngine: Actor {
    associatedtype Input
    associatedtype Output

    /// 推論実行
    func predict(_ input: Input) async throws -> Output

    /// バッチ推論
    func predict(batch: [Input]) async throws -> [Output]

    /// ストリーミング推論（テキスト生成など）
    func predictStream(_ input: Input) -> AsyncThrowingStream<Output, Error>
}
```

### 2.2 CoreML Engine

Apple Neural Engineを活用。

```swift
public actor CoreMLEngine: MLEngine {
    public typealias Input = MLFeatureProvider
    public typealias Output = MLFeatureProvider

    private let model: MLModel
    private let computeUnits: MLComputeUnits

    public init(
        modelURL: URL,
        computeUnits: MLComputeUnits = .all
    ) async throws
}
```

#### 特徴
- **Neural Engine活用**: A14以降で最大パフォーマンス
- **Compute Units選択**: CPU, GPU, Neural Engineの選択可能
- **バッチ予測**: MLBatchProviderによる効率的なバッチ処理
- **非同期処理**: MLModelの非同期API活用

### 2.3 MLX Engine

Apple Silicon最適化の統合アレイフレームワーク。

```swift
public actor MLXEngine: MLEngine {
    public typealias Input = MLXArray
    public typealias Output = MLXArray

    private let model: MLXModel

    public init(
        modelPath: URL,
        precision: Precision = .float16
    ) async throws
}
```

#### 特徴
- **統合メモリ活用**: Apple Siliconの統合メモリ最適化
- **動的グラフ**: PyTorchライクな動的計算グラフ
- **カスタムオペレーション**: Metalカーネルによる拡張
- **量子化サポート**: INT8, INT4量子化

### 2.4 Engine Auto-Selection

```swift
public enum EngineType {
    case auto
    case coreml(MLComputeUnits = .all)
    case mlx(Precision = .float16)
    case onnx

    /// 最適なエンジンを自動選択
    static func selectOptimal(
        for modelType: String,
        taskType: TaskType
    ) -> EngineType
}
```

#### 選択ロジック
1. モデル形式確認（.mlpackage → CoreML）
2. タスクタイプ確認
3. デバイス能力確認（Neural Engine有無）
4. メモリ使用量見積もり
5. 最適エンジン決定

---

## 3. Model Layer (MLModel.Models)

### 3.1 Base Model Protocol

```swift
public protocol MLModelProtocol {
    associatedtype Configuration: ModelConfiguration
    associatedtype Engine: MLEngine

    var config: Configuration { get }
    var engine: Engine { get }

    init(config: Configuration, engine: Engine)

    /// モデルロード
    static func fromPretrained(
        _ modelID: String,
        revision: String?,
        engineType: EngineType
    ) async throws -> Self
}
```

### 3.2 Vision Models

#### Image Classification

```swift
public struct ImageClassificationModel: MLModelProtocol {
    public let config: VisionConfig
    public let engine: any MLEngine

    public func classify(_ image: CGImage) async throws -> ClassificationResult
}

public struct ClassificationResult {
    public let label: String
    public let score: Float
    public let allScores: [(label: String, score: Float)]
}
```

#### Zero-Shot Image Classification

```swift
public struct ZeroShotImageClassificationModel: MLModelProtocol {
    public func classify(
        _ image: CGImage,
        candidateLabels: [String]
    ) async throws -> [ClassificationResult]
}
```

#### Object Detection

```swift
public struct ObjectDetectionModel: MLModelProtocol {
    public let config: VisionConfig
    public let engine: any MLEngine

    public func detect(_ image: CGImage) async throws -> [Detection]
}

public struct Detection {
    public let label: String
    public let score: Float
    public let box: CGRect
}
```

#### Zero-Shot Object Detection

```swift
public struct ZeroShotObjectDetectionModel: MLModelProtocol {
    public func detect(
        _ image: CGImage,
        candidateLabels: [String]
    ) async throws -> [Detection]
}
```

#### Image Segmentation

```swift
public struct ImageSegmentationModel: MLModelProtocol {
    public func segment(_ image: CGImage) async throws -> SegmentationResult
}

public struct SegmentationResult {
    public let masks: [Mask]

    public struct Mask {
        public let label: String
        public let score: Float
        public let pixelMask: CGImage
    }
}
```

#### Instance Segmentation

```swift
public struct InstanceSegmentationModel: MLModelProtocol {
    public func segment(_ image: CGImage) async throws -> [InstanceMask]
}

public struct InstanceMask {
    public let label: String
    public let score: Float
    public let box: CGRect
    public let mask: CGImage
}
```

#### Panoptic Segmentation

```swift
public struct PanopticSegmentationModel: MLModelProtocol {
    public func segment(_ image: CGImage) async throws -> PanopticSegmentationResult
}

public struct PanopticSegmentationResult {
    public let segments: [PanopticSegment]
    public let segmentationMap: CGImage

    public struct PanopticSegment {
        public let id: Int
        public let label: String
        public let score: Float
        public let isStuff: Bool // true for stuff classes, false for things
    }
}
```

#### Depth Estimation

```swift
public struct DepthEstimationModel: MLModelProtocol {
    public func estimate(_ image: CGImage) async throws -> DepthMap
}

public struct DepthMap {
    public let depthImage: CGImage
    public let depthValues: [[Float]]
    public let minDepth: Float
    public let maxDepth: Float
}
```

#### Image-to-Text (Image Captioning)

```swift
public struct ImageToTextModel: MLModelProtocol {
    public func caption(
        _ image: CGImage,
        maxLength: Int = 50
    ) async throws -> String

    public func captionBeamSearch(
        _ image: CGImage,
        maxLength: Int = 50,
        numBeams: Int = 5
    ) async throws -> [CaptionResult]
}

public struct CaptionResult {
    public let text: String
    public let score: Float
}
```

#### Optical Character Recognition (OCR)

```swift
public struct OCRModel: MLModelProtocol {
    public func recognize(_ image: CGImage) async throws -> OCRResult
}

public struct OCRResult {
    public let text: String
    public let words: [OCRWord]
    public let lines: [OCRLine]
}

public struct OCRWord {
    public let text: String
    public let boundingBox: CGRect
    public let confidence: Float
}

public struct OCRLine {
    public let text: String
    public let boundingBox: CGRect
    public let words: [OCRWord]
}
```

#### Pose Estimation / Keypoint Detection

```swift
public struct PoseEstimationModel: MLModelProtocol {
    public func detect(_ image: CGImage) async throws -> [Pose]
}

public struct Pose {
    public let keypoints: [Keypoint]
    public let score: Float
    public let boundingBox: CGRect?
}

public struct Keypoint {
    public let name: String
    public let point: CGPoint
    public let confidence: Float
}
```

#### Face Detection

```swift
public struct FaceDetectionModel: MLModelProtocol {
    public func detect(_ image: CGImage) async throws -> [FaceDetection]
}

public struct FaceDetection {
    public let boundingBox: CGRect
    public let confidence: Float
    public let landmarks: [FaceLandmark]?
}

public struct FaceLandmark {
    public let type: LandmarkType
    public let point: CGPoint

    public enum LandmarkType {
        case leftEye, rightEye, nose, leftMouth, rightMouth
    }
}
```

#### Face Recognition

```swift
public struct FaceRecognitionModel: MLModelProtocol {
    public func encode(_ face: CGImage) async throws -> [Float]

    public func compare(
        face1: CGImage,
        face2: CGImage
    ) async throws -> Float // similarity score
}
```

#### Image Super Resolution

```swift
public struct ImageSuperResolutionModel: MLModelProtocol {
    public func upscale(
        _ image: CGImage,
        scale: Int = 4
    ) async throws -> CGImage
}
```

#### Image Denoising

```swift
public struct ImageDenoisingModel: MLModelProtocol {
    public func denoise(
        _ image: CGImage,
        strength: Float = 0.5
    ) async throws -> CGImage
}
```

#### Style Transfer

```swift
public struct StyleTransferModel: MLModelProtocol {
    public func transfer(
        content: CGImage,
        style: CGImage,
        strength: Float = 1.0
    ) async throws -> CGImage
}
```

#### Background Removal

```swift
public struct BackgroundRemovalModel: MLModelProtocol {
    public func remove(_ image: CGImage) async throws -> BackgroundRemovalResult
}

public struct BackgroundRemovalResult {
    public let foreground: CGImage
    public let mask: CGImage
    public let background: CGImage?
}
```

#### Table Detection

```swift
public struct TableDetectionModel: MLModelProtocol {
    public func detect(_ image: CGImage) async throws -> [TableDetection]
}

public struct TableDetection {
    public let boundingBox: CGRect
    public let confidence: Float
    public let rows: Int?
    public let columns: Int?
}
```

#### Video Classification

```swift
public struct VideoClassificationModel: MLModelProtocol {
    public func classify(_ videoURL: URL) async throws -> ClassificationResult

    public func classifyFrames(
        _ videoURL: URL,
        frameInterval: TimeInterval
    ) -> AsyncThrowingStream<(time: TimeInterval, result: ClassificationResult), Error>
}
```

#### Image Feature Extraction

```swift
public struct ImageFeatureExtractionModel: MLModelProtocol {
    public func extract(_ image: CGImage) async throws -> [Float]

    public func extractBatch(_ images: [CGImage]) async throws -> [[Float]]
}
```

### 3.3 Language Models

#### Text Classification

```swift
public struct TextClassificationModel: MLModelProtocol {
    public let config: LanguageConfig
    public let tokenizer: Tokenizer
    public let engine: any MLEngine

    public func classify(_ text: String) async throws -> ClassificationResult
}
```

#### Zero-Shot Classification

```swift
public struct ZeroShotClassificationModel: MLModelProtocol {
    public func classify(
        _ text: String,
        candidateLabels: [String],
        multiLabel: Bool = false
    ) async throws -> [ClassificationResult]
}
```

#### Text Generation

```swift
public struct TextGenerationModel: MLModelProtocol {
    public func generate(
        _ prompt: String,
        maxLength: Int = 50,
        temperature: Float = 1.0,
        topK: Int? = nil,
        topP: Float? = nil
    ) -> AsyncThrowingStream<String, Error>

    public func generateBatch(
        _ prompts: [String],
        maxLength: Int = 50,
        temperature: Float = 1.0
    ) async throws -> [String]
}
```

#### Question Answering

```swift
public struct QuestionAnsweringModel: MLModelProtocol {
    public func answer(
        question: String,
        context: String
    ) async throws -> QuestionAnsweringResult
}

public struct QuestionAnsweringResult {
    public let answer: String
    public let score: Float
    public let start: Int
    public let end: Int
}
```

#### Summarization

```swift
public struct SummarizationModel: MLModelProtocol {
    public func summarize(
        _ text: String,
        maxLength: Int? = nil,
        minLength: Int? = nil
    ) async throws -> String

    public func summarizeStream(
        _ text: String,
        maxLength: Int? = nil
    ) -> AsyncThrowingStream<String, Error>
}
```

#### Translation

```swift
public struct TranslationModel: MLModelProtocol {
    public let sourceLanguage: String
    public let targetLanguage: String

    public func translate(_ text: String) async throws -> String

    public func translateBatch(_ texts: [String]) async throws -> [String]

    public func translateStream(
        _ text: String
    ) -> AsyncThrowingStream<String, Error>
}
```

#### Fill Mask

```swift
public struct FillMaskModel: MLModelProtocol {
    public func fill(
        _ text: String,
        topK: Int = 5
    ) async throws -> [MaskPrediction]
}

public struct MaskPrediction {
    public let token: String
    public let score: Float
    public let sequence: String
}
```

#### Token Classification (NER)

```swift
public struct TokenClassificationModel: MLModelProtocol {
    public func classify(_ text: String) async throws -> [TokenClassification]
}

public struct TokenClassification {
    public let word: String
    public let entity: String
    public let score: Float
    public let start: Int
    public let end: Int
}
```

#### Sentence Similarity / Semantic Textual Similarity

```swift
public struct SentenceSimilarityModel: MLModelProtocol {
    public func similarity(
        _ sentence1: String,
        _ sentence2: String
    ) async throws -> Float

    public func encode(_ text: String) async throws -> [Float]

    public func encodeBatch(_ texts: [String]) async throws -> [[Float]]
}
```

#### Text Feature Extraction / Embeddings

```swift
public struct TextFeatureExtractionModel: MLModelProtocol {
    public func extract(_ text: String) async throws -> [Float]

    public func extractBatch(_ texts: [String]) async throws -> [[Float]]

    /// Mean pooling
    public var poolingStrategy: PoolingStrategy { get set }
}

public enum PoolingStrategy {
    case mean
    case cls
    case max
}
```

#### Conversational (Chatbot)

```swift
public struct ConversationalModel: MLModelProtocol {
    public func chat(
        _ message: String,
        conversationHistory: inout [ConversationTurn]
    ) async throws -> String

    public func chatStream(
        _ message: String,
        conversationHistory: inout [ConversationTurn]
    ) -> AsyncThrowingStream<String, Error>
}

public struct ConversationTurn {
    public let role: Role
    public let content: String

    public enum Role {
        case user
        case assistant
        case system
    }
}
```

### 3.4 Audio Models

#### Automatic Speech Recognition

```swift
public struct ASRModel: MLModelProtocol {
    public func transcribe(
        _ audio: Data,
        language: String? = nil
    ) async throws -> TranscriptionResult

    public func transcribeStream(
        _ audio: AsyncStream<Data>,
        language: String? = nil
    ) -> AsyncThrowingStream<TranscriptionSegment, Error>
}

public struct TranscriptionResult {
    public let text: String
    public let segments: [TranscriptionSegment]
    public let language: String?
}

public struct TranscriptionSegment {
    public let text: String
    public let start: TimeInterval
    public let end: TimeInterval
    public let confidence: Float
}
```

#### Audio Classification

```swift
public struct AudioClassificationModel: MLModelProtocol {
    public func classify(_ audio: Data) async throws -> ClassificationResult

    public func classifySegments(
        _ audio: Data,
        segmentDuration: TimeInterval
    ) async throws -> [(time: TimeInterval, result: ClassificationResult)]
}
```

#### Zero-Shot Audio Classification

```swift
public struct ZeroShotAudioClassificationModel: MLModelProtocol {
    public func classify(
        _ audio: Data,
        candidateLabels: [String]
    ) async throws -> [ClassificationResult]
}
```

#### Text-to-Speech

```swift
public struct TTSModel: MLModelProtocol {
    public func synthesize(
        _ text: String,
        speaker: String? = nil,
        speed: Float = 1.0,
        pitch: Float = 1.0
    ) async throws -> Data // Audio data

    public func synthesizeStream(
        _ text: String,
        speaker: String? = nil
    ) -> AsyncThrowingStream<Data, Error>
}
```

#### Text-to-Audio / Music Generation

```swift
public struct TextToAudioModel: MLModelProtocol {
    public func generate(
        _ prompt: String,
        duration: TimeInterval? = nil
    ) async throws -> Data

    public func generateStream(
        _ prompt: String,
        duration: TimeInterval? = nil
    ) -> AsyncThrowingStream<Data, Error>
}
```

#### Audio-to-Audio

```swift
public struct AudioToAudioModel: MLModelProtocol {
    public func process(
        _ audio: Data,
        task: AudioTask
    ) async throws -> Data
}

public enum AudioTask {
    case denoise
    case enhance
    case separate(instrument: String)
    case normalize
}
```

#### Voice Conversion

```swift
public struct VoiceConversionModel: MLModelProtocol {
    public func convert(
        _ audio: Data,
        targetSpeaker: String
    ) async throws -> Data
}
```

#### Speaker Diarization

```swift
public struct SpeakerDiarizationModel: MLModelProtocol {
    public func diarize(_ audio: Data) async throws -> [SpeakerSegment]
}

public struct SpeakerSegment {
    public let speaker: String
    public let start: TimeInterval
    public let end: TimeInterval
    public let confidence: Float
}
```

#### Audio Feature Extraction

```swift
public struct AudioFeatureExtractionModel: MLModelProtocol {
    public func extract(_ audio: Data) async throws -> [Float]

    public func extractBatch(_ audios: [Data]) async throws -> [[Float]]
}
```

### 3.5 Multimodal Models

#### Image-Text Models (CLIP)

```swift
public struct ImageTextModel: MLModelProtocol {
    /// 画像とテキストの類似度計算
    public func similarity(
        image: CGImage,
        texts: [String]
    ) async throws -> [Float]

    /// 画像の埋め込みベクトル取得
    public func encodeImage(_ image: CGImage) async throws -> [Float]

    /// テキストの埋め込みベクトル取得
    public func encodeText(_ text: String) async throws -> [Float]
}
```

#### Visual Question Answering (VQA)

```swift
public struct VisualQuestionAnsweringModel: MLModelProtocol {
    public func answer(
        question: String,
        image: CGImage
    ) async throws -> VQAResult
}

public struct VQAResult {
    public let answer: String
    public let score: Float
    public let alternatives: [(answer: String, score: Float)]?
}
```

#### Document Question Answering

```swift
public struct DocumentQuestionAnsweringModel: MLModelProtocol {
    public func answer(
        question: String,
        document: CGImage
    ) async throws -> DocumentQAResult
}

public struct DocumentQAResult {
    public let answer: String
    public let score: Float
    public let boundingBox: CGRect?
}
```

#### Text-to-Video

```swift
public struct TextToVideoModel: MLModelProtocol {
    public func generate(
        _ prompt: String,
        numFrames: Int = 16,
        fps: Int = 8,
        guidanceScale: Float = 7.5
    ) async throws -> VideoResult

    public func generateStream(
        _ prompt: String,
        numFrames: Int = 16,
        fps: Int = 8
    ) -> AsyncThrowingStream<VideoGenerationProgress, Error>
}

public struct VideoResult {
    public let url: URL
    public let frames: [CGImage]
    public let duration: TimeInterval
}

public struct VideoGenerationProgress {
    public let currentFrame: Int
    public let totalFrames: Int
    public let previewFrame: CGImage?
}
```

#### Video-to-Text (Video Captioning)

```swift
public struct VideoToTextModel: MLModelProtocol {
    public func caption(
        _ videoURL: URL,
        maxLength: Int = 100
    ) async throws -> String

    public func captionWithTimestamps(
        _ videoURL: URL
    ) async throws -> [TimestampedCaption]
}

public struct TimestampedCaption {
    public let text: String
    public let start: TimeInterval
    public let end: TimeInterval
}
```

#### Audio-Visual Models

```swift
public struct AudioVisualModel: MLModelProtocol {
    public func process(
        audio: Data,
        video: URL
    ) async throws -> AudioVisualResult
}

public struct AudioVisualResult {
    public let transcript: String
    public let visualEvents: [VisualEvent]
    public let alignment: [(audio: TimeInterval, visual: TimeInterval)]
}

public struct VisualEvent {
    public let description: String
    public let timestamp: TimeInterval
    public let frame: CGImage
}
```

---

## 4. Pipeline Layer (MLModel.Pipelines)

### 4.1 Pipeline Protocol

```swift
public protocol Pipeline {
    associatedtype Input
    associatedtype Output

    /// 推論実行（Python風の __call__ メソッド）
    func callAsFunction(_ input: Input) async throws -> Output
}
```

### 4.2 Task-Specific Pipelines

#### Factory Method

```swift
public enum Pipeline {
    // MARK: - NLP Pipelines

    /// テキスト分類
    public static func textClassification(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> TextClassificationPipeline

    /// ゼロショットテキスト分類
    public static func zeroShotClassification(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ZeroShotClassificationPipeline

    /// テキスト生成
    public static func textGeneration(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> TextGenerationPipeline

    /// 質問応答
    public static func questionAnswering(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> QuestionAnsweringPipeline

    /// 要約
    public static func summarization(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> SummarizationPipeline

    /// 翻訳
    public static func translation(
        model: String,
        sourceLanguage: String,
        targetLanguage: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> TranslationPipeline

    /// マスク埋め
    public static func fillMask(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> FillMaskPipeline

    /// 固有表現抽出
    public static func tokenClassification(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> TokenClassificationPipeline

    /// 文類似度
    public static func sentenceSimilarity(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> SentenceSimilarityPipeline

    /// テキスト特徴抽出
    public static func textFeatureExtraction(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> TextFeatureExtractionPipeline

    /// 会話
    public static func conversational(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ConversationalPipeline

    // MARK: - Vision Pipelines

    /// 画像分類
    public static func imageClassification(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ImageClassificationPipeline

    /// ゼロショット画像分類
    public static func zeroShotImageClassification(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ZeroShotImageClassificationPipeline

    /// 物体検出
    public static func objectDetection(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ObjectDetectionPipeline

    /// ゼロショット物体検出
    public static func zeroShotObjectDetection(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ZeroShotObjectDetectionPipeline

    /// 画像セグメンテーション
    public static func imageSegmentation(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ImageSegmentationPipeline

    /// インスタンスセグメンテーション
    public static func instanceSegmentation(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> InstanceSegmentationPipeline

    /// パノプティックセグメンテーション
    public static func panopticSegmentation(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> PanopticSegmentationPipeline

    /// 深度推定
    public static func depthEstimation(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> DepthEstimationPipeline

    /// 画像からテキスト（キャプション生成）
    public static func imageToText(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ImageToTextPipeline

    /// OCR
    public static func opticalCharacterRecognition(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> OCRPipeline

    /// ポーズ推定
    public static func poseEstimation(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> PoseEstimationPipeline

    /// 顔検出
    public static func faceDetection(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> FaceDetectionPipeline

    /// 顔認識
    public static func faceRecognition(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> FaceRecognitionPipeline

    /// 超解像
    public static func imageSuperResolution(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ImageSuperResolutionPipeline

    /// ノイズ除去
    public static func imageDenoising(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ImageDenoisingPipeline

    /// スタイル変換
    public static func styleTransfer(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> StyleTransferPipeline

    /// 背景除去
    public static func backgroundRemoval(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> BackgroundRemovalPipeline

    /// テーブル検出
    public static func tableDetection(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> TableDetectionPipeline

    /// 動画分類
    public static func videoClassification(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> VideoClassificationPipeline

    /// 画像特徴抽出
    public static func imageFeatureExtraction(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ImageFeatureExtractionPipeline

    // MARK: - Audio Pipelines

    /// 音声認識
    public static func automaticSpeechRecognition(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ASRPipeline

    /// 音声分類
    public static func audioClassification(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> AudioClassificationPipeline

    /// ゼロショット音声分類
    public static func zeroShotAudioClassification(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ZeroShotAudioClassificationPipeline

    /// テキスト音声合成
    public static func textToSpeech(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> TTSPipeline

    /// テキストからオーディオ
    public static func textToAudio(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> TextToAudioPipeline

    /// オーディオからオーディオ
    public static func audioToAudio(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> AudioToAudioPipeline

    /// 声質変換
    public static func voiceConversion(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> VoiceConversionPipeline

    /// 話者識別
    public static func speakerDiarization(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> SpeakerDiarizationPipeline

    /// 音声特徴抽出
    public static func audioFeatureExtraction(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> AudioFeatureExtractionPipeline

    // MARK: - Multimodal Pipelines

    /// 画像テキストモデル（CLIP）
    public static func imageText(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ImageTextPipeline

    /// ビジュアル質問応答
    public static func visualQuestionAnswering(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> VisualQuestionAnsweringPipeline

    /// ドキュメント質問応答
    public static func documentQuestionAnswering(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> DocumentQuestionAnsweringPipeline

    /// テキストから動画
    public static func textToVideo(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> TextToVideoPipeline

    /// 動画からテキスト
    public static func videoToText(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> VideoToTextPipeline

    /// 音声ビジュアルモデル
    public static func audioVisual(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> AudioVisualPipeline
}
```

#### Pipeline Implementations

```swift
public struct TextClassificationPipeline: Pipeline {
    private let model: TextClassificationModel
    private let tokenizer: Tokenizer

    public func callAsFunction(_ input: String) async throws -> ClassificationResult {
        // 1. トークン化
        let tokens = try tokenizer.encode(input)

        // 2. モデル推論
        let output = try await model.engine.predict(tokens)

        // 3. 後処理
        return try postProcess(output)
    }

    public func callAsFunction(_ inputs: [String]) async throws -> [ClassificationResult] {
        // バッチ処理
        let tokensBatch = try inputs.map { try tokenizer.encode($0) }
        let outputs = try await model.engine.predict(batch: tokensBatch)
        return try outputs.map { try postProcess($0) }
    }
}
```

### 4.3 Preprocessing & Postprocessing

各パイプラインは入力の前処理と出力の後処理を自動化。

```swift
protocol Preprocessor {
    associatedtype Input
    associatedtype Output

    func preprocess(_ input: Input) throws -> Output
}

protocol Postprocessor {
    associatedtype Input
    associatedtype Output

    func postprocess(_ input: Input) throws -> Output
}
```

---

## 5. Diffusion Models (MLModel.Diffusers)

### 5.1 Stable Diffusion Pipeline

```swift
public struct StableDiffusionPipeline {
    public let unet: UNetModel
    public let vae: VAEModel
    public let textEncoder: TextEncoderModel
    public let scheduler: any Scheduler
    public let tokenizer: Tokenizer

    /// モデルロード
    public static func fromPretrained(
        _ modelID: String,
        revision: String? = nil,
        engine: EngineType = .coreml,
        scheduler: SchedulerType = .pndm
    ) async throws -> StableDiffusionPipeline

    /// 画像生成
    public func callAsFunction(
        _ prompt: String,
        negativePrompt: String? = nil,
        numInferenceSteps: Int = 50,
        guidanceScale: Float = 7.5,
        seed: Int? = nil
    ) async throws -> GeneratedImage

    /// プログレス付き生成
    public func generate(
        _ prompt: String,
        negativePrompt: String? = nil,
        numInferenceSteps: Int = 50,
        guidanceScale: Float = 7.5,
        seed: Int? = nil
    ) -> AsyncThrowingStream<GenerationProgress, Error>
}

public struct GeneratedImage {
    public let image: CGImage
    public let seed: Int
    public let numInferenceSteps: Int
}

public struct GenerationProgress {
    public let step: Int
    public let totalSteps: Int
    public let image: CGImage?
}
```

### 5.2 Scheduler Protocol

```swift
public protocol Scheduler {
    var numTrainTimesteps: Int { get }
    var numInferenceSteps: Int { get set }

    /// ノイズ除去ステップ
    func step(
        modelOutput: MLXArray,
        timestep: Int,
        sample: MLXArray
    ) throws -> MLXArray

    /// タイムステップ設定
    func setTimesteps(_ numInferenceSteps: Int)

    /// ノイズ追加
    func addNoise(
        originalSamples: MLXArray,
        noise: MLXArray,
        timesteps: [Int]
    ) throws -> MLXArray
}
```

### 5.3 Scheduler Implementations

```swift
public struct PNDMScheduler: Scheduler {
    // Pseudo Numerical methods for Diffusion Models
}

public struct DDIMScheduler: Scheduler {
    // Denoising Diffusion Implicit Models
}

public struct DDPMScheduler: Scheduler {
    // Denoising Diffusion Probabilistic Models
}

public struct EulerDiscreteScheduler: Scheduler {
    // Euler method
}

public struct DPMSolverMultistepScheduler: Scheduler {
    // DPM-Solver++
}
```

### 5.4 Image-to-Image Pipeline

```swift
public struct StableDiffusionImg2ImgPipeline {
    public func callAsFunction(
        _ prompt: String,
        image: CGImage,
        strength: Float = 0.8,
        guidanceScale: Float = 7.5,
        numInferenceSteps: Int = 50,
        seed: Int? = nil
    ) async throws -> GeneratedImage

    public func generateStream(
        _ prompt: String,
        image: CGImage,
        strength: Float = 0.8,
        guidanceScale: Float = 7.5,
        numInferenceSteps: Int = 50
    ) -> AsyncThrowingStream<GenerationProgress, Error>
}
```

### 5.5 Inpainting Pipeline

```swift
public struct StableDiffusionInpaintPipeline {
    public func callAsFunction(
        _ prompt: String,
        image: CGImage,
        mask: CGImage,
        guidanceScale: Float = 7.5,
        numInferenceSteps: Int = 50,
        seed: Int? = nil
    ) async throws -> GeneratedImage

    public func generateStream(
        _ prompt: String,
        image: CGImage,
        mask: CGImage,
        guidanceScale: Float = 7.5,
        numInferenceSteps: Int = 50
    ) -> AsyncThrowingStream<GenerationProgress, Error>
}
```

### 5.6 ControlNet Pipeline

```swift
public struct StableDiffusionControlNetPipeline {
    public let controlnetConditioningScale: Float

    public func callAsFunction(
        _ prompt: String,
        controlImage: CGImage,
        guidanceScale: Float = 7.5,
        numInferenceSteps: Int = 50,
        seed: Int? = nil
    ) async throws -> GeneratedImage

    public func generateStream(
        _ prompt: String,
        controlImage: CGImage,
        guidanceScale: Float = 7.5,
        numInferenceSteps: Int = 50
    ) -> AsyncThrowingStream<GenerationProgress, Error>
}
```

### 5.7 Depth-to-Image Pipeline

```swift
public struct StableDiffusionDepth2ImgPipeline {
    public func callAsFunction(
        _ prompt: String,
        image: CGImage,
        strength: Float = 0.8,
        guidanceScale: Float = 7.5,
        numInferenceSteps: Int = 50
    ) async throws -> GeneratedImage
}
```

### 5.8 Upscaling Pipeline

```swift
public struct StableDiffusionUpscalePipeline {
    public let upscaleFactor: Int

    public func callAsFunction(
        _ prompt: String,
        image: CGImage,
        guidanceScale: Float = 7.5,
        numInferenceSteps: Int = 75
    ) async throws -> GeneratedImage
}
```

### 5.9 Video Generation Pipeline

```swift
public struct TextToVideoPipeline {
    public func callAsFunction(
        _ prompt: String,
        numFrames: Int = 16,
        numInferenceSteps: Int = 50,
        guidanceScale: Float = 7.5,
        fps: Int = 8,
        seed: Int? = nil
    ) async throws -> VideoResult

    public func generateStream(
        _ prompt: String,
        numFrames: Int = 16,
        numInferenceSteps: Int = 50,
        fps: Int = 8
    ) -> AsyncThrowingStream<VideoGenerationProgress, Error>
}
```

### 5.10 Image Editing Pipeline

```swift
public struct InstructPix2PixPipeline {
    public func callAsFunction(
        _ instruction: String,
        image: CGImage,
        imageGuidanceScale: Float = 1.5,
        guidanceScale: Float = 7.5,
        numInferenceSteps: Int = 50
    ) async throws -> GeneratedImage
}
```

---

## 6. Utils Layer (MLModel.Utils)

### 6.1 Tokenizer

```swift
public protocol Tokenizer {
    /// テキストをトークンIDに変換
    func encode(
        _ text: String,
        addSpecialTokens: Bool,
        maxLength: Int?,
        padding: PaddingStrategy,
        truncation: TruncationStrategy
    ) throws -> EncodedInput

    /// トークンIDをテキストに変換
    func decode(
        _ tokenIDs: [Int],
        skipSpecialTokens: Bool
    ) -> String

    /// バッチエンコード
    func encodeBatch(
        _ texts: [String],
        addSpecialTokens: Bool,
        maxLength: Int?,
        padding: PaddingStrategy,
        truncation: TruncationStrategy
    ) throws -> [EncodedInput]
}

public struct EncodedInput {
    public let inputIDs: [Int]
    public let attentionMask: [Int]
    public let tokenTypeIDs: [Int]?
}

public enum PaddingStrategy {
    case none
    case longest
    case maxLength
}

public enum TruncationStrategy {
    case none
    case longestFirst
    case onlyFirst
    case onlySecond
}
```

#### Tokenizer Implementations

```swift
/// BPE Tokenizer (GPT系)
public class BPETokenizer: Tokenizer { }

/// WordPiece Tokenizer (BERT系)
public class WordPieceTokenizer: Tokenizer { }

/// SentencePiece Tokenizer (T5, LLaMA系)
public class SentencePieceTokenizer: Tokenizer { }
```

### 6.2 Image Processor

```swift
public struct ImageProcessor {
    public let targetSize: CGSize
    public let normalize: Bool
    public let mean: [Float]
    public let std: [Float]

    /// 画像を前処理
    public func process(_ image: CGImage) throws -> MLMultiArray

    /// バッチ処理
    public func process(_ images: [CGImage]) throws -> MLMultiArray

    /// Vision framework統合
    public func createVisionRequest() -> VNRequest
}
```

### 6.3 Audio Processor

```swift
public struct AudioProcessor {
    public let sampleRate: Int
    public let numChannels: Int

    /// 音声データを前処理
    public func process(_ audioData: Data) throws -> MLMultiArray

    /// メルスペクトログラム変換
    public func toMelSpectrogram(
        _ audioData: Data,
        nMels: Int,
        nFFT: Int
    ) throws -> MLMultiArray
}
```

### 6.4 Tensor Operations

```swift
public enum TensorOps {
    /// MLMultiArray ↔ MLXArray 変換
    public static func toMLXArray(_ multiArray: MLMultiArray) -> MLXArray
    public static func toMLMultiArray(_ mlxArray: MLXArray) -> MLMultiArray

    /// CGImage ↔ Tensor 変換
    public static func imageToTensor(_ image: CGImage) -> MLXArray
    public static func tensorToImage(_ tensor: MLXArray) -> CGImage

    /// 正規化
    public static func normalize(
        _ tensor: MLXArray,
        mean: [Float],
        std: [Float]
    ) -> MLXArray
}
```

---

## 7. 使用例

### 7.1 テキスト分類

```swift
import MLModel

// シンプルな使用例
let classifier = try await Pipeline.textClassification(
    model: "distilbert-base-uncased-finetuned-sst-2-english"
)

let result = try await classifier("I absolutely love this product!")
print(result.label)  // "POSITIVE"
print(result.score)  // 0.9998

// バッチ処理
let reviews = [
    "Great product!",
    "Terrible quality",
    "It's okay"
]
let results = try await classifier(reviews)
for (review, result) in zip(reviews, results) {
    print("\(review): \(result.label) (\(result.score))")
}
```

### 7.2 画像分類

```swift
import MLModel
import AppKit

let classifier = try await Pipeline.imageClassification(
    model: "apple/mobilenet-v3-small"
)

guard let image = NSImage(contentsOfFile: "cat.jpg")?.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fatalError("Failed to load image")
}

let result = try await classifier(image)
print(result.label)  // "tabby cat"
print(result.score)  // 0.89
```

### 7.3 物体検出

```swift
import MLModel

let detector = try await Pipeline.objectDetection(
    model: "facebook/detr-resnet-50"
)

let detections = try await detector(image)
for detection in detections {
    print("\(detection.label): \(detection.score)")
    print("Box: \(detection.box)")
}
```

### 7.4 テキスト生成（ストリーミング）

```swift
import MLModel

let generator = try await Pipeline.textGeneration(
    model: "gpt2",
    engine: .mlx
)

let prompt = "Once upon a time"
for try await token in generator(prompt, maxLength: 100) {
    print(token, terminator: "")
}
```

### 7.5 Stable Diffusion画像生成

```swift
import MLModel

let pipeline = try await StableDiffusionPipeline.fromPretrained(
    "stabilityai/stable-diffusion-2-1",
    engine: .coreml
)

// シンプルな生成
let result = try await pipeline(
    "a photograph of an astronaut riding a horse",
    numInferenceSteps: 30,
    guidanceScale: 7.5
)

// 画像を保存
let imageRep = NSBitmapImageRep(cgImage: result.image)
let pngData = imageRep.representation(using: .png, properties: [:])
try pngData?.write(to: URL(fileURLWithPath: "output.png"))

// プログレス付き生成
for try await progress in pipeline.generate(
    "a beautiful sunset over mountains",
    numInferenceSteps: 50
) {
    print("Step \(progress.step)/\(progress.totalSteps)")
    if let intermediateImage = progress.image {
        // 中間画像を表示
    }
}
```

### 7.6 音声認識

```swift
import MLModel

let asr = try await Pipeline.automaticSpeechRecognition(
    model: "openai/whisper-base"
)

let audioData = try Data(contentsOf: URL(fileURLWithPath: "audio.wav"))
let result = try await asr(audioData, language: "ja")

print(result.text)
for segment in result.segments {
    print("[\(segment.start)s - \(segment.end)s]: \(segment.text)")
}
```

### 7.7 CLIP (画像-テキストマッチング)

```swift
import MLModel

let clip = try await ImageTextModel.fromPretrained(
    "openai/clip-vit-base-patch32"
)

let image = // ... load image
let texts = [
    "a photo of a cat",
    "a photo of a dog",
    "a photo of a bird"
]

let similarities = try await clip.similarity(image: image, texts: texts)
let bestMatch = texts[similarities.indices.max(by: { similarities[$0] < similarities[$1] })!]
print("Best match: \(bestMatch)")
```

### 7.8 質問応答

```swift
import MLModel

let qa = try await Pipeline.questionAnswering(
    model: "distilbert-base-cased-distilled-squad"
)

let context = """
The Amazon rainforest is a moist broadleaf tropical rainforest in the Amazon biome that covers most of the Amazon basin of South America.
This basin encompasses 7,000,000 km2, of which 5,500,000 km2 are covered by the rainforest.
"""

let result = try await qa.answer(
    question: "How large is the Amazon rainforest?",
    context: context
)

print(result.answer)  // "7,000,000 km2"
print(result.score)   // 0.95
```

### 7.9 要約

```swift
import MLModel

let summarizer = try await Pipeline.summarization(
    model: "facebook/bart-large-cnn"
)

let article = """
Long article text here...
"""

let summary = try await summarizer.summarize(
    article,
    maxLength: 100,
    minLength: 30
)

print(summary)
```

### 7.10 翻訳

```swift
import MLModel

let translator = try await Pipeline.translation(
    model: "Helsinki-NLP/opus-mt-en-ja",
    sourceLanguage: "en",
    targetLanguage: "ja"
)

let translated = try await translator.translate("Hello, how are you?")
print(translated)  // "こんにちは、お元気ですか？"

// バッチ翻訳
let texts = ["Good morning", "Good night", "Thank you"]
let translations = try await translator.translateBatch(texts)
```

### 7.11 ゼロショット分類

```swift
import MLModel

let classifier = try await Pipeline.zeroShotClassification(
    model: "facebook/bart-large-mnli"
)

let text = "I love playing basketball and football"
let candidateLabels = ["sports", "politics", "technology", "entertainment"]

let results = try await classifier.classify(
    text,
    candidateLabels: candidateLabels
)

for result in results {
    print("\(result.label): \(result.score)")
}
// sports: 0.95
// entertainment: 0.03
// technology: 0.01
// politics: 0.01
```

### 7.12 深度推定

```swift
import MLModel

let depthEstimator = try await Pipeline.depthEstimation(
    model: "Intel/dpt-large"
)

let depthMap = try await depthEstimator.estimate(image)

// 深度マップを保存
let depthImageRep = NSBitmapImageRep(cgImage: depthMap.depthImage)
let depthData = depthImageRep.representation(using: .png, properties: [:])
try depthData?.write(to: URL(fileURLWithPath: "depth.png"))

print("Min depth: \(depthMap.minDepth), Max depth: \(depthMap.maxDepth)")
```

### 7.13 OCR (文字認識)

```swift
import MLModel

let ocr = try await Pipeline.opticalCharacterRecognition(
    model: "microsoft/trocr-base-handwritten"
)

let result = try await ocr.recognize(documentImage)

print("Full text: \(result.text)")

for line in result.lines {
    print("Line: \(line.text) at \(line.boundingBox)")
}
```

### 7.14 ポーズ推定

```swift
import MLModel

let poseEstimator = try await Pipeline.poseEstimation(
    model: "google/movenet-multipose"
)

let poses = try await poseEstimator.detect(image)

for (index, pose) in poses.enumerated() {
    print("Person \(index + 1):")
    for keypoint in pose.keypoints {
        print("  \(keypoint.name): \(keypoint.point), confidence: \(keypoint.confidence)")
    }
}
```

### 7.15 背景除去

```swift
import MLModel

let bgRemover = try await Pipeline.backgroundRemoval(
    model: "briaai/RMBG-1.4"
)

let result = try await bgRemover.remove(image)

// 前景のみの画像を保存
let foregroundRep = NSBitmapImageRep(cgImage: result.foreground)
let pngData = foregroundRep.representation(using: .png, properties: [:])
try pngData?.write(to: URL(fileURLWithPath: "foreground.png"))

// マスクを保存
let maskRep = NSBitmapImageRep(cgImage: result.mask)
let maskData = maskRep.representation(using: .png, properties: [:])
try maskData?.write(to: URL(fileURLWithPath: "mask.png"))
```

### 7.16 ControlNet (精密な画像生成)

```swift
import MLModel

let controlnet = try await StableDiffusionControlNetPipeline.fromPretrained(
    "lllyasviel/sd-controlnet-canny"
)

// Canny edge検出された画像を使用
let edgeImage = // ... Canny edgeで処理した画像

let result = try await controlnet(
    "a professional photograph of a cat",
    controlImage: edgeImage,
    guidanceScale: 7.5,
    numInferenceSteps: 30
)

// 結果を保存
let imageRep = NSBitmapImageRep(cgImage: result.image)
let pngData = imageRep.representation(using: .png, properties: [:])
try pngData?.write(to: URL(fileURLWithPath: "controlnet_output.png"))
```

### 7.17 Visual Question Answering

```swift
import MLModel

let vqa = try await Pipeline.visualQuestionAnswering(
    model: "dandelin/vilt-b32-finetuned-vqa"
)

let result = try await vqa.answer(
    question: "What color is the car?",
    image: image
)

print("Answer: \(result.answer)")
print("Confidence: \(result.score)")

if let alternatives = result.alternatives {
    print("Other possible answers:")
    for (answer, score) in alternatives.prefix(3) {
        print("  \(answer): \(score)")
    }
}
```

### 7.18 文類似度 / Embeddings

```swift
import MLModel

let similarity = try await Pipeline.sentenceSimilarity(
    model: "sentence-transformers/all-MiniLM-L6-v2"
)

// 2つの文の類似度を計算
let score = try await similarity.similarity(
    "I love machine learning",
    "Machine learning is great"
)
print("Similarity: \(score)")  // 0.85

// 埋め込みベクトルを取得してカスタム処理
let embedding = try await similarity.encode("This is a test sentence")
print("Embedding dimension: \(embedding.count)")  // 384

// バッチ処理で効率的にエンコード
let sentences = [
    "The cat sits on the mat",
    "A dog plays in the park",
    "Machine learning is fascinating"
]
let embeddings = try await similarity.encodeBatch(sentences)
```

### 7.19 カスタム設定

```swift
import MLModel

// エンジン指定
let classifier = try await Pipeline.textClassification(
    model: "bert-base-uncased",
    engine: .coreml(.cpuAndNeuralEngine)
)

// リビジョン指定
let model = try await TextClassificationModel.fromPretrained(
    "distilbert-base-uncased",
    revision: "main"
)

// ローカルモデル使用
let localModel = try await TextClassificationModel.fromPretrained(
    "file:///path/to/model"
)
```

---

## 8. モデルフォーマット仕様

### 8.1 ディレクトリ構造

```
model_name/
├── config.json              # モデル設定
├── model.mlpackage/         # CoreMLモデル（オプション）
├── model.safetensors        # MLXモデル（オプション）
├── tokenizer.json           # トークナイザー設定
├── tokenizer_config.json    # トークナイザー追加設定
├── special_tokens_map.json  # 特殊トークン
├── vocab.json              # 語彙（BPE）
├── merges.txt              # BPEマージルール
└── preprocessor_config.json # 前処理設定
```

### 8.2 config.json仕様

```json
{
  "model_type": "bert",
  "architectures": ["BertForSequenceClassification"],
  "task": "text-classification",
  "num_labels": 2,
  "id2label": {
    "0": "NEGATIVE",
    "1": "POSITIVE"
  },
  "label2id": {
    "NEGATIVE": 0,
    "POSITIVE": 1
  },
  "hidden_size": 768,
  "num_attention_heads": 12,
  "num_hidden_layers": 12,
  "vocab_size": 30522,
  "max_position_embeddings": 512
}
```

### 8.3 preprocessor_config.json

```json
{
  "do_normalize": true,
  "do_resize": true,
  "image_mean": [0.485, 0.456, 0.406],
  "image_std": [0.229, 0.224, 0.225],
  "size": {
    "height": 224,
    "width": 224
  },
  "resample": 2,
  "crop_size": {
    "height": 224,
    "width": 224
  }
}
```

---

## 9. パッケージ構成

### 9.1 Swift Package Manager

```swift
// Package.swift
let package = Package(
    name: "MLModel",
    platforms: [
        .macOS(.v13),
        .iOS(.v16),
        .tvOS(.v16),
        .watchOS(.v9)
    ],
    products: [
        .library(name: "MLModel", targets: ["MLModel"]),
        .library(name: "MLModelDiffusers", targets: ["MLModelDiffusers"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.1.0"),
    ],
    targets: [
        // Core
        .target(
            name: "MLModelCore",
            dependencies: [],
            path: "Sources/Core"
        ),

        // Engines
        .target(
            name: "MLModelEngines",
            dependencies: ["MLModelCore", "MLX"],
            path: "Sources/Engines"
        ),

        // Utils
        .target(
            name: "MLModelUtils",
            dependencies: ["MLModelCore"],
            path: "Sources/Utils"
        ),

        // Models
        .target(
            name: "MLModelModels",
            dependencies: ["MLModelCore", "MLModelEngines", "MLModelUtils"],
            path: "Sources/Models"
        ),

        // Pipelines
        .target(
            name: "MLModelPipelines",
            dependencies: ["MLModelModels"],
            path: "Sources/Pipelines"
        ),

        // Main module
        .target(
            name: "MLModel",
            dependencies: [
                "MLModelCore",
                "MLModelEngines",
                "MLModelUtils",
                "MLModelModels",
                "MLModelPipelines"
            ],
            path: "Sources/MLModel"
        ),

        // Diffusers
        .target(
            name: "MLModelDiffusers",
            dependencies: ["MLModel"],
            path: "Sources/Diffusers"
        ),

        // Tests
        .testTarget(
            name: "MLModelTests",
            dependencies: ["MLModel"]
        ),
    ]
)
```

### 9.2 モジュール構成

```
MLModel (メインモジュール)
├── MLModelCore (基盤)
│   ├── ModelRepository
│   ├── ModelLoader
│   ├── Configuration
│   └── Cache
│
├── MLModelEngines (推論エンジン)
│   ├── CoreMLEngine
│   ├── MLXEngine
│   └── EngineProtocol
│
├── MLModelUtils (ユーティリティ)
│   ├── Tokenizer
│   ├── ImageProcessor
│   ├── AudioProcessor
│   └── TensorOps
│
├── MLModelModels (モデル実装)
│   ├── Vision
│   ├── Language
│   ├── Audio
│   └── Multimodal
│
├── MLModelPipelines (パイプライン)
│   └── TaskPipelines
│
└── MLModelDiffusers (拡散モデル)
    ├── StableDiffusion
    └── Schedulers
```

---

## 10. パフォーマンス最適化

### 10.1 メモリ管理

```swift
/// メモリキャッシュ戦略
public enum CacheStrategy {
    case none              // キャッシュなし
    case lru(maxSize: Int) // LRUキャッシュ
    case ttl(duration: TimeInterval) // TTLキャッシュ
}

/// モデルのメモリ最適化
public struct ModelMemoryConfig {
    /// モデルをメモリに保持するか
    public var keepInMemory: Bool = true

    /// 未使用時の自動アンロード時間（秒）
    public var autoUnloadAfter: TimeInterval? = 300

    /// 最大同時ロードモデル数
    public var maxConcurrentModels: Int = 3
}
```

### 10.2 バッチ処理最適化

```swift
/// 動的バッチング
public struct DynamicBatcher<Input, Output> {
    public let maxBatchSize: Int
    public let maxWaitTime: Duration

    public func process(
        _ input: Input,
        using processor: ([Input]) async throws -> [Output]
    ) async throws -> Output
}
```

### 10.3 量子化サポート

```swift
public enum Quantization {
    case none
    case float16
    case int8
    case int4
}

/// 量子化設定
public struct QuantizationConfig {
    public let quantization: Quantization
    public let calibrationData: [Any]?
}
```

---

## 11. エラーハンドリング

```swift
public enum MLModelError: Error, LocalizedError {
    // Download errors
    case downloadFailed(modelID: String, reason: String)
    case networkUnavailable
    case invalidModelID(String)

    // Loading errors
    case modelNotFound(String)
    case invalidModelFormat(String)
    case unsupportedModelType(String)
    case configurationError(String)

    // Inference errors
    case inferenceError(String)
    case invalidInput(String)
    case engineError(String)

    // Cache errors
    case cacheError(String)
    case diskSpaceInsufficient

    public var errorDescription: String? {
        switch self {
        case .downloadFailed(let id, let reason):
            return "Failed to download model '\(id)': \(reason)"
        case .networkUnavailable:
            return "Network is unavailable"
        case .invalidModelID(let id):
            return "Invalid model ID: '\(id)'"
        case .modelNotFound(let id):
            return "Model not found: '\(id)'"
        case .invalidModelFormat(let format):
            return "Invalid model format: '\(format)'"
        case .unsupportedModelType(let type):
            return "Unsupported model type: '\(type)'"
        case .configurationError(let msg):
            return "Configuration error: \(msg)"
        case .inferenceError(let msg):
            return "Inference error: \(msg)"
        case .invalidInput(let msg):
            return "Invalid input: \(msg)"
        case .engineError(let msg):
            return "Engine error: \(msg)"
        case .cacheError(let msg):
            return "Cache error: \(msg)"
        case .diskSpaceInsufficient:
            return "Insufficient disk space"
        }
    }
}
```

---

## 12. ロギングとデバッグ

```swift
/// ログレベル
public enum LogLevel {
    case debug
    case info
    case warning
    case error
}

/// ロガー設定
public class MLModelLogger {
    public static var logLevel: LogLevel = .info
    public static var handler: ((LogLevel, String) -> Void)?

    internal static func log(
        _ level: LogLevel,
        _ message: String,
        file: String = #file,
        line: Int = #line
    ) {
        guard level.rawValue >= logLevel.rawValue else { return }

        if let handler = handler {
            handler(level, message)
        } else {
            print("[\(level)] \(message)")
        }
    }
}

// 使用例
MLModelLogger.logLevel = .debug
MLModelLogger.handler = { level, message in
    // カスタムロギング処理
    os_log("%{public}@", log: .default, type: .info, message)
}
```

---

## 13. テスト戦略

### 13.1 ユニットテスト

```swift
import XCTest
@testable import MLModel

final class TokenizerTests: XCTestCase {
    func testBPEEncoding() async throws {
        let tokenizer = try await BPETokenizer.fromPretrained("gpt2")
        let encoded = try tokenizer.encode("Hello, world!")
        XCTAssertFalse(encoded.inputIDs.isEmpty)
    }

    func testDecoding() async throws {
        let tokenizer = try await BPETokenizer.fromPretrained("gpt2")
        let text = "Hello, world!"
        let encoded = try tokenizer.encode(text)
        let decoded = tokenizer.decode(encoded.inputIDs, skipSpecialTokens: true)
        XCTAssertEqual(decoded.trimmingCharacters(in: .whitespaces), text)
    }
}
```

### 13.2 統合テスト

```swift
final class PipelineIntegrationTests: XCTestCase {
    func testTextClassification() async throws {
        let classifier = try await Pipeline.textClassification(
            model: "distilbert-base-uncased-finetuned-sst-2-english"
        )

        let result = try await classifier("I love this!")
        XCTAssertEqual(result.label, "POSITIVE")
        XCTAssertGreaterThan(result.score, 0.9)
    }
}
```

### 13.3 パフォーマンステスト

```swift
final class PerformanceTests: XCTestCase {
    func testBatchInferencePerformance() async throws {
        let classifier = try await Pipeline.textClassification(
            model: "distilbert-base-uncased-finetuned-sst-2-english"
        )

        let inputs = Array(repeating: "Test input", count: 100)

        measure {
            _ = try? await classifier(inputs)
        }
    }
}
```

---

## 14. ドキュメント構成

```
docs/
├── README.md                 # クイックスタート
├── INSTALLATION.md           # インストール手順
├── PIPELINES.md             # パイプライン詳細
├── MODELS.md                # サポートモデル一覧
├── DIFFUSERS.md             # 拡散モデルガイド
├── CUSTOM_MODELS.md         # カスタムモデル追加
├── PERFORMANCE.md           # パフォーマンスガイド
├── API_REFERENCE.md         # API リファレンス
├── EXAMPLES.md              # 実用例集
└── MIGRATION.md             # 移行ガイド
```

---

## 15. ロードマップ

### Phase 1: Foundation (v0.1.0)
- [ ] Core architecture
- [ ] ModelRepository & Loader
- [ ] CoreML engine
- [ ] Basic pipelines (text-classification, image-classification)
- [ ] BPE Tokenizer

### Phase 2: Expansion (v0.2.0)
- [ ] MLX engine
- [ ] More pipelines (object-detection, text-generation)
- [ ] WordPiece & SentencePiece tokenizers
- [ ] Image & Audio processors
- [ ] Performance optimizations

### Phase 3: Diffusion Models (v0.3.0)
- [ ] Stable Diffusion pipeline
- [ ] Multiple schedulers
- [ ] Image-to-image
- [ ] Inpainting
- [ ] ControlNet support

### Phase 4: Advanced Features (v0.4.0)
- [ ] Quantization support
- [ ] Model conversion tools
- [ ] Custom model training support
- [ ] Distributed inference
- [ ] Mobile optimization

### Phase 5: Production Ready (v1.0.0)
- [ ] Full documentation
- [ ] Comprehensive tests
- [ ] Performance benchmarks
- [ ] Example applications
- [ ] Production-grade error handling

---

## 16. コントリビューション

### 16.1 モデル追加手順

1. `Sources/Models/` に新しいモデル実装を追加
2. `MLModelProtocol` に準拠
3. 対応するパイプラインを `Sources/Pipelines/` に追加
4. テストを追加
5. ドキュメントを更新

### 16.2 エンジン追加手順

1. `Sources/Engines/` に新しいエンジンを追加
2. `MLEngine` プロトコルに準拠
3. `EngineType` に新しいケースを追加
4. 統合テストを追加

---

## 17. ライセンスとクレジット

- ライセンス: Apache 2.0
- 参考: HuggingFace Transformers, HuggingFace Diffusers
- CoreML: Apple Inc.
- MLX: Apple Inc.

---

## まとめ

この仕様書は、Swift向けの統合機械学習フレームワーク「MLModel」の完全な設計を示しています。

**主要な特徴:**
1. **シンプルなAPI** - Pythonのtransformers/diffusersと同様の使いやすさ
2. **型安全** - Swiftの強力な型システムを活用
3. **Apple最適化** - CoreML、MLX、Neural Engineの活用
4. **自動化** - ダウンロード、キャッシング、前処理の自動化
5. **拡張可能** - モジュール設計により新しいモデルやエンジンの追加が容易

**次のステップ:**
1. プロジェクト構造の作成
2. Foundation Layerの実装
3. CoreML Engineの実装
4. 基本的なパイプラインの実装
5. テストとドキュメントの追加
