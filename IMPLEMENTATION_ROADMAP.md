# MLModel - 実装ロードマップ

## 現状分析

### ✅ 完成しているもの
- 包括的な仕様書（SPECIFICATION.md）
- 50以上のタスク定義
- アーキテクチャ設計
- API設計

### ❌ まだ存在しないもの
- プロジェクト構造
- Package.swift
- 実装コード
- テスト
- サンプルアプリケーション

---

## 実装開始前の準備

### 1. 開発環境要件

#### 必須
- **Xcode**: 15.0以降
- **Swift**: 5.9以降
- **macOS**: 13.0 (Ventura) 以降
- **Git**: バージョン管理

#### 推奨
- **Swift-format**: コードフォーマット
- **SwiftLint**: コード品質チェック
- **GitHub Actions**: CI/CD

#### 外部依存関係
```swift
dependencies: [
    // MLX Swift (Apple Silicon最適化)
    .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.1.0"),

    // (オプション) SwiftProtobuf - モデルフォーマット用
    .package(url: "https://github.com/apple/swift-protobuf", from: "1.25.0"),

    // (オプション) Async Algorithms
    .package(url: "https://github.com/apple/swift-async-algorithms", from: "1.0.0"),
]
```

### 2. プロジェクト構造の作成

```
MLModel/
├── Package.swift                    # Swift Package定義
├── README.md                        # プロジェクト概要
├── SPECIFICATION.md                 # 仕様書（既存）
├── LICENSE                          # ライセンス（既存）
├── .gitignore                       # Git除外設定（既存）
├── .github/
│   └── workflows/
│       ├── ci.yml                   # CI設定
│       └── release.yml              # リリース自動化
├── Sources/
│   ├── MLModelCore/                 # 基盤レイヤー
│   │   ├── Configuration/
│   │   ├── Repository/
│   │   ├── Loader/
│   │   └── Cache/
│   ├── MLModelEngines/              # エンジンレイヤー
│   │   ├── Protocols/
│   │   ├── CoreML/
│   │   └── MLX/
│   ├── MLModelUtils/                # ユーティリティ
│   │   ├── Tokenizers/
│   │   ├── Processors/
│   │   └── TensorOps/
│   ├── MLModelModels/               # モデル実装
│   │   ├── Vision/
│   │   ├── Language/
│   │   ├── Audio/
│   │   └── Multimodal/
│   ├── MLModelPipelines/            # パイプライン
│   │   ├── NLP/
│   │   ├── Vision/
│   │   ├── Audio/
│   │   └── Multimodal/
│   ├── MLModelDiffusers/            # 拡散モデル
│   │   ├── Pipelines/
│   │   └── Schedulers/
│   └── MLModel/                     # メインモジュール
│       └── MLModel.swift
├── Tests/
│   ├── MLModelCoreTests/
│   ├── MLModelEnginesTests/
│   ├── MLModelUtilsTests/
│   ├── MLModelModelsTests/
│   ├── MLModelPipelinesTests/
│   └── MLModelIntegrationTests/
├── Examples/
│   ├── ImageClassification/
│   ├── TextGeneration/
│   ├── StableDiffusion/
│   └── MultimodalVQA/
└── Documentation/
    ├── GettingStarted.md
    ├── Pipelines.md
    ├── CustomModels.md
    └── API/
```

---

## 段階的実装計画

### Phase 0: プロジェクトセットアップ (1-2日)

#### タスク
1. **プロジェクト構造の作成**
   ```bash
   # ディレクトリ作成
   mkdir -p Sources/{MLModelCore,MLModelEngines,MLModelUtils,MLModelModels,MLModelPipelines,MLModelDiffusers,MLModel}
   mkdir -p Tests/{MLModelCoreTests,MLModelEnginesTests,MLModelIntegrationTests}
   mkdir -p Examples Documentation
   ```

2. **Package.swift の作成**
   - Swift Package Manager設定
   - ターゲット定義
   - 依存関係設定

3. **基本ドキュメントの作成**
   - README.md の更新
   - CONTRIBUTING.md
   - CODE_OF_CONDUCT.md

4. **CI/CD セットアップ**
   - GitHub Actions設定
   - 自動テスト
   - コードカバレッジ

#### 成果物
- ✅ ビルド可能なSwift Package
- ✅ CI/CDパイプライン
- ✅ 基本ドキュメント

---

### Phase 1: Foundation Layer (1週間)

**目標**: モデルのダウンロード、キャッシュ、設定管理の基盤を構築

#### 1.1 Model Configuration (1-2日)

**実装するファイル**:
```
Sources/MLModelCore/Configuration/
├── ModelConfiguration.swift         # プロトコル定義
├── VisionConfig.swift              # Vision設定
├── LanguageConfig.swift            # Language設定
├── TaskType.swift                  # タスク型定義
└── ConfigurationLoader.swift       # JSONからのロード
```

**実装内容**:
```swift
// ModelConfiguration.swift
public protocol ModelConfiguration: Codable {
    var modelType: String { get }
    var taskType: TaskType? { get }
}

// TaskType.swift
public enum TaskType: String, Codable {
    // NLP
    case textClassification = "text-classification"
    case textGeneration = "text-generation"
    case questionAnswering = "question-answering"

    // Vision
    case imageClassification = "image-classification"
    case objectDetection = "object-detection"
    case imageSegmentation = "image-segmentation"

    // Audio
    case automaticSpeechRecognition = "automatic-speech-recognition"
    case textToSpeech = "text-to-speech"

    // Multimodal
    case visualQuestionAnswering = "visual-question-answering"
}
```

**テスト**:
- config.jsonのパース
- 型変換の検証
- エラーハンドリング

#### 1.2 Model Repository (2-3日)

**実装するファイル**:
```
Sources/MLModelCore/Repository/
├── ModelRepository.swift           # プロトコル
├── HuggingFaceRepository.swift    # HF実装
├── LocalRepository.swift           # ローカルファイル
└── DownloadManager.swift           # ダウンロード管理
```

**実装内容**:
```swift
// ModelRepository.swift
public protocol ModelRepository {
    func download(modelID: String, revision: String?) async throws -> URL
    func cached(modelID: String) -> URL?
    func clearCache(modelID: String?) throws
}

// HuggingFaceRepository.swift
public class HuggingFaceRepository: ModelRepository {
    private let cacheDirectory: URL
    private let session: URLSession

    // キャッシュパス: ~/.mlmodel/hub/{org}/{model}/{revision}/
    public static let shared = HuggingFaceRepository()

    public func download(modelID: String, revision: String?) async throws -> URL {
        // 1. キャッシュ確認
        // 2. ダウンロード
        // 3. 進捗通知
        // 4. SHA256検証
    }
}
```

**機能**:
- URLSessionによるダウンロード
- プログレス通知（AsyncStream）
- レジューム機能
- SHA256ハッシュ検証
- LRUキャッシュ管理

**テスト**:
- ダウンロード機能
- キャッシュヒット/ミス
- エラーリカバリー

#### 1.3 Model Loader (1-2日)

**実装するファイル**:
```
Sources/MLModelCore/Loader/
├── ModelLoader.swift               # メインローダー
└── ModelLoadError.swift            # エラー定義
```

**実装内容**:
```swift
public class ModelLoader {
    public static func load<T: MLModelProtocol>(
        _ modelID: String,
        type: T.Type,
        engine: EngineType = .auto,
        revision: String? = nil
    ) async throws -> T {
        // 1. Repository経由でダウンロード/キャッシュ取得
        let modelPath = try await repository.download(modelID: modelID, revision: revision)

        // 2. config.json読み込み
        let config = try loadConfiguration(from: modelPath)

        // 3. エンジン選択・ロード
        let engine = try await loadEngine(from: modelPath, type: engine)

        // 4. モデル初期化
        return T(config: config, engine: engine)
    }
}
```

#### 1.4 Cache Manager (1日)

**実装するファイル**:
```
Sources/MLModelCore/Cache/
├── CacheManager.swift              # キャッシュ管理
├── CacheStrategy.swift             # 戦略定義
└── DiskCache.swift                 # ディスク永続化
```

**テスト対象**:
- LRUキャッシュ
- TTLキャッシュ
- ディスク容量管理

**Phase 1 完了基準**:
- ✅ HuggingFaceからモデルをダウンロードできる
- ✅ ローカルキャッシュが機能する
- ✅ config.jsonをパースできる
- ✅ 全テストが通過（カバレッジ80%以上）

---

### Phase 2: Engine Layer - CoreML (1週間)

**目標**: CoreMLエンジンで推論を実行できるようにする

#### 2.1 Engine Protocol (1日)

**実装するファイル**:
```
Sources/MLModelEngines/Protocols/
├── MLEngine.swift                  # プロトコル定義
└── EngineType.swift                # エンジン型定義
```

**実装内容**:
```swift
public protocol MLEngine: Actor {
    associatedtype Input
    associatedtype Output

    func predict(_ input: Input) async throws -> Output
    func predict(batch: [Input]) async throws -> [Output]
}

public enum EngineType {
    case auto
    case coreml(MLComputeUnits = .all)
    case mlx(Precision = .float16)

    static func selectOptimal(
        for modelType: String,
        taskType: TaskType
    ) -> EngineType
}
```

#### 2.2 CoreML Engine (3-4日)

**実装するファイル**:
```
Sources/MLModelEngines/CoreML/
├── CoreMLEngine.swift              # メインエンジン
├── CoreMLFeatureProvider.swift    # 入力変換
└── CoreMLConfig.swift              # 設定
```

**実装内容**:
```swift
public actor CoreMLEngine: MLEngine {
    public typealias Input = MLFeatureProvider
    public typealias Output = MLFeatureProvider

    private let model: MLModel
    private let config: MLModelConfiguration

    public init(modelURL: URL, computeUnits: MLComputeUnits = .all) async throws {
        self.config = MLModelConfiguration()
        self.config.computeUnits = computeUnits
        self.model = try await MLModel.load(contentsOf: modelURL, configuration: config)
    }

    public func predict(_ input: Input) async throws -> Output {
        try await model.prediction(from: input)
    }

    public func predict(batch: [Input]) async throws -> [Output] {
        let batchProvider = MLArrayBatchProvider(array: batch)
        let results = try await model.predictions(from: batchProvider)
        return (0..<results.count).map { results.features(at: $0) }
    }
}
```

**機能**:
- MLModelのロード
- Compute Units選択（CPU/GPU/Neural Engine）
- バッチ予測
- エラーハンドリング

**テスト**:
- 単一予測
- バッチ予測
- Neural Engine活用確認

**Phase 2 完了基準**:
- ✅ CoreMLモデルをロードできる
- ✅ 推論を実行できる
- ✅ バッチ処理が機能する
- ✅ Neural Engineが使用される（A14以降）

---

### Phase 3: Utils Layer (3-4日)

**目標**: 前処理・後処理ユーティリティを実装

#### 3.1 Image Processor (1-2日)

**実装するファイル**:
```
Sources/MLModelUtils/Processors/
├── ImageProcessor.swift            # 画像前処理
└── ImageProcessorConfig.swift     # 設定
```

**実装内容**:
```swift
public struct ImageProcessor {
    public let config: ImageProcessorConfig

    public func process(_ image: CGImage) throws -> MLMultiArray {
        // 1. リサイズ
        let resized = resize(image, to: config.size)

        // 2. 正規化
        let normalized = normalize(resized, mean: config.mean, std: config.std)

        // 3. MLMultiArrayに変換
        return try toMLMultiArray(normalized)
    }
}
```

#### 3.2 Tensor Operations (1-2日)

**実装するファイル**:
```
Sources/MLModelUtils/TensorOps/
├── TensorOps.swift                 # テンソル操作
└── MLMultiArrayExtensions.swift   # 拡張
```

**Phase 3 完了基準**:
- ✅ 画像の前処理ができる
- ✅ テンソル変換が機能する
- ✅ 正規化が正確に動作する

---

### Phase 4: 最初のモデル実装 (3-4日)

**目標**: Image Classificationを完全に動作させる

#### 4.1 Vision Model (2日)

**実装するファイル**:
```
Sources/MLModelModels/Vision/
├── ImageClassificationModel.swift  # モデル実装
└── ClassificationResult.swift      # 結果型
```

**実装内容**:
```swift
public struct ImageClassificationModel: MLModelProtocol {
    public let config: VisionConfig
    public let engine: CoreMLEngine
    private let processor: ImageProcessor

    public func classify(_ image: CGImage) async throws -> ClassificationResult {
        // 1. 前処理
        let input = try processor.process(image)

        // 2. 推論
        let output = try await engine.predict(input)

        // 3. 後処理
        return try postProcess(output)
    }

    private func postProcess(_ output: MLFeatureProvider) throws -> ClassificationResult {
        // Softmaxからラベルと確信度を抽出
    }
}
```

#### 4.2 Pipeline (1-2日)

**実装するファイル**:
```
Sources/MLModelPipelines/Vision/
├── ImageClassificationPipeline.swift
└── PipelineProtocol.swift
```

**実装内容**:
```swift
public struct ImageClassificationPipeline: Pipeline {
    private let model: ImageClassificationModel

    public func callAsFunction(_ image: CGImage) async throws -> ClassificationResult {
        try await model.classify(image)
    }
}

// Factory method
extension Pipeline {
    public static func imageClassification(
        model: String,
        revision: String? = nil,
        engine: EngineType = .auto
    ) async throws -> ImageClassificationPipeline {
        let model = try await ModelLoader.load(
            model,
            type: ImageClassificationModel.self,
            engine: engine,
            revision: revision
        )
        return ImageClassificationPipeline(model: model)
    }
}
```

**Phase 4 完了基準**:
- ✅ MobileNetで画像分類ができる
- ✅ パイプラインAPIが機能する
- ✅ エンドツーエンドテストが通過

---

### Phase 5: サンプルアプリケーション (2-3日)

**目標**: 実際に動作するサンプルを作成

#### 5.1 コマンドラインツール

**実装場所**:
```
Examples/ImageClassification/
├── Package.swift
└── Sources/
    └── main.swift
```

**実装内容**:
```swift
import MLModel
import Foundation

@main
struct ImageClassifierCLI {
    static func main() async throws {
        // 画像分類パイプラインをロード
        print("Loading model...")
        let classifier = try await Pipeline.imageClassification(
            model: "apple/mobilenet-v3-small"
        )

        // 画像を分類
        let imagePath = CommandLine.arguments[1]
        let image = try loadImage(from: imagePath)

        print("Classifying...")
        let result = try await classifier(image)

        print("Result: \(result.label)")
        print("Confidence: \(result.score)")
    }
}
```

#### 5.2 macOSアプリ (オプション)

SwiftUIを使った簡単なデモアプリ

**Phase 5 完了基準**:
- ✅ CLIツールで画像分類ができる
- ✅ READMEに使用例がある
- ✅ ドキュメントが整備されている

---

## 優先実装タスク一覧

### Milestone 1: MVP (4-6週間)

**Core機能**:
- [x] Phase 0: プロジェクトセットアップ
- [ ] Phase 1: Foundation Layer
- [ ] Phase 2: CoreML Engine
- [ ] Phase 3: Utils Layer
- [ ] Phase 4: Image Classification
- [ ] Phase 5: サンプルアプリ

**追加タスク**:
1. Image Classification完成後、次の優先順位でタスクを追加:
   - Text Classification (BERTベース)
   - Object Detection (YOLO/DETR)
   - Text Generation (GPT-2/LLaMA)

### Milestone 2: 拡張 (2-3週間)

**MLX Engine**:
- MLX Swiftの統合
- Apple Silicon最適化
- 量子化サポート

**追加パイプライン**:
- Depth Estimation
- OCR
- Question Answering
- Summarization

### Milestone 3: Diffusers (3-4週間)

**Stable Diffusion**:
- Text-to-Image
- Image-to-Image
- Inpainting
- ControlNet

**Schedulers**:
- DDPM
- DDIM
- PNDM
- Euler

### Milestone 4: Production Ready (2-3週間)

**最適化**:
- メモリ管理
- バッチ処理
- キャッシング戦略

**ドキュメント**:
- 完全なAPIリファレンス
- チュートリアル
- ベストプラクティス

**品質**:
- 包括的なテスト
- パフォーマンスベンチマーク
- エラーハンドリング

---

## 必要なリソース

### 1. テストモデル

初期開発用に軽量なモデルを準備:

```swift
// config/test_models.json
{
  "image_classification": {
    "model_id": "apple/mobilenet-v3-small",
    "size": "~20MB",
    "format": "CoreML"
  },
  "text_classification": {
    "model_id": "distilbert-base-uncased-finetuned-sst-2-english",
    "size": "~250MB",
    "format": "CoreML"
  },
  "object_detection": {
    "model_id": "apple/yolov8n",
    "size": "~6MB",
    "format": "CoreML"
  }
}
```

### 2. テストデータ

```
Tests/Fixtures/
├── images/
│   ├── cat.jpg
│   ├── dog.jpg
│   └── car.jpg
├── texts/
│   └── samples.txt
└── configs/
    ├── vision_config.json
    └── language_config.json
```

### 3. ドキュメント生成

**DocC (Swift Documentation)**:
```bash
swift package generate-documentation \
  --target MLModel \
  --output-path ./docs
```

---

## 開発ワークフロー

### ブランチ戦略

```
main                    # 安定版
├── develop             # 開発版
    ├── feature/phase1-foundation
    ├── feature/phase2-coreml-engine
    ├── feature/phase3-utils
    └── feature/phase4-image-classification
```

### コミットメッセージ

```
feat: Add ImageProcessor for image preprocessing
fix: Fix memory leak in CoreMLEngine
docs: Update API documentation for Pipeline
test: Add integration tests for image classification
perf: Optimize batch processing in CoreMLEngine
```

### プルリクエスト

必須項目:
- [ ] テストが通過
- [ ] コードカバレッジ80%以上
- [ ] ドキュメント更新
- [ ] CHANGELOG.md更新

---

## チェックリスト: 実装開始準備

### 環境セットアップ
- [ ] Xcode 15+インストール
- [ ] Swift 5.9+確認
- [ ] Git設定完了

### プロジェクト初期化
- [ ] Package.swift作成
- [ ] ディレクトリ構造作成
- [ ] .gitignore更新
- [ ] README.md更新

### 開発ツール
- [ ] SwiftLint設定
- [ ] Swift-format設定
- [ ] GitHub Actions設定

### ドキュメント
- [ ] CONTRIBUTING.md作成
- [ ] CODE_OF_CONDUCT.md作成
- [ ] Issue/PRテンプレート作成

### 依存関係
- [ ] MLX Swift追加（オプション）
- [ ] テストフレームワーク設定

---

## 次のステップ

### 今すぐ実行すべきこと

1. **Package.swiftを作成する**
   ```bash
   swift package init --type library --name MLModel
   ```

2. **ディレクトリ構造を作成する**
   ```bash
   # 実行スクリプトを提供可能
   ```

3. **Phase 1のブランチを作成する**
   ```bash
   git checkout -b feature/phase1-foundation
   ```

4. **最初のファイルを実装する**
   - `Sources/MLModelCore/Configuration/ModelConfiguration.swift`

### 実装順序

```
Week 1: Foundation Layer
  Day 1-2: Configuration
  Day 3-4: Repository
  Day 5-6: Loader & Cache
  Day 7: テスト & レビュー

Week 2: CoreML Engine
  Day 1: Protocol定義
  Day 2-4: CoreMLEngine実装
  Day 5-6: テスト
  Day 7: 統合テスト

Week 3: Utils & 最初のモデル
  Day 1-2: ImageProcessor
  Day 3-4: ImageClassificationModel
  Day 5-6: Pipeline
  Day 7: サンプルアプリ

Week 4: ドキュメント & リファクタリング
  Day 1-3: ドキュメント作成
  Day 4-5: コードレビュー & リファクタリング
  Day 6-7: v0.1.0リリース準備
```

---

## まとめ

### 実装開始に必要なもの（優先順位順）

1. ✅ **Package.swift** - Swift Packageの定義
2. ✅ **ディレクトリ構造** - モジュール分割
3. ✅ **Foundation Layer** - コア機能
4. ✅ **CoreML Engine** - 最初のエンジン
5. ✅ **ImageProcessor** - 前処理
6. ✅ **ImageClassification** - 最初のタスク
7. ✅ **サンプルアプリ** - 動作確認
8. ✅ **ドキュメント** - 使い方説明

### 推定工数

- **MVP (Image Classification動作)**: 4-6週間
- **基本機能拡張**: 2-3週間
- **Diffusers追加**: 3-4週間
- **Production Ready**: 2-3週間

**合計**: 約3-4ヶ月でv1.0.0リリース可能

### 成功指標

- ✅ HuggingFace互換のAPI
- ✅ 3行でモデルを使用可能
- ✅ CoreMLでNeural Engine活用
- ✅ 包括的なドキュメント
- ✅ 80%以上のテストカバレッジ
- ✅ 10個以上の動作サンプル
