import Foundation
import CoreGraphics
import MLModel

/// 画像分類の実践的な例
///
/// このファイルでは、実際のユースケースに基づいた
/// 画像分類の実装例を示します。

// MARK: - 例1: 基本的な使い方

func example1_BasicUsage() async throws {
    print("=== 例1: 基本的な使い方 ===\n")

    // パイプラインを作成
    let pipeline = try await ImageClassificationPipeline(
        model: "apple/mobilenetv2"
    )

    // 画像を準備（実際の画像を読み込む）
    let image = createSampleImage()

    // 推論を実行
    let result = try await pipeline(image)

    // 結果を表示
    print("予測ラベル: \(result.label)")
    print("信頼度: \(String(format: "%.2f%%", result.confidence * 100))")
    print()
}

// MARK: - 例2: トップK予測

func example2_TopKPredictions() async throws {
    print("=== 例2: トップK予測 ===\n")

    let pipeline = try await ImageClassificationPipeline(
        model: "apple/mobilenetv2"
    )

    let image = createSampleImage()
    let result = try await pipeline(image)

    // トップ5予測を取得
    let top5 = result.topK(5)

    print("トップ5予測:")
    for (index, prediction) in top5.enumerated() {
        print("\(index + 1). \(prediction.label): \(String(format: "%.2f%%", prediction.confidence * 100))")
    }
    print()
}

// MARK: - 例3: バッチ処理

func example3_BatchProcessing() async throws {
    print("=== 例3: バッチ処理 ===\n")

    let pipeline = try await ImageClassificationPipeline(
        model: "apple/mobilenetv2"
    )

    // 複数の画像を準備
    let images = [
        createSampleImage(),
        createSampleImage(),
        createSampleImage()
    ]

    print("処理中: \(images.count)枚の画像...")

    // 一括処理
    let results = try await pipeline(images)

    // 結果を表示
    for (index, result) in results.enumerated() {
        print("画像\(index + 1): \(result.label) (\(String(format: "%.2f%%", result.confidence * 100)))")
    }
    print()
}

// MARK: - 例4: エラーハンドリング

func example4_ErrorHandling() async {
    print("=== 例4: エラーハンドリング ===\n")

    do {
        let pipeline = try await ImageClassificationPipeline(
            model: "apple/mobilenetv2"
        )

        let image = createSampleImage()
        let result = try await pipeline(image)

        print("成功: \(result.label)")

    } catch let error as MLModelError {
        // MLModelError を詳細にハンドリング
        switch error {
        case .modelNotFound(let modelID):
            print("❌ モデルが見つかりません: \(modelID)")
            print("💡 モデルをダウンロードするか、正しいパスを指定してください")

        case .downloadFailed(let modelID, let reason):
            print("❌ ダウンロード失敗: \(modelID)")
            print("理由: \(reason)")

        case .invalidInput(let message):
            print("❌ 無効な入力: \(message)")
            print("💡 画像形式を確認してください")

        case .inferenceFailed(let reason):
            print("❌ 推論失敗: \(reason)")
            print("💡 モデルファイルが壊れている可能性があります")

        default:
            print("❌ エラー: \(error.localizedDescription)")
        }
    } catch {
        print("❌ 予期しないエラー: \(error)")
    }
    print()
}

// MARK: - 例5: 複数モデルの使用

func example5_MultipleModels() async throws {
    print("=== 例5: 複数モデルの使用 ===\n")

    // モデル1: MobileNetV2
    let mobileNet = try await ImageClassificationPipeline(
        model: "apple/mobilenetv2"
    )

    // モデル2: ResNet50（例）
    // let resNet = try await ImageClassificationPipeline(
    //     model: "apple/resnet50"
    // )

    let image = createSampleImage()

    // 両方のモデルで推論
    let result1 = try await mobileNet(image)
    // let result2 = try await resNet(image)

    print("MobileNetV2: \(result1.label) (\(String(format: "%.2f%%", result1.confidence * 100)))")
    // print("ResNet50: \(result2.label) (\(String(format: "%.2f%%", result2.confidence * 100)))")
    print()
}

// MARK: - 例6: カスタム前処理

func example6_CustomPreprocessing() async throws {
    print("=== 例6: カスタム前処理 ===\n")

    // カスタム前処理設定でモデルを作成
    // （現在の実装では、ImageProcessorは内部で使用されます）

    let pipeline = try await ImageClassificationPipeline(
        model: "apple/mobilenetv2",
        engineType: .coreML  // エンジンタイプを明示的に指定
    )

    // 異なるサイズの画像を準備
    let smallImage = createSampleImage(width: 100, height: 100)
    let largeImage = createSampleImage(width: 1024, height: 768)

    // 自動的にリサイズされて推論
    let result1 = try await pipeline(smallImage)
    let result2 = try await pipeline(largeImage)

    print("小さい画像 (100x100): \(result1.label)")
    print("大きい画像 (1024x768): \(result2.label)")
    print()
}

// MARK: - 例7: パフォーマンス測定

func example7_PerformanceMeasurement() async throws {
    print("=== 例7: パフォーマンス測定 ===\n")

    let pipeline = try await ImageClassificationPipeline(
        model: "apple/mobilenetv2"
    )

    let image = createSampleImage()

    // ウォームアップ（最初の推論は遅い場合がある）
    _ = try await pipeline(image)

    // 推論時間を測定
    let iterations = 10
    var totalTime: TimeInterval = 0

    for i in 1...iterations {
        let start = Date()
        _ = try await pipeline(image)
        let elapsed = Date().timeIntervalSince(start)
        totalTime += elapsed

        print("推論 \(i): \(String(format: "%.3f", elapsed * 1000))ms")
    }

    let averageTime = totalTime / Double(iterations)
    print("\n平均推論時間: \(String(format: "%.3f", averageTime * 1000))ms")
    print("FPS: \(String(format: "%.1f", 1.0 / averageTime))")
    print()
}

// MARK: - 例8: リソース管理

func example8_ResourceManagement() async throws {
    print("=== 例8: リソース管理 ===\n")

    // パイプラインを作成
    let pipeline = try await ImageClassificationPipeline(
        model: "apple/mobilenetv2"
    )

    // 推論を実行
    let image = createSampleImage()
    let result = try await pipeline(image)
    print("推論結果: \(result.label)")

    // 明示的にリソースを解放
    await pipeline.unload()
    print("モデルをアンロードしました")

    // 必要に応じて再度ロード可能
    // （新しいパイプラインインスタンスを作成）
    print()
}

// MARK: - 例9: 条件付き分類

func example9_ConditionalClassification() async throws {
    print("=== 例9: 条件付き分類 ===\n")

    let pipeline = try await ImageClassificationPipeline(
        model: "apple/mobilenetv2"
    )

    let image = createSampleImage()
    let result = try await pipeline(image)

    // 信頼度による条件分岐
    if result.confidence > 0.9 {
        print("✅ 高信頼度: \(result.label) (\(String(format: "%.2f%%", result.confidence * 100)))")
    } else if result.confidence > 0.7 {
        print("⚠️  中信頼度: \(result.label) (\(String(format: "%.2f%%", result.confidence * 100)))")
        print("   代替候補を確認することを推奨します")

        // トップ3を表示
        let top3 = result.topK(3)
        for (index, pred) in top3.enumerated() {
            print("   \(index + 1). \(pred.label): \(String(format: "%.2f%%", pred.confidence * 100))")
        }
    } else {
        print("❌ 低信頼度: \(result.label) (\(String(format: "%.2f%%", result.confidence * 100)))")
        print("   分類結果が信頼できません")
    }
    print()
}

// MARK: - 例10: 実用的なワークフロー

func example10_PracticalWorkflow() async throws {
    print("=== 例10: 実用的なワークフロー ===\n")

    // ステップ1: モデルをロード
    print("📥 モデルをロード中...")
    let pipeline = try await ImageClassificationPipeline(
        model: "apple/mobilenetv2"
    )
    print("✅ ロード完了\n")

    // ステップ2: 画像を準備
    print("🖼️  画像を準備中...")
    let images = (1...5).map { _ in createSampleImage() }
    print("✅ \(images.count)枚の画像を準備\n")

    // ステップ3: 推論を実行
    print("🔮 推論を実行中...")
    let results = try await pipeline(images)
    print("✅ 推論完了\n")

    // ステップ4: 結果を集計
    print("📊 結果を集計中...")
    var labelCounts: [String: Int] = [:]
    for result in results {
        labelCounts[result.label, default: 0] += 1
    }

    print("検出されたラベル:")
    for (label, count) in labelCounts.sorted(by: { $0.value > $1.value }) {
        print("  \(label): \(count)回")
    }

    // ステップ5: クリーンアップ
    print("\n🧹 クリーンアップ中...")
    await pipeline.unload()
    print("✅ 完了")
    print()
}

// MARK: - ヘルパー関数

/// サンプル画像を作成
func createSampleImage(width: Int = 224, height: Int = 224) -> CGImage {
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)

    guard let context = CGContext(
        data: nil,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width * 4,
        space: colorSpace,
        bitmapInfo: bitmapInfo.rawValue
    ) else {
        fatalError("Failed to create CGContext")
    }

    // ランダムな色の背景
    let r = Double.random(in: 0...1)
    let g = Double.random(in: 0...1)
    let b = Double.random(in: 0...1)
    context.setFillColor(red: r, green: g, blue: b, alpha: 1.0)
    context.fill(CGRect(x: 0, y: 0, width: width, height: height))

    guard let image = context.makeImage() else {
        fatalError("Failed to create CGImage")
    }

    return image
}

// MARK: - メイン実行

/// すべての例を実行
func runAllExamples() async {
    print("=" * 60)
    print("MLModel Framework - Image Classification Examples")
    print("=" * 60)
    print()

    // 注意: 実際のモデルがない場合、これらの例はエラーになります
    // モデルを準備してから実行してください

    do {
        // try await example1_BasicUsage()
        // try await example2_TopKPredictions()
        // try await example3_BatchProcessing()
        // await example4_ErrorHandling()
        // try await example5_MultipleModels()
        // try await example6_CustomPreprocessing()
        // try await example7_PerformanceMeasurement()
        // try await example8_ResourceManagement()
        // try await example9_ConditionalClassification()
        // try await example10_PracticalWorkflow()

        print("💡 例を実行するには、各関数のコメントを外してください")
        print("📝 詳細は Examples/QuickStart.md を参照してください")

    } catch {
        print("❌ エラー: \(error)")
    }
}
