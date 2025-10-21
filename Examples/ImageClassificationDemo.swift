import Foundation
import CoreGraphics
import MLModel

/// 画像分類のデモアプリケーション
///
/// このファイルは、MLModelフレームワークを使って画像分類を実行する
/// 完全な例を示しています。
///
/// ## 使い方
///
/// 1. CoreMLモデルを準備する
/// 2. このファイルをプロジェクトに追加
/// 3. 実行してテストする
///

// MARK: - デモ実装

/// 画像分類デモを実行
@main
struct ImageClassificationDemo {
    static func main() async {
        print("=== MLModel Framework - Image Classification Demo ===\n")

        // デモを実行
        await runDemo()
    }

    static func runDemo() async {
        do {
            print("📝 ステップ1: パイプラインを作成")
            print("モデル: MobileNetV3 (例)")
            print("")

            // 注意: 実際のモデルIDを使用する必要があります
            // 例: "apple/mobilenet-v3" や "google/mobilenet_v2_1.0_224"

            // オプション1: モデルIDを指定して自動ダウンロード（HuggingFace）
            // let pipeline = try await ImageClassificationPipeline(
            //     model: "apple/mobilenet-v3"
            // )

            // オプション2: ローカルモデルを使用
            // 現在の実装では、まだ完全に統合されていないため、
            // ここではモックアップの例を示します

            print("⚠️  注意: 実際に動作させるには以下が必要です：")
            print("1. CoreML形式のモデルファイル (.mlmodel または .mlmodelc)")
            print("2. config.json (モデル設定ファイル)")
            print("3. ラベルファイル (labels.txt)")
            print("")

            print("📋 必要なファイル構成:")
            print("~/Library/Caches/MLModel/models/apple/mobilenet-v3/")
            print("  ├── model.mlmodelc/")
            print("  ├── config.json")
            print("  └── labels.txt")
            print("")

            // テスト用の画像を作成
            print("🖼️  ステップ2: テスト画像を準備")
            let testImage = createTestImage(width: 224, height: 224)
            print("作成完了: 224x224ピクセルのテスト画像")
            print("")

            print("🔮 ステップ3: 推論を実行")
            print("(実際のモデルがあれば、ここで推論を実行します)")
            print("")

            // 実際のコード例（モデルがある場合）:
            /*
            let result = try await pipeline(testImage)

            print("✅ 推論結果:")
            print("予測ラベル: \(result.label)")
            print("信頼度: \(String(format: "%.2f%%", result.confidence * 100))")
            print("")

            print("📊 トップ5予測:")
            for (index, prediction) in result.topK(5).enumerated() {
                print("\(index + 1). \(prediction.label): \(String(format: "%.2f%%", prediction.confidence * 100))")
            }
            */

            print("💡 次のステップ:")
            print("1. CoreMLモデルを準備する")
            print("2. 以下のサンプルコードを参照して実装する")
            print("3. Examples/QuickStart.md を確認する")
            print("")

        } catch {
            print("❌ エラー: \(error)")
        }
    }

    /// テスト用のダミー画像を作成
    static func createTestImage(width: Int, height: Int) -> CGImage {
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

        // グラデーション背景を描画
        context.setFillColor(red: 0.3, green: 0.5, blue: 0.8, alpha: 1.0)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))

        // 円を描画
        context.setFillColor(red: 1.0, green: 0.8, blue: 0.2, alpha: 1.0)
        let centerX = CGFloat(width) / 2
        let centerY = CGFloat(height) / 2
        let radius = CGFloat(min(width, height)) / 4
        context.fillEllipse(in: CGRect(
            x: centerX - radius,
            y: centerY - radius,
            width: radius * 2,
            height: radius * 2
        ))

        guard let image = context.makeImage() else {
            fatalError("Failed to create CGImage")
        }

        return image
    }
}
