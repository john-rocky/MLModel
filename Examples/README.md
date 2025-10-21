# MLModel Framework - サンプル集

このディレクトリには、MLModelフレームワークの使い方を示すサンプルコードが含まれています。

## 📚 ファイル一覧

### 1. QuickStart.md
**画像分類モデルを試すための完全ガイド**

- Apple純正モデルの使用方法
- HuggingFaceモデルの使用方法
- カスタムモデルの変換と使用
- トラブルシューティング
- パフォーマンス最適化

👉 **初めての方はここから始めてください！**

### 2. ImageClassificationDemo.swift
**基本的なデモアプリケーション**

シンプルな画像分類のデモを実行できます。

**実行方法:**
```bash
cd /Users/majimadaisuke/Downloads/MLModel
swift run ImageClassificationDemo
```

### 3. ImageClassificationExample.swift
**10個の実践的な例**

以下のユースケースを含みます：

1. **基本的な使い方** - 最小限のコード
2. **トップK予測** - 複数の候補を取得
3. **バッチ処理** - 複数画像の一括処理
4. **エラーハンドリング** - 適切なエラー処理
5. **複数モデルの使用** - 異なるモデルを比較
6. **カスタム前処理** - 前処理のカスタマイズ
7. **パフォーマンス測定** - 推論速度の測定
8. **リソース管理** - メモリ管理
9. **条件付き分類** - 信頼度による分岐
10. **実用的なワークフロー** - 完全な処理フロー

## 🚀 クイックスタート

### 最速で試す（5分）

1. **モデルをダウンロード**
   ```bash
   # Apple Developer サイトから MobileNetV2 をダウンロード
   # https://developer.apple.com/machine-learning/models/
   ```

2. **モデルを配置**
   ```bash
   mkdir -p ~/Library/Caches/MLModel/models/apple/mobilenetv2
   cp ~/Downloads/MobileNetV2.mlmodel ~/Library/Caches/MLModel/models/apple/mobilenetv2/model.mlmodel
   ```

3. **設定ファイルを作成**
   ```bash
   cat > ~/Library/Caches/MLModel/models/apple/mobilenetv2/config.json << EOF
   {
     "model_type": "vision",
     "task": "image-classification",
     "image_size": 224,
     "num_classes": 1000
   }
   EOF
   ```

4. **コードを実行**
   ```swift
   import MLModel

   let pipeline = try await ImageClassificationPipeline(
       model: "apple/mobilenetv2"
   )

   let result = try await pipeline(myImage)
   print(result.label)
   ```

### 実際のプロジェクトで使用

#### SwiftUIアプリ

```swift
import SwiftUI
import MLModel

struct ImageClassifierView: View {
    @State private var selectedImage: CGImage?
    @State private var prediction = ""

    var body: some View {
        VStack {
            // 画像選択UI
            Button("画像を選択") {
                // 画像選択ロジック
            }

            // 分類実行
            Button("分類") {
                Task {
                    await classify()
                }
            }

            // 結果表示
            Text("予測: \(prediction)")
        }
    }

    func classify() async {
        guard let image = selectedImage else { return }

        let pipeline = try! await ImageClassificationPipeline(
            model: "apple/mobilenetv2"
        )

        let result = try! await pipeline(image)
        prediction = result.label
    }
}
```

#### UIKitアプリ

```swift
import UIKit
import MLModel

class ImageClassifierViewController: UIViewController {
    private var pipeline: ImageClassificationPipeline?

    override func viewDidLoad() {
        super.viewDidLoad()

        // モデルをロード
        Task {
            pipeline = try await ImageClassificationPipeline(
                model: "apple/mobilenetv2"
            )
        }
    }

    func classifyImage(_ image: UIImage) async {
        guard let cgImage = image.cgImage,
              let pipeline = pipeline else { return }

        do {
            let result = try await pipeline(cgImage)

            // メインスレッドでUI更新
            await MainActor.run {
                updateUI(with: result)
            }
        } catch {
            print("エラー: \(error)")
        }
    }

    func updateUI(with result: ImageClassificationOutput) {
        // UI更新ロジック
    }
}
```

## 📖 詳細なガイド

### タスクタイプ別

1. **画像分類** (Image Classification)
   - [QuickStart.md](./QuickStart.md)
   - [ImageClassificationExample.swift](./ImageClassificationExample.swift)

2. **物体検出** (Object Detection)
   - 実装中 - 近日公開

3. **テキスト分類** (Text Classification)
   - 実装中 - 近日公開

4. **固有表現抽出** (Named Entity Recognition)
   - 実装中 - 近日公開

## 🛠️ セットアップ

### 必要なもの

- macOS 14.0+ または iOS 17.0+
- Xcode 15.0+
- Swift 5.9+
- CoreMLモデルファイル

### インストール

#### Swift Package Manager

```swift
// Package.swift
dependencies: [
    .package(path: "/Users/majimadaisuke/Downloads/MLModel")
]
```

#### Xcode

1. File > Add Packages...
2. ローカルパッケージとして `/Users/majimadaisuke/Downloads/MLModel` を追加

## 📝 利用可能なモデル

### Apple純正モデル

| モデル名 | タスク | 入力サイズ | クラス数 | ダウンロード |
|---------|--------|----------|---------|------------|
| MobileNetV2 | 画像分類 | 224x224 | 1000 | [リンク](https://developer.apple.com/machine-learning/models/) |
| ResNet50 | 画像分類 | 224x224 | 1000 | [リンク](https://developer.apple.com/machine-learning/models/) |
| SqueezeNet | 画像分類 | 227x227 | 1000 | [リンク](https://developer.apple.com/machine-learning/models/) |

### HuggingFace モデル（CoreML対応）

| モデル名 | タスク | 説明 |
|---------|--------|------|
| apple/mobilenet-v3 | 画像分類 | MobileNet v3 |
| google/mobilenet_v2 | 画像分類 | MobileNet v2 |

> 💡 **注意**: HuggingFaceからのモデル自動ダウンロードは現在開発中です。
> 手動でダウンロードして配置してください。

## 🎓 学習リソース

### 公式ドキュメント

- [MLModel Framework Documentation](../README.md)
- [Getting Started Guide](../GETTING_STARTED.md)
- [API Reference](../Documentation/)

### 外部リソース

- [Apple Core ML Documentation](https://developer.apple.com/documentation/coreml)
- [Core ML Tools](https://github.com/apple/coremltools)
- [HuggingFace Models](https://huggingface.co/models)

## ❓ よくある質問

### Q: モデルファイルはどこに置けばいいですか？

A: デフォルトでは `~/Library/Caches/MLModel/models/` 配下に配置します。

```
~/Library/Caches/MLModel/models/
├── apple/
│   └── mobilenetv2/
│       ├── model.mlmodel (または model.mlmodelc/)
│       ├── config.json
│       └── labels.txt
```

### Q: 推論が遅いのですが？

A: 以下を確認してください：

1. モデルが最新のML Program形式か確認
2. Neural Engineが利用可能か確認
3. 画像サイズが適切か確認（224x224など）
4. 初回推論は遅い（ウォームアップが必要）

### Q: エラー "Model file not found" が出ます

A: モデルファイルのパスを確認してください：

```bash
ls -la ~/Library/Caches/MLModel/models/apple/mobilenetv2/
```

必要なファイル:
- `model.mlmodel` または `model.mlmodelc/`
- `config.json`

### Q: カスタムモデルを使いたいのですが？

A: PyTorchやTensorFlowのモデルをCoreMLに変換してください。
詳細は [QuickStart.md](./QuickStart.md) の「方法3: カスタムモデルを使用」を参照。

### Q: iOSアプリで使えますか？

A: はい、iOS 17.0以降で使用できます。SwiftUIまたはUIKitで利用可能です。

## 🐛 トラブルシューティング

### ビルドエラー

```bash
# クリーンビルド
swift package clean
swift build
```

### モデルロードエラー

```bash
# モデルファイルの確認
ls -la ~/Library/Caches/MLModel/models/

# config.jsonの確認
cat ~/Library/Caches/MLModel/models/apple/mobilenetv2/config.json
```

### 推論エラー

1. 画像形式を確認（CGImage形式か）
2. 画像サイズを確認（極端に大きくないか）
3. メモリ使用量を確認

## 📞 サポート

問題が発生した場合：

1. [QuickStart.md](./QuickStart.md) のトラブルシューティングを確認
2. [GitHub Issues](../../issues) で報告
3. ドキュメントを確認

## 📄 ライセンス

このプロジェクトはMITライセンスの下で公開されています。

---

**Happy Coding! 🚀**
