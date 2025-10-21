# クイックスタートガイド - 画像分類モデルを試す

このガイドでは、MLModelフレームワークを使って実際に画像分類モデルを実行する方法を説明します。

## 📋 目次

1. [準備するもの](#準備するもの)
2. [方法1: Apple純正モデルを使用](#方法1-apple純正モデルを使用)
3. [方法2: HuggingFaceモデルを使用](#方法2-huggingfaceモデルを使用)
4. [方法3: カスタムモデルを使用](#方法3-カスタムモデルを使用)
5. [トラブルシューティング](#トラブルシューティング)

---

## 準備するもの

### 必須
- macOS 14.0以降 または iOS 17.0以降
- Xcode 15.0以降
- Swift 5.9以降

### モデルファイル
以下のいずれかが必要：
- `.mlmodel` ファイル（非コンパイル版）
- `.mlmodelc` ディレクトリ（コンパイル済み版）

---

## 方法1: Apple純正モデルを使用

最も簡単な方法は、AppleのCore MLモデルギャラリーからモデルをダウンロードすることです。

### ステップ1: モデルをダウンロード

1. [Apple Core ML Models](https://developer.apple.com/machine-learning/models/)にアクセス
2. MobileNetV2 または ResNet50 をダウンロード
3. ダウンロードした `.mlmodel` ファイルを確認

### ステップ2: モデルを配置

```bash
# モデル用のディレクトリを作成
mkdir -p ~/Library/Caches/MLModel/models/apple/mobilenetv2

# ダウンロードしたモデルをコピー
cp ~/Downloads/MobileNetV2.mlmodel ~/Library/Caches/MLModel/models/apple/mobilenetv2/model.mlmodel
```

### ステップ3: 設定ファイルを作成

`~/Library/Caches/MLModel/models/apple/mobilenetv2/config.json` を作成：

```json
{
  "model_type": "vision",
  "task": "image-classification",
  "architecture": "mobilenet_v2",
  "image_size": 224,
  "num_channels": 3,
  "num_classes": 1000,
  "id2label": {
    "0": "tench",
    "1": "goldfish",
    "2": "great white shark",
    "...": "..."
  }
}
```

### ステップ4: ラベルファイルを作成

`~/Library/Caches/MLModel/models/apple/mobilenetv2/labels.txt` を作成：

```text
tench
goldfish
great white shark
tiger shark
hammerhead
...
```

> 💡 **ヒント**: ImageNetの1000クラスのラベルは[こちら](https://gist.github.com/yrevar/942d3a0ac09ec9e5eb3a)からダウンロードできます。

### ステップ5: コードを実装

```swift
import MLModel
import CoreGraphics

// 画像分類パイプラインを作成
let pipeline = try await ImageClassificationPipeline(
    model: "apple/mobilenetv2"
)

// 画像を読み込む
guard let image = loadImage(from: "path/to/image.jpg") else {
    fatalError("画像を読み込めませんでした")
}

// 推論を実行
let result = try await pipeline(image)

// 結果を表示
print("予測: \(result.label)")
print("信頼度: \(result.confidence * 100)%")

// トップ5を表示
print("\nトップ5予測:")
for (index, prediction) in result.topK(5).enumerated() {
    print("\(index + 1). \(prediction.label): \(prediction.confidence * 100)%")
}
```

---

## 方法2: HuggingFaceモデルを使用

HuggingFace Hubにある既存のCoreMLモデルを使用します。

### ステップ1: モデルを検索

[HuggingFace Hub](https://huggingface.co/models?library=coreml)でCoreMLモデルを検索：

例:
- `apple/mobilenet-v3`
- `google/mobilenet_v2_1.0_224`

### ステップ2: 手動ダウンロード（一時的な方法）

```bash
# git-lfsをインストール（未インストールの場合）
brew install git-lfs
git lfs install

# モデルをクローン
cd ~/Library/Caches/MLModel/models
git clone https://huggingface.co/apple/mobilenet-v3
```

### ステップ3: 使用

```swift
let pipeline = try await ImageClassificationPipeline(
    model: "apple/mobilenet-v3"
)

let result = try await pipeline(myImage)
print("結果: \(result.label)")
```

---

## 方法3: カスタムモデルを使用

自分で学習したPyTorchモデルやTensorFlowモデルをCoreMLに変換して使用します。

### ステップ1: モデルをCoreMLに変換

#### PyTorchモデルの場合

```python
import torch
import coremltools as ct

# PyTorchモデルを読み込む
model = torch.load('my_model.pth')
model.eval()

# トレース
example_input = torch.rand(1, 3, 224, 224)
traced_model = torch.jit.trace(model, example_input)

# CoreMLに変換
mlmodel = ct.convert(
    traced_model,
    inputs=[ct.ImageType(name="image", shape=(1, 3, 224, 224))],
    outputs=[ct.TensorType(name="classLabel")],
    convert_to="mlprogram"
)

# 保存
mlmodel.save("MyImageClassifier.mlpackage")
```

#### TensorFlowモデルの場合

```python
import coremltools as ct
import tensorflow as tf

# TensorFlowモデルを読み込む
model = tf.keras.models.load_model('my_model.h5')

# CoreMLに変換
mlmodel = ct.convert(
    model,
    inputs=[ct.ImageType(name="image", shape=(1, 224, 224, 3))],
    convert_to="mlprogram"
)

# 保存
mlmodel.save("MyImageClassifier.mlpackage")
```

### ステップ2: モデルを配置

```bash
# モデルディレクトリを作成
mkdir -p ~/Library/Caches/MLModel/models/custom/my-classifier

# モデルをコピー
cp MyImageClassifier.mlpackage ~/Library/Caches/MLModel/models/custom/my-classifier/model.mlmodel
```

### ステップ3: 設定ファイルを作成

```json
{
  "model_type": "vision",
  "task": "image-classification",
  "architecture": "custom",
  "image_size": 224,
  "num_channels": 3,
  "num_classes": 10,
  "id2label": {
    "0": "cat",
    "1": "dog",
    "2": "bird",
    "3": "fish",
    "4": "horse",
    "5": "sheep",
    "6": "cow",
    "7": "elephant",
    "8": "bear",
    "9": "zebra"
  }
}
```

### ステップ4: 使用

```swift
let pipeline = try await ImageClassificationPipeline(
    model: "custom/my-classifier"
)

let result = try await pipeline(myImage)
print("結果: \(result.label)")
```

---

## 実践例: 完全なiOSアプリ

### SwiftUIアプリの例

```swift
import SwiftUI
import MLModel
import PhotosUI

struct ContentView: View {
    @State private var selectedImage: UIImage?
    @State private var prediction: String = ""
    @State private var confidence: Double = 0.0
    @State private var isLoading = false

    var body: some View {
        VStack(spacing: 20) {
            Text("画像分類デモ")
                .font(.largeTitle)
                .padding()

            if let image = selectedImage {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFit()
                    .frame(height: 300)
                    .cornerRadius(10)
            } else {
                Rectangle()
                    .fill(Color.gray.opacity(0.3))
                    .frame(height: 300)
                    .cornerRadius(10)
                    .overlay(Text("画像を選択してください"))
            }

            PhotosPicker(selection: $selectedImage) {
                Text("画像を選択")
                    .padding()
                    .background(Color.blue)
                    .foregroundColor(.white)
                    .cornerRadius(10)
            }

            Button("分類を実行") {
                Task {
                    await classifyImage()
                }
            }
            .disabled(selectedImage == nil || isLoading)
            .padding()
            .background(selectedImage == nil ? Color.gray : Color.green)
            .foregroundColor(.white)
            .cornerRadius(10)

            if isLoading {
                ProgressView()
            }

            if !prediction.isEmpty {
                VStack(alignment: .leading, spacing: 10) {
                    Text("予測結果:")
                        .font(.headline)
                    Text("ラベル: \(prediction)")
                    Text("信頼度: \(String(format: "%.2f%%", confidence * 100))")
                }
                .padding()
                .background(Color.green.opacity(0.1))
                .cornerRadius(10)
            }

            Spacer()
        }
        .padding()
    }

    func classifyImage() async {
        guard let uiImage = selectedImage,
              let cgImage = uiImage.cgImage else { return }

        isLoading = true

        do {
            // パイプラインを作成
            let pipeline = try await ImageClassificationPipeline(
                model: "apple/mobilenetv2"
            )

            // 推論を実行
            let result = try await pipeline(cgImage)

            // 結果を更新
            await MainActor.run {
                prediction = result.label
                confidence = result.confidence
                isLoading = false
            }
        } catch {
            print("エラー: \(error)")
            await MainActor.run {
                prediction = "エラー: \(error.localizedDescription)"
                confidence = 0
                isLoading = false
            }
        }
    }
}
```

---

## トラブルシューティング

### エラー: "Model file not found"

**原因**: モデルファイルが正しい場所にありません。

**解決策**:
```bash
# モデルファイルの存在を確認
ls -la ~/Library/Caches/MLModel/models/apple/mobilenetv2/

# 正しい構造:
# model.mlmodel (または model.mlmodelc/)
# config.json
# labels.txt (オプション)
```

### エラー: "Unsupported model format"

**原因**: モデルが古いCoreML形式です。

**解決策**: Xcodeで `.mlmodel` ファイルを開いて、最新形式に変換：
```bash
# Xcodeでモデルを開く
open MyModel.mlmodel

# Xcode内で: Editor > Convert > Convert to ML Program
```

### エラー: "Cannot load model into engine"

**原因**: config.jsonの設定が間違っています。

**解決策**: config.jsonを確認：
```json
{
  "model_type": "vision",  // ← 必須
  "task": "image-classification",  // ← 必須
  "image_size": 224  // ← モデルの入力サイズと一致させる
}
```

### 推論が遅い

**原因**: Neural Engineが使われていない可能性があります。

**解決策**: CoreML Toolsで最新形式に変換：
```python
import coremltools as ct

# 既存のモデルを読み込む
model = ct.models.MLModel('OldModel.mlmodel')

# ML Programに変換（Neural Engine対応）
spec = model.get_spec()
mlmodel = ct.models.MLModel(spec)
mlmodel.save('NewModel.mlpackage')
```

### メモリ不足エラー

**原因**: 大きなバッチサイズまたは高解像度画像

**解決策**: 画像を前処理：
```swift
let processor = ImageProcessor(
    targetSize: CGSize(width: 224, height: 224),
    normalization: .imagenet,
    maintainAspectRatio: true
)

let processedImage = try processor.process(image: originalImage)
```

---

## パフォーマンス最適化

### 1. モデルのキャッシュ

パイプラインを再利用：
```swift
// ❌ 悪い例（毎回ロード）
for image in images {
    let pipeline = try await ImageClassificationPipeline(model: "...")
    let result = try await pipeline(image)
}

// ✅ 良い例（再利用）
let pipeline = try await ImageClassificationPipeline(model: "...")
for image in images {
    let result = try await pipeline(image)
}
```

### 2. バッチ処理

複数画像を一度に処理:
```swift
let images: [CGImage] = [image1, image2, image3]
let results = try await pipeline(images)
```

### 3. Neural Engineの活用

モデル変換時に指定：
```python
mlmodel = ct.convert(
    model,
    compute_units=ct.ComputeUnit.ALL  # CPU + GPU + Neural Engine
)
```

---

## 次のステップ

1. ✅ 画像分類モデルを試す
2. 📝 [ObjectDetection.md](./ObjectDetection.md) - 物体検出を試す
3. 📝 [TextClassification.md](./TextClassification.md) - テキスト分類を試す
4. 🔧 カスタムモデルを学習して統合する
5. 📱 実際のアプリケーションを開発する

---

## 参考リンク

- [Apple Core ML Documentation](https://developer.apple.com/documentation/coreml)
- [Core ML Tools](https://github.com/apple/coremltools)
- [HuggingFace CoreML Models](https://huggingface.co/models?library=coreml)
- [ImageNet Labels](https://gist.github.com/yrevar/942d3a0ac09ec9e5eb3a)
