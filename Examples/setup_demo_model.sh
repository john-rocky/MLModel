#!/bin/bash

# MLModel Framework - デモモデルセットアップスクリプト
#
# このスクリプトは、デモ用のモデルディレクトリとファイルを作成します。
# 実際のモデルファイルは手動でダウンロードする必要があります。

set -e

echo "=== MLModel Framework - デモモデルセットアップ ==="
echo ""

# 変数定義
MODEL_DIR="$HOME/Library/Caches/MLModel/models"
DEMO_MODEL_DIR="$MODEL_DIR/apple/mobilenetv2"

# ディレクトリ作成
echo "📁 モデルディレクトリを作成中..."
mkdir -p "$DEMO_MODEL_DIR"
echo "   ✅ ディレクトリ作成完了: $DEMO_MODEL_DIR"
echo ""

# config.json 作成
echo "📝 config.json を作成中..."
cat > "$DEMO_MODEL_DIR/config.json" << 'EOF'
{
  "model_type": "vision",
  "task": "image-classification",
  "architecture": "mobilenet_v2",
  "image_size": 224,
  "num_channels": 3,
  "num_classes": 1000,
  "normalize": {
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225]
  }
}
EOF
echo "   ✅ config.json 作成完了"
echo ""

# labels.txt 作成（サンプル - 実際にはImageNetの1000クラス）
echo "📝 labels.txt を作成中..."
cat > "$DEMO_MODEL_DIR/labels.txt" << 'EOF'
tench
goldfish
great white shark
tiger shark
hammerhead
electric ray
stingray
cock
hen
ostrich
brambling
goldfinch
house finch
junco
indigo bunting
robin
bulbul
jay
magpie
chickadee
water ouzel
kite
bald eagle
vulture
great grey owl
EOF
echo "   ✅ labels.txt 作成完了（サンプル）"
echo ""

# モデルファイルの確認
echo "🔍 モデルファイルを確認中..."
if [ -f "$DEMO_MODEL_DIR/model.mlmodel" ] || [ -d "$DEMO_MODEL_DIR/model.mlmodelc" ]; then
    echo "   ✅ モデルファイルが見つかりました"
    echo ""
    echo "🎉 セットアップ完了！"
else
    echo "   ⚠️  モデルファイルが見つかりません"
    echo ""
    echo "📥 次のステップ:"
    echo ""
    echo "1. モデルファイルをダウンロードしてください："
    echo "   - Apple Developer サイト: https://developer.apple.com/machine-learning/models/"
    echo "   - MobileNetV2 を選択してダウンロード"
    echo ""
    echo "2. ダウンロードしたモデルを配置してください："
    echo "   cp ~/Downloads/MobileNetV2.mlmodel \"$DEMO_MODEL_DIR/model.mlmodel\""
    echo ""
    echo "   または、Xcodeでコンパイル済みの場合："
    echo "   cp -r ~/Downloads/MobileNetV2.mlmodelc \"$DEMO_MODEL_DIR/model.mlmodelc\""
    echo ""
fi

# ディレクトリ構造を表示
echo "📂 作成されたディレクトリ構造:"
echo ""
tree -L 3 "$MODEL_DIR" 2>/dev/null || find "$MODEL_DIR" -maxdepth 3 | sed 's|[^/]*/| |g'
echo ""

# 次のステップ
echo "✨ 次のステップ:"
echo ""
echo "1. モデルファイルが配置されたら、以下のコードで試せます："
echo ""
cat << 'EOF'
import MLModel

let pipeline = try await ImageClassificationPipeline(
    model: "apple/mobilenetv2"
)

let result = try await pipeline(myImage)
print("予測: \(result.label)")
EOF
echo ""
echo "2. サンプルコードを確認："
echo "   cat Examples/ImageClassificationExample.swift"
echo ""
echo "3. 詳細なガイドを確認："
echo "   cat Examples/QuickStart.md"
echo ""

echo "=== セットアップスクリプト完了 ==="
