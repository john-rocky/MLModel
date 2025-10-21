#!/bin/bash

# MLModel プロジェクト構造セットアップスクリプト
# Usage: chmod +x setup.sh && ./setup.sh

set -e

echo "🚀 Setting up MLModel project structure..."

# Source directories
echo "📁 Creating source directories..."
mkdir -p Sources/MLModelCore/{Configuration,Repository,Loader,Cache,Errors}
mkdir -p Sources/MLModelEngines/{Protocols,CoreML,MLX}
mkdir -p Sources/MLModelUtils/{Tokenizers,Processors,TensorOps}
mkdir -p Sources/MLModelModels/{Vision,Language,Audio,Multimodal}
mkdir -p Sources/MLModelPipelines/{NLP,Vision,Audio,Multimodal}
mkdir -p Sources/MLModelDiffusers/{Pipelines,Schedulers,Models}
mkdir -p Sources/MLModel

# Test directories
echo "🧪 Creating test directories..."
mkdir -p Tests/MLModelCoreTests
mkdir -p Tests/MLModelEnginesTests
mkdir -p Tests/MLModelUtilsTests
mkdir -p Tests/MLModelModelsTests
mkdir -p Tests/MLModelPipelinesTests
mkdir -p Tests/MLModelIntegrationTests/Fixtures/{images,texts,configs}

# Example directories
echo "📖 Creating example directories..."
mkdir -p Examples/ImageClassification/Sources
mkdir -p Examples/TextGeneration/Sources
mkdir -p Examples/StableDiffusion/Sources
mkdir -p Examples/CommandLineTool/Sources

# Documentation directories
echo "📚 Creating documentation directories..."
mkdir -p Documentation/{API,Tutorials,Guides}

# GitHub workflows
echo "⚙️  Creating GitHub Actions workflows..."
mkdir -p .github/workflows
mkdir -p .github/ISSUE_TEMPLATE

# Create placeholder files to ensure directories are tracked by git
echo "📝 Creating placeholder files..."

# Core placeholders
touch Sources/MLModelCore/Configuration/.gitkeep
touch Sources/MLModelCore/Repository/.gitkeep
touch Sources/MLModelCore/Loader/.gitkeep
touch Sources/MLModelCore/Cache/.gitkeep
touch Sources/MLModelCore/Errors/.gitkeep

# Engines placeholders
touch Sources/MLModelEngines/Protocols/.gitkeep
touch Sources/MLModelEngines/CoreML/.gitkeep
touch Sources/MLModelEngines/MLX/.gitkeep

# Utils placeholders
touch Sources/MLModelUtils/Tokenizers/.gitkeep
touch Sources/MLModelUtils/Processors/.gitkeep
touch Sources/MLModelUtils/TensorOps/.gitkeep

# Models placeholders
touch Sources/MLModelModels/Vision/.gitkeep
touch Sources/MLModelModels/Language/.gitkeep
touch Sources/MLModelModels/Audio/.gitkeep
touch Sources/MLModelModels/Multimodal/.gitkeep

# Pipelines placeholders
touch Sources/MLModelPipelines/NLP/.gitkeep
touch Sources/MLModelPipelines/Vision/.gitkeep
touch Sources/MLModelPipelines/Audio/.gitkeep
touch Sources/MLModelPipelines/Multimodal/.gitkeep

# Diffusers placeholders
touch Sources/MLModelDiffusers/Pipelines/.gitkeep
touch Sources/MLModelDiffusers/Schedulers/.gitkeep
touch Sources/MLModelDiffusers/Models/.gitkeep

# Test placeholders
touch Tests/MLModelCoreTests/.gitkeep
touch Tests/MLModelEnginesTests/.gitkeep
touch Tests/MLModelUtilsTests/.gitkeep
touch Tests/MLModelModelsTests/.gitkeep
touch Tests/MLModelPipelinesTests/.gitkeep
touch Tests/MLModelIntegrationTests/.gitkeep

echo "✅ Project structure created successfully!"
echo ""
echo "📊 Directory structure:"
tree -L 3 -I '.git|.build' || find . -type d -maxdepth 3 | grep -v '.git' | grep -v '.build'

echo ""
echo "🎯 Next steps:"
echo "  1. Review IMPLEMENTATION_ROADMAP.md for detailed implementation plan"
echo "  2. Start with Phase 1: Foundation Layer"
echo "  3. Create Sources/MLModelCore/Configuration/ModelConfiguration.swift"
echo ""
echo "🔨 Build the package:"
echo "  swift build"
echo ""
echo "🧪 Run tests:"
echo "  swift test"
echo ""
echo "Happy coding! 🚀"
