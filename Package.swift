// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "MLModel",
    platforms: [
        .macOS(.v13),
        .iOS(.v16),
        .tvOS(.v16),
        .watchOS(.v9)
    ],
    products: [
        // Main library
        .library(
            name: "MLModel",
            targets: ["MLModel"]
        ),
        // Diffusers library (for image generation)
        .library(
            name: "MLModelDiffusers",
            targets: ["MLModelDiffusers"]
        ),
    ],
    dependencies: [
        // MLX Swift for Apple Silicon optimization
        // .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.1.0"),

        // Async algorithms for stream processing
        // .package(url: "https://github.com/apple/swift-async-algorithms", from: "1.0.0"),
    ],
    targets: [
        // MARK: - Core Targets

        /// Core foundation layer: configuration, repository, loader, cache
        .target(
            name: "MLModelCore",
            dependencies: [],
            path: "Sources/MLModelCore"
        ),

        /// Inference engines: CoreML, MLX, etc.
        .target(
            name: "MLModelEngines",
            dependencies: [
                "MLModelCore",
                // Uncomment when adding MLX support
                // .product(name: "MLX", package: "mlx-swift"),
            ],
            path: "Sources/MLModelEngines"
        ),

        /// Utility functions: tokenizers, processors, tensor operations
        .target(
            name: "MLModelUtils",
            dependencies: [
                "MLModelCore",
            ],
            path: "Sources/MLModelUtils"
        ),

        // MARK: - Model Targets

        /// Model implementations for vision, language, audio, multimodal
        .target(
            name: "MLModelModels",
            dependencies: [
                "MLModelCore",
                "MLModelEngines",
                "MLModelUtils",
            ],
            path: "Sources/MLModelModels"
        ),

        /// High-level pipeline API
        .target(
            name: "MLModelPipelines",
            dependencies: [
                "MLModelModels",
            ],
            path: "Sources/MLModelPipelines"
        ),

        /// Diffusion models: Stable Diffusion, schedulers
        .target(
            name: "MLModelDiffusers",
            dependencies: [
                "MLModelCore",
                "MLModelEngines",
                "MLModelUtils",
                "MLModelModels",
            ],
            path: "Sources/MLModelDiffusers"
        ),

        // MARK: - Main Target

        /// Main module that re-exports all submodules
        .target(
            name: "MLModel",
            dependencies: [
                "MLModelCore",
                "MLModelEngines",
                "MLModelUtils",
                "MLModelModels",
                "MLModelPipelines",
            ],
            path: "Sources/MLModel"
        ),

        // MARK: - Test Targets

        .testTarget(
            name: "MLModelCoreTests",
            dependencies: ["MLModelCore"],
            path: "Tests/MLModelCoreTests"
        ),

        .testTarget(
            name: "MLModelEnginesTests",
            dependencies: ["MLModelEngines"],
            path: "Tests/MLModelEnginesTests"
        ),

        .testTarget(
            name: "MLModelUtilsTests",
            dependencies: ["MLModelUtils"],
            path: "Tests/MLModelUtilsTests"
        ),

        .testTarget(
            name: "MLModelModelsTests",
            dependencies: ["MLModelModels"],
            path: "Tests/MLModelModelsTests"
        ),

        .testTarget(
            name: "MLModelPipelinesTests",
            dependencies: ["MLModelPipelines"],
            path: "Tests/MLModelPipelinesTests"
        ),

        .testTarget(
            name: "MLModelIntegrationTests",
            dependencies: [
                "MLModel",
                "MLModelDiffusers",
            ],
            path: "Tests/MLModelIntegrationTests",
            resources: [
                .copy("Fixtures")
            ]
        ),
    ]
)
