# Getting Started with MLModel Development

## 📋 Quick Reference

### Build Commands

```bash
# Build the project
swift build

# Run tests
swift test

# Build for release
swift build -c release

# Clean build artifacts
swift package clean

# Generate Xcode project
swift package generate-xcodeproj
```

### Project Files

```
MLModel/
├── SPECIFICATION.md              ← Complete API specification
├── IMPLEMENTATION_ROADMAP.md     ← Detailed implementation plan
├── README.md                     ← Project overview
├── GETTING_STARTED.md            ← This file
├── Package.swift                 ← SPM configuration
└── Sources/
    ├── MLModelCore/
    │   └── Configuration/
    │       ├── TaskType.swift             ← IMPLEMENTED ✅
    │       └── ModelConfiguration.swift   ← IMPLEMENTED ✅
    ├── MLModelEngines/
    ├── MLModelUtils/
    ├── MLModelModels/
    ├── MLModelPipelines/
    ├── MLModelDiffusers/
    └── MLModel/
```

## Testing Your Implementation

Create test files as you implement:

```swift
// Tests/MLModelCoreTests/ConfigurationTests.swift
import XCTest
@testable import MLModelCore

final class ConfigurationTests: XCTestCase {
    func testVisionConfigDecoding() throws {
        let json = """
        {
            "model_type": "vit",
            "image_size": 224,
            "num_classes": 1000
        }
        """

        let data = json.data(using: .utf8)!
        let config = try JSONDecoder().decode(VisionConfig.self, from: data)

        XCTAssertEqual(config.modelType, "vit")
        XCTAssertEqual(config.imageSize, 224)
        XCTAssertEqual(config.numClasses, 1000)
    }
}
```

Run tests with:
```bash
swift test
```

## 💡 Development Tips

### 1. Use Xcode for Development

Generate an Xcode project:
```bash
swift package generate-xcodeproj
open MLModel.xcodeproj
```

Or open directly in Xcode 15+:
```bash
open Package.swift
```

### 2. Follow the Implementation Roadmap

See `IMPLEMENTATION_ROADMAP.md` for the detailed implementation plan. It includes:
- Phase-by-phase breakdown
- Estimated timelines
- Completion criteria
- Code examples

### 3. Check the Specification

`SPECIFICATION.md` contains:
- Complete API definitions
- All 50+ supported tasks
- Usage examples
- Architecture details

### 4. Write Tests First

Follow TDD (Test-Driven Development):
```swift
// 1. Write the test
func testModelDownload() async throws {
    let repo = HuggingFaceRepository.shared
    let url = try await repo.download(modelID: "test/model", revision: nil)
    XCTAssertTrue(FileManager.default.fileExists(atPath: url.path))
}

// 2. Implement the feature
// 3. Make the test pass
```

### 5. Use Swift Concurrency

All APIs should use async/await:
```swift
// Good ✅
func download(modelID: String) async throws -> URL

// Avoid ❌
func download(modelID: String, completion: (Result<URL, Error>) -> Void)
```

### 6. Add Documentation

Use DocC-style documentation:
```swift
/// Downloads a model from the HuggingFace Hub
///
/// This method will first check the local cache. If the model is not cached,
/// it will download it from the HuggingFace Hub and store it locally.
///
/// - Parameters:
///   - modelID: The model identifier (e.g., "bert-base-uncased")
///   - revision: Optional git revision (branch, tag, or commit hash)
/// - Returns: URL to the downloaded model directory
/// - Throws: `RepositoryError` if download fails
public func download(modelID: String, revision: String?) async throws -> URL
```

## 📚 Resources

### Documentation
- [Swift Package Manager](https://swift.org/package-manager/)
- [CoreML Documentation](https://developer.apple.com/documentation/coreml)
- [MLX Swift](https://github.com/ml-explore/mlx-swift)
- [HuggingFace Hub](https://huggingface.co/docs/hub/index)

### Code Style
- Follow [Swift API Design Guidelines](https://swift.org/documentation/api-design-guidelines/)
- Use [SwiftFormat](https://github.com/nicklockwood/SwiftFormat) for formatting
- Use [SwiftLint](https://github.com/realm/SwiftLint) for linting

### Community
- [Swift Forums](https://forums.swift.org)
- [HuggingFace Community](https://huggingface.co/join/discord)

## ❓ FAQ

### Q: How do I test my code?
**A:** Add tests in `Tests/MLModelCoreTests/` and run `swift test`.

### Q: Can I use external dependencies?
**A:** Yes, but prefer Apple frameworks when possible. Add dependencies to `Package.swift`.

### Q: How do I handle errors?
**A:** Use Swift's error handling with custom error types. See `ConfigurationError` for an example.

## 🆘 Getting Help

If you get stuck:

1. **Check the documentation**
   - `SPECIFICATION.md` for API details
   - `IMPLEMENTATION_ROADMAP.md` for implementation guidance

2. **Run diagnostics**
   ```bash
   swift build --verbose
   swift test --verbose
   ```

3. **Check build logs**
   ```bash
   cat .build/debug.yaml
   ```

4. **Verify structure**
   ```bash
   swift package describe
   ```
