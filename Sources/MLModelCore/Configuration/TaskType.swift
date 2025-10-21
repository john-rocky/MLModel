/// Task types supported by MLModel
///
/// This enum defines all the machine learning tasks that can be performed
/// with the MLModel framework, organized by modality.
public enum TaskType: String, Codable, Sendable {
    // MARK: - NLP Tasks

    /// Text classification (sentiment analysis, topic classification, etc.)
    case textClassification = "text-classification"

    /// Zero-shot text classification
    case zeroShotClassification = "zero-shot-classification"

    /// Text generation (GPT-style models)
    case textGeneration = "text-generation"

    /// Question answering
    case questionAnswering = "question-answering"

    /// Text summarization
    case summarization = "summarization"

    /// Machine translation
    case translation = "translation"

    /// Fill mask (masked language modeling)
    case fillMask = "fill-mask"

    /// Token classification (NER, POS tagging)
    case tokenClassification = "token-classification"

    /// Sentence similarity / semantic textual similarity
    case sentenceSimilarity = "sentence-similarity"

    /// Text feature extraction (embeddings)
    case textFeatureExtraction = "feature-extraction"

    /// Conversational AI (chatbots)
    case conversational = "conversational"

    // MARK: - Vision Tasks

    /// Image classification
    case imageClassification = "image-classification"

    /// Zero-shot image classification
    case zeroShotImageClassification = "zero-shot-image-classification"

    /// Object detection
    case objectDetection = "object-detection"

    /// Zero-shot object detection
    case zeroShotObjectDetection = "zero-shot-object-detection"

    /// Image segmentation
    case imageSegmentation = "image-segmentation"

    /// Instance segmentation
    case instanceSegmentation = "instance-segmentation"

    /// Panoptic segmentation
    case panopticSegmentation = "panoptic-segmentation"

    /// Depth estimation
    case depthEstimation = "depth-estimation"

    /// Image-to-text (image captioning)
    case imageToText = "image-to-text"

    /// Optical character recognition
    case opticalCharacterRecognition = "ocr"

    /// Pose estimation / keypoint detection
    case poseEstimation = "pose-estimation"

    /// Face detection
    case faceDetection = "face-detection"

    /// Face recognition
    case faceRecognition = "face-recognition"

    /// Image super resolution
    case imageSuperResolution = "image-super-resolution"

    /// Image denoising
    case imageDenoising = "image-denoising"

    /// Style transfer
    case styleTransfer = "style-transfer"

    /// Background removal
    case backgroundRemoval = "background-removal"

    /// Table detection
    case tableDetection = "table-detection"

    /// Video classification
    case videoClassification = "video-classification"

    /// Image feature extraction
    case imageFeatureExtraction = "image-feature-extraction"

    // MARK: - Audio Tasks

    /// Automatic speech recognition
    case automaticSpeechRecognition = "automatic-speech-recognition"

    /// Audio classification
    case audioClassification = "audio-classification"

    /// Zero-shot audio classification
    case zeroShotAudioClassification = "zero-shot-audio-classification"

    /// Text-to-speech
    case textToSpeech = "text-to-speech"

    /// Text-to-audio (music generation)
    case textToAudio = "text-to-audio"

    /// Audio-to-audio
    case audioToAudio = "audio-to-audio"

    /// Voice conversion
    case voiceConversion = "voice-conversion"

    /// Speaker diarization
    case speakerDiarization = "speaker-diarization"

    /// Audio feature extraction
    case audioFeatureExtraction = "audio-feature-extraction"

    // MARK: - Multimodal Tasks

    /// Image-text (CLIP-style models)
    case imageText = "image-text"

    /// Visual question answering
    case visualQuestionAnswering = "visual-question-answering"

    /// Document question answering
    case documentQuestionAnswering = "document-question-answering"

    /// Text-to-video
    case textToVideo = "text-to-video"

    /// Video-to-text (video captioning)
    case videoToText = "video-to-text"

    /// Audio-visual
    case audioVisual = "audio-visual"

    // MARK: - Diffusion Tasks

    /// Text-to-image (Stable Diffusion)
    case textToImage = "text-to-image"

    /// Image-to-image
    case imageToImage = "image-to-image"

    /// Inpainting
    case inpainting = "inpainting"

    /// ControlNet
    case controlnet = "controlnet"

    /// Depth-to-image
    case depthToImage = "depth-to-image"

    /// Image upscaling
    case imageUpscaling = "image-upscaling"

    // MARK: - Helper Methods

    /// Returns the modality category for this task
    public var modality: Modality {
        switch self {
        case .textClassification, .zeroShotClassification, .textGeneration,
             .questionAnswering, .summarization, .translation, .fillMask,
             .tokenClassification, .sentenceSimilarity, .textFeatureExtraction,
             .conversational:
            return .nlp

        case .imageClassification, .zeroShotImageClassification, .objectDetection,
             .zeroShotObjectDetection, .imageSegmentation, .instanceSegmentation,
             .panopticSegmentation, .depthEstimation, .imageToText,
             .opticalCharacterRecognition, .poseEstimation, .faceDetection,
             .faceRecognition, .imageSuperResolution, .imageDenoising,
             .styleTransfer, .backgroundRemoval, .tableDetection,
             .videoClassification, .imageFeatureExtraction:
            return .vision

        case .automaticSpeechRecognition, .audioClassification,
             .zeroShotAudioClassification, .textToSpeech, .textToAudio,
             .audioToAudio, .voiceConversion, .speakerDiarization,
             .audioFeatureExtraction:
            return .audio

        case .imageText, .visualQuestionAnswering, .documentQuestionAnswering,
             .textToVideo, .videoToText, .audioVisual:
            return .multimodal

        case .textToImage, .imageToImage, .inpainting, .controlnet,
             .depthToImage, .imageUpscaling:
            return .diffusion
        }
    }

    /// Returns true if this task is a generative task
    public var isGenerative: Bool {
        switch self {
        case .textGeneration, .textToImage, .imageToImage, .inpainting,
             .controlnet, .depthToImage, .imageUpscaling, .textToSpeech,
             .textToAudio, .textToVideo:
            return true
        default:
            return false
        }
    }
}

/// Modality categories for ML tasks
public enum Modality: String, Codable, Sendable {
    case nlp
    case vision
    case audio
    case multimodal
    case diffusion
}
