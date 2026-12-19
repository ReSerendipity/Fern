package com.reserendipity.fern.core.model

/**
 * 安卓可用的 8 种端侧模型容器格式（对应调研报告 v4.1 第 15 节）。
 *
 * runnableInApp：本版 Fern 是否已接入真正能加载推理的引擎。
 *  - GGUF → llama.cpp（自编译 JNI）
 *  - ONNX → ONNX Runtime 1.20.0（图像分类，官方 Java API）+ sherpa-onnx（ASR / TTS，自编译 JNI）
 *  - LiteRT-LM → litertlm-android（Google 官方 SDK）
 *  - MNN → MNN 3.6.2 libllm（官方 Android prebuilt + 自写 JNI）
 *  - ncnn → ncnn 20261020 Vulkan/CPU（官方 Android prebuilt 静态库 + 自写 JNI，图像超分）
 *  - TFLite / LiteRT → LiteRT 1.4.2 解释器（Google Maven 官方 AAR，图像分类 / 目标检测 / 图像分割）
 *  - ExecuTorch → executorch-android 1.5.1（PyTorch 官方 AAR，XNNPACK，图像分类）
 *  - 其余 1 种：safetensors 本版只做文件识别并提示转换，UI 会明确提示"需转换"
 */
enum class ModelFormat(
    val id: String,
    val displayName: String,
    val extensions: List<String>,
    val engineName: String,
    val runnableInApp: Boolean,
    val note: String,
) {
    GGUF(
        id = "gguf",
        displayName = "GGUF",
        extensions = listOf("gguf"),
        engineName = "llama.cpp（JNI）",
        runnableInApp = true,
        note = "端侧 LLM / VLM 通用自包含格式",
    ),
    ONNX(
        id = "onnx",
        displayName = "ONNX",
        extensions = listOf("onnx"),
        engineName = "ONNX Runtime（Java）/ sherpa-onnx（JNI）",
        runnableInApp = true,
        note = "跨框架交换格式；本版用于图像分类（ONNX Runtime 1.20.0，float32 / float16 / int8·uint8 量化，支持 .onnx.data 外置权重）与 ASR / TTS 语音模型（sherpa-onnx）",
    ),
    LITERT_LM(
        id = "litertlm",
        displayName = "LiteRT-LM",
        extensions = listOf("litertlm"),
        engineName = "LiteRT-LM（Google SDK）",
        runnableInApp = true,
        note = "Google 端侧 LLM 容器（.litertlm），已接入 litertlm-android 0.19.1，支持 CPU 对话推理",
    ),
    TFLITE(
        id = "tflite",
        displayName = "TFLite / LiteRT",
        extensions = listOf("tflite", "task"),
        engineName = "LiteRT 1.4.2（TFLite 解释器）",
        runnableInApp = true,
        note = "Google LiteRT / TFLite 容器；已接入 LiteRT 1.4.2 解释器，支持图像分类（float32 NHWC）、目标检测（EfficientDet 量化输入）与图像分割（MediaPipe Selfie Multiclass 256×256 → 6 类掩码，CPU/XNNPACK）",
    ),
    MNN(
        id = "mnn",
        displayName = "MNN",
        extensions = listOf("mnn"),
        engineName = "MNN（libllm JNI）",
        runnableInApp = true,
        note = "阿里 MNN 端侧格式；已接入 MNN 3.6.2 libllm（官方 prebuilt + 自写 JNI），支持目录模型 CPU 对话推理",
    ),
    NCNN(
        id = "ncnn",
        displayName = "ncnn",
        extensions = listOf("param", "bin"),
        engineName = "ncnn（Vulkan/CPU JNI）",
        runnableInApp = true,
        note = "腾讯 ncnn 双文件格式（.param + .bin）；已接入 ncnn 20261020 官方 prebuilt（Vulkan/CPU）+ 自写 JNI，用于图像超分",
    ),
    EXECUTORCH(
        id = "pte",
        displayName = "ExecuTorch",
        extensions = listOf("pte"),
        engineName = "ExecuTorch 1.5.1（XNNPACK）",
        runnableInApp = true,
        note = "PyTorch 端侧格式；已接入 executorch-android 1.5.1（XNNPACK CPU），支持输入 1×3×384×384 的 EfficientNetV2-S 图像分类",
    ),
    SAFETENSORS(
        id = "safetensors",
        displayName = "safetensors",
        extensions = listOf("safetensors"),
        engineName = "需转换",
        runnableInApp = false,
        note = "训练/分发的原始权重，不是端侧运行时格式；需转换为 GGUF / ONNX 等",
    ),
    UNKNOWN(
        id = "unknown",
        displayName = "未知格式",
        extensions = emptyList(),
        engineName = "-",
        runnableInApp = false,
        note = "未识别为 8 种端侧格式之一",
    );

    companion object {
        val allEight: List<ModelFormat> = listOf(
            GGUF, LITERT_LM, TFLITE, ONNX, MNN, NCNN, EXECUTORCH, SAFETENSORS,
        )
    }
}