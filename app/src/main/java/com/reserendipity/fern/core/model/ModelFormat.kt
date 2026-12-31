package com.reserendipity.fern.core.model

/**
 * 安卓可用的 7 种端侧模型容器格式（对应调研报告 v4.1 第 15 节）。
 *
 * runnableInApp：本版 Fern 是否已接入真正能加载推理的引擎。
 *  - GGUF → llama.cpp（自编译 JNI；CPU 静态库 + Snapdragon 运行时 OpenCL GPU / Hexagon NPU）
 *  - ONNX → ONNX Runtime 1.29.0（图像分类，官方 Java API，支持 QNN HTP NPU）+ sherpa-onnx（ASR / TTS，自编译 JNI）
 *  - LiteRT-LM → litertlm-android（Google 官方 SDK，CPU / OpenCL GPU）
 *  - MNN → MNN 3.6.2 libllm（官方 Android prebuilt + 自写 JNI）
 *  - ncnn → ncnn 20261020 Vulkan/CPU（官方 Android prebuilt 静态库 + 自写 JNI，图像超分）
 *  - TFLite / LiteRT → LiteRT 2.5.0 解释器（Google Maven 官方 AAR，图像分类 / 目标检测 / 图像分割；litert-gpu 加速器已随包）
 *  - ExecuTorch → executorch-android-qnn 1.5.1（PyTorch 官方 AAR，XNNPACK CPU / QNN Hexagon NPU，图像分类）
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
        engineName = "llama.cpp / stable-diffusion.cpp（JNI）",
        runnableInApp = true,
        note = "端侧 LLM / 扩散模型通用自包含格式；对话页为 llama.cpp，可按模型选择 CPU / OpenCL GPU / Hexagon NPU（失败自动回退 CPU）；文生图页为内置 stable-diffusion.cpp（CPU，SD1.5 LCM GGUF）",
    ),
    ONNX(
        id = "onnx",
        displayName = "ONNX",
        extensions = listOf("onnx"),
        engineName = "ONNX Runtime（Java）/ sherpa-onnx（JNI）",
        runnableInApp = true,
        note = "跨框架交换格式；本版用于图像分类（ONNX Runtime 1.29.0，可选 QNN HTP NPU，float32 / float16 / int8·uint8 量化，支持 .onnx.data 外置权重）与 ASR / TTS 语音模型（sherpa-onnx）",
    ),
    LITERT_LM(
        id = "litertlm",
        displayName = "LiteRT-LM",
        extensions = listOf("litertlm"),
        engineName = "LiteRT-LM（Google SDK）",
        runnableInApp = true,
        note = "Google 端侧 LLM 容器（.litertlm），已接入 litertlm-android 0.19.1，支持 CPU / GPU（OpenCL）对话推理（对话页可选 GPU 加速，失败自动回退 CPU）",
    ),
    TFLITE(
        id = "tflite",
        displayName = "TFLite / LiteRT",
        extensions = listOf("tflite"),
        engineName = "LiteRT 2.5.0（TFLite 解释器）",
        runnableInApp = true,
        note = "Google LiteRT / TFLite 容器；已接入 LiteRT 2.5.0 解释器（litert-gpu 加速器已随包），支持图像分类（float32 / int8 / uint8，NHWC / NCHW 输入）、目标检测（EfficientDet 量化输入，NHWC）与图像分割（NHWC / NCHW 输入；MediaPipe Selfie 6 类、DeepLabV3 int8 21 类），三页默认 CPU/XNNPACK，均可在页面切 GPU（OpenCL），失败自动回退 CPU",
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
        engineName = "ExecuTorch 1.5.1（XNNPACK / QNN）",
        runnableInApp = true,
        note = "PyTorch 端侧格式；已接入 executorch-android-qnn 1.5.1（XNNPACK int8 模型走 CPU；QNN 导出的 .pte 在 Qualcomm Snapdragon arm64 设备上走 Hexagon NPU，非 Qualcomm 设备会明确提示并请改用 XNNPACK 版），支持输入 1×3×384×384 的 EfficientNetV2-S 图像分类",
    ),
    UNKNOWN(
        id = "unknown",
        displayName = "未知格式",
        extensions = emptyList(),
        engineName = "-",
        runnableInApp = false,
        note = "未识别为支持的端侧模型格式之一",
    ),
    ;

    companion object {
        val all: List<ModelFormat> = listOf(
            GGUF,
            LITERT_LM,
            TFLITE,
            ONNX,
            MNN,
            NCNN,
            EXECUTORCH,
        )
    }
}
