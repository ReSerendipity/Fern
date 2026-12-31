package com.reserendipity.fern.core.engine

import com.reserendipity.fern.core.model.ModelFormat

/**
 * 推理引擎适配器约定。
 * 当前真正可用的有：
 *  - GGUF     → llama.cpp（libfern_llama_cpu.so + libfern_llama_sd.so，CPU / OpenCL GPU / Hexagon NPU）
 *  - ONNX     → sherpa-onnx（libsherpa-onnx-jni.so，语音 ASR/TTS）
 *  - LiteRT-LM → litertlm-android SDK（liblitertlm_jni.so，对话）
 *  - MNN      → MNN 3.6.2 libllm（libfern_mnn_jni.so，对话）
 *  - ncnn     → ncnn 20261020 Vulkan/CPU（libfern_ncnn_jni.so，图像超分）
 *  - TFLite   → LiteRT 2.5.0 解释器（libLiteRt.so + liblitert_jni.so，图像分类 + 目标检测 + 图像分割；litert-gpu 加速器已随包）
 *  - ExecuTorch → executorch-android-qnn 1.5.1（libexecutorch.so + libqnn_executorch_backend.so，XNNPACK CPU / QNN Hexagon NPU，图像分类）
 */
interface EngineAdapter {
    val displayName: String
    val supportedFormats: Set<ModelFormat>
    val available: Boolean
    val note: String

    /** 该格式是否支持在本应用中直接加载运行 */
    fun canRun(format: ModelFormat): Boolean = available && format in supportedFormats
}

object EngineRegistry {

    val llamaCpp = object : EngineAdapter {
        override val displayName = "llama.cpp（JNI 自编译）"
        override val supportedFormats = setOf(ModelFormat.GGUF)
        override val available = true
        override val note = "对话 LLM：加载 GGUF → 流式生成"
    }

    val sherpaOnnx = object : EngineAdapter {
        override val displayName = "sherpa-onnx（JNI 自编译）"
        override val supportedFormats = setOf(ModelFormat.ONNX)
        override val available = true
        override val note = "语音：SenseVoice 离线识别 + VITS 离线合成"
    }

    val litertLm = object : EngineAdapter {
        override val displayName = "LiteRT-LM（litertlm-android 0.19.1）"
        override val supportedFormats = setOf(ModelFormat.LITERT_LM)
        override val available = true
        override val note = "对话 LLM：加载 .litertlm → 流式生成（默认 CPU 后端，对话页可切 GPU OpenCL，失败自动回退 CPU）"
    }
    val litert = object : EngineAdapter {
        override val displayName = "LiteRT（TFLite 解释器 2.5.0）"
        override val supportedFormats = setOf(ModelFormat.TFLITE)
        override val available = true
        override val note = "图像分类 / 目标检测 / 图像分割：加载 float32 / int8 / uint8 的 NHWC / NCHW 分类模型（如 MobileNetV4 float32 / int8、MobileNetV2 int8、MobileNetV3-Small int8）、带 Detection_PostProcess 的量化检测模型（EfficientDet-Lite0 320×320，NHWC）或 NHWC / NCHW 输入、单输出 [1,H,W,C] 分割模型（MediaPipe Selfie 6 类 / DeepLabV3 int8 21 类）→ Top-5、画框或彩色半透明掩码叠加（页面默认 CPU/XNNPACK，可切 GPU OpenCL，失败回退 CPU）"
    }
    val mnn = object : EngineAdapter {
        override val displayName = "MNN（libllm 3.6.2 JNI）"
        override val supportedFormats = setOf(ModelFormat.MNN)
        override val available = true
        override val note = "对话 LLM：加载 MNN 目录模型（config.json + llm.mnn + 权重 + tokenizer）→ 流式生成（默认 CPU，基准测试可切 OpenCL）"
    }
    val ncnn = object : EngineAdapter {
        override val displayName = "ncnn（Vulkan/CPU 20261020 JNI）"
        override val supportedFormats = setOf(ModelFormat.NCNN)
        override val available = true
        override val note = "图像超分：加载 .param + .bin 超分网络 → 分块推理（Vulkan GPU 优先，自动回退 CPU）"
    }
    val executorch = object : EngineAdapter {
        override val displayName = "ExecuTorch 1.5.1（XNNPACK / QNN）"
        override val supportedFormats = setOf(ModelFormat.EXECUTORCH)
        override val available = true
        override val note = "图像分类：加载 .pte（EfficientNetV2-S，输入 1×3×384×384 NCHW）→ Top-5 结果（普通 XNNPACK 模型走 CPU；QNN 导出的 .pte 仅在 Qualcomm Snapdragon arm64 设备上走 Hexagon NPU，其他设备会明确提示改用 XNNPACK 版）"
    }

    val all: List<EngineAdapter> = listOf(
        llamaCpp,
        sherpaOnnx,
        litertLm,
        litert,
        mnn,
        ncnn,
        executorch,
    )

    fun forFormat(format: ModelFormat): EngineAdapter? = all.firstOrNull { format in it.supportedFormats }
}
