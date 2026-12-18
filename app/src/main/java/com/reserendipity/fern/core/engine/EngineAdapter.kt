package com.reserendipity.fern.core.engine

import com.reserendipity.fern.core.model.ModelFormat

/**
 * 推理引擎适配器约定。
 * 当前真正可用的有：
 *  - GGUF     → llama.cpp（libfern_llama.so）
 *  - ONNX     → sherpa-onnx（libsherpa-onnx-jni.so，语音 ASR/TTS）
 *  - LiteRT-LM → litertlm-android SDK（liblitertlm_jni.so，对话）
 *  - MNN      → MNN 3.6.2 libllm（libfern_mnn_jni.so，对话）
 *  - ncnn     → ncnn 20261020 Vulkan/CPU（libfern_ncnn_jni.so，图像超分）
 *  - TFLite   → LiteRT 1.4.2 解释器（libtensorflowlite_jni.so，图像分类 + 目标检测 + 图像分割）
 *  - ExecuTorch → executorch-android 1.5.1（libexecutorch.so，XNNPACK，图像分类）
 * 仅 safetensors 以 available=false 的占位适配器存在，只做识别并提示转换。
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

    private fun placeholder(name: String, format: ModelFormat, note: String) = object : EngineAdapter {
        override val displayName = name
        override val supportedFormats = setOf(format)
        override val available = false
        override val note = note
    }

    /** safetensors 不是端侧运行时格式，仅提示转换为 GGUF / ONNX。 */
    val safetensors = placeholder("需转换（safetensors）", ModelFormat.SAFETENSORS, "原始权重容器，需转换为 GGUF / ONNX 等运行时格式")

    val litertLm = object : EngineAdapter {
        override val displayName = "LiteRT-LM（litertlm-android 0.19.1）"
        override val supportedFormats = setOf(ModelFormat.LITERT_LM)
        override val available = true
        override val note = "对话 LLM：加载 .litertlm → 流式生成（CPU 后端）"
    }
    val litert = object : EngineAdapter {
        override val displayName = "LiteRT（TFLite 解释器 1.4.2）"
        override val supportedFormats = setOf(ModelFormat.TFLITE)
        override val available = true
        override val note = "图像分类 / 目标检测 / 图像分割：加载 float32 NHWC 分类模型（如 MobileNetV4 224×224）、带 Detection_PostProcess 的量化检测模型（EfficientDet-Lite0 320×320）或单输出 [1,H,W,C] 分割模型（MediaPipe Selfie Multiclass 256×256 → 6 类掩码）→ Top-5、画框或彩色半透明掩码叠加（CPU/XNNPACK）"
    }
    val mnn = object : EngineAdapter {
        override val displayName = "MNN（libllm 3.6.2 JNI）"
        override val supportedFormats = setOf(ModelFormat.MNN)
        override val available = true
        override val note = "对话 LLM：加载 MNN 目录模型（config.json + llm.mnn + 权重 + tokenizer）→ 流式生成（CPU）"
    }
    val ncnn = object : EngineAdapter {
        override val displayName = "ncnn（Vulkan/CPU 20261020 JNI）"
        override val supportedFormats = setOf(ModelFormat.NCNN)
        override val available = true
        override val note = "图像超分：加载 .param + .bin 超分网络 → 分块推理（Vulkan GPU 优先，自动回退 CPU）"
    }
    val executorch = object : EngineAdapter {
        override val displayName = "ExecuTorch 1.5.1（XNNPACK）"
        override val supportedFormats = setOf(ModelFormat.EXECUTORCH)
        override val available = true
        override val note = "图像分类：加载 .pte（EfficientNetV2-S，输入 1×3×384×384 NCHW）→ Top-5 结果（XNNPACK CPU）"
    }

    val all: List<EngineAdapter> = listOf(
        llamaCpp, sherpaOnnx, litertLm, litert, mnn, ncnn, executorch,
    )

    fun forFormat(format: ModelFormat): EngineAdapter? = all.firstOrNull { format in it.supportedFormats }
}