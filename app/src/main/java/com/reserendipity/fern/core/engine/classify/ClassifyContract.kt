package com.reserendipity.fern.core.engine.classify

import android.graphics.Bitmap

/** 一条 Top-K 分类结果：类别下标、展示用标签与 softmax 概率。 */
data class ClassPrediction(
    val index: Int,
    val label: String,
    val probability: Float,
)

/** 一次图像分类推理的完整结果（LiteRT / ExecuTorch 共用）。 */
data class ClassifyResult(
    val predictions: List<ClassPrediction>,
    val preprocessMs: Long,
    val inferenceMs: Long,
    val inputWidth: Int,
    val inputHeight: Int,
    val outputCount: Int,
    val labelsSource: String?,
    val threads: Int,
    /** 例如「LiteRT 2.5.0 · CPU/XNNPACK · 4 线程」或「ExecuTorch 1.5.1 · XNNPACK（CPU）」 */
    val runtime: String,
    /** 模型输入张量布局：NHWC 或 NCHW */
    val inputLayout: String,
    /** 输入张量元素类型：float32 / float16 / int8（量化）/ uint8（量化） */
    val inputDtype: String = "float32",
)

/** 模型加载完成后的引擎信息，用于分类页「模型与引擎」卡片。 */
data class ClassifyLoadInfo(
    val modelPath: String,
    val inputShape: String,
    val outputShape: String,
    val inputWidth: Int,
    val inputHeight: Int,
    val outputCount: Int,
    val threads: Int,
    val loadMs: Long,
    val labelsFile: String?,
    val labelsCount: Int,
    val runtime: String,
    val inputLayout: String,
    /** 可选：输入张量元素类型（ONNX 引擎用于展示 float32 / float16 / int8（量化）等） */
    val inputDtype: String? = null,
) {
    val summaryLine: String
        get() = "$runtime · 输入 $inputShape（$inputLayout${inputDtype?.let { " · $it" } ?: ""}）· 输出 $outputShape · 加载 $loadMs ms"
}

/** 图像分类引擎统一接口：LiteRT（TFLite）与 ExecuTorch 各自实现，由分类页按模型格式分发。 */
interface ImageClassifyEngine {
    val isLoaded: Boolean
    val loadedModelPath: String?
    val engineName: String

    fun load(modelPath: String, threads: Int = 4, preferGpu: Boolean = false): Result<ClassifyLoadInfo>

    /** 同步推理；调用方应放在 IO 线程。 */
    fun classify(bitmap: Bitmap): ClassifyResult

    fun unload()
}
