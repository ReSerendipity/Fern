package com.reserendipity.fern.core.engine.segment

import android.graphics.Bitmap

/** 一个分割类别在整张图里的像素占比：类别下标、中文标签、占比（0..1）与像素数。 */
data class SegmentClassShare(
    val classIndex: Int,
    val label: String,
    val fraction: Float,
    val pixelCount: Int,
) {
    /** 例如「24.7%」 */
    val percentLabel: String get() = String.format(java.util.Locale.US, "%.1f%%", fraction * 100f)
}

/** 一次图像分割推理的完整结果（LiteRT / TFLite 解释器）。 */
data class SegmentResult(
    /** 按类别下标升序的占比列表（包含占比为 0 的类别，长度 = classes） */
    val shares: List<SegmentClassShare>,
    /** 模型原始分辨率（256×256）的逐像素类别下标，行优先，长度 = maskWidth × maskHeight，取值 0..classes-1 */
    val mask: IntArray,
    val maskWidth: Int,
    val maskHeight: Int,
    val preprocessMs: Long,
    val inferenceMs: Long,
    val inputWidth: Int,
    val inputHeight: Int,
    /** 输入张量数据类型（float32 / int8（量化）/ uint8（量化）） */
    val inputDtype: String,
    /** 模型输入张量布局：NHWC 或 NCHW */
    val inputLayout: String,
    /** 模型输出通道数，即类别数（MediaPipe Selfie Multiclass 为 6，DeepLabV3 为 21） */
    val classes: Int,
    val runtime: String,
) {
    /** 占比最大的类别（主区域） */
    val dominant: SegmentClassShare? get() = shares.maxByOrNull { it.fraction }

    /** 所有非背景类别的占比之和，即非背景主体占画面的比例（0..1） */
    val foregroundFraction: Float
        get() = shares.filter { it.classIndex != SegmentationPostprocess.BACKGROUND_CLASS }
            .sumOf { it.fraction.toDouble() }
            .toFloat()
}

/** 模型加载完成后的引擎信息，用于分割页「模型与引擎」卡片。 */
data class SegmentationLoadInfo(
    val modelPath: String,
    val inputShape: String,
    val outputShape: String,
    val inputWidth: Int,
    val inputHeight: Int,
    val classes: Int,
    val threads: Int,
    val loadMs: Long,
    val runtime: String,
    /** 输入张量数据类型：float32 / int8（量化）/ uint8（量化） */
    val inputDtype: String = "float32",
    /** 输入张量布局：NHWC 或 NCHW */
    val inputLayout: String = "NHWC",
) {
    val summaryLine: String
        get() = "$runtime · 输入 $inputShape（$inputDtype $inputLayout）· 输出 $outputShape · $classes 类 · 加载 $loadMs ms"
}

/** 图像分割引擎接口（当前由 LiteRT / TFLite 解释器实现）。 */
interface ImageSegmentationEngine {
    val isLoaded: Boolean
    val loadedModelPath: String?
    val engineName: String

    fun load(modelPath: String, threads: Int = 4, preferGpu: Boolean = false): Result<SegmentationLoadInfo>

    /** 同步推理；调用方应放在 IO 线程。 */
    fun segment(bitmap: Bitmap): SegmentResult

    fun unload()
}
