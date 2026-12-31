package com.reserendipity.fern.core.engine.detect

import android.graphics.Bitmap

/**
 * 一个检测框：坐标均为相对原图的归一化值（0..1，越界值会被裁剪），
 * 与 TFLite Detection_PostProcess 的输出顺序一致（ymin / xmin / ymax / xmax）。
 */
data class DetectedObject(
    val classIndex: Int,
    val label: String,
    val score: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
) {
    val widthFraction: Float get() = (right - left).coerceAtLeast(0f)
    val heightFraction: Float get() = (bottom - top).coerceAtLeast(0f)

    /** 归一化框的像素尺寸描述，例如「23% × 41%」 */
    val sizeLabel: String
        get() = "${(widthFraction * 100).toInt()}% × ${(heightFraction * 100).toInt()}%"
}

/** 一次目标检测推理的完整结果。 */
data class DetectionResult(
    val objects: List<DetectedObject>,
    val preprocessMs: Long,
    val inferenceMs: Long,
    val inputWidth: Int,
    val inputHeight: Int,
    /** 模型输入张量布局，检测模型目前都是 NHWC */
    val inputLayout: String,
    /** 输入张量数据类型（FLOAT32 / UINT8 / INT8） */
    val inputDtype: String,
    /** 模型内部候选框数量（max_detections，EfficientDet-Lite0 为 25） */
    val candidateCount: Int,
    val labelsSource: String?,
    val runtime: String,
    /** 应用层贪心 NMS 的 IoU 阈值（类别无关） */
    val nmsIou: Float = DetectionPostprocess.DEFAULT_NMS_IOU,
    /** 被应用层 NMS 合并掉的重复框数量（模型已做 NMS 时为 0） */
    val nmsDropped: Int = 0,
)

/** 模型加载完成后的引擎信息，用于检测页「模型与引擎」卡片。 */
data class DetectionLoadInfo(
    val modelPath: String,
    val inputShape: String,
    val inputDtype: String,
    val inputWidth: Int,
    val inputHeight: Int,
    val candidateCount: Int,
    val threads: Int,
    val loadMs: Long,
    val labelsFile: String?,
    val labelsCount: Int,
    val runtime: String,
) {
    val summaryLine: String
        get() = "$runtime · 输入 $inputShape（$inputDtype）· 候选框 $candidateCount · 加载 $loadMs ms"
}

/** 目标检测引擎接口（当前由 LiteRT / TFLite 解释器实现）。 */
interface ImageDetectionEngine {
    val isLoaded: Boolean
    val loadedModelPath: String?
    val engineName: String

    fun load(modelPath: String, threads: Int = 4, preferGpu: Boolean = false): Result<DetectionLoadInfo>

    /** 同步推理；调用方应放在 IO 线程。 */
    fun detect(bitmap: Bitmap): DetectionResult

    fun unload()
}
