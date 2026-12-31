package com.reserendipity.fern.core.engine.litert

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor

/**
 * LiteRT（TFLite）量化 I/O 与图像预处理契约：纯 Kotlin，不依赖 Android / LiteRT 原生库，
 * 可被纯 JVM 单元测试覆盖。
 *
 * 量化输入模型的预处理方式由输入张量的量化参数（scale / zeroPoint / 取值范围）推断：
 *  - [0, 1]（如 scale=1/255、int8 zp=-128 或 uint8 zp=0）→ 直接喂像素 / 255
 *  - [-1, 1]（如 scale=1/127.5、int8 zp=-1 或 scale=1/128、uint8 zp=127）→ 像素 / 127.5 - 1
 *  - 其他（如 ImageNet 归一化后的 scale≈0.018、zp≈-14）→ 外部按 ImageNet mean/std 归一化后再量化
 * 非量化（float32）输入直接使用调用方给的默认预处理，不改变既有 float32 模型的行为。
 */
object LiteRtQuantContract {

    /** 图像像素在送入模型前的预处理方式。 */
    enum class PixelPreprocess(val label: String) {
        /** 像素 / 255，范围 [0, 1]。 */
        PIXEL_0_1("pixel/255"),

        /** 像素 / 127.5 - 1，范围 [-1, 1]。 */
        PIXEL_NEG1_1("pixel/127.5-1"),

        /** (像素 / 255 - mean) / std（ImageNet）。 */
        IMAGENET_MEAN_STD("ImageNet mean/std"),
    }

    /** 量化输入可表示实数范围与标准图像归一化范围的容差（量化步长通常 ≤ 0.02）。 */
    private const val RANGE_TOLERANCE = 0.06f

    /**
     * 推断输入预处理方式。
     *
     * @param quantized 输入张量是否为 int8 / uint8 量化类型
     * @param scale 输入量化 scale（非量化时忽略）
     * @param zeroPoint 输入量化 zeroPoint（非量化时忽略）
     * @param qMin 量化类型最小值（int8=-128、uint8=0）
     * @param qMax 量化类型最大值（int8=127、uint8=255）
     * @param floatDefault 非量化输入时沿用的既有预处理方式
     */
    fun inferPreprocess(
        quantized: Boolean,
        scale: Float,
        zeroPoint: Int,
        qMin: Int,
        qMax: Int,
        floatDefault: PixelPreprocess,
    ): PixelPreprocess {
        if (!quantized || !(scale > 0f)) return floatDefault
        val lo = (qMin - zeroPoint) * scale
        val hi = (qMax - zeroPoint) * scale
        return when {
            near(lo, 0f) && near(hi, 1f) -> PixelPreprocess.PIXEL_0_1
            near(lo, -1f) && near(hi, 1f) -> PixelPreprocess.PIXEL_NEG1_1
            // 少数模型直接把 0..255 像素码作为实数域量化（scale=1、zp=0）；像素 / 255 后再量化等价
            near(lo, 0f) && near(hi, 255f) -> PixelPreprocess.PIXEL_0_1
            else -> PixelPreprocess.IMAGENET_MEAN_STD
        }
    }

    /**
     * 按预处理方式把 8 位通道值转换为送入模型（或再量化）的实数值。
     * 只有 [PixelPreprocess.IMAGENET_MEAN_STD] 会用到 [mean] / [std]。
     */
    fun channelValue(
        preprocess: PixelPreprocess,
        channel8: Int,
        mean: Float = 0f,
        std: Float = 1f,
    ): Float {
        val p = channel8.coerceIn(0, 255)
        return when (preprocess) {
            PixelPreprocess.PIXEL_0_1 -> p / 255f
            PixelPreprocess.PIXEL_NEG1_1 -> p / 127.5f - 1f
            PixelPreprocess.IMAGENET_MEAN_STD -> (p / 255f - mean) / std
        }
    }

    /**
     * 实数 → 量化整数：先对 `value / scale` 做 round-half-away-from-zero，再加 `zeroPoint` 并裁剪到 `[qMin, qMax]`。
     * 与模型卡常见的「round half away from zero before adding zero_point」对齐：
     * 先加 zeroPoint 再舍入会在恰好半值时向零偏一格（Kotlin `roundToInt` 对负半值向零舍入同理）。
     */
    fun quantize(
        value: Float,
        scale: Float,
        zeroPoint: Int,
        qMin: Int,
        qMax: Int,
    ): Int {
        if (!(scale > 0f) || value.isNaN()) return zeroPoint.coerceIn(qMin, qMax)
        val scaled = value / scale
        val rounded = if (scaled >= 0f) floor(scaled + 0.5f) else ceil(scaled - 0.5f)
        return (rounded.toInt() + zeroPoint).coerceIn(qMin, qMax)
    }

    /** 量化整数 → 实数：`(value - zeroPoint) * scale`。 */
    fun dequantize(value: Int, scale: Float, zeroPoint: Int): Float = (value - zeroPoint) * scale

    private fun near(a: Float, b: Float): Boolean = abs(a - b) <= RANGE_TOLERANCE
}
