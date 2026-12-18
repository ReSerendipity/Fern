package com.reserendipity.fern.core.engine.segment

import kotlin.math.roundToInt

/**
 * 图像分割后处理：纯 Kotlin，不依赖 Android / 推理引擎，可被纯 JVM 单元测试直接覆盖。
 *
 * 类别约定（MediaPipe Selfie Multiclass 256×256 实测）：
 * 输出张量 [1, 256, 256, 6] 为逐像素 6 通道原始 logits（模型末尾没有 softmax），
 * 对每个像素取 argmax 即类别：0 背景、1 头发、2 身体皮肤、3 面部皮肤、4 衣服、5 其他（配饰）。
 */
object SegmentationPostprocess {

    const val BACKGROUND_CLASS = 0

    /** 内置 6 类标签（下标 = 模型输出通道）。 */
    val LABELS: List<String> = listOf("背景", "头发", "身体皮肤", "面部皮肤", "衣服", "其他（配饰）")

    /**
     * 6 类调色板（不透明 ARGB）。背景在预览图上不着色，仅用于图例色块；
     * 其余 5 类取色相差异明显的红 / 橙 / 黄 / 蓝 / 紫，叠加半透明后仍易于区分。
     */
    val COLORS: IntArray = intArrayOf(
        0xFF90A4AE.toInt(), // 0 背景（图例用蓝灰，不在图上叠加）
        0xFFE53935.toInt(), // 1 头发 红
        0xFFFB8C00.toInt(), // 2 身体皮肤 橙
        0xFFFFD600.toInt(), // 3 面部皮肤 黄
        0xFF1E88E5.toInt(), // 4 衣服 蓝
        0xFF8E24AA.toInt(), // 5 其他（配饰） 紫
    )

    /** 预览图上叠加的半透明掩码不透明度（0..1）。 */
    const val OVERLAY_ALPHA = 0.55f

    /** 类别下标对应的不透明 ARGB 颜色；越界下标按调色板长度取模，保证不会崩溃。 */
    fun paletteColor(classIndex: Int): Int = COLORS[Math.floorMod(classIndex, COLORS.size)]

    /**
     * 逐像素 argmax：把展平的 [pixels × classes] logits 变成每像素类别下标。
     *
     * @param logits 模型输出，布局为逐像素连续存放 classes 个通道
     * @param pixelCount 像素数（H×W）
     * @param classes 类别数
     * 输入不足时剩余像素按背景（0）处理；NaN 视为最小，绝不会胜出。
     */
    fun argmaxMask(logits: FloatArray, pixelCount: Int, classes: Int): IntArray {
        if (pixelCount <= 0 || classes <= 0) return IntArray(0)
        val usable = minOf(pixelCount, logits.size / classes)
        val out = IntArray(pixelCount)
        for (p in 0 until usable) {
            val base = p * classes
            var best = 0
            var bestVal = Float.NEGATIVE_INFINITY
            for (c in 0 until classes) {
                val v = logits[base + c]
                if (v > bestVal) {
                    bestVal = v
                    best = c
                }
            }
            out[p] = best
        }
        return out
    }

    /** 统计每个类别的像素数与占比（按类别下标升序，包含占比为 0 的类别）。 */
    fun shares(mask: IntArray, classes: Int, labels: List<String> = LABELS): List<SegmentClassShare> {
        if (classes <= 0) return emptyList()
        val counts = IntArray(classes)
        var valid = 0
        for (v in mask) {
            if (v in 0 until classes) {
                counts[v]++
                valid++
            }
        }
        val total = valid.coerceAtLeast(1)
        return (0 until classes).map { c ->
            SegmentClassShare(
                classIndex = c,
                label = labels.getOrNull(c)?.takeIf { it.isNotBlank() } ?: "类别 #${c + 1}",
                fraction = counts[c].toFloat() / total,
                pixelCount = counts[c],
            )
        }
    }

    /**
     * 最近邻缩放掩码类别下标图到目标尺寸（保持类别下标离散，不做插值混合）。
     * 输入不完整或尺寸非法时，缺省区域按背景（0）处理。
     */
    fun resizeMask(
        mask: IntArray,
        maskWidth: Int,
        maskHeight: Int,
        outWidth: Int,
        outHeight: Int,
    ): IntArray {
        if (outWidth <= 0 || outHeight <= 0) return IntArray(0)
        val out = IntArray(outWidth * outHeight)
        if (maskWidth <= 0 || maskHeight <= 0 || mask.size < maskWidth * maskHeight) return out
        for (y in 0 until outHeight) {
            val sy = ((y.toLong() * maskHeight) / outHeight).toInt().coerceIn(0, maskHeight - 1)
            val srcRow = sy * maskWidth
            val dstRow = y * outWidth
            for (x in 0 until outWidth) {
                val sx = ((x.toLong() * maskWidth) / outWidth).toInt().coerceIn(0, maskWidth - 1)
                val v = mask[srcRow + sx]
                out[dstRow + x] = if (v < 0) BACKGROUND_CLASS else v
            }
        }
        return out
    }

    /**
     * 生成可直接 `Bitmap.createBitmap(pixels, outWidth, outHeight, ARGB_8888)` 的半透明覆盖层像素：
     * 掩码最近邻放大到 outWidth×outHeight，背景类保持全透明（0），其余类别取调色板颜色并乘以 alpha。
     *
     * @param alpha 0..1，默认 [OVERLAY_ALPHA]
     */
    fun overlayPixels(
        mask: IntArray,
        maskWidth: Int,
        maskHeight: Int,
        outWidth: Int,
        outHeight: Int,
        alpha: Float = OVERLAY_ALPHA,
    ): IntArray {
        val resized = resizeMask(mask, maskWidth, maskHeight, outWidth, outHeight)
        if (resized.isEmpty()) return resized
        val a = (alpha.coerceIn(0f, 1f) * 255f).roundToInt() and 0xFF
        return IntArray(resized.size) { i ->
            val cls = resized[i]
            if (cls == BACKGROUND_CLASS || a == 0) {
                0
            } else {
                (a shl 24) or (paletteColor(cls) and 0x00FFFFFF)
            }
        }
    }
}