package com.reserendipity.fern.core.engine.segment

import kotlin.math.abs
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

    /** 内置 MediaPipe Selfie Multiclass 6 类标签（下标 = 模型输出通道）。 */
    val LABELS: List<String> = listOf("背景", "头发", "身体皮肤", "面部皮肤", "衣服", "其他（配饰）")

    /**
     * PASCAL VOC 21 类标签（下标 = 模型输出通道；DeepLabV3 int8 使用）。
     * 0 背景，1 飞机 … 12 狗、15 人 … 20 电视。
     */
    val PASCAL_VOC_LABELS: List<String> = listOf(
        "背景", "飞机", "自行车", "鸟", "船", "瓶子", "公交车", "汽车", "猫", "椅子", "牛",
        "餐桌", "狗", "马", "摩托车", "人", "盆栽", "羊", "沙发", "火车", "电视",
    )

    /** 按类别数返回内置标签；未知类别数返回空列表，由 [shares] 回退为「类别 #n」。 */
    fun labelsFor(classes: Int): List<String> = when (classes) {
        LABELS.size -> LABELS
        PASCAL_VOC_LABELS.size -> PASCAL_VOC_LABELS
        else -> emptyList()
    }

    /**
     * 基础 6 类调色板（不透明 ARGB）。背景在预览图上不着色，仅用于图例色块；
     * 其余 5 类取色相差异明显的红 / 橙 / 黄 / 蓝 / 紫，叠加半透明后仍易于区分。
     * 超过 6 类（如 PASCAL VOC 21 类）时由 [paletteColor] 按黄金角生成其余类别的颜色。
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

    /**
     * 类别下标对应的不透明 ARGB 颜色：
     * - 0..5 保持与内置 6 类人像分割一致的固定配色；
     * - 6 及以上按黄金角（137.508°）在 HSV 色环上生成不同色相，保证 21 类语义分割也能区分；
     * - 负数按 6 类调色板取模，保证不会崩溃。
     */
    fun paletteColor(classIndex: Int): Int {
        if (classIndex < COLORS.size) return COLORS[Math.floorMod(classIndex, COLORS.size)]
        val hue = (classIndex * 137.508f) % 360f
        return hsvToArgb(hue = hue, saturation = 0.62f, value = 0.88f)
    }

    private fun hsvToArgb(hue: Float, saturation: Float, value: Float): Int {
        val h = ((hue % 360f) + 360f) % 360f
        val c = value * saturation
        val x = c * (1f - abs((h / 60f) % 2f - 1f))
        val m = value - c
        val sector = (h / 60f).toInt().coerceIn(0, 5)
        val (r1, g1, b1) = when (sector) {
            0 -> Triple(c, x, 0f)
            1 -> Triple(x, c, 0f)
            2 -> Triple(0f, c, x)
            3 -> Triple(0f, x, c)
            4 -> Triple(x, 0f, c)
            else -> Triple(c, 0f, x)
        }
        val r = ((r1 + m) * 255f).roundToInt().coerceIn(0, 255)
        val g = ((g1 + m) * 255f).roundToInt().coerceIn(0, 255)
        val b = ((b1 + m) * 255f).roundToInt().coerceIn(0, 255)
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }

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

    /**
     * 量化输出（int8 / uint8）逐像素 argmax：scale 为正时量化码的大小顺序与反量化后的 logits 一致，
     * 可直接比较原始码值，无需展开成 FloatArray。输入不足时剩余像素按背景（0）处理。
     *
     * @param codes 模型原始输出字节，布局为逐像素连续存放 classes 个通道
     * @param unsigned true 表示 uint8（0..255），false 表示 int8（-128..127）
     */
    fun argmaxMaskFromQuantized(
        codes: ByteArray,
        pixelCount: Int,
        classes: Int,
        unsigned: Boolean,
    ): IntArray {
        if (pixelCount <= 0 || classes <= 0) return IntArray(0)
        val usable = minOf(pixelCount, codes.size / classes)
        val out = IntArray(pixelCount)
        for (p in 0 until usable) {
            val base = p * classes
            var best = 0
            var bestVal = Int.MIN_VALUE
            for (c in 0 until classes) {
                val raw = codes[base + c].toInt()
                val v = if (unsigned) raw and 0xFF else raw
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
    fun shares(mask: IntArray, classes: Int, labels: List<String> = labelsFor(classes)): List<SegmentClassShare> {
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

    /**
     * 把半透明掩码「烧录」进原图像素，得到可直接编码为不透明 PNG 的 ARGB 像素（与页面预览效果一致）：
     * 掩码最近邻放大到 outWidth×outHeight；背景类（或 alpha ≤ 0）保持源图像素 RGB；
     * 其余类别按 [alpha] 把调色板颜色与源像素逐通道混合，输出 alpha 固定为 0xFF。
     *
     * @param sourcePixels 与输出同尺寸的源图像素（ARGB_8888，行优先，长度至少 outWidth×outHeight）
     * @param alpha 0..1，默认 [OVERLAY_ALPHA]
     */
    fun compositePixels(
        sourcePixels: IntArray,
        mask: IntArray,
        maskWidth: Int,
        maskHeight: Int,
        outWidth: Int,
        outHeight: Int,
        alpha: Float = OVERLAY_ALPHA,
    ): IntArray {
        if (outWidth <= 0 || outHeight <= 0) return IntArray(0)
        val size = outWidth * outHeight
        val out = IntArray(size)
        val a = (alpha.coerceIn(0f, 1f) * 255f).roundToInt()
        val resized = resizeMask(mask, maskWidth, maskHeight, outWidth, outHeight)
        val valid = minOf(size, sourcePixels.size)
        for (i in 0 until valid) {
            val src = sourcePixels[i]
            val cls = if (i < resized.size) resized[i] else BACKGROUND_CLASS
            out[i] = if (cls == BACKGROUND_CLASS || a <= 0) {
                (src and 0x00FFFFFF) or 0xFF000000.toInt()
            } else {
                blendOpaque(src, paletteColor(cls), a)
            }
        }
        return out
    }

    /**
     * 生成透明背景抠图的 ARGB 像素：掩码最近邻放大到 outWidth×outHeight；
     * 背景类（含负下标）输出全透明 0x00000000，非背景类保留源图像素 RGB 并把 alpha 置为 0xFF。
     *
     * @param sourcePixels 与输出同尺寸的源图像素（ARGB_8888，行优先，长度至少 outWidth×outHeight）
     */
    fun cutoutPixels(
        sourcePixels: IntArray,
        mask: IntArray,
        maskWidth: Int,
        maskHeight: Int,
        outWidth: Int,
        outHeight: Int,
    ): IntArray {
        if (outWidth <= 0 || outHeight <= 0) return IntArray(0)
        val size = outWidth * outHeight
        val out = IntArray(size)
        val resized = resizeMask(mask, maskWidth, maskHeight, outWidth, outHeight)
        val valid = minOf(size, sourcePixels.size)
        for (i in 0 until valid) {
            val cls = if (i < resized.size) resized[i] else BACKGROUND_CLASS
            out[i] = if (cls == BACKGROUND_CLASS) {
                0
            } else {
                (sourcePixels[i] and 0x00FFFFFF) or 0xFF000000.toInt()
            }
        }
        return out
    }

    /** 不透明像素按 alpha/255 叠加色调色板颜色：round((src×(255-a) + color×a) / 255)，输出 alpha 0xFF。 */
    private fun blendOpaque(src: Int, color: Int, alpha: Int): Int {
        val inv = 255 - alpha
        val r = (((src ushr 16) and 0xFF) * inv + ((color ushr 16) and 0xFF) * alpha + 127) / 255
        val g = (((src ushr 8) and 0xFF) * inv + ((color ushr 8) and 0xFF) * alpha + 127) / 255
        val b = ((src and 0xFF) * inv + (color and 0xFF) * alpha + 127) / 255
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }
}
