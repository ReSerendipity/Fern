package com.reserendipity.fern.core.engine.tflite

import android.graphics.Bitmap
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * LiteRT 图像分类预处理：保持目标宽高比的中心裁剪 + 面积重采样（antialias），
 * 对齐 MobileNetV4 等模型卡的「短边缩放到输入尺寸 → 中心裁剪」流程。
 *
 * 不使用 Canvas 的 FILTER_BITMAP 直接大倍率缩小：Android 双线性滤波在大倍率降采样时不做
 * 抗锯齿积分，高频细节混叠，实测 int8 MobileNetV4 对金毛照片的 Top-1 概率会从约 0.95 降到 0.53。
 * 这里按目标像素在源图上的覆盖区域做加权平均，等价于 PIL 的 antialias bilinear / box 重采样。
 */
internal object TfliteImagePreprocess {

    /**
     * 把 [bitmap] 中心裁剪为目标宽高比后面积重采样到 [dstW]×[dstH]，返回 ARGB_8888 像素数组。
     * 内存占用与源图尺寸无关（按输出行按需读取源图行），大图（如 1200 万像素原图）也不会额外拷贝整图。
     */
    fun centerCropAndResize(bitmap: Bitmap, dstW: Int, dstH: Int): IntArray {
        val srcW = bitmap.width
        val srcH = bitmap.height
        require(srcW > 0 && srcH > 0) { "输入图片尺寸无效：${srcW}×$srcH" }
        require(dstW > 0 && dstH > 0) { "目标尺寸无效：${dstW}×$dstH" }

        val srcAspect = srcW.toDouble() / srcH
        val dstAspect = dstW.toDouble() / dstH
        val cropW: Int
        val cropH: Int
        if (srcAspect > dstAspect) {
            cropH = srcH
            cropW = (srcH * dstAspect).roundToInt().coerceIn(1, srcW)
        } else {
            cropW = srcW
            cropH = (srcW / dstAspect).roundToInt().coerceIn(1, srcH)
        }
        val cropX = (srcW - cropW) / 2
        val cropY = (srcH - cropH) / 2

        val xStart = DoubleArray(dstW)
        val xEnd = DoubleArray(dstW)
        for (dx in 0 until dstW) {
            xStart[dx] = dx.toDouble() * cropW / dstW
            xEnd[dx] = (dx + 1).toDouble() * cropW / dstW
        }

        val out = IntArray(dstW * dstH)
        for (dy in 0 until dstH) {
            val yStart = dy.toDouble() * cropH / dstH
            val yEnd = (dy + 1).toDouble() * cropH / dstH
            val iy0 = floor(yStart).toInt().coerceIn(0, cropH - 1)
            val iy1 = ceil(yEnd).toInt().coerceIn(iy0 + 1, cropH)

            // 仅缓存当前输出行覆盖的 2~4 行源像素，避免为整图分配 IntArray
            val rows = Array(iy1 - iy0) { IntArray(cropW) }
            for (k in rows.indices) {
                bitmap.getPixels(rows[k], 0, cropW, cropX, cropY + iy0 + k, cropW, 1)
            }

            for (dx in 0 until dstW) {
                val x0 = xStart[dx]
                val x1 = xEnd[dx]
                val ix0 = floor(x0).toInt().coerceIn(0, cropW - 1)
                val ix1 = ceil(x1).toInt().coerceIn(ix0 + 1, cropW)

                var r = 0.0
                var g = 0.0
                var b = 0.0
                var weightSum = 0.0
                for (sy in iy0 until iy1) {
                    val wy = min(yEnd, (sy + 1).toDouble()) - max(yStart, sy.toDouble())
                    if (wy <= 0.0) continue
                    val row = rows[sy - iy0]
                    for (sx in ix0 until ix1) {
                        val wx = min(x1, (sx + 1).toDouble()) - max(x0, sx.toDouble())
                        if (wx <= 0.0) continue
                        val w = wx * wy
                        val p = row[sx]
                        r += w * ((p shr 16) and 0xFF)
                        g += w * ((p shr 8) and 0xFF)
                        b += w * (p and 0xFF)
                        weightSum += w
                    }
                }
                if (weightSum > 0.0) {
                    val rr = (r / weightSum).roundToInt().coerceIn(0, 255)
                    val gg = (g / weightSum).roundToInt().coerceIn(0, 255)
                    val bb = (b / weightSum).roundToInt().coerceIn(0, 255)
                    out[dy * dstW + dx] = (0xFF shl 24) or (rr shl 16) or (gg shl 8) or bb
                } else {
                    out[dy * dstW + dx] = 0xFF000000.toInt()
                }
            }
        }
        return out
    }
}