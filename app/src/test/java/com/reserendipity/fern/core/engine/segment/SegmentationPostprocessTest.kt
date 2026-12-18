package com.reserendipity.fern.core.engine.segment

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.roundToInt

/** 校验图像分割后处理：逐像素 argmax、6 类占比统计、最近邻缩放与半透明覆盖层配色。 */
class SegmentationPostprocessTest {

    @Test
    fun labels_and_palette_cover_six_classes() {
        assertEquals(listOf("背景", "头发", "身体皮肤", "面部皮肤", "衣服", "其他（配饰）"), SegmentationPostprocess.LABELS)
        assertEquals(6, SegmentationPostprocess.COLORS.size)
        assertEquals(SegmentationPostprocess.COLORS[0], SegmentationPostprocess.paletteColor(0))
        assertEquals(SegmentationPostprocess.COLORS[5], SegmentationPostprocess.paletteColor(5))
        // 越界下标按调色板长度取模，不抛异常
        assertEquals(SegmentationPostprocess.COLORS[0], SegmentationPostprocess.paletteColor(6))
        assertEquals(SegmentationPostprocess.COLORS[5], SegmentationPostprocess.paletteColor(-1))
        // 每类颜色互不相同
        assertEquals(6, SegmentationPostprocess.COLORS.toSet().size)
    }

    @Test
    fun argmax_picks_largest_logit_per_pixel() {
        // 3 个像素 × 6 类：背景、面部皮肤（第 3 通道）、衣服（第 4 通道）
        val logits = floatArrayOf(
            // 像素 0：背景最大
            2.0f, 0.1f, -1.0f, 0.5f, 0.2f, 0.0f,
            // 像素 1：面部皮肤（3）最大
            -2.0f, 0.3f, 0.1f, 3.2f, 0.4f, 0.9f,
            // 像素 2：衣服（4）最大
            0.0f, 0.0f, 0.0f, 0.0f, 1.5f, 1.4f,
        )
        assertArrayEquals(
            intArrayOf(0, 3, 4),
            SegmentationPostprocess.argmaxMask(logits, pixelCount = 3, classes = 6),
        )
    }

    @Test
    fun argmax_treats_nan_as_never_winning_and_handles_short_input() {
        // 像素 0：第 0 通道 NaN，第 2 通道 0.5 胜出；像素 1：全是 NaN → 回退背景（0）；像素 2：logits 缺失 → 背景（0）
        val logits = floatArrayOf(
            Float.NaN, 0.1f, 0.5f, -0.2f, 0.0f, 0.3f,
            Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN,
        )
        assertArrayEquals(
            intArrayOf(2, 0, 0),
            SegmentationPostprocess.argmaxMask(logits, pixelCount = 3, classes = 6),
        )
        // 非法参数
        assertEquals(0, SegmentationPostprocess.argmaxMask(logits, pixelCount = 0, classes = 6).size)
        assertEquals(0, SegmentationPostprocess.argmaxMask(logits, pixelCount = 3, classes = 0).size)
    }

    @Test
    fun shares_count_pixels_and_fractions() {
        // 10 个像素：背景 2、头发 1、身体皮肤 1、面部皮肤 3、衣服 2、其他 1
        val mask = intArrayOf(0, 0, 1, 2, 3, 3, 3, 4, 4, 5)
        val shares = SegmentationPostprocess.shares(mask, classes = 6)

        assertEquals(6, shares.size)
        assertEquals(10, shares.sumOf { it.pixelCount })
        assertEquals(1f, shares.sumOf { it.fraction.toDouble() }.toFloat(), 1e-6f)
        assertEquals(0, shares[0].classIndex)
        assertEquals("背景", shares[0].label)
        assertEquals(2, shares[0].pixelCount)
        assertEquals(0.2f, shares[0].fraction, 1e-6f)
        assertEquals("20.0%", shares[0].percentLabel)
        assertEquals("面部皮肤", shares[3].label)
        assertEquals(3, shares[3].pixelCount)
        assertEquals("30.0%", shares[3].percentLabel)
        assertEquals("其他（配饰）", shares[5].label)
        assertEquals("10.0%", shares[5].percentLabel)

        // 越界类别下标被忽略（只统计合法像素）；空掩码时占比全 0
        val dirty = SegmentationPostprocess.shares(intArrayOf(1, 9, -3, 1), classes = 6)
        assertEquals(2, dirty.sumOf { it.pixelCount })
        assertEquals(2, dirty[1].pixelCount)
        assertEquals(1f, dirty[1].fraction, 1e-6f)
        assertEquals(0, dirty[2].pixelCount)
        assertTrue(SegmentationPostprocess.shares(IntArray(0), classes = 6).all { it.fraction == 0f && it.pixelCount == 0 })
        assertTrue(SegmentationPostprocess.shares(mask, classes = 0).isEmpty())

        // 标签缺失时回退为「类别 #n」
        val fallback = SegmentationPostprocess.shares(intArrayOf(0, 1), classes = 2, labels = listOf("背景"))
        assertEquals("背景", fallback[0].label)
        assertEquals("类别 #2", fallback[1].label)
    }

    @Test
    fun resize_nearest_keeps_discrete_classes_and_handles_bad_dims() {
        // 2×2 → 4×4：每个源像素放大成 2×2 方块
        val mask = intArrayOf(
            0, 1,
            2, 3,
        )
        val resized = SegmentationPostprocess.resizeMask(mask, 2, 2, outWidth = 4, outHeight = 4)
        assertEquals(16, resized.size)
        assertArrayEquals(
            intArrayOf(
                0, 0, 1, 1,
                0, 0, 1, 1,
                2, 2, 3, 3,
                2, 2, 3, 3,
            ),
            resized,
        )
        // 缩小时同样按最近邻取样：4×4 → 2×2 取每 2×2 块的左上角
        val down = SegmentationPostprocess.resizeMask(resized, 4, 4, outWidth = 2, outHeight = 2)
        assertArrayEquals(intArrayOf(0, 1, 2, 3), down)

        // 非法尺寸：输出尺寸非正返回空数组；源尺寸非法或数据不足时返回全背景
        assertEquals(0, SegmentationPostprocess.resizeMask(mask, 2, 2, 0, 4).size)
        assertArrayEquals(IntArray(4), SegmentationPostprocess.resizeMask(mask, 0, 2, 2, 2))
        assertArrayEquals(IntArray(4), SegmentationPostprocess.resizeMask(intArrayOf(1, 2, 3), 2, 2, 2, 2))
        // 负下标按背景处理：2 列 → 4 列，每列放大成 2 列
        assertArrayEquals(intArrayOf(0, 0, 1, 1), SegmentationPostprocess.resizeMask(intArrayOf(-5, 1), 2, 1, 4, 1))
    }

    @Test
    fun overlay_marks_background_transparent_and_applies_alpha() {
        val mask = intArrayOf(0, 1, 2, 3, 4, 5) // 3×2
        val pixels = SegmentationPostprocess.overlayPixels(mask, 3, 2, outWidth = 3, outHeight = 2)
        assertEquals(6, pixels.size)
        // 背景类保持全透明
        assertEquals(0, pixels[0])
        val a = (SegmentationPostprocess.OVERLAY_ALPHA * 255f).roundToInt() and 0xFF
        assertTrue(a in 130..150)
        for (c in 1..5) {
            val expected = (a shl 24) or (SegmentationPostprocess.COLORS[c] and 0x00FFFFFF)
            assertEquals("class $c", expected, pixels[c])
            // 高两位是 alpha，不是不透明
            assertFalse(pixels[c] ushr 24 == 0xFF)
        }
        // alpha = 0 → 全部透明；alpha = 1 → 全不透明
        assertTrue(SegmentationPostprocess.overlayPixels(mask, 3, 2, 3, 2, alpha = 0f).all { it == 0 })
        val opaque = SegmentationPostprocess.overlayPixels(mask, 3, 2, 3, 2, alpha = 1f)
        assertEquals(0xFFE53935.toInt(), opaque[1])
        assertEquals(0, opaque[0])

        // 放大到 6×4：每个源像素成 2×2 方块，位置对应
        val up = SegmentationPostprocess.overlayPixels(mask, 3, 2, outWidth = 6, outHeight = 4, alpha = 0.5f)
        assertEquals(24, up.size)
        val half = (0.5f * 255f).roundToInt() and 0xFF
        val red = (half shl 24) or (SegmentationPostprocess.COLORS[1] and 0x00FFFFFF)
        assertEquals(0, up[0])           // (0,0) 背景
        assertEquals(0, up[1])           // (1,0) 背景
        assertEquals(red, up[2])         // (2,0) → 源 (1,0) = 头发
        assertEquals(red, up[2 + 6])     // (2,1) → 源 (1,0) = 头发
        // (0,2) → 源 (0,1) = 面部皮肤；源掩码 3×2 中下标 3 位于第 2 行第 1 列
        assertEquals(
            (half shl 24) or (SegmentationPostprocess.COLORS[3] and 0x00FFFFFF),
            up[12],
        )
        // (3,2) → 源 (1,1) = 衣服（下标 4）
        assertEquals(
            (half shl 24) or (SegmentationPostprocess.COLORS[4] and 0x00FFFFFF),
            up[3 + 12],
        )
        // (5,3) → 源 (2,1) = 其他（配饰，下标 5）
        assertEquals(
            (half shl 24) or (SegmentationPostprocess.COLORS[5] and 0x00FFFFFF),
            up[5 + 18],
        )
    }
}