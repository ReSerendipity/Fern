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
    fun labels_and_palette_cover_six_and_twenty_one_classes() {
        assertEquals(listOf("背景", "头发", "身体皮肤", "面部皮肤", "衣服", "其他（配饰）"), SegmentationPostprocess.LABELS)
        assertEquals(21, SegmentationPostprocess.PASCAL_VOC_LABELS.size)
        assertEquals("狗", SegmentationPostprocess.PASCAL_VOC_LABELS[12])
        assertEquals("人", SegmentationPostprocess.PASCAL_VOC_LABELS[15])
        assertEquals(SegmentationPostprocess.LABELS, SegmentationPostprocess.labelsFor(6))
        assertEquals(SegmentationPostprocess.PASCAL_VOC_LABELS, SegmentationPostprocess.labelsFor(21))
        assertTrue(SegmentationPostprocess.labelsFor(3).isEmpty())
        assertEquals(6, SegmentationPostprocess.COLORS.size)
        assertEquals(SegmentationPostprocess.COLORS[0], SegmentationPostprocess.paletteColor(0))
        assertEquals(SegmentationPostprocess.COLORS[5], SegmentationPostprocess.paletteColor(5))
        // 负数下标按 6 类基础调色板取模，不抛异常
        assertEquals(SegmentationPostprocess.COLORS[5], SegmentationPostprocess.paletteColor(-1))
        // 超过 6 类（PASCAL VOC 21 类）时按色相生成新颜色：全不透明且互不相同
        assertEquals(0xFF, SegmentationPostprocess.paletteColor(6) ushr 24)
        val palette21 = (0..20).map { SegmentationPostprocess.paletteColor(it) }
        assertEquals(21, palette21.toSet().size)
        // 背景类在覆盖层保持透明，21 类非背景也能着色
        val overlay = SegmentationPostprocess.overlayPixels(intArrayOf(0, 12, 15), 3, 1, 3, 1)
        assertEquals(0, overlay[0])
        assertTrue(overlay[1] != 0 && overlay[2] != 0 && overlay[1] != overlay[2])
        // 每类基础颜色互不相同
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
    fun argmax_quantized_handles_signed_and_unsigned_codes() {
        // 2 像素 × 3 类，int8 码：像素 0 的通道 1 最大（10）；像素 1 的通道 2 最大（-3 > -100、-128）
        val signed = byteArrayOf(-128, 10, 5, -100, -128, -3)
        assertArrayEquals(
            intArrayOf(1, 2),
            SegmentationPostprocess.argmaxMaskFromQuantized(signed, pixelCount = 2, classes = 3, unsigned = false),
        )
        // uint8 码：250 / 255 必须按无符号解释（若误按有符号会变成负数而选错）
        val unsigned = byteArrayOf(2, 250.toByte(), 5, 9, 8, 255.toByte())
        assertArrayEquals(
            intArrayOf(1, 2),
            SegmentationPostprocess.argmaxMaskFromQuantized(unsigned, pixelCount = 2, classes = 3, unsigned = true),
        )
        // 输入不足按背景（0）补齐；非法参数返回空
        assertArrayEquals(
            intArrayOf(1, 0),
            SegmentationPostprocess.argmaxMaskFromQuantized(byteArrayOf(1, 5, 3), pixelCount = 2, classes = 3, unsigned = false),
        )
        assertEquals(0, SegmentationPostprocess.argmaxMaskFromQuantized(signed, 0, 3, false).size)
        assertEquals(0, SegmentationPostprocess.argmaxMaskFromQuantized(signed, 2, 0, false).size)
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
            0,
            1,
            2,
            3,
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
        assertEquals(0, up[0]) // (0,0) 背景
        assertEquals(0, up[1]) // (1,0) 背景
        assertEquals(red, up[2]) // (2,0) → 源 (1,0) = 头发
        assertEquals(red, up[2 + 6]) // (2,1) → 源 (1,0) = 头发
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

    @Test
    fun composite_bakes_alpha_blend_over_source_into_opaque_pixels() {
        // 2×1 源图：纯黑、中灰；掩码：背景、头发（红 0xFFE53935）
        val src = intArrayOf(0xFF000000.toInt(), 0xFF808080.toInt())
        val mask = intArrayOf(0, 1)
        val out = SegmentationPostprocess.compositePixels(src, mask, 2, 1, outWidth = 2, outHeight = 1)
        assertEquals(2, out.size)
        // 背景类保持原图像素且不透明
        assertEquals(0xFF000000.toInt(), out[0])
        // 前景类：按 alpha 把调色板颜色与源像素逐通道混合（四舍五入）
        val a = (SegmentationPostprocess.OVERLAY_ALPHA * 255f).roundToInt()
        val c = SegmentationPostprocess.COLORS[1]
        fun mix(s: Int, col: Int) = (s * (255 - a) + col * a + 127) / 255
        val expected = (0xFF shl 24) or
            (mix(0x80, (c ushr 16) and 0xFF) shl 16) or
            (mix(0x80, (c ushr 8) and 0xFF) shl 8) or
            mix(0x80, c and 0xFF)
        assertEquals(expected, out[1])
        assertEquals(0xFF, out[1] ushr 24)

        // alpha = 1：前景完全替换为调色板颜色；alpha = 0：整图等于源图（不透明）
        assertEquals(
            SegmentationPostprocess.COLORS[1],
            SegmentationPostprocess.compositePixels(src, mask, 2, 1, 2, 1, alpha = 1f)[1],
        )
        assertArrayEquals(
            src,
            SegmentationPostprocess.compositePixels(src, mask, 2, 1, 2, 1, alpha = 0f),
        )
        // 放大到 2×2：掩码最近邻放大，背景透明区域不变，前景按输出位置对应
        val src4 = intArrayOf(
            0xFF000000.toInt(),
            0xFF000000.toInt(),
            0xFF102030.toInt(),
            0xFF102030.toInt(),
        )
        val up = SegmentationPostprocess.compositePixels(src4, mask, 2, 1, outWidth = 2, outHeight = 2, alpha = 1f)
        assertEquals(4, up.size)
        assertEquals(0xFF000000.toInt(), up[0]) // (0,0) 背景 → 保留 src4[0]
        assertEquals(SegmentationPostprocess.COLORS[1], up[1]) // (1,0) 前景 → 调色板色
        assertEquals(0xFF102030.toInt(), up[2]) // (0,1) 背景 → 保留 src4[2]
        assertEquals(SegmentationPostprocess.COLORS[1], up[3]) // (1,1) 前景 → 调色板色
        // 非法输出尺寸返回空
        assertEquals(0, SegmentationPostprocess.compositePixels(src, mask, 2, 1, 0, 1).size)
    }

    @Test
    fun cutout_makes_background_transparent_and_keeps_foreground_source_pixels() {
        val src = intArrayOf(0xFF112233.toInt(), 0xFF445566.toInt(), 0xFF778899.toInt())
        val mask = intArrayOf(0, 4, 0) // 背景、衣服、背景
        val out = SegmentationPostprocess.cutoutPixels(src, mask, 3, 1, outWidth = 3, outHeight = 1)
        assertEquals(3, out.size)
        assertEquals(0, out[0]) // 背景类全透明
        assertEquals(0xFF445566.toInt(), out[1]) // 前景类保留源图像素 RGB 且不透明
        assertEquals(0, out[2])

        // 前景源像素本身带 alpha 时导出仍为不透明（只保留 RGB）；背景类（含负下标）保持全透明
        val translucent = intArrayOf(0x33123456, 0x80445566.toInt())
        val cut = SegmentationPostprocess.cutoutPixels(translucent, intArrayOf(0, 1), 2, 1, 2, 1)
        assertEquals(0, cut[0])
        assertEquals(0xFF445566.toInt(), cut[1])

        // 放大到 3×2：掩码最近邻放大，每列上下两格与同尺寸源图像素一一对应
        val src6 = intArrayOf(
            0xFF112233.toInt(),
            0xFF445566.toInt(),
            0xFF778899.toInt(),
            0xFF112233.toInt(),
            0xFF445566.toInt(),
            0xFF778899.toInt(),
        )
        val up = SegmentationPostprocess.cutoutPixels(src6, mask, 3, 1, outWidth = 3, outHeight = 2)
        assertEquals(6, up.size)
        assertEquals(0, up[0])
        assertEquals(0, up[3])
        assertEquals(0xFF445566.toInt(), up[1])
        assertEquals(0xFF445566.toInt(), up[4])
        assertEquals(0, up[2])
        assertEquals(0, up[5])

        // 非法输出尺寸返回空
        assertEquals(0, SegmentationPostprocess.cutoutPixels(src, mask, 3, 1, 3, 0).size)
    }
}
