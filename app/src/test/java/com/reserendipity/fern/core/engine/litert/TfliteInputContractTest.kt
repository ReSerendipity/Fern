package com.reserendipity.fern.core.engine.litert

import com.reserendipity.fern.core.engine.litert.LiteRtQuantContract.PixelPreprocess
import com.reserendipity.fern.core.engine.litert.TfliteInputContract.Layout
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/** 纯 JVM 单元测试：TFLite 输入布局判定（NHWC / NCHW）与 float32 / 量化缓冲打包。 */
class TfliteInputContractTest {

    private fun argb(r: Int, g: Int, b: Int): Int = (0xFF shl 24) or (r shl 16) or (g shl 8) or b

    @Test
    fun resolveSpec_recognizes_nhwc_and_nchw_shapes() {
        val nhwc = TfliteInputContract.resolveSpec(intArrayOf(1, 224, 224, 3))
        assertEquals(Layout.NHWC, nhwc!!.layout)
        assertEquals(224, nhwc.height)
        assertEquals(224, nhwc.width)

        val nchw = TfliteInputContract.resolveSpec(intArrayOf(1, 3, 224, 224))
        assertEquals(Layout.NCHW, nchw!!.layout)
        assertEquals(224, nchw.height)
        assertEquals(224, nchw.width)

        val deeplab = TfliteInputContract.resolveSpec(intArrayOf(1, 257, 257, 3))
        assertEquals(Layout.NHWC, deeplab!!.layout)
        assertEquals(257, deeplab.height)
        assertEquals(257, deeplab.width)

        val nonSquare = TfliteInputContract.resolveSpec(intArrayOf(1, 3, 192, 320))
        assertEquals(Layout.NCHW, nonSquare!!.layout)
        assertEquals(192, nonSquare.height)
        assertEquals(320, nonSquare.width)
        assertEquals(3 * 192 * 320, nonSquare.elementCount)
    }

    @Test
    fun resolveSpec_ambiguity_prefers_nchw_when_both_candidate_axes_are_3() {
        // 第 1 维与第 3 维同时为 3 时按 NCHW（与 ONNX 分类契约一致）
        val both1 = TfliteInputContract.resolveSpec(intArrayOf(1, 3, 224, 3))
        assertEquals(Layout.NCHW, both1!!.layout)
        assertEquals(224, both1.height)
        assertEquals(3, both1.width)

        val both2 = TfliteInputContract.resolveSpec(intArrayOf(1, 3, 3, 224))
        assertEquals(Layout.NCHW, both2!!.layout)
        assertEquals(3, both2.height)
        assertEquals(224, both2.width)

        val allThree = TfliteInputContract.resolveSpec(intArrayOf(1, 3, 3, 3))
        assertEquals(Layout.NCHW, allThree!!.layout)
        assertEquals(3, allThree.height)
        assertEquals(3, allThree.width)

        // 仅末维为 3 时仍是 NHWC
        val nhwcSmall = TfliteInputContract.resolveSpec(intArrayOf(1, 224, 3, 3))
        assertEquals(Layout.NHWC, nhwcSmall!!.layout)
        assertEquals(224, nhwcSmall.height)
        assertEquals(3, nhwcSmall.width)
    }

    @Test
    fun resolveSpec_rejects_unsupported_or_invalid_shapes() {
        assertNull(TfliteInputContract.resolveSpec(null))
        assertNull(TfliteInputContract.resolveSpec(intArrayOf(1, 224, 224)))
        assertNull(TfliteInputContract.resolveSpec(intArrayOf(1, 224, 224, 3, 1)))
        assertNull(TfliteInputContract.resolveSpec(intArrayOf(2, 3, 224, 224)))
        assertNull(TfliteInputContract.resolveSpec(intArrayOf(1, 4, 224, 224)))
        assertNull(TfliteInputContract.resolveSpec(intArrayOf(1, 224, 224, 4)))
        assertNull(TfliteInputContract.resolveSpec(intArrayOf(1, 3, 0, 224)))
        assertNull(TfliteInputContract.resolveSpec(intArrayOf(1, 3, 224, -1)))
        assertNull(TfliteInputContract.resolveSpec(intArrayOf(1, 0, 224, 3)))
    }

    @Test
    fun packFloat_nhwc_interleaves_pixels_and_nchw_writes_channel_planes() {
        val p0 = argb(0, 128, 255)
        val p1 = argb(255, 0, 128)
        val pixels = intArrayOf(p0, p1)
        val nhwcSpec = TfliteInputContract.Spec(Layout.NHWC, height = 1, width = 2)
        val nchwSpec = TfliteInputContract.Spec(Layout.NCHW, height = 1, width = 2)

        val nhwc = FloatArray(6)
        TfliteInputContract.packFloat(pixels, nhwcSpec, PixelPreprocess.PIXEL_0_1, nhwc)
        assertArrayEquals(
            floatArrayOf(0f, 128 / 255f, 1f, 1f, 0f, 128 / 255f),
            nhwc,
            1e-6f,
        )

        val nchw = FloatArray(6)
        TfliteInputContract.packFloat(pixels, nchwSpec, PixelPreprocess.PIXEL_0_1, nchw)
        // R 平面: p0.r, p1.r；G 平面: p0.g, p1.g；B 平面: p0.b, p1.b
        assertArrayEquals(
            floatArrayOf(0f, 1f, 128 / 255f, 0f, 1f, 128 / 255f),
            nchw,
            1e-6f,
        )
    }

    @Test
    fun packFloat_applies_preprocess_domains_for_both_layouts() {
        val pixel = argb(10, 20, 30)
        val pixels = intArrayOf(pixel)
        val nhwc = TfliteInputContract.Spec(Layout.NHWC, 1, 1)
        val nchw = TfliteInputContract.Spec(Layout.NCHW, 1, 1)

        val neg = FloatArray(3)
        TfliteInputContract.packFloat(pixels, nhwc, PixelPreprocess.PIXEL_NEG1_1, neg)
        assertEquals(10 / 127.5f - 1f, neg[0], 1e-6f)
        assertEquals(20 / 127.5f - 1f, neg[1], 1e-6f)
        assertEquals(30 / 127.5f - 1f, neg[2], 1e-6f)

        val mean = FloatArray(3)
        TfliteInputContract.packFloat(pixels, nchw, PixelPreprocess.IMAGENET_MEAN_STD, mean)
        assertEquals((10 / 255f - 0.485f) / 0.229f, mean[0], 1e-6f)
        assertEquals((20 / 255f - 0.456f) / 0.224f, mean[1], 1e-6f)
        assertEquals((30 / 255f - 0.406f) / 0.225f, mean[2], 1e-6f)
    }

    @Test
    fun packQuantized_nchw_int8_writes_plane_order_and_matches_quantize() {
        val p0 = argb(0, 128, 255)
        val p1 = argb(255, 0, 128)
        val pixels = intArrayOf(p0, p1)
        val spec = TfliteInputContract.Spec(Layout.NCHW, height = 1, width = 2)
        val out = ByteArray(6)
        TfliteInputContract.packQuantized(
            pixels = pixels,
            spec = spec,
            preprocess = PixelPreprocess.PIXEL_0_1,
            scale = 1f / 255f,
            zeroPoint = -128,
            qMin = -128,
            qMax = 127,
            out = out,
        )
        // int8: 像素 0 → -128、128 → 0、255 → 127；按 R/R、G/G、B/B 平面排列
        assertArrayEquals(byteArrayOf(-128, 127, 0, -128, 127, 0), out)
        assertEquals(
            LiteRtQuantContract.quantize(128 / 255f, 1f / 255f, -128, -128, 127),
            out[2].toInt(),
        )
    }

    @Test
    fun packQuantized_nhwc_uint8_interleaves_and_handles_unsigned_bytes() {
        val p0 = argb(0, 128, 255)
        val p1 = argb(255, 0, 128)
        val pixels = intArrayOf(p0, p1)
        val spec = TfliteInputContract.Spec(Layout.NHWC, height = 1, width = 2)
        val out = ByteArray(6)
        TfliteInputContract.packQuantized(
            pixels = pixels,
            spec = spec,
            preprocess = PixelPreprocess.PIXEL_0_1,
            scale = 1f / 255f,
            zeroPoint = 0,
            qMin = 0,
            qMax = 255,
            out = out,
        )
        val unsigned = IntArray(6) { out[it].toInt() and 0xFF }
        assertArrayEquals(intArrayOf(0, 128, 255, 255, 0, 128), unsigned)
    }

    @Test
    fun packQuantized_channelwise_imagenet_domain_matches_contract() {
        // 模拟 litert-community MobileNetV2 int8 channelwise：scale≈0.017586、zp=-14 → ImageNet mean/std 域
        val pixels = intArrayOf(argb(120, 130, 140), argb(200, 50, 10))
        val spec = TfliteInputContract.Spec(Layout.NCHW, height = 1, width = 2)
        val out = ByteArray(6)
        TfliteInputContract.packQuantized(
            pixels = pixels,
            spec = spec,
            preprocess = PixelPreprocess.IMAGENET_MEAN_STD,
            scale = 0.0175858438f,
            zeroPoint = -14,
            qMin = -128,
            qMax = 127,
            out = out,
        )
        val expectedR0 = LiteRtQuantContract.quantize((120 / 255f - 0.485f) / 0.229f, 0.0175858438f, -14, -128, 127)
        val expectedR1 = LiteRtQuantContract.quantize((200 / 255f - 0.485f) / 0.229f, 0.0175858438f, -14, -128, 127)
        val expectedG0 = LiteRtQuantContract.quantize((130 / 255f - 0.456f) / 0.224f, 0.0175858438f, -14, -128, 127)
        val expectedB1 = LiteRtQuantContract.quantize((10 / 255f - 0.406f) / 0.225f, 0.0175858438f, -14, -128, 127)
        assertEquals(expectedR0, out[0].toInt())
        assertEquals(expectedR1, out[1].toInt())
        assertEquals(expectedG0, out[2].toInt())
        assertEquals(expectedB1, out[5].toInt())
        assertTrue(out.all { it >= -128 && it <= 127 })
    }

    @Test
    fun pack_rejects_size_mismatch() {
        val spec = TfliteInputContract.Spec(Layout.NCHW, height = 2, width = 2)
        assertThrows(IllegalArgumentException::class.java) {
            TfliteInputContract.packFloat(IntArray(3), spec, PixelPreprocess.PIXEL_0_1, FloatArray(12))
        }
        assertThrows(IllegalArgumentException::class.java) {
            TfliteInputContract.packFloat(IntArray(4), spec, PixelPreprocess.PIXEL_0_1, FloatArray(11))
        }
        assertThrows(IllegalArgumentException::class.java) {
            TfliteInputContract.packQuantized(
                pixels = IntArray(4),
                spec = spec,
                preprocess = PixelPreprocess.PIXEL_0_1,
                scale = 1f / 255f,
                zeroPoint = -128,
                qMin = -128,
                qMax = 127,
                out = ByteArray(11),
            )
        }
    }
}
