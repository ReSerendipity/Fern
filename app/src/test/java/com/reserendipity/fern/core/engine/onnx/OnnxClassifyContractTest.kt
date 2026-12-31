package com.reserendipity.fern.core.engine.onnx

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/** 纯 JVM 单元测试：ONNX 图像分类的输入/输出形状解析与 ImageNet 预处理。 */
class OnnxClassifyContractTest {

    @Test
    fun resolveInput_detects_nchw_nhwc_and_resolves_dynamic_dims() {
        val nchw = OnnxClassifyContract.resolveInput(longArrayOf(1, 3, 224, 224))
        assertEquals(OnnxInputLayout.NCHW, nchw.layout)
        assertEquals(224, nchw.width)
        assertEquals(224, nchw.height)
        assertEquals("1×3×224×224", nchw.shapeLabel)
        assertEquals(listOf(1L, 3L, 224L, 224L), nchw.shape.toList())
        assertEquals(3 * 224 * 224, nchw.elementCount)

        val dynamicBatch = OnnxClassifyContract.resolveInput(longArrayOf(-1, 3, 256, 320))
        assertEquals(OnnxInputLayout.NCHW, dynamicBatch.layout)
        assertEquals(320, dynamicBatch.width)
        assertEquals(256, dynamicBatch.height)
        assertEquals(listOf(1L, 3L, 256L, 320L), dynamicBatch.shape.toList())

        val nhwc = OnnxClassifyContract.resolveInput(longArrayOf(1, 224, 224, 3))
        assertEquals(OnnxInputLayout.NHWC, nhwc.layout)
        assertEquals(224, nhwc.width)
        assertEquals(224, nhwc.height)
        assertEquals("1×224×224×3", nhwc.shapeLabel)
        assertEquals(listOf(1L, 224L, 224L, 3L), nhwc.shape.toList())

        // 动态高/宽回退 224；NHWC 的动态 batch 也接受
        val dynamicSides = OnnxClassifyContract.resolveInput(longArrayOf(-1, -1, 320, 3))
        assertEquals(OnnxInputLayout.NHWC, dynamicSides.layout)
        assertEquals(320, dynamicSides.width)
        assertEquals(224, dynamicSides.height)

        val allDynamic = OnnxClassifyContract.resolveInput(longArrayOf(0, 3, -1, -1))
        assertEquals(OnnxInputLayout.NCHW, allDynamic.layout)
        assertEquals(224, allDynamic.width)
        assertEquals(224, allDynamic.height)
    }

    @Test
    fun resolveInput_rejects_unsupported_shapes_with_chinese_messages() {
        val rank3 = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.resolveInput(longArrayOf(1, 224, 1000))
        }
        assertTrue(rank3.message!!.contains("4 维输入张量"))

        val badChannels = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.resolveInput(longArrayOf(1, 4, 224, 224))
        }
        assertTrue(badChannels.message!!.contains("3 通道"))

        val batch2 = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.resolveInput(longArrayOf(2, 3, 224, 224))
        }
        assertTrue(batch2.message!!.contains("batch=1"))

        val tooLarge = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.resolveInput(longArrayOf(1, 3, 5000, 224))
        }
        assertTrue(tooLarge.message!!.contains("输入尺寸过大"))
    }

    @Test
    fun resolveOutputCount_handles_static_and_dynamic_batch() {
        assertEquals(1000, OnnxClassifyContract.resolveOutputCount(longArrayOf(1, 1000)))
        assertEquals(1000, OnnxClassifyContract.resolveOutputCount(longArrayOf(-1, 1000)))
        assertEquals(1000, OnnxClassifyContract.resolveOutputCount(longArrayOf(0, 1000)))
        assertEquals(1000, OnnxClassifyContract.resolveOutputCount(longArrayOf(1000)))
        assertEquals(1000, OnnxClassifyContract.resolveOutputCount(longArrayOf(1, 1, 1000)))
        assertEquals(21_843, OnnxClassifyContract.resolveOutputCount(longArrayOf(1, 21_843)))

        // 单维动态输出无法确定类别数
        val oneDimDynamic = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.resolveOutputCount(longArrayOf(-1))
        }
        assertTrue(oneDimDynamic.message!!.contains("静态类别数"))

        val featureDynamic = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.resolveOutputCount(longArrayOf(1, -1))
        }
        assertTrue(featureDynamic.message!!.contains("静态类别数"))

        val empty = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.resolveOutputCount(longArrayOf())
        }
        assertTrue(empty.message!!.contains("输出形状为空"))

        val tooMany = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.resolveOutputCount(longArrayOf(1, 100_001))
        }
        assertTrue(tooMany.message!!.contains("类别数过大"))
    }

    @Test
    fun fillImageNet_writes_nchw_planes_and_nhwc_interleaved() {
        // 2×2 像素：红、绿、蓝、中灰（ARGB）
        val pixels = intArrayOf(
            0xFFFF0000.toInt(),
            0xFF00FF00.toInt(),
            0xFF0000FF.toInt(),
            0xFF808080.toInt(),
        )
        val rZero = (0f - OnnxClassifyContract.MEAN_R) / OnnxClassifyContract.STD_R
        val rFirst = (1f - OnnxClassifyContract.MEAN_R) / OnnxClassifyContract.STD_R
        val gFirst = (1f - OnnxClassifyContract.MEAN_G) / OnnxClassifyContract.STD_G
        val gZero = (0f - OnnxClassifyContract.MEAN_G) / OnnxClassifyContract.STD_G
        val bFirst = (1f - OnnxClassifyContract.MEAN_B) / OnnxClassifyContract.STD_B
        val bZero = (0f - OnnxClassifyContract.MEAN_B) / OnnxClassifyContract.STD_B
        val gray = 128f / 255f
        val grayR = (gray - OnnxClassifyContract.MEAN_R) / OnnxClassifyContract.STD_R
        val grayG = (gray - OnnxClassifyContract.MEAN_G) / OnnxClassifyContract.STD_G
        val grayB = (gray - OnnxClassifyContract.MEAN_B) / OnnxClassifyContract.STD_B

        val nchw = FloatArray(12)
        OnnxClassifyContract.fillImageNet(pixels, 2, 2, OnnxInputLayout.NCHW, nchw)
        // R 平面（0..3）：红=1、绿=0、蓝=0、灰=128/255
        assertClose(rFirst, nchw[0])
        assertClose(rZero, nchw[1])
        assertClose(rZero, nchw[2])
        assertClose(grayR, nchw[3])
        // G 平面（4..7）：红=0、绿=1、蓝=0、灰=128/255
        assertClose(gZero, nchw[4])
        assertClose(gFirst, nchw[5])
        assertClose(gZero, nchw[6])
        assertClose(grayG, nchw[7])
        // B 平面（8..11）：红=0、绿=0、蓝=1、灰=128/255
        assertClose(bZero, nchw[8])
        assertClose(bZero, nchw[9])
        assertClose(bFirst, nchw[10])
        assertClose(grayB, nchw[11])

        val nhwc = FloatArray(12)
        OnnxClassifyContract.fillImageNet(pixels, 2, 2, OnnxInputLayout.NHWC, nhwc)
        // 第 1 个像素（红）：R,G,B；第 2 个像素（绿）：R,G,B
        assertClose(rFirst, nhwc[0])
        assertClose(gZero, nhwc[1])
        assertClose(bZero, nhwc[2])
        assertClose(rZero, nhwc[3])
        assertClose(gFirst, nhwc[4])
        assertClose(bZero, nhwc[5])
        // 第 3 个像素（蓝）
        assertClose(rZero, nhwc[6])
        assertClose(gZero, nhwc[7])
        assertClose(bFirst, nhwc[8])
        // 第 4 个像素（灰）
        assertClose(grayR, nhwc[9])
        assertClose(grayG, nhwc[10])
        assertClose(grayB, nhwc[11])

        // 缓冲区尺寸不匹配时明确报错
        val sizeMismatch = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.fillImageNet(pixels, 2, 2, OnnxInputLayout.NCHW, FloatArray(11))
        }
        assertTrue(sizeMismatch.message!!.contains("长度"))
        val pixelMismatch = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.fillImageNet(IntArray(3), 2, 2, OnnxInputLayout.NCHW, FloatArray(12))
        }
        assertTrue(pixelMismatch.message!!.contains("像素数量"))
    }

    @Test
    fun resolveIoDtype_accepts_supported_types_and_rejects_others() {
        assertEquals(OnnxIoDtype.FLOAT, OnnxClassifyContract.resolveIoDtype("FLOAT", "输入"))
        assertEquals(OnnxIoDtype.FLOAT, OnnxClassifyContract.resolveIoDtype("float32", "输出"))
        assertEquals(OnnxIoDtype.FLOAT16, OnnxClassifyContract.resolveIoDtype("FLOAT16", "输入"))
        assertEquals(OnnxIoDtype.INT8, OnnxClassifyContract.resolveIoDtype("INT8", "输入"))
        assertEquals(OnnxIoDtype.UINT8, OnnxClassifyContract.resolveIoDtype("UINT8", "输出"))

        val badIn = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.resolveIoDtype("DOUBLE", "输入")
        }
        assertTrue(badIn.message!!.contains("float32 / float16 / int8 / uint8"))
        assertTrue(badIn.message!!.contains("输入类型 DOUBLE"))
        val badOut = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.resolveIoDtype("BFLOAT16", "输出")
        }
        assertTrue(badOut.message!!.contains("输出类型 BFLOAT16"))

        // withIo：量化类型必须带量化参数，非量化类型不允许带
        val spec = OnnxClassifyContract.resolveInput(longArrayOf(1, 3, 224, 224))
        val q = OnnxQuantParams(0.02f, 0)
        val int8Spec = OnnxClassifyContract.withIo(spec, OnnxIoDtype.INT8, q)
        assertEquals(OnnxIoDtype.INT8, int8Spec.dtype)
        assertEquals(q, int8Spec.quantization)
        assertEquals(3 * 224 * 224, int8Spec.byteCount)
        val halfSpec = OnnxClassifyContract.withIo(spec, OnnxIoDtype.FLOAT16, null)
        assertEquals(2 * 3 * 224 * 224, halfSpec.byteCount)
        val missing = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.withIo(spec, OnnxIoDtype.UINT8, null)
        }
        assertTrue(missing.message!!.contains("缺少量化参数"))
        assertTrue(missing.message!!.contains("uint8"))
        assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.withIo(spec, OnnxIoDtype.FLOAT, q)
        }
        // 输出侧
        assertEquals(q, OnnxClassifyContract.requireOutputQuant(OnnxIoDtype.INT8, q))
        assertEquals(null, OnnxClassifyContract.requireOutputQuant(OnnxIoDtype.FLOAT16, null))
        val outMissing = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.requireOutputQuant(OnnxIoDtype.INT8, null)
        }
        assertTrue(outMissing.message!!.contains("量化输出"))
        assertTrue(outMissing.message!!.contains("缺少量化参数"))
        // 非法 scale
        assertThrows(IllegalArgumentException::class.java) { OnnxQuantParams(0f, 0) }
        assertThrows(IllegalArgumentException::class.java) { OnnxQuantParams(Float.NaN, 0) }
    }

    @Test
    fun quantize_and_dequantize_uint8_int8() {
        // uint8：scale=0.1, zp=128 → 0 映射 128；1.0 → 138；20 被截断到 255；-100 被截断到 0
        val qU8 = OnnxQuantParams(0.1f, 128)
        val src = floatArrayOf(0f, 1f, 20f, -100f, 0.31f)
        val bytes = ByteArray(src.size)
        OnnxClassifyContract.quantizeNormalized(src, OnnxIoDtype.UINT8, qU8, bytes)
        assertEquals(128, bytes[0].toInt() and 0xFF)
        assertEquals(138, bytes[1].toInt() and 0xFF)
        assertEquals(255, bytes[2].toInt() and 0xFF)
        assertEquals(0, bytes[3].toInt() and 0xFF)
        assertEquals(131, bytes[4].toInt() and 0xFF)
        val out = FloatArray(src.size)
        OnnxClassifyContract.dequantizeToFloat(bytes, OnnxIoDtype.UINT8, qU8, out)
        assertClose(0f, out[0])
        assertClose(1.0f, out[1], 1e-4f)
        assertClose((255 - 128) * 0.1f, out[2], 1e-4f)
        assertClose(-12.8f, out[3], 1e-4f)
        assertClose(0.3f, out[4], 1e-4f)

        // int8：scale=0.02, zp=-4 → x=-0.1：round(-0.1/0.02)+(-4) = -9；1.0 → 50-4=46；-10 截断到 -128
        val qS8 = OnnxQuantParams(0.02f, -4)
        val src2 = floatArrayOf(-0.1f, 1.0f, -10f, 3f)
        val bytes2 = ByteArray(src2.size)
        OnnxClassifyContract.quantizeNormalized(src2, OnnxIoDtype.INT8, qS8, bytes2)
        assertEquals(-9, bytes2[0].toInt())
        assertEquals(46, bytes2[1].toInt())
        assertEquals(-128, bytes2[2].toInt())
        assertEquals(127, bytes2[3].toInt())
        val out2 = FloatArray(src2.size)
        OnnxClassifyContract.dequantizeToFloat(bytes2, OnnxIoDtype.INT8, qS8, out2)
        assertClose(-0.1f, out2[0], 1e-4f)
        assertClose(1.0f, out2[1], 1e-4f)
        assertClose((-128 + 4) * 0.02f, out2[2], 1e-4f)
        assertClose((127 + 4) * 0.02f, out2[3], 1e-4f)

        // 尺寸不匹配 / 非量化类型报错
        val mismatch = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.quantizeNormalized(src, OnnxIoDtype.UINT8, qU8, ByteArray(2))
        }
        assertTrue(mismatch.message!!.contains("长度"))
        assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.quantizeNormalized(src, OnnxIoDtype.FLOAT, qU8, ByteArray(src.size))
        }
    }

    @Test
    fun float16_codec_known_values_and_round_trip() {
        val known = mapOf(
            0f to 0x0000,
            -0f to 0x8000,
            1f to 0x3C00,
            -2f to 0xC000,
            0.5f to 0x3800,
            1.5f to 0x3E00,
            65504f to 0x7BFF,
            6.1035156e-5f to 0x0400, // 2^-14 最小正规数
            5.9604645e-8f to 0x0001, // 2^-24 最小次正规数
        )
        for ((value, bits) in known) {
            assertEquals("floatToFloat16Bits($value)", bits, OnnxClassifyContract.floatToFloat16Bits(value))
            assertEquals("float16BitsToFloat(0x${bits.toString(16)})", value, OnnxClassifyContract.float16BitsToFloat(bits), 0f)
        }
        // 下溢为 0
        assertEquals(0x0000, OnnxClassifyContract.floatToFloat16Bits(1e-8f))
        // 溢出为 ±Inf
        assertEquals(0x7C00, OnnxClassifyContract.floatToFloat16Bits(1e8f))
        assertEquals(0xFC00, OnnxClassifyContract.floatToFloat16Bits(-1e8f))
        assertTrue(OnnxClassifyContract.float16BitsToFloat(0x7C00).isInfinite())
        assertTrue(OnnxClassifyContract.float16BitsToFloat(0x7C00) > 0f)
        // NaN 保持 NaN
        val nanBits = OnnxClassifyContract.floatToFloat16Bits(Float.NaN)
        assertEquals(0x7E00, nanBits)
        assertTrue(OnnxClassifyContract.float16BitsToFloat(nanBits).isNaN())
        val negNan = OnnxClassifyContract.floatToFloat16Bits(-Float.NaN)
        assertEquals(0xFE00, negNan)
        // round-to-nearest-even：1 + 2^-11 恰在 0x3C00 与 0x3C01 中间，偶数舍入回 0x3C00
        assertEquals(0x3C00, OnnxClassifyContract.floatToFloat16Bits(1f + 1f / 2048f))
        // 略大于中点则进位到 0x3C01
        assertEquals(0x3C01, OnnxClassifyContract.floatToFloat16Bits(1f + 1.1f / 2048f))

        val values = floatArrayOf(0f, 1f, -1f, 0.333f, 3.14159f, 1234.5f, -0.000123f, 65504f)
        val halves = ShortArray(values.size)
        OnnxClassifyContract.floatsToFloat16(values, halves)
        val decoded = FloatArray(values.size)
        OnnxClassifyContract.float16ToFloats(halves, decoded)
        for (i in values.indices) {
            val tol = kotlin.math.max(1e-6f, kotlin.math.abs(values[i]) * 1e-3f)
            assertTrue(
                "round trip ${values[i]} -> ${decoded[i]}",
                abs(values[i] - decoded[i]) <= tol,
            )
        }
        val sizeErr = assertThrows(IllegalArgumentException::class.java) {
            OnnxClassifyContract.floatsToFloat16(values, ShortArray(2))
        }
        assertTrue(sizeErr.message!!.contains("长度"))
    }

    private fun assertClose(expected: Float, actual: Float, tolerance: Float = 1e-5f) {
        assertTrue("expected=$expected actual=$actual", abs(expected - actual) < tolerance)
    }
}
