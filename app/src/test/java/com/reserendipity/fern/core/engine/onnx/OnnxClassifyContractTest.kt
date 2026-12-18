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

    private fun assertClose(expected: Float, actual: Float) {
        assertTrue("expected=$expected actual=$actual", abs(expected - actual) < 1e-5f)
    }
}