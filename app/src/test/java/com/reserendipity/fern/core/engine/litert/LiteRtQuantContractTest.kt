package com.reserendipity.fern.core.engine.litert

import com.reserendipity.fern.core.engine.litert.LiteRtQuantContract.PixelPreprocess
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/** 纯 JVM 单元测试：LiteRT 量化输入预处理推断、通道归一化、量化/反量化。 */
class LiteRtQuantContractTest {

    @Test
    fun inferPreprocess_detects_pixel_domain_from_real_model_quant_params() {
        // MobileNetV4 int8：scale=1/255、zp=-128、int8 → [0,1]
        assertEquals(
            PixelPreprocess.PIXEL_0_1,
            LiteRtQuantContract.inferPreprocess(true, 1f / 255f, -128, -128, 127, PixelPreprocess.IMAGENET_MEAN_STD),
        )
        // 常见 uint8 量化分类器：scale=1/255、zp=0、uint8 → [0,1]
        assertEquals(
            PixelPreprocess.PIXEL_0_1,
            LiteRtQuantContract.inferPreprocess(true, 1f / 255f, 0, 0, 255, PixelPreprocess.IMAGENET_MEAN_STD),
        )
        // DeepLabV3 int8：scale=1/127.5、zp=-1、int8 → [-1,1]
        assertEquals(
            PixelPreprocess.PIXEL_NEG1_1,
            LiteRtQuantContract.inferPreprocess(true, 1f / 127.5f, -1, -128, 127, PixelPreprocess.PIXEL_0_1),
        )
        // EfficientDet-Lite0 uint8：scale=1/128、zp=127、uint8 → [-1,1]
        assertEquals(
            PixelPreprocess.PIXEL_NEG1_1,
            LiteRtQuantContract.inferPreprocess(true, 1f / 128f, 127, 0, 255, PixelPreprocess.PIXEL_0_1),
        )
        // litert-community MobileNetV2 int8：scale≈0.01759、zp=-14，实数域约 [-2.0, 2.48] → 外部 ImageNet 归一化
        assertEquals(
            PixelPreprocess.IMAGENET_MEAN_STD,
            LiteRtQuantContract.inferPreprocess(true, 0.0175858438f, -14, -128, 127, PixelPreprocess.PIXEL_0_1),
        )
        // 直接量化 0..255 像素码（uint8 scale=1、zp=0）等价于像素 / 255
        assertEquals(
            PixelPreprocess.PIXEL_0_1,
            LiteRtQuantContract.inferPreprocess(true, 1f, 0, 0, 255, PixelPreprocess.IMAGENET_MEAN_STD),
        )
    }

    @Test
    fun inferPreprocess_keeps_float_default_and_rejects_invalid_scale() {
        assertEquals(
            PixelPreprocess.IMAGENET_MEAN_STD,
            LiteRtQuantContract.inferPreprocess(false, 0f, 0, 0, 0, PixelPreprocess.IMAGENET_MEAN_STD),
        )
        assertEquals(
            PixelPreprocess.PIXEL_0_1,
            LiteRtQuantContract.inferPreprocess(false, 0f, 0, 0, 0, PixelPreprocess.PIXEL_0_1),
        )
        // 量化模型 scale<=0 无法推断，退回调用方默认值
        assertEquals(
            PixelPreprocess.PIXEL_0_1,
            LiteRtQuantContract.inferPreprocess(true, 0f, -1, -128, 127, PixelPreprocess.PIXEL_0_1),
        )
    }

    @Test
    fun channelValue_matches_pixel_domains() {
        assertEquals(0f, LiteRtQuantContract.channelValue(PixelPreprocess.PIXEL_0_1, 0), 0f)
        assertEquals(1f, LiteRtQuantContract.channelValue(PixelPreprocess.PIXEL_0_1, 255), 0f)
        assertEquals(0.5f, LiteRtQuantContract.channelValue(PixelPreprocess.PIXEL_0_1, 128), 0.01f)
        // 越界通道值先裁剪
        assertEquals(0f, LiteRtQuantContract.channelValue(PixelPreprocess.PIXEL_0_1, -5), 0f)
        assertEquals(1f, LiteRtQuantContract.channelValue(PixelPreprocess.PIXEL_0_1, 999), 0f)

        assertEquals(-1f, LiteRtQuantContract.channelValue(PixelPreprocess.PIXEL_NEG1_1, 0), 0f)
        assertEquals(1f, LiteRtQuantContract.channelValue(PixelPreprocess.PIXEL_NEG1_1, 255), 1e-6f)
        assertEquals(-1f + 128f / 127.5f, LiteRtQuantContract.channelValue(PixelPreprocess.PIXEL_NEG1_1, 128), 1e-6f)

        val expected = (128 / 255f - 0.485f) / 0.229f
        assertEquals(expected, LiteRtQuantContract.channelValue(PixelPreprocess.IMAGENET_MEAN_STD, 128, 0.485f, 0.229f), 1e-6f)
    }

    @Test
    fun quantize_mobilenetv4_int8_maps_pixels_to_signed_byte() {
        val scale = 1f / 255f
        val zp = -128
        // 像素 0 / 128 / 255 → -128 / 0 / 127（float32 下 255/255 ÷ (1/255) 仍落在 255 的舍入区间）
        assertEquals(-128, LiteRtQuantContract.quantize(0 / 255f, scale, zp, -128, 127))
        assertEquals(0, LiteRtQuantContract.quantize(128 / 255f, scale, zp, -128, 127))
        assertEquals(127, LiteRtQuantContract.quantize(255 / 255f, scale, zp, -128, 127))
    }

    @Test
    fun quantize_deeplab_int8_maps_centered_pixels_and_clamps() {
        val scale = 1f / 127.5f
        val zp = -1
        // 像素 0：-1 / scale = -127.5 → -128，+zp=-1 → -129 裁剪到 -128
        assertEquals(-128, LiteRtQuantContract.quantize(-1f, scale, zp, -128, 127))
        // 像素 128：0.00392 / scale = 0.5 → 1，+zp=-1 → 0
        assertEquals(0, LiteRtQuantContract.quantize(128 / 127.5f - 1f, scale, zp, -128, 127))
        // 像素 255：float32 的 1/127.5 略大于真实值，1.0 / scale ≈ 127.49999 → 127，+zp=-1 → 126
        // （与 TFLite 自身 float32 量化一致；纯白像素比理论值 127 少 1 个量化级，不影响语义分割 argmax）
        assertEquals(126, LiteRtQuantContract.quantize(1f, scale, zp, -128, 127))
        // 超出范围裁剪
        assertEquals(127, LiteRtQuantContract.quantize(10f, scale, zp, -128, 127))
        assertEquals(-128, LiteRtQuantContract.quantize(-10f, scale, zp, -128, 127))
        // NaN 回落 zeroPoint
        assertEquals(zp, LiteRtQuantContract.quantize(Float.NaN, scale, zp, -128, 127))
    }

    @Test
    fun quantize_round_half_away_from_zero_for_both_signs() {
        assertEquals(1, LiteRtQuantContract.quantize(0.5f, 1f, 0, -128, 127))
        assertEquals(-1, LiteRtQuantContract.quantize(-0.5f, 1f, 0, -128, 127))
        assertEquals(2, LiteRtQuantContract.quantize(1.5f, 1f, 0, -128, 127))
        assertEquals(-2, LiteRtQuantContract.quantize(-1.5f, 1f, 0, -128, 127))
        assertEquals(1, LiteRtQuantContract.quantize(0.6f, 1f, 0, -128, 127))
        assertEquals(255, LiteRtQuantContract.quantize(1f, 1f / 255f, 0, 0, 255))
    }

    @Test
    fun dequantize_restores_probability_and_clamps_nothing() {
        // MobileNetV4 int8 输出：scale=1/256、zp=-128，码 127 → 255/256 ≈ 0.996
        val scale = 1f / 256f
        assertTrue(abs(LiteRtQuantContract.dequantize(127, scale, -128) - 255f / 256f) < 1e-6f)
        assertEquals(0f, LiteRtQuantContract.dequantize(-128, scale, -128), 0f)
        // 码 -82 / scale .065948 / zp -82 → 0（DeepLab 未使用，但验证通用公式）
        assertEquals(0f, LiteRtQuantContract.dequantize(-82, 0.065948f, -82), 0f)
        assertTrue(LiteRtQuantContract.dequantize(-79, 0.065948f, -82) > 0f)
    }
}
