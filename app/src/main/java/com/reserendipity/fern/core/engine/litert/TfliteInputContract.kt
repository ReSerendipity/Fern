package com.reserendipity.fern.core.engine.litert

/**
 * LiteRT（TFLite）图像输入布局契约：纯 Kotlin，不依赖 Android / LiteRT 原生库，可被 JVM 单测覆盖。
 *
 * 支持单图 3 通道的 4 维输入张量：
 *  - NHWC [1,H,W,3]：按像素交错写入 R,G,B；
 *  - NCHW [1,3,H,W]：按 R 平面、G 平面、B 平面顺序写入（如 litert-community MobileNet-v2 int8、
 *    Arm MobileNetV3-Small int8）。
 *
 * 歧义规则：第 1 维与第 3 维同时为 3（例如 [1,3,H,3] 之类非常规形状）时按 NCHW 处理，
 * 与 [com.reserendipity.fern.core.engine.onnx.OnnxClassifyContract] 的布局判定保持一致。
 */
object TfliteInputContract {

    enum class Layout(val label: String) {
        NHWC("NHWC"),
        NCHW("NCHW"),
    }

    /** 解析后的输入规格：布局 + 高/宽（元素数固定为 3 × H × W）。 */
    data class Spec(val layout: Layout, val height: Int, val width: Int) {
        val elementCount: Int get() = 3 * height * width
    }

    // timm / torchvision / ModelNet 模型卡通用的 ImageNet 归一化参数
    val IMAGENET_MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
    val IMAGENET_STD = floatArrayOf(0.229f, 0.224f, 0.225f)

    /**
     * 解析输入张量形状：`[1,H,W,3]` → NHWC，`[1,3,H,W]`（含两者都为 3 的歧义形状）→ NCHW。
     * 形状不是 4 维单图 3 通道，或高/宽非正时返回 null，由调用方给出带形状的中文错误。
     */
    fun resolveSpec(shape: IntArray?): Spec? {
        if (shape == null || shape.size != 4 || shape[0] != 1) return null
        val layout: Layout
        val h: Int
        val w: Int
        if (shape[1] == 3) {
            layout = Layout.NCHW
            h = shape[2]
            w = shape[3]
        } else if (shape[3] == 3) {
            layout = Layout.NHWC
            h = shape[1]
            w = shape[2]
        } else {
            return null
        }
        if (h <= 0 || w <= 0) return null
        return Spec(layout, h, w)
    }

    /**
     * 把 H×W ARGB 像素按预处理方式与布局打包为 float32 缓冲（长度 3 × H × W）：
     * NHWC 按 R,G,B 交错写入；NCHW 按 R、G、B 三个平面依次写入。
     */
    fun packFloat(
        pixels: IntArray,
        spec: Spec,
        preprocess: LiteRtQuantContract.PixelPreprocess,
        out: FloatArray,
    ) {
        val plane = spec.width * spec.height
        require(pixels.size == plane) { "像素数量 ${pixels.size} 与输入尺寸 ${spec.width}×${spec.height} 不一致" }
        require(out.size == plane * 3) { "输入缓冲区长度 ${out.size} 与输入尺寸 ${spec.width}×${spec.height} 不一致" }
        when (spec.layout) {
            Layout.NHWC -> {
                var idx = 0
                for (p in pixels) {
                    out[idx++] = channel(preprocess, p shr 16, 0)
                    out[idx++] = channel(preprocess, p shr 8, 1)
                    out[idx++] = channel(preprocess, p, 2)
                }
            }
            Layout.NCHW -> {
                for (i in 0 until plane) {
                    val p = pixels[i]
                    out[i] = channel(preprocess, p shr 16, 0)
                    out[plane + i] = channel(preprocess, p shr 8, 1)
                    out[2 * plane + i] = channel(preprocess, p, 2)
                }
            }
        }
    }

    /**
     * 把 H×W ARGB 像素按预处理方式、布局与输入量化参数打包成 int8 / uint8 字节（长度 3 × H × W）：
     * NHWC 按 R,G,B 交错写入；NCHW 按 R、G、B 三个平面依次写入；量化规则见 [LiteRtQuantContract.quantize]。
     */
    fun packQuantized(
        pixels: IntArray,
        spec: Spec,
        preprocess: LiteRtQuantContract.PixelPreprocess,
        scale: Float,
        zeroPoint: Int,
        qMin: Int,
        qMax: Int,
        out: ByteArray,
    ) {
        val plane = spec.width * spec.height
        require(pixels.size == plane) { "像素数量 ${pixels.size} 与输入尺寸 ${spec.width}×${spec.height} 不一致" }
        require(out.size == plane * 3) { "输入缓冲区长度 ${out.size} 与输入尺寸 ${spec.width}×${spec.height} 不一致" }
        when (spec.layout) {
            Layout.NHWC -> {
                var idx = 0
                for (p in pixels) {
                    out[idx++] = quantize(preprocess, p shr 16, 0, scale, zeroPoint, qMin, qMax).toByte()
                    out[idx++] = quantize(preprocess, p shr 8, 1, scale, zeroPoint, qMin, qMax).toByte()
                    out[idx++] = quantize(preprocess, p, 2, scale, zeroPoint, qMin, qMax).toByte()
                }
            }
            Layout.NCHW -> {
                for (i in 0 until plane) {
                    val p = pixels[i]
                    out[i] = quantize(preprocess, p shr 16, 0, scale, zeroPoint, qMin, qMax).toByte()
                    out[plane + i] = quantize(preprocess, p shr 8, 1, scale, zeroPoint, qMin, qMax).toByte()
                    out[2 * plane + i] = quantize(preprocess, p, 2, scale, zeroPoint, qMin, qMax).toByte()
                }
            }
        }
    }

    private fun channel(preprocess: LiteRtQuantContract.PixelPreprocess, shifted: Int, channelIndex: Int): Float =
        LiteRtQuantContract.channelValue(
            preprocess,
            shifted and 0xFF,
            IMAGENET_MEAN[channelIndex],
            IMAGENET_STD[channelIndex],
        )

    private fun quantize(
        preprocess: LiteRtQuantContract.PixelPreprocess,
        shifted: Int,
        channelIndex: Int,
        scale: Float,
        zeroPoint: Int,
        qMin: Int,
        qMax: Int,
    ): Int = LiteRtQuantContract.quantize(
        value = channel(preprocess, shifted, channelIndex),
        scale = scale,
        zeroPoint = zeroPoint,
        qMin = qMin,
        qMax = qMax,
    )
}
