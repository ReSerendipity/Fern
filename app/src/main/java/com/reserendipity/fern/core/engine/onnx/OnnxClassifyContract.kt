package com.reserendipity.fern.core.engine.onnx

/** ONNX 分类模型的输入布局：PyTorch 导出的多为 NCHW，部分 TF/Keras 导出的为 NHWC。 */
enum class OnnxInputLayout(val label: String) {
    NCHW("NCHW"),
    NHWC("NHWC"),
}

/**
 * 解析后的 ONNX 图像分类输入规格（batch 固定为 1，3 通道 RGB）。
 * 动态维度（-1 / 0）在加载时按 [OnnxClassifyContract.DEFAULT_DYNAMIC_SIDE] 固定下来，
 * 推理时以 [shape] 作为 OnnxTensor 的实际形状。
 */
data class OnnxInputSpec(
    val layout: OnnxInputLayout,
    val width: Int,
    val height: Int,
) {
    val shape: LongArray
        get() = when (layout) {
            OnnxInputLayout.NCHW -> longArrayOf(1L, 3L, height.toLong(), width.toLong())
            OnnxInputLayout.NHWC -> longArrayOf(1L, height.toLong(), width.toLong(), 3L)
        }

    val elementCount: Int get() = 3 * width * height

    val shapeLabel: String get() = shape.joinToString("×")
}

/**
 * ONNX 图像分类的纯 Kotlin 契约逻辑：输入/输出形状解析与 ImageNet 预处理。
 * 不依赖 Android 与 ONNX Runtime，可直接被纯 JVM 单元测试覆盖。
 */
object OnnxClassifyContract {

    /** 输入高/宽为动态维度时的回退尺寸（与常见 ImageNet 分类模型一致）。 */
    const val DEFAULT_DYNAMIC_SIDE = 224

    /** 输入单边上限，避免异常模型声明超大尺寸时分配过多内存。 */
    const val MAX_INPUT_SIDE = 4096

    /** 输出类别数上限（覆盖 ImageNet-21k 的 21843 类并留有余量）。 */
    const val MAX_OUTPUT_CLASSES = 100_000

    // torchvision / timm 通用的 ImageNet 归一化参数
    const val MEAN_R = 0.485f
    const val MEAN_G = 0.456f
    const val MEAN_B = 0.406f
    const val STD_R = 0.229f
    const val STD_G = 0.224f
    const val STD_B = 0.225f

    /**
     * 根据模型输入张量形状解析布局与输入尺寸：
     *  - `[1, 3, H, W]` 或 `[-1, 3, H, W]` → NCHW
     *  - `[1, H, W, 3]` 或 `[-1, H, W, 3]` → NHWC
     * H/W 为动态维度（≤ 0）时回退 224×224；其余不支持的结构抛出带中文说明的 IllegalArgumentException。
     */
    fun resolveInput(dims: LongArray): OnnxInputSpec {
        require(dims.size == 4) {
            "ONNX 图像分类仅支持 4 维输入张量（NCHW [1,3,H,W] 或 NHWC [1,H,W,3]），当前输入形状 ${dims.contentToString()}"
        }
        require(dims[0] == 1L || dims[0] <= 0L) {
            "ONNX 图像分类仅支持 batch=1 的输入（当前输入形状 ${dims.contentToString()}）"
        }
        val isNchw = dims[1] == 3L
        val isNhwc = dims[3] == 3L
        require(isNchw || isNhwc) {
            "ONNX 图像分类仅支持 3 通道 RGB 输入（NCHW [1,3,H,W] 或 NHWC [1,H,W,3]），当前输入形状 ${dims.contentToString()}"
        }
        // 两个维度都为 3（例如 [1,3,H,3] 之类非常规形状）时按 NCHW 处理
        return if (isNchw) {
            OnnxInputSpec(OnnxInputLayout.NCHW, width = resolveSide(dims[3]), height = resolveSide(dims[2]))
        } else {
            OnnxInputSpec(OnnxInputLayout.NHWC, width = resolveSide(dims[2]), height = resolveSide(dims[1]))
        }
    }

    private fun resolveSide(dim: Long): Int = when {
        dim in 1..MAX_INPUT_SIDE -> dim.toInt()
        dim <= 0L -> DEFAULT_DYNAMIC_SIDE
        else -> throw IllegalArgumentException("ONNX 图像分类模型输入尺寸过大（$dim，上限 $MAX_INPUT_SIDE）")
    }

    /**
     * 根据模型输出张量形状计算类别数：要求除第 0 维（动态 batch 按 1 处理）外的维度均为正数，
     * 第 0 维同样接受静态 1；类别数须在 1..[MAX_OUTPUT_CLASSES] 内。
     */
    fun resolveOutputCount(dims: LongArray): Int {
        require(dims.isNotEmpty()) { "ONNX 模型输出形状为空" }
        var count = 1L
        dims.forEachIndexed { index, dim ->
            val resolved = when {
                dim > 0L -> dim
                index == 0 && dims.size > 1 -> 1L // 动态 batch 维（如 [-1, 1000]）按实际推理 batch=1 处理
                else -> throw IllegalArgumentException(
                    "ONNX 图像分类仅支持静态类别数输出（输出形状 ${dims.contentToString()}）"
                )
            }
            count *= resolved
            if (count > MAX_OUTPUT_CLASSES) {
                throw IllegalArgumentException(
                    "ONNX 模型输出类别数过大（${dims.contentToString()}，上限 $MAX_OUTPUT_CLASSES）"
                )
            }
        }
        require(count in 1L..MAX_OUTPUT_CLASSES) { "ONNX 模型输出元素数无效：${dims.contentToString()}" }
        return count.toInt()
    }

    /**
     * 把拉伸缩放后的 ARGB 像素（[pixels]，尺寸 width×height）写成模型输入张量：
     *  - 按 ImageNet mean/std 归一化（像素 / 255 → 归一化）；
     *  - [OnnxInputLayout.NCHW]：按 R/G/B 三个平面依次写入；
     *  - [OnnxInputLayout.NHWC]：按 R,G,B 交错写入。
     * [dst] 长度必须等于 `3 * width * height`。
     */
    fun fillImageNet(
        pixels: IntArray,
        width: Int,
        height: Int,
        layout: OnnxInputLayout,
        dst: FloatArray,
    ) {
        val plane = width * height
        require(pixels.size == plane) { "像素数量 ${pixels.size} 与输入尺寸 ${width}×$height 不一致" }
        require(dst.size == plane * 3) { "输入缓冲区长度 ${dst.size} 与输入尺寸 ${width}×$height 不一致" }
        when (layout) {
            OnnxInputLayout.NCHW -> {
                for (i in 0 until plane) {
                    val p = pixels[i]
                    dst[i] = (((p shr 16) and 0xFF) / 255f - MEAN_R) / STD_R
                    dst[plane + i] = (((p shr 8) and 0xFF) / 255f - MEAN_G) / STD_G
                    dst[2 * plane + i] = ((p and 0xFF) / 255f - MEAN_B) / STD_B
                }
            }
            OnnxInputLayout.NHWC -> {
                var out = 0
                for (p in pixels) {
                    dst[out++] = (((p shr 16) and 0xFF) / 255f - MEAN_R) / STD_R
                    dst[out++] = (((p shr 8) and 0xFF) / 255f - MEAN_G) / STD_G
                    dst[out++] = ((p and 0xFF) / 255f - MEAN_B) / STD_B
                }
            }
        }
    }
}