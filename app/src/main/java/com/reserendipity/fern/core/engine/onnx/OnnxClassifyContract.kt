package com.reserendipity.fern.core.engine.onnx

import kotlin.math.round

/** ONNX 分类模型的输入布局：PyTorch 导出的多为 NCHW，部分 TF/Keras 导出的为 NHWC。 */
enum class OnnxInputLayout(val label: String) {
    NCHW("NCHW"),
    NHWC("NHWC"),
}

/** ONNX 输入/输出张量允许的数据类型（float32 / float16 / int8 / uint8 量化）。 */
enum class OnnxIoDtype(val label: String, val byteSize: Int, val isQuantized: Boolean) {
    FLOAT("float32", 4, false),
    FLOAT16("float16", 2, false),
    INT8("int8", 1, true),
    UINT8("uint8", 1, true),
    ;

    /** 加载卡片与结果 footer 里展示的类型名，如「float32」「int8（量化）」。 */
    val displayLabel: String get() = if (isQuantized) "$label（量化）" else label
}

/**
 * 线性对称/非对称量化参数：`real = (q - zeroPoint) * scale`。
 * 量化输入时按 `q = clamp(round(x / scale) + zeroPoint)` 写入。
 */
data class OnnxQuantParams(
    val scale: Float,
    val zeroPoint: Int,
) {
    init {
        require(scale.isFinite() && scale > 0f) { "ONNX 量化参数无效（scale=$scale）" }
    }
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
    val dtype: OnnxIoDtype = OnnxIoDtype.FLOAT,
    val quantization: OnnxQuantParams? = null,
) {
    val shape: LongArray
        get() = when (layout) {
            OnnxInputLayout.NCHW -> longArrayOf(1L, 3L, height.toLong(), width.toLong())
            OnnxInputLayout.NHWC -> longArrayOf(1L, height.toLong(), width.toLong(), 3L)
        }

    val elementCount: Int get() = 3 * width * height

    val shapeLabel: String get() = shape.joinToString("×")

    /** 实际输入张量的字节数（float32=4、float16=2、int8/uint8=1）。 */
    val byteCount: Int get() = elementCount * dtype.byteSize
}

/**
 * ONNX 图像分类的纯 Kotlin 契约逻辑：输入/输出形状与 dtype 解析、量化/反量化、float16 编解码
 * 与 ImageNet 预处理。不依赖 Android 与 ONNX Runtime，可直接被纯 JVM 单元测试覆盖。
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
     * 把 ONNX Runtime 的 `OnnxJavaType.name`（或 ONNX TensorProto 类型名）映射为支持的 I/O 类型。
     * 不支持的位宽（float64 / int32 / bool / bfloat16 等）抛出带中文说明的异常。
     */
    fun resolveIoDtype(typeName: String, role: String): OnnxIoDtype = when (typeName.uppercase()) {
        "FLOAT", "FLOAT32" -> OnnxIoDtype.FLOAT
        "FLOAT16" -> OnnxIoDtype.FLOAT16
        "INT8" -> OnnxIoDtype.INT8
        "UINT8" -> OnnxIoDtype.UINT8
        else -> throw IllegalArgumentException(
            "ONNX 图像分类仅支持 float32 / float16 / int8 / uint8 ${role}张量（当前${role}类型 $typeName）"
        )
    }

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

    /**
     * 为已解析的输入规格补上读写类型与量化参数：
     *  - float32 / float16 为非量化类型，不允许携带量化参数；
     *  - int8 / uint8 必须提供模型中的量化参数（scale / zero_point），否则给出明确中文错误。
     */
    fun withIo(spec: OnnxInputSpec, dtype: OnnxIoDtype, quantization: OnnxQuantParams?): OnnxInputSpec {
        if (dtype.isQuantized) {
            requireNotNull(quantization) {
                "ONNX 量化输入（${dtype.label}）缺少量化参数：模型图中未找到输入张量的 scale / zero_point" +
                    "（支持 graph 量化注解，或首层 DequantizeLinear / QLinearConv / QLinearMatMul 等算子引用初始化的 scale 与 zero_point）"
            }
        } else {
            require(quantization == null) { "非量化输入类型 ${dtype.label} 不应携带量化参数" }
        }
        return spec.copy(dtype = dtype, quantization = quantization)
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
     * 检查量化输出所需的量化参数；float32 / float16 输出不允许携带量化参数。
     */
    fun requireOutputQuant(dtype: OnnxIoDtype, quantization: OnnxQuantParams?): OnnxQuantParams? {
        if (dtype.isQuantized) {
            requireNotNull(quantization) {
                "ONNX 量化输出（${dtype.label}）缺少量化参数：模型图中未找到输出张量的 scale / zero_point" +
                    "（支持 graph 量化注解，或末层 QuantizeLinear / QLinearConv / QLinearMatMul 等算子引用初始化的 scale 与 zero_point）"
            }
        } else {
            require(quantization == null) { "非量化输出类型 ${dtype.label} 不应携带量化参数" }
        }
        return quantization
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

    /**
     * 把已按 ImageNet 归一化的 float 数组量化为 int8 / uint8 原始字节：
     * `q = clamp(round(x / scale) + zeroPoint)`，uint8 范围 0..255，int8 范围 -128..127。
     * [dst] 长度必须等于 [src] 长度，且 [dtype] 必须是量化类型。
     */
    fun quantizeNormalized(
        src: FloatArray,
        dtype: OnnxIoDtype,
        quant: OnnxQuantParams,
        dst: ByteArray,
    ) {
        require(dtype.isQuantized) { "ONNX 输入类型 ${dtype.label} 不是量化类型，无需量化" }
        require(src.size == dst.size) { "量化缓冲区长度 ${dst.size} 与输入元素数 ${src.size} 不一致" }
        val min = if (dtype == OnnxIoDtype.UINT8) 0 else -128
        val max = if (dtype == OnnxIoDtype.UINT8) 255 else 127
        val invScale = 1f / quant.scale
        val zp = quant.zeroPoint
        for (i in src.indices) {
            val q = round(src[i] * invScale).toInt() + zp
            dst[i] = q.coerceIn(min, max).toByte()
        }
    }

    /**
     * 把 int8 / uint8 原始字节反量化为 float：`(q - zeroPoint) * scale`。
     * uint8 按无符号字节读取（0..255），int8 按有符号字节读取（-128..127）。
     */
    fun dequantizeToFloat(
        src: ByteArray,
        dtype: OnnxIoDtype,
        quant: OnnxQuantParams,
        dst: FloatArray,
    ) {
        require(dtype.isQuantized) { "ONNX 输出类型 ${dtype.label} 不是量化类型，无需反量化" }
        require(src.size == dst.size) { "反量化缓冲区长度 ${dst.size} 与输出元素数 ${src.size} 不一致" }
        val zp = quant.zeroPoint
        val scale = quant.scale
        for (i in src.indices) {
            val q = if (dtype == OnnxIoDtype.UINT8) src[i].toInt() and 0xFF else src[i].toInt()
            dst[i] = (q - zp) * scale
        }
    }

    /** 把 float 数组编码为 IEEE 754 binary16（round-to-nearest-even）位模式。 */
    fun floatsToFloat16(src: FloatArray, dst: ShortArray) {
        require(src.size == dst.size) { "float16 缓冲区长度 ${dst.size} 与输入元素数 ${src.size} 不一致" }
        for (i in src.indices) {
            dst[i] = floatToFloat16Bits(src[i]).toShort()
        }
    }

    /** 把 IEEE 754 binary16 位模式解码为 float 数组。 */
    fun float16ToFloats(src: ShortArray, dst: FloatArray) {
        require(src.size == dst.size) { "float 缓冲区长度 ${dst.size} 与 float16 元素数 ${src.size} 不一致" }
        for (i in src.indices) {
            dst[i] = float16BitsToFloat(src[i].toInt() and 0xFFFF)
        }
    }

    /** float32 → IEEE 754 binary16 位模式（0..0xFFFF），round-to-nearest-even，溢出为 ±Inf，NaN 保持 NaN。 */
    fun floatToFloat16Bits(value: Float): Int {
        val bits = java.lang.Float.floatToRawIntBits(value)
        val sign = (bits ushr 16) and 0x8000
        val exp = (bits ushr 23) and 0xFF
        val mant = bits and 0x7FFFFF
        if (exp == 0xFF) {
            // Inf 或 NaN（保留高 10 位尾数并将 quiet 位置 1）
            return if (mant == 0) sign or 0x7C00 else sign or 0x7E00 or (mant ushr 13)
        }
        val halfExp = exp - 127 + 15
        if (halfExp >= 31) return sign or 0x7C00
        if (halfExp <= 0) {
            if (halfExp < -10) return sign // 下溢为 ±0
            // 次正规数：补上隐含位后右移，带 round-to-nearest-even
            val mm = mant or 0x800000
            val shift = 14 - halfExp
            var half = mm ushr shift
            val rem = mm and ((1 shl shift) - 1)
            val midway = 1 shl (shift - 1)
            if (rem > midway || (rem == midway && (half and 1) != 0)) half++
            return sign or half
        }
        var half = (halfExp shl 10) or (mant ushr 13)
        val rem = mant and 0x1FFF
        if (rem > 0x1000 || (rem == 0x1000 && (half and 1) != 0)) {
            half++
        }
        return sign or half
    }

    /** IEEE 754 binary16 位模式（0..0xFFFF）→ float32。 */
    fun float16BitsToFloat(bits: Int): Float {
        val sign = (bits and 0x8000) shl 16
        val exp = (bits ushr 10) and 0x1F
        val mant = bits and 0x3FF
        if (exp == 0) {
            if (mant == 0) return java.lang.Float.intBitsToFloat(sign)
            // 次正规数规格化
            var mm = mant
            var e = 127 - 15 + 1
            while ((mm and 0x400) == 0) {
                mm = mm shl 1
                e--
            }
            mm = mm and 0x3FF
            return java.lang.Float.intBitsToFloat(sign or (e shl 23) or (mm shl 13))
        }
        if (exp == 31) {
            return java.lang.Float.intBitsToFloat(sign or 0x7F800000 or (mant shl 13))
        }
        return java.lang.Float.intBitsToFloat(sign or ((exp - 15 + 127) shl 23) or (mant shl 13))
    }
}