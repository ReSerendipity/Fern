package com.reserendipity.fern.core.engine.segment

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import com.reserendipity.fern.core.engine.litert.LiteRtGpuSession
import com.reserendipity.fern.core.engine.litert.LiteRtQuantContract
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max

/**
 * LiteRT（TensorFlow Lite）图像分割封装：加载单输入单输出的多类分割 .tflite。
 *
 * 支持的模型契约：
 *  - 输入张量 0：FLOAT32 / INT8 / UINT8，shape [1, H, W, 3]（NHWC），H/W 从模型读取
 *    · FLOAT32：按 MediaPipe Image Segmenter 约定归一化到 [0, 1]（像素 / 255）
 *    · INT8 / UINT8：按输入量化参数推断实数域并量化输入：
 *      - [0,1] → 像素 / 255 后量化（如 uint8 输入、scale=1/255、zp=0）
 *      - [-1,1] → 像素 / 127.5 - 1 后量化（如 DeepLabV3 int8、scale=1/127.5、zp=-1）
 *      - 其他 → ImageNet mean/std 归一化后量化
 *  - 输出张量 0：FLOAT32 / INT8 / UINT8，shape [1, H, W, C]，C in 2..64，H/W 与输入一致
 *    · FLOAT32：逐像素取 logits argmax
 *    · INT8 / UINT8：scale 为正时量化码大小顺序与反量化 logits 一致，直接按码值逐像素 argmax
 *  - 类别标签：6 类使用 MediaPipe Selfie 中文标签，21 类使用 PASCAL VOC 中文标签，其他类别数回退「类别 #n」
 */
class TfliteSegmentationEngine(private val context: Context? = null) : ImageSegmentationEngine {

    private val lock = Any()

    @Volatile
    override var isLoaded: Boolean = false
        private set

    @Volatile
    override var loadedModelPath: String? = null
        private set

    override val engineName: String = "LiteRT 2.5.0（TFLite 分割）"

    private var interpreter: Interpreter? = null
    private var gpu: LiteRtGpuSession? = null
    private var runtimeLabel: String = RUNTIME_LABEL
    private var inputWidth = 0
    private var inputHeight = 0
    private var inputDtype: DataType = DataType.FLOAT32
    private var inputScale = 0f
    private var inputZeroPoint = 0
    private var inputPreprocess: LiteRtQuantContract.PixelPreprocess =
        LiteRtQuantContract.PixelPreprocess.PIXEL_0_1
    private var outputDtype: DataType = DataType.FLOAT32
    private var classes = 0
    private var threads = 2

    private var inputBuffer: ByteBuffer? = null
    private var outputBuffer: ByteBuffer? = null

    override fun load(modelPath: String, threads: Int, preferGpu: Boolean): Result<SegmentationLoadInfo> = runCatching {
        synchronized(lock) {
            unloadLocked()
            val file = File(modelPath)
            if (!file.exists() || file.length() == 0L) {
                error("模型文件不存在或为空：$modelPath")
            }
            val boundedThreads = threads.coerceIn(1, 8)
            val startNs = System.nanoTime()
            val options = Interpreter.Options()
                .setNumThreads(boundedThreads)
                .setUseXNNPACK(true)
            val interp = Interpreter(file, options)
            try {
                val inTensor = interp.getInputTensor(0)
                val inShape = inTensor.shape()
                val inDtype = inTensor.dataType()
                require(inDtype == DataType.FLOAT32 || inDtype == DataType.UINT8 || inDtype == DataType.INT8) {
                    "图像分割仅支持 float32 / uint8 / int8 输入的 .tflite 模型（当前输入类型 $inDtype）"
                }
                require(inShape.size == 4 && inShape[0] == 1 && inShape[3] == 3) {
                    "图像分割需要 NHWC 输入 [1,H,W,3]（当前输入形状 ${inShape.contentToString()}）"
                }
                val h = inShape[1]
                val w = inShape[2]
                require(h > 0 && w > 0) { "模型输入高宽无效：${inShape.contentToString()}" }

                val inQuantized = inDtype != DataType.FLOAT32
                var inScale = 0f
                var inZeroPoint = 0
                if (inQuantized) {
                    val qp = inTensor.quantizationParams()
                    inScale = qp.scale
                    inZeroPoint = qp.zeroPoint
                    require(inScale > 0f) { "量化输入模型的 scale 无效（$inScale），无法量化图像像素" }
                }
                val inPreprocess = LiteRtQuantContract.inferPreprocess(
                    quantized = inQuantized,
                    scale = inScale,
                    zeroPoint = inZeroPoint,
                    qMin = qMin(inDtype),
                    qMax = qMax(inDtype),
                    floatDefault = LiteRtQuantContract.PixelPreprocess.PIXEL_0_1,
                )

                // 输出 shape 在 FlatBuffer 里可能为空，allocateTensors() 之后读取才有效
                interp.allocateTensors()
                require(interp.outputTensorCount == 1) {
                    "图像分割模型应只有 1 个输出张量（当前 ${interp.outputTensorCount} 个）；带多个输出的检测模型请到「目标检测」页运行"
                }
                val outTensor = interp.getOutputTensor(0)
                val outDtype = outTensor.dataType()
                require(outDtype == DataType.FLOAT32 || outDtype == DataType.UINT8 || outDtype == DataType.INT8) {
                    "图像分割仅支持 float32 / uint8 / int8 输出（当前输出类型 $outDtype）"
                }
                if (outDtype != DataType.FLOAT32) {
                    val qp = outTensor.quantizationParams()
                    require(qp.scale > 0f) { "量化输出模型的 scale 无效（${qp.scale}），无法保证逐像素 argmax 顺序" }
                }
                val outShape = outTensor.shape()
                require(outShape.size == 4 && outShape[0] == 1 && outShape[1] == h && outShape[2] == w) {
                    "分割模型输出应为与输入同高宽的 [1,H,W,C]（当前输出形状 ${outShape.contentToString()}，输入 ${h}×${w}）"
                }
                val c = outShape[3]
                require(c in 2..64) { "分割模型输出类别数无效：${outShape.contentToString()}" }

                var gpuSession: LiteRtGpuSession? = null
                var label = RUNTIME_LABEL
                if (preferGpu) {
                    val attempt = runCatching { LiteRtGpuSession(context, file.absolutePath) }
                    gpuSession = attempt.getOrNull()
                    if (gpuSession != null) {
                        label = gpuSession.runtimeLabel
                    } else {
                        label = "$RUNTIME_LABEL（GPU 不可用回退）"
                        Log.w(TAG, "LiteRT segmentation GPU init failed, fallback CPU: ${attempt.exceptionOrNull()?.message}")
                    }
                }
                val elapsedMs = max(0L, (System.nanoTime() - startNs) / 1_000_000)
                if (gpuSession != null) {
                    runCatching { interp.close() }
                    gpu = gpuSession
                    interpreter = null
                    inputBuffer = null
                    outputBuffer = null
                } else {
                    interpreter = interp
                    inputBuffer = ByteBuffer.allocateDirect(1 * h * w * 3 * bytesPerElement(inDtype))
                        .order(ByteOrder.nativeOrder())
                    outputBuffer = ByteBuffer.allocateDirect(1 * h * w * c * bytesPerElement(outDtype))
                        .order(ByteOrder.nativeOrder())
                }
                inputWidth = w
                inputHeight = h
                inputDtype = inDtype
                inputScale = inScale
                inputZeroPoint = inZeroPoint
                inputPreprocess = inPreprocess
                outputDtype = outDtype
                classes = c
                this.threads = boundedThreads
                runtimeLabel = label
                loadedModelPath = file.absolutePath
                isLoaded = true

                SegmentationLoadInfo(
                    modelPath = file.absolutePath,
                    inputShape = inShape.joinToString("×"),
                    outputShape = outShape.joinToString("×"),
                    inputWidth = w,
                    inputHeight = h,
                    classes = c,
                    threads = boundedThreads,
                    loadMs = elapsedMs,
                    runtime = label,
                    inputDtype = dtypeLabel(inDtype),
                    inputLayout = "NHWC",
                )
            } catch (t: Throwable) {
                runCatching { interp.close() }
                gpu?.let { runCatching { it.close() } }
                gpu = null
                throw t
            }
        }
    }

    override fun segment(bitmap: Bitmap): SegmentResult = synchronized(lock) {
        val preStart = System.nanoTime()
        val scaled = Bitmap.createBitmap(inputWidth, inputHeight, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(inputWidth * inputHeight)
        try {
            val canvas = Canvas(scaled)
            val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG or Paint.DITHER_FLAG)
            canvas.drawBitmap(bitmap, null, Rect(0, 0, inputWidth, inputHeight), paint)
            scaled.getPixels(pixels, 0, inputWidth, 0, 0, inputWidth, inputHeight)
        } finally {
            runCatching { scaled.recycle() }
        }
        val gpuSession = gpu
        if (gpuSession != null) {
            if (inputDtype == DataType.FLOAT32) {
                val floats = FloatArray(pixels.size * 3)
                fillFloatInput(pixels, floats)
                gpuSession.inputs[0].writeFloat(floats)
            } else {
                val bytes = ByteArray(pixels.size * 3)
                fillQuantizedInput(pixels, bytes)
                gpuSession.inputs[0].writeInt8(bytes)
            }
            val preprocessMs = max(0L, (System.nanoTime() - preStart) / 1_000_000)
            val inferStart = System.nanoTime()
            gpuSession.model.run(gpuSession.inputs, gpuSession.outputs)
            val mask = when (outputDtype) {
                DataType.FLOAT32 -> SegmentationPostprocess.argmaxMask(
                    gpuSession.outputs[0].readFloat(),
                    inputWidth * inputHeight,
                    classes,
                )
                DataType.INT8, DataType.UINT8 -> SegmentationPostprocess.argmaxMaskFromQuantized(
                    gpuSession.outputs[0].readInt8(),
                    inputWidth * inputHeight,
                    classes,
                    unsigned = outputDtype == DataType.UINT8,
                )
                else -> error("不支持的输出类型 $outputDtype")
            }
            val inferenceMs = max(0L, (System.nanoTime() - inferStart) / 1_000_000)
            return buildResult(mask, preprocessMs, inferenceMs)
        }
        val interp = interpreter ?: error("LiteRT 分割模型尚未加载")
        val input = inputBuffer ?: error("LiteRT 输入缓冲区尚未初始化")
        val output = outputBuffer ?: error("LiteRT 输出缓冲区尚未初始化")
        input.rewind()
        if (inputDtype == DataType.FLOAT32) {
            val floats = input.asFloatBuffer()
            val values = FloatArray(pixels.size * 3)
            fillFloatInput(pixels, values)
            floats.put(values)
            floats.rewind()
        } else {
            val bytes = ByteArray(pixels.size * 3)
            fillQuantizedInput(pixels, bytes)
            input.put(bytes)
        }
        input.rewind()
        val preprocessMs = max(0L, (System.nanoTime() - preStart) / 1_000_000)

        output.rewind()
        val inferStart = System.nanoTime()
        interp.runForMultipleInputsOutputs(arrayOf(input), linkedMapOf<Int, Any>(0 to output))
        val inferenceMs = max(0L, (System.nanoTime() - inferStart) / 1_000_000)

        output.rewind()
        val total = inputWidth * inputHeight
        val mask = when (outputDtype) {
            DataType.FLOAT32 -> {
                val floatBuffer = output.asFloatBuffer()
                val logits = FloatArray(total * classes)
                floatBuffer.get(logits)
                SegmentationPostprocess.argmaxMask(logits, total, classes)
            }
            DataType.INT8, DataType.UINT8 -> {
                val codes = ByteArray(total * classes)
                output.get(codes)
                SegmentationPostprocess.argmaxMaskFromQuantized(
                    codes,
                    total,
                    classes,
                    unsigned = outputDtype == DataType.UINT8,
                )
            }
            else -> error("不支持的输出类型 $outputDtype")
        }
        buildResult(mask, preprocessMs, inferenceMs)
    }

    override fun unload() {
        synchronized(lock) { unloadLocked() }
    }

    private fun unloadLocked() {
        runCatching { interpreter?.close() }
        interpreter = null
        gpu?.let { runCatching { it.close() } }
        gpu = null
        runtimeLabel = RUNTIME_LABEL
        inputBuffer = null
        outputBuffer = null
        inputWidth = 0
        inputHeight = 0
        inputDtype = DataType.FLOAT32
        inputScale = 0f
        inputZeroPoint = 0
        inputPreprocess = LiteRtQuantContract.PixelPreprocess.PIXEL_0_1
        outputDtype = DataType.FLOAT32
        classes = 0
        loadedModelPath = null
        isLoaded = false
    }

    private fun buildResult(mask: IntArray, preprocessMs: Long, inferenceMs: Long): SegmentResult {
        val labels = SegmentationPostprocess.labelsFor(classes)
        val shares = SegmentationPostprocess.shares(mask, classes, labels)
        return SegmentResult(
            shares = shares,
            mask = mask,
            maskWidth = inputWidth,
            maskHeight = inputHeight,
            preprocessMs = preprocessMs,
            inferenceMs = inferenceMs,
            inputWidth = inputWidth,
            inputHeight = inputHeight,
            inputDtype = dtypeLabel(inputDtype),
            inputLayout = "NHWC",
            classes = classes,
            runtime = runtimeLabel,
        )
    }

    private fun fillFloatInput(pixels: IntArray, out: FloatArray) {
        var idx = 0
        for (p in pixels) {
            out[idx++] = channelValue(p shr 16, MEAN_R, STD_R)
            out[idx++] = channelValue(p shr 8, MEAN_G, STD_G)
            out[idx++] = channelValue(p, MEAN_B, STD_B)
        }
    }

    private fun fillQuantizedInput(pixels: IntArray, out: ByteArray) {
        var idx = 0
        for (p in pixels) {
            out[idx++] = quantizeChannel(p shr 16, MEAN_R, STD_R).toByte()
            out[idx++] = quantizeChannel(p shr 8, MEAN_G, STD_G).toByte()
            out[idx++] = quantizeChannel(p, MEAN_B, STD_B).toByte()
        }
    }

    private fun channelValue(channel8: Int, mean: Float, std: Float): Float =
        LiteRtQuantContract.channelValue(inputPreprocess, channel8 and 0xFF, mean, std)

    private fun quantizeChannel(channel8: Int, mean: Float, std: Float): Int {
        return LiteRtQuantContract.quantize(
            value = channelValue(channel8, mean, std),
            scale = inputScale,
            zeroPoint = inputZeroPoint,
            qMin = qMin(inputDtype),
            qMax = qMax(inputDtype),
        )
    }

    private fun qMin(dtype: DataType): Int = when (dtype) {
        DataType.UINT8 -> 0
        DataType.INT8 -> -128
        else -> 0
    }

    private fun qMax(dtype: DataType): Int = when (dtype) {
        DataType.UINT8 -> 255
        DataType.INT8 -> 127
        else -> 0
    }

    private fun bytesPerElement(dtype: DataType): Int = when (dtype) {
        DataType.FLOAT32 -> 4
        else -> 1
    }

    private fun dtypeLabel(dtype: DataType): String = when (dtype) {
        DataType.FLOAT32 -> "float32"
        DataType.UINT8 -> "uint8（量化）"
        DataType.INT8 -> "int8（量化）"
        else -> dtype.toString()
    }

    companion object {
        private const val TAG = "TfliteSegmentationEngine"
        const val RUNTIME_LABEL = "LiteRT 2.5.0 · CPU/XNNPACK"

        // 与 MediaPipe / ImageNet 一致的归一化参数（仅量化输入落入 ImageNet 实数域时使用）
        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val STD_R = 0.229f
        private const val STD_G = 0.224f
        private const val STD_B = 0.225f
    }
}