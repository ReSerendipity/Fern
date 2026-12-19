package com.reserendipity.fern.core.engine.segment

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import com.reserendipity.fern.core.engine.litert.LiteRtGpuSession
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max

/**
 * LiteRT（TensorFlow Lite）图像分割封装：加载单输入单输出的多类分割 .tflite（内置 MediaPipe Selfie Multiclass）。
 *
 * 模型契约（2026-12-18 用 ai-edge-litert 2.5.0 实测 selfie_multiclass.tflite，16,371,837 B）：
 *  - 输入张量 0：FLOAT32，shape [1, 256, 256, 3]（NHWC），无量化（scale=0 / zeroPoint=0），
 *    按 MediaPipe Image Segmenter 约定归一化到 [0, 1]（像素 / 255）
 *  - 输出张量 0：FLOAT32，shape [1, 256, 256, 6]，逐像素 6 通道原始 logits（模型末尾无 softmax）
 *    → 后处理逐像素 argmax：0 背景、1 头发、2 身体皮肤、3 面部皮肤、4 衣服、5 其他（配饰）
 *  - 模型共 175 个算子，全部为内置算子（含 TRANSPOSE_CONV / RESIZE_BILINEAR / RESIZE_NEAREST_NEIGHBOR），无自定义 op
 *  - 输入/输出形状仍从模型读取而非写死：要求输入 [1,H,W,3] float32、单输出 [1,H,W,C] float32 且 H/W 与输入一致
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
                require(inTensor.dataType() == DataType.FLOAT32) {
                    "图像分割仅支持 float32 输入的 .tflite 模型（当前输入类型 ${inTensor.dataType()}）"
                }
                require(inShape.size == 4 && inShape[0] == 1 && inShape[3] == 3) {
                    "图像分割需要 NHWC 输入 [1,H,W,3]（当前输入形状 ${inShape.contentToString()}）"
                }
                val h = inShape[1]
                val w = inShape[2]
                require(h > 0 && w > 0) { "模型输入高宽无效：${inShape.contentToString()}" }

                // 输出 shape 在 FlatBuffer 里可能为空，allocateTensors() 之后读取才有效
                interp.allocateTensors()
                require(interp.outputTensorCount == 1) {
                    "图像分割模型应只有 1 个输出张量（当前 ${interp.outputTensorCount} 个）；带多个输出的检测模型请到「目标检测」页运行"
                }
                val outTensor = interp.getOutputTensor(0)
                require(outTensor.dataType() == DataType.FLOAT32) {
                    "图像分割仅支持 float32 输出（当前输出类型 ${outTensor.dataType()}）"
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
                    inputBuffer = ByteBuffer.allocateDirect(1 * h * w * 3 * 4)
                        .order(ByteOrder.nativeOrder())
                    outputBuffer = ByteBuffer.allocateDirect(1 * h * w * c * 4)
                        .order(ByteOrder.nativeOrder())
                }
                inputWidth = w
                inputHeight = h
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
            val floats = FloatArray(pixels.size * 3)
            var idx = 0
            for (p in pixels) {
                floats[idx++] = ((p shr 16) and 0xFF) / 255f
                floats[idx++] = ((p shr 8) and 0xFF) / 255f
                floats[idx++] = (p and 0xFF) / 255f
            }
            val preprocessMs = max(0L, (System.nanoTime() - preStart) / 1_000_000)
            val inferStart = System.nanoTime()
            gpuSession.inputs[0].writeFloat(floats)
            gpuSession.model.run(gpuSession.inputs, gpuSession.outputs)
            val logits = gpuSession.outputs[0].readFloat()
            val inferenceMs = max(0L, (System.nanoTime() - inferStart) / 1_000_000)
            val mask = SegmentationPostprocess.argmaxMask(logits, inputWidth * inputHeight, classes)
            val shares = SegmentationPostprocess.shares(mask, classes)
            return SegmentResult(
                shares = shares,
                mask = mask,
                maskWidth = inputWidth,
                maskHeight = inputHeight,
                preprocessMs = preprocessMs,
                inferenceMs = inferenceMs,
                inputWidth = inputWidth,
                inputHeight = inputHeight,
                inputDtype = "float32",
                inputLayout = "NHWC",
                classes = classes,
                runtime = runtimeLabel,
            )
        }
        val interp = interpreter ?: error("LiteRT 分割模型尚未加载")
        val input = inputBuffer ?: error("LiteRT 输入缓冲区尚未初始化")
        val output = outputBuffer ?: error("LiteRT 输出缓冲区尚未初始化")
        input.rewind()
        val floats = input.asFloatBuffer()
        for (p in pixels) {
            floats.put(((p shr 16) and 0xFF) / 255f)
            floats.put(((p shr 8) and 0xFF) / 255f)
            floats.put((p and 0xFF) / 255f)
        }
        floats.rewind()
        input.rewind()
        val preprocessMs = max(0L, (System.nanoTime() - preStart) / 1_000_000)

        output.rewind()
        val inferStart = System.nanoTime()
        interp.runForMultipleInputsOutputs(arrayOf(input), linkedMapOf<Int, Any>(0 to output))
        val inferenceMs = max(0L, (System.nanoTime() - inferStart) / 1_000_000)

        output.rewind()
        val floatBuffer = output.asFloatBuffer()
        val logits = FloatArray(inputWidth * inputHeight * classes)
        floatBuffer.get(logits)
        val mask = SegmentationPostprocess.argmaxMask(logits, inputWidth * inputHeight, classes)
        val shares = SegmentationPostprocess.shares(mask, classes)

        SegmentResult(
            shares = shares,
            mask = mask,
            maskWidth = inputWidth,
            maskHeight = inputHeight,
            preprocessMs = preprocessMs,
            inferenceMs = inferenceMs,
            inputWidth = inputWidth,
            inputHeight = inputHeight,
            inputDtype = "float32",
            inputLayout = "NHWC",
            classes = classes,
            runtime = runtimeLabel,
        )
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
        classes = 0
        loadedModelPath = null
        isLoaded = false
    }

    companion object {
        private const val TAG = "TfliteSegmentationEngine"
        const val RUNTIME_LABEL = "LiteRT 2.5.0 · CPU/XNNPACK"
    }
}