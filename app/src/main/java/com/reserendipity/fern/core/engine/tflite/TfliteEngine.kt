package com.reserendipity.fern.core.engine.tflite

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import com.reserendipity.fern.core.engine.classify.ClassifyLoadInfo
import com.reserendipity.fern.core.engine.classify.ClassifyPostprocess
import com.reserendipity.fern.core.engine.classify.ClassifyResult
import com.reserendipity.fern.core.engine.classify.ImageClassifyEngine
import com.reserendipity.fern.core.engine.litert.LiteRtGpuSession
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max

/**
 * LiteRT（TensorFlow Lite）解释器封装：加载 .tflite，执行 float32 NHWC 图像分类。
 *
 * 当前支持的模型契约（以 MobileNetV4 Conv Small TFLite 为例）：
 *  - 输入张量 0：FLOAT32，shape [1, H, W, 3]（NHWC），H/W 从模型读取（MobileNetV4 为 224×224）
 *  - 输出张量 0：FLOAT32，秩 1~3，元素数即类别数（ImageNet-1k 为 1000）
 *  - 预处理：拉伸缩放到 H×W，按 ImageNet mean/std 归一化（与模型卡一致）
 *  - 后处理：对输出 logits 做 softmax，取 Top-5
 *  - 同目录若存在 imagenet_classes.txt / labels.txt / classes.txt，则用作类别名
 */
class TfliteEngine(private val context: Context? = null) : ImageClassifyEngine {

    private val lock = Any()

    @Volatile
    override var isLoaded: Boolean = false
        private set

    @Volatile
    override var loadedModelPath: String? = null
        private set

    override val engineName: String = "LiteRT 2.5.0（TFLite 解释器）"

    private var interpreter: Interpreter? = null
    private var gpu: LiteRtGpuSession? = null
    private var runtimeLabel: String = CPU_RUNTIME_LABEL
    private var inputWidth = 0
    private var inputHeight = 0
    private var outputShape: IntArray = IntArray(0)
    private var outputCount = 0
    private var labels: List<String> = emptyList()
    private var labelsFile: String? = null
    private var threads = 2
    private var inputBuffer: ByteBuffer? = null

    override fun load(modelPath: String, threads: Int, preferGpu: Boolean): Result<ClassifyLoadInfo> = runCatching {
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
                    "仅支持 float32 输入的 .tflite 模型（当前输入类型 ${inTensor.dataType()}）；量化模型暂不支持"
                }
                require(inShape.size == 4 && inShape[0] == 1 && inShape[3] == 3) {
                    "仅支持 NHWC 输入 [1,H,W,3]（当前输入形状 ${inShape.contentToString()}）"
                }
                val h = inShape[1]
                val w = inShape[2]
                require(h > 0 && w > 0) { "模型输入高宽无效：${inShape.contentToString()}" }

                val outTensor = interp.getOutputTensor(0)
                require(outTensor.dataType() == DataType.FLOAT32) {
                    "仅支持 float32 输出的 .tflite 模型（当前输出类型 ${outTensor.dataType()}）"
                }
                val outShape = outTensor.shape()
                require(outShape.isNotEmpty() && outShape.size <= 3) {
                    "暂不支持 ${outShape.size} 维输出张量（${outShape.contentToString()}）"
                }
                val count = outShape.fold(1) { acc, v -> acc * v }
                require(count > 0) { "模型输出元素数无效：${outShape.contentToString()}" }

                val labelInfo = loadLabels(file.parentFile, count)

                var gpuSession: LiteRtGpuSession? = null
                var label = "LiteRT 2.5.0 · CPU/XNNPACK · $boundedThreads 线程"
                if (preferGpu) {
                    val attempt = runCatching { LiteRtGpuSession(context, file.absolutePath) }
                    gpuSession = attempt.getOrNull()
                    if (gpuSession != null) {
                        label = gpuSession.runtimeLabel
                    } else {
                        label = "LiteRT 2.5.0 · CPU/XNNPACK · $boundedThreads 线程（GPU 不可用回退）"
                        Log.w(TAG, "LiteRT classify GPU init failed, fallback CPU: ${attempt.exceptionOrNull()?.message}")
                    }
                }
                val elapsedMs = max(0L, (System.nanoTime() - startNs) / 1_000_000)

                if (gpuSession != null) {
                    runCatching { interp.close() }
                    gpu = gpuSession
                    interpreter = null
                    inputBuffer = null
                } else {
                    interpreter = interp
                    inputBuffer = ByteBuffer.allocateDirect(1 * h * w * 3 * 4)
                        .order(ByteOrder.nativeOrder())
                }
                inputWidth = w
                inputHeight = h
                outputShape = outShape
                outputCount = count
                labels = labelInfo.second
                labelsFile = labelInfo.first
                this.threads = boundedThreads
                runtimeLabel = label
                loadedModelPath = file.absolutePath
                isLoaded = true

                ClassifyLoadInfo(
                    modelPath = file.absolutePath,
                    inputShape = inShape.joinToString("×"),
                    outputShape = outShape.joinToString("×"),
                    inputWidth = w,
                    inputHeight = h,
                    outputCount = count,
                    threads = boundedThreads,
                    loadMs = elapsedMs,
                    labelsFile = labelInfo.first,
                    labelsCount = labelInfo.second.size.coerceAtMost(count),
                    runtime = label,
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

    override fun classify(bitmap: Bitmap): ClassifyResult = synchronized(lock) {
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
                val r = ((p shr 16) and 0xFF) / 255f
                val g = ((p shr 8) and 0xFF) / 255f
                val b = (p and 0xFF) / 255f
                floats[idx++] = (r - MEAN_R) / STD_R
                floats[idx++] = (g - MEAN_G) / STD_G
                floats[idx++] = (b - MEAN_B) / STD_B
            }
            val preprocessMs = max(0L, (System.nanoTime() - preStart) / 1_000_000)
            val inferStart = System.nanoTime()
            gpuSession.inputs[0].writeFloat(floats)
            gpuSession.model.run(gpuSession.inputs, gpuSession.outputs)
            val logits = gpuSession.outputs[0].readFloat()
            val inferenceMs = max(0L, (System.nanoTime() - inferStart) / 1_000_000)
            val predictions = ClassifyPostprocess.topK(logits, labels, TOP_K)
            return ClassifyResult(
                predictions = predictions,
                preprocessMs = preprocessMs,
                inferenceMs = inferenceMs,
                inputWidth = inputWidth,
                inputHeight = inputHeight,
                outputCount = outputCount,
                labelsSource = labelsFile,
                threads = threads,
                runtime = runtimeLabel,
                inputLayout = "NHWC",
            )
        }
        val interp = interpreter ?: error("LiteRT 模型尚未加载")
        val buffer = inputBuffer ?: error("LiteRT 输入缓冲区尚未初始化")
        buffer.rewind()
        val floats = buffer.asFloatBuffer()
        for (p in pixels) {
            val r = ((p shr 16) and 0xFF) / 255f
            val g = ((p shr 8) and 0xFF) / 255f
            val b = (p and 0xFF) / 255f
            floats.put((r - MEAN_R) / STD_R)
            floats.put((g - MEAN_G) / STD_G)
            floats.put((b - MEAN_B) / STD_B)
        }
        floats.rewind()
        buffer.rewind()
        val preprocessMs = max(0L, (System.nanoTime() - preStart) / 1_000_000)

        val outputObj: Any = when (outputShape.size) {
            1 -> FloatArray(outputCount)
            2 -> Array(outputShape[0]) { FloatArray(outputShape[1]) }
            3 -> Array(outputShape[0]) { Array(outputShape[1]) { FloatArray(outputShape[2]) } }
            else -> error("不支持的输出秩 ${outputShape.size}")
        }
        val inferStart = System.nanoTime()
        interp.run(buffer, outputObj)
        val inferenceMs = max(0L, (System.nanoTime() - inferStart) / 1_000_000)

        val logits: FloatArray = when (outputObj) {
            is FloatArray -> outputObj
            is Array<*> -> flatten(logits = outputObj, expected = outputCount)
            else -> error("未知输出缓冲区")
        }
        val predictions = ClassifyPostprocess.topK(logits, labels, TOP_K)
        ClassifyResult(
            predictions = predictions,
            preprocessMs = preprocessMs,
            inferenceMs = inferenceMs,
            inputWidth = inputWidth,
            inputHeight = inputHeight,
            outputCount = outputCount,
            labelsSource = labelsFile,
            threads = threads,
            runtime = runtimeLabel,
            inputLayout = "NHWC",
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
        runtimeLabel = CPU_RUNTIME_LABEL
        inputBuffer = null
        labels = emptyList()
        labelsFile = null
        outputShape = IntArray(0)
        outputCount = 0
        inputWidth = 0
        inputHeight = 0
        loadedModelPath = null
        isLoaded = false
    }

    private fun loadLabels(dir: File?, expected: Int): Pair<String?, List<String>> {
        if (dir == null) return null to emptyList()
        for (name in LABEL_CANDIDATES) {
            val f = File(dir, name)
            if (!f.exists() || f.length() == 0L || f.length() > 4 * 1024 * 1024) continue
            val list = runCatching {
                ClassifyPostprocess.parseLabels(f.readText(Charsets.UTF_8)).take(expected)
            }.getOrNull()?.takeIf { it.isNotEmpty() } ?: continue
            return name to list
        }
        return null to emptyList()
    }

    private fun flatten(logits: Array<*>, expected: Int): FloatArray {
        val out = FloatArray(expected)
        var idx = 0
        fun visit(node: Any?) {
            when (node) {
                is FloatArray -> for (v in node) if (idx < out.size) out[idx++] = v
                is Array<*> -> for (child in node) visit(child)
            }
        }
        visit(logits)
        return out
    }

    companion object {
        const val TOP_K = 5
        private const val TAG = "TfliteEngine"
        private const val CPU_RUNTIME_LABEL = "LiteRT 2.5.0 · CPU/XNNPACK"

        // timm / MobileNetV4 模型卡给出的 ImageNet 归一化参数
        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val STD_R = 0.229f
        private const val STD_G = 0.224f
        private const val STD_B = 0.225f

        private val LABEL_CANDIDATES = listOf("imagenet_classes.txt", "labels.txt", "classes.txt")
    }
}