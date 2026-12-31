package com.reserendipity.fern.core.engine.tflite

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import com.reserendipity.fern.core.engine.detect.DetectionLoadInfo
import com.reserendipity.fern.core.engine.detect.DetectionPostprocess
import com.reserendipity.fern.core.engine.detect.DetectionResult
import com.reserendipity.fern.core.engine.detect.ImageDetectionEngine
import com.reserendipity.fern.core.engine.litert.LiteRtGpuSession
import com.reserendipity.fern.core.engine.modelLabelSearchDirs
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * LiteRT（TensorFlow Lite）目标检测封装：加载内置 Detection_PostProcess 的 .tflite，
 * 一步输出 boxes / classes / scores / count 四个张量（内置 EfficientDet-Lite0 int8）。
 *
 * 模型契约：
 *  - 输入张量 0：FLOAT32 / UINT8 / INT8，shape [1, H, W, 3]（NHWC），H/W 从模型读取（EfficientDet-Lite0 为 320×320）
 *    · 浮点输入直接写入 [-1, 1] 归一化值；量化输入按 (scale, zeroPoint) 反算量化值（EfficientDet 的 scale=1/128、zp=127 换算后≈原始像素）
 *  - 输出张量（顺序固定）：[1,N,4] 归一化框（ymin,xmin,ymax,xmax）、[1,N] 类别、[1,N] 置信度、[1] 有效数量
 *  - 后处理：按置信度阈值过滤并按分数排序；标签默认 COCO 90 类（输出下标 = labelmap id - 1）
 *  - 同目录 / 上一级目录存在 coco_labels.txt / labels.txt / classes.txt 时用作类别名
 */
class TfliteDetectionEngine(private val context: Context? = null) : ImageDetectionEngine {

    private val lock = Any()

    @Volatile
    override var isLoaded: Boolean = false
        private set

    @Volatile
    override var loadedModelPath: String? = null
        private set

    override val engineName: String = "LiteRT 2.5.0（TFLite 检测）"

    private var interpreter: Interpreter? = null
    private var gpu: LiteRtGpuSession? = null
    private var runtimeLabel: String = RUNTIME_LABEL
    private var inputWidth = 0
    private var inputHeight = 0
    private var inputDtype: DataType = DataType.FLOAT32
    private var inputScale = 0f
    private var inputZeroPoint = 0
    private var candidateCount = 0
    private var labels: List<String> = DetectionPostprocess.COCO_LABELS
    private var labelsFile: String? = null
    private var threads = 2

    private var inputBuffer: ByteBuffer? = null
    private var boxesBuffer: ByteBuffer? = null
    private var classesBuffer: ByteBuffer? = null
    private var scoresBuffer: ByteBuffer? = null
    private var countBuffer: ByteBuffer? = null

    override fun load(modelPath: String, threads: Int, preferGpu: Boolean): Result<DetectionLoadInfo> = runCatching {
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
                require(inShape.size == 4 && inShape[0] == 1 && inShape[3] == 3) {
                    "目标检测需要 NHWC 输入 [1,H,W,3]（当前输入形状 ${inShape.contentToString()}）"
                }
                val h = inShape[1]
                val w = inShape[2]
                require(h > 0 && w > 0) { "模型输入高宽无效：${inShape.contentToString()}" }

                val dtype = inTensor.dataType()
                require(dtype == DataType.FLOAT32 || dtype == DataType.UINT8 || dtype == DataType.INT8) {
                    "仅支持 float32 / uint8 / int8 输入的检测模型（当前输入类型 $dtype）"
                }
                var scale = 0f
                var zeroPoint = 0
                if (dtype != DataType.FLOAT32) {
                    val qp = inTensor.quantizationParams()
                    scale = qp.scale
                    zeroPoint = qp.zeroPoint
                    require(scale > 0f) { "量化输入模型的 scale 无效（$scale），无法量化像素" }
                }

                interp.allocateTensors()

                val outCount = interp.outputTensorCount
                require(outCount == 4) {
                    "这不是带 Detection_PostProcess 的检测模型：需要 4 个输出（boxes/classes/scores/count），当前 $outCount 个"
                }
                val boxShape = interp.getOutputTensor(0).shape()
                require(boxShape.size == 3 && boxShape[0] == 1 && boxShape[2] == 4) {
                    "检测模型输出 0 应为 [1,N,4] 的归一化框（当前 ${boxShape.contentToString()}）"
                }
                val n = boxShape[1]
                require(n > 0) { "检测模型候选框数量无效：${boxShape.contentToString()}" }
                val classShape = interp.getOutputTensor(1).shape()
                val scoreShape = interp.getOutputTensor(2).shape()
                require(classShape.fold(1) { acc, v -> acc * v } == n) {
                    "检测模型输出 1 应为 [1,N] 类别下标（当前 ${classShape.contentToString()}）"
                }
                require(scoreShape.fold(1) { acc, v -> acc * v } == n) {
                    "检测模型输出 2 应为 [1,N] 置信度（当前 ${scoreShape.contentToString()}）"
                }
                val countShape = interp.getOutputTensor(3).shape()
                require(countShape.fold(1) { acc, v -> acc * v } == 1) {
                    "检测模型输出 3 应为 [1] 数量（当前 ${countShape.contentToString()}）"
                }

                val labelInfo = loadLabels(file.parentFile)

                var gpuSession: LiteRtGpuSession? = null
                var label = RUNTIME_LABEL
                if (preferGpu) {
                    val attempt = runCatching { LiteRtGpuSession(context, file.absolutePath) }
                    gpuSession = attempt.getOrNull()
                    if (gpuSession != null) {
                        label = gpuSession.runtimeLabel
                    } else {
                        label = "$RUNTIME_LABEL（GPU 不可用回退）"
                        Log.w(TAG, "LiteRT detection GPU init failed, fallback CPU: ${attempt.exceptionOrNull()?.message}")
                    }
                }
                val elapsedMs = max(0L, (System.nanoTime() - startNs) / 1_000_000)

                if (gpuSession != null) {
                    runCatching { interp.close() }
                    gpu = gpuSession
                    interpreter = null
                    inputBuffer = null
                    boxesBuffer = null
                    classesBuffer = null
                    scoresBuffer = null
                    countBuffer = null
                } else {
                    interpreter = interp
                    inputBuffer = ByteBuffer.allocateDirect(1 * h * w * 3 * bytesPerElement(dtype))
                        .order(ByteOrder.nativeOrder())
                    boxesBuffer = allocateOutput(interp, 0)
                    classesBuffer = allocateOutput(interp, 1)
                    scoresBuffer = allocateOutput(interp, 2)
                    countBuffer = allocateOutput(interp, 3)
                }
                inputWidth = w
                inputHeight = h
                inputDtype = dtype
                inputScale = scale
                inputZeroPoint = zeroPoint
                candidateCount = n
                labels = labelInfo.second
                labelsFile = labelInfo.first
                this.threads = boundedThreads
                runtimeLabel = label
                loadedModelPath = file.absolutePath
                isLoaded = true

                DetectionLoadInfo(
                    modelPath = file.absolutePath,
                    inputShape = inShape.joinToString("×"),
                    inputDtype = dtypeLabel(dtype),
                    inputWidth = w,
                    inputHeight = h,
                    candidateCount = n,
                    threads = boundedThreads,
                    loadMs = elapsedMs,
                    labelsFile = labelInfo.first,
                    labelsCount = labelInfo.second.size,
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

    override fun detect(bitmap: Bitmap): DetectionResult = synchronized(lock) {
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
                var idx = 0
                for (p in pixels) {
                    floats[idx++] = channel(p shr 16)
                    floats[idx++] = channel(p shr 8)
                    floats[idx++] = channel(p)
                }
                gpuSession.inputs[0].writeFloat(floats)
            } else {
                val bytes = ByteArray(pixels.size * 3)
                var idx = 0
                val hi = if (inputDtype == DataType.UINT8) 255 else 127
                val lo = if (inputDtype == DataType.UINT8) 0 else -128
                for (p in pixels) {
                    bytes[idx++] = quantize(channel(p shr 16), lo, hi).toByte()
                    bytes[idx++] = quantize(channel(p shr 8), lo, hi).toByte()
                    bytes[idx++] = quantize(channel(p), lo, hi).toByte()
                }
                gpuSession.inputs[0].writeInt8(bytes)
            }
            val preprocessMs = max(0L, (System.nanoTime() - preStart) / 1_000_000)
            val inferStart = System.nanoTime()
            gpuSession.model.run(gpuSession.inputs, gpuSession.outputs)
            val inferenceMs = max(0L, (System.nanoTime() - inferStart) / 1_000_000)
            val boxes = gpuSession.outputs[0].readFloat()
            val classes = gpuSession.outputs[1].readFloat()
            val scores = gpuSession.outputs[2].readFloat()
            val count = gpuSession.outputs[3].readFloat().firstOrNull()?.toInt() ?: 0
            val picked = DetectionPostprocess.pickDetailed(
                boxes = boxes,
                classes = classes,
                scores = scores,
                count = if (count in 1..candidateCount) count else candidateCount,
                labels = labels,
                threshold = 0f,
                maxResults = candidateCount,
                nmsIou = DetectionPostprocess.DEFAULT_NMS_IOU,
            )
            return DetectionResult(
                objects = picked.objects,
                preprocessMs = preprocessMs,
                inferenceMs = inferenceMs,
                inputWidth = inputWidth,
                inputHeight = inputHeight,
                inputLayout = "NHWC",
                inputDtype = dtypeLabel(inputDtype),
                candidateCount = candidateCount,
                labelsSource = labelsFile,
                runtime = runtimeLabel,
                nmsIou = DetectionPostprocess.DEFAULT_NMS_IOU,
                nmsDropped = picked.nmsDropped,
            )
        }
        val interp = interpreter ?: error("LiteRT 检测模型尚未加载")
        val buffer = inputBuffer ?: error("LiteRT 输入缓冲区尚未初始化")
        buffer.rewind()
        when (inputDtype) {
            DataType.FLOAT32 -> {
                val floats = buffer.asFloatBuffer()
                for (p in pixels) {
                    floats.put(channel(p shr 16))
                    floats.put(channel(p shr 8))
                    floats.put(channel(p))
                }
                floats.rewind()
            }
            DataType.UINT8 -> {
                for (p in pixels) {
                    buffer.put(quantize(channel(p shr 16), 0, 255).toByte())
                    buffer.put(quantize(channel(p shr 8), 0, 255).toByte())
                    buffer.put(quantize(channel(p), 0, 255).toByte())
                }
            }
            else -> {
                for (p in pixels) {
                    buffer.put(quantize(channel(p shr 16), -128, 127).toByte())
                    buffer.put(quantize(channel(p shr 8), -128, 127).toByte())
                    buffer.put(quantize(channel(p), -128, 127).toByte())
                }
            }
        }
        buffer.rewind()
        val preprocessMs = max(0L, (System.nanoTime() - preStart) / 1_000_000)

        val boxesBuf = boxesBuffer ?: error("检测输出缓冲区未初始化")
        val classesBuf = classesBuffer ?: error("检测输出缓冲区未初始化")
        val scoresBuf = scoresBuffer ?: error("检测输出缓冲区未初始化")
        val countBuf = countBuffer ?: error("检测输出缓冲区未初始化")
        listOf(boxesBuf, classesBuf, scoresBuf, countBuf).forEach { it.rewind() }
        val outputs = linkedMapOf<Int, Any>(
            0 to boxesBuf,
            1 to classesBuf,
            2 to scoresBuf,
            3 to countBuf,
        )
        val inferStart = System.nanoTime()
        interp.runForMultipleInputsOutputs(arrayOf(buffer), outputs)
        val inferenceMs = max(0L, (System.nanoTime() - inferStart) / 1_000_000)

        val boxes = readFloats(boxesBuf)
        val classes = readFloats(classesBuf)
        val scores = readFloats(scoresBuf)
        val count = readFloats(countBuf).firstOrNull()?.toInt() ?: 0
        val picked = DetectionPostprocess.pickDetailed(
            boxes = boxes,
            classes = classes,
            scores = scores,
            count = if (count in 1..candidateCount) count else candidateCount,
            labels = labels,
            threshold = 0f,
            maxResults = candidateCount,
            nmsIou = DetectionPostprocess.DEFAULT_NMS_IOU,
        )
        DetectionResult(
            objects = picked.objects,
            preprocessMs = preprocessMs,
            inferenceMs = inferenceMs,
            inputWidth = inputWidth,
            inputHeight = inputHeight,
            inputLayout = "NHWC",
            inputDtype = dtypeLabel(inputDtype),
            candidateCount = candidateCount,
            labelsSource = labelsFile,
            runtime = runtimeLabel,
            nmsIou = DetectionPostprocess.DEFAULT_NMS_IOU,
            nmsDropped = picked.nmsDropped,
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
        boxesBuffer = null
        classesBuffer = null
        scoresBuffer = null
        countBuffer = null
        labels = DetectionPostprocess.COCO_LABELS
        labelsFile = null
        inputWidth = 0
        inputHeight = 0
        candidateCount = 0
        loadedModelPath = null
        isLoaded = false
    }

    /** 单个通道的像素值 → 模型期望的 [-1, 1] 实数。 */
    private fun channel(pixel: Int): Float = ((pixel and 0xFF) / 255f) * 2f - 1f

    private fun quantize(value: Float, min: Int, max: Int): Int =
        ((value / inputScale).roundToInt() + inputZeroPoint).coerceIn(min, max)

    private fun readFloats(buffer: ByteBuffer): FloatArray {
        buffer.rewind()
        val floats = buffer.asFloatBuffer()
        val out = FloatArray(floats.remaining())
        floats.get(out)
        return out
    }

    private fun allocateOutput(interp: Interpreter, index: Int): ByteBuffer {
        val tensor = interp.getOutputTensor(index)
        require(tensor.dataType() == DataType.FLOAT32) {
            "检测模型输出 $index 应为 float32（当前 ${tensor.dataType()}）"
        }
        return ByteBuffer.allocateDirect(tensor.numBytes()).order(ByteOrder.nativeOrder())
    }

    private fun bytesPerElement(dtype: DataType): Int = when (dtype) {
        DataType.FLOAT32 -> 4
        else -> 1
    }

    private fun dtypeLabel(dtype: DataType): String = when (dtype) {
        DataType.FLOAT32 -> "float32"
        DataType.UINT8 -> "uint8"
        DataType.INT8 -> "int8"
        else -> dtype.toString()
    }

    private fun loadLabels(dir: File?): Pair<String?, List<String>> {
        if (dir == null) return null to DetectionPostprocess.COCO_LABELS
        for (base in modelLabelSearchDirs(dir)) {
            for (name in LABEL_CANDIDATES) {
                val f = File(base, name)
                if (!f.exists() || f.length() == 0L || f.length() > 4 * 1024 * 1024) continue
                val list = runCatching {
                    DetectionPostprocess.parseLabels(f.readText(Charsets.UTF_8))
                }.getOrNull()?.takeIf { it.isNotEmpty() } ?: continue
                return name to list
            }
        }
        return null to DetectionPostprocess.COCO_LABELS
    }

    companion object {
        private const val TAG = "TfliteDetectionEngine"
        const val RUNTIME_LABEL = "LiteRT 2.5.0 · CPU/XNNPACK"

        // 自定义 labels.txt 优先；其次兼容模型仓库自带的 coco_labels.txt / classes.txt
        private val LABEL_CANDIDATES = listOf(
            DetectionPostprocess.CUSTOM_LABELS_NAME,
            "coco_labels.txt",
            "classes.txt",
        )
    }
}
