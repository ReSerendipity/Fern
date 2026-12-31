package com.reserendipity.fern.core.engine.tflite

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.reserendipity.fern.core.engine.classify.ClassPrediction
import com.reserendipity.fern.core.engine.classify.ClassifyLoadInfo
import com.reserendipity.fern.core.engine.classify.ClassifyPostprocess
import com.reserendipity.fern.core.engine.classify.ClassifyResult
import com.reserendipity.fern.core.engine.classify.ImageClassifyEngine
import com.reserendipity.fern.core.engine.litert.LiteRtGpuSession
import com.reserendipity.fern.core.engine.litert.LiteRtQuantContract
import com.reserendipity.fern.core.engine.litert.TfliteInputContract
import com.reserendipity.fern.core.engine.modelLabelSearchDirs
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max

/**
 * LiteRT（TensorFlow Lite）解释器封装：加载 .tflite，执行 NHWC / NCHW 图像分类。
 *
 * 支持的模型契约：
 *  - 输入张量 0：FLOAT32 / INT8 / UINT8，shape [1, H, W, 3]（NHWC）或 [1, 3, H, W]（NCHW），H/W 从模型读取
 *    · 布局判定与打包见 [TfliteInputContract]（第 1 维与第 3 维同时为 3 的歧义形状按 NCHW 处理）
 *    · 量化输入按张量量化参数（scale / zeroPoint）自动选择预处理：
 *      - 实数域 [0,1]：像素 / 255 后量化（如 MobileNetV4 int8，scale=1/255、zp=-128，归一化在图内）
 *      - 实数域 [-1,1]：像素 / 127.5 - 1 后量化
 *      - 其他：按 ImageNet mean/std 归一化后再量化（如 litert-community MobileNetV2 int8 channelwise）
 *  - 输出张量 0：FLOAT32 / INT8 / UINT8，秩 1~3，元素数即类别数（ImageNet-1k 为 1000）
 *    · 量化输出先反量化；若数值是概率分布（图内已含 softmax），直接按概率排序并取 Top-5，
 *      否则对反量化后的 logits 做 softmax
 *  - 图片预处理：按目标宽高比中心裁剪后面积重采样（antialias）到 H×W，对齐模型卡流程
 *  - 非量化 float32 输入保持既有 ImageNet mean/std 归一化，后处理对 logits 做 softmax 取 Top-5
 *  - 同目录或上一级模型目录若存在 imagenet_classes.txt / labels.txt / classes.txt，则用作类别名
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
    private var inputSpec: TfliteInputContract.Spec? = null
    private var inputWidth = 0
    private var inputHeight = 0
    private var inputDtype: DataType = DataType.FLOAT32
    private var inputScale = 0f
    private var inputZeroPoint = 0
    private var inputPreprocess: LiteRtQuantContract.PixelPreprocess =
        LiteRtQuantContract.PixelPreprocess.IMAGENET_MEAN_STD
    private var outputDtype: DataType = DataType.FLOAT32
    private var outputScale = 0f
    private var outputZeroPoint = 0
    private var outputShape: IntArray = IntArray(0)
    private var outputCount = 0
    private var labels: List<String> = emptyList()
    private var labelsFile: String? = null
    private var threads = 2
    private var inputBuffer: ByteBuffer? = null
    private var outputBuffer: ByteBuffer? = null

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
                val inDtype = inTensor.dataType()
                require(inDtype == DataType.FLOAT32 || inDtype == DataType.UINT8 || inDtype == DataType.INT8) {
                    "仅支持 float32 / uint8 / int8 输入的 .tflite 分类模型（当前输入类型 $inDtype）"
                }
                val spec = TfliteInputContract.resolveSpec(inShape)
                requireNotNull(spec) {
                    "仅支持 NHWC [1,H,W,3] 或 NCHW [1,3,H,W] 的 4 维单图图像输入（当前输入形状 ${inShape.contentToString()}）"
                }
                val h = spec.height
                val w = spec.width

                val inQuantized = inDtype != DataType.FLOAT32
                var inScale = 0f
                var inZeroPoint = 0
                if (inQuantized) {
                    val qp = inTensor.quantizationParams()
                    inScale = qp.scale
                    inZeroPoint = qp.zeroPoint
                    require(inScale > 0f) {
                        "量化输入模型的 scale 无效（$inScale），无法量化图像像素"
                    }
                }
                val inPreprocess = LiteRtQuantContract.inferPreprocess(
                    quantized = inQuantized,
                    scale = inScale,
                    zeroPoint = inZeroPoint,
                    qMin = qMin(inDtype),
                    qMax = qMax(inDtype),
                    floatDefault = LiteRtQuantContract.PixelPreprocess.IMAGENET_MEAN_STD,
                )

                // 输出张量（尤其是量化参数 / 动态 shape）在 allocateTensors() 之后读取才可靠
                interp.allocateTensors()
                val outTensor = interp.getOutputTensor(0)
                val outDtype = outTensor.dataType()
                require(outDtype == DataType.FLOAT32 || outDtype == DataType.UINT8 || outDtype == DataType.INT8) {
                    "仅支持 float32 / uint8 / int8 输出的 .tflite 分类模型（当前输出类型 $outDtype）"
                }
                var outScale = 0f
                var outZeroPoint = 0
                if (outDtype != DataType.FLOAT32) {
                    val qp = outTensor.quantizationParams()
                    outScale = qp.scale
                    outZeroPoint = qp.zeroPoint
                    require(outScale > 0f) {
                        "量化输出模型的 scale 无效（$outScale），无法反量化分类结果"
                    }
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
                    outputBuffer = null
                } else {
                    interpreter = interp
                    inputBuffer = ByteBuffer.allocateDirect(1 * h * w * 3 * bytesPerElement(inDtype))
                        .order(ByteOrder.nativeOrder())
                    outputBuffer = ByteBuffer.allocateDirect(count * bytesPerElement(outDtype))
                        .order(ByteOrder.nativeOrder())
                }
                inputSpec = spec
                inputWidth = w
                inputHeight = h
                inputDtype = inDtype
                inputScale = inScale
                inputZeroPoint = inZeroPoint
                inputPreprocess = inPreprocess
                outputDtype = outDtype
                outputScale = outScale
                outputZeroPoint = outZeroPoint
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
                    inputLayout = spec.layout.label,
                    inputDtype = dtypeLabel(inDtype),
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
        // 先确认模型输入契约已就绪再裁剪（未加载时 inputWidth/Height 为 0，先裁剪会触发原生报错/无谓开销）（F-17）
        val spec = inputSpec ?: error("LiteRT 模型尚未加载")
        val pixels = TfliteImagePreprocess.centerCropAndResize(bitmap, inputWidth, inputHeight)

        val gpuSession = gpu
        if (gpuSession != null) {
            val attempt = runCatching { classifyOnGpu(gpuSession, pixels, spec, preStart) }
            if (attempt.isSuccess) return attempt.getOrThrow()
            Log.w(TAG, "LiteRT classify GPU run failed, fallback CPU: ${attempt.exceptionOrNull()?.message}")
            fallbackToCpuLocked("GPU 运行失败回退")
        }
        classifyOnCpu(pixels, spec, preStart)
    }

    /** GPU（OpenCL）路径推理：布局只影响打包顺序，TensorBuffer 按模型输入形状的线性内存写入。 */
    private fun classifyOnGpu(
        gpuSession: LiteRtGpuSession,
        pixels: IntArray,
        spec: TfliteInputContract.Spec,
        preStart: Long,
    ): ClassifyResult {
        if (inputDtype == DataType.FLOAT32) {
            val floats = FloatArray(pixels.size * 3)
            TfliteInputContract.packFloat(pixels, spec, inputPreprocess, floats)
            gpuSession.inputs[0].writeFloat(floats)
        } else {
            val bytes = ByteArray(pixels.size * 3)
            TfliteInputContract.packQuantized(
                pixels = pixels,
                spec = spec,
                preprocess = inputPreprocess,
                scale = inputScale,
                zeroPoint = inputZeroPoint,
                qMin = qMin(inputDtype),
                qMax = qMax(inputDtype),
                out = bytes,
            )
            gpuSession.inputs[0].writeInt8(bytes)
        }
        val preprocessMs = max(0L, (System.nanoTime() - preStart) / 1_000_000)
        val inferStart = System.nanoTime()
        gpuSession.model.run(gpuSession.inputs, gpuSession.outputs)
        val rawOutput = readGpuOutput(gpuSession)
        val inferenceMs = max(0L, (System.nanoTime() - inferStart) / 1_000_000)
        return buildResult(predictions(rawOutput), preprocessMs, inferenceMs, spec)
    }

    /** CPU / XNNPACK 路径推理。 */
    private fun classifyOnCpu(
        pixels: IntArray,
        spec: TfliteInputContract.Spec,
        preStart: Long,
    ): ClassifyResult {
        val interp = interpreter ?: error("LiteRT 模型尚未加载")
        val buffer = inputBuffer ?: error("LiteRT 输入缓冲区尚未初始化")
        val outBuffer = outputBuffer ?: error("LiteRT 输出缓冲区尚未初始化")
        buffer.rewind()
        if (inputDtype == DataType.FLOAT32) {
            val floats = buffer.asFloatBuffer()
            val values = FloatArray(pixels.size * 3)
            TfliteInputContract.packFloat(pixels, spec, inputPreprocess, values)
            floats.put(values)
            floats.rewind()
        } else {
            val bytes = ByteArray(pixels.size * 3)
            TfliteInputContract.packQuantized(
                pixels = pixels,
                spec = spec,
                preprocess = inputPreprocess,
                scale = inputScale,
                zeroPoint = inputZeroPoint,
                qMin = qMin(inputDtype),
                qMax = qMax(inputDtype),
                out = bytes,
            )
            buffer.put(bytes)
        }
        buffer.rewind()
        outBuffer.rewind()
        val preprocessMs = max(0L, (System.nanoTime() - preStart) / 1_000_000)

        val inferStart = System.nanoTime()
        interp.runForMultipleInputsOutputs(arrayOf(buffer), mapOf(0 to outBuffer))
        val inferenceMs = max(0L, (System.nanoTime() - inferStart) / 1_000_000)

        val rawOutput = readCpuOutput(outBuffer)
        return buildResult(predictions(rawOutput), preprocessMs, inferenceMs, spec)
    }

    private fun buildResult(
        predictions: List<ClassPrediction>,
        preprocessMs: Long,
        inferenceMs: Long,
        spec: TfliteInputContract.Spec,
    ): ClassifyResult = ClassifyResult(
        predictions = predictions,
        preprocessMs = preprocessMs,
        inferenceMs = inferenceMs,
        inputWidth = inputWidth,
        inputHeight = inputHeight,
        outputCount = outputCount,
        labelsSource = labelsFile,
        threads = threads,
        runtime = runtimeLabel,
        inputLayout = spec.layout.label,
        inputDtype = dtypeLabel(inputDtype),
    )

    /** GPU 运行期失败时关闭 GPU 会话，按原模型路径重建 CPU/XNNPACK 解释器与缓冲。 */
    private fun fallbackToCpuLocked(note: String) {
        val path = loadedModelPath ?: error("LiteRT 模型尚未加载")
        runCatching { gpu?.close() }
        gpu = null
        val options = Interpreter.Options()
            .setNumThreads(threads)
            .setUseXNNPACK(true)
        val interp = Interpreter(File(path), options)
        try {
            interp.allocateTensors()
        } catch (t: Throwable) {
            runCatching { interp.close() }
            throw t
        }
        interpreter = interp
        inputBuffer = ByteBuffer.allocateDirect(3 * inputWidth * inputHeight * bytesPerElement(inputDtype))
            .order(ByteOrder.nativeOrder())
        outputBuffer = ByteBuffer.allocateDirect(outputCount * bytesPerElement(outputDtype))
            .order(ByteOrder.nativeOrder())
        runtimeLabel = "$CPU_RUNTIME_LABEL · $threads 线程（$note）"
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
        outputBuffer = null
        inputDtype = DataType.FLOAT32
        inputScale = 0f
        inputZeroPoint = 0
        inputPreprocess = LiteRtQuantContract.PixelPreprocess.IMAGENET_MEAN_STD
        outputDtype = DataType.FLOAT32
        outputScale = 0f
        outputZeroPoint = 0
        labels = emptyList()
        labelsFile = null
        outputShape = IntArray(0)
        outputCount = 0
        inputSpec = null
        inputWidth = 0
        inputHeight = 0
        loadedModelPath = null
        isLoaded = false
    }

    private fun readGpuOutput(session: LiteRtGpuSession): FloatArray = when (outputDtype) {
        DataType.FLOAT32 -> session.outputs[0].readFloat()
        DataType.INT8, DataType.UINT8 -> dequantizeBytes(session.outputs[0].readInt8())
        else -> error("不支持的输出类型 $outputDtype")
    }

    private fun readCpuOutput(buffer: ByteBuffer): FloatArray {
        buffer.rewind()
        return when (outputDtype) {
            DataType.FLOAT32 -> {
                val floats = FloatArray(outputCount)
                buffer.asFloatBuffer().get(floats)
                floats
            }
            DataType.INT8, DataType.UINT8 -> {
                val bytes = ByteArray(outputCount)
                buffer.get(bytes)
                dequantizeBytes(bytes)
            }
            else -> error("不支持的输出类型 $outputDtype")
        }
    }

    private fun dequantizeBytes(bytes: ByteArray): FloatArray {
        val unsigned = outputDtype == DataType.UINT8
        return FloatArray(bytes.size) { i ->
            val q = if (unsigned) bytes[i].toInt() and 0xFF else bytes[i].toInt()
            LiteRtQuantContract.dequantize(q, outputScale, outputZeroPoint)
        }
    }

    private fun predictions(rawOutput: FloatArray): List<ClassPrediction> {
        val alreadyProbabilities = outputDtype != DataType.FLOAT32 &&
            ClassifyPostprocess.looksLikeProbabilities(rawOutput)
        return if (alreadyProbabilities) {
            ClassifyPostprocess.topKFromProbabilities(rawOutput, labels, TOP_K)
        } else {
            ClassifyPostprocess.topK(rawOutput, labels, TOP_K)
        }
    }

    /** 标签查找顺序：模型同目录 → 上一级模型目录（本地导入不查共享 imports/，见 [modelLabelSearchDirs]） */
    private fun loadLabels(dir: File?, expected: Int): Pair<String?, List<String>> {
        if (dir == null) return null to emptyList()
        val dirs = modelLabelSearchDirs(dir)
        for (d in dirs) {
            for (name in LABEL_CANDIDATES) {
                val f = File(d, name)
                if (!f.exists() || f.length() == 0L || f.length() > 4 * 1024 * 1024) continue
                val list = runCatching {
                    ClassifyPostprocess.parseLabels(f.readText(Charsets.UTF_8)).take(expected)
                }.getOrNull()?.takeIf { it.isNotEmpty() } ?: continue
                return name to list
            }
        }
        return null to emptyList()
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
        const val TOP_K = 5
        private const val TAG = "TfliteEngine"
        private const val CPU_RUNTIME_LABEL = "LiteRT 2.5.0 · CPU/XNNPACK"

        private val LABEL_CANDIDATES = listOf("imagenet_classes.txt", "labels.txt", "classes.txt")
    }
}
