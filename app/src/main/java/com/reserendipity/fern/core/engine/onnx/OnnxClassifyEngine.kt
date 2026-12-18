package com.reserendipity.fern.core.engine.onnx

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import com.reserendipity.fern.core.engine.classify.ClassifyLoadInfo
import com.reserendipity.fern.core.engine.classify.ClassifyPostprocess
import com.reserendipity.fern.core.engine.classify.ClassifyResult
import com.reserendipity.fern.core.engine.classify.ImageClassifyEngine
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Collections
import kotlin.math.max

/**
 * ONNX Runtime 图像分类引擎（com.microsoft.onnxruntime:onnxruntime-android，CPU EP）。
 *
 * 当前支持的模型契约（以 MobileNetV2 Opset17 ONNX 为例）：
 *  - 单输入单输出，均为 float32 张量；
 *  - 输入 4 维：NCHW `[1,3,H,W]`（含动态 batch `[-1,3,H,W]`）或 NHWC `[1,H,W,3]`，
 *    H/W 从模型读取，动态维度回退 224×224（见 [OnnxClassifyContract]）；
 *  - 输出元素数即类别数（秩 1~4，动态 batch 按 1 归一化，如 `[-1,1000]` → 1000 类）；
 *  - 预处理：拉伸缩放到 H×W（Canvas 双线性）→ ImageNet mean/std 归一化；
 *  - 后处理：softmax + Top-5；模型文件目录（及上一级目录）的
 *    imagenet_classes.txt / labels.txt / classes.txt 作为类别名。
 */
class OnnxClassifyEngine : ImageClassifyEngine {

    private val lock = Any()

    @Volatile
    override var isLoaded: Boolean = false
        private set

    @Volatile
    override var loadedModelPath: String? = null
        private set

    override val engineName: String = "ONNX Runtime $RUNTIME_VERSION"

    private var environment: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var inputName: String = ""
    private var outputName: String = ""
    private var spec: OnnxInputSpec? = null
    private var inputShape: LongArray = LongArray(0)
    private var outputCount = 0
    private var labels: List<String> = emptyList()
    private var labelsFile: String? = null
    private var threads = 2
    private var inputFloats: FloatArray? = null
    private var directBuffer: ByteBuffer? = null
    private var floatView: FloatBuffer? = null
    private var runtimeLabel: String = ""

    override fun load(modelPath: String, threads: Int): Result<ClassifyLoadInfo> = runCatching {
        synchronized(lock) {
            unloadLocked()
            val file = File(modelPath)
            if (!file.exists() || file.length() == 0L) {
                error("模型文件不存在或为空：$modelPath")
            }
            val boundedThreads = threads.coerceIn(1, 8)
            val startNs = System.nanoTime()
            val env = OrtEnvironment.getEnvironment()
            val options = OrtSession.SessionOptions()
            val sess: OrtSession
            try {
                options.setIntraOpNumThreads(boundedThreads)
                options.setInterOpNumThreads(1)
                options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                sess = env.createSession(file.absolutePath, options)
            } finally {
                runCatching { options.close() }
            }
            try {
                val inNames = sess.inputNames.toList()
                require(inNames.size == 1) {
                    "ONNX 图像分类仅支持单输入模型（当前 ${inNames.size} 个输入：${inNames.joinToString()}）"
                }
                val outNames = sess.outputNames.toList()
                require(outNames.size == 1) {
                    "ONNX 图像分类仅支持单输出模型（当前 ${outNames.size} 个输出：${outNames.joinToString()}）"
                }
                val inName = inNames[0]
                val outName = outNames[0]

                val inNode = sess.inputInfo[inName] ?: error("无法读取 ONNX 输入张量信息：$inName")
                val inInfo = inNode.info as? TensorInfo
                    ?: error("ONNX 图像分类仅支持张量输入（当前输入 $inName 不是张量）")
                require(inInfo.type == OnnxJavaType.FLOAT) {
                    "ONNX 图像分类仅支持 float32 输入（当前输入类型 ${inInfo.type}）；量化 / float16 模型暂不支持"
                }
                val resolved = OnnxClassifyContract.resolveInput(inInfo.shape)

                val outNode = sess.outputInfo[outName] ?: error("无法读取 ONNX 输出张量信息：$outName")
                val outInfo = outNode.info as? TensorInfo
                    ?: error("ONNX 图像分类仅支持张量输出（当前输出 $outName 不是张量）")
                require(outInfo.type == OnnxJavaType.FLOAT) {
                    "ONNX 图像分类仅支持 float32 输出（当前输出类型 ${outInfo.type}）"
                }
                val outDims = outInfo.shape
                val count = OnnxClassifyContract.resolveOutputCount(outDims)
                val displayDims = outDims.copyOf()
                if (displayDims[0] <= 0L) displayDims[0] = 1L

                val labelInfo = loadLabels(file.parentFile, count)
                val elapsedMs = max(0L, (System.nanoTime() - startNs) / 1_000_000)
                val runtime = "ONNX Runtime ${runCatching { env.version }.getOrDefault(RUNTIME_VERSION)} · CPU · $boundedThreads 线程"

                val direct = ByteBuffer.allocateDirect(resolved.elementCount * 4).order(ByteOrder.nativeOrder())
                environment = env
                session = sess
                inputName = inName
                outputName = outName
                spec = resolved
                inputShape = resolved.shape
                outputCount = count
                labels = labelInfo.second
                labelsFile = labelInfo.first
                this.threads = boundedThreads
                runtimeLabel = runtime
                inputFloats = FloatArray(resolved.elementCount)
                directBuffer = direct
                floatView = direct.asFloatBuffer()
                loadedModelPath = file.absolutePath
                isLoaded = true

                ClassifyLoadInfo(
                    modelPath = file.absolutePath,
                    inputShape = resolved.shapeLabel,
                    outputShape = displayDims.joinToString("×"),
                    inputWidth = resolved.width,
                    inputHeight = resolved.height,
                    outputCount = count,
                    threads = boundedThreads,
                    loadMs = elapsedMs,
                    labelsFile = labelInfo.first,
                    labelsCount = labelInfo.second.size.coerceAtMost(count),
                    runtime = runtime,
                    inputLayout = resolved.layout.label,
                )
            } catch (t: Throwable) {
                runCatching { sess.close() }
                throw t
            }
        }
    }

    override fun classify(bitmap: Bitmap): ClassifyResult = synchronized(lock) {
        val env = environment ?: error("ONNX Runtime 模型尚未加载")
        val sess = session ?: error("ONNX Runtime 模型尚未加载")
        val curSpec = spec ?: error("ONNX Runtime 输入规格尚未初始化")
        val floats = floatView ?: error("ONNX Runtime 输入缓冲区尚未初始化")
        val dst = inputFloats ?: error("ONNX Runtime 输入缓冲区尚未初始化")

        val preStart = System.nanoTime()
        val scaled = Bitmap.createBitmap(curSpec.width, curSpec.height, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(curSpec.width * curSpec.height)
        try {
            val canvas = Canvas(scaled)
            val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG or Paint.DITHER_FLAG)
            canvas.drawBitmap(bitmap, null, Rect(0, 0, curSpec.width, curSpec.height), paint)
            scaled.getPixels(pixels, 0, curSpec.width, 0, 0, curSpec.width, curSpec.height)
        } finally {
            runCatching { scaled.recycle() }
        }
        OnnxClassifyContract.fillImageNet(pixels, curSpec.width, curSpec.height, curSpec.layout, dst)
        floats.clear()
        floats.put(dst)
        floats.flip()
        val preprocessMs = max(0L, (System.nanoTime() - preStart) / 1_000_000)

        val inferStart = System.nanoTime()
        var logits: FloatArray? = null
        val tensor = OnnxTensor.createTensor(env, floats, inputShape)
        try {
            val results = sess.run(Collections.singletonMap(inputName, tensor))
            try {
                val out = results.get(0) as? OnnxTensor ?: error("ONNX 模型输出不是张量")
                val fb = out.floatBuffer
                val n = fb.remaining()
                require(n == outputCount) { "ONNX 输出元素数（$n）与加载时的类别数（$outputCount）不一致" }
                logits = FloatArray(n).also { fb.get(it) }
            } finally {
                runCatching { results.close() }
            }
        } finally {
            runCatching { tensor.close() }
        }
        val inferenceMs = max(0L, (System.nanoTime() - inferStart) / 1_000_000)

        val outLogits = logits ?: error("ONNX 模型没有返回输出")
        val predictions = ClassifyPostprocess.topK(outLogits, labels, TOP_K)
        ClassifyResult(
            predictions = predictions,
            preprocessMs = preprocessMs,
            inferenceMs = inferenceMs,
            inputWidth = curSpec.width,
            inputHeight = curSpec.height,
            outputCount = outputCount,
            labelsSource = labelsFile,
            threads = threads,
            runtime = runtimeLabel,
            inputLayout = curSpec.layout.label,
        )
    }

    override fun unload() {
        synchronized(lock) { unloadLocked() }
    }

    private fun unloadLocked() {
        runCatching { session?.close() }
        session = null
        // OrtEnvironment 是进程级单例，关闭后不可再用，因此只解除引用不调用 close()
        environment = null
        inputName = ""
        outputName = ""
        spec = null
        inputShape = LongArray(0)
        outputCount = 0
        labels = emptyList()
        labelsFile = null
        threads = 2
        inputFloats = null
        directBuffer = null
        floatView = null
        runtimeLabel = ""
        loadedModelPath = null
        isLoaded = false
    }

    private fun loadLabels(dir: File?, expected: Int): Pair<String?, List<String>> {
        if (dir == null) return null to emptyList()
        // 与 ExecuTorch 一致：依次查模型文件目录与上一级模型目录，兼容放在子目录的模型文件
        val dirs = listOfNotNull(dir, dir.parentFile).distinct()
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

    companion object {
        const val TOP_K = 5
        const val RUNTIME_VERSION = "1.20.0"
        private val LABEL_CANDIDATES = listOf("imagenet_classes.txt", "labels.txt", "classes.txt")
    }
}