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
import java.nio.ShortBuffer
import java.util.Collections
import kotlin.math.max

/** ONNX Runtime 会话使用的执行后端。AUTO 优先尝试 XNNPACK，失败回退 CPU；NNAPI / QNN 需手动选择。 */
enum class OnnxExecutionBackend(val label: String) {
    AUTO("自动"),
    CPU("CPU"),
    XNNPACK("XNNPACK"),
    NNAPI("NNAPI"),
    QNN("QNN NPU"),
}

internal data class OnnxBackendAttempt(val mode: OnnxExecutionBackend, val label: String)

/** ONNX 会话尝试顺序（纯策略函数）：非 Qualcomm 设备直接跳过 QNN EP，避免触发不支持的厂商 EP。 */
internal fun planOnnxAttempts(chosen: OnnxExecutionBackend, qnnSupported: Boolean): List<OnnxBackendAttempt> = when (chosen) {
    OnnxExecutionBackend.CPU -> listOf(OnnxBackendAttempt(OnnxExecutionBackend.CPU, "CPU"))
    OnnxExecutionBackend.AUTO -> listOf(
        OnnxBackendAttempt(OnnxExecutionBackend.XNNPACK, "XNNPACK+CPU"),
        OnnxBackendAttempt(OnnxExecutionBackend.CPU, "CPU（XNNPACK 回退）"),
    )
    OnnxExecutionBackend.XNNPACK -> listOf(
        OnnxBackendAttempt(OnnxExecutionBackend.XNNPACK, "XNNPACK+CPU"),
        OnnxBackendAttempt(OnnxExecutionBackend.CPU, "CPU（XNNPACK 回退）"),
    )
    OnnxExecutionBackend.NNAPI -> listOf(
        OnnxBackendAttempt(OnnxExecutionBackend.NNAPI, "NNAPI+CPU"),
        OnnxBackendAttempt(OnnxExecutionBackend.CPU, "CPU（NNAPI 回退）"),
    )
    OnnxExecutionBackend.QNN -> if (!qnnSupported) {
        listOf(OnnxBackendAttempt(OnnxExecutionBackend.CPU, "CPU（非 Qualcomm 设备，QNN 不可用回退）"))
    } else {
        listOf(
            OnnxBackendAttempt(OnnxExecutionBackend.QNN, "QNN HTP+CPU"),
            OnnxBackendAttempt(OnnxExecutionBackend.CPU, "CPU（QNN 回退）"),
        )
    }
}

/**
 * ONNX Runtime 图像分类引擎（com.microsoft.onnxruntime:onnxruntime-android）。
 *
 * 支持的模型契约（以 MobileNetV2 Opset17 ONNX 为例）：
 *  - 单输入单输出，输入/输出类型为 float32 / float16 / int8 / uint8（量化）；
 *  - 输入 4 维：NCHW `[1,3,H,W]`（含动态 batch `[-1,3,H,W]`）或 NHWC `[1,H,W,3]`，
 *    H/W 从模型读取，动态维度回退 224×224（见 [OnnxClassifyContract]）；
 *  - 量化 I/O（int8 / uint8）的 scale / zero_point 从模型 protobuf 的量化注解或首/末层量化算子解析；
 *  - 输出元素数即类别数（秩 1~4，动态 batch 按 1 归一化，如 `[-1,1000]` → 1000 类）；
 *  - 预处理：拉伸缩放到 H×W（Canvas 双线性）→ ImageNet mean/std 归一化 → 按输入类型量化 / 转 float16；
 *  - 执行后端：CPU / XNNPACK / NNAPI / QNN NPU 可选（AUTO = XNNPACK → CPU 回退；QNN 使用 HTP，失败回退 CPU）；
 *  - 外置权重：同目录 `<模型名>.onnx.data` 会被 ONNX Runtime 自动加载，缺失时给出中文提示；
 *  - 后处理：量化输出先反量化，再 softmax + Top-5；模型文件目录（及上一级目录）的
 *    imagenet_classes.txt / labels.txt / classes.txt 作为类别名。
 */
class OnnxClassifyEngine(
    private val supportsQnnNpu: Boolean = true,
) : ImageClassifyEngine {

    /** 期望的执行后端；在 [load] 时读取，不直接改变已加载会话。 */
    @Volatile
    var backend: OnnxExecutionBackend = OnnxExecutionBackend.AUTO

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
    private var outputDtype: OnnxIoDtype = OnnxIoDtype.FLOAT
    private var outputQuant: OnnxQuantParams? = null
    private var outputCount = 0
    private var labels: List<String> = emptyList()
    private var labelsFile: String? = null
    private var threads = 2
    private var inputFloats: FloatArray? = null
    private var directBuffer: ByteBuffer? = null
    private var floatView: FloatBuffer? = null
    private var shortView: ShortBuffer? = null
    private var halfScratch: ShortArray? = null
    private var byteScratch: ByteArray? = null
    private var runtimeLabel: String = ""

    override fun load(modelPath: String, threads: Int, preferGpu: Boolean): Result<ClassifyLoadInfo> = runCatching {
        synchronized(lock) {
            unloadLocked()
            val file = File(modelPath)
            if (!file.exists() || file.length() == 0L) {
                error("模型文件不存在或为空：$modelPath")
            }
            val boundedThreads = threads.coerceIn(1, 8)
            val startNs = System.nanoTime()
            val env = OrtEnvironment.getEnvironment()
            val chosenBackend = backend
            val (sess, backendLabel) = openSession(env, file, boundedThreads, chosenBackend)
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
                val inDtype = OnnxClassifyContract.resolveIoDtype(inInfo.type.name, "输入")

                val outNode = sess.outputInfo[outName] ?: error("无法读取 ONNX 输出张量信息：$outName")
                val outInfo = outNode.info as? TensorInfo
                    ?: error("ONNX 图像分类仅支持张量输出（当前输出 $outName 不是张量）")
                val outDtype = OnnxClassifyContract.resolveIoDtype(outInfo.type.name, "输出")

                val resolvedShape = OnnxClassifyContract.resolveInput(inInfo.shape)
                val outDims = outInfo.shape
                val count = OnnxClassifyContract.resolveOutputCount(outDims)

                // 仅当 I/O 为 int8 / uint8 时才读取模型 protobuf 中的量化参数；解析失败按缺失处理并给出明确中文错误
                val quantPair = if (inDtype.isQuantized || outDtype.isQuantized) {
                    runCatching { OnnxQuantParamReader.read(file, inName, outName) }
                        .getOrDefault(OnnxIoQuantParams(null, null))
                } else {
                    OnnxIoQuantParams(null, null)
                }
                val resolved = OnnxClassifyContract.withIo(
                    resolvedShape,
                    inDtype,
                    if (inDtype.isQuantized) quantPair.input else null,
                )
                val outQuant = OnnxClassifyContract.requireOutputQuant(
                    outDtype,
                    if (outDtype.isQuantized) quantPair.output else null,
                )
                validateQuantRange(inDtype, resolved.quantization, "输入")
                validateQuantRange(outDtype, outQuant, "输出")

                val displayDims = outDims.copyOf()
                if (displayDims[0] <= 0L) displayDims[0] = 1L

                val labelInfo = loadLabels(file.parentFile, count)
                val elapsedMs = max(0L, (System.nanoTime() - startNs) / 1_000_000)
                val runtime = "ONNX Runtime ${runCatching { env.version }.getOrDefault(RUNTIME_VERSION)} · " +
                    "$backendLabel · $boundedThreads 线程"

                // 输入缓冲区按元素类型分配：float32=4 字节、float16=2 字节、int8/uint8=1 字节
                val direct = ByteBuffer.allocateDirect(resolved.byteCount).order(ByteOrder.nativeOrder())
                environment = env
                session = sess
                inputName = inName
                outputName = outName
                spec = resolved
                inputShape = resolved.shape
                outputDtype = outDtype
                outputQuant = outQuant
                outputCount = count
                labels = labelInfo.second
                labelsFile = labelInfo.first
                this.threads = boundedThreads
                runtimeLabel = runtime
                inputFloats = FloatArray(resolved.elementCount)
                directBuffer = direct
                when (inDtype) {
                    OnnxIoDtype.FLOAT -> floatView = direct.asFloatBuffer()
                    OnnxIoDtype.FLOAT16 -> {
                        shortView = direct.asShortBuffer()
                        halfScratch = ShortArray(resolved.elementCount)
                    }
                    OnnxIoDtype.INT8, OnnxIoDtype.UINT8 -> {
                        byteScratch = ByteArray(resolved.elementCount)
                    }
                }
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
                    inputDtype = resolved.dtype.displayLabel,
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
        val tensor: OnnxTensor = when (curSpec.dtype) {
            OnnxIoDtype.FLOAT -> {
                val floats = floatView ?: error("ONNX Runtime 输入缓冲区尚未初始化")
                floats.clear()
                floats.put(dst)
                floats.flip()
                OnnxTensor.createTensor(env, floats, inputShape)
            }
            OnnxIoDtype.FLOAT16 -> {
                val shorts = shortView ?: error("ONNX Runtime 输入缓冲区尚未初始化")
                val scratch = halfScratch ?: error("ONNX Runtime 输入缓冲区尚未初始化")
                OnnxClassifyContract.floatsToFloat16(dst, scratch)
                shorts.clear()
                shorts.put(scratch)
                shorts.flip()
                OnnxTensor.createTensor(env, shorts, inputShape, OnnxJavaType.FLOAT16)
            }
            OnnxIoDtype.INT8, OnnxIoDtype.UINT8 -> {
                val buffer = directBuffer ?: error("ONNX Runtime 输入缓冲区尚未初始化")
                val scratch = byteScratch ?: error("ONNX Runtime 输入缓冲区尚未初始化")
                val quant = curSpec.quantization ?: error("ONNX 量化输入缺少量化参数")
                OnnxClassifyContract.quantizeNormalized(dst, curSpec.dtype, quant, scratch)
                buffer.clear()
                buffer.put(scratch)
                buffer.flip()
                val javaType = if (curSpec.dtype == OnnxIoDtype.INT8) OnnxJavaType.INT8 else OnnxJavaType.UINT8
                OnnxTensor.createTensor(env, buffer, inputShape, javaType)
            }
        }
        val preprocessMs = max(0L, (System.nanoTime() - preStart) / 1_000_000)

        val inferStart = System.nanoTime()
        val logits: FloatArray
        try {
            val results = sess.run(Collections.singletonMap(inputName, tensor))
            try {
                val out = results.get(0) as? OnnxTensor ?: error("ONNX 模型输出不是张量")
                logits = readOutputLogits(out)
            } finally {
                runCatching { results.close() }
            }
        } finally {
            runCatching { tensor.close() }
        }
        val inferenceMs = max(0L, (System.nanoTime() - inferStart) / 1_000_000)

        val predictions = ClassifyPostprocess.topK(logits, labels, TOP_K)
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
            inputDtype = curSpec.dtype.displayLabel,
        )
    }

    /** 按输出张量类型读出 float32 logits：float32 直读，float16 解码，int8/uint8 反量化。 */
    private fun readOutputLogits(out: OnnxTensor): FloatArray = when (outputDtype) {
        OnnxIoDtype.FLOAT -> {
            val fb = out.floatBuffer
            val n = fb.remaining()
            require(n == outputCount) { "ONNX 输出元素数（$n）与加载时的类别数（$outputCount）不一致" }
            FloatArray(n).also { fb.get(it) }
        }
        OnnxIoDtype.FLOAT16 -> {
            val sb = out.shortBuffer
            val n = sb.remaining()
            require(n == outputCount) { "ONNX 输出元素数（$n）与加载时的类别数（$outputCount）不一致" }
            val raw = ShortArray(n).also { sb.get(it) }
            val outFloats = FloatArray(n)
            OnnxClassifyContract.float16ToFloats(raw, outFloats)
            outFloats
        }
        OnnxIoDtype.INT8, OnnxIoDtype.UINT8 -> {
            val bb = out.byteBuffer
            val n = bb.remaining()
            require(n == outputCount) { "ONNX 输出元素数（$n）与加载时的类别数（$outputCount）不一致" }
            val raw = ByteArray(n).also { bb.get(it) }
            val quant = outputQuant ?: error("ONNX 量化输出缺少量化参数")
            val outFloats = FloatArray(n)
            OnnxClassifyContract.dequantizeToFloat(raw, outputDtype, quant, outFloats)
            outFloats
        }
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
        outputDtype = OnnxIoDtype.FLOAT
        outputQuant = null
        outputCount = 0
        labels = emptyList()
        labelsFile = null
        threads = 2
        inputFloats = null
        directBuffer = null
        floatView = null
        shortView = null
        halfScratch = null
        byteScratch = null
        runtimeLabel = ""
        loadedModelPath = null
        isLoaded = false
    }

    // ------------------------------------------------------------------ 会话创建（EP + 回退）

    private fun buildOptions(
        threads: Int,
        mode: OnnxExecutionBackend,
    ): OrtSession.SessionOptions {
        val options = OrtSession.SessionOptions()
        try {
            options.setIntraOpNumThreads(threads)
            options.setInterOpNumThreads(1)
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            when (mode) {
                OnnxExecutionBackend.CPU, OnnxExecutionBackend.AUTO -> Unit
                OnnxExecutionBackend.XNNPACK -> options.addXnnpack(emptyMap())
                OnnxExecutionBackend.NNAPI -> options.addNnapi()
                OnnxExecutionBackend.QNN -> options.addQnn(QNN_OPTIONS)
            }
        } catch (t: Throwable) {
            runCatching { options.close() }
            throw t
        }
        return options
    }

    /**
     * 按 [chosen] 创建会话并返回（会话, 实际后端标签）。
     *  - AUTO / XNNPACK：先加 XNNPACK EP，创建失败回退 CPU；
     *  - NNAPI：加 NNAPI EP，失败回退 CPU；
     *  - QNN：加 QNN EP（backend_type=htp），失败回退 CPU；
     *  - CPU：只用 CPU EP。
     */
    private fun openSession(
        env: OrtEnvironment,
        file: File,
        threads: Int,
        chosen: OnnxExecutionBackend,
    ): Pair<OrtSession, String> {
        val attempts = planOnnxAttempts(chosen, supportsQnnNpu)
        var lastError: Throwable? = null
        var externalDataError: Throwable? = null
        for (attempt in attempts) {
            val options = try {
                buildOptions(threads, attempt.mode)
            } catch (t: Throwable) {
                lastError = t
                if (isExternalDataError(t)) externalDataError = t
                continue
            }
            try {
                val sess = env.createSession(file.absolutePath, options)
                return sess to attempt.label
            } catch (t: Throwable) {
                lastError = t
                if (isExternalDataError(t)) externalDataError = t
            } finally {
                runCatching { options.close() }
            }
        }
        val root = lastError ?: error("ONNX Runtime 会话创建失败（未知错误）")
        if (externalDataError != null) {
            throw IllegalStateException(
                "ONNX 模型缺少外置权重文件（.onnx.data）：请将同名 .onnx.data 与 .onnx 一起导入（放在同一目录）；" +
                    "原始错误：${friendlyRaw(root)}",
                root,
            )
        }
        throw root
    }

    private fun isExternalDataError(t: Throwable): Boolean {
        val msg = generateSequence(t) { it.cause }.mapNotNull { it.message }.joinToString(" ")
        return msg.contains("external data", ignoreCase = true) ||
            msg.contains("external_data", ignoreCase = true) ||
            msg.contains(".onnx.data", ignoreCase = true)
    }

    private fun friendlyRaw(t: Throwable): String {
        val msg = (t.message ?: t.javaClass.simpleName).lineSequence().firstOrNull().orEmpty().trim()
        return if (msg.length > 240) msg.take(240) + "…" else msg
    }

    private fun validateQuantRange(dtype: OnnxIoDtype, quant: OnnxQuantParams?, role: String) {
        if (!dtype.isQuantized || quant == null) return
        val range = if (dtype == OnnxIoDtype.UINT8) 0..255 else -128..127
        require(quant.zeroPoint in range) {
            "ONNX ${role}量化参数 zeroPoint=${quant.zeroPoint} 超出 ${dtype.label} 合法范围 $range"
        }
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
        const val RUNTIME_VERSION = "1.29.0"
        // QNN EP 默认走 HTP（Hexagon NPU）；未显式设置 backend_path 时由 qnn-runtime AAR 自带 libQnnHtp.so 搜索加载
        private val QNN_OPTIONS = mapOf("backend_type" to "htp")
        private val LABEL_CANDIDATES = listOf("imagenet_classes.txt", "labels.txt", "classes.txt")
    }
}