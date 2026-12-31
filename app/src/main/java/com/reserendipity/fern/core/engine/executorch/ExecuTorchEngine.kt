package com.reserendipity.fern.core.engine.executorch

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import com.reserendipity.fern.core.engine.classify.ClassifyLoadInfo
import com.reserendipity.fern.core.engine.classify.ClassifyPostprocess
import com.reserendipity.fern.core.engine.classify.ClassifyResult
import com.reserendipity.fern.core.engine.classify.ImageClassifyEngine
import com.reserendipity.fern.core.engine.modelLabelSearchDirs
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import java.io.File
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * ExecuTorch 1.5.1 图像分类引擎（org.pytorch:executorch-android-qnn，内置 XNNPACK CPU 后端与 QNN 后端）。
 *  - 普通 XNNPACK 导出的 .pte 走 CPU；
 *  - 经 ExecuTorch QNN 导出的 .pte（含 QnnBackend 委托）自动调用 Hexagon NPU（QNN HTP），未委托节点回退 XNNPACK。
 *
 * 当前支持的模型契约（以 EfficientNetV2-S XNNPACK 导出为例）：
 *  - 入口方法：`forward`（Module.getMethods() 必须包含）
 *  - 输入张量：float32，shape [1, 3, 384, 384]（NCHW，RGB，ImageNet mean/std 归一化）
 *  - 输出张量：float32，1000 个元素（ImageNet-1k logits）
 *  - 预处理按 torchvision EfficientNet_V2_S_Weights 推理变换：短边缩放到 384（双线性）→ 中心裁剪 384×384 → 归一化
 *  - 后处理：softmax + Top-5；同目录 imagenet_classes.txt / labels.txt / classes.txt 作为类别名
 *
 * 注：ExecuTorch 的 Java API 不暴露张量形状元数据，因此输入尺寸与类别数按上述契约固定校验。
 */
/** 非 Qualcomm / 非 arm64 设备加载 QNN 导出 .pte 时的前置提示；返回 null 表示允许继续尝试。 */
internal fun execuTorchQnnUnavailableMessage(qnn: Boolean, qnnSupported: Boolean, socLabel: String): String? {
    if (!qnn || qnnSupported) return null
    val device = socLabel.ifBlank { "未知 SoC" }
    return "该 .pte 为 QNN 导出（QnnBackend），仅支持 Qualcomm Snapdragon arm64 设备；当前设备：$device。" +
        "请改用 XNNPACK 导出的 .pte，或在 Qualcomm 设备上运行。"
}

/** QNN 导出 .pte 在 Qualcomm 设备上加载失败时的补充提示（context binary 与导出 SoC / HTP 架构绑定）。 */
internal fun execuTorchQnnLoadFailureMessage(qnn: Boolean, socLabel: String, raw: String): String {
    if (!qnn) return raw
    val device = socLabel.ifBlank { "未知 SoC" }
    return "QNN .pte 加载失败（当前设备：$device）：$raw。" +
        "QNN context binary 与导出时的 SoC / HTP 架构绑定，请确认设备为兼容的 Qualcomm Snapdragon 平台并使用匹配的 QNN SDK 重新导出；也可改用 XNNPACK 版 .pte。"
}

class ExecuTorchEngine(
    private val supportsQnnNpu: Boolean = true,
    private val socLabel: String = "",
) : ImageClassifyEngine {

    private val lock = Any()

    @Volatile
    override var isLoaded: Boolean = false
        private set

    @Volatile
    override var loadedModelPath: String? = null
        private set

    override val engineName: String = "ExecuTorch 1.5.1（QNN / XNNPACK）"

    private var module: Module? = null
    private var methodName: String = DEFAULT_METHOD
    private var labels: List<String> = emptyList()
    private var labelsFile: String? = null
    private var inputBuffer: FloatArray? = null
    private var runtimeLabel: String = CPU_RUNTIME_LABEL

    override fun load(modelPath: String, threads: Int, preferGpu: Boolean): Result<ClassifyLoadInfo> = runCatching {
        synchronized(lock) {
            unloadLocked()
            val file = File(modelPath)
            if (!file.exists() || file.length() == 0L) {
                error("模型文件不存在或为空：$modelPath")
            }
            val qnn = hasQnnDelegate(file)
            // 非 Qualcomm 设备不进入 QNN 原生加载，避免触发不明确的底层错误；XNNPACK 版 .pte 不受影响
            execuTorchQnnUnavailableMessage(qnn, supportsQnnNpu, socLabel)?.let { error(it) }
            val startNs = System.nanoTime()
            val mod = try {
                Module.load(file.absolutePath, Module.LOAD_MODE_FILE)
            } catch (t: Throwable) {
                val raw = t.message?.lineSequence()?.firstOrNull()?.trim().orEmpty().ifBlank { t.javaClass.simpleName }
                throw IllegalStateException(execuTorchQnnLoadFailureMessage(qnn, socLabel, raw), t)
            }
            try {
                val methods = runCatching { mod.getMethods() }.getOrNull()?.toList().orEmpty()
                require(methods.contains(DEFAULT_METHOD)) {
                    "仅支持带 $DEFAULT_METHOD 方法的 EfficientNetV2-S 图像分类 .pte（当前可用方法：${methods.joinToString().ifEmpty { "无" }}）"
                }
                val labelInfo = loadLabels(file.parentFile, CLASS_COUNT)
                val elapsedMs = max(0L, (System.nanoTime() - startNs) / 1_000_000)

                module = mod
                methodName = DEFAULT_METHOD
                labels = labelInfo.second
                labelsFile = labelInfo.first
                inputBuffer = FloatArray(3 * INPUT_SIZE * INPUT_SIZE)
                runtimeLabel = if (qnn) QNN_RUNTIME_LABEL else CPU_RUNTIME_LABEL
                loadedModelPath = file.absolutePath
                isLoaded = true

                ClassifyLoadInfo(
                    modelPath = file.absolutePath,
                    inputShape = "1×3×${INPUT_SIZE}×${INPUT_SIZE}",
                    outputShape = "1×$CLASS_COUNT",
                    inputWidth = INPUT_SIZE,
                    inputHeight = INPUT_SIZE,
                    outputCount = CLASS_COUNT,
                    threads = 0,
                    loadMs = elapsedMs,
                    labelsFile = labelInfo.first,
                    labelsCount = labelInfo.second.size.coerceAtMost(CLASS_COUNT),
                    runtime = runtimeLabel,
                    inputLayout = "NCHW",
                )
            } catch (t: Throwable) {
                runCatching { mod.close() }
                throw t
            }
        }
    }

    override fun classify(bitmap: Bitmap): ClassifyResult = synchronized(lock) {
        val mod = module ?: error("ExecuTorch 模型尚未加载")
        val input = inputBuffer ?: error("ExecuTorch 输入缓冲区尚未初始化")

        val preStart = System.nanoTime()
        fillNchwImageNet(bitmap, input)
        val preprocessMs = max(0L, (System.nanoTime() - preStart) / 1_000_000)

        val inferStart = System.nanoTime()
        val outputs = mod.execute(
            methodName,
            EValue.from(Tensor.fromBlob(input, longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong()))),
        )
        val inferenceMs = max(0L, (System.nanoTime() - inferStart) / 1_000_000)

        val outTensor = outputs.firstOrNull()?.takeIf { it.isTensor }?.toTensor()
            ?: error("ExecuTorch 模型没有返回张量输出")
        val outShape = outTensor.shape()
        val count = outShape.fold(1L) { acc, v -> acc * v }
        require(count == CLASS_COUNT.toLong()) {
            "仅支持输出 $CLASS_COUNT 类的 EfficientNetV2-S 分类模型（当前输出 ${outShape.contentToString()}）"
        }
        val logits = outTensor.dataAsFloatArray
        require(logits.size == CLASS_COUNT) {
            "ExecuTorch 输出元素数与类别数不一致（${logits.size} vs $CLASS_COUNT）"
        }
        val predictions = ClassifyPostprocess.topK(logits, labels, TOP_K)

        ClassifyResult(
            predictions = predictions,
            preprocessMs = preprocessMs,
            inferenceMs = inferenceMs,
            inputWidth = INPUT_SIZE,
            inputHeight = INPUT_SIZE,
            outputCount = CLASS_COUNT,
            labelsSource = labelsFile,
            threads = 0,
            runtime = runtimeLabel,
            inputLayout = "NCHW",
        )
    }

    override fun unload() {
        synchronized(lock) { unloadLocked() }
    }

    private fun unloadLocked() {
        runCatching { module?.close() }
        module = null
        methodName = DEFAULT_METHOD
        inputBuffer = null
        labels = emptyList()
        labelsFile = null
        loadedModelPath = null
        runtimeLabel = CPU_RUNTIME_LABEL
        isLoaded = false
    }

    /** .pte 头部委托列表中出现 QnnBackend 即视为 QNN 导出（后端名位于 flatbuffer 前 64 KB）。 */
    private fun hasQnnDelegate(file: File): Boolean {
        val head = ByteArray(64 * 1024)
        val n = runCatching { file.inputStream().use { it.read(head) } }.getOrDefault(-1)
        if (n <= 0) return false
        return String(head, 0, n, Charsets.ISO_8859_1).contains("QnnBackend")
    }

    /**
     * torchvision EfficientNetV2-S 推理预处理：
     * 1) 双线性把短边缩放到 384（等比放大/缩小，长边同步缩放）；
     * 2) 中心裁剪 384×384；
     * 3) 按 RGB 通道写入 NCHW float32 平面，并做 ImageNet mean/std 归一化。
     */
    private fun fillNchwImageNet(bitmap: Bitmap, out: FloatArray) {
        val srcW = bitmap.width
        val srcH = bitmap.height
        require(srcW > 0 && srcH > 0) { "输入图片尺寸无效：$srcW×$srcH" }
        val shorter = min(srcW, srcH)
        val scaledW = max(INPUT_SIZE, (srcW * INPUT_SIZE.toFloat() / shorter).roundToInt())
        val scaledH = max(INPUT_SIZE, (srcH * INPUT_SIZE.toFloat() / shorter).roundToInt())

        val scaled = Bitmap.createScaledBitmap(bitmap, scaledW, scaledH, true)
        val target = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        try {
            val left = (scaledW - INPUT_SIZE) / 2
            val top = (scaledH - INPUT_SIZE) / 2
            val canvas = Canvas(target)
            val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG or Paint.DITHER_FLAG)
            canvas.drawBitmap(
                scaled,
                Rect(left, top, left + INPUT_SIZE, top + INPUT_SIZE),
                Rect(0, 0, INPUT_SIZE, INPUT_SIZE),
                paint,
            )
            target.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        } finally {
            if (scaled !== bitmap) runCatching { scaled.recycle() }
            runCatching { target.recycle() }
        }

        val plane = INPUT_SIZE * INPUT_SIZE
        var rOffset = 0
        var gOffset = plane
        var bOffset = plane * 2
        for (p in pixels) {
            out[rOffset++] = (((p shr 16) and 0xFF) / 255f - MEAN_R) / STD_R
            out[gOffset++] = (((p shr 8) and 0xFF) / 255f - MEAN_G) / STD_G
            out[bOffset++] = ((p and 0xFF) / 255f - MEAN_B) / STD_B
        }
    }

    private fun loadLabels(dir: File?, expected: Int): Pair<String?, List<String>> {
        if (dir == null) return null to emptyList()
        // 内置模型的 .pte 位于子目录（如 xnnpack/），标签文件放在模型根目录；
        // 本地导入模型不查共享 imports/（见 [modelLabelSearchDirs]）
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

    companion object {
        const val TOP_K = 5
        const val INPUT_SIZE = 384
        const val CLASS_COUNT = 1000
        private const val DEFAULT_METHOD = "forward"
        private const val CPU_RUNTIME_LABEL = "ExecuTorch 1.5.1 · XNNPACK（CPU）"
        private const val QNN_RUNTIME_LABEL = "ExecuTorch 1.5.1 · QNN（Hexagon NPU）"

        // torchvision EfficientNet_V2_S_Weights.IMAGENET1K_V1 的归一化参数
        private const val MEAN_R = 0.485f
        private const val MEAN_G = 0.456f
        private const val MEAN_B = 0.406f
        private const val STD_R = 0.229f
        private const val STD_G = 0.224f
        private const val STD_B = 0.225f

        private val LABEL_CANDIDATES = listOf("imagenet_classes.txt", "labels.txt", "classes.txt")
    }
}
