package com.reserendipity.fern.ui

import android.content.Context

import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.provider.OpenableColumns
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.reserendipity.fern.AppContainer
import com.reserendipity.fern.core.data.GallerySaver
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.engine.detect.DetectionAnnotator
import com.reserendipity.fern.core.engine.detect.DetectionLoadInfo
import com.reserendipity.fern.core.engine.detect.DetectionPostprocess
import com.reserendipity.fern.core.engine.detect.DetectionResult
import com.reserendipity.fern.core.model.ModelCatalog
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelTask
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.File
import kotlin.math.max
import kotlin.math.roundToInt

data class DetectionUiState(
    val models: List<InstalledModel> = emptyList(),
    val selectedModelId: String? = null,
    val engineLoading: Boolean = false,
    val engineInfo: DetectionLoadInfo? = null,
    val engineError: String? = null,
    val inputBitmap: Bitmap? = null,
    val inputWidth: Int = 0,
    val inputHeight: Int = 0,
    val inputNote: String? = null,
    val threshold: Float = DetectionViewModel.DEFAULT_THRESHOLD,
    val running: Boolean = false,
    val result: DetectionResult? = null,
    val error: String? = null,
    /** 正在把标注图写入相册 */
    val saving: Boolean = false,
    /** 保存成功后的提示，例如「已保存到相册：Pictures/Fern/fern_detect_xxx.png」 */
    val savedMessage: String? = null,
    /** 正在读取 / 校验 / 写入自定义 labels.txt */
    val labelsBusy: Boolean = false,
    /** 当前模型目录下是否存在自定义 labels.txt（存在时显示「恢复默认标签」按钮） */
    val hasCustomLabels: Boolean = false,
    val labelsNote: String? = null,
    val labelsError: String? = null,
    /** 是否优先使用 LiteRT 2.5 GPU（OpenCL CompiledModel）；失败自动回退 CPU */
    val liteRtGpu: Boolean = false,
) {
    /** 按当前阈值过滤后的检测框（结果里保存的是模型返回的全部候选）。 */
    val visibleObjects get() = result?.objects?.filter { it.score >= threshold }.orEmpty()
}

/**
 * 目标检测页 ViewModel：只用 LiteRT（TFLite）检测引擎，
 * 列出已安装的 .tflite 模型（内置的 EfficientDet-Lite0 任务为「目标检测」，
 * 本地导入的 .tflite 登记为「图像分类」，同样允许在此尝试，结构不符时给出明确报错）。
 */
class DetectionViewModel(private val container: AppContainer) : ViewModel() {
    private val app = container.appContext
    private val engine = container.tfliteDetectionEngine
    private val store = container.modelStore

    private val _state = MutableStateFlow(DetectionUiState())
    val state: StateFlow<DetectionUiState> = _state.asStateFlow()
    private val prefs = app.getSharedPreferences("fern_litert_prefs", Context.MODE_PRIVATE)

    /** 设备是否探测到 OpenCL 厂商库（仅 UI 提示，实际加载失败由引擎回退 CPU） */
    val supportsOpenCl: Boolean get() = container.deviceCapability.supportsOpenCl

    init {
        _state.update { it.copy(liteRtGpu = prefs.getBoolean("gpu_enabled", false)) }
    }

    fun selectLiteRtGpu(enabled: Boolean) {
        val s = _state.value
        if (s.running || s.engineLoading || s.liteRtGpu == enabled) return
        prefs.edit().putBoolean("gpu_enabled", enabled).apply()
        _state.update { it.copy(liteRtGpu = enabled, engineInfo = null, engineError = null, result = null) }
        s.selectedModelId?.let { loadModel(it, force = true) }
    }

    @Volatile
    private var visible = false
    @Volatile
    private var loadSeq = 0
    @Volatile
    private var unloadAfterRun = false
    private var pendingPreferredId: String? = null
    private var observeJob: Job? = null
    private var loadJob: Job? = null
    private var detectJob: Job? = null

    fun onScreenVisible(preferredModelId: String? = null) {
        visible = true
        unloadAfterRun = false
        pendingPreferredId = preferredModelId
        if (observeJob?.isActive == true) return
        observeJob = viewModelScope.launch {
            store.installed.collect { list ->
                if (!visible) return@collect
                val detectionModels = list
                    .filter {
                        it.formatId == ModelFormat.TFLITE.id &&
                            (it.task == ModelTask.DETECT || it.task == ModelTask.CLASSIFY)
                    }
                    .sortedWith(compareByDescending<InstalledModel> { if (it.task == ModelTask.DETECT) 1 else 0 })
                _state.update { it.copy(models = detectionModels) }
                val preferred = pendingPreferredId?.takeIf { id -> detectionModels.any { it.id == id } }
                if (preferred != null) {
                    pendingPreferredId = null
                    _state.update {
                        it.copy(
                            selectedModelId = preferred,
                            result = null,
                            engineInfo = null,
                            savedMessage = null,
                            labelsNote = null,
                            labelsError = null,
                        )
                    }
                    loadModel(preferred, force = true)
                    return@collect
                }
                val current = _state.value.selectedModelId
                val next = detectionModels.firstOrNull { it.id == current }?.id
                    ?: detectionModels.firstOrNull()?.id
                if (next != current) {
                    _state.update {
                        it.copy(
                            selectedModelId = next,
                            result = null,
                            engineInfo = null,
                            savedMessage = null,
                            labelsNote = null,
                            labelsError = null,
                        )
                    }
                    if (next != null) loadModel(next, force = true) else unloadAsync()
                } else if (next != null && !isLoadedFor(next) && !_state.value.engineLoading) {
                    loadModel(next, force = false)
                }
            }
        }
    }

    fun onScreenHidden() {
        visible = false
        observeJob?.cancel()
        observeJob = null
        if (_state.value.running) {
            unloadAfterRun = true
        } else {
            loadJob?.cancel()
            loadSeq++
            _state.update { it.copy(engineLoading = false, engineInfo = null) }
            unloadAsync()
        }
    }

    fun selectModel(id: String) {
        if (_state.value.running) return
        if (id == _state.value.selectedModelId && isLoadedFor(id)) return
        _state.update {
            it.copy(
                selectedModelId = id,
                engineError = null,
                engineInfo = null,
                result = null,
                savedMessage = null,
                hasCustomLabels = false,
                labelsNote = null,
                labelsError = null,
            )
        }
        loadModel(id, force = true)
    }

    fun setThreshold(value: Float) {
        _state.update { it.copy(threshold = value.coerceIn(0.05f, 0.95f), savedMessage = null) }
    }

    private fun modelFile(model: InstalledModel?): File? {
        if (model == null) return null
        if (model.entryFile.endsWith(".tflite", ignoreCase = true)) return File(model.entryFile)
        val catalog = ModelCatalog.models.firstOrNull { it.id == model.id }
        val rel = catalog?.files?.firstOrNull { it.path.endsWith(".tflite", ignoreCase = true) }?.path
        return rel?.let { File(model.dir, it) }
    }

    private fun isLoadedFor(id: String): Boolean {
        val model = _state.value.models.firstOrNull { it.id == id } ?: return false
        val file = modelFile(model) ?: return false
        return engine.isLoaded && engine.loadedModelPath == file.absolutePath
    }

    private fun unloadAsync() {
        viewModelScope.launch(Dispatchers.IO) { runCatching { engine.unload() } }
    }

    private fun loadModel(id: String, force: Boolean) {
        val model = _state.value.models.firstOrNull { it.id == id } ?: return
        val file = modelFile(model)
        if (file == null || !file.exists() || file.length() == 0L) {
            _state.update {
                it.copy(engineLoading = false, engineInfo = null, engineError = "缺少 .tflite 模型文件，请重新下载该模型。")
            }
            return
        }
        if (!force && engine.isLoaded && engine.loadedModelPath == file.absolutePath) return
        loadJob?.cancel()
        val token = ++loadSeq
        loadJob = viewModelScope.launch {
            _state.update { it.copy(engineLoading = true, engineInfo = null, engineError = null) }
            val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
            val result = withContext(Dispatchers.IO) {
                if (force) runCatching { engine.unload() }
                val r = engine.load(file.absolutePath, threads, preferGpu = _state.value.liteRtGpu)
                if (token != loadSeq || !visible) runCatching { engine.unload() }
                r
            }
            if (token != loadSeq || !visible) return@launch
            result.onSuccess { info ->
                _state.update {
                    it.copy(
                        engineLoading = false,
                        engineInfo = info,
                        engineError = null,
                        hasCustomLabels = info.labelsFile == DetectionPostprocess.CUSTOM_LABELS_NAME,
                    )
                }
            }.onFailure { t ->
                _state.update {
                    it.copy(
                        engineLoading = false,
                        engineInfo = null,
                        hasCustomLabels = false,
                        engineError = "检测模型加载失败：${friendlyMessage(t)}",
                    )
                }
            }
        }
    }

    fun onImagePicked(uri: Uri?) {
        if (uri == null || _state.value.running) return
        _state.update { it.copy(error = null) }
        viewModelScope.launch {
            val result = withContext(Dispatchers.IO) { runCatching { decodeInput(uri) } }
            result.onSuccess { input ->
                _state.update {
                    it.copy(
                        inputBitmap = input.bitmap,
                        inputWidth = input.width,
                        inputHeight = input.height,
                        inputNote = input.note,
                        result = null,
                        savedMessage = null,
                        error = null,
                    )
                }
            }.onFailure { t ->
                _state.update { it.copy(error = "读取图片失败：${friendlyMessage(t)}") }
            }
        }
    }

    private fun decodeInput(uri: Uri): DecodedInput {
        val resolver = app.contentResolver
        val source = ImageDecoder.createSource(resolver, uri)
        var origW = 0
        var origH = 0
        var scaled = false
        val decoded = ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            decoder.isMutableRequired = false
            origW = info.size.width
            origH = info.size.height
            val longest = max(origW, origH)
            if (longest > MAX_DECODE_SIDE) {
                scaled = true
                val ratio = MAX_DECODE_SIDE.toFloat() / longest
                decoder.setTargetSize(
                    max(1, (origW * ratio).roundToInt()),
                    max(1, (origH * ratio).roundToInt()),
                )
            }
        }
        val w = decoded.width
        val h = decoded.height
        val note = if (scaled) {
            "原图 ${origW}×${origH}，已等比缩小到 ${w}×${h} 用于预览；推理时拉伸到模型输入尺寸并归一化到 [-1, 1]"
        } else {
            "原图 ${w}×${h}；推理时拉伸到模型输入尺寸并归一化到 [-1, 1]（量化模型按 scale / zeroPoint 换算）"
        }
        return DecodedInput(decoded, w, h, note)
    }

    fun detect() {
        val s = _state.value
        if (s.running) return
        val bitmap = s.inputBitmap
        if (bitmap == null) {
            _state.update { it.copy(error = "请先选择一张图片") }
            return
        }
        val model = s.models.firstOrNull { it.id == s.selectedModelId }
        val file = modelFile(model)
        if (model == null || file == null) {
            _state.update { it.copy(error = "请先下载并选择目标检测模型（EfficientDet-Lite0 · LiteRT）") }
            return
        }
        detectJob?.cancel()
        detectJob = viewModelScope.launch {
            _state.update { it.copy(running = true, error = null, result = null, savedMessage = null) }
            if (!engine.isLoaded || engine.loadedModelPath != file.absolutePath) {
                loadModel(model.id, force = false)
                loadJob?.join()
            }
            val loadedNow = engine.isLoaded && engine.loadedModelPath == file.absolutePath
            if (!loadedNow) {
                _state.update { it.copy(running = false, error = it.engineError ?: "检测模型尚未加载") }
                return@launch
            }
            val result = withContext(Dispatchers.IO) { runCatching { engine.detect(bitmap) } }
            result.onSuccess { out ->
                _state.update { it.copy(running = false, result = out, error = null) }
            }.onFailure { t ->
                _state.update { it.copy(running = false, error = "检测失败：${friendlyMessage(t)}") }
            }
            if (!visible || unloadAfterRun) {
                unloadAfterRun = false
                withContext(Dispatchers.IO) { runCatching { engine.unload() } }
            }
        }
    }

    /**
     * 把当前预览图上「高于阈值」的检测框与标签烧录进原图副本，并保存到系统相册
     * `Pictures/Fern/fern_detect_<毫秒时间戳>.png`（与超分页共用 [GallerySaver]）。
     */
    fun saveAnnotated() {
        val s = _state.value
        if (s.saving) return
        val res = s.result
        val source = s.inputBitmap
        if (res == null || source == null) {
            _state.update { it.copy(error = "还没有检测结果，请先开始检测再保存标注图") }
            return
        }
        val objects = s.visibleObjects
        if (objects.isEmpty()) {
            _state.update { it.copy(error = "当前阈值下没有检测到目标，无法保存标注图（可调低阈值后再试）") }
            return
        }
        _state.update { it.copy(saving = true, savedMessage = null, error = null) }
        viewModelScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val annotated = DetectionAnnotator.render(source, objects)
                    try {
                        GallerySaver.savePng(app, annotated, "fern_detect")
                    } finally {
                        if (annotated !== source) runCatching { annotated.recycle() }
                    }
                }
            }
            result.onSuccess { location ->
                _state.update {
                    it.copy(
                        saving = false,
                        savedMessage = "已保存到相册：$location（含 ${objects.size} 个检测框）",
                    )
                }
            }.onFailure { t ->
                _state.update { it.copy(saving = false, error = "保存标注图失败：${friendlyMessage(t)}") }
            }
        }
    }

    /**
     * 导入自定义 labels.txt（每行一个类别名，按行对应模型输出下标）：
     * 校验后规范化为 UTF-8 文本写入模型所在目录的 `labels.txt`（优先于内置 COCO 映射），并强制重新加载模型。
     */
    fun importLabels(uri: Uri?) {
        val s = _state.value
        if (uri == null || s.running || s.labelsBusy || s.engineLoading) return
        val model = s.models.firstOrNull { it.id == s.selectedModelId } ?: run {
            _state.update { it.copy(labelsError = "请先选择一个检测模型") }
            return
        }
        val modelFile = modelFile(model) ?: run {
            _state.update { it.copy(labelsError = "缺少 .tflite 模型文件，无法写入标签") }
            return
        }
        _state.update { it.copy(labelsBusy = true, labelsNote = null, labelsError = null, error = null) }
        viewModelScope.launch {
            val result = withContext(Dispatchers.IO) { runCatching { applyCustomLabels(uri, modelFile) } }
            result.onSuccess { applied ->
                _state.update {
                    it.copy(
                        labelsBusy = false,
                        labelsNote = "已导入自定义标签「${applied.sourceName}」（${applied.count} 类），已按新标签重新加载模型",
                        result = null,
                        savedMessage = null,
                    )
                }
                loadModel(model.id, force = true)
            }.onFailure { t ->
                _state.update {
                    it.copy(labelsBusy = false, labelsError = "导入标签失败：${friendlyMessage(t)}")
                }
            }
        }
    }

    /** 删除模型目录下的自定义 `labels.txt`，强制重新加载模型回到内置 COCO 90 类。 */
    fun resetLabels() {
        val s = _state.value
        if (s.running || s.labelsBusy || s.engineLoading) return
        val model = s.models.firstOrNull { it.id == s.selectedModelId } ?: return
        val modelFile = modelFile(model) ?: return
        _state.update { it.copy(labelsBusy = true, labelsNote = null, labelsError = null, error = null) }
        viewModelScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    val target = File(modelFile.parentFile, DetectionPostprocess.CUSTOM_LABELS_NAME)
                    val existed = target.exists()
                    if (existed && !target.delete()) error("无法删除 ${target.absolutePath}")
                    existed
                }
            }
            result.onSuccess { existed ->
                _state.update {
                    it.copy(
                        labelsBusy = false,
                        labelsNote = if (existed) "已删除自定义 labels.txt，恢复默认标签" else "当前没有自定义标签，仍使用默认标签",
                        result = null,
                        savedMessage = null,
                    )
                }
                loadModel(model.id, force = true)
            }.onFailure { t ->
                _state.update { it.copy(labelsBusy = false, labelsError = "恢复默认标签失败：${friendlyMessage(t)}") }
            }
        }
    }

    private fun applyCustomLabels(uri: Uri, modelFile: File): AppliedLabels {
        val resolver = app.contentResolver
        val input = resolver.openInputStream(uri) ?: error("无法读取所选文件")
        val bytes = input.use { ins ->
            val out = ByteArrayOutputStream()
            val chunk = ByteArray(8 * 1024)
            var total = 0
            while (true) {
                val n = ins.read(chunk)
                if (n < 0) break
                total += n
                if (total > MAX_LABELS_BYTES) error("文件过大（上限 ${MAX_LABELS_BYTES / 1024} KB，labels.txt 每行一个类别名）")
                out.write(chunk, 0, n)
            }
            out.toByteArray()
        }
        val labels = DetectionPostprocess.parseCustomLabels(String(bytes, Charsets.UTF_8))
        val dir = modelFile.parentFile ?: error("模型所在目录不存在")
        if (!dir.exists() && !dir.mkdirs()) error("无法创建模型目录 ${dir.absolutePath}")
        val target = File(dir, DetectionPostprocess.CUSTOM_LABELS_NAME)
        val tmp = File(dir, DetectionPostprocess.CUSTOM_LABELS_NAME + ".tmp")
        tmp.writeText(labels.joinToString("\n"), Charsets.UTF_8)
        if (target.exists() && !target.delete()) {
            tmp.delete()
            error("无法覆盖已有 labels.txt")
        }
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        return AppliedLabels(displayName(uri), labels.size)
    }

    private fun displayName(uri: Uri): String {
        val name = runCatching {
            app.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) {
                    val idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (idx >= 0) c.getString(idx) else null
                } else {
                    null
                }
            }
        }.getOrNull()
        return name?.takeIf { it.isNotBlank() } ?: DetectionPostprocess.CUSTOM_LABELS_NAME
    }

    private fun friendlyMessage(t: Throwable): String {
        val raw = t.message ?: t.javaClass.simpleName
        return when {
            raw.contains("libLiteRt", ignoreCase = true) || raw.contains("liblitert_jni", ignoreCase = true) ->
                "找不到 LiteRT 原生库（libLiteRt.so / liblitert_jni.so）：$raw"
            raw.contains("unresolved custom op", ignoreCase = true) ||
                raw.contains("TFLite_Detection_PostProcess", ignoreCase = true) ->
                "该 .tflite 使用了 LiteRT 运行时未注册的自定义算子（$raw），无法在端侧执行"
            raw.contains("libc++_shared", ignoreCase = true) ->
                "C++ 运行库（libc++_shared.so）加载失败：$raw"
            else -> raw
        }
    }

    override fun onCleared() {
        Thread { runCatching { engine.unload() } }.start()
        super.onCleared()
    }

    private data class DecodedInput(
        val bitmap: Bitmap,
        val width: Int,
        val height: Int,
        val note: String,
    )

    private data class AppliedLabels(
        val sourceName: String,
        val count: Int,
    )

    companion object {
        const val DEFAULT_THRESHOLD = 0.35f
        private const val MAX_DECODE_SIDE = 1024
        private const val MAX_LABELS_BYTES = 256 * 1024
    }
}