package com.reserendipity.fern.ui

import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.reserendipity.fern.AppContainer
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.engine.detect.DetectionLoadInfo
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
                    _state.update { it.copy(selectedModelId = preferred, result = null, engineInfo = null) }
                    loadModel(preferred, force = true)
                    return@collect
                }
                val current = _state.value.selectedModelId
                val next = detectionModels.firstOrNull { it.id == current }?.id
                    ?: detectionModels.firstOrNull()?.id
                if (next != current) {
                    _state.update { it.copy(selectedModelId = next, result = null, engineInfo = null) }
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
        _state.update { it.copy(selectedModelId = id, engineError = null, engineInfo = null, result = null) }
        loadModel(id, force = true)
    }

    fun setThreshold(value: Float) {
        _state.update { it.copy(threshold = value.coerceIn(0.05f, 0.95f)) }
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
                val r = engine.load(file.absolutePath, threads)
                if (token != loadSeq || !visible) runCatching { engine.unload() }
                r
            }
            if (token != loadSeq || !visible) return@launch
            result.onSuccess { info ->
                _state.update { it.copy(engineLoading = false, engineInfo = info, engineError = null) }
            }.onFailure { t ->
                _state.update {
                    it.copy(
                        engineLoading = false,
                        engineInfo = null,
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
            _state.update { it.copy(running = true, error = null, result = null) }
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

    private fun friendlyMessage(t: Throwable): String {
        val raw = t.message ?: t.javaClass.simpleName
        return when {
            raw.contains("libtensorflowlite_jni", ignoreCase = true) ->
                "找不到 LiteRT 原生库（libtensorflowlite_jni.so）：$raw"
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

    companion object {
        const val DEFAULT_THRESHOLD = 0.35f
        private const val MAX_DECODE_SIDE = 1024
    }
}