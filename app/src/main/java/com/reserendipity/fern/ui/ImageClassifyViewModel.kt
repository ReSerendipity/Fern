package com.reserendipity.fern.ui

import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.reserendipity.fern.AppContainer
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.engine.tflite.ClassifyResult
import com.reserendipity.fern.core.engine.tflite.TfliteLoadInfo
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

data class ClassifyUiState(
    val models: List<InstalledModel> = emptyList(),
    val selectedModelId: String? = null,
    val engineLoading: Boolean = false,
    val engineInfo: TfliteLoadInfo? = null,
    val engineError: String? = null,
    val inputBitmap: Bitmap? = null,
    val inputWidth: Int = 0,
    val inputHeight: Int = 0,
    val inputNote: String? = null,
    val running: Boolean = false,
    val result: ClassifyResult? = null,
    val error: String? = null,
)

class ImageClassifyViewModel(private val container: AppContainer) : ViewModel() {
    private val app = container.appContext
    private val engine = container.tfliteEngine
    private val store = container.modelStore

    private val _state = MutableStateFlow(ClassifyUiState())
    val state: StateFlow<ClassifyUiState> = _state.asStateFlow()

    private var visible = false
    private var observeJob: Job? = null
    private var loadJob: Job? = null
    private var classifyJob: Job? = null
    @Volatile
    private var unloadAfterRun = false

    fun onScreenVisible() {
        visible = true
        unloadAfterRun = false
        if (observeJob?.isActive == true) return
        observeJob = viewModelScope.launch {
            store.installed.collect { list ->
                if (!visible) return@collect
                val classifyModels = list.filter {
                    it.task == ModelTask.CLASSIFY && it.formatId == ModelFormat.TFLITE.id
                }
                _state.update { it.copy(models = classifyModels) }
                val current = _state.value.selectedModelId
                val next = classifyModels.firstOrNull { it.id == current }?.id
                    ?: classifyModels.firstOrNull()?.id
                if (next != current) {
                    _state.update { it.copy(selectedModelId = next, result = null) }
                    if (next != null) loadModel(next, force = true)
                } else if (next != null && !engine.isLoaded && !_state.value.engineLoading) {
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
            viewModelScope.launch(Dispatchers.IO) { engine.unload() }
        }
    }

    fun selectModel(id: String) {
        if (_state.value.running) return
        if (id == _state.value.selectedModelId && engine.isLoaded) return
        _state.update { it.copy(selectedModelId = id, engineError = null, result = null) }
        loadModel(id, force = true)
    }

    private fun loadModel(id: String, force: Boolean) {
        val model = _state.value.models.firstOrNull { it.id == id } ?: return
        val tfliteFile = resolveTfliteFile(model)
        if (tfliteFile == null || !tfliteFile.exists() || tfliteFile.length() == 0L) {
            _state.update {
                it.copy(
                    engineLoading = false,
                    engineInfo = null,
                    engineError = "缺少 .tflite 模型文件，请重新下载该模型。",
                )
            }
            return
        }
        if (!force && engine.isLoaded && engine.loadedModelPath == tfliteFile.absolutePath) return
        loadJob?.cancel()
        loadJob = viewModelScope.launch {
            _state.update { it.copy(engineLoading = true, engineError = null) }
            val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
            val result = withContext(Dispatchers.IO) {
                if (force) engine.unload()
                engine.load(tfliteFile.absolutePath, threads)
            }
            result.onSuccess { info ->
                _state.update { it.copy(engineLoading = false, engineInfo = info, engineError = null) }
            }.onFailure { t ->
                _state.update {
                    it.copy(
                        engineLoading = false,
                        engineInfo = null,
                        engineError = "LiteRT 模型加载失败：${friendlyMessage(t)}",
                    )
                }
            }
        }
    }

    private fun resolveTfliteFile(model: InstalledModel): File? {
        if (model.entryFile.endsWith(".tflite", ignoreCase = true)) return File(model.entryFile)
        val catalog = ModelCatalog.models.firstOrNull { it.id == model.id }
        val name = catalog?.files?.firstOrNull { it.path.endsWith(".tflite", ignoreCase = true) }?.path
        return name?.let { File(model.dir, it) }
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
                // 仅用于预览与 224 输入，过大的原图先等比降采样以控制内存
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
            "原图 ${origW}×${origH}，已等比缩小到 ${w}×${h} 用于预览；推理时拉伸缩放到模型输入尺寸并做 ImageNet 归一化"
        } else {
            "原图 ${w}×${h}；推理时拉伸缩放到模型输入尺寸并做 ImageNet 归一化（mean/std）"
        }
        return DecodedInput(decoded, w, h, note)
    }

    fun classify() {
        val s = _state.value
        if (s.running) return
        val bitmap = s.inputBitmap
        if (bitmap == null) {
            _state.update { it.copy(error = "请先选择一张图片") }
            return
        }
        if (s.models.none { it.id == s.selectedModelId }) {
            _state.update { it.copy(error = "请先下载并选择 TFLite 图像分类模型") }
            return
        }
        classifyJob?.cancel()
        classifyJob = viewModelScope.launch {
            _state.update { it.copy(running = true, error = null, result = null) }
            if (!engine.isLoaded) {
                val id = _state.value.selectedModelId
                if (id != null) {
                    loadModel(id, force = false)
                    loadJob?.join()
                }
            }
            if (!engine.isLoaded) {
                _state.update {
                    it.copy(running = false, error = it.engineError ?: "LiteRT 模型尚未加载")
                }
                return@launch
            }
            val result = withContext(Dispatchers.IO) {
                runCatching { engine.classify(bitmap) }
            }
            result.onSuccess { out ->
                _state.update { it.copy(running = false, result = out, error = null) }
            }.onFailure { t ->
                _state.update {
                    it.copy(running = false, error = "分类失败：${friendlyMessage(t)}")
                }
            }
            if (!visible || unloadAfterRun) {
                unloadAfterRun = false
                withContext(Dispatchers.IO) { engine.unload() }
            }
        }
    }

    private fun friendlyMessage(t: Throwable): String {
        val raw = t.message ?: t.javaClass.simpleName
        return when {
            raw.contains("libtensorflowlite_jni", ignoreCase = true) ->
                "找不到 LiteRT 原生库（libtensorflowlite_jni.so）：$raw"
            else -> raw
        }
    }

    override fun onCleared() {
        Thread { engine.unload() }.start()
        super.onCleared()
    }

    private data class DecodedInput(
        val bitmap: Bitmap,
        val width: Int,
        val height: Int,
        val note: String,
    )

    companion object {
        private const val MAX_DECODE_SIDE = 1024
    }
}