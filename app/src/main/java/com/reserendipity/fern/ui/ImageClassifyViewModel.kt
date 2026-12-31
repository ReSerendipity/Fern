package com.reserendipity.fern.ui

import android.annotation.SuppressLint
import android.content.Context
import android.content.SharedPreferences
import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.reserendipity.fern.AppContainer
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.engine.classify.ClassifyLoadInfo
import com.reserendipity.fern.core.engine.classify.ClassifyResult
import com.reserendipity.fern.core.engine.classify.ImageClassifyEngine
import com.reserendipity.fern.core.engine.onnx.OnnxExecutionBackend
import com.reserendipity.fern.core.engine.onnx.parseStoredOnnxBackend
import com.reserendipity.fern.core.model.ModelCatalog
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelTask
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

data class ClassifyUiState(
    val models: List<InstalledModel> = emptyList(),
    val selectedModelId: String? = null,
    val engineLoading: Boolean = false,
    val engineInfo: ClassifyLoadInfo? = null,
    val engineError: String? = null,
    val inputBitmap: Bitmap? = null,
    val inputWidth: Int = 0,
    val inputHeight: Int = 0,
    val inputNote: String? = null,
    val running: Boolean = false,
    val result: ClassifyResult? = null,
    val error: String? = null,
    /** ONNX 分类模型的执行后端（CPU / QNN NPU），仅对 .onnx 模型生效；默认 CPU（QNN 版 AAR 未内置 XNNPACK / NNAPI EP） */
    val onnxBackend: OnnxExecutionBackend = OnnxExecutionBackend.CPU,
    /** LiteRT 分类模型是否优先使用 GPU（OpenCL CompiledModel），仅对 .tflite 模型生效 */
    val liteRtGpu: Boolean = false,
)

/**
 * 图像分类页 ViewModel：统一管理 LiteRT（TFLite，float32 / int8 / uint8，NHWC / NCHW 自适应，中心裁剪面积重采样）、ExecuTorch（NCHW 384）
 * 与 ONNX Runtime（NCHW/NHWC 自适应）三种已安装分类模型，按模型格式分发到对应引擎；
 * 同一时刻只保留一个引擎加载。
 */
class ImageClassifyViewModel(private val container: AppContainer) : ViewModel() {
    @SuppressLint("StaticFieldLeak") // container.appContext 是 Application Context，不随 ViewModel 泄漏
    private val app = container.appContext
    private val engines = container.classifyEngines
    private val store = container.modelStore

    private val _state = MutableStateFlow(ClassifyUiState())
    val state: StateFlow<ClassifyUiState> = _state.asStateFlow()

    // SharedPreferences 首次读写在 IO 线程完成，避免主线程磁盘访问（F-22）
    private val prefsReady = CompletableDeferred<Unit>()

    @Volatile
    private var prefs: SharedPreferences? = null

    /** 设备是否具备 QNN NPU 平台前提（非 Qualcomm 设备 QNN 选项直接回退 CPU） */
    val supportsQnnNpu: Boolean get() = container.deviceCapability.supportsQnnNpu

    /** 设备是否探测到 OpenCL 厂商库（仅 UI 提示，实际加载失败由引擎回退 CPU） */
    val supportsOpenCl: Boolean get() = container.deviceCapability.supportsOpenCl

    private data class SavedClassifyPrefs(
        val liteRtGpu: Boolean,
        val onnxBackend: OnnxExecutionBackend,
    )

    init {
        viewModelScope.launch {
            val saved = withContext(Dispatchers.IO) {
                val sp = app.getSharedPreferences(LiteRtPrefs.FILE, Context.MODE_PRIVATE)
                prefs = sp
                val storedBackend = sp.getString(KEY_ONNX_BACKEND, null)
                val savedBackend = parseStoredOnnxBackend(storedBackend)
                // 旧版本可能保存过已移除的 AUTO / XNNPACK / NNAPI，读取时迁移写回 CPU，避免每次启动重复回退
                if (storedBackend != null && storedBackend != savedBackend.name) {
                    sp.edit().putString(KEY_ONNX_BACKEND, savedBackend.name).apply()
                }
                SavedClassifyPrefs(
                    liteRtGpu = sp.getBoolean(LiteRtPrefs.KEY_GPU, false),
                    onnxBackend = savedBackend,
                )
            }
            container.onnxClassifyEngine.backend = saved.onnxBackend
            _state.update {
                it.copy(
                    liteRtGpu = saved.liteRtGpu,
                    onnxBackend = saved.onnxBackend,
                )
            }
            prefsReady.complete(Unit)
        }
    }

    /** 三个 LiteRT 页面共用同一 GPU 设置：进入页面时同步其他页面的切换结果。 */
    private suspend fun syncGpuPref() {
        val gpu = withContext(Dispatchers.IO) {
            prefs?.getBoolean(LiteRtPrefs.KEY_GPU, false) ?: false
        }
        if (_state.value.liteRtGpu != gpu) _state.update { it.copy(liteRtGpu = gpu) }
    }

    private fun persistGpuPref(enabled: Boolean) {
        viewModelScope.launch {
            prefsReady.await()
            withContext(Dispatchers.IO) {
                prefs?.edit()?.putBoolean(LiteRtPrefs.KEY_GPU, enabled)?.apply()
            }
        }
    }

    fun selectLiteRtGpu(enabled: Boolean) {
        if (_state.value.running || _state.value.engineLoading) return
        if (_state.value.liteRtGpu == enabled) return
        persistGpuPref(enabled)
        _state.update { it.copy(liteRtGpu = enabled, engineInfo = null, engineError = null, result = null) }
        val model = _state.value.models.firstOrNull { it.id == _state.value.selectedModelId }
        if (model?.formatId == ModelFormat.TFLITE.id) loadModel(model.id, force = true)
    }

    @Volatile
    private var visible = false

    @Volatile
    private var loadSeq = 0

    @Volatile
    private var unloadAfterRun = false

    /** 从某个已安装模型的「分类」/「开始分类」按钮进入时，进入页面后优先选中的模型 id（只消费一次） */
    private var pendingPreferredId: String? = null
    private var observeJob: Job? = null
    private var loadJob: Job? = null
    private var classifyJob: Job? = null

    fun onScreenVisible(preferredModelId: String? = null) {
        visible = true
        unloadAfterRun = false
        pendingPreferredId = preferredModelId
        if (observeJob?.isActive == true) return
        observeJob = viewModelScope.launch {
            prefsReady.await()
            syncGpuPref()
            store.installed.collect { list ->
                if (!visible) return@collect
                val classifyModels = list.filter {
                    it.task == ModelTask.CLASSIFY &&
                        (
                            it.formatId == ModelFormat.TFLITE.id ||
                                it.formatId == ModelFormat.EXECUTORCH.id ||
                                it.formatId == ModelFormat.ONNX.id
                            )
                }
                _state.update { it.copy(models = classifyModels) }
                val preferred = pendingPreferredId?.takeIf { id -> classifyModels.any { it.id == id } }
                if (preferred != null) {
                    pendingPreferredId = null
                    _state.update { it.copy(selectedModelId = preferred, result = null, engineInfo = null) }
                    loadModel(preferred, force = true)
                    return@collect
                }
                val current = _state.value.selectedModelId
                val next = classifyModels.firstOrNull { it.id == current }?.id
                    ?: classifyModels.firstOrNull()?.id
                if (next != current) {
                    _state.update { it.copy(selectedModelId = next, result = null, engineInfo = null) }
                    if (next != null) loadModel(next, force = true) else unloadAllAsync()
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
            val oldInput = _state.value.inputBitmap
            _state.update { it.copy(engineLoading = false, engineInfo = null, inputBitmap = null) }
            recycleAfterFrame(oldInput)
            unloadAllAsync()
        }
    }

    fun selectOnnxBackend(backend: OnnxExecutionBackend) {
        if (_state.value.running) return
        if (backend == _state.value.onnxBackend) return
        viewModelScope.launch {
            prefsReady.await()
            withContext(Dispatchers.IO) {
                prefs?.edit()?.putString(KEY_ONNX_BACKEND, backend.name)?.apply()
            }
        }
        _state.update { it.copy(onnxBackend = backend, engineError = null, engineInfo = null, result = null) }
        val model = _state.value.models.firstOrNull { it.id == _state.value.selectedModelId }
        container.onnxClassifyEngine.backend = backend
        if (model?.formatId == ModelFormat.ONNX.id) {
            loadModel(model.id, force = true)
        }
    }

    fun selectModel(id: String) {
        if (_state.value.running) return
        val model = _state.value.models.firstOrNull { it.id == id } ?: return
        if (id == _state.value.selectedModelId && isLoadedFor(id)) return
        _state.update { it.copy(selectedModelId = id, engineError = null, engineInfo = null, result = null) }
        loadModel(model.id, force = true)
    }

    private fun engineFor(model: InstalledModel?): ImageClassifyEngine? = when (model?.formatId) {
        ModelFormat.TFLITE.id -> container.tfliteEngine
        ModelFormat.EXECUTORCH.id -> container.executorchEngine
        ModelFormat.ONNX.id -> container.onnxClassifyEngine
        else -> null
    }

    private fun engineDisplayName(model: InstalledModel): String = when (model.formatId) {
        ModelFormat.TFLITE.id -> "LiteRT"
        ModelFormat.EXECUTORCH.id -> "ExecuTorch"
        ModelFormat.ONNX.id -> "ONNX Runtime"
        else -> model.formatId
    }

    private fun modelFile(model: InstalledModel?): File? {
        if (model == null) return null
        val ext = when (model.formatId) {
            ModelFormat.TFLITE.id -> ".tflite"
            ModelFormat.EXECUTORCH.id -> ".pte"
            ModelFormat.ONNX.id -> ".onnx"
            else -> return null
        }
        if (model.entryFile.endsWith(ext, ignoreCase = true)) return File(model.entryFile)
        val catalog = ModelCatalog.models.firstOrNull { it.id == model.id }
        val rel = catalog?.files?.firstOrNull { it.path.endsWith(ext, ignoreCase = true) }?.path
        return rel?.let { File(model.dir, it) }
    }

    private fun isLoadedFor(id: String): Boolean {
        val model = _state.value.models.firstOrNull { it.id == id } ?: return false
        val engine = engineFor(model) ?: return false
        val file = modelFile(model) ?: return false
        return engine.isLoaded && engine.loadedModelPath == file.absolutePath
    }

    private fun unloadAllAsync() {
        viewModelScope.launch(Dispatchers.IO) {
            engines.forEach { runCatching { it.unload() } }
        }
    }

    private fun loadModel(id: String, force: Boolean) {
        val model = _state.value.models.firstOrNull { it.id == id } ?: return
        val engine = engineFor(model)
        if (engine == null) {
            _state.update {
                it.copy(engineLoading = false, engineInfo = null, engineError = "不支持的图像分类模型格式：${model.formatId}")
            }
            return
        }
        loadJob?.cancel()
        val token = ++loadSeq
        loadJob = viewModelScope.launch {
            // 文件存在性与大小检查涉及磁盘 stat，放到 IO 线程（F-22）
            val file = withContext(Dispatchers.IO) {
                modelFile(model)?.takeIf { it.exists() && it.length() > 0L }
            }
            if (token != loadSeq || !visible) return@launch
            if (file == null) {
                val ext = when (model.formatId) {
                    ModelFormat.EXECUTORCH.id -> ".pte"
                    ModelFormat.ONNX.id -> ".onnx"
                    else -> ".tflite"
                }
                _state.update {
                    it.copy(
                        engineLoading = false,
                        engineInfo = null,
                        engineError = "缺少 $ext 模型文件，请重新下载该模型。",
                    )
                }
                return@launch
            }
            if (!force && engine.isLoaded && engine.loadedModelPath == file.absolutePath) return@launch
            _state.update { it.copy(engineLoading = true, engineInfo = null, engineError = null) }
            val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
            val result = withContext(Dispatchers.IO) {
                engines.filter { it !== engine }.forEach { runCatching { it.unload() } }
                if (force) runCatching { engine.unload() }
                if (model.formatId == ModelFormat.ONNX.id) {
                    container.onnxClassifyEngine.backend = _state.value.onnxBackend
                }
                val r = engine.load(file.absolutePath, threads, preferGpu = _state.value.liteRtGpu)
                // 加载期间用户切换了模型或离开了页面：不要留下过期模型占内存
                if (token != loadSeq || !visible) {
                    runCatching { engine.unload() }
                }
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
                        engineError = "${engineDisplayName(model)} 模型加载失败：${engineErrorMessage(t)}",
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
                val old = _state.value.inputBitmap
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
                if (old !== input.bitmap) recycleAfterFrame(old)
            }.onFailure { t ->
                _state.update { it.copy(error = "读取图片失败：${engineErrorMessage(t)}") }
            }
        }
    }

    private fun decodeInput(uri: Uri): DecodedInput {
        val decoded = decodeImage(uri, app.contentResolver, MAX_DECODE_SIDE)
        val note = if (decoded.scaled) {
            "原图 ${decoded.originalWidth}×${decoded.originalHeight}，已等比缩小到 ${decoded.width}×${decoded.height} 用于预览；推理时按所选模型预处理（中心裁剪或拉伸）并按模型 I/O 约定量化或归一化"
        } else {
            "原图 ${decoded.width}×${decoded.height}；推理时按所选模型预处理（中心裁剪或拉伸）并按模型 I/O 约定量化或归一化（如 ImageNet mean/std 或图内量化）"
        }
        return DecodedInput(decoded.bitmap, decoded.width, decoded.height, note)
    }

    fun classify() {
        val s = _state.value
        if (s.running) return
        val bitmap = s.inputBitmap
        if (bitmap == null) {
            _state.update { it.copy(error = "请先选择一张图片") }
            return
        }
        val model = s.models.firstOrNull { it.id == s.selectedModelId }
        val engine = engineFor(model)
        if (model == null || engine == null) {
            _state.update { it.copy(error = "请先下载并选择图像分类模型（TFLite / LiteRT、ExecuTorch 或 ONNX）") }
            return
        }
        val file = modelFile(model)
        classifyJob?.cancel()
        classifyJob = viewModelScope.launch {
            _state.update { it.copy(running = true, error = null, result = null) }
            if (!engine.isLoaded || engine.loadedModelPath != file?.absolutePath) {
                loadModel(model.id, force = false)
                loadJob?.join()
            }
            val loadedNow = engine.isLoaded && engine.loadedModelPath == file?.absolutePath
            if (!loadedNow) {
                _state.update {
                    it.copy(running = false, error = it.engineError ?: "${engineDisplayName(model)} 模型尚未加载")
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
                    it.copy(running = false, error = "分类失败：${engineErrorMessage(t)}")
                }
            }
            if (!visible || unloadAfterRun) {
                unloadAfterRun = false
                val oldInput = _state.value.inputBitmap
                _state.update { it.copy(inputBitmap = null) }
                recycleAfterFrame(oldInput)
                withContext(Dispatchers.IO) { engines.forEach { runCatching { it.unload() } } }
            }
        }
    }

    override fun onCleared() {
        Thread { engines.forEach { runCatching { it.unload() } } }.start()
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
        private const val KEY_ONNX_BACKEND = "onnx_backend"
    }
}
