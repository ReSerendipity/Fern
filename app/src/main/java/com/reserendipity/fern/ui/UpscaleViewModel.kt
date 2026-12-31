package com.reserendipity.fern.ui

import android.annotation.SuppressLint
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.reserendipity.fern.AppContainer
import com.reserendipity.fern.core.data.GallerySaver
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.engine.ncnn.NcnnEngine
import com.reserendipity.fern.core.engine.ncnn.NcnnLoadInfo
import com.reserendipity.fern.core.engine.ncnn.UpscaleOut
import com.reserendipity.fern.core.engine.ncnn.UpscaleStats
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
import java.io.FileOutputStream

data class UpscaleUiState(
    val models: List<InstalledModel> = emptyList(),
    val selectedModelId: String? = null,
    val engineLoading: Boolean = false,
    val engineInfo: NcnnLoadInfo? = null,
    val preferGpu: Boolean = true,
    val engineError: String? = null,
    val inputPath: String? = null,
    val inputBitmap: Bitmap? = null,
    val inputWidth: Int = 0,
    val inputHeight: Int = 0,
    val inputNote: String? = null,
    val processing: Boolean = false,
    val progressDone: Int = 0,
    val progressTotal: Int = 0,
    val outputBitmap: Bitmap? = null,
    val outputWidth: Int = 0,
    val outputHeight: Int = 0,
    val outputStats: UpscaleStats? = null,
    val outputNote: String? = null,
    val savedMessage: String? = null,
    val error: String? = null,
)

class UpscaleViewModel(private val container: AppContainer) : ViewModel() {
    @SuppressLint("StaticFieldLeak") // container.appContext 是 Application Context，不随 ViewModel 泄漏
    private val app = container.appContext
    private val engine = container.ncnnEngine
    private val store = container.modelStore

    private val _state = MutableStateFlow(UpscaleUiState())
    val state: StateFlow<UpscaleUiState> = _state.asStateFlow()

    private var visible = false
    private var observeJob: Job? = null
    private var loadJob: Job? = null

    @Volatile
    private var loadSeq = 0
    private var upscaleJob: Job? = null

    @Volatile
    private var unloadAfterRun = false

    fun onScreenVisible() {
        visible = true
        if (observeJob?.isActive == true) return
        observeJob = viewModelScope.launch {
            store.installed.collect { list ->
                if (!visible) return@collect
                val upscaleModels = list.filter {
                    it.task == ModelTask.UPSCALE && it.formatId == ModelFormat.NCNN.id
                }
                _state.update { it.copy(models = upscaleModels) }
                val current = _state.value.selectedModelId
                val next = upscaleModels.firstOrNull { it.id == current }?.id
                    ?: upscaleModels.firstOrNull()?.id
                if (next != current) {
                    _state.update {
                        it.copy(
                            selectedModelId = next,
                            outputBitmap = null,
                            outputStats = null,
                            outputNote = null,
                            savedMessage = null,
                        )
                    }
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
        val oldInput = _state.value.inputBitmap
        // 离开页面即释放大对象引用：超分输出最大可达 4096×4096（约 64 MB），
        // 不能随 Activity 作用域的 ViewModel 一直驻留。结果图可能仍在导出/绘制，交给 GC 回收。
        _state.update {
            it.copy(
                inputBitmap = null,
                outputBitmap = null,
                engineInfo = null,
                engineLoading = false,
            )
        }
        recycleAfterFrame(oldInput)
        if (_state.value.processing) {
            engine.cancel()
            unloadAfterRun = true
        } else {
            loadJob?.cancel()
            viewModelScope.launch(Dispatchers.IO) { engine.unload() }
        }
    }

    fun selectModel(id: String) {
        if (_state.value.processing) return
        if (id == _state.value.selectedModelId && engine.isLoaded) return
        _state.update {
            it.copy(
                selectedModelId = id,
                engineError = null,
                outputBitmap = null,
                outputStats = null,
                outputNote = null,
                savedMessage = null,
            )
        }
        loadModel(id, force = true)
    }

    fun setPreferGpu(enabled: Boolean) {
        if (_state.value.processing || _state.value.preferGpu == enabled) return
        _state.update { it.copy(preferGpu = enabled) }
        _state.value.selectedModelId?.let { loadModel(it, force = true) }
    }

    private fun loadModel(id: String, force: Boolean) {
        val model = _state.value.models.firstOrNull { it.id == id } ?: return
        loadJob?.cancel()
        val token = ++loadSeq
        loadJob = viewModelScope.launch {
            // 文件存在性检查涉及磁盘 stat，放到 IO 线程（F-22）
            val files = withContext(Dispatchers.IO) {
                val param = resolveParamFile(model) ?: return@withContext null
                val bin = File(param.parentFile, param.name.removeSuffix(".param") + ".bin")
                if (param.exists() && bin.exists()) param to bin else null
            }
            if (token != loadSeq || !visible) return@launch
            if (files == null) {
                _state.update {
                    it.copy(
                        engineLoading = false,
                        engineInfo = null,
                        engineError = "缺少 .param 或同名 .bin 文件，请重新下载该模型。",
                    )
                }
                return@launch
            }
            val (paramFile, binFile) = files
            if (!force && engine.isLoaded && engine.loadedModelPath == paramFile.absolutePath) return@launch
            _state.update { it.copy(engineLoading = true, engineError = null) }
            val preferGpu = _state.value.preferGpu
            val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
            val result = withContext(Dispatchers.IO) {
                if (force) engine.unload()
                engine.load(paramFile.absolutePath, binFile.absolutePath, threads, preferGpu)
            }
            if (token != loadSeq || !visible) {
                // 加载期间已离开页面或切换模型：不要在后台留下已加载的 ncnn 模型
                withContext(Dispatchers.IO) { runCatching { engine.unload() } }
                return@launch
            }
            result.onSuccess { info ->
                _state.update { it.copy(engineLoading = false, engineInfo = info, engineError = null) }
            }.onFailure { t ->
                _state.update {
                    it.copy(
                        engineLoading = false,
                        engineInfo = null,
                        engineError = "ncnn 模型加载失败：${t.message ?: t.javaClass.simpleName}",
                    )
                }
            }
        }
    }

    private fun resolveParamFile(model: InstalledModel): File? {
        if (model.entryFile.endsWith(".param", ignoreCase = true)) return File(model.entryFile)
        val catalog = ModelCatalog.models.firstOrNull { it.id == model.id }
        val paramName = catalog?.files?.firstOrNull { it.path.endsWith(".param", ignoreCase = true) }?.path
        return paramName?.let { File(model.dir, it) }
    }

    fun onImagePicked(uri: Uri?) {
        if (uri == null || _state.value.processing) return
        _state.update { it.copy(error = null, savedMessage = null) }
        viewModelScope.launch {
            val result = withContext(Dispatchers.IO) { runCatching { decodeInput(uri) } }
            result.onSuccess { input ->
                val old = _state.value.inputBitmap
                _state.update {
                    it.copy(
                        inputPath = input.file.absolutePath,
                        inputBitmap = input.bitmap,
                        inputWidth = input.width,
                        inputHeight = input.height,
                        inputNote = input.note,
                        outputBitmap = null,
                        outputStats = null,
                        outputNote = null,
                        savedMessage = null,
                        progressDone = 0,
                        progressTotal = 0,
                    )
                }
                if (old !== input.bitmap) recycleAfterFrame(old)
            }.onFailure { t ->
                _state.update { it.copy(error = "读取图片失败：${friendlyMessage(t)}") }
            }
        }
    }

    private fun decodeInput(uri: Uri): DecodedInput {
        val decoded = decodeImage(uri, app.contentResolver, NcnnEngine.MAX_INPUT_SIDE)
        val note = if (decoded.scaled) {
            "原图 ${decoded.originalWidth}×${decoded.originalHeight} 最长边超过 ${NcnnEngine.MAX_INPUT_SIDE}px，已等比缩小到 ${decoded.width}×${decoded.height} 后再 ×${NcnnEngine.SCALE}；建议选 ≤ ${NcnnEngine.MAX_INPUT_SIDE}px 的低清图效果最佳"
        } else {
            "原图 ${decoded.width}×${decoded.height}；建议选 ≤ ${NcnnEngine.MAX_INPUT_SIDE}px 的低清图，动漫 / 插画 / 线稿效果最佳，透明通道不参与推理"
        }

        val dir = File(app.cacheDir, "upscale").apply { mkdirs() }
        val inputFile = File(dir, "input.png")
        FileOutputStream(inputFile).use { out ->
            if (!decoded.bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) error("输入图片写入缓存失败")
        }
        return DecodedInput(inputFile, decoded.bitmap, decoded.width, decoded.height, note)
    }

    fun startUpscale() {
        val s = _state.value
        if (s.processing) return
        if (s.inputPath == null) {
            _state.update { it.copy(error = "请先选择一张图片") }
            return
        }
        if (s.models.none { it.id == s.selectedModelId }) {
            _state.update { it.copy(error = "请先下载并选择 ncnn 图像超分模型") }
            return
        }
        upscaleJob?.cancel()
        upscaleJob = viewModelScope.launch {
            _state.update {
                it.copy(
                    processing = true,
                    progressDone = 0,
                    progressTotal = 0,
                    error = null,
                    savedMessage = null,
                    outputBitmap = null,
                    outputStats = null,
                    outputNote = null,
                )
            }
            // 若模型未加载（例如被系统回收或切换后端失败），先补加载
            if (!engine.isLoaded) {
                val id = _state.value.selectedModelId
                if (id != null) {
                    loadModel(id, force = false)
                    loadJob?.join()
                }
            }
            val result: Result<UpscaleOut> = withContext(Dispatchers.IO) {
                val bmp = BitmapFactory.decodeFile(s.inputPath)
                if (bmp == null) {
                    Result.failure(IllegalStateException("输入图片解码失败"))
                } else {
                    try {
                        engine.upscale(bmp, NcnnEngine.SCALE, NcnnEngine.DEFAULT_TILE) { done, total ->
                            _state.update { it.copy(progressDone = done, progressTotal = total) }
                        }
                    } finally {
                        runCatching { bmp.recycle() }
                    }
                }
            }
            result.onSuccess { out ->
                val newBitmap = out.bitmap
                if (out.cancelled || newBitmap == null) {
                    _state.update {
                        it.copy(processing = false, outputNote = "已取消本次超分")
                    }
                } else if (!visible) {
                    // 页面已离开：不把 64 MB 级结果留在 Activity 作用域的 ViewModel 里
                    runCatching { newBitmap.recycle() }
                    _state.update {
                        it.copy(
                            processing = false,
                            outputNote = "已离开页面，本次超分结果未保留；返回后可重新超分",
                        )
                    }
                } else {
                    val stats = out.stats
                    val note = buildString {
                        if (stats != null) {
                            append("${stats.inferenceMs} ms · ${stats.tiles} 块（${stats.tilesX}×${stats.tilesY}，每块 ${stats.tileSize}px）")
                            append(" · ")
                            append(if (stats.backend == "vulkan") "Vulkan GPU" else "CPU")
                        }
                    }
                    _state.update {
                        it.copy(
                            processing = false,
                            outputBitmap = newBitmap,
                            outputWidth = newBitmap.width,
                            outputHeight = newBitmap.height,
                            outputStats = stats,
                            outputNote = note,
                            progressDone = stats?.tiles ?: it.progressTotal,
                            progressTotal = stats?.tiles ?: it.progressTotal,
                        )
                    }
                }
            }.onFailure { t ->
                _state.update {
                    it.copy(processing = false, error = "超分失败：${friendlyMessage(t)}")
                }
            }
            if (!visible || unloadAfterRun) {
                unloadAfterRun = false
                withContext(Dispatchers.IO) { engine.unload() }
            }
        }
    }

    fun cancelUpscale() {
        engine.cancel()
    }

    fun saveOutput() {
        val bmp = _state.value.outputBitmap ?: return
        _state.update { it.copy(savedMessage = null, error = null) }
        viewModelScope.launch {
            val result = withContext(Dispatchers.IO) { runCatching { GallerySaver.savePng(app, bmp, "fern_upscale") } }
            result.onSuccess { location ->
                _state.update { it.copy(savedMessage = "已保存到相册：$location") }
            }.onFailure { t ->
                _state.update { it.copy(error = "保存失败：${friendlyMessage(t)}") }
            }
        }
    }

    private fun friendlyMessage(t: Throwable): String = t.toUserMessage()

    override fun onCleared() {
        engine.cancel()
        Thread { engine.unload() }.start()
        super.onCleared()
    }

    private data class DecodedInput(
        val file: File,
        val bitmap: Bitmap,
        val width: Int,
        val height: Int,
        val note: String,
    )
}
