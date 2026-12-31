package com.reserendipity.fern.ui

import android.annotation.SuppressLint
import android.content.Context
import android.content.SharedPreferences

import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.reserendipity.fern.AppContainer
import com.reserendipity.fern.core.data.GallerySaver
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.engine.segment.SegmentationLoadInfo
import com.reserendipity.fern.core.engine.segment.SegmentationPostprocess
import com.reserendipity.fern.core.engine.segment.SegmentResult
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

data class SegmentationUiState(
    val models: List<InstalledModel> = emptyList(),
    val selectedModelId: String? = null,
    val engineLoading: Boolean = false,
    val engineInfo: SegmentationLoadInfo? = null,
    val engineError: String? = null,
    val inputBitmap: Bitmap? = null,
    val inputWidth: Int = 0,
    val inputHeight: Int = 0,
    val inputNote: String? = null,
    val running: Boolean = false,
    val result: SegmentResult? = null,
    /** 与预览图同尺寸的 ARGB 半透明掩码覆盖层（由 256×256 掩码最近邻放大生成） */
    val overlayBitmap: Bitmap? = null,
    /** 正在导出的图片类型：null 未在保存；[EXPORT_OVERLAY] 掩码叠加图；[EXPORT_CUTOUT] 透明背景抠图 */
    val exporting: String? = null,
    /** 导出成功后的提示，例如「已保存掩码叠加图到相册：Pictures/Fern/fern_segment_overlay_xxx.png（533×800）」 */
    val savedMessage: String? = null,
    val error: String? = null,
    /** 是否优先使用 LiteRT 2.5 GPU（OpenCL CompiledModel）；失败自动回退 CPU */
    val liteRtGpu: Boolean = false,
)

/**
 * 图像分割页 ViewModel：只用 LiteRT（TFLite）分割引擎，
 * 只列出任务为「图像分割」的已安装 .tflite 模型（导入时会按张量契约自动识别，不再混入分类模型）。
 */
class SegmentationViewModel(private val container: AppContainer) : ViewModel() {
    @SuppressLint("StaticFieldLeak") // container.appContext 是 Application Context，不随 ViewModel 泄漏
    private val app = container.appContext
    private val engine = container.tfliteSegmentationEngine
    private val store = container.modelStore

    private val _state = MutableStateFlow(SegmentationUiState())
    val state: StateFlow<SegmentationUiState> = _state.asStateFlow()
    // SharedPreferences 首次读写在 IO 线程完成，避免主线程磁盘访问（F-22）
    private val prefsReady = CompletableDeferred<Unit>()
    @Volatile
    private var prefs: SharedPreferences? = null

    /** 设备是否探测到 OpenCL 厂商库（仅 UI 提示，实际加载失败由引擎回退 CPU） */
    val supportsOpenCl: Boolean get() = container.deviceCapability.supportsOpenCl

    init {
        viewModelScope.launch {
            val gpu = withContext(Dispatchers.IO) {
                val sp = app.getSharedPreferences(LiteRtPrefs.FILE, Context.MODE_PRIVATE)
                prefs = sp
                sp.getBoolean(LiteRtPrefs.KEY_GPU, false)
            }
            _state.update { it.copy(liteRtGpu = gpu) }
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
        val s = _state.value
        if (s.running || s.engineLoading || s.liteRtGpu == enabled) return
        persistGpuPref(enabled)
        _state.update { it.copy(liteRtGpu = enabled, engineInfo = null, engineError = null, result = null, overlayBitmap = null, savedMessage = null) }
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
    private var segmentJob: Job? = null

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
                val segmentModels = list
                    .filter { it.formatId == ModelFormat.TFLITE.id && it.task == ModelTask.SEGMENT }
                    .sortedByDescending { it.addedAt }
                _state.update { it.copy(models = segmentModels) }
                val preferred = pendingPreferredId?.takeIf { id -> segmentModels.any { it.id == id } }
                if (preferred != null) {
                    pendingPreferredId = null
                    _state.update {
                        it.copy(selectedModelId = preferred, result = null, overlayBitmap = null, engineInfo = null, savedMessage = null)
                    }
                    loadModel(preferred, force = true)
                    return@collect
                }
                val current = _state.value.selectedModelId
                val next = segmentModels.firstOrNull { it.id == current }?.id
                    ?: segmentModels.firstOrNull()?.id
                if (next != current) {
                    _state.update {
                        it.copy(selectedModelId = next, result = null, overlayBitmap = null, engineInfo = null, savedMessage = null)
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
            val oldInput = _state.value.inputBitmap
            _state.update {
                it.copy(engineLoading = false, engineInfo = null, inputBitmap = null, overlayBitmap = null)
            }
            recycleAfterFrame(oldInput)
            unloadAsync()
        }
    }

    fun selectModel(id: String) {
        if (_state.value.running) return
        if (id == _state.value.selectedModelId && isLoadedFor(id)) return
        _state.update {
            it.copy(selectedModelId = id, engineError = null, engineInfo = null, result = null, overlayBitmap = null, savedMessage = null)
        }
        loadModel(id, force = true)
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
        loadJob?.cancel()
        val token = ++loadSeq
        loadJob = viewModelScope.launch {
            // 文件存在性与大小检查涉及磁盘 stat，放到 IO 线程（F-22）
            val file = withContext(Dispatchers.IO) {
                modelFile(model)?.takeIf { it.exists() && it.length() > 0L }
            }
            if (token != loadSeq || !visible) return@launch
            if (file == null) {
                _state.update {
                    it.copy(engineLoading = false, engineInfo = null, engineError = "缺少 .tflite 模型文件，请重新下载该模型。")
                }
                return@launch
            }
            if (!force && engine.isLoaded && engine.loadedModelPath == file.absolutePath) return@launch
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
                _state.update { it.copy(engineLoading = false, engineInfo = info, engineError = null) }
            }.onFailure { t ->
                _state.update {
                    it.copy(
                        engineLoading = false,
                        engineInfo = null,
                        engineError = "分割模型加载失败：${engineErrorMessage(t)}",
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
                        overlayBitmap = null,
                        savedMessage = null,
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
            "原图 ${decoded.originalWidth}×${decoded.originalHeight}，已等比缩小到 ${decoded.width}×${decoded.height} 用于预览；推理时拉伸到模型输入尺寸"
        } else {
            "原图 ${decoded.width}×${decoded.height}；推理时拉伸到模型输入尺寸"
        }
        return DecodedInput(decoded.bitmap, decoded.width, decoded.height, note)
    }

    fun segment() {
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
            _state.update { it.copy(error = "请先下载并选择图像分割模型（如 MediaPipe Selfie / DeepLabV3 · LiteRT）") }
            return
        }
        segmentJob?.cancel()
        segmentJob = viewModelScope.launch {
            _state.update { it.copy(running = true, error = null, result = null, overlayBitmap = null, savedMessage = null) }
            if (!engine.isLoaded || engine.loadedModelPath != file.absolutePath) {
                loadModel(model.id, force = false)
                loadJob?.join()
            }
            val loadedNow = engine.isLoaded && engine.loadedModelPath == file.absolutePath
            if (!loadedNow) {
                _state.update { it.copy(running = false, error = it.engineError ?: "分割模型尚未加载") }
                return@launch
            }
            val outcome = withContext(Dispatchers.IO) {
                runCatching {
                    val out = engine.segment(bitmap)
                    val overlay = buildOverlay(out, bitmap.width, bitmap.height)
                    out to overlay
                }
            }
            outcome.onSuccess { pair ->
                _state.update {
                    it.copy(running = false, result = pair.first, overlayBitmap = pair.second, error = null)
                }
            }.onFailure { t ->
                _state.update { it.copy(running = false, error = "分割失败：${engineErrorMessage(t)}") }
            }
            if (!visible || unloadAfterRun) {
                unloadAfterRun = false
                val oldInput = _state.value.inputBitmap
                _state.update { it.copy(inputBitmap = null, overlayBitmap = null) }
                recycleAfterFrame(oldInput)
                withContext(Dispatchers.IO) { runCatching { engine.unload() } }
            }
        }
    }

    /**
     * 把当前预览图与半透明掩码烧录成一张不透明 PNG（与页面预览效果一致），经 [GallerySaver]
     * 保存到系统相册 `Pictures/Fern/fern_segment_overlay_<毫秒时间戳>.png`。
     * 只读取当前 result / overlayBitmap，不修改、不回收掩码与预览状态。
     */
    fun saveOverlay() {
        val s = _state.value
        if (s.exporting != null) return
        val res = s.result
        val source = s.inputBitmap
        if (res == null || source == null) {
            _state.update { it.copy(error = "还没有分割结果，请先开始分割再保存掩码叠加图") }
            return
        }
        exportImage(EXPORT_OVERLAY, "fern_segment_overlay", "掩码叠加图", res, source) { src, r, w, h ->
            SegmentationPostprocess.compositePixels(
                sourcePixels = src,
                mask = r.mask,
                maskWidth = r.maskWidth,
                maskHeight = r.maskHeight,
                outWidth = w,
                outHeight = h,
            )
        }
    }

    /**
     * 把当前分割结果导出为透明背景抠图 PNG：非背景类别保留原图像素，背景类透明（RGBA），经 [GallerySaver]
     * 保存到系统相册 `Pictures/Fern/fern_segment_cutout_<毫秒时间戳>.png`。
     * 只读取当前 result / overlayBitmap，不修改、不回收掩码与预览状态。
     */
    fun saveCutout() {
        val s = _state.value
        if (s.exporting != null) return
        val res = s.result
        val source = s.inputBitmap
        if (res == null || source == null) {
            _state.update { it.copy(error = "还没有分割结果，请先开始分割再保存透明背景抠图") }
            return
        }
        if (res.foregroundFraction <= 0f) {
            _state.update {
                it.copy(error = "当前分割结果没有非背景区域，无法保存透明背景抠图（可换一张主体更清晰的图片再试）")
            }
            return
        }
        exportImage(EXPORT_CUTOUT, "fern_segment_cutout", "透明背景抠图", res, source) { src, r, w, h ->
            SegmentationPostprocess.cutoutPixels(
                sourcePixels = src,
                mask = r.mask,
                maskWidth = r.maskWidth,
                maskHeight = r.maskHeight,
                outWidth = w,
                outHeight = h,
            )
        }
    }

    /** 在 IO 线程按预览图尺寸生成导出像素并交给 [GallerySaver] 保存为 PNG；不触碰 result / overlayBitmap。 */
    private fun exportImage(
        kind: String,
        namePrefix: String,
        label: String,
        res: SegmentResult,
        source: Bitmap,
        buildPixels: (IntArray, SegmentResult, Int, Int) -> IntArray,
    ) {
        _state.update { it.copy(exporting = kind, savedMessage = null, error = null) }
        viewModelScope.launch {
            val outcome = withContext(Dispatchers.IO) {
                runCatching {
                    val w = source.width
                    val h = source.height
                    val srcPixels = IntArray(w * h)
                    source.getPixels(srcPixels, 0, w, 0, 0, w, h)
                    val pixels = buildPixels(srcPixels, res, w, h)
                    val outBitmap = Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
                    try {
                        GallerySaver.savePng(app, outBitmap, namePrefix) to "${w}×${h}"
                    } finally {
                        runCatching { outBitmap.recycle() }
                    }
                }
            }
            outcome.onSuccess { (location, dims) ->
                _state.update {
                    it.copy(exporting = null, savedMessage = "已保存${label}到相册：$location（${dims}）")
                }
            }.onFailure { t ->
                _state.update { it.copy(exporting = null, error = "保存${label}失败：${engineErrorMessage(t)}") }
            }
        }
    }

    /** 把模型输出分辨率的掩码最近邻放大到预览图尺寸并着色成半透明 ARGB 位图。 */
    private fun buildOverlay(result: SegmentResult, width: Int, height: Int): Bitmap {
        val w = width.coerceAtLeast(1)
        val h = height.coerceAtLeast(1)
        val pixels = SegmentationPostprocess.overlayPixels(
            mask = result.mask,
            maskWidth = result.maskWidth,
            maskHeight = result.maskHeight,
            outWidth = w,
            outHeight = h,
        )
        return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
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
        private const val MAX_DECODE_SIDE = 1024

        /** [SegmentationUiState.exporting] 取值：正在保存掩码叠加图 */
        const val EXPORT_OVERLAY = "overlay"

        /** [SegmentationUiState.exporting] 取值：正在保存透明背景抠图 PNG */
        const val EXPORT_CUTOUT = "cutout"
    }
}