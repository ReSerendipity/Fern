package com.reserendipity.fern.ui

import android.annotation.SuppressLint
import android.graphics.Bitmap
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.reserendipity.fern.AppContainer
import com.reserendipity.fern.core.data.GallerySaver
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.engine.t2i.T2iConfig
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelMemoryGuard
import com.reserendipity.fern.core.model.ModelTask
import com.reserendipity.fern.engine.sd.SdEngine
import com.reserendipity.fern.engine.sd.SdGenRequest
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

enum class T2iModelStatus { NO_MODEL, NOT_LOADED, LOADING, READY, FAILED }

data class T2iUiState(
    val prompt: String = "",
    val negativePrompt: String = "",
    val steps: Int = T2iConfig.STEPS_DEFAULT,
    val cfg: Float = T2iConfig.CFG_DEFAULT,
    val seedText: String = "",
    val width: Int = T2iConfig.DEFAULT_SIZE.width,
    val height: Int = T2iConfig.DEFAULT_SIZE.height,
    val models: List<InstalledModel> = emptyList(),
    val selectedModelId: String? = null,
    val modelStatus: T2iModelStatus = T2iModelStatus.NO_MODEL,
    val modelStatusText: String = "未安装文生图模型",
    val processing: Boolean = false,
    val progressDone: Int = 0,
    val progressTotal: Int = 0,
    val stageText: String? = null,
    val outputBitmap: Bitmap? = null,
    val outputWidth: Int = 0,
    val outputHeight: Int = 0,
    val outputNote: String? = null,
    val savedMessage: String? = null,
    val error: String? = null,
)

/**
 * 内置文生图页面状态：由 APK 内置的 stable-diffusion.cpp（CPU，JNI）加载模型库下载的
 * SD1.5 LCM GGUF 模型，本机离线采样与 VAE 解码，不依赖任何外部 App 或本机服务。
 */
class T2iViewModel(private val container: AppContainer) : ViewModel() {
    @SuppressLint("StaticFieldLeak") // container.appContext 是 Application Context，不随 ViewModel 泄漏
    private val app = container.appContext
    private val store = container.modelStore
    private val engine: SdEngine = container.sdEngine

    private val _state = MutableStateFlow(T2iUiState())
    val state: StateFlow<T2iUiState> = _state.asStateFlow()

    private var prepareJob: Job? = null
    private var generateJob: Job? = null
    private var refreshSeq = 0

    @Volatile
    private var screenVisible = false

    @Volatile
    private var releaseAfterGeneration = false

    fun onScreenVisible() {
        screenVisible = true
        // 回到页面即作废「离开期间生成结束后释放」的挂起标记，避免上次停留遗留的标记在下次生成后误释放（F-11）
        releaseAfterGeneration = false
        refreshModels()
    }

    fun onScreenHidden() {
        screenVisible = false
        prepareJob?.cancel()
        if (_state.value.processing) {
            releaseAfterGeneration = true
        } else {
            releaseEngineAsync()
        }
    }

    /** 重新读取已安装的文生图模型（模型库下载完成后回到本页即可看到）。 */
    fun refreshModels() {
        val snapshot = store.installed.value
        val seq = ++refreshSeq
        viewModelScope.launch {
            // 文件长度检查涉及磁盘 stat，放到 IO 线程（F-22）
            val presentIds = withContext(Dispatchers.IO) {
                snapshot.filter { it.task == ModelTask.T2I && File(it.entryFile).length() > 0L }
                    .mapTo(HashSet()) { it.id }
            }
            if (seq != refreshSeq) return@launch
            val models = snapshot.filter { it.id in presentIds }
            val prev = _state.value.selectedModelId
            val selected = models.firstOrNull { it.id == prev } ?: models.firstOrNull()
            val loadedSame = selected != null && engine.isLoaded && engine.loadedModelPath == selected.entryFile
            _state.update { s ->
                when {
                    selected == null -> s.copy(
                        models = models,
                        selectedModelId = null,
                        modelStatus = T2iModelStatus.NO_MODEL,
                        modelStatusText = "未安装文生图模型",
                        outputBitmap = if (s.processing) s.outputBitmap else null,
                    )
                    loadedSame && s.modelStatus != T2iModelStatus.LOADING && s.modelStatus != T2iModelStatus.READY -> s.copy(
                        models = models,
                        selectedModelId = selected.id,
                        modelStatus = T2iModelStatus.READY,
                        modelStatusText = readyText(),
                    )
                    else -> s.copy(
                        models = models,
                        selectedModelId = selected.id,
                        modelStatus = if (s.modelStatus == T2iModelStatus.NO_MODEL || s.modelStatus == T2iModelStatus.READY) T2iModelStatus.NOT_LOADED else s.modelStatus,
                        modelStatusText = if (s.modelStatus == T2iModelStatus.NO_MODEL || s.modelStatus == T2iModelStatus.READY) "模型未加载（进入页面自动加载）" else s.modelStatusText,
                    )
                }
            }
            if (screenVisible) maybePreload()
        }
    }

    private fun maybePreload() {
        val s = _state.value
        if (s.processing) return
        val model = s.models.firstOrNull { it.id == s.selectedModelId } ?: return
        if (engine.isLoaded && engine.loadedModelPath == model.entryFile) {
            _state.update {
                it.copy(modelStatus = T2iModelStatus.READY, modelStatusText = readyText())
            }
            return
        }
        if (prepareJob?.isActive == true) return
        prepareJob = viewModelScope.launch {
            _state.update {
                it.copy(modelStatus = T2iModelStatus.LOADING, modelStatusText = "正在加载模型…", error = null)
            }
            try {
                val ms = withContext(Dispatchers.IO) { loadModel(model) }
                _state.update {
                    it.copy(modelStatus = T2iModelStatus.READY, modelStatusText = readyText(ms))
                }
            } catch (e: CancellationException) {
                // 页面离开/切换模型时取消；原生加载无法中断，返回页面后 refreshModels 会复用已加载的上下文
            } catch (t: Throwable) {
                _state.update {
                    it.copy(
                        modelStatus = T2iModelStatus.FAILED,
                        modelStatusText = "模型加载失败",
                        error = T2iConfig.friendlyErrorMessage(t, action = "加载模型失败"),
                    )
                }
            }
        }
    }

    /** 重新尝试加载当前选中的模型。 */
    fun retryLoad() {
        val s = _state.value
        if (s.processing || s.selectedModelId == null) return
        prepareJob?.cancel()
        _state.update { it.copy(modelStatus = T2iModelStatus.NOT_LOADED, error = null) }
        maybePreload()
    }

    fun selectModel(modelId: String) {
        val s = _state.value
        if (s.processing || s.modelStatus == T2iModelStatus.LOADING) return
        if (s.selectedModelId == modelId) return
        prepareJob?.cancel()
        _state.update {
            it.copy(
                selectedModelId = modelId,
                modelStatus = T2iModelStatus.NOT_LOADED,
                modelStatusText = "模型未加载",
                outputBitmap = null,
                outputNote = null,
                savedMessage = null,
                error = null,
            )
        }
        maybePreload()
    }

    fun setPrompt(value: String) {
        if (_state.value.processing) return
        _state.update { it.copy(prompt = value, error = null) }
    }

    fun setNegativePrompt(value: String) {
        if (_state.value.processing) return
        _state.update { it.copy(negativePrompt = value) }
    }

    fun setSteps(value: Int) {
        if (_state.value.processing) return
        _state.update { it.copy(steps = T2iConfig.clampSteps(value)) }
    }

    fun setCfg(value: Float) {
        if (_state.value.processing) return
        _state.update { it.copy(cfg = T2iConfig.clampCfg(value)) }
    }

    fun setSeedText(value: String) {
        if (_state.value.processing) return
        _state.update { it.copy(seedText = value.filter { ch -> ch.isDigit() }.take(10)) }
    }

    fun setSize(width: Int, height: Int) {
        if (_state.value.processing) return
        if (!T2iConfig.isSupportedSize(width, height)) return
        _state.update { it.copy(width = width, height = height) }
    }

    fun startGenerate() {
        val snapshot = _state.value
        if (snapshot.processing) return
        val prompt = snapshot.prompt.trim()
        if (prompt.isBlank()) {
            _state.update { it.copy(error = "请输入提示词") }
            return
        }
        val seed: Long? = when (val parsed = T2iConfig.parseSeed(snapshot.seedText)) {
            T2iConfig.SeedParse.Random -> null
            is T2iConfig.SeedParse.Fixed -> parsed.seed
            T2iConfig.SeedParse.Invalid -> {
                _state.update { it.copy(error = T2iConfig.seedErrorText()) }
                return
            }
        }
        val model = snapshot.models.firstOrNull { it.id == snapshot.selectedModelId }
        if (model == null) {
            _state.update { it.copy(error = "请先在模型库下载文生图模型", modelStatus = T2iModelStatus.NO_MODEL) }
            return
        }
        val request = SdGenRequest(
            prompt = prompt,
            negativePrompt = snapshot.negativePrompt.trim(),
            width = snapshot.width,
            height = snapshot.height,
            steps = snapshot.steps,
            cfgScale = snapshot.cfg,
            seed = seed ?: -1L,
            sampleMethod = T2iConfig.SAMPLE_METHOD,
            scheduler = T2iConfig.SCHEDULER,
        )

        generationSeq += 1
        val seq = generationSeq
        releaseAfterGeneration = false
        prepareJob?.cancel()
        _state.update {
            it.copy(
                processing = true,
                progressDone = 0,
                progressTotal = 0,
                stageText = if (it.modelStatus == T2iModelStatus.READY) "正在采样…" else "正在加载模型…",
                error = null,
                savedMessage = null,
                outputBitmap = null,
                outputWidth = 0,
                outputHeight = 0,
                outputNote = null,
            )
        }
        generateJob = viewModelScope.launch {
            try {
                val result = withContext(Dispatchers.IO) {
                    if (!(engine.isLoaded && engine.loadedModelPath == model.entryFile)) {
                        _state.update {
                            it.copy(
                                modelStatus = T2iModelStatus.LOADING,
                                modelStatusText = "正在加载模型…",
                                stageText = "正在加载模型（需约 2 GB 可用内存）…",
                            )
                        }
                        val ms = loadModel(model)
                        _state.update {
                            it.copy(
                                modelStatus = T2iModelStatus.READY,
                                modelStatusText = readyText(ms),
                                stageText = "正在采样…",
                            )
                        }
                    }
                    engine.generate(request) { step, steps, _ ->
                        if (seq == generationSeq) {
                            _state.update {
                                it.copy(
                                    progressDone = step.coerceAtMost(steps),
                                    progressTotal = steps,
                                    stageText = if (step >= steps) "正在解码图像（VAE）…" else "CPU 采样中…",
                                )
                            }
                        }
                    }
                }
                val note = buildString {
                    append("${result.width}×${result.height}")
                    append(" · ${request.steps} 步")
                    append(" · CFG ${String.format(Locale.US, "%.1f", request.cfgScale)}")
                    append(" · ${T2iConfig.SAMPLE_METHOD}")
                    append(" · seed ${result.seed}")
                    append(" · 用时 ${formatSeconds(result.elapsedMs)}")
                    append("（${engine.threads} 线程 CPU）")
                }
                if (seq == generationSeq) {
                    _state.update {
                        it.copy(
                            processing = false,
                            progressDone = it.progressTotal.coerceAtLeast(it.progressDone),
                            stageText = null,
                            outputBitmap = result.bitmap,
                            outputWidth = result.width,
                            outputHeight = result.height,
                            outputNote = note,
                            error = null,
                        )
                    }
                }
            } catch (e: CancellationException) {
                if (seq == generationSeq) {
                    _state.update { it.copy(processing = false, stageText = null, outputNote = "已取消本次生成") }
                }
            } catch (t: Throwable) {
                if (seq == generationSeq) {
                    _state.update {
                        it.copy(
                            processing = false,
                            stageText = null,
                            error = T2iConfig.friendlyErrorMessage(t),
                        )
                    }
                }
            } finally {
                if ((releaseAfterGeneration || !screenVisible) && seq == generationSeq) {
                    releaseAfterGeneration = false
                    releaseEngineAsync()
                }
            }
        }
    }

    fun saveOutput() {
        val bitmap = _state.value.outputBitmap ?: return
        _state.update { it.copy(savedMessage = null, error = null) }
        viewModelScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching { GallerySaver.savePng(app, bitmap, "fern_t2i") }
            }
            result.onSuccess { location ->
                _state.update { it.copy(savedMessage = "已保存到相册：$location") }
            }.onFailure { t ->
                _state.update { it.copy(error = "保存失败：${t.message ?: t.javaClass.simpleName}") }
            }
        }
    }

    /** 在 IO 线程阻塞加载当前模型；包含内存门槛检查。返回本次加载耗时（已加载则 0）。 */
    private fun loadModel(model: InstalledModel): Long {
        if (engine.isLoaded && engine.loadedModelPath == model.entryFile) return 0L
        val size = File(model.entryFile).length().takeIf { it > 0L } ?: model.sizeBytes
        ModelMemoryGuard.awaitLoadError(
            modelSizeBytes = size,
            formatId = ModelFormat.GGUF.id,
            readAvailableBytes = { ModelMemoryGuard.readAvailableBytes(app) },
        )?.let { throw IllegalStateException(it) }
        val ok = engine.load(model.entryFile)
        if (!ok) {
            val reason = engine.lastError().ifBlank { "无法加载模型文件" }
            throw kotlin.IllegalStateException(reason)
        }
        return engine.loadMs
    }

    private fun releaseEngineAsync() {
        viewModelScope.launch(Dispatchers.IO) {
            // 调度期间页面已重新可见或又开始生成：放弃本次释放，保持已加载的上下文
            if (screenVisible || _state.value.processing) return@launch
            engine.release()
            _state.update {
                if (it.processing) {
                    it
                } else {
                    it.copy(
                        modelStatus = if (it.models.isEmpty()) T2iModelStatus.NO_MODEL else T2iModelStatus.NOT_LOADED,
                        modelStatusText = if (it.models.isEmpty()) "未安装文生图模型" else "模型未加载（进入页面自动加载）",
                    )
                }
            }
            // 释放期间页面已重新可见：立刻补一次预加载，不会停在「模型未加载（进入页面自动加载）」（F-11）
            if (screenVisible && !_state.value.processing) {
                maybePreload()
            }
        }
    }

    private fun readyText(loadMs: Long? = null): String {
        val details = buildString {
            append("${engine.threads} 线程 CPU")
            val ms = loadMs?.takeIf { it > 0L } ?: engine.loadMs
            if (ms > 0L) append(" · 加载 ${formatSeconds(ms)}")
        }
        return "模型已就绪（$details）"
    }

    private fun formatSeconds(ms: Long): String = String.format(Locale.US, "%.2f s", ms / 1000.0)

    private var generationSeq = 0

    override fun onCleared() {
        generationSeq += 1
        prepareJob?.cancel()
        generateJob?.cancel()
        // 释放可能阻塞在正在进行的原生加载/生成之后，放到后台线程避免卡住主线程
        Thread({ engine.release() }, "fern-sd-release").start()
        super.onCleared()
    }
}
