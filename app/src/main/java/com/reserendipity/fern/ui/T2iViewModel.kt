package com.reserendipity.fern.ui

import android.graphics.Bitmap
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.reserendipity.fern.AppContainer
import com.reserendipity.fern.core.data.GallerySaver
import com.reserendipity.fern.core.engine.t2i.LocalDreamConfig
import com.reserendipity.fern.core.engine.t2i.LocalDreamConnectionException
import com.reserendipity.fern.core.engine.t2i.LocalDreamException
import com.reserendipity.fern.core.engine.t2i.T2iConnectionResult
import com.reserendipity.fern.core.engine.t2i.T2iRequest
import com.reserendipity.fern.core.engine.t2i.T2iScheduler
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale
import kotlin.math.roundToInt

enum class T2iConnection { UNKNOWN, AVAILABLE, UNAVAILABLE }

data class T2iUiState(
    val prompt: String = "",
    val negativePrompt: String = "",
    val steps: Int = 20,
    val cfg: Float = 7f,
    val seedText: String = "42",
    val width: Int = 512,
    val height: Int = 512,
    val scheduler: T2iScheduler = T2iScheduler.DPM_KARRAS,
    val connection: T2iConnection = T2iConnection.UNKNOWN,
    val connectionDetail: String? = null,
    val probeLoading: Boolean = false,
    val processing: Boolean = false,
    val progressDone: Int = 0,
    val progressTotal: Int = 0,
    val outputBitmap: Bitmap? = null,
    val outputWidth: Int = 0,
    val outputHeight: Int = 0,
    val outputNote: String? = null,
    val savedMessage: String? = null,
    val error: String? = null,
)

/**
 * 文生图页面状态：Fern 不加载本地扩散模型，而是调用另行安装的 Local Dream 本机 HTTP 服务
 * （127.0.0.1:8081，模型加载后才启动），解析 SSE 进度与 base64 原始 RGB 结果。
 */
class T2iViewModel(private val container: AppContainer) : ViewModel() {
    private val app = container.appContext
    private val client = container.localDreamClient

    private val _state = MutableStateFlow(T2iUiState())
    val state: StateFlow<T2iUiState> = _state.asStateFlow()

    private var probeJob: Job? = null
    private var generateJob: Job? = null
    @Volatile
    private var generationSeq = 0

    fun onScreenVisible() {
        refreshConnection()
    }

    fun onScreenHidden() {
        probeJob?.cancel()
        if (_state.value.processing) cancelActiveGeneration()
    }

    fun refreshConnection() {
        if (probeJob?.isActive == true) return
        probeJob = viewModelScope.launch {
            _state.update { it.copy(probeLoading = true) }
            val result = withContext(Dispatchers.IO) { client.probeConnection() }
            _state.update { s ->
                when (result) {
                    is T2iConnectionResult.Connected -> s.copy(
                        probeLoading = false,
                        connection = T2iConnection.AVAILABLE,
                        connectionDetail = "127.0.0.1:8081 健康检查通过（HTTP ${result.httpCode}），Local Dream 服务已启动",
                        // 之前因断连/冻结产生的错误卡在恢复连接后清掉；与连接无关的生成错误保留
                        error = if (s.connection == T2iConnection.UNAVAILABLE) null else s.error,
                    )
                    is T2iConnectionResult.Unavailable -> s.copy(
                        probeLoading = false,
                        connection = T2iConnection.UNAVAILABLE,
                        connectionDetail = result.reason,
                    )
                }
            }
        }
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
        _state.update {
            it.copy(steps = value.coerceIn(LocalDreamConfig.STEPS_MIN, LocalDreamConfig.STEPS_MAX))
        }
    }

    fun setCfg(value: Float) {
        if (_state.value.processing) return
        val clamped = value.coerceIn(LocalDreamConfig.CFG_MIN, LocalDreamConfig.CFG_MAX)
        val stepped = (clamped / LocalDreamConfig.CFG_STEP).roundToInt() * LocalDreamConfig.CFG_STEP
        _state.update { it.copy(cfg = stepped) }
    }

    fun setSeedText(value: String) {
        if (_state.value.processing) return
        _state.update { it.copy(seedText = value.filter { ch -> ch.isDigit() }.take(10)) }
    }

    fun setSize(width: Int, height: Int) {
        if (_state.value.processing) return
        _state.update { it.copy(width = width, height = height) }
    }

    fun setScheduler(scheduler: T2iScheduler) {
        if (_state.value.processing) return
        _state.update { it.copy(scheduler = scheduler) }
    }

    fun startGenerate() {
        val snapshot = _state.value
        if (snapshot.processing) return
        val prompt = snapshot.prompt.trim()
        if (prompt.isBlank()) {
            _state.update { it.copy(error = "请输入提示词") }
            return
        }
        val seed: Long? = snapshot.seedText.trim().let { text ->
            if (text.isEmpty()) {
                null
            } else {
                val parsed = text.toLongOrNull()
                if (parsed == null || parsed !in 0L..LocalDreamConfig.MAX_SEED) {
                    _state.update {
                        it.copy(error = "随机种子需为 0–${LocalDreamConfig.MAX_SEED} 的整数，留空则随机")
                    }
                    return
                }
                parsed
            }
        }
        val request = T2iRequest(
            prompt = prompt,
            negativePrompt = snapshot.negativePrompt.trim(),
            steps = snapshot.steps,
            cfg = snapshot.cfg,
            seed = seed,
            width = snapshot.width,
            height = snapshot.height,
            scheduler = snapshot.scheduler,
        )
        request.validate()?.let { message ->
            _state.update { it.copy(error = message) }
            return
        }

        generationSeq += 1
        val seq = generationSeq
        generateJob?.cancel()
        generateJob = viewModelScope.launch {
            _state.update {
                it.copy(
                    processing = true,
                    progressDone = 0,
                    progressTotal = 0,
                    error = null,
                    savedMessage = null,
                    outputBitmap = null,
                    outputWidth = 0,
                    outputHeight = 0,
                    outputNote = null,
                )
            }
            val startedAt = System.nanoTime()
            try {
                // 先走一次 3 秒上限的 /health 探测：若 Local Dream 已被系统冻结，
                // 直接快速失败并给出后台权限指引，避免 /generate 连接挂到 120 秒读超时。
                val preflight = withContext(Dispatchers.IO) { client.probeConnection() }
                if (preflight is T2iConnectionResult.Unavailable) {
                    if (seq == generationSeq) {
                        _state.update {
                            it.copy(
                                processing = false,
                                error = "${preflight.reason}。${LocalDreamConfig.BACKGROUND_FREEZE_HINT}",
                                connection = T2iConnection.UNAVAILABLE,
                                connectionDetail = preflight.reason,
                            )
                        }
                    }
                    return@launch
                }
                if (preflight is T2iConnectionResult.Connected && seq == generationSeq) {
                    _state.update {
                        it.copy(
                            connection = T2iConnection.AVAILABLE,
                            connectionDetail = "127.0.0.1:8081 健康检查通过（HTTP ${preflight.httpCode}），Local Dream 服务已启动",
                        )
                    }
                }
                val result = withContext(Dispatchers.IO) {
                    client.generate(request) { progress ->
                        if (seq == generationSeq) {
                            _state.update {
                                it.copy(progressDone = progress.step, progressTotal = progress.totalSteps)
                            }
                        }
                    }
                }
                val bitmap = withContext(Dispatchers.Default) {
                    val pixels = result.image.toArgbIntArray()
                    Bitmap.createBitmap(pixels, result.image.width, result.image.height, Bitmap.Config.ARGB_8888)
                }
                val wallMs = (System.nanoTime() - startedAt) / 1_000_000L
                val note = buildString {
                    append("${result.image.width}×${result.image.height}")
                    append(" · ${request.scheduler.label}")
                    result.seed?.let { append(" · seed $it") }
                    result.generationTimeMs?.let { append(" · 服务端 ${formatSeconds(it)}") }
                    result.firstStepTimeMs?.let { append("（首步 ${it} ms）") }
                    append(" · 墙钟 ${formatSeconds(wallMs)}")
                }
                if (seq == generationSeq) {
                    _state.update {
                        it.copy(
                            processing = false,
                            progressDone = it.progressTotal.coerceAtLeast(it.progressDone),
                            outputBitmap = bitmap,
                            outputWidth = result.image.width,
                            outputHeight = result.image.height,
                            outputNote = note,
                            connection = T2iConnection.AVAILABLE,
                            connectionDetail = "127.0.0.1:8081 健康检查通过，最近一次生成成功",
                            error = null,
                        )
                    }
                }
            } catch (e: CancellationException) {
                if (seq == generationSeq) {
                    _state.update { it.copy(processing = false, outputNote = "已取消本次生成") }
                }
            } catch (t: Throwable) {
                if (seq == generationSeq) {
                    val message = friendlyMessage(t)
                    _state.update { state ->
                        if (t is LocalDreamConnectionException) {
                            state.copy(
                                processing = false,
                                error = message,
                                connection = T2iConnection.UNAVAILABLE,
                                connectionDetail = message,
                            )
                        } else {
                            state.copy(processing = false, error = message)
                        }
                    }
                }
            }
        }
    }

    fun cancelGenerate() {
        if (!_state.value.processing) return
        cancelActiveGeneration()
    }

    private fun cancelActiveGeneration() {
        generationSeq += 1
        client.cancel()
        generateJob?.cancel()
        _state.update {
            if (it.processing) it.copy(processing = false, outputNote = "已取消本次生成") else it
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

    private fun friendlyMessage(t: Throwable): String = when (t) {
        is OutOfMemoryError -> "图像解码失败：内存不足，请关闭后台应用或降低输出尺寸后重试"
        is LocalDreamException -> t.message ?: "Local Dream 服务返回错误"
        else -> "生成失败：${t.message ?: t.javaClass.simpleName}"
    }

    private fun formatSeconds(ms: Long): String = String.format(Locale.US, "%.2f s", ms / 1000.0)

    override fun onCleared() {
        generationSeq += 1
        client.cancel()
        generateJob?.cancel()
        probeJob?.cancel()
        super.onCleared()
    }
}