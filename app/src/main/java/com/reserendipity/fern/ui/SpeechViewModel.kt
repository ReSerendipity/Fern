package com.reserendipity.fern.ui

import android.media.MediaPlayer
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.reserendipity.fern.AppContainer
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.device.AudioRecorder
import com.reserendipity.fern.core.engine.speech.AsrResult
import com.reserendipity.fern.core.model.ModelTask
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

data class SpeechUiState(
    val selectedAsrId: String? = null,
    val selectedTtsId: String? = null,
    val asrLoaded: Boolean = false,
    val ttsLoaded: Boolean = false,
    val loadingAsr: Boolean = false,
    val loadingTts: Boolean = false,
    val engineError: String? = null,
    // ASR
    val isTranscribing: Boolean = false,
    val transcript: String = "",
    val transcriptMeta: String = "",
    val recordError: String? = null,
    // TTS
    val ttsText: String = "你好，我是 Fern，一个运行在手机本地的 AI 助手。",
    val ttsSid: Int = 0,
    val ttsSpeed: Float = 1.0f,
    val ttsNumSpeakers: Int = 0,
    val isSynthesizing: Boolean = false,
    val ttsResultInfo: String = "",
    val ttsWavPath: String? = null,
    val ttsError: String? = null,
    val isPlaying: Boolean = false,
    val playbackPosMs: Int = 0,
    val playbackDurMs: Int = 0,
)

class SpeechViewModel(private val container: AppContainer) : ViewModel() {

    val recorder: AudioRecorder = container.audioRecorder

    val installed: StateFlow<List<InstalledModel>> = container.modelStore.installed

    private val _state = MutableStateFlow(SpeechUiState())
    val state: StateFlow<SpeechUiState> = _state.asStateFlow()

    private var asrJob: Job? = null
    private var ttsJob: Job? = null
    private var playJob: Job? = null
    private var player: MediaPlayer? = null

    private var loadedAsrId: String? = null
    private var loadedTtsId: String? = null
    private var screenVisible = false

    @Volatile
    private var releaseSeq = 0

    init {
        viewModelScope.launch {
            container.modelStore.installed.collect { list ->
                val asr = list.filter { it.task == ModelTask.ASR }
                val tts = list.filter { it.task == ModelTask.TTS }
                val cur = _state.value
                val newAsrId = cur.selectedAsrId?.takeIf { id -> asr.any { it.id == id } } ?: asr.firstOrNull()?.id
                val newTtsId = cur.selectedTtsId?.takeIf { id -> tts.any { it.id == id } } ?: tts.firstOrNull()?.id
                if (newAsrId != cur.selectedAsrId || newTtsId != cur.selectedTtsId) {
                    _state.update { it.copy(selectedAsrId = newAsrId, selectedTtsId = newTtsId) }
                }
                if (screenVisible) syncEngines()
            }
        }
    }

    /** 语音页进入：开始按需加载 ASR / TTS 模型 */
    fun onScreenVisible() {
        screenVisible = true
        releaseSeq++
        syncEngines()
    }

    /** 语音页离开：停止录音/播放并释放语音引擎，把内存让给对话模型 */
    fun onScreenHidden() {
        screenVisible = false
        stopPlayback()
        asrJob?.cancel()
        ttsJob?.cancel()
        // 录音停止（内部 join 采集线程）与 speech 引擎释放都可能阻塞，统一放到 IO 线程执行，
        // 并用 releaseSeq 防止"快速返回页面后把刚加载的引擎释放掉"。
        val seq = ++releaseSeq
        viewModelScope.launch(Dispatchers.IO) {
            runCatching { recorder.cancel() }
            if (!screenVisible && seq == releaseSeq) {
                runCatching { container.speechEngine.releaseAll() }
            }
        }
        loadedAsrId = null
        loadedTtsId = null
        _state.update {
            it.copy(
                asrLoaded = false,
                ttsLoaded = false,
                loadingAsr = false,
                loadingTts = false,
                isTranscribing = false,
                isSynthesizing = false,
                isPlaying = false,
            )
        }
    }

    private fun syncEngines() {
        val list = container.modelStore.installed.value
        val s = _state.value
        val asr = list.firstOrNull { it.id == s.selectedAsrId && it.task == ModelTask.ASR }
        val tts = list.firstOrNull { it.id == s.selectedTtsId && it.task == ModelTask.TTS }

        if (asr == null) {
            if (loadedAsrId != null || container.speechEngine.isAsrLoaded) {
                asrJob?.cancel()
                container.speechEngine.releaseAsr()
            }
            loadedAsrId = null
            _state.update { it.copy(asrLoaded = false, loadingAsr = false) }
        } else if (loadedAsrId != asr.id || !container.speechEngine.isAsrLoaded) {
            startLoadAsr(asr)
        }

        if (tts == null) {
            if (loadedTtsId != null || container.speechEngine.isTtsLoaded) {
                ttsJob?.cancel()
                container.speechEngine.releaseTts()
            }
            loadedTtsId = null
            _state.update { it.copy(ttsLoaded = false, loadingTts = false, ttsNumSpeakers = 0) }
        } else if (loadedTtsId != tts.id || !container.speechEngine.isTtsLoaded) {
            startLoadTts(tts)
        }
    }

    private fun startLoadAsr(model: InstalledModel) {
        asrJob?.cancel()
        _state.update { it.copy(loadingAsr = true, asrLoaded = false, engineError = null) }
        val threads = container.deviceCapability.recommendedThreads.coerceIn(2, 4)
        asrJob = viewModelScope.launch {
            val result = withContext(Dispatchers.IO) { container.speechEngine.loadAsr(File(model.dir), threads) }
            if (_state.value.selectedAsrId != model.id) return@launch
            result.onSuccess {
                // 加载期间已离开页面：立即释放，避免 ASR 模型在后台常驻
                if (!screenVisible) {
                    withContext(Dispatchers.IO) { container.speechEngine.releaseAsr() }
                    loadedAsrId = null
                    _state.update { it.copy(loadingAsr = false, asrLoaded = false) }
                    return@launch
                }
                loadedAsrId = model.id
                _state.update { it.copy(loadingAsr = false, asrLoaded = true) }
            }.onFailure { t ->
                loadedAsrId = null
                _state.update {
                    it.copy(loadingAsr = false, asrLoaded = false, engineError = "语音识别模型加载失败：${t.message ?: "未知错误"}")
                }
            }
        }
    }

    private fun startLoadTts(model: InstalledModel) {
        ttsJob?.cancel()
        _state.update { it.copy(loadingTts = true, ttsLoaded = false, engineError = null) }
        val threads = container.deviceCapability.recommendedThreads.coerceIn(2, 4)
        ttsJob = viewModelScope.launch {
            val result = withContext(Dispatchers.IO) {
                container.speechEngine.loadTts(File(model.dir), threads).map { container.speechEngine.ttsNumSpeakers() }
            }
            if (_state.value.selectedTtsId != model.id) return@launch
            result.onSuccess { speakers ->
                // 加载期间已离开页面：立即释放，避免 TTS 模型在后台常驻
                if (!screenVisible) {
                    withContext(Dispatchers.IO) { container.speechEngine.releaseTts() }
                    loadedTtsId = null
                    _state.update { it.copy(loadingTts = false, ttsLoaded = false, ttsNumSpeakers = 0) }
                    return@launch
                }
                loadedTtsId = model.id
                _state.update {
                    it.copy(
                        loadingTts = false,
                        ttsLoaded = true,
                        ttsNumSpeakers = speakers,
                        ttsSid = it.ttsSid.coerceIn(0, (speakers - 1).coerceAtLeast(0)),
                    )
                }
            }.onFailure { t ->
                loadedTtsId = null
                _state.update {
                    it.copy(loadingTts = false, ttsLoaded = false, ttsNumSpeakers = 0, engineError = "语音合成模型加载失败：${t.message ?: "未知错误"}")
                }
            }
        }
    }

    fun selectAsr(id: String) {
        val model = container.modelStore.installed.value.firstOrNull { it.id == id && it.task == ModelTask.ASR } ?: return
        val s = _state.value
        if (s.selectedAsrId == id && (s.asrLoaded || s.loadingAsr)) return
        _state.update { it.copy(selectedAsrId = id) }
        startLoadAsr(model)
    }

    fun selectTts(id: String) {
        val model = container.modelStore.installed.value.firstOrNull { it.id == id && it.task == ModelTask.TTS } ?: return
        val s = _state.value
        if (s.selectedTtsId == id && (s.ttsLoaded || s.loadingTts)) return
        stopPlayback()
        _state.update { it.copy(selectedTtsId = id) }
        startLoadTts(model)
    }

    // ------------------------------------------------------------- ASR 录音转写

    fun startRecording() {
        if (!screenVisible) return
        try {
            recorder.start()
            _state.update { it.copy(recordError = null, transcript = "", transcriptMeta = "") }
        } catch (e: Exception) {
            _state.update { it.copy(recordError = e.message ?: "无法开始录音") }
        }
    }

    fun cancelRecording() {
        // stop()/release 可能阻塞数百毫秒（等采集线程退出），放到 IO 线程执行，主线程立即更新界面
        _state.update { it.copy(recordError = "已取消录音") }
        viewModelScope.launch(Dispatchers.IO) { runCatching { recorder.cancel() } }
    }

    fun stopRecordingAndTranscribe() {
        if (_state.value.isTranscribing) return
        viewModelScope.launch {
            val samples = withContext(Dispatchers.Default) { recorder.stop() }
            // 录音线程遇到持久性读错误（麦克风被占用 / 设备断开）时优先报真实原因，而不是「录音太短」
            val readError = recorder.readError
            if (readError != null && samples.size < AudioRecorder.SAMPLE_RATE / 5) {
                _state.update {
                    it.copy(recordError = "$readError，请检查麦克风后重试", transcript = "", transcriptMeta = "")
                }
                return@launch
            }
            if (samples.size < AudioRecorder.SAMPLE_RATE / 5) {
                _state.update { it.copy(recordError = "录音太短（不足 0.2 秒），请按住说久一点", transcript = "", transcriptMeta = "") }
                return@launch
            }
            if (!container.speechEngine.isAsrLoaded) {
                _state.update {
                    it.copy(
                        recordError = if (_state.value.loadingAsr) "语音识别模型还在加载中，请稍后再试" else "还没有可用的语音识别模型，请先到模型库下载 SenseVoice-Small",
                        transcript = "",
                        transcriptMeta = "",
                    )
                }
                return@launch
            }
            _state.update { it.copy(isTranscribing = true, recordError = null, transcript = "", transcriptMeta = "正在离线识别…") }
            val audioMs = samples.size * 1000L / AudioRecorder.SAMPLE_RATE
            val result = withContext(Dispatchers.IO) {
                runCatching { container.speechEngine.transcribe(samples, AudioRecorder.SAMPLE_RATE) }
            }
            result.onSuccess { res ->
                _state.update {
                    it.copy(
                        isTranscribing = false,
                        transcript = res.text.ifBlank { "（未识别到语音内容）" },
                        transcriptMeta = buildTranscriptMeta(res, audioMs),
                    )
                }
            }.onFailure { t ->
                _state.update {
                    it.copy(isTranscribing = false, recordError = "识别失败：${t.message ?: "未知错误"}", transcript = "", transcriptMeta = "")
                }
            }
        }
    }

    private fun buildTranscriptMeta(res: AsrResult, audioMs: Long): String {
        val langRaw = res.lang.trim()
        val lang = when {
            langRaw.startsWith("zh", true) -> "中文"
            langRaw.startsWith("en", true) -> "英语"
            langRaw.startsWith("ja", true) -> "日语"
            langRaw.startsWith("ko", true) -> "韩语"
            langRaw.startsWith("yue", true) -> "粤语"
            langRaw.equals("nospeech", true) -> "无语音"
            langRaw.isBlank() -> "未知"
            else -> langRaw
        }
        val emoRaw = res.emotion.trim()
        val emotion = when (emoRaw.uppercase(Locale.ROOT)) {
            "NEUTRAL" -> "平静"
            "HAPPY" -> "开心"
            "SAD" -> "悲伤"
            "ANGRY" -> "生气"
            "UNKNOWN", "" -> "未知"
            else -> emoRaw
        }
        val eventRaw = res.event.trim()
        val event = if (eventRaw.isBlank() || eventRaw.equals("Event_UNK", true) || eventRaw.equals("UNKNOWN", true)) "无事件" else eventRaw
        return String.format(
            Locale.US,
            "语种 %s · 情绪 %s · 事件 %s · 音频 %.1fs · 识别耗时 %.2fs",
            lang,
            emotion,
            event,
            audioMs / 1000.0,
            res.elapsedMs / 1000.0,
        )
    }

    // ------------------------------------------------------------- TTS 合成与播放

    fun updateTtsText(text: String) = _state.update { it.copy(ttsText = text) }

    fun setSid(sid: Int) {
        val max = (_state.value.ttsNumSpeakers - 1).coerceAtLeast(0)
        _state.update { it.copy(ttsSid = sid.coerceIn(0, max)) }
    }

    fun setSpeed(speed: Float) = _state.update { it.copy(ttsSpeed = speed.coerceIn(0.5f, 2.0f)) }

    fun synthesizeAndPlay() {
        val s = _state.value
        if (s.isSynthesizing) return
        val text = s.ttsText.trim()
        if (text.isEmpty()) {
            _state.update { it.copy(ttsError = "请输入要合成的内容") }
            return
        }
        if (!s.ttsLoaded) {
            _state.update {
                it.copy(ttsError = if (s.loadingTts) "语音合成模型还在加载中，请稍后再试" else "还没有可用的语音合成模型，请先到模型库下载 MeloTTS 中英 TTS")
            }
            return
        }
        stopPlayback()
        _state.update { it.copy(isSynthesizing = true, ttsError = null, ttsWavPath = null) }
        viewModelScope.launch {
            val outDir = File(container.cacheDir, "tts").apply { mkdirs() }
            // 只保留本次合成产生的唯一 WAV：先删掉全部旧文件，缓存目录不会随使用无限堆积（F-09）
            runCatching {
                outDir.listFiles()?.forEach { it.delete() }
            }
            val out = File(outDir, "fern_tts_${System.currentTimeMillis()}.wav")
            val cur = _state.value
            val result = withContext(Dispatchers.IO) {
                runCatching { container.speechEngine.synthesize(text, cur.ttsSid, cur.ttsSpeed, out) }
            }
            result.onSuccess { res ->
                _state.update {
                    it.copy(
                        isSynthesizing = false,
                        ttsWavPath = res.wavFile.absolutePath,
                        ttsResultInfo = String.format(
                            Locale.US,
                            "已合成 %.2f 秒音频 · 采样率 %d Hz · 耗时 %.2f 秒",
                            res.durationMs / 1000.0,
                            res.sampleRate,
                            res.elapsedMs / 1000.0,
                        ),
                    )
                }
                startPlayback(res.wavFile)
            }.onFailure { t ->
                _state.update { it.copy(isSynthesizing = false, ttsError = "合成失败：${t.message ?: "未知错误"}") }
            }
        }
    }

    fun togglePlayback() {
        val s = _state.value
        if (s.isPlaying) {
            stopPlayback()
        } else {
            val path = s.ttsWavPath ?: return
            viewModelScope.launch {
                val f = File(path)
                // 文件存在性检查放到 IO 线程，避免主线程磁盘访问（F-22）
                val exists = withContext(Dispatchers.IO) { f.exists() }
                if (!exists) {
                    _state.update { it.copy(ttsWavPath = null, ttsError = "音频文件已被清理，请重新合成") }
                    return@launch
                }
                if (!_state.value.isPlaying) startPlayback(f)
            }
        }
    }

    private fun startPlayback(file: File) {
        stopPlaybackInternal()
        try {
            val mp = MediaPlayer()
            mp.setDataSource(file.absolutePath)
            mp.prepare()
            val dur = mp.duration.coerceAtLeast(0)
            mp.setOnCompletionListener {
                _state.update { st -> st.copy(isPlaying = false, playbackPosMs = dur) }
            }
            mp.setOnErrorListener { _, _, _ ->
                _state.update { st -> st.copy(isPlaying = false, ttsError = "音频播放失败") }
                true
            }
            mp.start()
            player = mp
            _state.update { it.copy(isPlaying = true, playbackPosMs = 0, playbackDurMs = dur) }
            playJob?.cancel()
            playJob = viewModelScope.launch {
                while (isActive && player === mp) {
                    val pos = runCatching { mp.currentPosition }.getOrDefault(0)
                    _state.update { it.copy(playbackPosMs = pos.coerceAtLeast(0)) }
                    if (dur > 0 && pos >= dur - 60) break
                    delay(120)
                }
            }
        } catch (t: Throwable) {
            _state.update { it.copy(isPlaying = false, ttsError = "播放失败：${t.message ?: "未知错误"}") }
        }
    }

    fun stopPlayback() {
        stopPlaybackInternal()
        _state.update { it.copy(isPlaying = false, playbackPosMs = 0) }
    }

    private fun stopPlaybackInternal() {
        playJob?.cancel()
        playJob = null
        val p = player
        player = null
        if (p != null) {
            runCatching { if (p.isPlaying) p.stop() }
            runCatching { p.release() }
        }
    }

    override fun onCleared() {
        stopPlaybackInternal()
        // 录音线程 join 与引擎释放都可能阻塞，放到后台线程，避免退出应用时卡主线程
        Thread({
            runCatching { recorder.cancel() }
            runCatching { container.speechEngine.releaseAll() }
        }, "fern-speech-release").start()
        super.onCleared()
    }
}
