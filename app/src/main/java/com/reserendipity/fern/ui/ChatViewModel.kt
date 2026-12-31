package com.reserendipity.fern.ui

import android.content.Context
import android.content.SharedPreferences
import android.os.SystemClock
import android.util.Log
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.reserendipity.fern.AppContainer
import com.reserendipity.fern.core.engine.litertlm.LitertLmEngine
import com.reserendipity.fern.core.engine.llama.ChatTurn
import com.reserendipity.fern.core.engine.llama.GenParams
import com.reserendipity.fern.core.engine.llama.GenStats
import com.reserendipity.fern.core.engine.llama.GgufBackend
import com.reserendipity.fern.core.engine.llama.LlamaEngine
import com.reserendipity.fern.core.engine.llama.LlamaModelInfo
import com.reserendipity.fern.core.engine.mnn.MnnEngine
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelMemoryGuard
import com.reserendipity.fern.core.model.ModelTask
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class LoadStatus { IDLE, LOADING, READY, FAILED }

/**
 * 把 Qwen3 等模型输出里的 `<think>…</think>` 思考段和正式回答分开。
 * 返回 (reasoning, visible)。流式未闭合时把剩余部分都当作思考中内容，
 * 并吞掉末尾半截的 "<thi" 之类标签前缀，避免界面上闪现原始标签。
 */
internal fun splitThink(raw: String): Pair<String, String> {
    val open = raw.indexOf("<think>")
    if (open < 0) {
        // MiniCPM5 等模板会把开启的 <think> 放在 prompt 末尾，模型输出里只有结束标签
        val closeOnly = raw.indexOf("</think>")
        if (closeOnly >= 0) {
            return raw.substring(0, closeOnly) to raw.substring(closeOnly + 8)
        }
        val tailStart = raw.lastIndexOf('<')
        if (tailStart >= 0 && tailStart >= raw.length - 8 && "<think>".startsWith(raw.substring(tailStart))) {
            return "" to raw.substring(0, tailStart)
        }
        return "" to raw
    }
    val before = raw.substring(0, open)
    val close = raw.indexOf("</think>", open + 7)
    if (close < 0) return raw.substring(open + 7) to before
    val reasoning = raw.substring(open + 7, close)
    val after = raw.substring(close + 8)
    return reasoning to (before + after)
}

data class ChatMessage(
    val id: Long,
    val role: String,
    val content: String,
    val isStreaming: Boolean = false,
    val stats: GenStats? = null,
    val error: String? = null,
)

data class ChatUiState(
    val modelId: String = "",
    val modelName: String = "",
    val modelPath: String = "",
    val formatId: String = ModelFormat.GGUF.id,
    val loadStatus: LoadStatus = LoadStatus.IDLE,
    val loadError: String? = null,
    val modelInfo: LlamaModelInfo? = null,
    val nThreads: Int = 4,
    val ggufBackend: GgufBackend = GgufBackend.AUTO,
    val litertLmGpu: Boolean = false,
    /** GGUF 是否关闭思考过程（Qwen3 用 /no_think，MiniCPM5 用模板 enable_thinking=false） */
    val ggufDisableThinking: Boolean = true,
    /** 当前已加载的 GGUF 模型是否支持“关闭思考”开关 */
    val thinkingToggleAvailable: Boolean = false,
    val messages: List<ChatMessage> = emptyList(),
    val isGenerating: Boolean = false,
    /** 正在流式输出的助手消息 id；文本在 ChatViewModel.streamingText 中单独更新 */
    val streamingMessageId: Long? = null,
)

class ChatViewModel(private val container: AppContainer) : ViewModel() {

    private val _state = MutableStateFlow(ChatUiState())
    val state: StateFlow<ChatUiState> = _state.asStateFlow()

    /**
     * 流式输出文本单独成流：生成期间只更新这里，避免每 50ms 复制整份 messages 列表
     * 并触发整个会话列表重组。
     */
    private val _streamingText = MutableStateFlow("")
    val streamingText: StateFlow<String> = _streamingText.asStateFlow()

    // SharedPreferences 首次读取/写入涉及磁盘 IO，统一放在 IO 线程加载后再更新状态（F-22）
    private val prefsReady = CompletableDeferred<Unit>()

    @Volatile
    private var prefs: SharedPreferences? = null

    /** 设备是否具备 Qualcomm arm64 平台前提（非 Qualcomm 时 GGUF 的 GPU/NPU 选项会直接回退 CPU） */
    val supportsSnapdragonRuntime: Boolean get() = container.deviceCapability.supportsSnapdragonLlamaRuntime

    /** 设备是否探测到 OpenCL 厂商库（仅用于 UI 提示，真正加载失败时仍由引擎回退 CPU） */
    val supportsOpenCl: Boolean get() = container.deviceCapability.supportsOpenCl
    private var loadJob: Job? = null
    private var genJob: Job? = null
    private var nextId = 1L

    init {
        viewModelScope.launch {
            val saved = withContext(Dispatchers.IO) {
                val sp = container.appContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                prefs = sp
                SavedChatPrefs(
                    ggufBackend = GgufBackend.fromKey(sp.getString(KEY_GGUF_BACKEND, null)),
                    litertLmGpu = sp.getBoolean(KEY_LITERTLM_GPU, false),
                    ggufDisableThinking = sp.getBoolean(KEY_GGUF_DISABLE_THINKING, true),
                )
            }
            _state.update {
                it.copy(
                    ggufBackend = saved.ggufBackend,
                    litertLmGpu = saved.litertLmGpu,
                    ggufDisableThinking = saved.ggufDisableThinking,
                )
            }
            prefsReady.complete(Unit)
        }
    }

    private data class SavedChatPrefs(
        val ggufBackend: GgufBackend,
        val litertLmGpu: Boolean,
        val ggufDisableThinking: Boolean,
    )

    /** 在 IO 线程写入偏好；等待初始化完成，避免首次 getSharedPreferences 落在主线程。 */
    private fun persistPrefs(block: (SharedPreferences.Editor) -> Unit) {
        viewModelScope.launch {
            prefsReady.await()
            withContext(Dispatchers.IO) {
                prefs?.edit()?.also(block)?.apply()
            }
        }
    }

    /** 切换 GGUF 后端；持久化并在当前为 GGUF 模型时自动重新加载。 */
    fun setGgufBackend(backend: GgufBackend) {
        val s = _state.value
        if (s.isGenerating || s.ggufBackend == backend) return
        persistPrefs { it.putString(KEY_GGUF_BACKEND, backend.storageKey) }
        _state.update { it.copy(ggufBackend = backend) }
        val id = s.modelId
        if (s.formatId == ModelFormat.GGUF.id && s.loadStatus == LoadStatus.READY && id.isNotBlank()) {
            _state.update { it.copy(loadStatus = LoadStatus.IDLE, modelInfo = null, messages = emptyList()) }
            reloadAfterBackendChange(id) { container.llamaEngine.unload() }
        }
    }

    /** 切换 LiteRT-LM GPU 开关；持久化并在当前为 LiteRT-LM 模型时自动重新加载。 */
    fun setLitertLmGpu(enabled: Boolean) {
        val s = _state.value
        if (s.isGenerating || s.litertLmGpu == enabled) return
        persistPrefs { it.putBoolean(KEY_LITERTLM_GPU, enabled) }
        _state.update { it.copy(litertLmGpu = enabled) }
        val id = s.modelId
        if (s.formatId == ModelFormat.LITERT_LM.id && s.loadStatus == LoadStatus.READY && id.isNotBlank()) {
            _state.update { it.copy(loadStatus = LoadStatus.IDLE, modelInfo = null, messages = emptyList()) }
            reloadAfterBackendChange(id) { container.litertLmEngine.unload() }
        }
    }

    /**
     * 后端选项变更后的重载：旧引擎的原生上下文释放（mmap 解除 / GPU / DSP 内存回收）耗时，
     * 统一放到 IO 线程完成后再触发 ensureModel，避免阻塞主线程；同时取消旧 loadJob 并保持
     * 「卸载完成 → 再加载」严格串行，防止异步卸载晚于新模型加载的竞态。
     */
    private fun reloadAfterBackendChange(modelId: String, release: () -> Unit) {
        loadJob?.cancel()
        loadJob = viewModelScope.launch {
            withContext(Dispatchers.IO) { runCatching { release() } }
            loadJob = null
            ensureModel(modelId)
        }
    }

    /** 切换 GGUF 非思考模式；持久化并在下一次发送时生效（无需重新加载模型）。 */
    fun setGgufDisableThinking(enabled: Boolean) {
        val s = _state.value
        if (s.isGenerating || s.ggufDisableThinking == enabled) return
        persistPrefs { it.putBoolean(KEY_GGUF_DISABLE_THINKING, enabled) }
        _state.update { it.copy(ggufDisableThinking = enabled) }
    }

    /** 从首页 / 模型库进入对话：加载并切换到指定模型（同一模型不重复加载）。 */
    fun openModel(modelId: String) = ensureModel(modelId)

    /** 进入对话页时调用：按模型格式分流到 llama.cpp（GGUF）、LiteRT-LM（.litertlm）或 MNN（目录模型），同一模型不重复加载。 */
    fun ensureModel(modelId: String) {
        if (!prefsReady.isCompleted) {
            viewModelScope.launch {
                prefsReady.await()
                ensureModel(modelId)
            }
            return
        }
        val cur = _state.value
        if (cur.modelId == modelId && cur.loadStatus == LoadStatus.LOADING) return

        val inst = container.modelStore.installed.value.firstOrNull { it.id == modelId }
        loadJob?.cancel()
        if (inst == null) {
            _state.value = ChatUiState(
                modelId = modelId,
                modelName = modelId,
                loadStatus = LoadStatus.FAILED,
                loadError = "模型未安装或已被删除，请返回模型库重新下载或导入",
                ggufBackend = cur.ggufBackend,
                litertLmGpu = cur.litertLmGpu,
                ggufDisableThinking = cur.ggufDisableThinking,
            )
            return
        }
        val fmt = ModelFormat.entries.firstOrNull { it.id == inst.formatId }
        val supported = fmt == ModelFormat.GGUF || fmt == ModelFormat.LITERT_LM || fmt == ModelFormat.MNN
        if (inst.task != ModelTask.CHAT || !supported) {
            _state.value = ChatUiState(
                modelId = modelId,
                modelName = inst.name,
                loadStatus = LoadStatus.FAILED,
                formatId = inst.formatId,
                loadError = "「${inst.name}」不是可对话模型（当前支持 GGUF、LiteRT-LM 与 MNN；${ModelTask.entries.firstOrNull { it.name == inst.task.name }?.label ?: inst.task.label}），无法在对话页加载",
                ggufBackend = cur.ggufBackend,
                litertLmGpu = cur.litertLmGpu,
                ggufDisableThinking = cur.ggufDisableThinking,
            )
            return
        }
        if (cur.modelId == modelId && cur.loadStatus == LoadStatus.READY) {
            val stillLoaded = when (fmt) {
                ModelFormat.LITERT_LM -> container.litertLmEngine.isLoaded && container.litertLmEngine.loadedModelPath == inst.entryFile
                ModelFormat.MNN -> container.mnnEngine.isLoaded && container.mnnEngine.loadedModelPath == inst.entryFile
                else -> container.llamaEngine.isLoaded && container.llamaEngine.loadedModelPath == inst.entryFile
            }
            if (stillLoaded) return
        }

        val threads = container.deviceCapability.recommendedThreads
        _state.value = ChatUiState(
            modelId = modelId, modelName = inst.name, modelPath = inst.entryFile,
            formatId = inst.formatId, loadStatus = LoadStatus.LOADING, nThreads = threads,
            ggufBackend = cur.ggufBackend, litertLmGpu = cur.litertLmGpu,
            ggufDisableThinking = cur.ggufDisableThinking,
        )
        loadJob = viewModelScope.launch {
            stopGenerationAndWait()
            var memoryError: String? = null
            val result: Result<LlamaModelInfo>? = withContext(Dispatchers.IO) {
                container.llamaEngine.unload()
                container.litertLmEngine.unload()
                container.mnnEngine.unload()
                // 必须先卸载旧引擎再检查内存：刚 unload() 后系统回收 DSP/GPU 内存需要时间，
                // awaitLoadError 会短暂重试，避免切换模型或后端时被瞬时低可用内存误拦。
                val error = ModelMemoryGuard.awaitLoadError(
                    modelSizeBytes = inst.sizeBytes,
                    formatId = inst.formatId,
                ) { ModelMemoryGuard.readAvailableBytes(container.appContext) }
                if (error != null) {
                    memoryError = error
                    null
                } else {
                    when (fmt) {
                        ModelFormat.LITERT_LM -> container.litertLmEngine.load(
                            path = inst.entryFile,
                            nThreads = threads,
                            systemPrompt = LitertLmEngine.DEFAULT_SYSTEM_PROMPT,
                            maxNumTokens = LitertLmEngine.DEFAULT_MAX_NUM_TOKENS,
                            preferGpu = cur.litertLmGpu,
                        ).map {
                            LlamaModelInfo(
                                desc = "LiteRT-LM 运行时 · ${inst.summary}",
                                nCtx = container.litertLmEngine.maxNumTokens,
                                nCtxTrain = 0,
                                nVocab = 0,
                                hasTemplate = true,
                                backend = container.litertLmEngine.actualBackend,
                            )
                        }
                        ModelFormat.MNN -> container.mnnEngine.load(
                            configPath = inst.entryFile,
                            nThreads = threads,
                            maxTokens = MnnEngine.DEFAULT_MAX_TOKENS,
                        ).map {
                            LlamaModelInfo(
                                desc = "MNN 3.6.2 运行时 · ${inst.summary}",
                                nCtx = it.nCtx,
                                nCtxTrain = 0,
                                nVocab = 0,
                                hasTemplate = true,
                            )
                        }
                        else -> container.llamaEngine.load(
                            path = inst.entryFile,
                            nThreads = threads,
                            nCtx = LlamaEngine.DEFAULT_CONTEXT,
                            nBatch = 512,
                            backend = cur.ggufBackend,
                        )
                    }
                }
            }
            val now = _state.value
            if (now.modelId != modelId || now.loadStatus != LoadStatus.LOADING) return@launch
            if (result == null) {
                _state.update { st ->
                    if (st.modelId != modelId) {
                        st
                    } else {
                        st.copy(
                            loadStatus = LoadStatus.FAILED,
                            loadError = memoryError ?: "可用内存不足，请关闭后台应用或换用更小的模型后重试",
                        )
                    }
                }
                return@launch
            }
            result.onSuccess { info ->
                _state.update { st ->
                    if (st.modelId != modelId) {
                        st
                    } else {
                        st.copy(
                            loadStatus = LoadStatus.READY,
                            modelInfo = info,
                            loadError = null,
                            thinkingToggleAvailable = fmt == ModelFormat.GGUF && container.llamaEngine.supportsThinkingToggle(),
                            messages = listOf(ChatMessage(0, "assistant", welcomeText(inst.name, info))),
                        )
                    }
                }
            }.onFailure { t ->
                _state.update { st ->
                    if (st.modelId != modelId) {
                        st
                    } else {
                        st.copy(
                            loadStatus = LoadStatus.FAILED,
                            loadError = describeLoadError(t),
                        )
                    }
                }
            }
        }
    }

    private fun describeLoadError(t: Throwable): String = t.toUserMessage()

    /** 发送一条用户消息并流式生成回复。 */
    fun send(text: String) {
        val trimmed = text.trim()
        val s = _state.value
        if (trimmed.isEmpty() || s.isGenerating || s.loadStatus != LoadStatus.READY) return
        if (genJob?.isActive == true) return

        val userId = nextId++
        val assistantId = nextId++
        val userMsg = ChatMessage(userId, "user", trimmed)
        val assistantMsg = ChatMessage(assistantId, "assistant", "", isStreaming = true)
        val base = s.messages
        _streamingText.value = ""
        _state.update {
            it.copy(
                messages = it.messages + userMsg + assistantMsg,
                isGenerating = true,
                streamingMessageId = assistantId,
            )
        }

        val isLiteRt = s.formatId == ModelFormat.LITERT_LM.id
        val isMnn = s.formatId == ModelFormat.MNN.id
        val history = (base + userMsg)
            .filter { it.id > 0 && !it.isStreaming && it.error == null && it.content.isNotBlank() }
            .takeLast(MAX_HISTORY_MESSAGES)
            .map { ChatTurn(it.role, it.content) }

        genJob = viewModelScope.launch {
            val acc = StringBuilder()
            var lastEmit = 0L
            val onPiece: (String) -> Unit = { piece ->
                acc.append(piece)
                val now = SystemClock.elapsedRealtime()
                if (now - lastEmit >= 50L) {
                    lastEmit = now
                    _streamingText.value = acc.toString()
                }
            }
            try {
                val stats = withContext(Dispatchers.IO) {
                    when {
                        isLiteRt -> {
                            // SDK 的 Conversation 内部维护多轮历史与系统提示词，这里只传本轮用户原文
                            container.litertLmEngine.generate(
                                prompt = trimmed,
                                maxTokens = LlamaEngine.DEFAULT_MAX_TOKENS,
                                onToken = onPiece,
                            )
                        }
                        isMnn -> {
                            // MNN 每轮接收整段历史（system + 已完成轮次 + 本轮提问），由模型自带 chat template 渲染
                            val turns = buildList {
                                add(ChatTurn("system", LitertLmEngine.DEFAULT_SYSTEM_PROMPT))
                                addAll(history)
                            }
                            container.mnnEngine.generate(
                                history = turns,
                                maxTokens = MnnEngine.DEFAULT_MAX_TOKENS,
                                onToken = onPiece,
                            )
                        }
                        else -> {
                            val sys = if (container.llamaEngine.isQwen3() && s.ggufDisableThinking) {
                                LlamaEngine.SYSTEM_PROMPT_ZH_NO_THINK
                            } else {
                                LlamaEngine.SYSTEM_PROMPT_ZH
                            }
                            // 按「整条消息」粒度先裁剪历史，避免原生侧 token 级兜底截断切掉 chat template 头
                            val trimmedHistory = container.llamaEngine.trimHistory(sys, history)
                            if (trimmedHistory.size < history.size) {
                                Log.i("ChatViewModel", "history trimmed for context: ${history.size} -> ${trimmedHistory.size}")
                            }
                            val turns = buildList {
                                add(ChatTurn("system", sys))
                                addAll(trimmedHistory)
                            }
                            val prompt = container.llamaEngine.buildPrompt(turns, disableThinking = s.ggufDisableThinking)
                            container.llamaEngine.generate(prompt, GenParams(maxTokens = LlamaEngine.DEFAULT_MAX_TOKENS), onPiece)
                        }
                    }
                }
                finalizeMessage(assistantId, acc.toString(), stats, null, stopped = stats.cancelled)
            } catch (e: CancellationException) {
                // 协程已被 cancel，恢复点会立刻再抛 CancellationException，
                // 所以「重建会话 + 收尾状态」必须整体放在 NonCancellable 里执行。
                withContext(NonCancellable) {
                    if (isLiteRt) {
                        // LiteRT-LM 的 Conversation 被 cancelProcess 中止后一直处于 cancelled 状态，
                        // 必须重建会话才能继续对话；把取消前已完成的轮次 + 已输出的半截回复补进新会话。
                        val partial = acc.toString().trim()
                        val turns = history.map { it.role to it.content }.toMutableList<Pair<String, String>>()
                        if (partial.isNotEmpty()) turns += "assistant" to partial
                        withContext(Dispatchers.IO) {
                            runCatching { container.litertLmEngine.resetConversation(turns) }
                                .onFailure { Log.w("ChatViewModel", "litertlm reset after cancel failed", it) }
                        }
                    }
                    finalizeMessage(assistantId, acc.toString(), null, null, stopped = true)
                }
            } catch (t: Throwable) {
                finalizeMessage(assistantId, acc.toString(), null, t.message ?: "生成失败", stopped = false)
            } finally {
                _state.update { it.copy(isGenerating = false) }
            }
        }
    }

    /** 停止当前生成（保留已输出的部分内容）。 */
    fun stopGenerating() {
        if (!_state.value.isGenerating) return
        runCatching { container.llamaEngine.cancel() }
        runCatching { container.litertLmEngine.cancel() }
        runCatching { container.mnnEngine.cancel() }
        genJob?.cancel()
    }

    /** 清空对话（生成中不可清空）。LiteRT-LM 需要重建 Conversation，MNN 需要 reset 原生上下文。 */
    fun clearChat() {
        val s = _state.value
        if (s.isGenerating || s.loadStatus != LoadStatus.READY) return
        if (s.formatId == ModelFormat.LITERT_LM.id || s.formatId == ModelFormat.MNN.id) {
            val info = s.modelInfo
            viewModelScope.launch {
                withContext(Dispatchers.IO) {
                    if (s.formatId == ModelFormat.LITERT_LM.id) {
                        runCatching { container.litertLmEngine.resetConversation() }
                    } else {
                        runCatching { container.mnnEngine.reset() }
                    }
                }
                _state.update { st ->
                    st.copy(messages = if (info != null) listOf(ChatMessage(0, "assistant", welcomeText(st.modelName, info))) else emptyList())
                }
            }
            return
        }
        val info = s.modelInfo
        _state.update { st ->
            st.copy(messages = if (info != null) listOf(ChatMessage(0, "assistant", welcomeText(st.modelName, info))) else emptyList())
        }
    }

    /** 手动卸载模型，释放内存。 */
    fun unloadModel() {
        val s = _state.value
        if (s.isGenerating) stopGenerating()
        viewModelScope.launch {
            stopGenerationAndWait()
            withContext(Dispatchers.IO) {
                container.llamaEngine.unload()
                container.litertLmEngine.unload()
                container.mnnEngine.unload()
            }
            _state.update { it.copy(loadStatus = LoadStatus.IDLE, modelInfo = null, messages = emptyList(), loadError = null) }
        }
    }

    /** 加载失败后重试（重置为 IDLE 后重新 ensureModel）。 */
    fun retryLoad() {
        val id = _state.value.modelId
        if (id.isBlank()) return
        _state.update { it.copy(loadStatus = LoadStatus.IDLE, loadError = null) }
        ensureModel(id)
    }

    private suspend fun stopGenerationAndWait() {
        val job = genJob
        if (job != null && job.isActive) {
            runCatching { container.llamaEngine.cancel() }
            runCatching { container.litertLmEngine.cancel() }
            runCatching { container.mnnEngine.cancel() }
            job.cancel()
            runCatching { job.join() }
        }
        genJob = null
    }

    private fun finalizeMessage(
        id: Long,
        raw: String,
        stats: GenStats?,
        error: String?,
        stopped: Boolean,
    ) {
        val (reasoning, visibleRaw) = splitThink(raw)
        val visible = visibleRaw.trim()
        val reasoningText = reasoning.trim()
        val finalContent = when {
            visible.isNotEmpty() -> visible
            reasoningText.isNotEmpty() -> reasoningText
            stopped -> "（已停止生成）"
            error != null -> ""
            else -> "（模型没有输出内容）"
        }
        _state.update { st ->
            st.copy(
                messages = st.messages.map { m ->
                    if (m.id != id) {
                        m
                    } else {
                        m.copy(content = finalContent, isStreaming = false, stats = stats, error = error)
                    }
                },
                streamingMessageId = null,
            )
        }
        _streamingText.value = ""
    }

    private fun welcomeText(name: String, info: LlamaModelInfo): String {
        val desc = info.desc.trim()
        return buildString {
            append("你好，我是 Fern。模型「").append(name).append("」已加载到本机，可以开始对话了。")
            val backend = info.backendDisplay
            if (backend.isNotBlank() && backend != "CPU") append("\n运行后端：").append(backend)
            if (desc.isNotEmpty()) append("\n模型信息：").append(desc)
        }
    }

    override fun onCleared() {
        // 取消与卸载 GB 级模型可能耗时，放到后台线程，避免退出应用时阻塞主线程
        Thread({
            runCatching { container.llamaEngine.cancel() }
            runCatching { container.litertLmEngine.cancel() }
            runCatching { container.mnnEngine.cancel() }
            runCatching { container.llamaEngine.unload() }
            runCatching { container.litertLmEngine.unload() }
            runCatching { container.mnnEngine.unload() }
        }, "fern-chat-release").start()
        super.onCleared()
    }

    companion object {
        /** 上下文里最多带入的历史消息条数（不含当前提问与系统提示词） */
        private const val MAX_HISTORY_MESSAGES = 12
        private const val PREFS_NAME = "fern_chat_prefs"
        private const val KEY_GGUF_BACKEND = "gguf_backend"
        private const val KEY_LITERTLM_GPU = "litertlm_gpu"
        private const val KEY_GGUF_DISABLE_THINKING = "gguf_disable_thinking"
    }
}
