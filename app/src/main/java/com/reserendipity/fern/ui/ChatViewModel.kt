package com.reserendipity.fern.ui

import android.content.Context
import android.os.SystemClock
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.reserendipity.fern.AppContainer
import com.reserendipity.fern.core.engine.llama.ChatTurn
import com.reserendipity.fern.core.engine.llama.GenParams
import com.reserendipity.fern.core.engine.llama.GenStats
import com.reserendipity.fern.core.engine.llama.LlamaEngine
import com.reserendipity.fern.core.engine.llama.LlamaModelInfo
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelTask
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class LoadStatus { IDLE, LOADING, READY, FAILED, NO_MODEL }

/**
 * 把 Qwen3 等模型输出里的 `<think>…</think>` 思考段和正式回答分开。
 * 返回 (reasoning, visible)。流式未闭合时把剩余部分都当作思考中内容，
 * 并吞掉末尾半截的 "<thi" 之类标签前缀，避免界面上闪现原始标签。
 */
internal fun splitThink(raw: String): Pair<String, String> {
    val open = raw.indexOf("<think>")
    if (open < 0) {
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
    val loadStatus: LoadStatus = LoadStatus.IDLE,
    val loadError: String? = null,
    val modelInfo: LlamaModelInfo? = null,
    val nThreads: Int = 4,
    val messages: List<ChatMessage> = emptyList(),
    val isGenerating: Boolean = false,
)

class ChatViewModel(private val container: AppContainer) : ViewModel() {

    private val _state = MutableStateFlow(ChatUiState())
    val state: StateFlow<ChatUiState> = _state.asStateFlow()

    private var loadJob: Job? = null
    private var genJob: Job? = null
    private var nextId = 1L
    private val prefs = container.appContext.getSharedPreferences("fern_chat", Context.MODE_PRIVATE)

    /** 从首页 / 模型库进入对话：直接加载并切换到指定模型。 */
    fun openModel(modelId: String) = ensureModel(modelId)

    /**
     * 进入「对话」Tab 时调用：当前模型仍有效就保持不变；否则依次回退到上次使用的模型、
     * 第一个已安装的 GGUF 对话模型；一个都没有时进入 NO_MODEL 空态。
     */
    fun ensureDefaultModel() {
        val chatModels = container.modelStore.installed.value
            .filter { it.task == ModelTask.CHAT && it.formatId == ModelFormat.GGUF.id }
        val cur = _state.value
        if (chatModels.isEmpty()) {
            loadJob?.cancel()
            val hadModel = cur.modelId.isNotBlank()
            _state.value = ChatUiState(loadStatus = LoadStatus.NO_MODEL)
            if (hadModel) {
                viewModelScope.launch {
                    stopGenerationAndWait()
                    withContext(Dispatchers.IO) { container.llamaEngine.unload() }
                }
            }
            return
        }
        if (cur.modelId.isNotBlank() && cur.loadStatus != LoadStatus.NO_MODEL && chatModels.any { it.id == cur.modelId }) return
        val last = prefs.getString(KEY_LAST_MODEL, null)
        val pick = chatModels.firstOrNull { it.id == last }?.id ?: chatModels.first().id
        ensureModel(pick)
    }

    /** 进入对话页时调用：确保该模型已加载到 llama.cpp（同一模型不重复加载）。 */
    fun ensureModel(modelId: String) {
        val cur = _state.value
        val eng = container.llamaEngine
        if (cur.modelId == modelId && cur.loadStatus == LoadStatus.LOADING) return
        if (cur.modelId == modelId && cur.loadStatus == LoadStatus.READY && eng.isLoaded && eng.loadedModelPath != null) return

        val inst = container.modelStore.installed.value.firstOrNull { it.id == modelId }
        loadJob?.cancel()
        if (inst == null) {
            _state.value = ChatUiState(
                modelId = modelId, modelName = modelId, loadStatus = LoadStatus.FAILED,
                loadError = "模型未安装或已被删除，请返回模型库重新下载或导入",
            )
            return
        }
        if (inst.task != ModelTask.CHAT || inst.formatId != ModelFormat.GGUF.id) {
            _state.value = ChatUiState(
                modelId = modelId, modelName = inst.name, loadStatus = LoadStatus.FAILED,
                loadError = "「${inst.name}」不是 GGUF 对话模型（${ModelTask.entries.firstOrNull { it.name == inst.task.name }?.label ?: inst.task.label}），无法在对话页加载",
            )
            return
        }

        val threads = container.deviceCapability.recommendedThreads
        _state.value = ChatUiState(
            modelId = modelId, modelName = inst.name, modelPath = inst.entryFile,
            loadStatus = LoadStatus.LOADING, nThreads = threads,
        )
        loadJob = viewModelScope.launch {
            stopGenerationAndWait()
            val result = withContext(Dispatchers.IO) {
                container.llamaEngine.unload()
                container.llamaEngine.load(inst.entryFile, threads, LlamaEngine.DEFAULT_CONTEXT, 512)
            }
            val now = _state.value
            if (now.modelId != modelId || now.loadStatus != LoadStatus.LOADING) return@launch
            result.onSuccess { info ->
                prefs.edit().putString(KEY_LAST_MODEL, modelId).apply()
                _state.update { st ->
                    if (st.modelId != modelId) st else st.copy(
                        loadStatus = LoadStatus.READY,
                        modelInfo = info,
                        loadError = null,
                        messages = listOf(ChatMessage(0, "assistant", welcomeText(inst.name, info))),
                    )
                }
            }.onFailure { t ->
                _state.update { st ->
                    if (st.modelId != modelId) st else st.copy(
                        loadStatus = LoadStatus.FAILED,
                        loadError = t.message ?: "模型加载失败",
                    )
                }
            }
        }
    }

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
        _state.update { it.copy(messages = it.messages + userMsg + assistantMsg, isGenerating = true) }

        val history = (base + userMsg)
            .filter { it.id > 0 && !it.isStreaming && it.error == null && it.content.isNotBlank() }
            .takeLast(MAX_HISTORY_MESSAGES)
            .map { ChatTurn(it.role, it.content) }

        genJob = viewModelScope.launch {
            val acc = StringBuilder()
            var lastEmit = 0L
            try {
                val turns = buildList {
                    val sys = if (container.llamaEngine.isQwen3()) LlamaEngine.SYSTEM_PROMPT_ZH_NO_THINK else LlamaEngine.SYSTEM_PROMPT_ZH
                    add(ChatTurn("system", sys))
                    addAll(history)
                }
                val stats = withContext(Dispatchers.IO) {
                    val prompt = container.llamaEngine.buildPrompt(turns)
                    container.llamaEngine.generate(prompt, GenParams(maxTokens = LlamaEngine.DEFAULT_MAX_TOKENS)) { piece ->
                        acc.append(piece)
                        val now = SystemClock.elapsedRealtime()
                        if (now - lastEmit >= 50L) {
                            lastEmit = now
                            val snapshot = acc.toString()
                            _state.update { st ->
                                st.copy(messages = st.messages.map { m -> if (m.id == assistantId) m.copy(content = snapshot) else m })
                            }
                        }
                    }
                }
                finalizeMessage(assistantId, acc.toString(), stats, null, stopped = stats.cancelled)
            } catch (e: CancellationException) {
                finalizeMessage(assistantId, acc.toString(), null, null, stopped = true)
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
        genJob?.cancel()
    }

    /** 清空对话（生成中不可清空）。 */
    fun clearChat() {
        val s = _state.value
        if (s.isGenerating || s.loadStatus != LoadStatus.READY) return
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
            withContext(Dispatchers.IO) { container.llamaEngine.unload() }
            _state.update { it.copy(loadStatus = LoadStatus.IDLE, modelInfo = null, messages = emptyList(), loadError = null) }
        }
    }

    /** 加载失败后重试（重置为 IDLE 后重新 ensureModel）。 */
    fun retryLoad() {
        val id = _state.value.modelId
        if (id.isBlank()) {
            ensureDefaultModel()
            return
        }
        _state.update { it.copy(loadStatus = LoadStatus.IDLE, loadError = null) }
        ensureModel(id)
    }

    private suspend fun stopGenerationAndWait() {
        val job = genJob
        if (job != null && job.isActive) {
            runCatching { container.llamaEngine.cancel() }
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
            st.copy(messages = st.messages.map { m ->
                if (m.id != id) m
                else m.copy(content = finalContent, isStreaming = false, stats = stats, error = error)
            })
        }
    }

    private fun welcomeText(name: String, info: LlamaModelInfo): String {
        val desc = info.desc.trim()
        return buildString {
            append("你好，我是 Fern。模型「").append(name).append("」已加载到本机，可以开始对话了。")
            if (desc.isNotEmpty()) append("\n模型信息：").append(desc)
        }
    }

    override fun onCleared() {
        runCatching { container.llamaEngine.cancel() }
        runCatching { container.llamaEngine.unload() }
        super.onCleared()
    }

    companion object {
        /** 上下文里最多带入的历史消息条数（不含当前提问与系统提示词） */
        private const val MAX_HISTORY_MESSAGES = 12
        private const val KEY_LAST_MODEL = "last_model_id"
    }
}