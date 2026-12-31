package com.reserendipity.fern.core.engine.litertlm

import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.LogSeverity
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import com.reserendipity.fern.core.engine.llama.GenStats
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * LiteRT-LM 对话引擎：封装 Google 官方 `litertlm-android` SDK，加载 `.litertlm` 模型。
 *
 * 与 llama.cpp 路径的差异：
 *  - 对话模板、多轮历史由 SDK 的 [Conversation] 内部维护，调用方直接传本轮用户原文；
 *  - [generate] 阻塞当前线程（放在 Dispatchers.IO），onToken 在原生回调线程回调；
 *  - [cancel] 可从其他线程调用，取消后 [generate] 会以 CancellationException 结束。
 */
class LitertLmEngine(private val cacheDir: File) {

    // generate()/cancel() 会在其他线程读取，必须可见（isLoaded 也会在 UI 线程调用）
    @Volatile
    private var engine: Engine? = null

    @Volatile
    private var conversation: Conversation? = null
    private var systemPrompt: String = ""
    private var maxOutputTokens: Int = DEFAULT_MAX_TOKENS

    @Volatile
    private var loadedPath: String? = null

    @Volatile
    private var loadedPreferGpu: Boolean? = null

    @Volatile
    var actualBackend: String = "CPU"
        private set

    @Volatile
    private var contextTokens: Int = 0

    val isLoaded: Boolean get() = engine != null
    val loadedModelPath: String? get() = loadedPath
    val maxNumTokens: Int get() = contextTokens

    @Synchronized
    fun load(
        path: String,
        nThreads: Int,
        systemPrompt: String = DEFAULT_SYSTEM_PROMPT,
        maxNumTokens: Int = DEFAULT_MAX_NUM_TOKENS,
        preferGpu: Boolean = false,
    ): Result<Unit> {
        return try {
            val f = File(path)
            if (!f.exists() || f.length() == 0L) {
                return Result.failure(IllegalStateException("模型文件不存在或为空：$path"))
            }
            if (engine != null && loadedPath == path && loadedPreferGpu == preferGpu) return Result.success(Unit)

            freeLocked()
            return try {
                loadOnce(path, nThreads, systemPrompt, maxNumTokens, preferGpu)
                Result.success(Unit)
            } catch (t: Throwable) {
                Log.w(TAG, "litertlm load failed (preferGpu=$preferGpu)", t)
                runCatching { freeLocked() }
                if (preferGpu) {
                    // GPU 初始化/编译失败时自动回退 CPU
                    Log.w(TAG, "litertlm GPU load failed, retry with CPU")
                    try {
                        loadOnce(path, nThreads, systemPrompt, maxNumTokens, false)
                        actualBackend = "CPU（GPU 加载失败回退）"
                        Result.success(Unit)
                    } catch (t2: Throwable) {
                        Log.w(TAG, "litertlm CPU fallback failed", t2)
                        runCatching { freeLocked() }
                        Result.failure(t2)
                    }
                } else {
                    Result.failure(t)
                }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "litertlm load failed", t)
            runCatching { freeLocked() }
            Result.failure(t)
        }
    }

    private fun loadOnce(
        path: String,
        nThreads: Int,
        systemPrompt: String,
        maxNumTokens: Int,
        preferGpu: Boolean,
    ) {
        val t0 = SystemClock.elapsedRealtime()
        runCatching { Engine.setNativeMinLogSeverity(LogSeverity.WARNING) }
        cacheDir.mkdirs()
        val cfg = EngineConfig(
            modelPath = path,
            backend = if (preferGpu) Backend.GPU() else Backend.CPU(nThreads.coerceIn(1, 8)),
            maxNumTokens = maxNumTokens,
            cacheDir = cacheDir.absolutePath,
        )
        val eng = Engine(cfg)
        try {
            eng.initialize()
            val conv = createConversation(eng, systemPrompt, maxNumTokens)
            engine = eng
            conversation = conv
        } catch (t: Throwable) {
            // initialize() 成功但 createConversation() 失败时，Engine 的原生资源已分配，
            // 必须显式关闭，否则泄漏（F-05）
            runCatching { eng.close() }.onFailure { Log.w(TAG, "engine close after failed load failed", it) }
            throw t
        }
        this.systemPrompt = systemPrompt
        this.maxOutputTokens = minOf(DEFAULT_MAX_TOKENS, maxNumTokens / 2)
        loadedPath = path
        loadedPreferGpu = preferGpu
        actualBackend = if (preferGpu) "GPU" else "CPU"
        contextTokens = maxNumTokens
        Log.i(TAG, "litertlm model loaded in ${SystemClock.elapsedRealtime() - t0} ms: $path backend=$actualBackend")
    }

    @Synchronized
    fun unload() {
        freeLocked()
    }

    /**
     * 重建 Conversation（同一 Engine 下）。
     * LiteRT-LM 的会话被 [cancel] 中止后会保持 cancelled 状态、后续消息立即失败，
     * 因此取消生成后必须重建；[initialTurns] 为 (role, content) 列表，role 取 "user" / "assistant"，
     * 用来把取消前已完成的对话轮次补回新会话的初始历史。
     */
    @Synchronized
    fun resetConversation(initialTurns: List<Pair<String, String>> = emptyList()) {
        val eng = engine ?: return
        val old = conversation
        val fresh = try {
            createConversation(eng, systemPrompt, contextTokens, initialTurns)
        } catch (t: Throwable) {
            // 重建失败：旧会话已不可继续用，整体卸载避免留下「engine 非空、conversation 为空」的
            // 半加载状态（此后 generate 报「模型未加载」且重进页面会被 isLoaded 误判为已加载）
            Log.w(TAG, "resetConversation failed, unload engine", t)
            freeLocked()
            return
        }
        conversation = fresh
        runCatching { old?.close() }.onFailure { Log.w(TAG, "old conversation close failed", it) }
        Log.d(TAG, "resetConversation: turns=${initialTurns.size}")
    }

    /** 请求中止当前生成（可从其他线程调用）。 */
    fun cancel() {
        runCatching { conversation?.cancelProcess() }
    }

    /**
     * 阻塞式生成一轮回复。Conversation 内部自动带上历史与系统提示词。
     * @throws java.util.concurrent.CancellationException 被 [cancel] 中止时
     */
    fun generate(prompt: String, maxTokens: Int = maxOutputTokens, onToken: (String) -> Unit): GenStats {
        val conv = conversation ?: error("模型未加载")
        val tokensBefore = runCatching { conv.getTokenCount() }.getOrDefault(0)
        val t0 = SystemClock.elapsedRealtime()
        val firstTokenMs = AtomicLong(-1L)
        val pieceCount = AtomicInteger(0)
        val failure = AtomicReference<Throwable?>(null)
        val done = CountDownLatch(1)

        val callback = object : MessageCallback {
            override fun onMessage(message: Message) {
                val piece = extractText(message)
                if (piece.isNotEmpty()) {
                    firstTokenMs.compareAndSet(-1L, SystemClock.elapsedRealtime() - t0)
                    pieceCount.incrementAndGet()
                    onToken(piece)
                }
            }

            override fun onDone() {
                done.countDown()
            }

            override fun onError(throwable: Throwable) {
                failure.set(throwable)
                done.countDown()
            }
        }

        try {
            // 0.19.x 的流式接口名为 sendMessageAsync：JNI 层异步执行，回调在原生线程触发
            conv.sendMessageAsync(
                prompt,
                callback,
                maxOutputToken = maxTokens.coerceIn(16, 4096),
                thinkingConfig = ThinkingConfig(enableThinking = false),
            )
        } catch (t: Throwable) {
            failure.set(t)
            done.countDown()
        }

        // 等待 onDone / onError 收尾（取消时 onError 会带回 CancellationException）
        if (!done.await(10L, TimeUnit.MINUTES)) {
            runCatching { conv.cancelProcess() }
            throw IllegalStateException("LiteRT-LM 生成超时")
        }
        val err = failure.get()
        if (err != null) throw err

        val totalMs = SystemClock.elapsedRealtime() - t0
        val tokensAfter = runCatching { conv.getTokenCount() }.getOrDefault(0)
        // SDK 的 tokenCount 是会话上下文 token 计数，只能拿到一轮结束后的增量；用它减去流式块数近似输入 token
        val delta = (tokensAfter - tokensBefore).coerceAtLeast(0)
        val pieces = pieceCount.get()
        val genTokens = pieces.coerceAtMost(delta)
        val promptTokens = (delta - genTokens).coerceAtLeast(0)
        val ttft = firstTokenMs.get()
        // 解码耗时 = 总耗时 - 首字延迟，避免把预填充时间算进生成速度
        val decodeMs = if (ttft > 0) (totalMs - ttft).coerceAtLeast(1L) else totalMs.coerceAtLeast(1L)
        Log.d(TAG, "generate done: delta=$delta pieces=$pieces ttft=${ttft}ms totalMs=${totalMs}ms decodeMs=$decodeMs")
        return GenStats(
            promptTokens = promptTokens,
            genTokens = genTokens,
            promptMs = if (ttft >= 0) ttft else 0L,
            genMs = decodeMs,
            cancelled = false,
        )
    }

    private fun createConversation(
        eng: Engine,
        systemPrompt: String,
        maxNumTokens: Int,
        initialTurns: List<Pair<String, String>> = emptyList(),
    ): Conversation {
        val initial = initialTurns.mapNotNull { (role, content) ->
            when (role) {
                "user" -> Message.user(content)
                "assistant" -> Message.model(content)
                else -> null
            }
        }
        val cfg = ConversationConfig(
            systemInstruction = Contents.of(systemPrompt),
            initialMessages = initial,
            samplerConfig = SamplerConfig(topK = 40, topP = 0.8, temperature = 0.7, seed = 0),
            maxOutputToken = minOf(DEFAULT_MAX_TOKENS, maxNumTokens / 2),
            thinkingConfig = ThinkingConfig(enableThinking = false),
            automaticToolCalling = false,
            enableResponseFormat = false,
        )
        return eng.createConversation(cfg)
    }

    private fun extractText(message: Message): String {
        val sb = StringBuilder()
        val contents = runCatching { message.contents?.contents }.getOrNull().orEmpty()
        for (c in contents) {
            if (c is Content.Text) sb.append(c.text)
        }
        return sb.toString()
    }

    @Synchronized
    private fun freeLocked() {
        val conv = conversation
        val eng = engine
        conversation = null
        engine = null
        loadedPath = null
        loadedPreferGpu = null
        actualBackend = "CPU"
        contextTokens = 0
        if (conv != null) runCatching { conv.close() }.onFailure { Log.w(TAG, "conv close failed", it) }
        if (eng != null) runCatching { eng.close() }.onFailure { Log.w(TAG, "engine close failed", it) }
    }

    companion object {
        private const val TAG = "LitertLmEngine"

        const val DEFAULT_MAX_NUM_TOKENS = 2048
        const val DEFAULT_MAX_TOKENS = 1024

        const val DEFAULT_SYSTEM_PROMPT =
            "你是 Fern，一个运行在手机本地的 AI 助手。请用简洁、准确、友好的中文回答用户问题；" +
                "不确定的内容要明确说明，不要编造事实。涉及步骤或方案时优先用清晰的要点列出。"
    }
}
