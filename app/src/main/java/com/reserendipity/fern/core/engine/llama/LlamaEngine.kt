package com.reserendipity.fern.core.engine.llama

import android.util.Log
import com.reserendipity.fern.engine.llama.LlamaNative
import com.reserendipity.fern.engine.llama.sd.LlamaNativeSd
import org.json.JSONObject
import java.io.File

/** 采样/生成长度参数。 */
data class GenParams(
    val maxTokens: Int = 1024,
    val temperature: Float = 0.7f,
    val topP: Float = 0.8f,
    val topK: Int = 40,
    val repeatPenalty: Float = 1.1f,
)

data class LlamaModelInfo(
    val desc: String,
    val nCtx: Int,
    val nCtxTrain: Int,
    val nVocab: Int,
    val hasTemplate: Boolean,
    /** 实际后端标识：CPU / GPUOpenCL / HTP0（来自原生侧） */
    val backend: String = "",
) {
    val backendDisplay: String
        get() = when {
            backend.startsWith("HTP", ignoreCase = true) -> "Hexagon NPU"
            backend.equals("GPUOpenCL", ignoreCase = true) -> "OpenCL GPU"
            backend.equals("GPU", ignoreCase = true) -> "GPU（OpenCL）"
            backend.isBlank() || backend.equals("CPU", ignoreCase = true) -> "CPU"
            else -> backend
        }
}

/** GGUF 推理后端选项；Auto 在骁龙设备上按 HTP → OpenCL → CPU 逐级尝试并自动回退。 */
enum class GgufBackend(val storageKey: String, val label: String) {
    AUTO("auto", "自动"),
    CPU("cpu", "CPU"),
    OPENCL("opencl", "OpenCL GPU"),
    HTP("htp", "Hexagon NPU"),
    ;

    companion object {
        fun fromKey(key: String?): GgufBackend =
            entries.firstOrNull { it.storageKey == key } ?: AUTO
    }
}

data class GenStats(
    val promptTokens: Int,
    val genTokens: Int,
    val promptMs: Long,
    val genMs: Long,
    val cancelled: Boolean,
    /** 是否因超出上下文预算被原生侧做了兜底截断（正常路径由 Kotlin 侧消息级预裁剪避免） */
    val truncated: Boolean = false,
) {
    val tokensPerSec: Double get() = if (genMs > 0) genTokens * 1000.0 / genMs else 0.0
    val promptTokensPerSec: Double get() = if (promptMs > 0) promptTokens * 1000.0 / promptMs else 0.0
}

data class ChatTurn(val role: String, val content: String)

/** GGUF 后端的尝试顺序（纯策略函数，便于单测与跨平台适配审计）。 */
internal fun ggufBackendPlan(backend: GgufBackend, snapdragonAvailable: Boolean): List<GgufBackend> {
    if (!snapdragonAvailable) return listOf(GgufBackend.CPU)
    return when (backend) {
        GgufBackend.AUTO -> listOf(GgufBackend.HTP, GgufBackend.OPENCL, GgufBackend.CPU)
        GgufBackend.CPU -> listOf(GgufBackend.CPU)
        GgufBackend.OPENCL -> listOf(GgufBackend.OPENCL, GgufBackend.CPU)
        GgufBackend.HTP -> listOf(GgufBackend.HTP, GgufBackend.CPU)
    }
}

/**
 * GGUF 对话引擎：优先使用 Snapdragon 动态运行时（libfern_llama_sd.so，支持
 * CPU / OpenCL GPU / Hexagon NPU），不可用或设备加载失败时回退到静态 CPU 版
 * libfern_llama_cpu.so（llama.cpp，静态编入）。
 * generate() 会阻塞当前线程（放在 Dispatchers.IO），onToken 在生成线程回调。
 *
 * @param snapdragonRuntimeAllowed 设备是否具备 Qualcomm arm64 平台前提；非 Qualcomm 设备直接跳过
 *   Snapdragon 运行时，避免无意义地尝试加载依赖 Adreno / Hexagon 的库，仅使用 CPU 静态库。
 */
class LlamaEngine(private val snapdragonRuntimeAllowed: Boolean = true) {

    private enum class NativeKind { CPU, SD }

    private data class Attempt(
        val kind: NativeKind,
        val device: String,
        val gpuLayers: Int,
        val nUbatch: Int,
    )

    // 原生句柄是永不复用的自增 id（见 llama_jni.cpp 句柄表）；cancel() 可从其他线程读取，必须 @Volatile
    @Volatile
    private var handle: Long = 0L

    @Volatile
    private var nativeKind: NativeKind = NativeKind.CPU
    private var loadedBackendChoice: GgufBackend = GgufBackend.AUTO

    @Volatile
    private var loadedPath: String? = null

    @Volatile
    private var modelInfo: LlamaModelInfo? = null

    val isLoaded: Boolean get() = handle != 0L
    val loadedModelPath: String? get() = loadedPath
    val info: LlamaModelInfo? get() = modelInfo
    val activeNativeLabel: String get() = if (nativeKind == NativeKind.SD) "Snapdragon" else "CPU 静态"

    /** Snapdragon 动态运行时是否可加载（非骁龙设备或缺少厂商库时为 false）。 */
    private val sdAvailable: Boolean by lazy {
        if (!snapdragonRuntimeAllowed) {
            Log.i(TAG, "Snapdragon llama runtime skipped: device is not Qualcomm arm64")
            false
        } else {
            runCatching {
                LlamaNativeSd.backendVersion()
                true
            }.getOrElse {
                Log.i(TAG, "Snapdragon llama runtime unavailable: ${it.message}")
                false
            }
        }
    }

    @Synchronized
    fun load(
        path: String,
        nThreads: Int,
        nCtx: Int = 4096,
        nBatch: Int = 512,
        backend: GgufBackend = GgufBackend.AUTO,
    ): Result<LlamaModelInfo> {
        return try {
            val f = File(path)
            if (!f.exists() || f.length() == 0L) return Result.failure(IllegalStateException("模型文件不存在或为空：$path"))
            if (handle != 0L && loadedPath == path && loadedBackendChoice == backend) {
                return Result.success(modelInfo ?: LlamaModelInfo("", nCtx, 0, 0, false))
            }
            freeLocked()
            val t0 = System.currentTimeMillis()
            val threads = nThreads.coerceIn(1, 8)
            val errors = mutableListOf<String>()
            for (attempt in attemptsFor(backend, nBatch)) {
                val h: Long
                val err: String
                try {
                    when (attempt.kind) {
                        NativeKind.CPU -> {
                            h = LlamaNative.loadModel(path, threads, nCtx, nBatch, attempt.nUbatch, 0, attempt.device)
                            err = runCatching { LlamaNative.lastError() }.getOrDefault("")
                        }
                        NativeKind.SD -> {
                            h = LlamaNativeSd.loadModel(path, threads, nCtx, nBatch, attempt.nUbatch, attempt.gpuLayers, attempt.device)
                            err = runCatching { LlamaNativeSd.lastError() }.getOrDefault("")
                        }
                    }
                } catch (t: Throwable) {
                    val msg = t.message ?: t.javaClass.simpleName
                    errors += "${attempt.device}: $msg"
                    Log.w(TAG, "load attempt ${attempt.device} failed: $msg")
                    continue
                }
                if (h == 0L) {
                    errors += "${attempt.device}: ${err.ifBlank { "llama.cpp 加载模型失败" }}"
                    Log.w(TAG, "load attempt ${attempt.device} returned 0: $err")
                    continue
                }
                handle = h
                nativeKind = attempt.kind
                loadedPath = path
                loadedBackendChoice = backend
                val rawInfo = when (attempt.kind) {
                    NativeKind.CPU -> LlamaNative.modelInfo(h)
                    NativeKind.SD -> LlamaNativeSd.modelInfo(h)
                }
                val parsed = runCatching { parseInfo(rawInfo) }
                    .getOrElse { LlamaModelInfo("", nCtx, 0, 0, false, attempt.device) }
                    .let { if (it.backend.isBlank()) it.copy(backend = attempt.device) else it }
                modelInfo = parsed
                Log.i(
                    TAG,
                    "model loaded in ${System.currentTimeMillis() - t0} ms: ${parsed.desc} backend=${parsed.backend} native=$nativeKind",
                )
                return Result.success(parsed)
            }
            Result.failure(IllegalStateException(errors.joinToString("；").ifBlank { "llama.cpp 加载模型失败" }))
        } catch (t: Throwable) {
            Result.failure(t)
        }
    }

    private fun attemptsFor(backend: GgufBackend, nBatch: Int): List<Attempt> {
        val sdOpenCl = Attempt(NativeKind.SD, "GPUOpenCL", 99, nBatch)
        val sdHtp = Attempt(NativeKind.SD, "HTP0", 99, 1024)
        val cpu = Attempt(NativeKind.CPU, "CPU", 0, nBatch)
        return ggufBackendPlan(backend, sdAvailable).map { planned ->
            when (planned) {
                GgufBackend.CPU -> cpu
                GgufBackend.OPENCL -> sdOpenCl
                GgufBackend.HTP -> sdHtp
                GgufBackend.AUTO -> cpu // plan 不会返回 AUTO；兜底 CPU
            }
        }
    }

    @Synchronized
    fun unload() {
        freeLocked()
    }

    private fun freeLocked() {
        val h = handle
        val kind = nativeKind
        handle = 0L
        nativeKind = NativeKind.CPU
        loadedPath = null
        modelInfo = null
        if (h != 0L) {
            // 先通知进行中的生成取消，再摘除句柄：unload 与 cancel 并发时不会漏掉取消，
            // 已在 native 里的 generate 持有 shared_ptr 会安全读到 cancel 并向 finally 收敛。
            runCatching {
                when (kind) {
                    NativeKind.CPU -> LlamaNative.cancel(h)
                    NativeKind.SD -> LlamaNativeSd.cancel(h)
                }
            }
            runCatching {
                when (kind) {
                    NativeKind.CPU -> LlamaNative.freeModel(h)
                    NativeKind.SD -> LlamaNativeSd.freeModel(h)
                }
            }.onFailure { Log.w(TAG, "freeModel failed", it) }
        }
    }

    /**
     * 用模型自带 chat template 拼 prompt；无模板时原生侧用 ChatML 兜底。
     * MiniCPM5 系列改由 [buildMiniCpm5Prompt] 按官方模板拼装并支持 [disableThinking]；
     * Phi-4-mini 的 GGUF 不含 chat_template 元数据，改由 [buildPhi4MiniPrompt] 按官方模板拼装；
     * 其余模型忽略该参数（Qwen3 的 `/no_think` 由调用方写入系统提示词）。
     */
    fun buildPrompt(messages: List<ChatTurn>, disableThinking: Boolean = false): String {
        val h = handle
        check(h != 0L) { "模型未加载" }
        if (isPhi4Mini()) return buildPhi4MiniPrompt(messages)
        if (isMiniCpm5()) return buildMiniCpm5Prompt(messages, disableThinking)
        val roles = Array(messages.size) { messages[it].role }
        val contents = Array(messages.size) { messages[it].content }
        return when (nativeKind) {
            NativeKind.CPU -> LlamaNative.buildPrompt(h, roles, contents)
            NativeKind.SD -> LlamaNativeSd.buildPrompt(h, roles, contents)
        }
    }

    /**
     * 按「整条消息」粒度裁剪历史，使 system + 历史 + 本轮提问渲染后的 prompt 不超出上下文预算。
     * 只从最旧的历史消息开始整条丢弃（至少保留最后一条，即本轮用户提问），不拆 system 消息，
     * 从而避免原生侧 token 级兜底截断把 chat template 头部切掉。
     */
    fun trimHistory(
        systemPrompt: String,
        history: List<ChatTurn>,
        maxReplyTokens: Int = DEFAULT_MAX_TOKENS,
    ): List<ChatTurn> {
        val nCtx = modelInfo?.nCtx?.takeIf { it > 0 } ?: DEFAULT_CONTEXT
        return trimHistoryForContext(systemPrompt, history, nCtx, maxReplyTokens)
    }

    /** 请求中止当前生成（可从其他线程调用）。 */
    @Synchronized
    fun cancel() {
        val h = handle
        if (h != 0L) {
            runCatching {
                when (nativeKind) {
                    NativeKind.CPU -> LlamaNative.cancel(h)
                    NativeKind.SD -> LlamaNativeSd.cancel(h)
                }
            }
        }
    }

    /**
     * 阻塞式生成。调用前请确保没有并发 generate（UI 层已用单任务保证）。
     */
    fun generate(prompt: String, params: GenParams, onToken: (String) -> Unit): GenStats {
        // 在锁内原子读取句柄/原生类型并复位取消标记：与 cancel()/unload() 串行，
        // 避免「先 cancel/unload 后 generate 清零 cancel」造成的取消丢失或跨原生库调用。
        val (h, kind) = synchronized(this) {
            val active = handle
            check(active != 0L) { "模型未加载" }
            val activeKind = nativeKind
            when (activeKind) {
                NativeKind.CPU -> LlamaNative.resetCancel(active)
                NativeKind.SD -> LlamaNativeSd.resetCancel(active)
            }
            active to activeKind
        }
        val json = when (kind) {
            NativeKind.CPU -> {
                val sink = LlamaNative.TokenSink { bytes -> onToken(String(bytes, Charsets.UTF_8)) }
                LlamaNative.generate(
                    h,
                    prompt,
                    params.maxTokens.coerceIn(16, 8192),
                    params.temperature,
                    params.topP,
                    params.topK.coerceAtLeast(0),
                    params.repeatPenalty,
                    sink,
                )
            }
            NativeKind.SD -> {
                val sink = LlamaNativeSd.TokenSink { bytes -> onToken(String(bytes, Charsets.UTF_8)) }
                LlamaNativeSd.generate(
                    h,
                    prompt,
                    params.maxTokens.coerceIn(16, 8192),
                    params.temperature,
                    params.topP,
                    params.topK.coerceAtLeast(0),
                    params.repeatPenalty,
                    sink,
                )
            }
        }
        return parseStats(json)
    }

    /** Qwen3 系列默认会输出思考过程，本应用在系统提示词里用 /no_think 关闭。 */
    fun isQwen3(): Boolean {
        val info = modelInfo
        val desc = info?.desc.orEmpty()
        val path = loadedPath.orEmpty()
        return desc.contains("Qwen3", ignoreCase = true) || path.contains("qwen3", ignoreCase = true)
    }

    /** MiniCPM5 系列（minicpm5_moe）支持 enable_thinking 模板参数。 */
    fun isMiniCpm5(): Boolean {
        val info = modelInfo
        return isMiniCpm5Model(info?.desc.orEmpty(), loadedPath.orEmpty())
    }

    /** Phi-4-mini 系列 GGUF 缺少 chat_template 元数据，需要手工按官方模板拼 prompt。 */
    fun isPhi4Mini(): Boolean {
        val info = modelInfo
        return isPhi4MiniModel(info?.desc.orEmpty(), loadedPath.orEmpty())
    }

    /** 当前 GGUF 模型是否支持“关闭思考”开关（Qwen3 / MiniCPM5 系列）。 */
    fun supportsThinkingToggle(): Boolean = isQwen3() || isMiniCpm5()

    private fun parseInfo(json: String): LlamaModelInfo {
        val o = JSONObject(json)
        return LlamaModelInfo(
            desc = o.optString("desc"),
            nCtx = o.optInt("nCtx"),
            nCtxTrain = o.optInt("nCtxTrain"),
            nVocab = o.optInt("nVocab"),
            hasTemplate = o.optBoolean("hasTemplate"),
            backend = o.optString("backend"),
        )
    }

    private fun parseStats(json: String): GenStats = try {
        val o = JSONObject(json)
        GenStats(
            promptTokens = o.optInt("promptTokens"),
            genTokens = o.optInt("genTokens"),
            promptMs = o.optLong("promptMs"),
            genMs = o.optLong("genMs"),
            cancelled = o.optBoolean("cancelled"),
            truncated = o.optBoolean("truncated"),
        )
    } catch (_: Exception) {
        GenStats(0, 0, 0, 0, false)
    }

    companion object {
        private const val TAG = "LlamaEngine"

        const val DEFAULT_CONTEXT = 4096
        const val DEFAULT_MAX_TOKENS = 1024

        const val SYSTEM_PROMPT_ZH =
            "你是 Fern，一个运行在手机本地的 AI 助手。请用简洁、准确、友好的中文回答用户问题；" +
                "不确定的内容要明确说明，不要编造事实。涉及步骤或方案时优先用清晰的要点列出。"

        const val SYSTEM_PROMPT_ZH_NO_THINK =
            "你是 Fern，一个运行在手机本地的 AI 助手。请用简洁、准确、友好的中文回答用户问题；" +
                "不确定的内容要明确说明，不要编造事实。涉及步骤或方案时优先用清晰的要点列出。 /no_think"
    }
}
