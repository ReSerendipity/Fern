package com.reserendipity.fern.core.engine.llama

import android.util.Log
import com.reserendipity.fern.engine.llama.LlamaNative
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
)

data class GenStats(
    val promptTokens: Int,
    val genTokens: Int,
    val promptMs: Long,
    val genMs: Long,
    val cancelled: Boolean,
) {
    val tokensPerSec: Double get() = if (genMs > 0) genTokens * 1000.0 / genMs else 0.0
    val promptTokensPerSec: Double get() = if (promptMs > 0) promptTokens * 1000.0 / promptMs else 0.0
}

data class ChatTurn(val role: String, val content: String)

/**
 * GGUF 对话引擎：薄封装 libfern_llama.so（llama.cpp，静态编入）。
 * generate() 会阻塞当前线程（放在 Dispatchers.IO），onToken 在生成线程回调。
 */
class LlamaEngine {

    private var handle: Long = 0L

    @Volatile
    private var loadedPath: String? = null

    @Volatile
    private var modelInfo: LlamaModelInfo? = null

    val isLoaded: Boolean get() = handle != 0L
    val loadedModelPath: String? get() = loadedPath
    val info: LlamaModelInfo? get() = modelInfo

    @Synchronized
    fun load(path: String, nThreads: Int, nCtx: Int = 4096, nBatch: Int = 512, gpuLayers: Int = 0): Result<LlamaModelInfo> {
        return try {
            val f = File(path)
            if (!f.exists() || f.length() == 0L) return Result.failure(IllegalStateException("模型文件不存在或为空：$path"))
            if (handle != 0L && loadedPath == path) {
                return Result.success(modelInfo ?: LlamaModelInfo("", nCtx, 0, 0, false))
            }
            freeLocked()
            val t0 = System.currentTimeMillis()
            val h = LlamaNative.loadModel(path, nThreads.coerceIn(1, 8), nCtx, nBatch, gpuLayers)
            if (h == 0L) {
                val err = runCatching { LlamaNative.lastError() }.getOrDefault("")
                return Result.failure(IllegalStateException(err.ifBlank { "llama.cpp 加载模型失败" }))
            }
            handle = h
            loadedPath = path
            val parsed = runCatching { parseInfo(LlamaNative.modelInfo(h)) }
                .getOrElse { LlamaModelInfo("", nCtx, 0, 0, false) }
            modelInfo = parsed
            Log.i(TAG, "model loaded in ${System.currentTimeMillis() - t0} ms: ${parsed.desc}")
            Result.success(parsed)
        } catch (t: Throwable) {
            Result.failure(t)
        }
    }

    @Synchronized
    fun unload() {
        freeLocked()
    }

    private fun freeLocked() {
        val h = handle
        handle = 0L
        loadedPath = null
        modelInfo = null
        if (h != 0L) {
            runCatching { LlamaNative.freeModel(h) }
                .onFailure { Log.w(TAG, "freeModel failed", it) }
        }
    }

    /** 用模型自带 chat template 拼 prompt；无模板时原生侧用 ChatML 兜底。 */
    fun buildPrompt(messages: List<ChatTurn>): String {
        val h = handle
        check(h != 0L) { "模型未加载" }
        val roles = Array(messages.size) { messages[it].role }
        val contents = Array(messages.size) { messages[it].content }
        return LlamaNative.buildPrompt(h, roles, contents)
    }

    /** 请求中止当前生成（可从其他线程调用）。 */
    fun cancel() {
        val h = handle
        if (h != 0L) runCatching { LlamaNative.cancel(h) }
    }

    /**
     * 阻塞式生成。调用前请确保没有并发 generate（UI 层已用单任务保证）。
     */
    fun generate(prompt: String, params: GenParams, onToken: (String) -> Unit): GenStats {
        val h = handle
        check(h != 0L) { "模型未加载" }
        val sink = LlamaNative.TokenSink { bytes -> onToken(String(bytes, Charsets.UTF_8)) }
        val json = LlamaNative.generate(
            h, prompt, params.maxTokens.coerceIn(16, 8192),
            params.temperature, params.topP, params.topK.coerceAtLeast(0), params.repeatPenalty, sink,
        )
        return parseStats(json)
    }

    /** Qwen3 系列默认会输出思考过程，本应用在系统提示词里用 /no_think 关闭。 */
    fun isQwen3(): Boolean {
        val info = modelInfo
        val desc = info?.desc.orEmpty()
        val path = loadedPath.orEmpty()
        return desc.contains("Qwen3", ignoreCase = true) || path.contains("qwen3", ignoreCase = true)
    }

    private fun parseInfo(json: String): LlamaModelInfo {
        val o = JSONObject(json)
        return LlamaModelInfo(
            desc = o.optString("desc"),
            nCtx = o.optInt("nCtx"),
            nCtxTrain = o.optInt("nCtxTrain"),
            nVocab = o.optInt("nVocab"),
            hasTemplate = o.optBoolean("hasTemplate"),
        )
    }

    private fun parseStats(json: String): GenStats {
        return try {
            val o = JSONObject(json)
            GenStats(
                promptTokens = o.optInt("promptTokens"),
                genTokens = o.optInt("genTokens"),
                promptMs = o.optLong("promptMs"),
                genMs = o.optLong("genMs"),
                cancelled = o.optBoolean("cancelled"),
            )
        } catch (_: Exception) {
            GenStats(0, 0, 0, 0, false)
        }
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