package com.reserendipity.fern.core.engine.mnn

import android.os.SystemClock
import android.util.Log
import com.reserendipity.fern.core.engine.llama.ChatTurn
import com.reserendipity.fern.core.engine.llama.GenStats
import com.reserendipity.fern.core.engine.llama.LlamaModelInfo
import com.reserendipity.fern.engine.mnn.MnnNative
import org.json.JSONObject
import java.io.File

/**
 * MNN 对话引擎：薄封装 libfern_mnn_jni.so（链接 MNN 3.6.2 官方 prebuilt libllm.so）。
 *
 * 与 GGUF 路径的差异：
 *  - MNN 对话模型是目录：入口为 config.json，另需 llm.mnn / llm.mnn.weight / tokenizer.mtok / llm_config.json；
 *  - 每轮把整段历史（system + user/assistant）作为 ChatMessages 传入，由 MNN 用模型自带 chat template 渲染；
 *    原生侧固定 reuse_kv=false，每轮都是无状态全量预填充，取消/清空后不会留下脏 KV；
 *  - generate() 阻塞当前线程（放在 Dispatchers.IO），onToken 在生成线程回调；
 *  - cancel() 可从其他线程调用，MNN 解码循环会在当前 token 后退出，generate() 返回 cancelled=true 的统计。
 */
class MnnEngine {

    // 原生句柄是永不复用的自增 id（mnn_jni.cpp 句柄表）；cancel() 可从其他线程读取，必须 @Volatile
    @Volatile
    private var handle: Long = 0L

    @Volatile
    private var loadedPath: String? = null

    @Volatile
    private var info: LlamaModelInfo? = null

    @Volatile
    private var maxNewTokens: Int = DEFAULT_MAX_TOKENS

    val isLoaded: Boolean get() = handle != 0L
    val loadedModelPath: String? get() = loadedPath

    /**
     * 加载 MNN 目录模型。[configPath] 为模型目录下 config.json 的绝对路径。
     * 加载前会校验同目录的必需文件，并把线程数 / 生成长度 / 关闭思考模式写入配置覆盖项。
     */
    @Synchronized
    fun load(
        configPath: String,
        nThreads: Int,
        maxTokens: Int = DEFAULT_MAX_TOKENS,
        preferOpenCl: Boolean = false,
    ): Result<LlamaModelInfo> {
        return try {
            val f = File(configPath)
            if (!f.exists() || f.length() == 0L) {
                return Result.failure(IllegalStateException("MNN 配置文件不存在或为空：$configPath"))
            }
            if (handle != 0L && loadedPath == configPath) {
                return Result.success(info ?: fallbackInfo(f, maxTokens))
            }

            freeLocked()
            val dir = f.absoluteFile.parentFile ?: return Result.failure(IllegalStateException("MNN 配置文件路径无效：$configPath"))
            val missing = REQUIRED_FILES.filter { name ->
                val x = File(dir, name)
                !x.exists() || x.length() == 0L
            }
            if (missing.isNotEmpty()) {
                return Result.failure(
                    IllegalStateException("MNN 模型目录缺少文件：${missing.joinToString("、")}（请重新下载完整目录）"),
                )
            }

            val limit = maxTokens.coerceIn(64, 4096)
            val override = JSONObject().apply {
                // MNN 文档：OpenCL（Adreno GPU）推理时 thread_num 固定使用 68
                put("thread_num", if (preferOpenCl) 68 else nThreads.coerceIn(1, 8))
                put("backend_type", if (preferOpenCl) "opencl" else "cpu")
                put("max_new_tokens", limit)
                // 无状态全量预填充：每轮由完整历史重新拼模板，取消后无需回滚 KV
                put("reuse_kv", false)
                put("prompt_cache", false)
                // Qwen3 等混合思考模型：模板上下文里关闭思考段，直接输出正式回答
                put(
                    "jinja",
                    JSONObject().apply {
                        put("context", JSONObject().apply { put("enable_thinking", false) })
                    },
                )
            }.toString()

            val t0 = SystemClock.elapsedRealtime()
            val h = MnnNative.create(configPath, override)
            if (h == 0L) {
                val err = runCatching { MnnNative.lastError() }.getOrDefault("")
                return Result.failure(IllegalStateException(err.ifBlank { "MNN 模型加载失败" }))
            }
            handle = h
            loadedPath = configPath
            this.maxNewTokens = limit
            val parsed = LlamaModelInfo(
                desc = "MNN 3.6.2 运行时 · ${dir.name} · ${if (preferOpenCl) "OpenCL GPU" else "CPU"} · max tokens $limit",
                nCtx = limit,
                nCtxTrain = 0,
                nVocab = 0,
                hasTemplate = true,
            )
            info = parsed
            Log.i(TAG, "mnn model loaded in ${SystemClock.elapsedRealtime() - t0} ms: $configPath")
            Result.success(parsed)
        } catch (t: Throwable) {
            Log.w(TAG, "mnn load failed", t)
            runCatching { freeLocked() }
            Result.failure(t)
        }
    }

    @Synchronized
    fun unload() {
        freeLocked()
    }

    /** 请求中止当前生成（可从其他线程调用）。取消后原生侧会自动 reset 并恢复可继续对话的状态。 */
    fun cancel() {
        val h = handle
        if (h != 0L) runCatching { MnnNative.cancel(h) }
    }

    /** 清空 KV 与内部历史（Fern 每轮传完整历史，这里主要用于「清空对话」时释放上下文状态）。 */
    @Synchronized
    fun reset() {
        val h = handle
        if (h != 0L) runCatching { MnnNative.reset(h) }
    }

    /**
     * 阻塞式生成一轮回复。[history] 需包含 system 提示词与截至本轮用户提问的完整对话。
     * @throws IllegalStateException 模型未加载或原生侧报错
     */
    fun generate(
        history: List<ChatTurn>,
        maxTokens: Int = maxNewTokens,
        onToken: (String) -> Unit,
    ): GenStats {
        val h = handle
        check(h != 0L) { "模型未加载" }
        val roles = Array(history.size) { history[it].role }
        val contents = Array(history.size) { history[it].content }
        val sink = MnnNative.TokenSink { bytes -> onToken(String(bytes, Charsets.UTF_8)) }
        val json = MnnNative.generate(h, roles, contents, maxTokens.coerceIn(16, 4096), sink)
        return parseStats(json)
    }

    private fun parseStats(json: String): GenStats = try {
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

    private fun fallbackInfo(configFile: File, maxTokens: Int): LlamaModelInfo = LlamaModelInfo(
        desc = "MNN 3.6.2 运行时 · ${configFile.parentFile?.name.orEmpty()} · max tokens $maxTokens",
        nCtx = maxTokens,
        nCtxTrain = 0,
        nVocab = 0,
        hasTemplate = true,
    )

    @Synchronized
    private fun freeLocked() {
        val h = handle
        handle = 0L
        loadedPath = null
        info = null
        if (h != 0L) {
            runCatching { MnnNative.free(h) }.onFailure { Log.w(TAG, "free failed", it) }
        }
    }

    companion object {
        private const val TAG = "MnnEngine"

        const val DEFAULT_MAX_TOKENS = 1024

        /** MNN 对话目录模型除 config.json 外还需要的文件（缺一不可） */
        private val REQUIRED_FILES = listOf("llm.mnn", "llm.mnn.weight", "tokenizer.mtok", "llm_config.json")
    }
}
