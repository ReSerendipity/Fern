package com.reserendipity.fern.core.model

import android.app.ActivityManager
import android.content.Context
import java.io.File
import java.util.Locale

/**
 * 加载前内存门槛：在模型被原生运行时加载之前，用可用内存做一次粗粒度保护，
 * 避免低内存设备加载 1.7B / 1.5B 对话模型时直接触发原生 OOM 或被系统杀进程。
 * 规则是纯函数，JVM 单测可直接覆盖。
 */
object ModelMemoryGuard {

    private const val MIB = 1024L * 1024L
    private const val GIB = 1024L * MIB

    /** 对话 LLM（GGUF / LiteRT-LM / MNN）除了模型权重，还需要 KV cache、上下文与运行时缓冲。 */
    private const val LLM_MIN_RESERVE_BYTES = 512L * MIB
    private const val NON_LLM_RESERVE_BYTES = 256L * MIB

    fun isLlmFormat(formatId: String): Boolean =
        formatId == ModelFormat.GGUF.id || formatId == ModelFormat.LITERT_LM.id || formatId == ModelFormat.MNN.id

    /** 建议至少保留的可用内存：模型文件大小 + 运行预留。 */
    fun requiredBytes(modelSizeBytes: Long, formatId: String): Long {
        if (modelSizeBytes <= 0L) return 0L
        val reserve = if (isLlmFormat(formatId)) {
            maxOf(LLM_MIN_RESERVE_BYTES, modelSizeBytes / 3)
        } else {
            NON_LLM_RESERVE_BYTES
        }
        return modelSizeBytes + reserve
    }

    /**
     * 返回可读的中文错误；可用内存充足或无法获取（<= 0）时返回 null。
     * 只在确定不足时拦截，不因系统统计波动误伤。
     */
    fun memoryLoadError(availBytes: Long, modelSizeBytes: Long, formatId: String): String? {
        if (availBytes <= 0L || modelSizeBytes <= 0L) return null
        val required = requiredBytes(modelSizeBytes, formatId)
        if (availBytes >= required) return null
        val reserve = required - modelSizeBytes
        return "可用内存不足：当前可用 ${readableBytes(availBytes)}，加载该模型至少需要 ${readableBytes(required)}" +
            "（模型文件 ${readableBytes(modelSizeBytes)} + 运行预留 ${readableBytes(reserve)}）。" +
            "请关闭后台应用、清理内存，或换用更小的模型后重试。"
    }

    fun readableBytes(bytes: Long): String = when {
        bytes >= GIB -> String.format(Locale.US, "%.2f GiB", bytes.toDouble() / GIB)
        bytes >= MIB -> String.format(Locale.US, "%.0f MiB", bytes.toDouble() / MIB)
        else -> String.format(Locale.US, "%.1f MiB", bytes.toDouble() / MIB)
    }

    /**
     * 在卸载旧模型 / 切换后端后等待系统回收内存，再决定是否拦截加载。
     * 刚 `unload()` 后 DSP / GPU 占用的内存可能尚未被系统完全回收，立即检查会瞬时低估可用内存；
     * 这里最多探测 [maxAttempts] 次、每次间隔 [retryDelayMs] 毫秒，直到内存充足或次数用尽。
     * 读取失败（抛异常或返回 <= 0）时按原规则放行，避免统计异常误伤加载。
     */
    fun awaitLoadError(
        modelSizeBytes: Long,
        formatId: String,
        maxAttempts: Int = 12,
        retryDelayMs: Long = 250L,
        sleep: (Long) -> Unit = { Thread.sleep(it) },
        readAvailableBytes: () -> Long,
    ): String? {
        val attempts = maxAttempts.coerceAtLeast(1)
        var lastError: String? = null
        repeat(attempts) { attempt ->
            val availBytes = runCatching { readAvailableBytes() }.getOrDefault(0L)
            lastError = memoryLoadError(availBytes, modelSizeBytes, formatId)
            if (lastError == null) return null
            if (attempt < attempts - 1 && retryDelayMs > 0L) {
                runCatching { sleep(retryDelayMs) }
            }
        }
        return lastError
    }

    /**
     * 读取当前可用内存。Android 的 [ActivityManager.MemoryInfo.availMem] 在部分机型（如 Android 16 +
     * KReclaimable 较大时）只统计 MemFree + Cached，会明显低于内核的 MemAvailable；这里同时读取
     * `/proc/meminfo` 的 MemAvailable，取两者较大值，避免把可回收内存误判为不足。
     */
    fun readAvailableBytes(context: Context): Long {
        var best = 0L
        runCatching {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
                ?: return@runCatching
            val info = ActivityManager.MemoryInfo()
            am.getMemoryInfo(info)
            if (info.availMem > best) best = info.availMem
        }
        runCatching {
            val file = File("/proc/meminfo")
            if (!file.canRead()) return@runCatching
            val memAvailable = parseMemAvailableBytes(file.readText())
            if (memAvailable > best) best = memAvailable
        }
        return best
    }

    /** 解析 `/proc/meminfo` 中的 `MemAvailable: <n> kB`；缺失或格式异常时返回 0。 */
    internal fun parseMemAvailableBytes(memInfo: String): Long {
        val line = memInfo.lineSequence().firstOrNull { it.startsWith("MemAvailable:") } ?: return 0L
        val kb = line.substringAfter(':').trim().substringBefore(' ').toLongOrNull() ?: return 0L
        return if (kb > 0L) kb * 1024L else 0L
    }
}
