package com.reserendipity.fern.core.model

import java.util.Locale

/**
 * 加载前内存门槛：在模型被原生运行时加载之前，用 ActivityManager.MemoryInfo.availMem 做一次粗粒度保护，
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
}