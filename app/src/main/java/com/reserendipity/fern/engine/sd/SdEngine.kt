package com.reserendipity.fern.engine.sd

import android.graphics.Bitmap
import android.os.SystemClock
import java.util.concurrent.atomic.AtomicLong

/** 一次文生图请求；[seed] < 0 表示随机种子（实际使用值见 [SdGenResult.seed]）。 */
data class SdGenRequest(
    val prompt: String,
    val negativePrompt: String = "",
    val width: Int = 512,
    val height: Int = 512,
    val steps: Int = 4,
    val cfgScale: Float = 1.5f,
    val seed: Long = -1L,
    val sampleMethod: String = "euler_a",
    val scheduler: String = "discrete",
)

data class SdGenResult(
    val bitmap: Bitmap,
    val width: Int,
    val height: Int,
    val elapsedMs: Long,
    val seed: Long,
)

/**
 * 内置文生图引擎（stable-diffusion.cpp 0.4.7，CPU 后端）。
 * 加载与生成都是阻塞调用，调用方需放在 IO 线程；内部串行化，避免并发使用同一上下文。
 */
class SdEngine {

    private val lock = Any()

    @Volatile
    private var handle: Long = 0L

    @Volatile
    var loadedModelPath: String? = null
        private set

    @Volatile
    var loadMs: Long = 0L
        private set

    @Volatile
    var threads: Int = 0
        private set

    val isLoaded: Boolean get() = handle != 0L

    /** 最近一次原生加载/生成失败的原因（来自 sd.cpp 日志回调）。 */
    fun lastError(): String = runCatching { SdNative.nativeLastError() }.getOrDefault("")

    /**
     * 线程数：取系统可见 CPU 核数并限制在 1..8。
     * 真机实测 sd_get_num_physical_cores() 在 SM8750（8 核）上只返回 4，会让采样慢一半，
     * 因此优先用 Runtime.availableProcessors()（RMX5010 为 8；8 线程实测明显快于 4/6 线程）。
     */
    fun recommendedThreads(): Int {
        val cores = Runtime.getRuntime().availableProcessors()
            .takeIf { it > 0 } ?: runCatching { SdNative.nativeNumPhysicalCores() }.getOrDefault(0)
        return cores.coerceIn(1, 8)
    }

    /** 加载模型；同一路径已加载时直接复用。失败返回 false 并保留 [lastError]。 */
    fun load(modelPath: String, requestThreads: Int? = null): Boolean = synchronized(lock) {
        val threadsToUse = requestThreads?.coerceIn(1, 8) ?: recommendedThreads()
        if (handle != 0L && loadedModelPath == modelPath && threads == threadsToUse) return true
        if (handle != 0L) {
            SdNative.nativeFree(handle)
            handle = 0L
            loadedModelPath = null
        }
        val begin = SystemClock.elapsedRealtime()
        val h = SdNative.nativeLoad(modelPath, threadsToUse)
        if (h == 0L) return false
        handle = h
        loadedModelPath = modelPath
        threads = threadsToUse
        loadMs = SystemClock.elapsedRealtime() - begin
        return true
    }

    fun release() = synchronized(lock) {
        if (handle != 0L) {
            SdNative.nativeFree(handle)
            handle = 0L
            loadedModelPath = null
        }
    }

    /**
     * 阻塞生成一张图。进度回调在调用线程上触发（step 1..steps）。
     * @throws IllegalStateException 模型未加载或生成失败
     */
    fun generate(request: SdGenRequest, onProgress: (step: Int, steps: Int, timeSec: Float) -> Unit): SdGenResult =
        synchronized(lock) {
            val h = handle
            check(h != 0L) { "文生图模型尚未加载" }
            val resolvedSeed = if (request.seed < 0L) nextRandomSeed() else request.seed
            val begin = SystemClock.elapsedRealtime()
            val bitmap = SdNative.nativeGenerate(
                h,
                request.prompt,
                request.negativePrompt,
                request.width,
                request.height,
                request.steps,
                request.cfgScale,
                resolvedSeed,
                request.sampleMethod,
                request.scheduler,
                SdNative.ProgressSink { step, steps, timeSec -> onProgress(step, steps, timeSec) },
            ) ?: throw IllegalStateException(SdNative.nativeLastError().ifBlank { "文生图生成失败" })
            SdGenResult(
                bitmap = bitmap,
                width = bitmap.width,
                height = bitmap.height,
                elapsedMs = SystemClock.elapsedRealtime() - begin,
                seed = resolvedSeed,
            )
        }

    private fun nextRandomSeed(): Long {
        val s = seedCounter.addAndGet(1)
        return ((System.currentTimeMillis() ushr 3) + s * 7919L) and 0x7FFFFFFFL
    }

    companion object {
        const val ENGINE_NAME = "stable-diffusion.cpp 0.4.7"
        private val seedCounter = AtomicLong(0L)
    }
}
