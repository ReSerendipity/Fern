package com.reserendipity.fern.core.engine.ncnn

import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import com.reserendipity.fern.engine.ncnn.NcnnNative
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer

data class NcnnLoadInfo(
    val version: String,
    val backend: String,
    val gpuName: String,
    val gpuError: String,
    val threads: Int,
    val loadMs: Long,
) {
    val usingVulkan: Boolean get() = backend == "vulkan"
    val backendLabel: String
        get() = if (usingVulkan) "Vulkan · $gpuName" else "CPU · ${threads} 线程"
}

data class UpscaleStats(
    val outWidth: Int,
    val outHeight: Int,
    val scale: Int,
    val tileSize: Int,
    val tiles: Int,
    val tilesX: Int,
    val tilesY: Int,
    val inferenceMs: Long,
    val backend: String,
)

data class UpscaleOut(
    val bitmap: Bitmap?,
    val cancelled: Boolean,
    val stats: UpscaleStats?,
)

/**
 * ncnn 图像超分引擎：薄封装 libfern_ncnn_jni.so（静态链接 ncnn 20261020 Vulkan prebuilt + glslang）。
 *
 * 网络约定：输入 blob "data"（RGB，[0,1]），输出 blob "output"（RGB，[0,1]），固定 ×4 放大，
 * 对应 Real-ESRGAN x4plus anime 6B 的 ncnn 版本。输入位图为 ARGB_8888，透明通道不参与推理，
 * 输出为不透明位图。
 */
class NcnnEngine {

    private var handle: Long = 0L
    private var loadedParamPath: String? = null
    private var loadedBinPath: String? = null

    @Volatile
    private var info: NcnnLoadInfo? = null

    val isLoaded: Boolean get() = handle != 0L
    val loadedModelPath: String? get() = loadedParamPath
    val loadInfo: NcnnLoadInfo? get() = info

    /**
     * 加载 ncnn 模型（[paramPath] 与 [binPath] 需为同目录同名的 .param / .bin）。
     * @param nThreads CPU 线程数（Vulkan 后端用于部分 CPU 回退层）
     * @param preferGpu 为 true 时优先 Vulkan，失败或不可用自动回退 CPU
     */
    @Synchronized
    fun load(
        paramPath: String,
        binPath: String,
        nThreads: Int,
        preferGpu: Boolean = true,
    ): Result<NcnnLoadInfo> {
        return try {
            val p = File(paramPath)
            val b = File(binPath)
            if (!p.exists() || p.length() == 0L) {
                return Result.failure(IllegalStateException("ncnn param 文件不存在或为空：$paramPath"))
            }
            if (!b.exists() || b.length() == 0L) {
                return Result.failure(IllegalStateException("ncnn bin 权重不存在或为空：$binPath"))
            }
            if (handle != 0L && loadedParamPath == p.absolutePath && loadedBinPath == b.absolutePath) {
                return Result.success(info ?: fallbackInfo(nThreads))
            }

            freeLocked()
            val t0 = SystemClock.elapsedRealtime()
            val json = NcnnNative.nativeLoad(p.absolutePath, b.absolutePath, nThreads.coerceIn(1, 8), preferGpu)
            val o = JSONObject(json)
            o.optString("error").takeIf { it.isNotBlank() }?.let {
                return Result.failure(IllegalStateException(it))
            }
            val id = o.optLong("id", 0L)
            if (id == 0L) return Result.failure(IllegalStateException("ncnn 模型加载失败：未返回句柄"))

            val parsed = NcnnLoadInfo(
                version = o.optString("version"),
                backend = o.optString("backend", "cpu"),
                gpuName = o.optString("gpuName"),
                gpuError = o.optString("gpuError"),
                threads = o.optInt("threads", nThreads.coerceIn(1, 8)),
                loadMs = o.optLong("loadMs", SystemClock.elapsedRealtime() - t0),
            )
            handle = id
            loadedParamPath = p.absolutePath
            loadedBinPath = b.absolutePath
            info = parsed
            Log.i(
                TAG,
                "ncnn model loaded in ${parsed.loadMs} ms: backend=${parsed.backend} " +
                    "gpu=${parsed.gpuName} param=${p.name}",
            )
            Result.success(parsed)
        } catch (t: Throwable) {
            Log.w(TAG, "ncnn load failed", t)
            runCatching { freeLocked() }
            Result.failure(t)
        }
    }

    @Synchronized
    fun unload() {
        freeLocked()
    }

    /** 请求中止当前超分（线程安全，在下一个 tile 前生效） */
    fun cancel() {
        val h = handle
        if (h != 0L) runCatching { NcnnNative.nativeCancel(h) }
    }

    /**
     * 对 [src] 做 ×4 区块超分，阻塞当前线程（应放在 Dispatchers.IO）。
     * [onProgress] 在调用线程回调已完成的 tile 数 / 总 tile 数。
     */
    fun upscale(
        src: Bitmap,
        scale: Int = SCALE,
        tileSize: Int = DEFAULT_TILE,
        onProgress: (done: Int, total: Int) -> Unit = { _, _ -> },
    ): Result<UpscaleOut> {
        val h = handle
        check(h != 0L) { "ncnn 模型未加载" }
        val w = src.width
        val hgt = src.height
        if (w <= 0 || hgt <= 0) return Result.failure(IllegalArgumentException("图片尺寸无效"))
        if (w > MAX_INPUT_SIDE || hgt > MAX_INPUT_SIDE || w.toLong() * hgt > MAX_INPUT_PIXELS) {
            return Result.failure(IllegalArgumentException("图片超过 ${MAX_INPUT_SIDE}px 上限（${w}×${hgt}）"))
        }
        if (scale != SCALE) return Result.failure(IllegalArgumentException("仅支持 ×$SCALE 超分"))
        val outW = w * scale
        val outH = hgt * scale

        return try {
            val argb = if (src.config == Bitmap.Config.ARGB_8888) {
                src
            } else {
                src.copy(Bitmap.Config.ARGB_8888, false)
                    ?: return Result.failure(IllegalStateException("无法转换为 ARGB_8888 位图"))
            }
            val inBuf = ByteBuffer.allocateDirect(w * hgt * 4)
            argb.copyPixelsToBuffer(inBuf)
            inBuf.rewind()

            val outBuf = ByteBuffer.allocateDirect(outW * outH * 4)
            val t0 = SystemClock.elapsedRealtime()
            val json = NcnnNative.nativeUpscale(h, inBuf, outBuf, w, hgt, scale, tileSize) { done, total ->
                onProgress(done, total)
            }
            val o = JSONObject(json)
            o.optString("error").takeIf { it.isNotBlank() }?.let { err ->
                return Result.failure(IllegalStateException(err))
            }
            if (o.optBoolean("cancelled", false)) {
                return Result.success(UpscaleOut(bitmap = null, cancelled = true, stats = null))
            }
            outBuf.rewind()
            val outBitmap = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
            outBitmap.copyPixelsFromBuffer(outBuf)
            val stats = UpscaleStats(
                outWidth = o.optInt("outWidth", outW),
                outHeight = o.optInt("outHeight", outH),
                scale = o.optInt("scale", scale),
                tileSize = o.optInt("tileSize", tileSize),
                tiles = o.optInt("tiles"),
                tilesX = o.optInt("tilesX"),
                tilesY = o.optInt("tilesY"),
                inferenceMs = o.optLong("inferenceMs", SystemClock.elapsedRealtime() - t0),
                backend = o.optString("backend"),
            )
            Log.i(
                TAG,
                "upscale ${w}x$hgt -> ${stats.outWidth}x${stats.outHeight} tiles=${stats.tiles} " +
                    "in ${stats.inferenceMs} ms (${stats.backend})",
            )
            Result.success(UpscaleOut(bitmap = outBitmap, cancelled = false, stats = stats))
        } catch (t: Throwable) {
            Log.w(TAG, "ncnn upscale failed", t)
            Result.failure(t)
        }
    }

    private fun fallbackInfo(threads: Int) = NcnnLoadInfo(
        version = "",
        backend = "cpu",
        gpuName = "",
        gpuError = "",
        threads = threads,
        loadMs = 0L,
    )

    @Synchronized
    private fun freeLocked() {
        val h = handle
        handle = 0L
        loadedParamPath = null
        loadedBinPath = null
        info = null
        if (h != 0L) {
            runCatching { NcnnNative.nativeFree(h) }.onFailure { Log.w(TAG, "free failed", it) }
        }
    }

    companion object {
        private const val TAG = "NcnnEngine"

        const val SCALE = 4
        const val MAX_INPUT_SIDE = 1024
        const val MAX_INPUT_PIXELS = 1024 * 1024
        const val DEFAULT_TILE = 256
    }
}