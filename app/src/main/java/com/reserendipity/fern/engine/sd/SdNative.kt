package com.reserendipity.fern.engine.sd

import android.graphics.Bitmap

/**
 * stable-diffusion.cpp（JNI）绑定声明，与 app/src/main/cpp/sd_jni.cpp 中的
 * Java_com_reserendipity_fern_engine_sd_SdNative_* 一一对应。
 */
object SdNative {

    init {
        System.loadLibrary("c++_shared")
        System.loadLibrary("fern_sd_jni")
    }

    /** 采样进度回调：step 从 1 开始，steps 为本轮总步数，timeSec 为累计秒数 */
    fun interface ProgressSink {
        fun onProgress(step: Int, steps: Int, timeSec: Float)
    }

    /** 加载文生图 GGUF 模型，返回原生上下文句柄（>0）；失败返回 0，可用 [nativeLastError] 读取原因。 */
    @JvmStatic
    external fun nativeLoad(modelPath: String, threads: Int): Long

    @JvmStatic
    external fun nativeFree(handle: Long)

    /** 阻塞式生成 1 张图；失败返回 null 并设置 lastError。 */
    @JvmStatic
    external fun nativeGenerate(
        handle: Long,
        prompt: String,
        negativePrompt: String,
        width: Int,
        height: Int,
        steps: Int,
        cfgScale: Float,
        seed: Long,
        sampleMethod: String,
        scheduler: String,
        sink: ProgressSink?,
    ): Bitmap?

    @JvmStatic
    external fun nativeLastError(): String

    @JvmStatic
    external fun nativeVersion(): String

    @JvmStatic
    external fun nativeSystemInfo(): String

    @JvmStatic
    external fun nativeNumPhysicalCores(): Int
}
