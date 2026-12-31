package com.reserendipity.fern.engine.ncnn

import java.nio.ByteBuffer

/**
 * ncnn 图像超分 JNI 绑定声明，与 app/src/main/cpp/ncnn_jni.cpp 中的
 * Java_com_reserendipity_fern_engine_ncnn_NcnnNative_* 一一对应。
 */
object NcnnNative {

    init {
        System.loadLibrary("c++_shared")
        System.loadLibrary("fern_ncnn_jni")
    }

    /** 分块推理进度回调（在调用 upscale 的线程上回调） */
    fun interface ProgressSink {
        fun onProgress(done: Int, total: Int)
    }

    @JvmStatic
    external fun nativeVersion(): String

    /**
     * 加载 ncnn param + bin。返回 JSON：
     * 成功 {"id","backend":"vulkan"|"cpu","gpuName","gpuError","threads","loadMs","version"}
     * 失败 {"error":"..."}
     * [preferGpu] 为 true 时优先 Vulkan，失败或不可用自动回退 CPU。
     */
    @JvmStatic
    external fun nativeLoad(paramPath: String, binPath: String, threads: Int, preferGpu: Boolean): String

    @JvmStatic
    external fun nativeFree(handle: Long)

    /** 请求中止当前超分（线程安全，在下一个 tile 前生效） */
    @JvmStatic
    external fun nativeCancel(handle: Long)

    /**
     * 分块超分。输入 [inRgba] / 输出 [outRgba] 为 DirectByteBuffer，字节序 RGBA（Android ARGB_8888 位图内存布局）。
     * 返回 JSON：成功 {"cancelled":false,"outWidth","outHeight","scale","tileSize","tiles","tilesX","tilesY","inferenceMs","backend"}
     * 取消 {"cancelled":true,"doneTiles","totalTiles"}；失败 {"error":"..."}
     */
    @JvmStatic
    external fun nativeUpscale(
        handle: Long,
        inRgba: ByteBuffer,
        outRgba: ByteBuffer,
        width: Int,
        height: Int,
        scale: Int,
        tileSize: Int,
        sink: ProgressSink?,
    ): String
}
