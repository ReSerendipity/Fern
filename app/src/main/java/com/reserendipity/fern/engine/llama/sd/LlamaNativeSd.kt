package com.reserendipity.fern.engine.llama.sd

/**
 * Snapdragon 版 llama.cpp（JNI）绑定声明，与 app/src/main/cpp/llama_jni.cpp 中的
 * Java_com_reserendipity_fern_engine_llama_sd_LlamaNativeSd_* 一一对应。
 * 该库动态链接 Snapdragon 官方工具链构建的 libllama.so / libggml*.so，
 * 支持 CPU、OpenCL GPU（GPUOpenCL）与 Hexagon NPU（HTP0）。
 * 仅骁龙设备可加载；加载失败时应回退到静态 CPU 版 LlamaNative。
 */
object LlamaNativeSd {

    init {
        System.loadLibrary("c++_shared")
        System.loadLibrary("fern_llama_sd")
    }

    /** 流式 token 回调（UTF-8 完整字符字节块） */
    fun interface TokenSink {
        fun onToken(bytes: ByteArray)
    }

    @JvmStatic
    external fun loadModel(
        path: String,
        nThreads: Int,
        nCtx: Int,
        nBatch: Int,
        nUbatch: Int,
        gpuLayers: Int,
        device: String,
    ): Long

    @JvmStatic
    external fun freeModel(handle: Long)

    @JvmStatic
    external fun cancel(handle: Long)

    @JvmStatic
    external fun resetCancel(handle: Long)

    /** 返回 JSON：{"desc","nCtx","nCtxTrain","nVocab","hasTemplate","backend"} */
    @JvmStatic
    external fun modelInfo(handle: Long): String

    @JvmStatic
    external fun buildPrompt(handle: Long, roles: Array<String>, contents: Array<String>): String

    @JvmStatic
    external fun generate(
        handle: Long,
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        repeatPenalty: Float,
        sink: TokenSink,
    ): String

    @JvmStatic
    external fun lastError(): String

    @JvmStatic
    external fun backendVersion(): String
}
