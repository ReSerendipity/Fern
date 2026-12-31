package com.reserendipity.fern.engine.llama

/**
 * llama.cpp（JNI）静态 CPU 绑定声明，与 app/src/main/cpp/llama_jni.cpp 中的
 * Java_com_reserendipity_fern_engine_llama_LlamaNative_* 一一对应。
 * Snapdragon 动态链接版见 [com.reserendipity.fern.engine.llama.sd.LlamaNativeSd]。
 */
object LlamaNative {

    init {
        System.loadLibrary("c++_shared")
        System.loadLibrary("fern_llama_cpu")
    }

    /** 流式 token 回调（UTF-8 完整字符字节块，由 C++ 侧按完整 UTF-8 边界切块） */
    fun interface TokenSink {
        fun onToken(bytes: ByteArray)
    }

    /**
     * 加载 GGUF 模型并创建上下文，返回原生句柄（>0）。
     * 失败返回 0，lastError() 给出原因。
     */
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

    /** 请求中止当前 generate（线程安全，可跨线程调用） */
    @JvmStatic
    external fun cancel(handle: Long)

    /** 新一次 generate 开始前复位取消标记（由 LlamaEngine 在锁内调用） */
    @JvmStatic
    external fun resetCancel(handle: Long)

    /** 返回 JSON：{"desc","nCtx","nCtxTrain","nVocab","hasTemplate"} */
    @JvmStatic
    external fun modelInfo(handle: Long): String

    /**
     * 用模型自带 chat template 把对话拼成 prompt；模型无模板时用手写 ChatML 兜底。
     * roles/contents 两数组等长（"system" / "user" / "assistant"）。
     */
    @JvmStatic
    external fun buildPrompt(handle: Long, roles: Array<String>, contents: Array<String>): String

    /**
     * 阻塞式生成，token 通过 sink.onToken 流式回调。
     * 返回 JSON：{"promptTokens","promptTokensRaw","genTokens","promptMs","genMs","cancelled","truncated"}
     *  - promptTokens：实际送入模型的 prompt token 数（截断后）
     *  - promptTokensRaw：截断前的原始 prompt token 数
     *  - truncated：是否因超出上下文预算被原生侧做了兜底截断
     */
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
