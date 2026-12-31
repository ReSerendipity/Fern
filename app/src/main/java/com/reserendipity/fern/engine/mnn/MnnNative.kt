package com.reserendipity.fern.engine.mnn

/**
 * MNN（libllm）JNI 绑定声明，与 app/src/main/cpp/mnn_jni.cpp 中的
 * Java_com_reserendipity_fern_engine_mnn_MnnNative_* 一一对应。
 */
object MnnNative {

    init {
        System.loadLibrary("c++_shared")
        // 显式按依赖顺序加载 MNN 3.6.2 prebuilt，再加载 Fern 的桥接层
        System.loadLibrary("llm")
        System.loadLibrary("fern_mnn_jni")
    }

    /** 流式 token 回调（UTF-8 完整字符字节块，由 C++ 侧按完整 UTF-8 边界切块） */
    fun interface TokenSink {
        fun onToken(bytes: ByteArray)
    }

    /**
     * 加载 MNN 目录模型。[configPath] 指向 config.json；[overrideJson] 为合并进 config.json 的覆盖项。
     * 成功返回原生句柄（>0），失败返回 0，[lastError] 给出原因。
     */
    @JvmStatic
    external fun create(configPath: String, overrideJson: String): Long

    @JvmStatic
    external fun free(handle: Long)

    /** 请求中止当前 generate（线程安全，可跨线程调用） */
    @JvmStatic
    external fun cancel(handle: Long)

    /** 清空 KV / 对话历史并恢复可运行状态 */
    @JvmStatic
    external fun reset(handle: Long)

    /**
     * 阻塞式生成。roles / contents 等长（"system" / "user" / "assistant"），整段历史交给 MNN 套 chat template。
     * 返回 JSON：{"promptTokens","genTokens","promptMs","genMs","ttfaMs","wallMs","status","cancelled"}
     */
    @JvmStatic
    external fun generate(
        handle: Long,
        roles: Array<String>,
        contents: Array<String>,
        maxTokens: Int,
        sink: TokenSink,
    ): String

    @JvmStatic
    external fun lastError(): String

    @JvmStatic
    external fun backendVersion(): String
}
