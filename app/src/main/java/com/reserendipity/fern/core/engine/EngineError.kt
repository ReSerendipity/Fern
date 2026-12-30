package com.reserendipity.fern.core.engine

/**
 * 推理引擎错误的结构化分类。
 *
 * core 层只描述"哪一类错误 + 原始细节"，面向用户的中文文案统一由 ui 层的映射函数生成，
 * 避免各 ViewModel 各自写一套 `message.contains("libXxx")` 判断。
 */
sealed interface EngineError {
    val detail: String?

    /** 原生库缺失（dlopen / UnsatisfiedLinkError），[library] 为可读的库名。 */
    data class NativeLibraryMissing(val library: String, override val detail: String?) : EngineError

    /** 模型契约不匹配或使用了运行时未注册的算子。 */
    data class UnsupportedContract(override val detail: String?) : EngineError

    data class OutOfMemory(override val detail: String?) : EngineError

    data object ModelNotLoaded : EngineError {
        override val detail: String? get() = null
    }

    data class Unknown(override val detail: String?) : EngineError
}

private val KNOWN_LIBRARIES = listOf(
    "liblitert_jni" to "LiteRT",
    "libLiteRt" to "LiteRT",
    "libexecutorch" to "ExecuTorch",
    "libonnxruntime" to "ONNX Runtime",
    "libfbjni" to "fbjni",
    "libc++_shared" to "C++ 运行库",
    "libfern_ncnn_jni" to "ncnn",
)

private val DLOPEN_LIBRARY = Regex("""library\s+"?([\w+.\-]+\.so)"?""")

/** 把引擎抛出的异常归类；未识别的错误保留原始 message 供 UI 透出。 */
fun Throwable.toEngineError(): EngineError {
    if (this is OutOfMemoryError) return EngineError.OutOfMemory(message)
    val raw = message?.trim().takeUnless { it.isNullOrBlank() } ?: javaClass.simpleName

    KNOWN_LIBRARIES.firstOrNull { (key, _) -> raw.contains(key, ignoreCase = true) }?.let { (_, label) ->
        return EngineError.NativeLibraryMissing(label, raw)
    }
    if (this is UnsatisfiedLinkError || raw.contains("dlopen failed", ignoreCase = true)) {
        val lib = DLOPEN_LIBRARY.find(raw)?.groupValues?.getOrNull(1) ?: raw
        return EngineError.NativeLibraryMissing(lib, raw)
    }
    if (raw.contains("unresolved custom op", ignoreCase = true) ||
        raw.contains("TFLite_Detection_PostProcess", ignoreCase = true) ||
        raw.contains("仅支持", ignoreCase = true) ||
        raw.contains("不支持", ignoreCase = true) ||
        raw.contains("not supported", ignoreCase = true)
    ) {
        return EngineError.UnsupportedContract(raw)
    }
    if (raw.contains("模型未加载", ignoreCase = true) || raw.contains("尚未加载", ignoreCase = true)) {
        return EngineError.ModelNotLoaded
    }
    if (raw.contains("OutOfMemory", ignoreCase = true) || raw.contains("内存不足", ignoreCase = true)) {
        return EngineError.OutOfMemory(raw)
    }
    return EngineError.Unknown(raw)
}
