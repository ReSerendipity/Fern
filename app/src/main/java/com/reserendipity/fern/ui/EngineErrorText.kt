package com.reserendipity.fern.ui

import com.reserendipity.fern.core.engine.EngineError
import com.reserendipity.fern.core.engine.toEngineError

/** EngineError → 面向用户的中文提示（唯一的错误文案出口）。 */
internal fun EngineError.toUserMessage(): String = when (this) {
    is EngineError.NativeLibraryMissing ->
        "找不到 $library 原生库：${detail.orEmpty()}"
    is EngineError.UnsupportedContract ->
        "该模型使用了运行时未注册的算子或不符合当前模型契约（${detail.orEmpty()}），无法在端侧执行"
    is EngineError.OutOfMemory ->
        "内存不足：${detail ?: "请关闭后台应用或换用更小的模型后重试"}"
    EngineError.ModelNotLoaded -> "模型尚未加载"
    is EngineError.Unknown -> detail ?: "未知错误"
}

internal fun Throwable.toUserMessage(): String = toEngineError().toUserMessage()
