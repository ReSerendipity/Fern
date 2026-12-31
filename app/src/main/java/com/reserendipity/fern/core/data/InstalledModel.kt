package com.reserendipity.fern.core.data

import com.reserendipity.fern.core.model.ModelTask

/** 已安装/已导入到本机的模型记录（持久化在 filesDir/models/installed.json）。 */
data class InstalledModel(
    val id: String,
    val name: String,
    val task: ModelTask,
    val formatId: String,
    /** 模型所在目录（GGUF/ASR/TTS 为目录；单文件导入为其所在目录） */
    val dir: String,
    /** 入口文件绝对路径：GGUF 为 .gguf 本身；ASR 为 model.int8.onnx；TTS 为 model.onnx */
    val entryFile: String,
    val sizeBytes: Long,
    val addedAt: Long,
    val sourceLabel: String,
    val summary: String = "",
    val fromCatalog: Boolean = false,
)
