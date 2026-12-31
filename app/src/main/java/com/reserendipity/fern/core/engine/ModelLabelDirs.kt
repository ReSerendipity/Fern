package com.reserendipity.fern.core.engine

import java.io.File

/**
 * 类别标签文件的候选查找目录：
 * 1. 模型文件所在目录；
 * 2. 上一级模型目录（兼容内置嵌套目录模型，如 `models/<id>/tflite/model.tflite` 的标签放在模型根目录）。
 *
 * 本地导入模型已改为独立子目录 `models/imports/<importGroup>/<file>`（F-18），
 * 其上一级目录是共享的 `imports/`；不能把 `imports/` 当作标签来源，否则一个导入模型的
 * `labels.txt` 会作用到所有导入模型。
 */
internal fun modelLabelSearchDirs(dir: File?): List<File> {
    if (dir == null) return emptyList()
    val parent = dir.parentFile
    return if (parent != null && parent.name != "imports") listOf(dir, parent).distinct() else listOf(dir)
}
