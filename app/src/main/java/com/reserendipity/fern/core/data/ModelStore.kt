package com.reserendipity.fern.core.data

import android.content.Context
import android.util.Log
import com.reserendipity.fern.core.model.CatalogModel
import com.reserendipity.fern.core.model.DownloadSource
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelProbe
import com.reserendipity.fern.core.model.ModelTask
import com.reserendipity.fern.core.model.ProbeResult
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * 本机模型仓库：
 *  - filesDir/models/<catalogModelId>/   内置下载的目录模型
 *  - filesDir/models/imports/<文件名>     用户通过系统文件选择器导入的模型
 *  - filesDir/models/installed.json       已安装索引
 */
class ModelStore(context: Context) {

    private val root = File(context.filesDir, "models").apply { mkdirs() }
    private val importsDir = File(root, "imports").apply { mkdirs() }
    private val indexFile = File(root, "installed.json")

    private val _installed = MutableStateFlow<List<InstalledModel>>(emptyList())
    val installed: StateFlow<List<InstalledModel>> = _installed.asStateFlow()

    init {
        refresh()
    }

    val rootDir: File get() = root

    fun modelDir(modelId: String): File = File(root, modelId)

    @Synchronized
    fun refresh() {
        val list = readIndex()
            .filter { File(it.entryFile).exists() }
            .sortedByDescending { it.addedAt }
        _installed.value = list
    }

    /** 下载完成后，校验文件齐全并把内置模型登记为已安装。 */
    @Synchronized
    fun registerCatalog(model: CatalogModel, source: DownloadSource): InstalledModel? {
        val dir = modelDir(model.id)
        val entry = File(dir, model.entryFile)
        if (!entry.exists() || entry.length() == 0L) return null
        val missing = model.files.filter { rf ->
            val f = File(dir, rf.path)
            !f.exists() || f.length() == 0L
        }
        val totalSize = model.files.sumOf { File(dir, it.path).let { f -> if (f.exists()) f.length() else 0L } }
        val existing = readIndex().firstOrNull { it.id == model.id }
        val record = InstalledModel(
            id = model.id,
            name = model.name,
            task = model.task,
            formatId = model.format.id,
            dir = dir.absolutePath,
            entryFile = entry.absolutePath,
            sizeBytes = totalSize,
            addedAt = existing?.addedAt ?: System.currentTimeMillis(),
            sourceLabel = source.label,
            summary = buildString {
                append(model.paramsLabel).append(" · ").append(model.format.displayName)
                if (missing.isNotEmpty()) append(" · 缺 ").append(missing.size).append(" 个文件")
            },
            fromCatalog = true,
        )
        saveIndex(readIndex().filter { it.id != model.id } + record)
        refresh()
        return record
    }

    /**
     * 导入单个文件（ContentResolver 已把它拷到 cacheDir 的临时文件）。
     * 移动到 filesDir/models/imports/ 后登记。同名文件会覆盖旧导入。
     */
    @Synchronized
    fun registerImport(tempFile: File, probe: ProbeResult): InstalledModel {
        val safeName = tempFile.name.ifBlank { "model_${System.currentTimeMillis()}.bin" }
        val target = File(importsDir, safeName)
        if (target.absolutePath != tempFile.absolutePath) {
            if (target.exists()) target.delete()
            if (!tempFile.renameTo(target)) {
                tempFile.copyTo(target, overwrite = true)
                tempFile.delete()
            }
        }
        val id = "import-" + safeName
        val size = target.length()
        val task = when {
            probe.format == ModelFormat.GGUF || probe.format == ModelFormat.LITERT_LM -> ModelTask.CHAT
            probe.format == ModelFormat.ONNX -> ModelTask.GENERIC
            else -> ModelTask.GENERIC
        }
        val summary = when (probe.format) {
            ModelFormat.GGUF -> "GGUF 对话模型"
            ModelFormat.LITERT_LM -> "LiteRT-LM 对话模型"
            ModelFormat.MNN -> "MNN 单文件导入（对话模型为目录形式，需 config.json 等配套文件，建议用内置下载）"
            ModelFormat.ONNX -> "ONNX 单文件导入（语音模型需配套 tokens 等文件，建议用内置下载）"
            else -> "${probe.format.displayName} 模型"
        }
        val record = InstalledModel(
            id = id,
            name = safeName,
            task = task,
            formatId = probe.format.id,
            dir = importsDir.absolutePath,
            entryFile = target.absolutePath,
            sizeBytes = size,
            addedAt = System.currentTimeMillis(),
            sourceLabel = "本地导入",
            summary = summary,
            fromCatalog = false,
        )
        saveIndex(readIndex().filter { it.id != id } + record)
        refresh()
        return record
    }

    @Synchronized
    fun delete(model: InstalledModel) {
        try {
            val dir = File(model.dir)
            // 只删除位于本仓库根目录下的内容，避免误删用户其他目录
            if (dir.canonicalPath.startsWith(root.canonicalPath)) {
                if (model.dir == importsDir.absolutePath) {
                    // 共享的 imports 目录只删除单个文件
                    val entry = File(model.entryFile)
                    if (entry.exists()) entry.delete()
                } else if (dir.exists()) {
                    dir.deleteRecursively()
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "delete model failed: ${model.id}", e)
        }
        saveIndex(readIndex().filter { it.id != model.id })
        refresh()
    }

    // ---------------------------------------------------------------------

    private fun readIndex(): List<InstalledModel> {
        if (!indexFile.exists()) return emptyList()
        return try {
            val arr = JSONArray(indexFile.readText(Charsets.UTF_8))
            (0 until arr.length()).mapNotNull { i ->
                val o = arr.optJSONObject(i) ?: return@mapNotNull null
                val id = o.optString("id")
                if (id.isBlank()) return@mapNotNull null
                InstalledModel(
                    id = id,
                    name = o.optString("name"),
                    task = runCatching { ModelTask.valueOf(o.optString("task")) }.getOrDefault(ModelTask.GENERIC),
                    formatId = o.optString("formatId"),
                    dir = o.optString("dir"),
                    entryFile = o.optString("entryFile"),
                    sizeBytes = o.optLong("sizeBytes"),
                    addedAt = o.optLong("addedAt"),
                    sourceLabel = o.optString("sourceLabel"),
                    summary = o.optString("summary"),
                    fromCatalog = o.optBoolean("fromCatalog", false),
                )
            }
        } catch (e: Exception) {
            Log.w(TAG, "installed.json 解析失败，按空索引处理", e)
            emptyList()
        }
    }

    private fun saveIndex(list: List<InstalledModel>) {
        try {
            val arr = JSONArray()
            list.forEach { m ->
                val o = JSONObject()
                o.put("id", m.id)
                o.put("name", m.name)
                o.put("task", m.task.name)
                o.put("formatId", m.formatId)
                o.put("dir", m.dir)
                o.put("entryFile", m.entryFile)
                o.put("sizeBytes", m.sizeBytes)
                o.put("addedAt", m.addedAt)
                o.put("sourceLabel", m.sourceLabel)
                o.put("summary", m.summary)
                o.put("fromCatalog", m.fromCatalog)
                arr.put(o)
            }
            val tmp = File(root, "installed.json.tmp")
            tmp.writeText(arr.toString(), Charsets.UTF_8)
            if (indexFile.exists()) indexFile.delete()
            if (!tmp.renameTo(indexFile)) {
                tmp.copyTo(indexFile, overwrite = true)
                tmp.delete()
            }
        } catch (e: Exception) {
            Log.w(TAG, "installed.json 写入失败", e)
        }
    }

    companion object {
        private const val TAG = "ModelStore"
    }
}