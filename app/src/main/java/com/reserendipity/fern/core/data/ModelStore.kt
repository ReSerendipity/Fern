package com.reserendipity.fern.core.data

import android.content.Context
import android.util.Log
import com.reserendipity.fern.core.model.CatalogModel
import com.reserendipity.fern.core.model.DownloadSource
import com.reserendipity.fern.core.model.ModelCatalog
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelProbe
import com.reserendipity.fern.core.model.ModelTask
import com.reserendipity.fern.core.model.ProbeResult
import com.reserendipity.fern.core.model.TfliteTaskProbe
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.Locale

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
            .filter { isUsable(it) }
            .sortedByDescending { it.addedAt }
        _installed.value = list
    }

    /** 已登记模型是否仍可用于加载：入口非空；目录模型校验全部文件大小；导入的 ncnn 配对/ONNX 外置权重校验配套文件。 */
    private fun isUsable(model: InstalledModel): Boolean {
        val entry = File(model.entryFile)
        if (!entry.exists() || entry.length() == 0L) return false
        if (model.fromCatalog) {
            val spec = ModelCatalog.byId(model.id) ?: return true
            return spec.files.all { rf ->
                val f = File(model.dir, rf.path)
                f.exists() && f.length() == rf.sizeBytes
            }
        }
        if (model.formatId == ModelFormat.NCNN.id && model.task == ModelTask.UPSCALE && entry.name.endsWith(".param")) {
            val bin = File(entry.parentFile, entry.name.removeSuffix(".param") + ".bin")
            if (!bin.exists() || bin.length() == 0L) return false
        }
        if (model.formatId == ModelFormat.ONNX.id && model.summary.contains("含外置权重")) {
            val data = File(entry.parentFile, entry.name + ".data")
            if (!data.exists() || data.length() == 0L) return false
        }
        return true
    }

    /**
     * 下载完成后校验文件齐全并登记为已安装。
     * [verifyDigest] 为 false 时只校验大小：调用方（DownloadManager）已在下载/续传阶段完成
     * 每个文件的大小与 SHA-256 校验，避免对 GB 级模型重复做一遍全量哈希。
     */
    @Synchronized
    fun registerCatalog(
        model: CatalogModel,
        source: DownloadSource,
        verifyDigest: Boolean = true,
    ): InstalledModel? {
        val dir = modelDir(model.id)
        val entry = File(dir, model.entryFile)
        if (!entry.exists() || entry.length() == 0L) return null
        val invalid = model.files.any { rf ->
            val f = File(dir, rf.path)
            !f.exists() || f.length() != rf.sizeBytes || (verifyDigest && !sha256Hex(f).equals(rf.sha256, ignoreCase = true))
        }
        if (invalid) return null
        val existing = readIndex().firstOrNull { it.id == model.id }
        val record = InstalledModel(
            id = model.id,
            name = model.name,
            task = model.task,
            formatId = model.format.id,
            dir = dir.absolutePath,
            entryFile = entry.absolutePath,
            sizeBytes = model.totalBytes,
            addedAt = existing?.addedAt ?: System.currentTimeMillis(),
            sourceLabel = source.label,
            summary = buildString {
                append(model.paramsLabel).append(" · ").append(model.format.displayName)
                model.files.firstOrNull { it.path.endsWith(".onnx.data", ignoreCase = true) }
                    ?.let { File(dir, it.path) }
                    ?.takeIf { it.exists() && it.length() > 0L }
                    ?.let { append(externalDataSuffix(it)) }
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
    fun registerImport(tempFile: File, probe: ProbeResult): InstalledModel? {
        // 未识别的文件不落盘、不登记为模型
        if (probe.format == ModelFormat.UNKNOWN) {
            tempFile.delete()
            return null
        }
        val safeName = tempFile.name.ifBlank { "model_${System.currentTimeMillis()}.bin" }
        val target = File(importsDir, safeName)
        if (target.absolutePath != tempFile.absolutePath) {
            if (target.exists()) target.delete()
            if (!tempFile.renameTo(target)) {
                tempFile.copyTo(target, overwrite = true)
                tempFile.delete()
            }
        }
        // ONNX 外置权重（*.onnx.data）：不单独登记为模型，只关联到同名 .onnx 的已导入记录
        if (safeName.lowercase(Locale.ROOT).endsWith(".onnx.data")) {
            return registerExternalData(target, safeName)
        }
        val lower = safeName.lowercase(Locale.ROOT)
        val ncnnBase = when {
            probe.format == ModelFormat.NCNN && lower.endsWith(".param") -> safeName.dropLast(".param".length)
            probe.format == ModelFormat.NCNN && lower.endsWith(".bin") -> safeName.dropLast(".bin".length)
            else -> null
        }
        var id = "import-" + safeName
        var entry = target.absolutePath
        var size = target.length()
        var displayName = safeName
        var task: ModelTask
        var summary: String
        val existingIndex = readIndex()
        var relatedIds = setOf(id)
        if (ncnnBase != null) {
            val param = File(importsDir, "$ncnnBase.param")
            val bin = File(importsDir, "$ncnnBase.bin")
            val paired = param.exists() && param.length() > 0L && bin.exists() && bin.length() > 0L
            relatedIds = setOf("import-$ncnnBase.param", "import-$ncnnBase.bin", "import-ncnn-$ncnnBase", "import-$safeName")
            if (paired) {
                id = "import-ncnn-$ncnnBase"
                entry = param.absolutePath
                size = param.length() + bin.length()
                displayName = "$ncnnBase（ncnn 超分）"
                task = ModelTask.UPSCALE
                summary = "ncnn 图像超分模型（.param + .bin 配对）"
            } else {
                task = ModelTask.GENERIC
                summary = "ncnn 单文件导入（需与同名 .param / .bin 一起导入，建议用内置下载）"
            }
        } else {
            val tfliteTask = if (probe.format == ModelFormat.TFLITE) {
                TfliteTaskProbe.probeFile(target).getOrNull() ?: ModelTask.GENERIC
            } else null
            task = when {
                probe.format == ModelFormat.GGUF || probe.format == ModelFormat.LITERT_LM -> ModelTask.CHAT
                probe.format == ModelFormat.TFLITE -> tfliteTask ?: ModelTask.GENERIC
                probe.format == ModelFormat.EXECUTORCH || probe.format == ModelFormat.ONNX -> ModelTask.CLASSIFY
                else -> ModelTask.GENERIC
            }
            summary = when (probe.format) {
                ModelFormat.GGUF -> "GGUF 对话模型"
                ModelFormat.LITERT_LM -> "LiteRT-LM 对话模型"
                ModelFormat.TFLITE -> tfliteSummary(task)
                ModelFormat.EXECUTORCH -> "ExecuTorch 模型（仅支持输入 1×3×384×384 的 EfficientNetV2-S 图像分类契约；无配套标签文件时显示类别序号）"
                ModelFormat.ONNX -> "ONNX 模型（单输入单输出 float32 / float16 / int8 / uint8 量化 4 维图像分类模型可在分类页加载，NCHW/NHWC 自适应，支持同名 .onnx.data 外置权重；语音模型 SenseVoice / VITS 请用内置下载；无配套标签文件时显示类别序号）"
                ModelFormat.MNN -> "MNN 单文件导入（仅保存，不能直接运行；对话模型为目录形式，需 config.json 等配套文件，建议用内置下载）"
                else -> "${probe.format.displayName} 模型"
            }
        }
        // 导入的 ONNX 模型若同目录已有同名 .onnx.data 外置权重（先导入权重或同时导入），一并计入体积并在摘要中标注
        val onnxExternalData = if (
            probe.format == ModelFormat.ONNX && lower.endsWith(".onnx")
        ) File(importsDir, "$safeName.data").takeIf { it.exists() && it.length() > 0L } else null
        if (onnxExternalData != null) {
            size += onnxExternalData.length()
            summary = summary.substringBefore(" · 含外置权重 ") + externalDataSuffix(onnxExternalData)
        }
        val record = InstalledModel(
            id = id,
            name = displayName,
            task = task,
            formatId = probe.format.id,
            dir = importsDir.absolutePath,
            entryFile = entry,
            sizeBytes = size,
            addedAt = System.currentTimeMillis(),
            sourceLabel = "本地导入",
            summary = summary,
            fromCatalog = false,
        )
        saveIndex(
            existingIndex.filterNot { it.dir == importsDir.absolutePath && it.id in relatedIds } + record
        )
        refresh()
        return record
    }

    /**
     * 关联 ONNX 外置权重（*.onnx.data）：要求 imports/ 下已有同名 `.onnx` 模型记录。
     * 关联成功后更新该记录的体积（模型 + 权重）与摘要；未找到同名模型时返回 null（权重文件保留在原位，
     * 之后导入同名 .onnx 时 registerImport 会自动识别并计入）。
     */
    private fun registerExternalData(dataFile: File, safeName: String): InstalledModel? {
        val onnxName = safeName.dropLast(".data".length)
        val base = File(importsDir, onnxName)
        if (!base.exists() || base.length() == 0L) return null
        val existing = readIndex().firstOrNull { it.entryFile == base.absolutePath } ?: return null
        val updated = existing.copy(
            sizeBytes = base.length() + dataFile.length(),
            summary = existing.summary.substringBefore(" · 含外置权重 ") + externalDataSuffix(dataFile),
        )
        saveIndex(readIndex().map { if (it.id == existing.id) updated else it })
        refresh()
        return updated
    }

    private fun externalDataSuffix(dataFile: File): String =
        " · 含外置权重 ${dataFile.name}（${ModelProbe.formatBytes(dataFile.length())}）"

    private fun tfliteSummary(task: ModelTask): String = when (task) {
        ModelTask.DETECT -> "TFLite / LiteRT 目标检测模型（4 输出 boxes/classes/scores/count，Detection_PostProcess）"
        ModelTask.SEGMENT -> "TFLite / LiteRT 图像分割模型（NHWC / NCHW 单图输入，单输出 [1,H,W,C] 多类掩码，输出高宽需与输入一致）"
        ModelTask.CLASSIFY -> "TFLite / LiteRT 图像分类模型（float32 / int8 / uint8 的 NHWC / NCHW 输入、1~3 维 float32 / int8 / uint8 输出）"
        else -> "TFLite / LiteRT 模型（未匹配分类/检测/分割契约，仅保存；当前仅支持三类图像模型）"
    }

    @Volatile
    private var importedTfliteReclassified = false

    /**
     * 历史迁移：旧版本把所有导入的 .tflite 一律登记为 CLASSIFY。
     * 每个进程只运行一次，按真实输入/输出契约重新推断任务，避免分类模型误进检测/分割页或反之。
     */
    @Synchronized
    fun reclassifyImportedTflite(): Boolean {
        if (importedTfliteReclassified) return false
        importedTfliteReclassified = true
        val current = readIndex()
        var changed = false
        val updated = current.map { m ->
            if (m.fromCatalog || m.formatId != ModelFormat.TFLITE.id) return@map m
            val entry = File(m.entryFile)
            if (!entry.exists() || entry.length() == 0L) return@map m
            val newTask = TfliteTaskProbe.probeFile(entry).getOrNull() ?: return@map m
            val newSummary = tfliteSummary(newTask)
            if (m.task != newTask || m.summary != newSummary) {
                changed = true
                m.copy(task = newTask, summary = newSummary)
            } else {
                m
            }
        }
        if (changed) {
            saveIndex(updated)
            refresh()
        }
        return changed
    }

    @Synchronized
    fun delete(model: InstalledModel) {
        try {
            val rootCanonical = root.canonicalFile
            val dirCanonical = File(model.dir).canonicalFile
            val underRoot = dirCanonical == rootCanonical ||
                dirCanonical.path.startsWith(rootCanonical.path + File.separator)
            // 只删除位于本仓库根目录下的内容，避免误删用户其他目录
            if (underRoot) {
                if (dirCanonical == importsDir.canonicalFile) {
                    // 共享的 imports 目录只删除单个文件；ncnn 配对模型同时删除同名 .bin
                    val entry = File(model.entryFile).canonicalFile
                    if (entry.parentFile == importsDir.canonicalFile) {
                        if (entry.exists()) entry.delete()
                        if (model.formatId == ModelFormat.NCNN.id && entry.name.endsWith(".param")) {
                            val bin = File(entry.parentFile, entry.name.removeSuffix(".param") + ".bin")
                            if (bin.exists()) bin.delete()
                        }
                        // ONNX 模型同时删除同名外置权重 .onnx.data
                        if (model.formatId == ModelFormat.ONNX.id) {
                            val data = File(entry.parentFile, entry.name + ".data")
                            if (data.exists()) data.delete()
                        }
                    }
                } else if (dirCanonical != rootCanonical && dirCanonical.exists()) {
                    dirCanonical.deleteRecursively()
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
            runCatching { indexFile.copyTo(File(root, "installed.json.corrupt"), overwrite = true) }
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
            try {
                Files.move(
                    tmp.toPath(),
                    indexFile.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE,
                )
            } catch (e: Exception) {
                Log.w(TAG, "原子替换 installed.json 失败，回退为覆盖写入", e)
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