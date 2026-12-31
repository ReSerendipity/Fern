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
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.Locale

/** 导入文件名里的路径分隔符与文件系统非法字符（含控制字符） */
private val ILLEGAL_NAME_CHARS = Regex("[\\\\/:*?\"<>|\\u0000-\\u001F\\u007F]")
private const val MAX_IMPORT_NAME_BYTES = 200
private const val MAX_EXT_CHARS = 16

/**
 * 规范化导入文件名（F-10）：
 *  - 替换路径分隔符与非法字符为 `_`；
 *  - 去掉首尾空白与点，拒绝 `.` / `..` / 空名（回退为 `model_<ts>.bin`）；
 *  - 按 UTF-8 字节数限长 [MAX_IMPORT_NAME_BYTES]，保留扩展名，截断时不切断多字节字符 / 代理对。
 * 返回值始终非空，可直接作为 imports/ 下的安全文件名；ModelStore 与 LibraryViewModel 共用同一实现。
 */
internal fun sanitizeImportName(raw: String, fallbackMills: Long = System.currentTimeMillis()): String {
    val fallback = "model_$fallbackMills.bin"
    val replaced = raw.trim().replace(ILLEGAL_NAME_CHARS, "_")
    val name = replaced.trim().trim('.', ' ').trim()
    if (name.isEmpty() || name == "." || name == "..") return fallback
    if (name.toByteArray(Charsets.UTF_8).size <= MAX_IMPORT_NAME_BYTES) return name
    val dot = name.lastIndexOf('.')
    val ext = if (dot > 0 && name.length - dot <= MAX_EXT_CHARS) name.substring(dot) else ""
    val base = if (ext.isEmpty()) name else name.substring(0, dot)
    val budget = MAX_IMPORT_NAME_BYTES - ext.toByteArray(Charsets.UTF_8).size
    val kept = StringBuilder()
    var used = 0
    var i = 0
    while (i < base.length) {
        val cp = base.codePointAt(i)
        val chars = Character.charCount(cp)
        val piece = base.substring(i, i + chars)
        val bytes = piece.toByteArray(Charsets.UTF_8).size
        if (used + bytes > budget) break
        kept.append(piece)
        used += bytes
        i += chars
    }
    val trimmedBase = kept.toString().trimEnd('.', ' ')
    return (if (trimmedBase.isEmpty()) "model" else trimmedBase) + ext
}

/**
 * 本机模型仓库：
 *  - filesDir/models/<catalogModelId>/        内置下载的目录模型
 *  - filesDir/models/imports/<importGroup>/   用户通过系统文件选择器导入的模型（每个模型独立子目录，F-18）
 *  - filesDir/models/import_tmp/              导入暂存（与 imports 同分区，拷贝完 rename 落盘）
 *  - filesDir/models/installed.json           已安装索引
 *
 * 旧版本曾把导入文件平铺在 imports/ 根目录；[refresh] 会自动把旧记录迁移到独立子目录，
 * 避免多个导入模型共享 `imports/labels.txt` 造成标签串扰（F-18）。
 */
class ModelStore(context: Context, initAsync: Boolean = false) {

    // context.filesDir 会做目录存在性检查并触发磁盘访问，延迟到后台初始化线程再解析（F-22）
    private val root: File by lazy { File(context.filesDir, "models") }

    /** 导入模型根目录（imports/），每个导入模型使用其下的独立子目录；目录在后台初始化时创建 */
    val importsDir: File by lazy { File(root, "imports") }

    /**
     * 导入暂存目录（F-08）：位于 filesDir 下、与 imports/ 同分区，拷贝完成后 rename 即可落盘，
     * 峰值只占一份空间；不要用 cacheDir（可能位于不同分区，且系统可随时清理）。
     */
    val importStagingDir: File get() = File(root, "import_tmp").apply { mkdirs() }

    private val indexFile: File by lazy { File(root, "installed.json") }

    private val _installed = MutableStateFlow<List<InstalledModel>>(emptyList())
    val installed: StateFlow<List<InstalledModel>> = _installed.asStateFlow()

    private val _events = MutableSharedFlow<String>(extraBufferCapacity = 8)

    /** 模型仓库的提示事件（如索引写入失败），由界面层收集后以 Snackbar 展示（F-15） */
    val events: SharedFlow<String> = _events.asSharedFlow()

    init {
        // 生产环境传入 initAsync=true：目录创建与 installed.json 读取都会触发磁盘 IO，放到后台线程完成，
        // 避免冷启动阻塞主线程（F-22）；纯 JVM 单测保持同步初始化，便于断言构造后的即时状态
        if (initAsync) {
            Thread({
                runCatching {
                    ensureDirs()
                    refresh()
                }.onFailure { Log.w(TAG, "模型索引后台初始化失败", it) }
            }, "fern-model-init").apply {
                isDaemon = true
                start()
            }
        } else {
            ensureDirs()
            refresh()
        }
    }

    private fun ensureDirs() {
        if (!root.exists()) root.mkdirs()
        if (!importsDir.exists()) importsDir.mkdirs()
    }

    val rootDir: File get() = root

    fun modelDir(modelId: String): File = File(root, modelId)

    @Synchronized
    fun refresh() {
        val indexed = readIndexMigrated()
        if (indexed.isEmpty()) {
            // 索引丢失/损坏/为空但磁盘仍有模型文件时做最小恢复（F-10 ③）：
            // 目录模型只扫描不移动文件；旧版平铺导入文件恢复后会迁移进独立子目录（F-18）
            val recovered = recoverFromDisk()
            if (recovered.isNotEmpty()) {
                val (migrated, _) = migrateLegacyImports(recovered)
                _installed.value = migrated.sortedByDescending { it.addedAt }
                Log.i(TAG, "installed.json 缺失或损坏，已从磁盘恢复 ${migrated.size} 个模型记录")
                saveIndexOrReport(migrated, "恢复模型索引")
                return
            }
        }
        // 保留一份最近成功读取的索引快照，索引被清空/损坏后可按其中的元数据回填已下架目录模型（F-10 增强）
        if (indexed.isNotEmpty()) snapshotValidIndex()
        _installed.value = indexed
            .filter { isUsable(it) }
            .sortedByDescending { it.addedAt }
    }

    private fun snapshotValidIndex() {
        runCatching {
            indexFile.copyTo(File(root, "installed.json.bak"), overwrite = true)
        }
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
        ensureDirs()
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
            summary = catalogSummary(model, dir),
            fromCatalog = true,
        )
        saveIndexOrReport(readIndex().filter { it.id != model.id } + record, "安装模型「${model.name}」")
        refresh()
        return record
    }

    /** 目录型内置模型的摘要文案（registerCatalog 与索引恢复共用）。 */
    private fun catalogSummary(model: CatalogModel, dir: File): String = buildString {
        append(model.paramsLabel).append(" · ").append(model.format.displayName)
        model.files.firstOrNull { it.path.endsWith(".onnx.data", ignoreCase = true) }
            ?.let { File(dir, it.path) }
            ?.takeIf { it.exists() && it.length() > 0L }
            ?.let { append(externalDataSuffix(it)) }
    }

    /** 导入模型的独立子目录名（F-18）：同名 ncnn 配对文件与 ONNX 外置权重落在同一子目录。 */
    private fun importGroupName(safeName: String): String {
        val lower = safeName.lowercase(Locale.ROOT)
        return when {
            lower.endsWith(".onnx.data") -> "import-" + safeName.dropLast(".data".length)
            lower.endsWith(".param") || lower.endsWith(".bin") -> {
                val extLen = if (lower.endsWith(".param")) ".param".length else ".bin".length
                "import-ncnn-" + safeName.dropLast(extLen)
            }
            else -> "import-$safeName"
        }
    }

    /** 导入文件在独立子目录中的最终路径（不创建目录；供界面判断同名覆盖与 registerImport 共用）。 */
    fun importTargetFile(safeName: String): File = File(File(importsDir, importGroupName(safeName)), safeName)

    /**
     * 登记单个导入文件（ModelStore 层再做一次文件名净化，防止绕过 UI 直接调用时注入路径）。
     * [tempFile] 为暂存文件（`<name>.part` 或测试传入的任意临时文件），[finalName] 为落盘文件名
     * （缺省取 tempFile.name）；[tfliteTask] 为调用方在锁外预探测的任务类型（F-21），
     * 为 null 且格式为 TFLITE 时再在锁内自行探测以保持旧调用兼容。同名文件会覆盖旧导入。
     * 每个导入模型落盘到 `imports/<importGroup>/<文件名>` 独立子目录（F-18）。
     */
    @Synchronized
    fun registerImport(
        tempFile: File,
        probe: ProbeResult,
        finalName: String = tempFile.name,
        tfliteTask: ModelTask? = null,
    ): InstalledModel? {
        ensureDirs()
        // 未识别的文件不落盘、不登记为模型
        if (probe.format == ModelFormat.UNKNOWN) {
            tempFile.delete()
            return null
        }
        val safeName = sanitizeImportName(finalName)
        val existingIndex = readIndexMigrated()
        val target = importTargetFile(safeName)
        target.parentFile?.mkdirs()
        if (target.absolutePath != tempFile.absolutePath) {
            if (target.exists()) target.delete()
            if (!tempFile.renameTo(target)) {
                tempFile.copyTo(target, overwrite = true)
                tempFile.delete()
            }
        }
        // ONNX 外置权重（*.onnx.data）：不单独登记为模型，只关联到同目录同名 .onnx 的已导入记录
        if (safeName.lowercase(Locale.ROOT).endsWith(".onnx.data")) {
            return registerExternalData(target, safeName, existingIndex)
        }
        val record = buildImportRecord(target, safeName, probe, tfliteTask)
        val relatedIds = relatedImportIds(safeName, probe)
        saveIndexOrReport(
            existingIndex.filterNot { !it.fromCatalog && it.id in relatedIds } + record,
            "导入模型「${record.name}」",
        )
        refresh()
        return record
    }

    /** registerImport 覆盖旧记录时需要一并替换的同组记录 id（ncnn 配对替换旧单文件记录）。 */
    private fun relatedImportIds(safeName: String, probe: ProbeResult): Set<String> {
        val lower = safeName.lowercase(Locale.ROOT)
        val ncnnBase = when {
            probe.format == ModelFormat.NCNN && lower.endsWith(".param") -> safeName.dropLast(".param".length)
            probe.format == ModelFormat.NCNN && lower.endsWith(".bin") -> safeName.dropLast(".bin".length)
            else -> null
        }
        return if (ncnnBase != null) {
            setOf("import-$ncnnBase.param", "import-$ncnnBase.bin", "import-ncnn-$ncnnBase", "import-$safeName")
        } else {
            setOf("import-$safeName")
        }
    }

    /**
     * 按统一规则为已位于 imports/<importGroup>/ 的导入文件生成模型记录（registerImport 与索引恢复共用）。
     * [target] 必须已经位于 imports 的某个一级子目录内且文件名已净化；不读写索引、不移动文件。
     */
    private fun buildImportRecord(
        target: File,
        safeName: String,
        probe: ProbeResult,
        tfliteTask: ModelTask?,
        addedAt: Long = System.currentTimeMillis(),
    ): InstalledModel {
        val importDir = target.parentFile?.takeIf { isUnderImports(it) } ?: importsDir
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
        if (ncnnBase != null) {
            val param = File(importDir, "$ncnnBase.param")
            val bin = File(importDir, "$ncnnBase.bin")
            val paired = param.exists() && param.length() > 0L && bin.exists() && bin.length() > 0L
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
            // 优先用调用方在锁外预探测的结果（构造 TFLITE Interpreter 较慢，不应占着 ModelStore 锁）
            val tfliteResolved = if (probe.format == ModelFormat.TFLITE) {
                tfliteTask ?: TfliteTaskProbe.probeFile(target).getOrNull() ?: ModelTask.GENERIC
            } else {
                null
            }
            task = when {
                probe.format == ModelFormat.GGUF || probe.format == ModelFormat.LITERT_LM -> ModelTask.CHAT
                probe.format == ModelFormat.TFLITE -> tfliteResolved ?: ModelTask.GENERIC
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
        ) {
            File(importDir, "$safeName.data").takeIf { it.exists() && it.length() > 0L }
        } else {
            null
        }
        if (onnxExternalData != null) {
            size += onnxExternalData.length()
            summary = summary.substringBefore(" · 含外置权重 ") + externalDataSuffix(onnxExternalData)
        }
        return InstalledModel(
            id = id,
            name = displayName,
            task = task,
            formatId = probe.format.id,
            dir = importDir.absolutePath,
            entryFile = entry,
            sizeBytes = size,
            addedAt = addedAt,
            sourceLabel = "本地导入",
            summary = summary,
            fromCatalog = false,
        )
    }

    /**
     * 索引为空/损坏时从磁盘最小恢复记录（F-10 ③）：
     *  - 目录型内置模型：按 ModelCatalog 元数据逐文件核对大小，齐全才恢复（不重算 SHA-256）；
     *  - imports/：扫描新版独立子目录与旧版平铺文件，按与 registerImport 相同的识别与命名规则重建
     *    （.onnx.data 随主模型计入、ncnn .param/.bin 配对、TFLite 按真实契约探测任务）。
     * 旧版平铺记录由 refresh() 在恢复后迁移到独立子目录（F-18）。
     */
    private fun recoverFromDisk(): List<InstalledModel> {
        val recovered = mutableListOf<InstalledModel>()
        val now = System.currentTimeMillis()
        for (spec in ModelCatalog.models) {
            val dir = modelDir(spec.id)
            val entry = File(dir, spec.entryFile)
            if (!entry.exists() || entry.length() == 0L) continue
            val complete = spec.files.all { rf ->
                val f = File(dir, rf.path)
                f.exists() && f.length() == rf.sizeBytes
            }
            if (!complete) continue
            recovered += InstalledModel(
                id = spec.id,
                name = spec.name,
                task = spec.task,
                formatId = spec.format.id,
                dir = dir.absolutePath,
                entryFile = entry.absolutePath,
                sizeBytes = spec.totalBytes,
                addedAt = entry.lastModified().takeIf { it > 0L } ?: now,
                sourceLabel = "本地恢复",
                summary = catalogSummary(spec, dir),
                fromCatalog = true,
            )
        }
        // 旧版平铺文件（兼容未迁移的磁盘数据）
        recovered += recoverImportDir(importsDir, now)
        // 新版每个导入模型一个独立子目录（imports/<importGroup>/）
        importsDir.listFiles()
            ?.filter { it.isDirectory && !it.name.startsWith(".") }
            ?.sortedBy { it.name }
            ?.forEach { group -> recovered += recoverImportDir(group, now) }
        // 已从当前目录下架、但目录与文件仍在的模型（如早先下载的 MobileNetV2）：
        // 若存在损坏索引备份 installed.json.corrupt，按其中的元数据核验目录/入口后回填（F-10 增强）
        recovered += recoverDelistedFromBackup(recovered.mapTo(HashSet()) { it.id })
        return recovered.distinctBy { it.id }
    }

    /** 扫描单个目录中的导入文件并按统一规则重建记录（不移动文件）。 */
    private fun recoverImportDir(dir: File, now: Long): List<InstalledModel> {
        val out = mutableListOf<InstalledModel>()
        val files = dir.listFiles()
            ?.filter { it.isFile && !it.name.startsWith(".") }
            ?.sortedBy { it.name }
            .orEmpty()
        for (f in files) {
            val name = f.name
            val lower = name.lowercase(Locale.ROOT)
            // 外置权重随同名 .onnx 一并计入
            if (lower.endsWith(".onnx.data")) continue
            // 有配对 .param 的 .bin 由 .param 生成的配对记录覆盖，避免重复登记
            if (lower.endsWith(".bin")) {
                val param = File(dir, name.dropLast(".bin".length) + ".param")
                if (param.exists() && param.length() > 0L) continue
            }
            val probe = runCatching { ModelProbe.probe(f) }.getOrNull() ?: continue
            if (probe.format == ModelFormat.UNKNOWN) continue
            out += buildImportRecord(
                target = f,
                safeName = name,
                probe = probe,
                tfliteTask = null,
                addedAt = f.lastModified().takeIf { it > 0L } ?: now,
            )
        }
        return out
    }

    /**
     * 旧版导入记录迁移（F-18）：旧版本把导入文件平铺在 imports/ 根目录，所有模型共享
     * `imports/labels.txt` 等标签文件。这里把仍可用的旧记录及其配套文件（ncnn .param/.bin、
     * ONNX .onnx.data）移动到 `imports/<importGroup>/` 独立子目录，并把原先平铺的通用标签
     * 文件复制到每个迁移后的模型目录（保持旧行为同时互相隔离），更新 dir/entryFile。
     */
    private fun migrateLegacyImports(records: List<InstalledModel>): Pair<List<InstalledModel>, Boolean> {
        val importsCanonical = runCatching { importsDir.canonicalFile }.getOrNull() ?: return records to false
        val labelCandidates = listOf("imagenet_classes.txt", "labels.txt", "classes.txt", "coco_labels.txt")
            .map { File(importsCanonical, it) }
            .filter { it.isFile && it.length() in 1..(4L * 1024 * 1024) }
        val migratedGroups = mutableListOf<File>()
        var changed = false
        val updated = records.map { m ->
            if (m.fromCatalog) return@map m
            val entry = File(m.entryFile)
            val entryParent = runCatching { entry.parentFile?.canonicalFile }.getOrNull() ?: return@map m
            if (entryParent != importsCanonical) return@map m
            if (!entry.exists() || entry.length() == 0L) return@map m
            val safeName = sanitizeImportName(entry.name)
            val groupDir = File(importsCanonical, importGroupName(safeName)).apply { mkdirs() }
            val targetEntry = moveImportFile(entry, File(groupDir, safeName)) ?: return@map m
            val lower = safeName.lowercase(Locale.ROOT)
            if (lower.endsWith(".param") || lower.endsWith(".bin")) {
                val extLen = if (lower.endsWith(".param")) ".param".length else ".bin".length
                val base = safeName.dropLast(extLen)
                for (ext in listOf(".param", ".bin")) {
                    val src = File(importsCanonical, base + ext)
                    if (src.exists() && src.canonicalPath != entry.canonicalPath) {
                        moveImportFile(src, File(groupDir, src.name))
                    }
                }
            } else if (lower.endsWith(".onnx")) {
                val data = File(importsCanonical, "$safeName.data")
                if (data.exists()) moveImportFile(data, File(groupDir, data.name))
            }
            if (labelCandidates.isNotEmpty() && migratedGroups.none { it == groupDir }) {
                for (label in labelCandidates) {
                    val dest = File(groupDir, label.name)
                    if (!dest.exists()) runCatching { label.copyTo(dest, overwrite = false) }
                }
            }
            if (migratedGroups.none { it == groupDir }) migratedGroups += groupDir
            changed = true
            m.copy(dir = groupDir.absolutePath, entryFile = targetEntry.absolutePath)
        }
        if (changed && migratedGroups.isNotEmpty() && labelCandidates.isNotEmpty()) {
            // 所有迁移后的模型目录都已拿到标签副本时才移除根目录共享标签，避免丢失唯一副本
            for (label in labelCandidates) {
                if (migratedGroups.all { File(it, label.name).isFile }) {
                    runCatching { label.delete() }
                }
            }
        }
        return updated to changed
    }

    /** 把导入根目录下的旧文件移入独立子目录；失败时返回 null，由调用方保留旧记录。 */
    private fun moveImportFile(source: File, target: File): File? {
        return try {
            val importsCanonical = importsDir.canonicalFile
            val srcCanonical = source.canonicalFile
            val targetParentCanonical = target.parentFile?.canonicalFile ?: return null
            if (srcCanonical.parentFile != importsCanonical) return null
            if (!isUnderImports(targetParentCanonical)) return null
            target.parentFile?.mkdirs()
            if (srcCanonical == target.canonicalFile) return target
            if (target.exists() && !target.delete()) return null
            if (!source.renameTo(target)) {
                source.copyTo(target, overwrite = true)
                if (!source.delete()) return null
            }
            if (target.exists() && target.length() > 0L) target else null
        } catch (e: Exception) {
            Log.w(TAG, "迁移导入文件失败：${source.name}", e)
            null
        }
    }

    private fun isUnderImports(dir: File): Boolean = try {
        val importsCanonical = importsDir.canonicalFile
        val c = dir.canonicalFile
        c == importsCanonical || c.path.startsWith(importsCanonical.path + File.separator)
    } catch (_: Exception) {
        false
    }

    /**
     * 从 installed.json.bak / installed.json.corrupt 恢复已下架目录模型：
     * 仅接受仓库根目录下一级子目录（排除 imports/ 与 import_tmp/），且入口文件必须实际存在、非空、
     * 位于该模型目录内；避免仅凭旧索引把越界路径重新写回索引。
     */
    private fun recoverDelistedFromBackup(alreadyRecovered: Set<String>): List<InstalledModel> {
        val candidates = listOf(
            File(root, "installed.json.bak"),
            File(root, "installed.json.corrupt"),
        ).filter { it.exists() && it.length() > 0L }
        if (candidates.isEmpty()) return emptyList()
        val rootCanonical = runCatching { root.canonicalFile }.getOrNull() ?: return emptyList()
        val legacy = mutableListOf<InstalledModel>()
        for (file in candidates) {
            // 任一备份可解析即可；损坏备份（如当前失败的 installed.json.corrupt）跳过继续尝试下一份
            runCatching { parseIndexFile(file) }.onSuccess { legacy += it }
            if (legacy.isNotEmpty()) break
        }
        if (legacy.isEmpty()) return emptyList()
        val out = mutableListOf<InstalledModel>()
        for (m in legacy) {
            if (m.id in alreadyRecovered) continue
            val dir = File(m.dir)
            val dirCanonical = runCatching { dir.canonicalFile }.getOrNull() ?: continue
            if (dirCanonical.parentFile != rootCanonical) continue
            if (dirCanonical.name == "imports" || dirCanonical.name == "import_tmp") continue
            val entry = File(m.entryFile)
            val entryCanonical = runCatching { entry.canonicalFile }.getOrNull() ?: continue
            if (!entryCanonical.path.startsWith(dirCanonical.path + File.separator)) continue
            if (!entry.exists() || entry.length() == 0L) continue
            out += m.copy(sourceLabel = "本地恢复")
        }
        return out
    }

    /**
     * 关联 ONNX 外置权重（*.onnx.data）：要求同目录下已有同名 `.onnx` 模型记录（F-18 独立子目录）。
     * 关联成功后更新该记录的体积（模型 + 权重）与摘要；未找到同名模型时返回 null（权重文件保留在原位，
     * 之后导入同名 .onnx 时 registerImport 会自动识别并计入）。
     */
    private fun registerExternalData(
        dataFile: File,
        safeName: String,
        existingIndex: List<InstalledModel>,
    ): InstalledModel? {
        val onnxName = safeName.dropLast(".data".length)
        val dir = dataFile.parentFile ?: return null
        val base = File(dir, onnxName)
        if (!base.exists() || base.length() == 0L) return null
        val existing = existingIndex.firstOrNull { File(it.entryFile).absolutePath == base.absolutePath } ?: return null
        val updated = existing.copy(
            sizeBytes = base.length() + dataFile.length(),
            summary = existing.summary.substringBefore(" · 含外置权重 ") + externalDataSuffix(dataFile),
        )
        saveIndexOrReport(
            existingIndex.map { if (it.id == existing.id) updated else it },
            "关联外置权重「$safeName」",
        )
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
        ensureDirs()
        val current = readIndexMigrated()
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
            saveIndexOrReport(updated, "更新导入模型任务分类")
            refresh()
        }
        return changed
    }

    @Synchronized
    fun delete(model: InstalledModel) {
        try {
            val rootCanonical = root.canonicalFile
            val importsCanonical = importsDir.canonicalFile
            val target = readIndexMigrated().firstOrNull { it.id == model.id } ?: model
            val dirCanonical = File(target.dir).canonicalFile
            val entry = File(target.entryFile).canonicalFile
            val underRoot = dirCanonical == rootCanonical ||
                dirCanonical.path.startsWith(rootCanonical.path + File.separator)
            // 只删除位于本仓库根目录下的内容，避免误删用户其他目录
            if (underRoot) {
                when {
                    dirCanonical == importsCanonical -> {
                        // 旧版平铺的 imports 根记录（未迁移成功）：只删除单个文件；ncnn 配对同时删除同名 .bin
                        if (entry.parentFile == importsCanonical) {
                            if (entry.exists()) entry.delete()
                            if (target.formatId == ModelFormat.NCNN.id && entry.name.endsWith(".param")) {
                                val bin = File(entry.parentFile, entry.name.removeSuffix(".param") + ".bin")
                                if (bin.exists()) bin.delete()
                            }
                            // ONNX 模型同时删除同名外置权重 .onnx.data
                            if (target.formatId == ModelFormat.ONNX.id) {
                                val data = File(entry.parentFile, entry.name + ".data")
                                if (data.exists()) data.delete()
                            }
                        }
                    }
                    dirCanonical.parentFile == importsCanonical -> {
                        // 新版独立子目录（imports/<importGroup>/）：入口必须在目录内才整目录删除
                        if (entry.path.startsWith(dirCanonical.path + File.separator) && dirCanonical.exists()) {
                            dirCanonical.deleteRecursively()
                        }
                    }
                    dirCanonical.parentFile == rootCanonical && dirCanonical.exists() -> {
                        // 目录型模型（models/<id>/）：同样要求入口在该目录内，防止异常索引误删其他模型
                        if (entry.path.startsWith(dirCanonical.path + File.separator)) {
                            dirCanonical.deleteRecursively()
                        }
                    }
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "delete model failed: ${model.id}", e)
        }
        saveIndexOrReport(readIndexMigrated().filter { it.id != model.id }, "删除模型「${model.name}」")
        refresh()
    }

    // ---------------------------------------------------------------------

    /** 读取索引并迁移旧版平铺导入记录（F-18）；迁移写回失败时仍返回迁移后的内存记录。 */
    private fun readIndexMigrated(): List<InstalledModel> {
        val raw = readIndex()
        val (migrated, changed) = migrateLegacyImports(raw)
        if (changed) saveIndexOrReport(migrated, "迁移旧版导入模型目录")
        return migrated
    }

    private fun readIndex(): List<InstalledModel> {
        if (!indexFile.exists()) return emptyList()
        return try {
            parseIndexFile(indexFile)
        } catch (e: Exception) {
            Log.w(TAG, "installed.json 解析失败，按空索引处理", e)
            runCatching { indexFile.copyTo(File(root, "installed.json.corrupt"), overwrite = true) }
            emptyList()
        }
    }

    /** 解析索引文件并过滤越界记录；读取失败抛出异常，由调用方决定备份/忽略。 */
    private fun parseIndexFile(file: File): List<InstalledModel> {
        val rootCanonical = root.canonicalFile
        val arr = JSONArray(file.readText(Charsets.UTF_8))
        return (0 until arr.length()).mapNotNull { i ->
            val o = arr.optJSONObject(i) ?: return@mapNotNull null
            val id = o.optString("id")
            if (id.isBlank()) return@mapNotNull null
            val dir = o.optString("dir")
            val entryFile = o.optString("entryFile")
            // 防御被篡改/损坏的索引：dir 与 entryFile 只要有一个不在仓库根目录下就丢弃记录（F-10），
            // 下次写索引时这些脏记录自然被清理，后续 delete() 也不会再接触仓库外路径
            if (!isUnderRoot(rootCanonical, dir) || !isUnderRoot(rootCanonical, entryFile)) {
                Log.w(TAG, "忽略越界索引记录：id=$id dir=$dir entryFile=$entryFile")
                return@mapNotNull null
            }
            InstalledModel(
                id = id,
                name = o.optString("name"),
                task = runCatching { ModelTask.valueOf(o.optString("task")) }.getOrDefault(ModelTask.GENERIC),
                formatId = o.optString("formatId"),
                dir = dir,
                entryFile = entryFile,
                sizeBytes = o.optLong("sizeBytes"),
                addedAt = o.optLong("addedAt"),
                sourceLabel = o.optString("sourceLabel"),
                summary = o.optString("summary"),
                fromCatalog = o.optBoolean("fromCatalog", false),
            )
        }
    }

    /** 路径解析符号链接后是否位于仓库根目录之下（含根目录本身）。 */
    private fun isUnderRoot(rootCanonical: File, path: String): Boolean {
        if (path.isBlank()) return false
        return try {
            val c = File(path).canonicalFile
            c == rootCanonical || c.path.startsWith(rootCanonical.path + File.separator)
        } catch (_: Exception) {
            false
        }
    }

    /**
     * 原子写 installed.json（tmp + ATOMIC_MOVE，失败回退覆盖写）。
     * 返回是否写入成功（F-15）；失败时额外通过 [events] 发一条用户可见提示，避免索引写失败被静默吞掉。
     */
    private fun saveIndexOrReport(list: List<InstalledModel>, what: String): Boolean {
        val ok = saveIndex(list)
        if (!ok) {
            Log.w(TAG, "saveIndex 失败：$what")
            _events.tryEmit("模型索引写入失败（$what）：本次变更可能在重启后丢失，请检查存储空间后重试")
        }
        return ok
    }

    /**
     * 原子写 installed.json（tmp + ATOMIC_MOVE，失败回退覆盖写）。
     * 返回是否写入成功（F-15）：调用方据此记录告警，避免索引写失败被静默吞掉。
     */
    private fun saveIndex(list: List<InstalledModel>): Boolean = try {
        // 覆盖前保留一份最近一次可解析的索引，供索引损坏后回填已下架目录模型元数据（F-10 增强）
        runCatching {
            if (indexFile.exists()) {
                JSONArray(indexFile.readText(Charsets.UTF_8))
                indexFile.copyTo(File(root, "installed.json.bak"), overwrite = true)
            }
        }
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
        true
    } catch (e: Exception) {
        Log.w(TAG, "installed.json 写入失败", e)
        false
    }

    companion object {
        private const val TAG = "ModelStore"
    }
}
