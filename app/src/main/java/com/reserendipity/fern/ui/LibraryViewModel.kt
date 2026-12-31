package com.reserendipity.fern.ui

import android.content.Context
import android.net.Uri
import android.os.StatFs
import android.provider.OpenableColumns
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.reserendipity.fern.AppContainer
import com.reserendipity.fern.core.data.DownloadManager
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.data.sanitizeImportName
import com.reserendipity.fern.core.model.CatalogModel
import com.reserendipity.fern.core.model.DownloadSource
import com.reserendipity.fern.core.model.ModelCatalog
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelProbe
import com.reserendipity.fern.core.model.ModelTask
import com.reserendipity.fern.core.model.ProbeResult
import com.reserendipity.fern.core.model.TfliteTaskProbe
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

enum class DownloadStatus { RUNNING, PAUSED, SUCCEEDED, FAILED }

data class DownloadState(
    val modelId: String,
    val source: DownloadSource,
    val status: DownloadStatus,
    val progress: DownloadManager.Progress? = null,
    val message: String? = null,
)

/** 本地导入 + 格式识别的结果，展示在"识别结果卡片"上。 */
data class ImportOutcome(
    val displayName: String,
    val probe: ProbeResult?,
    val installed: InstalledModel?,
    val error: String? = null,
) {
    val canOpenChat: Boolean
        get() = installed?.task == ModelTask.CHAT &&
            (probe?.format == ModelFormat.GGUF || probe?.format == ModelFormat.LITERT_LM)
    val canOpenUpscale: Boolean
        get() = installed?.task == ModelTask.UPSCALE && probe?.format == ModelFormat.NCNN
    val canOpenClassify: Boolean
        get() = installed?.task == ModelTask.CLASSIFY &&
            (
                probe?.format == ModelFormat.TFLITE ||
                    probe?.format == ModelFormat.EXECUTORCH ||
                    probe?.format == ModelFormat.ONNX
                )
    val canOpenDetect: Boolean
        get() = installed?.task == ModelTask.DETECT && probe?.format == ModelFormat.TFLITE
    val canOpenSegment: Boolean
        get() = installed?.task == ModelTask.SEGMENT && probe?.format == ModelFormat.TFLITE
}

class LibraryViewModel(private val container: AppContainer) : ViewModel() {

    val catalog: List<CatalogModel> = ModelCatalog.models

    val installed: StateFlow<List<InstalledModel>> = container.modelStore.installed

    private val _downloads = MutableStateFlow<Map<String, DownloadState>>(emptyMap())
    val downloads: StateFlow<Map<String, DownloadState>> = _downloads.asStateFlow()

    private val _importing = MutableStateFlow(false)
    val importing: StateFlow<Boolean> = _importing.asStateFlow()

    private val _lastImport = MutableStateFlow<ImportOutcome?>(null)
    val lastImport: StateFlow<ImportOutcome?> = _lastImport.asStateFlow()

    private val _events = MutableSharedFlow<String>(extraBufferCapacity = 8)
    val events: SharedFlow<String> = _events.asSharedFlow()

    private val jobs = mutableMapOf<String, Job>()

    init {
        // ModelStore 的索引写入失败等提示转发到本页 Snackbar（F-15）
        viewModelScope.launch {
            container.modelStore.events.collect { _events.emit(it) }
        }
    }

    // ------------------------------------------------------------- 下载

    fun startDownload(model: CatalogModel, source: DownloadSource) {
        if (jobs[model.id]?.isActive == true) return
        if (source !in model.sources) return
        val prev = _downloads.value[model.id]
        _downloads.update {
            it + (model.id to DownloadState(model.id, source, DownloadStatus.RUNNING, prev?.progress, null))
        }
        jobs[model.id] = viewModelScope.launch {
            try {
                // 首次访问会解析 filesDir 并构造 OkHttpClient，放到 IO 线程（F-22）
                val downloadManager = withContext(Dispatchers.IO) { container.downloadManager }
                downloadManager.download(model, source) { p ->
                    _downloads.update { map ->
                        val cur = map[model.id]
                        if (cur != null && cur.status == DownloadStatus.RUNNING) map + (model.id to cur.copy(progress = p)) else map
                    }
                }
                // DownloadManager 已在下载/续传阶段逐文件校验大小与 SHA-256；
                // 这里只做大小复核并放到 IO 线程，避免对 GB 级模型在主线程重复全量哈希。
                val rec = withContext(Dispatchers.IO) {
                    container.modelStore.registerCatalog(model, source, verifyDigest = false)
                }
                if (rec == null) throw IllegalStateException("下载完成但文件校验失败（缺失、大小或 SHA-256 不符），请重新下载")
                _downloads.update {
                    it + (model.id to DownloadState(model.id, source, DownloadStatus.SUCCEEDED, prev?.progress, null))
                }
                _events.tryEmit("「${model.name}」已安装到本机")
            } catch (e: CancellationException) {
                _downloads.update { map ->
                    val cur = map[model.id]
                    if (cur != null) map + (model.id to cur.copy(status = DownloadStatus.PAUSED, message = "已暂停，再次点击会从断点续传")) else map
                }
                throw e
            } catch (e: Exception) {
                _downloads.update { map ->
                    map + (model.id to DownloadState(model.id, source, DownloadStatus.FAILED, map[model.id]?.progress, e.message ?: "下载失败"))
                }
            } finally {
                jobs.remove(model.id)
            }
        }
    }

    fun pauseDownload(modelId: String) {
        jobs[modelId]?.cancel()
    }

    // ------------------------------------------------------------- 本地导入

    fun importModel(uri: Uri) = importModels(listOf(uri))

    /** 支持一次选择多个文件：如 ONNX 模型 + 同名 .onnx.data 外置权重。 */
    fun importModels(uris: List<Uri>) {
        if (_importing.value || uris.isEmpty()) return
        _importing.value = true
        viewModelScope.launch {
            try {
                val outcome = withContext(Dispatchers.IO) { importBlocking(uris) }
                _lastImport.value = outcome
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _lastImport.value = ImportOutcome("", null, null, e.message ?: "导入失败")
            } finally {
                _importing.value = false
            }
        }
    }

    /** 导入前按所选文件总大小预检剩余空间，避免把大模型拷到一半写满分区。 */
    private fun checkFreeSpace(uris: List<Uri>): String? {
        val resolver = container.appContext.contentResolver
        var totalBytes = 0L
        for (uri in uris) {
            val size = runCatching {
                resolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)?.use { c ->
                    if (c.moveToFirst()) {
                        val idx = c.getColumnIndex(OpenableColumns.SIZE)
                        if (idx >= 0 && !c.isNull(idx)) c.getLong(idx) else 0L
                    } else {
                        0L
                    }
                } ?: 0L
            }.getOrDefault(0L)
            totalBytes += size
        }
        if (totalBytes <= 0L) return null
        // 按模型仓库所在分区（filesDir）的可用空间判断，与暂存目录同分区（F-08）
        val freeBytes = runCatching { StatFs(container.modelStore.rootDir.path).availableBytes }.getOrDefault(Long.MAX_VALUE)
        val margin = 64L * 1024 * 1024
        if (freeBytes >= totalBytes + margin) return null
        return "剩余存储空间不足：所选文件约 ${ModelProbe.formatBytes(totalBytes)}，" +
            "当前可用 ${ModelProbe.formatBytes(freeBytes)}，请清理空间后重试"
    }

    /**
     * 把所选文件拷到仓库同分区暂存目录（F-08：不再走 cacheDir 中转），文件保留最终文件名，
     * 因为 [ModelProbe.probe] 依赖扩展名识别 ncnn / MNN / .pte / .onnx.data 等格式；
     * 「未完成」状态由暂存目录本身表达，落盘时同一分区 rename 到 imports/ 即可。
     * 文件名走与 ModelStore 共用的 [sanitizeImportName]；同批次重名文件放到独立子目录，
     * 避免拷贝阶段互相覆盖（落盘后仍按原名导入）。
     */
    private fun copyToTemp(uri: Uri, stagingDir: File): Pair<String, File> {
        val context = container.appContext
        val resolver = context.contentResolver
        var displayName = "model_${System.currentTimeMillis()}.bin"
        runCatching {
            resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) {
                    val idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (idx >= 0) c.getString(idx)?.takeIf { it.isNotBlank() }?.let { displayName = it }
                }
            }
        }
        val safeName = sanitizeImportName(displayName)
        val first = File(stagingDir, safeName)
        val tmpFile = if (first.exists()) {
            val dupDir = File.createTempFile("import_", "", stagingDir).apply {
                delete()
                mkdirs()
            }
            File(dupDir, safeName)
        } else {
            first
        }
        if (tmpFile.exists()) tmpFile.delete()
        val input = resolver.openInputStream(uri) ?: error("无法读取所选文件：$displayName")
        input.use { ins -> tmpFile.outputStream().use { out -> ins.copyTo(out, 64 * 1024) } }
        return safeName to tmpFile
    }

    private fun importBlocking(uris: List<Uri>): ImportOutcome {
        checkFreeSpace(uris)?.let { return ImportOutcome("", null, null, it) }
        // 暂存目录与 imports/ 同在 filesDir/models 下：拷贝完成后 rename 落盘，峰值不占双倍空间
        val stagingDir = container.modelStore.importStagingDir
        // 清理上次失败/取消留下的暂存文件，避免旧的 .onnx.data 被误当成本次导入的配套权重
        stagingDir.listFiles()?.forEach { runCatching { it.deleteRecursively() } }

        val copied = mutableListOf<Pair<String, File>>()
        for (uri in uris) {
            val (name, tmp) = copyToTemp(uri, stagingDir)
            copied += name to tmp
        }
        // ONNX 外置权重（*.onnx.data）放到最后处理，确保同名 .onnx 已先登记
        val dataFiles = copied.filter { it.first.lowercase(Locale.ROOT).endsWith(".onnx.data") }
        val regularFiles = copied.filterNot { it.first.lowercase(Locale.ROOT).endsWith(".onnx.data") }

        val outcomes = mutableListOf<ImportOutcome>()
        for ((safeName, tmpFile) in regularFiles) {
            if (tmpFile.length() == 0L) {
                tmpFile.delete()
                outcomes += ImportOutcome(safeName, null, null, "所选文件为空")
                continue
            }
            val probe = ModelProbe.probe(tmpFile)
            // TfliteTaskProbe 会构造解释器，耗时较长：在 ModelStore 锁外预探测（F-21）
            val tfliteTask = if (probe.format == ModelFormat.TFLITE) {
                TfliteTaskProbe.probeFile(tmpFile).getOrNull()
            } else {
                null
            }
            val willOverwrite = container.modelStore.importTargetFile(safeName).exists()
            val installed = container.modelStore.registerImport(
                tempFile = tmpFile,
                probe = probe,
                finalName = safeName,
                tfliteTask = tfliteTask,
            )
            if (installed != null && willOverwrite) {
                _events.tryEmit("已覆盖同名导入文件「$safeName」")
            }
            outcomes += ImportOutcome(safeName, probe, installed, null)
        }
        for ((safeName, tmpFile) in dataFiles) {
            if (tmpFile.length() == 0L) {
                tmpFile.delete()
                outcomes += ImportOutcome(safeName, null, null, "所选文件为空")
                continue
            }
            val probe = ModelProbe.probe(tmpFile)
            val willOverwrite = container.modelStore.importTargetFile(safeName).exists()
            val installed = container.modelStore.registerImport(
                tempFile = tmpFile,
                probe = probe,
                finalName = safeName,
            )
            if (installed != null && willOverwrite) {
                _events.tryEmit("已覆盖同名导入文件「$safeName」")
            }
            if (installed != null) {
                val baseProbe = runCatching { ModelProbe.probe(File(installed.entryFile)) }.getOrNull() ?: probe
                outcomes += ImportOutcome(safeName, baseProbe, installed, null)
            } else {
                outcomes += ImportOutcome(
                    safeName,
                    null,
                    null,
                    "已保存外置权重 $safeName，但未找到同名 .onnx 模型：请把同名的 .onnx 与本文件一起多选导入（或先导入 .onnx 再导入本文件）",
                )
            }
        }
        if (outcomes.isEmpty()) return ImportOutcome("", null, null, "未选择文件")
        if (outcomes.size == 1) return outcomes[0]

        // 同一模型（.onnx + .onnx.data）的多个结果合并成一张识别结果卡片
        val merged = LinkedHashMap<String, ImportOutcome>()
        for (o in outcomes) {
            val key = o.installed?.id ?: ("err:" + o.displayName)
            val prev = merged[key]
            if (prev == null) {
                merged[key] = o
            } else {
                merged[key] = o.copy(
                    displayName = listOf(prev.displayName, o.displayName).distinct().joinToString(" + "),
                    probe = o.probe ?: prev.probe,
                    error = null,
                )
            }
        }
        val list = merged.values.toList()
        if (list.size == 1) return list[0]
        _events.tryEmit("已导入 ${list.size} 个文件")
        return list.first().copy(displayName = list.joinToString("、") { it.displayName })
    }

    fun clearImportResult() {
        _lastImport.value = null
    }

    // ------------------------------------------------------------- 删除

    fun deleteModel(model: InstalledModel) {
        viewModelScope.launch {
            withContext(Dispatchers.IO) {
                // 先卸载仍在内存中的对应引擎，再删除磁盘文件，避免引擎与索引状态不一致
                container.releaseModel(model)
                container.modelStore.delete(model)
            }
            _downloads.update { it - model.id }
            _events.tryEmit("已删除「${model.name}」")
        }
    }

    @Volatile
    private var migrationRequested = false

    fun refresh() {
        viewModelScope.launch(Dispatchers.IO) {
            container.modelStore.refresh()
            if (migrationRequested) return@launch
            migrationRequested = true
            // 旧版本导入的 .tflite 一律登记为 CLASSIFY，按真实张量契约迁移一次
            container.modelStore.reclassifyImportedTflite()
        }
    }

    fun notifyMessage(msg: String) {
        _events.tryEmit(msg)
    }

    companion object {
        fun appLabel(context: Context): String = context.packageName
    }
}
