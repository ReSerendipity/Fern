package com.reserendipity.fern.core.data

import android.content.ContextWrapper
import com.reserendipity.fern.core.model.DownloadSource
import com.reserendipity.fern.core.model.ModelCatalog
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelProbe
import com.reserendipity.fern.core.model.ModelTask
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.io.File

/** 纯 JVM 测试：用重写 filesDir 的 ContextWrapper + 临时目录验证 ModelStore 的导入、配对、隐藏、删除与索引健壮性。 */
class ModelStoreTest {
    @get:Rule
    val tmp = TemporaryFolder()

    private class FakeContext(
        private val dir: File,
    ) : ContextWrapper(null) {
        override fun getFilesDir(): File = dir
    }

    private fun newStore(filesDir: File): ModelStore = ModelStore(FakeContext(filesDir))

    // ---------------------------------------------------------------- 合成 ONNX

    private fun varint(
        out: ByteArrayOutputStream,
        value: Int,
    ) {
        var v = value
        while (true) {
            if (v and 0x7F.inv() == 0) {
                out.write(v)
                break
            }
            out.write((v and 0x7F) or 0x80)
            v = v ushr 7
        }
    }

    private fun fieldVarint(
        out: ByteArrayOutputStream,
        field: Int,
        value: Int,
    ) {
        varint(out, (field shl 3) or 0)
        varint(out, value)
    }

    private fun fieldBytes(
        out: ByteArrayOutputStream,
        field: Int,
        payload: ByteArray,
    ) {
        varint(out, (field shl 3) or 2)
        varint(out, payload.size)
        out.write(payload)
    }

    private fun onnxBytes(): ByteArray {
        val graph = ByteArrayOutputStream()
        fieldBytes(graph, 1, ByteArray(0))
        fieldBytes(graph, 2, "main".toByteArray())
        fieldBytes(graph, 5, byteArrayOf(0x08, 0x01))
        val opset = ByteArrayOutputStream()
        fieldBytes(opset, 1, "ai.onnx".toByteArray())
        fieldVarint(opset, 2, 21)
        val model = ByteArrayOutputStream()
        fieldVarint(model, 1, 9)
        fieldBytes(model, 2, "test".toByteArray())
        fieldBytes(model, 7, graph.toByteArray())
        fieldBytes(model, 8, opset.toByteArray())
        return model.toByteArray()
    }

    private fun writeInstalledJson(
        store: ModelStore,
        records: List<InstalledModel>,
    ) {
        val arr = JSONArray()
        records.forEach { m ->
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
        File(store.rootDir, "installed.json").writeText(arr.toString(), Charsets.UTF_8)
    }

    @Test
    fun onnx_import_pairs_external_data_and_refresh_hides_when_data_missing() {
        val filesDir = tmp.newFolder("files-onnx")
        val store = newStore(filesDir)
        val tempDir = tmp.newFolder("temp-onnx")
        val onnxFile = File(tempDir, "mobilenet.onnx").apply { writeBytes(onnxBytes()) }
        val rec = store.registerImport(onnxFile, ModelProbe.probe(onnxFile))
        assertNotNull(rec)
        assertEquals(ModelTask.CLASSIFY, rec!!.task)
        assertEquals(ModelFormat.ONNX.id, rec.formatId)
        val importsDir = File(store.rootDir, "imports")
        val importGroup = File(importsDir, "import-mobilenet.onnx")
        val importedOnnx = File(importGroup, "mobilenet.onnx")
        assertTrue(importedOnnx.exists())
        assertEquals(importGroup.absolutePath, rec.dir)
        assertFalse(File(store.rootDir, "installed.json.tmp").exists())

        val dataTempDir = tmp.newFolder("temp-onnx-data")
        val dataBytes = ByteArray(128) { 3 }
        val dataFileTemp = File(dataTempDir, "mobilenet.onnx.data").apply { writeBytes(dataBytes) }
        val paired = store.registerImport(dataFileTemp, ModelProbe.probe(dataFileTemp))
        assertNotNull(paired)
        assertEquals(rec.id, paired!!.id)
        assertEquals(onnxBytes().size + dataBytes.size.toLong(), paired.sizeBytes)
        assertTrue(paired.summary.contains("含外置权重 mobilenet.onnx.data"))
        val installedData = File(importGroup, "mobilenet.onnx.data")
        assertTrue(installedData.exists())
        assertEquals(1, store.installed.value.size)

        // 缺少配套外置权重后 refresh 不再把该模型视为可用（目录卡片可重新导入/补回）
        assertTrue(installedData.delete())
        store.refresh()
        assertTrue(store.installed.value.isEmpty())

        // delete 仍会清理入口文件与索引（新版独立子目录整目录删除）
        store.delete(paired)
        assertFalse(importedOnnx.exists())
        assertFalse(importGroup.exists())
        assertTrue(store.installed.value.isEmpty())
    }

    @Test
    fun ncnn_single_file_is_saved_then_paired_into_upscale_and_hidden_when_bin_missing() {
        val filesDir = tmp.newFolder("files-ncnn")
        val store = newStore(filesDir)
        val paramDir = tmp.newFolder("temp-param")
        val paramText = "7767517\n2 2\nInput data 0 1 data\nOutput out 1 1 data\n"
        val paramFile = File(paramDir, "tiny.param").apply { writeText(paramText) }
        val single = store.registerImport(paramFile, ModelProbe.probe(paramFile))
        assertNotNull(single)
        assertEquals(ModelTask.GENERIC, single!!.task)
        assertTrue(single.summary.contains("单文件"))
        assertEquals(1, store.installed.value.size)

        val binDir = tmp.newFolder("temp-bin")
        val binBytes = ByteArray(256) { 1 }
        val binFile = File(binDir, "tiny.bin").apply { writeBytes(binBytes) }
        val probeBin = ModelProbe.probe(binFile)
        assertEquals(ModelFormat.NCNN, probeBin.format)
        val paired = store.registerImport(binFile, probeBin)
        assertNotNull(paired)
        assertEquals(ModelTask.UPSCALE, paired!!.task)
        assertTrue(paired.entryFile.endsWith("tiny.param"))
        assertEquals(paramText.toByteArray().size + binBytes.size.toLong(), paired.sizeBytes)
        assertEquals(1, store.installed.value.size)
        assertEquals(
            paired.id,
            store.installed.value
                .single()
                .id,
        )

        val importsDir = File(store.rootDir, "imports")
        val importGroup = File(importsDir, "import-ncnn-tiny")
        assertTrue(File(importGroup, "tiny.param").exists())
        assertTrue(File(importGroup, "tiny.bin").exists())
        assertEquals(importGroup.absolutePath, paired.dir)
        val importedBin = File(importGroup, "tiny.bin")
        assertTrue(importedBin.delete())
        store.refresh()
        assertTrue(store.installed.value.isEmpty())
    }

    @Test
    fun catalog_record_with_missing_companions_is_hidden_and_register_catalog_rejects_incomplete_files() {
        val filesDir = tmp.newFolder("files-catalog")
        val store = newStore(filesDir)
        val spec = ModelCatalog.models.first { it.format == ModelFormat.TFLITE && it.task == ModelTask.CLASSIFY }
        val dir = store.modelDir(spec.id).apply { mkdirs() }
        val entry = File(dir, spec.entryFile).apply { writeBytes(byteArrayOf(1, 2, 3)) }
        writeInstalledJson(
            store,
            listOf(
                InstalledModel(
                    id = spec.id,
                    name = spec.name,
                    task = spec.task,
                    formatId = spec.format.id,
                    dir = dir.absolutePath,
                    entryFile = entry.absolutePath,
                    sizeBytes = spec.totalBytes,
                    addedAt = 1L,
                    sourceLabel = DownloadSource.HF_MIRROR.label,
                    summary = "",
                    fromCatalog = true,
                ),
            ),
        )
        store.refresh()
        assertTrue(store.installed.value.none { it.id == spec.id })
        assertNull(store.registerCatalog(spec, DownloadSource.HF_MIRROR))
    }

    @Test
    fun corrupt_index_is_backed_up_and_treated_as_empty() {
        val filesDir = tmp.newFolder("files-corrupt")
        val store = newStore(filesDir)
        val index = File(store.rootDir, "installed.json").apply { writeText("{not valid json") }
        val reopened = newStore(filesDir)
        assertTrue(reopened.installed.value.isEmpty())
        val corrupt = File(store.rootDir, "installed.json.corrupt")
        assertTrue(corrupt.exists())
        assertEquals("{not valid json", corrupt.readText())
        assertTrue(index.exists())
    }

    @Test
    fun delete_never_removes_files_outside_model_store_roots() {
        val filesDir = tmp.newFolder("files-safety")
        val store = newStore(filesDir)
        val outsideDir = tmp.newFolder("outside-dir")
        val outsideFile = File(outsideDir, "keep.bin").apply { writeBytes(ByteArray(8) { 9 }) }
        val importsDir = File(store.rootDir, "imports").apply { mkdirs() }

        val outsideRecord =
            InstalledModel(
                id = "evil-outside",
                name = "evil",
                task = ModelTask.GENERIC,
                formatId = ModelFormat.TFLITE.id,
                dir = outsideDir.absolutePath,
                entryFile = outsideFile.absolutePath,
                sizeBytes = 8,
                addedAt = 1L,
                sourceLabel = "本地导入",
                summary = "",
                fromCatalog = false,
            )
        writeInstalledJson(store, listOf(outsideRecord))
        store.delete(outsideRecord)
        assertTrue(outsideFile.exists())
        assertTrue(outsideDir.exists())

        // imports 目录记录若指向目录外的入口文件，也不能被删除
        val escapingImports =
            outsideRecord.copy(
                id = "evil-imports",
                dir = importsDir.absolutePath,
                entryFile = outsideFile.absolutePath,
            )
        writeInstalledJson(store, listOf(escapingImports))
        store.delete(escapingImports)
        assertTrue(outsideFile.exists())

        // 目录指向 models 根时不得递归删除整个模型仓库
        val rootRecord =
            outsideRecord.copy(
                id = "evil-root",
                dir = store.rootDir.absolutePath,
                entryFile = outsideFile.absolutePath,
            )
        writeInstalledJson(store, listOf(rootRecord))
        store.delete(rootRecord)
        assertTrue(store.rootDir.exists())
        assertTrue(File(store.rootDir, "imports").exists())
    }

    @Test
    fun out_of_root_index_records_are_dropped_on_refresh() {
        val filesDir = tmp.newFolder("files-traversal-index")
        val store = newStore(filesDir)
        val outsideDir = tmp.newFolder("outside-index-dir")
        val outsideFile = File(outsideDir, "model.onnx").apply { writeBytes(onnxBytes()) }
        val outsideRecord =
            InstalledModel(
                id = "outside-record",
                name = "outside",
                task = ModelTask.CLASSIFY,
                formatId = ModelFormat.ONNX.id,
                dir = outsideDir.absolutePath,
                entryFile = outsideFile.absolutePath,
                sizeBytes = outsideFile.length(),
                addedAt = 1L,
                sourceLabel = "本地导入",
                summary = "",
                fromCatalog = false,
            )
        // 入口文件指向仓库外、或 dir 用 .. 跳出仓库，都应在读取索引时被丢弃（F-10）
        val dotDotRecord =
            outsideRecord.copy(
                id = "dotdot-record",
                dir = File(store.rootDir, "../outside-index-dir").path,
                entryFile = File(store.rootDir, "imports/../../outside-index-dir/model.onnx").path,
            )
        writeInstalledJson(store, listOf(outsideRecord, dotDotRecord))
        store.refresh()
        assertTrue(store.installed.value.isEmpty())
    }

    @Test
    fun sanitize_import_name_blocks_traversal_and_invalid_chars() {
        assertEquals("model_7.bin", sanitizeImportName("..", fallbackMills = 7))
        assertEquals("model_8.bin", sanitizeImportName("   ", fallbackMills = 8))
        assertEquals("model_9.bin", sanitizeImportName(". .", fallbackMills = 9))
        assertEquals("a_b_c_d__.gguf", sanitizeImportName(" a/b\\c:d*?.gguf "))
        assertEquals("line1_line2.onnx", sanitizeImportName("line1\nline2.onnx"))
        val traversal = sanitizeImportName("../../etc/passwd")
        assertFalse(traversal.contains('/'))
        assertFalse(traversal.contains('\\'))
        assertFalse(traversal.startsWith("."))
        assertTrue(traversal.contains("passwd"))
        assertEquals("_.._etc_passwd", traversal) // 分隔符已被替换，开头的点被去掉，只剩普通文件名
    }

    @Test
    fun sanitize_import_name_limits_utf8_bytes_without_breaking_multibyte() {
        // 100 个汉字 = 300 字节 + ".gguf" → 截断到 ≤200 字节且保留扩展名
        val cjk = sanitizeImportName("模".repeat(100) + ".gguf")
        assertTrue(cjk.endsWith(".gguf"))
        assertTrue(cjk.toByteArray(Charsets.UTF_8).size <= 200)
        assertEquals(65, cjk.removeSuffix(".gguf").length) // (200 - 5) / 3 = 65 个汉字

        // emoji 是 4 字节 / 代理对：截断不能切断代理对
        val emoji = sanitizeImportName("😀".repeat(60) + ".bin")
        assertTrue(emoji.endsWith(".bin"))
        assertTrue(emoji.toByteArray(Charsets.UTF_8).size <= 200)
        val base = emoji.removeSuffix(".bin")
        assertEquals(0, base.length % 2) // 代理对成对出现
        assertEquals(49, base.codePointCount(0, base.length)) // (200 - 4) / 4 = 49
        assertFalse(emoji.contains('\uFFFD'))
    }

    @Test
    fun register_import_moves_staging_file_using_final_name() {
        val filesDir = tmp.newFolder("files-staging")
        val store = newStore(filesDir)
        // 暂存目录位于 filesDir/models 下、与 imports 同分区
        assertEquals(File(store.rootDir, "import_tmp").canonicalPath, store.importStagingDir.canonicalPath)
        val staged = File(store.importStagingDir, "mobilenet.onnx.part").apply { writeBytes(onnxBytes()) }
        val rec = store.registerImport(staged, ModelProbe.probe(staged), finalName = "mobilenet.onnx")
        assertNotNull(rec)
        assertTrue(File(store.importsDir, "import-mobilenet.onnx/mobilenet.onnx").exists())
        assertFalse(staged.exists())
        assertEquals(1, store.installed.value.size)

        // finalName 里的路径穿越也会被净化：只落在 imports/<importGroup>/ 下
        val staged2 = File(store.importStagingDir, "evil.onnx").apply { writeBytes(onnxBytes()) }
        val rec2 = store.registerImport(staged2, ModelProbe.probe(staged2), finalName = "../../escape.onnx")
        assertNotNull(rec2)
        val expected = sanitizeImportName("../../escape.onnx")
        val expectedTarget = store.importTargetFile(expected)
        assertTrue(expectedTarget.exists())
        assertEquals(File(store.importsDir, "import-$expected"), expectedTarget.parentFile)
        assertFalse(File(filesDir, "escape.onnx").exists())
        assertEquals(expectedTarget.parentFile!!.canonicalPath, File(rec2!!.entryFile).parentFile!!.canonicalPath)
    }

    @Test
    fun empty_index_recovers_models_from_disk() {
        val filesDir = tmp.newFolder("files-recover")
        val store = newStore(filesDir)
        // 直接往 imports/ 放文件，模拟索引丢失（被清空/损坏）后磁盘仍有模型的情况（F-10 ③）
        File(store.importsDir, "mobilenet.onnx").writeBytes(onnxBytes())
        File(store.importsDir, "mobilenet.onnx.data").writeBytes(ByteArray(128) { 3 })
        File(store.importsDir, "tiny.param").writeText("7767517\n2 2\nInput data 0 1 data\nOutput out 1 1 data\n")
        File(store.importsDir, "tiny.bin").writeBytes(ByteArray(256) { 1 })
        File(store.importsDir, "labels.txt").writeText("a\nb\n")

        store.refresh()

        val ids =
            store.installed.value
                .map { it.id }
                .sorted()
        assertEquals(listOf("import-mobilenet.onnx", "import-ncnn-tiny"), ids)
        val onnx = store.installed.value.first { it.id == "import-mobilenet.onnx" }
        assertEquals(ModelTask.CLASSIFY, onnx.task)
        assertTrue(onnx.summary.contains("含外置权重 mobilenet.onnx.data"))
        assertEquals(onnxBytes().size + 128L, onnx.sizeBytes)
        val ncnn = store.installed.value.first { it.id == "import-ncnn-tiny" }
        assertEquals(ModelTask.UPSCALE, ncnn.task)
        assertTrue(ncnn.entryFile.endsWith("tiny.param"))

        // 旧版平铺磁盘文件在恢复后迁移到各自独立子目录，标签复制到各模型目录且不再共享
        val onnxGroup = File(store.importsDir, "import-mobilenet.onnx")
        val ncnnGroup = File(store.importsDir, "import-ncnn-tiny")
        assertEquals(onnxGroup.absolutePath, onnx.dir)
        assertEquals(ncnnGroup.absolutePath, ncnn.dir)
        assertTrue(File(onnxGroup, "mobilenet.onnx").exists())
        assertTrue(File(onnxGroup, "mobilenet.onnx.data").exists())
        assertTrue(File(ncnnGroup, "tiny.param").exists())
        assertTrue(File(ncnnGroup, "tiny.bin").exists())
        assertTrue(File(onnxGroup, "labels.txt").exists())
        assertTrue(File(ncnnGroup, "labels.txt").exists())
        assertFalse(File(store.importsDir, "labels.txt").exists())

        // 恢复结果已写回索引：重开仓库直接读索引，不再走扫描
        val reopened = newStore(filesDir)
        assertEquals(
            ids,
            reopened.installed.value
                .map { it.id }
                .sorted(),
        )
        assertEquals(
            onnxGroup.absolutePath,
            reopened.installed.value
                .first { it.id == "import-mobilenet.onnx" }
                .dir,
        )
    }

    @Test
    fun corrupt_index_recovers_imports_from_disk_and_backs_up_corrupt() {
        val filesDir = tmp.newFolder("files-corrupt-recover")
        val store = newStore(filesDir)
        File(store.importsDir, "mobilenet.onnx").writeBytes(onnxBytes())
        File(store.rootDir, "installed.json").writeText("{not valid json")

        val reopened = newStore(filesDir)
        assertEquals(1, reopened.installed.value.size)
        assertEquals(
            "import-mobilenet.onnx",
            reopened.installed.value
                .single()
                .id,
        )
        assertTrue(File(store.importsDir, "import-mobilenet.onnx/mobilenet.onnx").exists())
        assertTrue(File(store.rootDir, "installed.json.corrupt").exists())
        assertTrue(File(store.rootDir, "installed.json").readText().contains("import-mobilenet.onnx"))
    }

    @Test
    fun legacy_flat_import_index_is_migrated_to_isolated_directories() {
        val filesDir = tmp.newFolder("files-migrate-legacy")
        val store = newStore(filesDir)
        val importsDir = store.importsDir
        val flatOnnx = File(importsDir, "old.onnx").apply { writeBytes(onnxBytes()) }
        val flatData = File(importsDir, "old.onnx.data").apply { writeBytes(ByteArray(64) { 5 }) }
        val flatParam =
            File(importsDir, "oldnet.param").apply {
                writeText("7767517\n2 2\nInput data 0 1 data\nOutput out 1 1 data\n")
            }
        val flatBin = File(importsDir, "oldnet.bin").apply { writeBytes(ByteArray(256) { 2 }) }
        File(importsDir, "labels.txt").writeText("cat\ndog\n")
        val legacyOnnx =
            InstalledModel(
                id = "import-old.onnx",
                name = "old.onnx",
                task = ModelTask.CLASSIFY,
                formatId = ModelFormat.ONNX.id,
                dir = importsDir.absolutePath,
                entryFile = flatOnnx.absolutePath,
                sizeBytes = flatOnnx.length() + flatData.length(),
                addedAt = 11L,
                sourceLabel = "本地导入",
                summary = "ONNX 模型 · 含外置权重 old.onnx.data",
                fromCatalog = false,
            )
        val legacyNcnn =
            InstalledModel(
                id = "import-ncnn-oldnet",
                name = "oldnet（ncnn 超分）",
                task = ModelTask.UPSCALE,
                formatId = ModelFormat.NCNN.id,
                dir = importsDir.absolutePath,
                entryFile = flatParam.absolutePath,
                sizeBytes = flatParam.length() + flatBin.length(),
                addedAt = 12L,
                sourceLabel = "本地导入",
                summary = "ncnn 图像超分模型（.param + .bin 配对）",
                fromCatalog = false,
            )
        writeInstalledJson(store, listOf(legacyOnnx, legacyNcnn))

        val reopened = newStore(filesDir)
        val byId = reopened.installed.value.associateBy { it.id }
        assertEquals(setOf("import-old.onnx", "import-ncnn-oldnet"), byId.keys)
        val onnxGroup = File(importsDir, "import-old.onnx")
        val ncnnGroup = File(importsDir, "import-ncnn-oldnet")
        assertEquals(onnxGroup.absolutePath, byId.getValue("import-old.onnx").dir)
        assertEquals(File(onnxGroup, "old.onnx").absolutePath, byId.getValue("import-old.onnx").entryFile)
        assertTrue(File(onnxGroup, "old.onnx.data").exists())
        assertEquals(ncnnGroup.absolutePath, byId.getValue("import-ncnn-oldnet").dir)
        assertEquals(File(ncnnGroup, "oldnet.param").absolutePath, byId.getValue("import-ncnn-oldnet").entryFile)
        assertTrue(File(ncnnGroup, "oldnet.bin").exists())
        assertTrue(File(onnxGroup, "labels.txt").exists())
        assertTrue(File(ncnnGroup, "labels.txt").exists())
        assertFalse(flatOnnx.exists())
        assertFalse(flatParam.exists())
        assertFalse(File(importsDir, "labels.txt").exists())
        // 再次刷新保持稳定，不会重复迁移或丢记录
        reopened.refresh()
        assertEquals(
            setOf("import-old.onnx", "import-ncnn-oldnet"),
            reopened.installed.value
                .map { it.id }
                .toSet(),
        )
    }

    @Test
    fun corrupt_index_recovers_delisted_directory_model_from_backup() {
        val filesDir = tmp.newFolder("files-corrupt-delisted")
        val dir = File(filesDir, "models/legacy-model").apply { mkdirs() }
        val entry = File(dir, "model.bin").apply { writeBytes(ByteArray(16) { 7 }) }
        val record =
            InstalledModel(
                id = "legacy-model",
                name = "Legacy Model",
                task = ModelTask.CLASSIFY,
                formatId = ModelFormat.TFLITE.id,
                dir = dir.absolutePath,
                entryFile = entry.absolutePath,
                sizeBytes = 16,
                addedAt = 123L,
                sourceLabel = "内置下载",
                summary = "旧版模型",
                fromCatalog = true,
            )
        val store = newStore(filesDir)
        writeInstalledJson(store, listOf(record))
        File(store.rootDir, "installed.json").copyTo(File(store.rootDir, "installed.json.bak"), overwrite = true)
        File(store.rootDir, "installed.json").writeText("{broken")

        val reopened = newStore(filesDir)
        val restored = reopened.installed.value.single()
        assertEquals("legacy-model", restored.id)
        assertEquals("本地恢复", restored.sourceLabel)
        assertEquals(entry.absolutePath, restored.entryFile)
        assertTrue(File(reopened.rootDir, "installed.json.corrupt").exists())
    }

    @Test
    fun index_write_failure_emits_user_visible_event() {
        val filesDir = tmp.newFolder("files-index-fail")
        val store = newStore(filesDir)
        // 让临时文件路径变成目录，saveIndex 写 tmp 必然失败（F-15）
        File(store.rootDir, "installed.json.tmp").mkdirs()
        val events = mutableListOf<String>()
        val job =
            CoroutineScope(Dispatchers.Unconfined).launch {
                store.events.collect { events += it }
            }
        try {
            val tempDir = tmp.newFolder("temp-index-fail")
            val onnxFile = File(tempDir, "mobilenet.onnx").apply { writeBytes(onnxBytes()) }
            val rec = store.registerImport(onnxFile, ModelProbe.probe(onnxFile))
            assertNotNull(rec)
            assertTrue(
                "应发出索引写入失败提示，实际：$events",
                events.any { it.contains("索引写入失败") && it.contains("导入模型") },
            )
        } finally {
            job.cancel()
        }
    }
}
