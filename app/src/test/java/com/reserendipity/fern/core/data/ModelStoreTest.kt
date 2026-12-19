package com.reserendipity.fern.core.data

import android.content.ContextWrapper
import com.reserendipity.fern.core.model.DownloadSource
import com.reserendipity.fern.core.model.ModelCatalog
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelProbe
import com.reserendipity.fern.core.model.ModelTask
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

    private class FakeContext(private val dir: File) : ContextWrapper(null) {
        override fun getFilesDir(): File = dir
    }

    private fun newStore(filesDir: File): ModelStore = ModelStore(FakeContext(filesDir))

    // ---------------------------------------------------------------- 合成 ONNX

    private fun varint(out: ByteArrayOutputStream, value: Int) {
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

    private fun fieldVarint(out: ByteArrayOutputStream, field: Int, value: Int) {
        varint(out, (field shl 3) or 0)
        varint(out, value)
    }

    private fun fieldBytes(out: ByteArrayOutputStream, field: Int, payload: ByteArray) {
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

    private fun writeInstalledJson(store: ModelStore, records: List<InstalledModel>) {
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
        val importedOnnx = File(importsDir, "mobilenet.onnx")
        assertTrue(importedOnnx.exists())
        assertFalse(File(store.rootDir, "installed.json.tmp").exists())

        val dataTempDir = tmp.newFolder("temp-onnx-data")
        val dataBytes = ByteArray(128) { 3 }
        val dataFileTemp = File(dataTempDir, "mobilenet.onnx.data").apply { writeBytes(dataBytes) }
        val paired = store.registerImport(dataFileTemp, ModelProbe.probe(dataFileTemp))
        assertNotNull(paired)
        assertEquals(rec.id, paired!!.id)
        assertEquals(onnxBytes().size + dataBytes.size.toLong(), paired.sizeBytes)
        assertTrue(paired.summary.contains("含外置权重 mobilenet.onnx.data"))
        val installedData = File(importsDir, "mobilenet.onnx.data")
        assertTrue(installedData.exists())
        assertEquals(1, store.installed.value.size)

        // 缺少配套外置权重后 refresh 不再把该模型视为可用（目录卡片可重新导入/补回）
        assertTrue(installedData.delete())
        store.refresh()
        assertTrue(store.installed.value.isEmpty())

        // delete 仍会清理入口文件与索引
        store.delete(paired)
        assertFalse(importedOnnx.exists())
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
        assertEquals(paired.id, store.installed.value.single().id)

        val importsDir = File(store.rootDir, "imports")
        assertTrue(File(importsDir, "tiny.param").exists())
        val importedBin = File(importsDir, "tiny.bin")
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
                    id = spec.id, name = spec.name, task = spec.task, formatId = spec.format.id,
                    dir = dir.absolutePath, entryFile = entry.absolutePath, sizeBytes = spec.totalBytes,
                    addedAt = 1L, sourceLabel = DownloadSource.HF_MIRROR.label, summary = "", fromCatalog = true,
                )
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

        val outsideRecord = InstalledModel(
            id = "evil-outside", name = "evil", task = ModelTask.GENERIC, formatId = ModelFormat.TFLITE.id,
            dir = outsideDir.absolutePath, entryFile = outsideFile.absolutePath, sizeBytes = 8,
            addedAt = 1L, sourceLabel = "本地导入", summary = "", fromCatalog = false,
        )
        writeInstalledJson(store, listOf(outsideRecord))
        store.delete(outsideRecord)
        assertTrue(outsideFile.exists())
        assertTrue(outsideDir.exists())

        // imports 目录记录若指向目录外的入口文件，也不能被删除
        val escapingImports = outsideRecord.copy(
            id = "evil-imports",
            dir = importsDir.absolutePath,
            entryFile = outsideFile.absolutePath,
        )
        writeInstalledJson(store, listOf(escapingImports))
        store.delete(escapingImports)
        assertTrue(outsideFile.exists())

        // 目录指向 models 根时不得递归删除整个模型仓库
        val rootRecord = outsideRecord.copy(
            id = "evil-root",
            dir = store.rootDir.absolutePath,
            entryFile = outsideFile.absolutePath,
        )
        writeInstalledJson(store, listOf(rootRecord))
        store.delete(rootRecord)
        assertTrue(store.rootDir.exists())
        assertTrue(File(store.rootDir, "imports").exists())
    }
}