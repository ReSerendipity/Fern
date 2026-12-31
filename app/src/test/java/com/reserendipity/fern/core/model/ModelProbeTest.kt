package com.reserendipity.fern.core.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * 纯 JVM 单元测试：用合成文件验证 7 种端侧模型格式识别与 GGUF 元数据解析。
 */
class ModelProbeTest {

    @get:Rule
    val tmp = TemporaryFolder()

    // ------------------------------------------------------------ GGUF

    private fun buildGgufFile(): File {
        val bos = ByteArrayOutputStream()
        fun u32(v: Int) {
            bos.write(byteArrayOf((v and 0xFF).toByte(), ((v shr 8) and 0xFF).toByte(), ((v shr 16) and 0xFF).toByte(), ((v shr 24) and 0xFF).toByte()))
        }
        fun u64(v: Long) {
            u32((v and 0xFFFFFFFFL).toInt())
            u32(((v ushr 32) and 0xFFFFFFFFL).toInt())
        }
        fun str(s: String) {
            val b = s.toByteArray(Charsets.UTF_8)
            u64(b.size.toLong())
            bos.write(b)
        }
        fun kvString(k: String, v: String) {
            str(k)
            u32(8)
            str(v)
        }
        fun kvU32(k: String, v: Int) {
            str(k)
            u32(4)
            u32(v)
        }

        bos.write("GGUF".toByteArray(Charsets.US_ASCII))
        u32(3) // version
        u64(291) // tensor_count
        u64(25) // kv_count

        kvString("general.architecture", "qwen3")
        kvString("general.name", "Qwen3 0.6B")
        kvU32("general.file_type", 15) // Q4_K_M
        kvU32("qwen3.context_length", 40960)
        kvU32("qwen3.embedding_length", 1024)
        kvU32("qwen3.block_count", 28)
        kvString("tokenizer.ggml.model", "gpt2")
        // tokenizer.ggml.tokens：解析器遇到这个键应停止
        str("tokenizer.ggml.tokens")
        u32(9)
        u32(8)
        u64(151936)
        bos.write("x".toByteArray())
        bos.write(ByteArray(4096))

        val f = tmp.newFile("Qwen3-0.6B-Q4_K_M.gguf")
        f.writeBytes(bos.toByteArray())
        return f
    }

    @Test
    fun gguf_magic_and_metadata_are_parsed() {
        val f = buildGgufFile()
        val r = ModelProbe.probe(f)

        assertEquals(ModelFormat.GGUF, r.format)
        assertTrue(r.canRunNow)
        assertTrue(r.confidence.startsWith("A"))
        val meta = r.metadata.toMap()
        assertEquals("v3", meta["GGUF 版本"])
        assertEquals("291", meta["张量数"])
        assertEquals("qwen3", meta["架构"])
        assertEquals("Qwen3 0.6B", meta["模型名称"])
        assertTrue(meta["量化类型"]!!.contains("Q4_K_M"))
        assertEquals("40960 tokens", meta["训练上下文"])
        assertEquals("1024", meta["嵌入维度"])
        assertEquals("28", meta["层数"])
        assertTrue(r.summary.contains("Q4_K_M"))
        assertTrue(r.summary.contains("ctx 40960"))
    }

    @Test
    fun gguf_parser_reads_raw_meta() {
        val meta = GgufParser.parse(buildGgufFile())
        assertNotNull(meta)
        assertEquals(3, meta!!.version)
        assertEquals("qwen3", meta.architecture)
        assertEquals(15, meta.fileType)
        assertEquals(40960L, meta.contextLength)
        assertTrue(meta.scanStoppedEarly)
    }

    @Test
    fun gguf_truncated_header_still_detected_with_warning() {
        val f = tmp.newFile("broken.gguf")
        f.writeBytes("GGUF".toByteArray() + byteArrayOf(3, 0, 0, 0))
        val r = ModelProbe.probe(f)
        assertEquals(ModelFormat.GGUF, r.format)
        assertTrue(r.warnings.isNotEmpty())
    }

    @Test
    fun legacy_ggml_is_not_treated_as_gguf() {
        val f = tmp.newFile("old.bin")
        f.writeBytes("GGML".toByteArray() + ByteArray(64))
        val r = ModelProbe.probe(f)
        assertEquals(ModelFormat.UNKNOWN, r.format)
        assertTrue(r.summary.contains("GGML"))
        assertTrue(r.warnings.first().contains("GGUF"))
    }

    // ------------------------------------------------------------ TFLite

    @Test
    fun tflite_is_detected_by_tfl3_at_offset_4() {
        val f = tmp.newFile("mobile.tflite")
        f.writeBytes(byteArrayOf(0x10, 0, 0, 0) + "TFL3".toByteArray() + ByteArray(64))
        val r = ModelProbe.probe(f)
        assertEquals(ModelFormat.TFLITE, r.format)
        assertTrue(r.confidence.startsWith("B"))
        assertTrue(r.format.extensions.contains("tflite"))
        // .task 是带元数据的 ZIP 包，LiteRT 解释器不能直接加载，不再声明支持
        assertFalse(r.format.extensions.contains("task"))
        assertFalse(r.summary.contains(".task"))
        // TFLite / LiteRT 已接入 litert 2.5.0 解释器
        assertTrue(r.canRunNow)
        assertTrue(r.warnings.any { it.contains("图像分类") })
    }

    @Test
    fun litert_task_bundle_is_rejected_with_clear_hint() {
        val f = tmp.newFile("model.task")
        // ZIP 头（PK\x03\x04）的 LiteRT Task 包
        f.writeBytes(byteArrayOf(0x50, 0x4B, 0x03, 0x04) + ByteArray(64))
        val r = ModelProbe.probe(f)
        assertEquals(ModelFormat.UNKNOWN, r.format)
        assertFalse(r.canRunNow)
        assertTrue(r.summary.contains(".task"))
        assertTrue(r.warnings.any { it.contains(".tflite") })
    }

    // ------------------------------------------------------------ LiteRT-LM

    @Test
    fun litert_lm_zip_container_is_detected() {
        val f = tmp.newFile("gemma.litertlm")
        ZipOutputStream(f.outputStream()).use { zos ->
            zos.putNextEntry(ZipEntry("litertlm_manifest.json"))
            zos.write("{\"version\":1}".toByteArray())
            zos.closeEntry()
        }
        val r = ModelProbe.probe(f)
        assertEquals(ModelFormat.LITERT_LM, r.format)
        assertTrue(r.confidence.startsWith("B"))
        assertEquals("litertlm_manifest.json", r.metadata.toMap()["首个条目"])
        // LiteRT-LM 已接入 litertlm-android 运行时，导入后可进入对话页
        assertTrue(r.canRunNow)
        assertTrue(r.warnings.isEmpty())
    }

    // ------------------------------------------------------------ ONNX（手工构造 protobuf）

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

    private fun buildOnnxProto(): ByteArray {
        val graph = ByteArrayOutputStream()
        // node ×2
        fieldBytes(graph, 1, ByteArray(0))
        fieldBytes(graph, 1, ByteArray(0))
        // graph name
        fieldBytes(graph, 2, "main_graph".toByteArray())
        // initializer ×1
        fieldBytes(graph, 5, byteArrayOf(0x08, 0x01))

        val opset = ByteArrayOutputStream()
        fieldBytes(opset, 1, "ai.onnx".toByteArray())
        fieldVarint(opset, 2, 21)

        val model = ByteArrayOutputStream()
        fieldVarint(model, 1, 9) // ir_version
        fieldBytes(model, 2, "pytorch".toByteArray()) // producer_name
        fieldBytes(model, 7, graph.toByteArray()) // graph
        fieldBytes(model, 8, opset.toByteArray()) // opset_import
        return model.toByteArray()
    }

    @Test
    fun onnx_protobuf_structure_is_parsed() {
        val f = tmp.newFile("encoder.onnx")
        f.writeBytes(buildOnnxProto())
        val r = ModelProbe.probe(f)

        assertEquals(ModelFormat.ONNX, r.format)
        assertTrue(r.confidence.startsWith("A"))
        val meta = r.metadata.toMap()
        assertEquals("9", meta["IR 版本"])
        assertEquals("pytorch", meta["producer"])
        assertEquals("main_graph", meta["graph 名称"])
        assertEquals("2", meta["节点数"])
        assertEquals("1", meta["initializer 数"])
        assertEquals("ai.onnx v21", meta["opset"])
        assertTrue(r.summary.contains("IR 9"))
        assertTrue(r.summary.contains("2 节点"))
    }

    @Test
    fun onnx_detected_by_structure_even_without_extension() {
        val f = tmp.newFile("mystery_model.bin")
        f.writeBytes(buildOnnxProto())
        val r = ModelProbe.probe(f)
        assertEquals(ModelFormat.ONNX, r.format)
        assertTrue(r.confidence.startsWith("B"))
    }

    @Test
    fun fake_onnx_with_garbage_falls_back_to_extension_warning() {
        val f = tmp.newFile("fake.onnx")
        f.writeText("this is definitely not a protobuf onnx model")
        val r = ModelProbe.probe(f)
        assertEquals(ModelFormat.ONNX, r.format)
        assertTrue(r.confidence.startsWith("C"))
        assertTrue(r.warnings.isNotEmpty())
    }

    // ------------------------------------------------------------ ncnn

    @Test
    fun ncnn_param_magic_is_detected() {
        val f = tmp.newFile("mobilenet.param")
        f.writeText("7767517\n3 4\nInput            data             0 1 data\nConvolution      conv1            1 1 data conv1_blob\n")
        val r = ModelProbe.probe(f)
        assertEquals(ModelFormat.NCNN, r.format)
        assertTrue(r.confidence.startsWith("A"))
        val meta = r.metadata.toMap()
        assertEquals("3", meta["层数(layer_count)"])
        assertEquals("4", meta["blob 数(blob_count)"])
        assertTrue(meta["配对权重 .bin"]!!.contains("未找到"))
        assertTrue(r.warnings.any { it.contains(".bin") })
        // ncnn 已接入运行时：probe 标记为可运行，并提示需要 .param + 同名 .bin 同目录
        assertTrue(r.canRunNow)
        assertTrue(r.warnings.any { it.contains("运行时已接入") })
    }

    @Test
    fun ncnn_bin_pairs_with_sibling_param() {
        val param = tmp.newFile("mn.param")
        param.writeText("7767517\n1 1\nInput data 0 1 data\n")
        tmp.newFile("mn.bin").writeBytes(ByteArray(32))
        val r = ModelProbe.probe(File(param.parentFile, "mn.bin"))
        assertEquals(ModelFormat.NCNN, r.format)
        assertTrue(r.confidence.startsWith("B"))
        assertTrue(r.canRunNow)
    }

    @Test
    fun ncnn_bin_without_sibling_param_is_still_an_ncnn_candidate() {
        // 本地导入时 .bin 先落在独立临时目录，看不到同名 .param；仍需判为 ncnn 候选，
        // 由 ModelStore.registerImport 在落盘后与已导入的 .param 配对。
        val lone = tmp.newFile("lonely.bin")
        lone.writeBytes(ByteArray(64) { 7 })
        val r = ModelProbe.probe(lone)
        assertEquals(ModelFormat.NCNN, r.format)
        assertTrue(r.confidence.startsWith("C"))
        assertTrue(r.summary.contains("候选"))
        assertTrue(r.warnings.any { it.contains(".param") })
    }

    // ------------------------------------------------------------ ExecuTorch

    @Test
    fun executorch_is_detected_by_et12_at_offset_4() {
        val f = tmp.newFile("model.pte")
        f.writeBytes(byteArrayOf(0x3C, 0, 0, 0) + "ET12".toByteArray() + ByteArray(64))
        val r = ModelProbe.probe(f)
        assertEquals(ModelFormat.EXECUTORCH, r.format)
        assertTrue(r.confidence.startsWith("B"))
        assertEquals("FlatBuffer (ET12)", r.metadata.toMap()["容器"])
        // ExecuTorch 已接入 executorch-android-qnn 1.5.1（XNNPACK CPU + QNN NPU）
        assertTrue(r.canRunNow)
        assertTrue(r.warnings.any { it.contains("图像分类") })
    }

    @Test
    fun mnn_and_executorch_are_identified_by_extension() {
        val mnn = tmp.newFile("mobilenet.mnn").apply { writeBytes(ByteArray(128)) }
        val rm = ModelProbe.probe(mnn)
        assertEquals(ModelFormat.MNN, rm.format)
        assertTrue(rm.confidence.startsWith("C"))
        // MNN 已接入 libllm 运行时，但只支持目录模型；单文件 .mnn 仅保存，不能直接运行
        assertFalse(rm.canRunNow)
        assertTrue(rm.warnings.any { it.contains("目录形式") })
        assertTrue(rm.warnings.any { it.contains("不能直接加载运行") })

        val pte = tmp.newFile("llama.pte").apply { writeBytes(ByteArray(128)) }
        val rp = ModelProbe.probe(pte)
        assertEquals(ModelFormat.EXECUTORCH, rp.format)
        assertTrue(rp.confidence.startsWith("C"))
        assertTrue(rp.canRunNow)
        assertTrue(rp.warnings.any { it.contains("ET12") })
    }

    @Test
    fun onnx_external_data_file_is_recognized_and_pairs_with_sibling() {
        val data = tmp.newFile("mobilenet.onnx.data").apply { writeBytes(ByteArray(48)) }
        val lone = ModelProbe.probe(data)
        assertEquals(ModelFormat.ONNX, lone.format)
        assertTrue(lone.confidence.startsWith("B"))
        assertEquals("ONNX 外置权重（.onnx.data）", lone.metadata.toMap()["类型"])
        assertTrue(lone.metadata.toMap()["同名模型"]!!.contains("未找到"))
        assertTrue(lone.summary.contains("外置权重"))
        assertFalse(lone.canRunNow)
        assertTrue(lone.warnings.any { it.contains(".onnx") && it.contains("一起导入") })

        val base = tmp.newFile("mobilenet.onnx").apply { writeBytes(buildOnnxProto()) }
        val paired = ModelProbe.probe(data)
        assertFalse(paired.canRunNow)
        assertTrue(paired.metadata.toMap()["同名模型"]!!.contains("已找到"))
        assertTrue(paired.metadata.toMap()["同名模型"]!!.contains("mobilenet.onnx"))
        // 从 .onnx 侧探测也能看到同名 .onnx.data
        val fromBase = ModelProbe.probe(base)
        assertTrue(fromBase.canRunNow)
        assertTrue(fromBase.warnings.any { it.contains("外置权重") && it.contains("mobilenet.onnx.data") })
        assertTrue(fromBase.warnings.any { it.contains("float16") && it.contains("XNNPACK") && it.contains("NNAPI") })
    }

    // ------------------------------------------------------------ 其他

    @Test
    fun unknown_file_is_unknown() {
        val f = tmp.newFile("notes.txt").apply { writeText("hello world") }
        val r = ModelProbe.probe(f)
        assertEquals(ModelFormat.UNKNOWN, r.format)
        assertTrue(r.warnings.isNotEmpty())
    }

    @Test
    fun all_seven_formats_are_declared_and_runnable() {
        assertEquals(7, ModelFormat.all.size)
        assertEquals(7, ModelFormat.all.map { it.id }.toSet().size)
        assertTrue(ModelFormat.GGUF.runnableInApp)
        assertTrue(ModelFormat.ONNX.runnableInApp)
        assertTrue(ModelFormat.LITERT_LM.runnableInApp)
        assertTrue(ModelFormat.MNN.runnableInApp)
        assertTrue(ModelFormat.TFLITE.runnableInApp)
        assertTrue(ModelFormat.NCNN.runnableInApp)
        assertTrue(ModelFormat.EXECUTORCH.runnableInApp)
        assertTrue(ModelFormat.all.all { it.runnableInApp })
    }

    @Test
    fun unknown_file_lists_only_supported_formats() {
        val f = tmp.newFile("archive.unknown").apply { writeText("not a model") }
        val r = ModelProbe.probe(f)
        assertEquals(ModelFormat.UNKNOWN, r.format)
        assertTrue(r.summary.contains("7 种端侧模型格式"))
        assertTrue(r.warnings.joinToString().contains("ExecuTorch"))
    }
}
