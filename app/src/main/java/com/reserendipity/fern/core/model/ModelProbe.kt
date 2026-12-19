package com.reserendipity.fern.core.model

import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import kotlin.math.min

/** 一次格式探测的完整结果，直接渲染在"识别结果卡片"上。 */
data class ProbeResult(
    val format: ModelFormat,
    val confidence: String,
    val detector: String,
    val sizeBytes: Long,
    val metadata: List<Pair<String, String>>,
    val summary: String,
    val warnings: List<String> = emptyList(),
) {
    val canRunNow: Boolean get() = format.runnableInApp
}

/**
 * 8 种端侧模型格式的探测器。
 *
 * 优先级：确定性 magic / 结构解析（A、B 级）> 扩展名推断（C 级）。
 * ONNX / MNN / ExecuTorch 没有公开的 4 字节 magic，因此分别采用
 * protobuf 结构探测、扩展名 + 上下文推断，并在置信度字段里明确标注。
 */
object ModelProbe {

    private const val HEADER_READ = 8192

    fun probe(file: File): ProbeResult {
        val size = file.length()
        if (!file.exists() || size == 0L) {
            return ProbeResult(
                ModelFormat.UNKNOWN, "—", "空文件", size, emptyList(), "文件不存在或为空"
            )
        }

        val name = file.name
        val ext = name.substringAfterLast('.', "").lowercase()
        val header = readHeader(file, HEADER_READ)

        // 0) ONNX 外置权重文件：*.onnx.data（需与同名 .onnx 模型一起使用）
        if (name.lowercase().endsWith(".onnx.data")) {
            val onnxName = name.dropLast(".data".length)
            val base = File(file.parentFile, onnxName)
            val hasBase = base.exists() && base.length() > 0L
            return ProbeResult(
                format = ModelFormat.ONNX,
                confidence = "B · .onnx.data 命名",
                detector = "文件名后缀 *.onnx.data + 同名模型检查",
                sizeBytes = size,
                metadata = listOf(
                    "类型" to "ONNX 外置权重（.onnx.data）",
                    "同名模型" to if (hasBase) "已找到（$onnxName，${formatBytes(base.length())}）" else "未找到（需同时导入同名 $onnxName）",
                ),
                summary = "ONNX 外置权重文件（.onnx.data）",
                warnings = listOf(
                    "这是 ONNX 外置权重文件，不能单独运行：需与同名 $onnxName 一起导入并放在同一目录，" +
                        "分类页加载时会由 ONNX Runtime 自动关联",
                ),
            )
        }

        // 1) GGUF
        if (header.size >= 4 && header[0] == 'G'.code.toByte() && header[1] == 'G'.code.toByte() &&
            header[2] == 'U'.code.toByte() && header[3] == 'F'.code.toByte()
        ) {
            return probeGguf(file, size)
        }

        // 2) 旧版 GGML（不在 8 种格式内，给出转换提示）
        if (header.size >= 4 && header[0] == 'G'.code.toByte() && header[1] == 'G'.code.toByte() &&
            header[2] == 'M'.code.toByte() && header[3] == 'L'.code.toByte()
        ) {
            return ProbeResult(
                ModelFormat.UNKNOWN, "A · 文件头 magic", "文件头 GGML", size,
                listOf("识别" to "旧版 GGML 权重"),
                "旧版 GGML 格式（非 GGUF）",
                listOf("旧版 GGML 已淘汰，请转换为 GGUF 后再在 Fern 中加载"),
            )
        }

        // 3) safetensors：前 8 字节为 header 长度（小端 u64），随后是 JSON
        probeSafetensors(file, size, header)?.let { return it }

        // 4) TFLite / LiteRT：FlatBuffer 偏移 4 字节处为 "TFL3"
        if (header.size >= 8 &&
            header[4] == 'T'.code.toByte() && header[5] == 'F'.code.toByte() &&
            header[6] == 'L'.code.toByte() && header[7] == '3'.code.toByte()
        ) {
            return ProbeResult(
                ModelFormat.TFLITE, "B · 文件头特征", "FlatBuffer 标识 TFL3 @ offset 4", size,
                listOf("容器" to "FlatBuffer (TFL3)"),
                "TFLite / LiteRT 模型（.tflite/.task）",
                listOf("LiteRT 运行时已接入（litert 1.4.2，CPU/XNNPACK）：float32 NHWC 输入的 .tflite 图像分类模型可在「图像分类」页加载，带 Detection_PostProcess 的 4 输出检测模型（如 EfficientDet-Lite0 int8）可在「目标检测」页加载，单输出 [1,H,W,C] float32 多类掩码模型（如 MediaPipe Selfie Multiclass 256×256 → 6 类）可在「图像分割」页加载；同目录 labels.txt / coco_labels.txt / imagenet_classes.txt 可提供类别名；其它结构模型仅保存"),
            )
        }

        // 4b) ExecuTorch：FlatBuffer 偏移 4 字节处为文件标识 "ET12"
        if (header.size >= 8 &&
            header[4] == 'E'.code.toByte() && header[5] == 'T'.code.toByte() &&
            header[6] == '1'.code.toByte() && header[7] == '2'.code.toByte()
        ) {
            return ProbeResult(
                ModelFormat.EXECUTORCH, "B · 文件头特征", "FlatBuffer 标识 ET12 @ offset 4", size,
                listOf("容器" to "FlatBuffer (ET12)"),
                "ExecuTorch 程序（.pte）",
                listOf("ExecuTorch 运行时已接入（executorch-android 1.5.1 + XNNPACK）：输入 1×3×384×384 float32（NCHW）、1000 类输出的 EfficientNetV2-S 图像分类 .pte 可在「图像分类」页加载，同目录 imagenet_classes.txt / labels.txt / classes.txt 可提供类别名；其它模型结构仅保存"),
            )
        }

        // 5) LiteRT-LM：zip 容器，内含 litertlm_manifest.json
        probeLitertLm(file, size, header, ext)?.let { return it }

        // 6) ONNX：protobuf 结构探测
        val onnx = probeOnnx(file)
        if (onnx != null) {
            val meta = mutableListOf<Pair<String, String>>()
            meta += "IR 版本" to onnx.irVersion.toString()
            onnx.producer?.takeIf { it.isNotBlank() }?.let { meta += "producer" to it }
            onnx.graphName?.takeIf { it.isNotBlank() }?.let { meta += "graph 名称" to it }
            meta += "节点数" to onnx.nodeCount.toString()
            meta += "initializer 数" to onnx.initializerCount.toString()
            if (onnx.opsets.isNotEmpty()) meta += "opset" to onnx.opsets.joinToString(", ")
            return ProbeResult(
                format = ModelFormat.ONNX,
                confidence = if (ext == "onnx") "A · protobuf 结构 + 扩展名" else "B · protobuf 结构",
                detector = "ONNX ModelProto 字段解析",
                sizeBytes = size,
                metadata = meta,
                summary = buildString {
                    append("ONNX 模型 · IR ")
                    append(onnx.irVersion)
                    if (onnx.opsets.isNotEmpty()) append(" · opset ").append(onnx.opsets.first())
                    if (onnx.nodeCount > 0) append(" · ").append(onnx.nodeCount).append(" 节点")
                },
                warnings = buildList {
                    if (ext != "onnx") add("扩展名不是 .onnx，但内容符合 ONNX ModelProto 结构")
                    add("ONNX 运行时已接入（ONNX Runtime 1.20.0）：单输入单输出 float32 / float16 / int8 / uint8 图像分类模型可在「图像分类」页加载（NCHW/NHWC 自适应，可选 CPU / XNNPACK / NNAPI 后端，量化 I/O 自动解析 scale/zero_point）；带外置权重的模型请把同名 .onnx.data 与 .onnx 一起导入；同目录 imagenet_classes.txt / labels.txt / classes.txt 可提供类别名；语音模型（SenseVoice / VITS，sherpa-onnx）请使用内置下载")
                    val dataFile = File(file.path + ".data")
                    if (dataFile.exists() && dataFile.length() > 0L) {
                        add("检测到外置权重文件 ${dataFile.name}（${formatBytes(dataFile.length())}），请一并保留")
                    }
                },
            )
        }

        // 7) ncnn：.param 文本首行为 "7767517"；.bin 需与同名 .param 配对
        if (ext == "param") {
            val text = String(header, Charsets.UTF_8).trimStart()
            if (text.startsWith("7767517")) {
                val lines = text.lineSequence().take(3).toList()
                val counts = lines.getOrNull(1)?.trim()?.split(Regex("\\s+")) ?: emptyList()
                val meta = mutableListOf<Pair<String, String>>("param 魔数" to "7767517")
                if (counts.size >= 2) {
                    meta += "层数(layer_count)" to counts[0]
                    meta += "blob 数(blob_count)" to counts[1]
                }
                val binFile = File(file.parentFile, file.name.removeSuffix(".param") + ".bin")
                meta += "配对权重 .bin" to if (binFile.exists()) "已找到（${formatBytes(binFile.length())}）" else "未找到"
                return ProbeResult(
                    ModelFormat.NCNN, "A · 文本魔数", "ncnn param 魔数 7767517", size, meta,
                    "ncnn 模型定义（.param）" + if (binFile.exists()) " + 权重（.bin）" else "（缺少 .bin）",
                    buildList {
                        if (!binFile.exists()) add("未找到同名 .bin 权重文件，模型无法完整运行")
                        add("ncnn 运行时已接入（ncnn 20261020，Vulkan/CPU）：Real-ESRGAN 等单输入单输出超分网络可在「图像超分」页加载，需 .param 与同名 .bin 同目录")
                    },
                )
            }
        }
        if (ext == "bin") {
            val param = File(file.parentFile, file.name.removeSuffix(".bin") + ".param")
            if (param.exists() && String(readHeader(param, 64), Charsets.UTF_8).trimStart().startsWith("7767517")) {
                return ProbeResult(
                    ModelFormat.NCNN, "B · 与同名 .param 配对", "同名 .param 魔数 7767517", size,
                    listOf("配对定义" to param.name),
                    "ncnn 权重文件（.bin），与 ${param.name} 配对",
                    listOf("ncnn 运行时已接入（ncnn 20261020，Vulkan/CPU）：与同名 .param 一起导入后可在「图像超分」页加载"),
                )
            }
            // 导入时文件先拷到独立临时目录，此时看不到已导入的同名 .param；按扩展名给出候选结果，
            // 由 ModelStore.registerImport 在真正落盘后检查同名 .param 是否已存在并完成配对。
            return ProbeResult(
                ModelFormat.NCNN, "C · 扩展名推断（未找到同名 .param）", ".bin 扩展名", size,
                listOf("配对定义" to "未在同目录找到同名 .param"),
                "ncnn 权重候选（.bin），需与同名 .param 配对",
                listOf(
                    "ncnn 权重 .bin 无公开文件头，此结果按扩展名给出",
                    "请再导入同名 .param（或使用内置下载）；配对成功后可在「图像超分」页加载",
                    "若该文件并非 ncnn 权重，可删除此导入记录",
                ),
            )
        }

        // 8) 扩展名推断类：MNN / ExecuTorch
        if (ext == "mnn") {
            return ProbeResult(
                ModelFormat.MNN, "C · 扩展名推断", ".mnn 扩展名", size,
                listOf("容器" to "MNN 模型文件"),
                "MNN 模型（.mnn）",
                listOf(
                    "MNN 无公开 4 字节 magic，此结果按扩展名给出",
                    "运行时已接入 MNN 3.6.2 libllm；对话模型为目录形式（config.json + llm.mnn + 权重 + tokenizer），单文件 .mnn 仅识别保存",
                ),
            )
        }
        if (ext == "pte") {
            return ProbeResult(
                ModelFormat.EXECUTORCH, "C · 扩展名推断", ".pte 扩展名", size,
                listOf("容器" to "ExecuTorch 程序（.pte）"),
                "ExecuTorch 模型（.pte）",
                listOf(
                    "未检测到 FlatBuffer 标识 ET12，文件可能不是有效的 ExecuTorch 程序或版本标识不同；此结果按扩展名给出",
                    "ExecuTorch 运行时已接入（1.5.1 + XNNPACK）：输入 1×3×384×384 的 EfficientNetV2-S 图像分类契约可在「图像分类」页尝试加载",
                ),
            )
        }
        if (ext == "onnx") {
            return ProbeResult(
                ModelFormat.ONNX, "C · 仅扩展名", ".onnx 扩展名（结构解析未通过）", size,
                emptyList(), "ONNX 模型（.onnx，未通过结构校验）",
                listOf("protobuf 结构解析失败：文件可能损坏、被截断，或只是改了扩展名"),
            )
        }

        return ProbeResult(
            ModelFormat.UNKNOWN, "—", "无匹配特征", size, emptyList(),
            "未识别为 8 种端侧模型格式之一",
            listOf("支持识别：GGUF / LiteRT-LM / TFLite / ONNX / MNN / ncnn / ExecuTorch / safetensors"),
        )
    }

    // ---------------------------------------------------------------------

    private fun probeGguf(file: File, size: Long): ProbeResult {
        val meta = GgufParser.parse(file)
            ?: return ProbeResult(
                ModelFormat.GGUF, "A · 文件头 magic（元数据损坏）", "文件头 GGUF", size,
                listOf("版本" to "未知"), "GGUF 文件（元数据解析失败）",
                listOf("文件头是 GGUF，但元数据 KV 读取失败，文件可能损坏或被截断"),
            )

        val rows = mutableListOf<Pair<String, String>>()
        rows += "GGUF 版本" to "v${meta.version}"
        rows += "张量数" to meta.tensorCount.toString()
        rows += "元数据 KV 数" to meta.kvCount.toString()
        meta.architecture?.let { rows += "架构" to it }
        meta.name?.let { rows += "模型名称" to it }
        meta.fileType?.let { rows += "量化类型" to "${GgufParser.ftypeName(it)}（file_type=$it）" }
        meta.contextLength?.let { rows += "训练上下文" to "$it tokens" }
        meta.embeddingLength?.let { rows += "嵌入维度" to it.toString() }
        meta.blockCount?.let { rows += "层数" to it.toString() }
        meta.expertCount?.let { rows += "专家数(总/激活)" to "$it / ${meta.expertUsedCount ?: "?"}" }
        meta.tokenizerModel?.let { rows += "Tokenizer" to it }

        val summary = buildString {
            append("GGUF v").append(meta.version)
            meta.architecture?.let { append(" · ").append(it) }
            meta.fileType?.let { append(" · ").append(GgufParser.ftypeName(it)) }
            meta.contextLength?.let { append(" · ctx ").append(it) }
        }
        val warnings = buildList {
            if (meta.version !in 2..3) add("GGUF v${meta.version} 不是已知的 v2/v3，加载可能失败")
            if (meta.tensorCount <= 0) add("张量数为 0，文件可能不完整")
        }
        return ProbeResult(
            ModelFormat.GGUF, "A · 文件头 magic + 元数据解析", "GGUF v${meta.version} 头 + KV 元数据", size,
            rows, summary, warnings,
        )
    }

    private fun probeSafetensors(file: File, size: Long, header: ByteArray): ProbeResult? {
        if (size < 16) return null
        try {
            RandomAccessFile(file, "r").use { raf ->
                val lenBytes = ByteArray(8)
                raf.readFully(lenBytes)
                val headerLen = leLong(lenBytes)
                if (headerLen < 2 || headerLen > size - 8 || headerLen > 512L * 1024 * 1024) return null

                val readLen = min(headerLen, 1024L * 1024).toInt()
                val jsonBytes = ByteArray(readLen)
                raf.readFully(jsonBytes)
                val jsonText = String(jsonBytes, Charsets.UTF_8)
                val looksJson = jsonText.trimStart().startsWith("{") &&
                    jsonText.contains("\"dtype\"") && jsonText.contains("\"data_offsets\"")
                if (!looksJson) return null

                val meta = mutableListOf<Pair<String, String>>()
                meta += "header 长度" to "$headerLen 字节"
                var tensorCount = 0
                val dtypes = sortedSetOf<String>()
                if (headerLen <= 8L * 1024 * 1024) {
                    try {
                        val obj = JSONObject(jsonText)
                        val keys = obj.keys()
                        while (keys.hasNext()) {
                            val k = keys.next()
                            if (k == "__metadata__") continue
                            val t = obj.optJSONObject(k) ?: continue
                            tensorCount++
                            t.optString("dtype").takeIf { it.isNotBlank() }?.let { dtypes.add(it) }
                        }
                        val md = obj.optJSONObject("__metadata__")
                        if (md != null) {
                            meta += "__metadata__ 键数" to md.length().toString()
                            md.keys().asSequence().take(4).forEach { k -> meta += "meta.$k" to md.optString(k).take(48) }
                        }
                    } catch (_: Exception) {
                        // 解析失败时退回特征匹配
                    }
                }
                meta += "张量数" to if (tensorCount > 0) tensorCount.toString() else "（header 未完整解析）"
                if (dtypes.isNotEmpty()) meta += "dtype" to dtypes.joinToString(", ")
                meta += "数据区大小" to formatBytes(size - 8 - headerLen)
                return ProbeResult(
                    ModelFormat.SAFETENSORS, "B · header 长度 + JSON 结构", "safetensors JSON header", size, meta,
                    "safetensors 原始权重（$tensorCount 个张量）",
                    listOf("safetensors 是权重容器，不能直接在端侧推理；请转换为 GGUF（llama.cpp）或 ONNX（onnxruntime/sherpa-onnx）"),
                )
            }
        } catch (_: Exception) {
            return null
        }
    }

    private fun probeLitertLm(file: File, size: Long, header: ByteArray, ext: String): ProbeResult? {
        val isZip = header.size >= 4 && header[0] == 0x50.toByte() && header[1] == 0x4B.toByte()
        var zipEntryHint: String? = null
        if (isZip && header.size >= 30) {
            // 解析第一个 ZIP local file header 的文件名（offset 26: name length, offset 30: name）
            val nameLen = (header[26].toInt() and 0xFF) or ((header[27].toInt() and 0xFF) shl 8)
            if (nameLen in 1..256 && 30 + nameLen <= header.size) {
                zipEntryHint = String(header, 30, nameLen, Charsets.UTF_8)
            }
        }
        val hintLower = zipEntryHint?.lowercase().orEmpty()
        val headerText = String(header, Charsets.ISO_8859_1).lowercase()
        val matched = hintLower.contains("litertlm") || headerText.contains("litertlm_manifest")
        if (matched || ext == "litertlm") {
            val meta = mutableListOf<Pair<String, String>>()
            meta += "容器" to if (isZip) "ZIP（内含 litertlm_manifest.json 等）" else "单文件"
            zipEntryHint?.let { meta += "首个条目" to it }
            return ProbeResult(
                ModelFormat.LITERT_LM,
                if (matched) "B · ZIP 条目 / 清单匹配" else "C · 扩展名推断",
                if (matched) "ZIP 条目含 litertlm / manifest" else ".litertlm 扩展名",
                size, meta, "LiteRT-LM 模型包（Google 端侧 LLM 格式）",
                emptyList(),
            )
        }
        return null
    }

    // ---------------------------------------------------------------------
    // 极简 protobuf wire 读取（只服务 ONNX 结构探测）
    // ---------------------------------------------------------------------

    private data class OnnxInfo(
        val irVersion: Long,
        val producer: String?,
        val graphName: String?,
        val nodeCount: Int,
        val initializerCount: Int,
        val opsets: List<String>,
    )

    private fun probeOnnx(file: File): OnnxInfo? {
        return try {
            RandomAccessFile(file, "r").use { raf ->
                val end = raf.length()
                var irVersion = -1L
                var producer: String? = null
                var graphName: String? = null
                var nodeCount = 0
                var initializerCount = 0
                val opsets = mutableListOf<String>()
                var sawGraph = false
                var guard = 0

                while (raf.filePointer < end && guard++ < 64) {
                    val tag = readVarint(raf) ?: break
                    val field = (tag ushr 3).toInt()
                    val wire = (tag and 7L).toInt()
                    when (wire) {
                        0 -> {
                            val v = readVarint(raf) ?: break
                            if (field == 1) irVersion = v
                        }
                        1 -> skipFully(raf, 8)
                        5 -> skipFully(raf, 4)
                        2 -> {
                            val len = readVarint(raf) ?: break
                            val start = raf.filePointer
                            if (len < 0 || start + len > end) break
                            when (field) {
                                2 -> producer = readShortString(raf, len, 512)
                                7 -> {
                                    sawGraph = true
                                    val g = parseGraph(raf, start, len)
                                    graphName = g.first
                                    nodeCount = g.second
                                    initializerCount = g.third
                                }
                                8 -> parseOpset(raf, start, len)?.let { opsets.add(it) }
                            }
                            raf.seek(start + len)
                        }
                        else -> break
                    }
                }

                if (irVersion in 1..64 && sawGraph) {
                    OnnxInfo(irVersion, producer, graphName, nodeCount, initializerCount, opsets)
                } else {
                    null
                }
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun parseGraph(raf: RandomAccessFile, start: Long, len: Long): Triple<String?, Int, Int> {
        val end = start + len
        raf.seek(start)
        var name: String? = null
        var nodes = 0
        var inits = 0
        var guard = 0
        while (raf.filePointer < end && guard++ < 200000) {
            val tag = readVarint(raf) ?: break
            val field = (tag ushr 3).toInt()
            val wire = (tag and 7L).toInt()
            when (wire) {
                0 -> readVarint(raf) ?: break
                1 -> skipFully(raf, 8)
                5 -> skipFully(raf, 4)
                2 -> {
                    val l = readVarint(raf) ?: break
                    val fp = raf.filePointer
                    if (l < 0 || fp + l > end) break
                    when (field) {
                        1 -> nodes++
                        2 -> name = readShortString(raf, l, 256)
                        5 -> inits++
                    }
                    raf.seek(fp + l)
                }
                else -> break
            }
        }
        raf.seek(end)
        return Triple(name, nodes, inits)
    }

    private fun parseOpset(raf: RandomAccessFile, start: Long, len: Long): String? {
        val end = start + len
        raf.seek(start)
        var domain: String? = null
        var version: Long? = null
        var guard = 0
        while (raf.filePointer < end && guard++ < 16) {
            val tag = readVarint(raf) ?: break
            val field = (tag ushr 3).toInt()
            val wire = (tag and 7L).toInt()
            if (wire == 0) {
                val v = readVarint(raf) ?: break
                if (field == 2) version = v
            } else if (wire == 2) {
                val l = readVarint(raf) ?: break
                val fp = raf.filePointer
                if (l < 0 || fp + l > end) break
                if (field == 1) domain = readShortString(raf, l, 128)
                raf.seek(fp + l)
            } else {
                break
            }
        }
        raf.seek(end)
        if (version == null) return null
        val d = domain?.takeIf { it.isNotBlank() } ?: "ai.onnx"
        return "$d v$version"
    }

    private fun readVarint(raf: RandomAccessFile): Long? {
        var result = 0L
        var shift = 0
        while (shift < 64) {
            val b = raf.read()
            if (b < 0) return null
            result = result or ((b and 0x7F).toLong() shl shift)
            if ((b and 0x80) == 0) return result
            shift += 7
        }
        return null
    }

    private fun skipFully(raf: RandomAccessFile, n: Long) {
        if (n <= 0) return
        raf.seek(raf.filePointer + n)
    }

    private fun readShortString(raf: RandomAccessFile, len: Long, maxLen: Int): String? {
        if (len <= 0) return ""
        val n = min(len, maxLen.toLong()).toInt()
        val buf = ByteArray(n)
        raf.readFully(buf)
        return String(buf, Charsets.UTF_8)
    }

    private fun readHeader(file: File, n: Int): ByteArray {
        val out = ByteArray(min(file.length(), n.toLong()).toInt())
        file.inputStream().use { input ->
            var off = 0
            while (off < out.size) {
                val r = input.read(out, off, out.size - off)
                if (r < 0) break
                off += r
            }
        }
        return out
    }

    private fun leLong(b: ByteArray): Long {
        var v = 0L
        for (i in 0 until 8) v = v or ((b[i].toLong() and 0xFF) shl (8 * i))
        return v
    }

    fun formatBytes(bytes: Long): String {
        if (bytes < 1024) return "$bytes B"
        val kb = bytes / 1024.0
        if (kb < 1024) return String.format("%.1f KB", kb)
        val mb = kb / 1024.0
        if (mb < 1024) return String.format("%.1f MB", mb)
        return String.format("%.2f GB", mb / 1024.0)
    }
}