package com.reserendipity.fern.core.engine.onnx

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** 从 ONNX 模型解析出的输入/输出量化参数（仅当模型 I/O 为 int8 / uint8 时需要）。 */
data class OnnxIoQuantParams(
    val input: OnnxQuantParams?,
    val output: OnnxQuantParams?,
)

/**
 * 轻量 ONNX 量化参数读取器（纯 Kotlin + java.io，不依赖 ONNX Runtime / protobuf 库）。
 *
 * ONNX Runtime 1.20 的 Java API 不暴露输入/输出张量的量化参数，因此当模型的 graph input/output
 * 本身就是 int8 / uint8 时，需要从模型 protobuf 中找 scale / zero_point：
 *  1. 优先读取 `GraphProto.quantization_annotation`（TensorAnnotation 的 SCALE_TENSOR / ZERO_POINT_TENSOR）；
 *  2. 否则看消费该输入的节点（DequantizeLinear / QuantizeLinear / QLinearConv / QLinearMatMul 等）
 *     或产出该输出的节点（QuantizeLinear / QLinearConv / QLinearMatMul 等）引用的 initializer。
 *
 * 只保留很小的 initializer（≤ 64 个元素且字段 ≤ 4 KB）到内存，大权重（raw_data / float_data）直接跳过，
 * 不会把整份模型读入内存。
 */
object OnnxQuantParamReader {

    private const val MAX_SMALL_ELEMENTS = 64
    private const val MAX_SMALL_FIELD_BYTES = 4096
    private const val MAX_NAME_LENGTH = 1 shl 20

    fun read(modelFile: File, inputName: String, outputName: String): OnnxIoQuantParams {
        RandomAccessFile(modelFile, "r").use { raf ->
            val fileLen = raf.length()
            val graph = findGraphRange(raf, fileLen) ?: return OnnxIoQuantParams(null, null)
            val info = parseGraph(raf, graph.first, graph.second)
            val input = resolveForTensor(info, inputName, isInput = true)
            val output = resolveForTensor(info, outputName, isInput = false)
            return OnnxIoQuantParams(input, output)
        }
    }

    // ------------------------------------------------------------------ protobuf 基础

    private fun readVarint(raf: RandomAccessFile): Long {
        var result = 0L
        var shift = 0
        while (true) {
            val b = raf.read()
            require(b >= 0) { "protobuf varint 提前结束" }
            result = result or ((b and 0x7F).toLong() shl shift)
            if ((b and 0x80) == 0) return result
            shift += 7
            require(shift < 70) { "protobuf varint 过长" }
        }
    }

    private fun readLength(raf: RandomAccessFile, end: Long): Int {
        val len = readVarint(raf)
        require(len in 0..Int.MAX_VALUE.toLong()) { "protobuf 字段长度非法：$len" }
        require(raf.filePointer + len <= end) { "protobuf 字段越界" }
        return len.toInt()
    }

    private fun readString(raf: RandomAccessFile, len: Int): String {
        require(len <= MAX_NAME_LENGTH) { "protobuf 字符串过长：$len" }
        val bytes = ByteArray(len)
        raf.readFully(bytes)
        return String(bytes, Charsets.UTF_8)
    }

    /** 跳过字段值（raf 位于值起始位置），返回值的结束位置。 */
    private fun skipValue(raf: RandomAccessFile, wireType: Int, end: Long): Long {
        val valueStart = raf.filePointer
        val next = when (wireType) {
            0 -> {
                readVarint(raf)
                raf.filePointer
            }
            1 -> valueStart + 8
            2 -> {
                val len = readVarint(raf)
                valueStart + (raf.filePointer - valueStart) + len
            }
            5 -> valueStart + 4
            else -> throw IllegalArgumentException("不支持的 protobuf wire type：$wireType")
        }
        require(next <= end) { "protobuf 字段越界" }
        raf.seek(next)
        return next
    }

    /** 在 ModelProto 中找到 field 7（GraphProto）的字节范围。 */
    private fun findGraphRange(raf: RandomAccessFile, fileLen: Long): Pair<Long, Long>? {
        var p = 0L
        while (p < fileLen) {
            raf.seek(p)
            val tag = readVarint(raf)
            val field = (tag ushr 3).toInt()
            val wire = (tag and 7).toInt()
            if (field == 7 && wire == 2) {
                val len = readLength(raf, fileLen)
                val start = raf.filePointer
                require(start + len <= fileLen) { "GraphProto 字段越界" }
                return start to (start + len)
            }
            p = skipValue(raf, wire, fileLen)
        }
        return null
    }

    // ------------------------------------------------------------------ GraphProto

    private class NodeLite(val opType: String, val inputs: List<String>, val outputs: List<String>)

    private class InitLite(
        val dataType: Int,
        val dims: List<Long>,
        val floats: FloatArray?,
        val doubles: DoubleArray?,
        val longs: LongArray?,
        val raw: ByteArray?,
    ) {
        val elementCount: Long
            get() {
                if (dims.isEmpty()) return 1L
                var n = 1L
                for (d in dims) {
                    if (d <= 0L) return Long.MAX_VALUE
                    if (n > Long.MAX_VALUE / d) return Long.MAX_VALUE
                    n *= d
                }
                return n
            }
    }

    private class GraphInfo {
        val nodes = mutableListOf<NodeLite>()
        val inits = mutableMapOf<String, InitLite>()
        val annotations = mutableMapOf<String, Map<String, String>>()
    }

    private fun parseGraph(raf: RandomAccessFile, start: Long, end: Long): GraphInfo {
        val info = GraphInfo()
        var p = start
        while (p < end) {
            raf.seek(p)
            val tag = readVarint(raf)
            val field = (tag ushr 3).toInt()
            val wire = (tag and 7).toInt()
            if (wire == 2) {
                val len = readLength(raf, end)
                val dataStart = raf.filePointer
                val dataEnd = dataStart + len
                when (field) {
                    1 -> info.nodes += parseNode(raf, dataStart, dataEnd)
                    5 -> parseTensor(raf, dataStart, dataEnd)?.let { (name, init) -> info.inits[name] = init }
                    14 -> parseQuantAnnotation(raf, dataStart, dataEnd)?.let { (name, map) -> info.annotations[name] = map }
                    else -> Unit
                }
                p = dataEnd
            } else {
                p = skipValue(raf, wire, end)
            }
        }
        return info
    }

    private fun parseNode(raf: RandomAccessFile, start: Long, end: Long): NodeLite {
        val inputs = mutableListOf<String>()
        val outputs = mutableListOf<String>()
        var opType = ""
        var p = start
        while (p < end) {
            raf.seek(p)
            val tag = readVarint(raf)
            val field = (tag ushr 3).toInt()
            val wire = (tag and 7).toInt()
            if (wire == 2) {
                val len = readLength(raf, end)
                val dataStart = raf.filePointer
                when (field) {
                    1 -> inputs += readString(raf, len)
                    2 -> outputs += readString(raf, len)
                    4 -> opType = readString(raf, len)
                    else -> Unit
                }
                p = dataStart + len
            } else {
                p = skipValue(raf, wire, end)
            }
        }
        return NodeLite(opType, inputs, outputs)
    }

    private fun parseQuantAnnotation(raf: RandomAccessFile, start: Long, end: Long): Pair<String, Map<String, String>>? {
        var tensorName = ""
        val map = mutableMapOf<String, String>()
        var p = start
        while (p < end) {
            raf.seek(p)
            val tag = readVarint(raf)
            val field = (tag ushr 3).toInt()
            val wire = (tag and 7).toInt()
            if (wire == 2) {
                val len = readLength(raf, end)
                val dataStart = raf.filePointer
                val dataEnd = dataStart + len
                when (field) {
                    1 -> tensorName = readString(raf, len)
                    2 -> parseMapEntry(raf, dataStart, dataEnd)?.let { (k, v) -> map[k] = v }
                    else -> Unit
                }
                p = dataEnd
            } else {
                p = skipValue(raf, wire, end)
            }
        }
        return if (tensorName.isNotEmpty()) tensorName to map else null
    }

    private fun parseMapEntry(raf: RandomAccessFile, start: Long, end: Long): Pair<String, String>? {
        var key: String? = null
        var value: String? = null
        var p = start
        while (p < end) {
            raf.seek(p)
            val tag = readVarint(raf)
            val field = (tag ushr 3).toInt()
            val wire = (tag and 7).toInt()
            if (wire == 2) {
                val len = readLength(raf, end)
                val dataStart = raf.filePointer
                when (field) {
                    1 -> key = readString(raf, len)
                    2 -> value = readString(raf, len)
                    else -> Unit
                }
                p = dataStart + len
            } else {
                p = skipValue(raf, wire, end)
            }
        }
        val k = key ?: return null
        val v = value ?: return null
        return k to v
    }

    private fun parseTensor(raf: RandomAccessFile, start: Long, end: Long): Pair<String, InitLite>? {
        val dims = mutableListOf<Long>()
        var dataType = 0
        var name = ""
        var raw: ByteArray? = null
        val floats = mutableListOf<Float>()
        val doubles = mutableListOf<Double>()
        val longs = mutableListOf<Long>()
        var p = start
        while (p < end) {
            raf.seek(p)
            val tag = readVarint(raf)
            val field = (tag ushr 3).toInt()
            val wire = (tag and 7).toInt()
            val valueStart = raf.filePointer
            var nextPos: Long? = null
            when {
                field == 1 && wire == 0 -> dims += readVarint(raf)
                field == 1 && wire == 2 -> {
                    val len = readLength(raf, end)
                    val dataEnd = raf.filePointer + len
                    while (raf.filePointer < dataEnd) dims += readVarint(raf)
                    nextPos = dataEnd
                }
                field == 2 && wire == 0 -> dataType = readVarint(raf).toInt()
                field == 4 && wire == 5 -> {
                    floats += java.lang.Float.intBitsToFloat(Integer.reverseBytes(raf.readInt()))
                }
                field == 4 && wire == 2 -> {
                    val len = readLength(raf, end)
                    val dataEnd = raf.filePointer + len
                    if (len <= MAX_SMALL_FIELD_BYTES) {
                        val bytes = ByteArray(len)
                        raf.readFully(bytes)
                        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
                        while (bb.remaining() >= 4) floats += bb.float
                    }
                    nextPos = dataEnd
                }
                field == 5 && wire == 0 -> longs += readVarint(raf).toInt().toLong()
                field == 5 && wire == 2 -> {
                    val len = readLength(raf, end)
                    val dataEnd = raf.filePointer + len
                    if (len <= MAX_SMALL_FIELD_BYTES) {
                        while (raf.filePointer < dataEnd) longs += readVarint(raf).toInt().toLong()
                    }
                    nextPos = dataEnd
                }
                field == 7 && wire == 0 -> longs += readVarint(raf)
                field == 7 && wire == 2 -> {
                    val len = readLength(raf, end)
                    val dataEnd = raf.filePointer + len
                    if (len <= MAX_SMALL_FIELD_BYTES) {
                        while (raf.filePointer < dataEnd) longs += readVarint(raf)
                    }
                    nextPos = dataEnd
                }
                field == 8 && wire == 2 -> {
                    val len = readLength(raf, end)
                    name = readString(raf, len)
                }
                field == 9 && wire == 2 -> {
                    val len = readLength(raf, end)
                    val dataEnd = raf.filePointer + len
                    if (len <= MAX_SMALL_FIELD_BYTES) {
                        val bytes = ByteArray(len)
                        raf.readFully(bytes)
                        raw = bytes
                    }
                    nextPos = dataEnd
                }
                field == 10 && wire == 1 -> {
                    doubles += java.lang.Double.longBitsToDouble(java.lang.Long.reverseBytes(raf.readLong()))
                }
                field == 10 && wire == 2 -> {
                    val len = readLength(raf, end)
                    val dataEnd = raf.filePointer + len
                    if (len <= MAX_SMALL_FIELD_BYTES) {
                        val bytes = ByteArray(len)
                        raf.readFully(bytes)
                        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
                        while (bb.remaining() >= 8) doubles += bb.double
                    }
                    nextPos = dataEnd
                }
            }
            p = nextPos ?: if (raf.filePointer > valueStart) raf.filePointer else skipValue(raf, wire, end)
        }
        if (name.isEmpty()) return null
        if (dims.isNotEmpty()) {
            var n = 1L
            for (d in dims) {
                if (d <= 0L || n > MAX_SMALL_ELEMENTS) {
                    n = MAX_SMALL_ELEMENTS + 1L
                    break
                }
                n *= d
                if (n > MAX_SMALL_ELEMENTS) break
            }
            if (n > MAX_SMALL_ELEMENTS) return null
        }
        if (floats.isEmpty() && doubles.isEmpty() && longs.isEmpty() && raw == null) return null
        return name to InitLite(
            dataType = dataType,
            dims = dims.toList(),
            floats = floats.takeIf { it.isNotEmpty() }?.toFloatArray(),
            doubles = doubles.takeIf { it.isNotEmpty() }?.toDoubleArray(),
            longs = longs.takeIf { it.isNotEmpty() }?.toLongArray(),
            raw = raw,
        )
    }

    // ------------------------------------------------------------------ 量化参数解析

    private fun resolveForTensor(info: GraphInfo, tensorName: String, isInput: Boolean): OnnxQuantParams? {
        // 1) GraphProto.quantization_annotation（TensorAnnotation：SCALE_TENSOR / ZERO_POINT_TENSOR）
        val annotation = info.annotations[tensorName]
        if (annotation != null) {
            var scaleName: String? = null
            var zpName: String? = null
            for ((key, value) in annotation) {
                val norm = key.lowercase().filter { it.isLetterOrDigit() }
                when (norm) {
                    "scale", "scaletensor" -> scaleName = value
                    "zeropoint", "zeropointtensor" -> zpName = value
                }
            }
            quantFromNames(info, scaleName, zpName)?.let { return it }
        }

        if (isInput) {
            // 2) 消费该输入的节点：DequantizeLinear / QuantizeLinear / QLinearConv / QLinearMatMul 等，
            //    它们的第 1、2 个输入是 x_scale / x_zero_point（或 y_scale / y_zero_point）。
            val consumers = info.nodes.filter { it.inputs.firstOrNull() == tensorName }
            for (node in consumers) {
                val pair = when (node.opType) {
                    "DequantizeLinear", "QuantizeLinear", "QLinearConv", "QLinearMatMul",
                    "QLinearAveragePool", "QLinearGlobalAveragePool", "QGemm",
                    -> 1 to 2
                    else -> null
                } ?: continue
                val params = quantFromNames(
                    info,
                    node.inputs.getOrNull(pair.first),
                    node.inputs.getOrNull(pair.second),
                )
                if (params != null) return params
            }
        } else {
            // 3) 产出该输出的节点：QuantizeLinear（1/2）、QLinearConv / QLinearMatMul（6/7）、
            //    QLinearAveragePool / QLinearGlobalAveragePool（3/4）、QGemm（7/8）。
            val producer = info.nodes.firstOrNull { it.outputs.firstOrNull() == tensorName } ?: return null
            val pair = when (producer.opType) {
                "QuantizeLinear" -> 1 to 2
                "QLinearConv", "QLinearMatMul" -> 6 to 7
                "QLinearAveragePool", "QLinearGlobalAveragePool" -> 3 to 4
                "QGemm" -> 7 to 8
                else -> null
            } ?: return null
            val params = quantFromNames(
                info,
                producer.inputs.getOrNull(pair.first),
                producer.inputs.getOrNull(pair.second),
            )
            if (params != null) return params
        }
        return null
    }

    private fun quantFromNames(info: GraphInfo, scaleName: String?, zpName: String?): OnnxQuantParams? {
        if (scaleName.isNullOrEmpty()) return null
        val scaleInit = info.inits[scaleName] ?: return null
        if (scaleInit.elementCount != 1L) return null // I/O 量化参数须为标量（per-tensor）
        val scale = scalarFloat(scaleInit) ?: return null
        if (!scale.isFinite() || scale <= 0f) return null
        val zeroPoint = if (zpName.isNullOrEmpty()) {
            0
        } else {
            val zpInit = info.inits[zpName] ?: return null
            if (zpInit.elementCount != 1L) return null
            scalarLong(zpInit)?.toInt() ?: return null
        }
        return runCatching { OnnxQuantParams(scale, zeroPoint) }.getOrNull()
    }

    private fun scalarFloat(t: InitLite): Float? = when (t.dataType) {
        1 -> t.floats?.firstOrNull() ?: t.raw?.let {
            if (it.size >= 4) ByteBuffer.wrap(it).order(ByteOrder.LITTLE_ENDIAN).float else null
        }
        10 -> when {
            t.raw != null && t.raw.size >= 2 -> {
                val bits = (t.raw[0].toInt() and 0xFF) or ((t.raw[1].toInt() and 0xFF) shl 8)
                OnnxClassifyContract.float16BitsToFloat(bits)
            }
            t.floats != null && t.floats.isNotEmpty() -> t.floats[0]
            else -> null
        }
        11 -> t.doubles?.firstOrNull()?.toFloat() ?: t.raw?.let {
            if (it.size >= 8) ByteBuffer.wrap(it).order(ByteOrder.LITTLE_ENDIAN).double.toFloat() else null
        }
        else -> t.floats?.firstOrNull()
    }

    private fun scalarLong(t: InitLite): Long? {
        if (t.longs != null && t.longs.isNotEmpty()) return t.longs[0]
        val raw = t.raw ?: return null
        return when (t.dataType) {
            2 -> if (raw.isNotEmpty()) (raw[0].toInt() and 0xFF).toLong() else null
            3 -> if (raw.isNotEmpty()) raw[0].toLong() else null
            4 -> if (raw.size >= 2) ((raw[0].toInt() and 0xFF) or ((raw[1].toInt() and 0xFF) shl 8)).toLong() else null
            5 -> if (raw.size >= 2) {
                ((raw[0].toInt() and 0xFF) or ((raw[1].toInt() and 0xFF) shl 8)).toShort().toLong()
            } else {
                null
            }
            6 -> if (raw.size >= 4) ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).int.toLong() else null
            7 -> if (raw.size >= 8) ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).long else null
            else -> null
        }
    }
}
