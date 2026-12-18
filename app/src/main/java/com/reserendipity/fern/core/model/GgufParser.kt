package com.reserendipity.fern.core.model

import java.io.BufferedInputStream
import java.io.DataInputStream
import java.io.EOFException
import java.io.File
import java.io.FileInputStream

/** GGUF 文件头 + 元数据 KV 块解析结果（只读元数据，不读权重数据区）。 */
data class GgufMeta(
    val version: Int,
    val tensorCount: Long,
    val kvCount: Long,
    val architecture: String?,
    val name: String?,
    val fileType: Int?,
    val contextLength: Long?,
    val embeddingLength: Long?,
    val blockCount: Long?,
    val expertCount: Long?,
    val expertUsedCount: Long?,
    val tokenizerModel: String?,
    val quantizationVersion: Int?,
    val kvScanned: Int,
    val scanStoppedEarly: Boolean,
)

/**
 * GGUF 解析器：按 GGUF v2/v3 规范读取 ① 固定头 ② KV 元数据块。
 * 结构：magic("GGUF") + version(u32) + tensor_count(u64) + metadata_kv_count(u64) + KV...
 * 每个 KV：key(string: u64 len + bytes) + value_type(u32) + value。
 */
object GgufParser {

    private const val MAX_SCAN_KV = 96
    private const val MAX_STRING_BYTES = 8 * 1024 * 1024

    fun parse(file: File): GgufMeta? {
        if (!file.exists() || file.length() < 24) return null
        try {
            DataInputStream(BufferedInputStream(FileInputStream(file), 1 shl 16)).use { din ->
                val magic = ByteArray(4)
                din.readFully(magic)
                if (String(magic, Charsets.US_ASCII) != "GGUF") return null

                val version = readU32(din).toInt()
                val tensorCount = readU64(din)
                val kvCount = readU64(din)

                var arch: String? = null
                var name: String? = null
                var fileType: Int? = null
                var contextLength: Long? = null
                var embeddingLength: Long? = null
                var blockCount: Long? = null
                var expertCount: Long? = null
                var expertUsedCount: Long? = null
                var tokenizerModel: String? = null
                var quantVersion: Int? = null

                var scanned = 0
                var stoppedEarly = false

                while (scanned < kvCount && scanned < MAX_SCAN_KV) {
                    val key = readString(din) ?: break
                    val type = readU32(din).toInt()
                    // 遇到超大的 tokenizer 词表数组时不再继续深挖（后面的键一般不重要）
                    if (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges") {
                        stoppedEarly = true
                        break
                    }
                    when {
                        key == "general.architecture" -> arch = readStringValue(din, type)
                        key == "general.name" -> name = readStringValue(din, type)
                        key == "general.file_type" -> fileType = readIntValue(din, type)
                        key == "general.quantization_version" -> quantVersion = readIntValue(din, type)
                        key == "tokenizer.ggml.model" -> tokenizerModel = readStringValue(din, type)
                        key.endsWith(".context_length") -> contextLength = readIntValue(din, type)?.toLong()
                        key.endsWith(".embedding_length") -> embeddingLength = readIntValue(din, type)?.toLong()
                        key.endsWith(".block_count") -> blockCount = readIntValue(din, type)?.toLong()
                        key.endsWith(".expert_count") -> expertCount = readIntValue(din, type)?.toLong()
                        key.endsWith(".expert_used_count") -> expertUsedCount = readIntValue(din, type)?.toLong()
                        else -> skipValue(din, type)
                    }
                    scanned++
                }

                return GgufMeta(
                    version = version,
                    tensorCount = tensorCount,
                    kvCount = kvCount,
                    architecture = arch,
                    name = name,
                    fileType = fileType,
                    contextLength = contextLength,
                    embeddingLength = embeddingLength,
                    blockCount = blockCount,
                    expertCount = expertCount,
                    expertUsedCount = expertUsedCount,
                    tokenizerModel = tokenizerModel,
                    quantizationVersion = quantVersion,
                    kvScanned = scanned,
                    scanStoppedEarly = stoppedEarly,
                )
            }
        } catch (_: Exception) {
            return null
        }
    }

    /** GGUF general.file_type（llama_ftype）→ 可读量化档名称。 */
    fun ftypeName(t: Int): String = when (t) {
        0 -> "F32"
        1 -> "F16"
        2 -> "Q4_0"
        3 -> "Q4_1"
        7 -> "Q8_0"
        8 -> "Q5_0"
        9 -> "Q5_1"
        10 -> "Q2_K"
        11 -> "Q3_K_S"
        12 -> "Q3_K_M"
        13 -> "Q3_K_L"
        14 -> "Q4_K_S"
        15 -> "Q4_K_M"
        16 -> "Q5_K_S"
        17 -> "Q5_K_M"
        18 -> "Q6_K"
        19 -> "IQ2_XXS"
        20 -> "IQ2_XS"
        21 -> "Q2_K_S"
        22 -> "IQ3_XS"
        23 -> "IQ3_XXS"
        24 -> "IQ1_S"
        25 -> "IQ4_NL"
        26 -> "IQ3_S"
        27 -> "IQ3_M"
        28 -> "IQ2_S"
        29 -> "IQ2_M"
        30 -> "IQ4_XS"
        31 -> "IQ1_M"
        32 -> "BF16"
        36 -> "TQ1_0"
        37 -> "TQ2_0"
        38 -> "MXFP4_MOE"
        39 -> "NVFP4"
        40 -> "Q1_0"
        41 -> "Q2_0"
        42 -> "F8_E4M3"
        else -> "file_type=$t"
    }

    // ---------------- 低层读取工具 ----------------

    private fun readU32(din: DataInputStream): Long {
        val b0 = din.readUnsignedByte().toLong()
        val b1 = din.readUnsignedByte().toLong()
        val b2 = din.readUnsignedByte().toLong()
        val b3 = din.readUnsignedByte().toLong()
        return b0 or (b1 shl 8) or (b2 shl 16) or (b3 shl 24)
    }

    private fun readU64(din: DataInputStream): Long {
        val lo = readU32(din)
        val hi = readU32(din)
        return lo or (hi shl 32)
    }

    private fun readString(din: DataInputStream): String? {
        val len = readU64(din)
        if (len < 0 || len > MAX_STRING_BYTES) return null
        val bytes = ByteArray(len.toInt())
        din.readFully(bytes)
        return String(bytes, Charsets.UTF_8)
    }

    private fun readStringValue(din: DataInputStream, type: Int): String? {
        if (type != 8) {
            skipValue(din, type)
            return null
        }
        return readString(din)
    }

    /** 只支持标量整数（UINT8/INT8/UINT16/INT16/UINT32/INT32/UINT64/INT64/BOOL）；其他类型跳过。 */
    private fun readIntValue(din: DataInputStream, type: Int): Int? {
        return when (type) {
            0, 1, 7 -> din.readUnsignedByte().toInt()
            2 -> readU16(din)
            3 -> din.readShort().toInt()
            4 -> readU32(din).toInt()
            5 -> readU32(din).toInt()
            10, 11 -> readU64(din).toInt()
            else -> {
                skipValue(din, type)
                null
            }
        }
    }

    private fun readU16(din: DataInputStream): Int {
        val b0 = din.readUnsignedByte()
        val b1 = din.readUnsignedByte()
        return b0 or (b1 shl 8)
    }

    private fun skipValue(din: DataInputStream, type: Int) {
        when (type) {
            0, 1, 7 -> skipFully(din, 1)
            2, 3 -> skipFully(din, 2)
            4, 5, 6 -> skipFully(din, 4)
            8 -> {
                val len = readU64(din)
                if (len < 0 || len > MAX_STRING_BYTES) throw EOFException("bad string length")
                skipFully(din, len)
            }
            9 -> {
                val elemType = readU32(din).toInt()
                val count = readU64(din)
                if (count < 0 || count > Int.MAX_VALUE) throw EOFException("bad array length")
                val n = count.toInt()
                when (elemType) {
                    0, 1, 7 -> skipFully(din, n.toLong())
                    2, 3 -> skipFully(din, n.toLong() * 2)
                    4, 5, 6 -> skipFully(din, n.toLong() * 4)
                    10, 11, 12 -> skipFully(din, n.toLong() * 8)
                    8 -> repeat(n) {
                        val len = readU64(din)
                        if (len < 0 || len > MAX_STRING_BYTES) throw EOFException("bad string length")
                        skipFully(din, len)
                    }
                    else -> throw EOFException("unsupported array elem type $elemType")
                }
            }
            10, 11, 12 -> skipFully(din, 8)
            else -> throw EOFException("unsupported gguf value type $type")
        }
    }

    private fun skipFully(din: DataInputStream, n: Long) {
        var remaining = n
        while (remaining > 0) {
            val skipped = din.skip(remaining)
            if (skipped <= 0) {
                if (din.read() < 0) throw EOFException()
                remaining -= 1
            } else {
                remaining -= skipped
            }
        }
    }
}