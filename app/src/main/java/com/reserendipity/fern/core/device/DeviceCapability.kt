package com.reserendipity.fern.core.device

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.StatFs
import java.io.File
import kotlin.math.max

/** 设备能力快照：直接展示在"设备"页，并给对话页一个推荐线程数。 */
data class DeviceCapability(
    val manufacturer: String,
    val model: String,
    val soc: String,
    val hardware: String,
    val androidRelease: String,
    val apiLevel: Int,
    val abis: List<String>,
    val cpuCores: Int,
    val cpuMaxFreqGhz: Double?,
    val cpuFeatures: List<String>,
    val supportsI8mm: Boolean,
    val supportsDotprod: Boolean,
    val supportsBf16: Boolean,
    val totalRamBytes: Long,
    val availRamBytes: Long,
    val appHeapLimitBytes: Long,
    val dataFreeBytes: Long,
    val dataTotalBytes: Long,
    val recommendedThreads: Int,
    val recommendedModelBudgetBytes: Long,
    val suggestions: List<String>,
)

object DeviceCapabilityDetector {

    fun detect(context: Context): DeviceCapability {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mem = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mem)
        val heapLimit = am.memoryClass.toLong() * 1024L * 1024L

        val filesDir = context.filesDir
        val stat = StatFs(filesDir.path)
        val freeBytes = stat.availableBytes
        val totalBytes = stat.totalBytes

        val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val features = readCpuFeatures()
        val hasI8mm = features.any { it.equals("i8mm", ignoreCase = true) }
        val hasDotprod = features.any { it.equals("asimddp", ignoreCase = true) }
        val hasBf16 = features.any { it.equals("bf16", ignoreCase = true) }
        val maxFreq = readCpuMaxFreqGhz()

        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            listOf(Build.SOC_MANUFACTURER, Build.SOC_MODEL).filter { it.isNotBlank() }.joinToString(" ")
                .ifBlank { Build.HARDWARE }
        } else {
            Build.HARDWARE
        }

        val threads = (cores / 2).coerceIn(2, 4)
        // 粗略预算：给模型权重留总内存的 ~35%，并限制在 512MB ~ 4GB
        val budget = ((mem.totalMem / 1024L / 1024L) * 35 / 100).coerceIn(512L, 4096L) * 1024L * 1024L
        val totalGb = mem.totalMem / 1024.0 / 1024.0 / 1024.0
        val availGb = mem.availMem / 1024.0 / 1024.0 / 1024.0

        val suggestions = buildList {
            when {
                totalGb >= 11.5 -> add("内存充足：可选 1.7B 级 Q4_K_M 模型，长回复也从容")
                totalGb >= 7.5 -> add("8GB 级内存：推荐 Qwen3-1.7B / Qwen2.5-1.5B 的 Q4_K_M，0.6B 会更流畅")
                else -> add("内存偏紧：推荐 Qwen3-0.6B Q4_K_M（约 378 MB），把可用内存留给模型")
            }
            add("对话线程数建议 $threads（当前设备 ${cores} 核）")
            if (hasI8mm || hasDotprod) {
                add("CPU 支持 ${listOfNotNull("dotprod".takeIf { hasDotprod }, "i8mm".takeIf { hasI8mm }).joinToString(" / ")}，量化矩阵乘有硬件加速基础")
            }
            if (availGb < 1.5) {
                add("当前可用内存仅 ${String.format("%.1f", availGb)} GB，加载 1.5B 及以上模型可能被系统回收")
            }
            if (freeBytes < 2L * 1024 * 1024 * 1024) {
                add("剩余存储不足 2GB，下载模型前建议先清理空间")
            }
        }

        return DeviceCapability(
            manufacturer = Build.MANUFACTURER.orEmpty(),
            model = Build.MODEL.orEmpty(),
            soc = soc.ifBlank { "未知" },
            hardware = Build.HARDWARE.orEmpty(),
            androidRelease = Build.VERSION.RELEASE.orEmpty(),
            apiLevel = Build.VERSION.SDK_INT,
            abis = Build.SUPPORTED_ABIS.toList(),
            cpuCores = cores,
            cpuMaxFreqGhz = maxFreq,
            cpuFeatures = features,
            supportsI8mm = hasI8mm,
            supportsDotprod = hasDotprod,
            supportsBf16 = hasBf16,
            totalRamBytes = mem.totalMem,
            availRamBytes = mem.availMem,
            appHeapLimitBytes = max(heapLimit, 0L),
            dataFreeBytes = freeBytes,
            dataTotalBytes = totalBytes,
            recommendedThreads = threads,
            recommendedModelBudgetBytes = budget,
            suggestions = suggestions,
        )
    }

    private fun readCpuFeatures(): List<String> {
        return try {
            val f = File("/proc/cpuinfo")
            if (!f.exists() || !f.canRead()) return emptyList()
            val tokens = linkedSetOf<String>()
            f.forEachLine { line ->
                val idx = line.indexOf(':')
                if (idx > 0) {
                    val key = line.substring(0, idx).trim().lowercase()
                    if (key == "features") {
                        line.substring(idx + 1).trim().split(Regex("\\s+")).forEach { t ->
                            if (t.isNotBlank()) tokens.add(t)
                        }
                    }
                }
            }
            tokens.toList()
        } catch (_: Exception) {
            emptyList()
        }
    }

    private fun readCpuMaxFreqGhz(): Double? {
        return try {
            var maxKhz = 0L
            for (i in 0 until 32) {
                val f = File("/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq")
                if (!f.exists() || !f.canRead()) continue
                val v = f.readText().trim().toLongOrNull() ?: continue
                if (v > maxKhz) maxKhz = v
            }
            if (maxKhz > 0) maxKhz / 1_000_000.0 else null
        } catch (_: Exception) {
            null
        }
    }

    fun formatGb(bytes: Long): String = String.format("%.2f GB", bytes / 1024.0 / 1024.0 / 1024.0)
}