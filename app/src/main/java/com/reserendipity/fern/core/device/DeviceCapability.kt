package com.reserendipity.fern.core.device

import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.StatFs
import com.reserendipity.fern.core.model.ModelMemoryGuard
import java.io.File
import java.util.Locale
import kotlin.math.max

/** SoC 厂商粗分类：用于决定 QNN / Snapdragon 运行时是否具备平台前提，而非精确识别芯片型号。 */
enum class SocVendor(val label: String) {
    QUALCOMM("Qualcomm"),
    MEDIATEK("MediaTek"),
    SAMSUNG("Samsung"),
    GOOGLE("Google"),
    HUAWEI("Huawei"),
    UNISOC("UNISOC"),
    OTHER("其他 / 未知");

    companion object {
        /**
         * 从 SoC 相关字段做保守匹配。仅识别明确特征，未命中一律归为 [OTHER]，
         * 避免把手机品牌名（如 realme / OPPO）误判为芯片厂商。
         */
        fun fromHints(vararg hints: String): SocVendor {
            val text = hints.filter { it.isNotBlank() }.joinToString(" ").lowercase()
            if (text.isBlank()) return OTHER
            return when {
                listOf("qualcomm", "qcom", "snapdragon").any { it in text } -> QUALCOMM
                listOf("mediatek", "dimensity", "helio", "mt6", "mt8").any { it in text } -> MEDIATEK
                listOf("exynos", "samsung").any { it in text } -> SAMSUNG
                listOf("tensor", "google").any { it in text } -> GOOGLE
                listOf("kirin", "hisilicon").any { it in text } -> HUAWEI
                listOf("unisoc", "spreadtrum").any { it in text } -> UNISOC
                else -> OTHER
            }
        }
    }
}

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
    /** SoC 厂商粗分类（来自 SoC / hardware / cpuinfo 提示） */
    val socVendor: SocVendor = SocVendor.OTHER,
    /** 设备是否具备 arm64-v8a（本应用只打包 arm64-v8a 原生库） */
    val isArm64: Boolean = false,
    /** 能否加载 OpenCL 厂商库（用于 LiteRT / LiteRT-LM 的 GPU 路径预判；失败时仍有运行时回退） */
    val supportsOpenCl: Boolean = false,
    /** 系统是否声明 Vulkan 支持（ncnn 超分选择 Vulkan/CPU 的参考信息） */
    val supportsVulkan: Boolean = false,
) {
    /** QNN HTP 路径（ONNX / ExecuTorch）仅在 64 位 Qualcomm 设备上具备平台前提。 */
    val supportsQnnNpu: Boolean get() = isArm64 && socVendor == SocVendor.QUALCOMM

    /** GGUF Snapdragon 运行时同样以 64 位 Qualcomm 设备为平台前提；不满足时只走 CPU 静态库。 */
    val supportsSnapdragonLlamaRuntime: Boolean get() = isArm64 && socVendor == SocVendor.QUALCOMM
}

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

        val socManufacturer = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MANUFACTURER.orEmpty() else ""
        val socModel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL.orEmpty() else ""
        val soc = listOf(socManufacturer, socModel).filter { it.isNotBlank() }.joinToString(" ")
            .ifBlank { Build.HARDWARE.orEmpty() }
        val cpuInfoHardware = readCpuInfoHardware()
        val vendor = SocVendor.fromHints(socManufacturer, socModel, Build.HARDWARE, Build.BOARD, cpuInfoHardware)
        val isArm64 = Build.SUPPORTED_ABIS?.contains("arm64-v8a") == true
        val supportsOpenCl = probeOpenCl()
        val supportsVulkan = runCatching {
            val pm = context.packageManager
            pm.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_LEVEL) ||
                pm.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_VERSION)
        }.getOrDefault(false)

        val threads = (cores / 2).coerceIn(2, 4)
        // 粗略预算：给模型权重留总内存的 ~35%，并限制在 512MB ~ 4GB
        val budget = ((mem.totalMem / 1024L / 1024L) * 35 / 100).coerceIn(512L, 4096L) * 1024L * 1024L
        val totalGb = mem.totalMem / 1024.0 / 1024.0 / 1024.0
        val availRamBytes = max(mem.availMem, ModelMemoryGuard.readAvailableBytes(context))
        val availGb = availRamBytes / 1024.0 / 1024.0 / 1024.0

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
                add("当前可用内存仅 ${String.format(Locale.US, "%.1f", availGb)} GB，加载 1.5B 及以上模型可能被系统回收")
            }
            if (freeBytes < 2L * 1024 * 1024 * 1024) {
                add("剩余存储不足 2GB，下载模型前建议先清理空间")
            }
            if (!isArm64) {
                add("当前设备不支持 arm64-v8a：本应用只打包 arm64-v8a 原生库，部分引擎无法加载")
            }
            when (vendor) {
                SocVendor.QUALCOMM -> add("Qualcomm 平台：GGUF 可尝试 OpenCL GPU / Hexagon NPU；ONNX 与 ExecuTorch 的 QNN NPU 路径具备平台前提（模型需与设备 HTP 档位匹配）")
                else -> add("${vendor.label} 平台：GGUF 使用 CPU；LiteRT / LiteRT-LM 的 GPU 会尝试 OpenCL 并在失败时回退 CPU，ONNX / ExecuTorch 的 QNN NPU 不可用")
            }
            if (!supportsOpenCl) {
                add("未检测到 OpenCL 厂商库：LiteRT 三页与 LiteRT-LM 的 GPU 开关会自动回退 CPU")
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
            availRamBytes = availRamBytes,
            appHeapLimitBytes = max(heapLimit, 0L),
            dataFreeBytes = freeBytes,
            dataTotalBytes = totalBytes,
            recommendedThreads = threads,
            recommendedModelBudgetBytes = budget,
            suggestions = suggestions,
            socVendor = vendor,
            isArm64 = isArm64,
            supportsOpenCl = supportsOpenCl,
            supportsVulkan = supportsVulkan,
        )
    }

    /** 探测 OpenCL 厂商库是否可加载；部分设备库名/命名空间受限时返回 false，仅作前置提示，不替代运行时回退。 */
    @Volatile
    private var openClProbe: Boolean? = null

    private fun probeOpenCl(): Boolean {
        openClProbe?.let { return it }
        val result = runCatching {
            System.loadLibrary("OpenCL")
            true
        }.getOrDefault(false)
        openClProbe = result
        return result
    }

    /** 读取 /proc/cpuinfo 的 Hardware / model name 行，用于旧版 Android 补充 SoC 厂商线索。 */
    private fun readCpuInfoHardware(): String {
        return try {
            val f = File("/proc/cpuinfo")
            if (!f.exists() || !f.canRead()) return ""
            val hints = mutableListOf<String>()
            f.forEachLine { line ->
                val idx = line.indexOf(':')
                if (idx > 0) {
                    val key = line.substring(0, idx).trim().lowercase()
                    if (key == "hardware" || key == "model name") {
                        hints.add(line.substring(idx + 1).trim())
                    }
                }
            }
            hints.joinToString(" ")
        } catch (_: Exception) {
            ""
        }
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

    fun formatGb(bytes: Long): String = String.format(Locale.US, "%.2f GB", bytes / 1024.0 / 1024.0 / 1024.0)
}