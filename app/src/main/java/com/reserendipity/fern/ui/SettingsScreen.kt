package com.reserendipity.fern.ui

import androidx.annotation.DrawableRes
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.reserendipity.fern.BuildConfig
import com.reserendipity.fern.FernApp
import com.reserendipity.fern.R
import com.reserendipity.fern.core.device.DeviceCapabilityDetector
import com.reserendipity.fern.core.engine.t2i.T2iConfig
import com.reserendipity.fern.core.model.ModelTask
import com.reserendipity.fern.engine.llama.LlamaNative
import com.reserendipity.fern.engine.mnn.MnnNative
import com.reserendipity.fern.engine.ncnn.NcnnNative
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

@Composable
fun SettingsScreen() {
    val context = LocalContext.current
    val container = remember { (context.applicationContext as FernApp).container }
    var cap by remember { mutableStateOf(container.deviceCapability) }
    var llamaVersion by remember { mutableStateOf<String?>(null) }
    var mnnVersion by remember { mutableStateOf<String?>(null) }
    var ncnnVersion by remember { mutableStateOf<String?>(null) }
    val installed by container.modelStore.installed.collectAsState()
    val t2iModels = installed.filter { it.task == ModelTask.T2I }

    LaunchedEffect(Unit) {
        llamaVersion = withContext(Dispatchers.IO) {
            runCatching { LlamaNative.backendVersion() }.getOrDefault("不可用")
        }
        mnnVersion = withContext(Dispatchers.IO) {
            runCatching { MnnNative.backendVersion() }.getOrDefault("不可用")
        }
        ncnnVersion = withContext(Dispatchers.IO) {
            runCatching { "ncnn " + NcnnNative.nativeVersion() }.getOrDefault("不可用")
        }
    }

    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
    ) {
        ScreenHeader(
            title = "设置",
            subtitle = "设备硬件能力、加速适配与推理引擎 · 数据来自 Build、ActivityManager、StatFs、/proc/cpuinfo 与 OpenCL 探测",
        )

        Row(modifier = Modifier.padding(horizontal = 20.dp, vertical = 2.dp)) {
            OutlinedButton(onClick = {
                cap = DeviceCapabilityDetector.detect(context)
            }) {
                FernIcon(R.drawable.ic_refresh, size = 18.dp)
                Spacer(Modifier.width(8.dp))
                Text("重新检测")
            }
        }

        // ---------------- 设备信息 ----------------
        DeviceCard(title = "设备信息", icon = R.drawable.ic_tab_device) {
            InfoRow("厂商 / 型号", "${cap.manufacturer} ${cap.model}")
            InfoRow("SoC", cap.soc)
            InfoRow("硬件代号", cap.hardware)
            InfoRow("Android", "${cap.androidRelease}（API ${cap.apiLevel}）")
            InfoRow("支持 ABI", cap.abis.joinToString(", "))
            InfoRow("CPU", "${cap.cpuCores} 核" + (cap.cpuMaxFreqGhz?.let { String.format(Locale.US, " · 最高 %.2f GHz", it) } ?: ""))
        }

        // ---------------- 加速适配 ----------------
        DeviceCard(title = "加速适配", icon = R.drawable.ic_speed) {
            InfoRow("SoC 厂商", "${cap.socVendor.label} · ${if (cap.isArm64) "arm64-v8a 可用" else "非 arm64（不兼容）"}")
            InfoRow(
                "OpenCL",
                if (cap.supportsOpenCl) "检测到 libOpenCL.so（LiteRT / LiteRT-LM 可尝试 GPU）"
                else "未检测到（LiteRT / LiteRT-LM 的 GPU 开关会自动回退 CPU）",
            )
            InfoRow("Vulkan", if (cap.supportsVulkan) "系统声明支持" else "未声明支持")
            InfoRow(
                "GGUF 加速",
                if (cap.supportsSnapdragonLlamaRuntime) "Snapdragon 运行时：自动 / OpenCL GPU / Hexagon NPU，失败逐级回退 CPU"
                else "非 Qualcomm 平台：跳过 Snapdragon 运行时，仅 CPU 静态库",
            )
            InfoRow(
                "LiteRT / LiteRT-LM",
                if (cap.supportsOpenCl) "OpenCL GPU 可选（页面开关，失败回退 CPU/XNNPACK）"
                else "OpenCL 未探测到：GPU 开关会尝试加载并在失败时回退 CPU/XNNPACK",
            )
            InfoRow(
                "ONNX / ExecuTorch QNN",
                if (cap.supportsQnnNpu) "Qualcomm 平台：QNN NPU 可选（模型 / context binary 需与设备 HTP 档位匹配）"
                else "非 Qualcomm 平台：ONNX QNN 选择后回退 CPU；ExecuTorch QNN .pte 会明确拒绝并提示改用 XNNPACK 版",
            )
        }

        // ---------------- 内存与存储 ----------------
        DeviceCard(title = "内存与存储", icon = R.drawable.ic_memory) {
            val total = cap.totalRamBytes.coerceAtLeast(1L)
            val availFrac = (cap.availRamBytes.toFloat() / total).coerceIn(0f, 1f)
            InfoRow("运行内存", "${DeviceCapabilityDetector.formatGb(cap.totalRamBytes)}（可用 ${DeviceCapabilityDetector.formatGb(cap.availRamBytes)}）")
            LinearProgressIndicator(
                progress = { availFrac },
                modifier = Modifier.fillMaxWidth().height(6.dp).padding(top = 2.dp),
                strokeCap = StrokeCap.Round,
            )
            Spacer(Modifier.height(8.dp))
            InfoRow("应用堆上限", DeviceCapabilityDetector.formatGb(cap.appHeapLimitBytes))
            val dataTotal = cap.dataTotalBytes.coerceAtLeast(1L)
            val freeFrac = (cap.dataFreeBytes.toFloat() / dataTotal).coerceIn(0f, 1f)
            InfoRow("数据分区", "可用 ${DeviceCapabilityDetector.formatGb(cap.dataFreeBytes)} / 共 ${DeviceCapabilityDetector.formatGb(cap.dataTotalBytes)}")
            LinearProgressIndicator(
                progress = { freeFrac },
                modifier = Modifier.fillMaxWidth().height(6.dp).padding(top = 2.dp),
                strokeCap = StrokeCap.Round,
                color = MaterialTheme.colorScheme.tertiary,
            )
        }

        // ---------------- CPU 特性 ----------------
        DeviceCard(title = "CPU 指令集特性", icon = R.drawable.ic_speed) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FeaturePill("dotprod", cap.supportsDotprod)
                FeaturePill("i8mm", cap.supportsI8mm)
                FeaturePill("bf16", cap.supportsBf16)
            }
            Spacer(Modifier.height(8.dp))
            if (cap.cpuFeatures.isEmpty()) {
                Text(
                    text = "未从 /proc/cpuinfo 读到 Features 行（部分设备内核屏蔽该信息）。",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            } else {
                Text(
                    text = "共 ${cap.cpuFeatures.size} 项：" + cap.cpuFeatures.joinToString(" "),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        // ---------------- 推理建议 ----------------
        DeviceCard(title = "推理建议", icon = R.drawable.ic_bulb) {
            InfoRow("对话线程数", "${cap.recommendedThreads}（默认取 CPU 核数的一半，限制在 2~4）")
            InfoRow("模型权重预算", "≤ ${DeviceCapabilityDetector.formatGb(cap.recommendedModelBudgetBytes)}（约为总内存的 35%，不含 KV 缓存）")
            Spacer(Modifier.height(6.dp))
            cap.suggestions.forEach { s ->
                Row(Modifier.padding(vertical = 2.dp)) {
                    Text("•", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(6.dp))
                    Text(s, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurface)
                }
            }
        }

        // ---------------- 文生图（内置 CPU 引擎） ----------------
        DeviceCard(title = "文生图（内置 CPU 引擎）", icon = R.drawable.ic_tab_t2i) {
            InfoRow("引擎", "${T2iConfig.ENGINE_NAME}（MIT 许可）+ ggml · libfern_sd_jni.so · arm64-v8a 静态链接")
            InfoRow("推理后端", "CPU（armv8-a 基线指令集，最多 8 线程，任意 arm64-v8a 设备可用；暂未提供 GPU / NPU 加速）")
            InfoRow("采样参数", "euler_a / discrete · 默认 ${T2iConfig.STEPS_DEFAULT} 步（${T2iConfig.STEPS_MIN}–${T2iConfig.STEPS_MAX}）· CFG ${T2iConfig.CFG_DEFAULT}（${T2iConfig.CFG_MIN}–${T2iConfig.CFG_MAX}）")
            InfoRow(
                "模型",
                if (t2iModels.isEmpty()) "未安装：请在「模型库」下载 DreamShaper 8 LCM（SD1.5 · Q4_0 · 约 1.55 GB）"
                else "已安装 ${t2iModels.size} 个：${t2iModels.joinToString("、") { it.name }}",
            )
            Spacer(Modifier.height(6.dp))
            Text(
                text = "Fern 自带完整推理引擎，模型下载校验后完全离线生成；不需要安装 Local Dream 等任何外部 App，也不再申请本机 HTTP 明文访问。",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        // ---------------- 引擎信息 ----------------
        DeviceCard(title = "推理引擎", icon = R.drawable.ic_build) {
            InfoRow("llama.cpp", "libfern_llama_cpu.so（CPU 静态）+ libfern_llama_sd.so + Snapdragon 运行时（OpenCL / Hexagon HTP）· 版本 ${llamaVersion ?: "检测中…"} · GGUF 对话支持自动 / CPU / OpenCL GPU / Hexagon NPU")
            InfoRow("sherpa-onnx", "libsherpa-onnx-jni.so · 自编译 · ONNX Runtime 1.28.2 静态库")
            InfoRow("LiteRT-LM", "litertlm-android 0.19.1 · liblitertlm_jni.so · 对话页可切 GPU（OpenCL，失败自动回退 CPU）")
            InfoRow("LiteRT（TFLite）", "litert 2.5.0 + litert-gpu 2.5.0 · libLiteRt.so + liblitert_jni.so + libLiteRtClGlAccelerator.so · 图像分类 + 目标检测 + 图像分割（float32 / int8 / uint8 量化 I/O，页面可切 GPU OpenCL，失败回退 CPU/XNNPACK）")
            InfoRow("ExecuTorch", "executorch-android-qnn 1.5.1 · libexecutorch.so（XNNPACK + QNN 后端）+ libqnn_executorch_backend.so + libfbjni.so · 图像分类（QNN 导出的 .pte 自动走 Hexagon NPU）")
            InfoRow("ONNX Runtime", "onnxruntime-android-qnn 1.29.0 · qnn-runtime 2.43.0 · libonnxruntime.so + libonnxruntime4j_jni.so + QNN HTP 厂商库 · 图像分类（CPU / QNN NPU，float32 / float16 / int8·uint8 量化，支持 .onnx.data 外置权重）")
            InfoRow("MNN", "libllm.so + libfern_mnn_jni.so · ${mnnVersion ?: "检测中…"} · 默认 CPU（OpenCL 基准下无稳定收益，未暴露 UI）")
            InfoRow("ncnn", "libfern_ncnn_jni.so · 静态链接 ${ncnnVersion ?: "检测中…"} + glslang · Vulkan/CPU 图像超分")
            InfoRow("文生图（内置）", "${T2iConfig.ENGINE_NAME} + ggml · libfern_sd_jni.so（CPU 静态链接，非商用外接已移除）")
            InfoRow("ABI 过滤", "arm64-v8a（只打包 arm64-v8a，真机需 64 位 ARM 设备）")
        }

        // ---------------- 关于 ----------------
        DeviceCard(title = "关于", icon = R.drawable.ic_info) {
            InfoRow("应用", "Fern ${BuildConfig.VERSION_NAME}（${BuildConfig.VERSION_CODE}）· 端侧 AI 工具箱")
            InfoRow("开源许可", "Apache License 2.0 · 第三方组件声明见仓库 THIRD_PARTY_NOTICES.md")
            InfoRow("项目主页", "github.com/ReSerendipity/Fern")
            InfoRow("数据与隐私", "模型下载、对话与语音全部在本机完成，不上传任何数据")
        }

        Spacer(Modifier.height(24.dp))
    }
}

@Composable
private fun DeviceCard(title: String, @DrawableRes icon: Int, content: @Composable () -> Unit) {
    Card(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
        shape = RoundedCornerShape(18.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
    ) {
        Column(Modifier.fillMaxWidth().padding(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                FernIcon(icon, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                Spacer(Modifier.width(6.dp))
                Text(title, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
            }
            Spacer(Modifier.height(8.dp))
            content()
        }
    }
}

@Composable
private fun FeaturePill(name: String, supported: Boolean) {
    val (bg, fg) = if (supported) {
        Color(0xFFCDE9D6) to Color(0xFF0F3D25)
    } else {
        Color(0xFFE7E7E2) to Color(0xFF44463F)
    }
    Pill(
        text = name,
        container = bg,
        content = fg,
        icon = if (supported) R.drawable.ic_check else R.drawable.ic_remove,
    )
}