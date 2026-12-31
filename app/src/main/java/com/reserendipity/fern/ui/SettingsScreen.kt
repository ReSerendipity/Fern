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
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.reserendipity.fern.BuildConfig
import com.reserendipity.fern.R
import com.reserendipity.fern.core.device.DeviceCapabilityDetector
import com.reserendipity.fern.core.engine.t2i.T2iConfig
import com.reserendipity.fern.core.model.ModelTask
import java.util.Locale

@Composable
fun SettingsScreen(vm: SettingsViewModel) {
    val state by vm.state.collectAsState()
    val installed by vm.installed.collectAsState()
    val cap = state.capability
    val t2iModels = installed.filter { it.task == ModelTask.T2I }

    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
    ) {
        ScreenHeader(
            title = stringResource(R.string.settings_title),
            subtitle = stringResource(R.string.settings_subtitle),
        )

        Row(modifier = Modifier.padding(horizontal = 20.dp, vertical = 2.dp)) {
            OutlinedButton(onClick = vm::refreshDevice) {
                FernIcon(R.drawable.ic_refresh, size = 18.dp)
                Spacer(Modifier.width(8.dp))
                Text(stringResource(R.string.settings_redetect))
            }
        }

        // ---------------- 设备信息 ----------------
        DeviceCard(title = stringResource(R.string.settings_card_device), icon = R.drawable.ic_tab_device) {
            InfoRow(stringResource(R.string.settings_label_device), "${cap.manufacturer} ${cap.model}")
            InfoRow(stringResource(R.string.settings_label_soc), cap.soc)
            InfoRow(stringResource(R.string.settings_label_hardware), cap.hardware)
            InfoRow(stringResource(R.string.settings_label_android), stringResource(R.string.settings_android_value, cap.androidRelease, cap.apiLevel))
            InfoRow(stringResource(R.string.settings_label_abis), cap.abis.joinToString(", "))
            InfoRow(stringResource(R.string.settings_label_cpu), "${cap.cpuCores} 核" + (cap.cpuMaxFreqGhz?.let { String.format(Locale.US, " · 最高 %.2f GHz", it) } ?: ""))
        }

        // ---------------- 加速适配 ----------------
        DeviceCard(title = stringResource(R.string.settings_card_accel), icon = R.drawable.ic_speed) {
            InfoRow(
                stringResource(R.string.settings_label_soc_vendor),
                stringResource(
                    R.string.settings_soc_vendor_value,
                    cap.socVendor.label,
                    stringResource(if (cap.isArm64) R.string.settings_arm64_ok else R.string.settings_arm64_no),
                ),
            )
            InfoRow(
                stringResource(R.string.settings_label_opencl),
                stringResource(if (cap.supportsOpenCl) R.string.settings_opencl_found else R.string.settings_opencl_missing),
            )
            InfoRow(
                stringResource(R.string.settings_label_vulkan),
                stringResource(if (cap.supportsVulkan) R.string.settings_vulkan_found else R.string.settings_vulkan_missing),
            )
            InfoRow(
                stringResource(R.string.settings_label_gguf_accel),
                if (cap.supportsSnapdragonLlamaRuntime) {
                    "Snapdragon 运行时：自动 / OpenCL GPU / Hexagon NPU，失败逐级回退 CPU"
                } else {
                    "非 Qualcomm 平台：跳过 Snapdragon 运行时，仅 CPU 静态库"
                },
            )
            InfoRow(
                stringResource(R.string.settings_label_litert),
                if (cap.supportsOpenCl) {
                    "OpenCL GPU 可选（页面开关，失败回退 CPU/XNNPACK）"
                } else {
                    "OpenCL 未探测到：GPU 开关会尝试加载并在失败时回退 CPU/XNNPACK"
                },
            )
            InfoRow(
                stringResource(R.string.settings_label_qnn),
                if (cap.supportsQnnNpu) {
                    "Qualcomm 平台：QNN NPU 可选（模型 / context binary 需与设备 HTP 档位匹配）"
                } else {
                    "非 Qualcomm 平台：ONNX QNN 选择后回退 CPU；ExecuTorch QNN .pte 会明确拒绝并提示改用 XNNPACK 版"
                },
            )
        }

        // ---------------- 内存与存储 ----------------
        DeviceCard(title = stringResource(R.string.settings_card_memory), icon = R.drawable.ic_memory) {
            val total = cap.totalRamBytes.coerceAtLeast(1L)
            val availFrac = (cap.availRamBytes.toFloat() / total).coerceIn(0f, 1f)
            InfoRow(
                stringResource(R.string.settings_label_ram),
                stringResource(
                    R.string.settings_ram_value,
                    DeviceCapabilityDetector.formatGb(cap.totalRamBytes),
                    DeviceCapabilityDetector.formatGb(cap.availRamBytes),
                ),
            )
            LinearProgressIndicator(
                progress = { availFrac },
                modifier = Modifier.fillMaxWidth().height(6.dp).padding(top = 2.dp),
                strokeCap = StrokeCap.Round,
            )
            Spacer(Modifier.height(8.dp))
            InfoRow(stringResource(R.string.settings_label_heap), DeviceCapabilityDetector.formatGb(cap.appHeapLimitBytes))
            val dataTotal = cap.dataTotalBytes.coerceAtLeast(1L)
            val freeFrac = (cap.dataFreeBytes.toFloat() / dataTotal).coerceIn(0f, 1f)
            InfoRow(
                stringResource(R.string.settings_label_storage),
                stringResource(
                    R.string.settings_storage_value,
                    DeviceCapabilityDetector.formatGb(cap.dataFreeBytes),
                    DeviceCapabilityDetector.formatGb(cap.dataTotalBytes),
                ),
            )
            LinearProgressIndicator(
                progress = { freeFrac },
                modifier = Modifier.fillMaxWidth().height(6.dp).padding(top = 2.dp),
                strokeCap = StrokeCap.Round,
                color = MaterialTheme.colorScheme.tertiary,
            )
        }

        // ---------------- CPU 特性 ----------------
        DeviceCard(title = stringResource(R.string.settings_card_cpu), icon = R.drawable.ic_speed) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FeaturePill("dotprod", cap.supportsDotprod)
                FeaturePill("i8mm", cap.supportsI8mm)
                FeaturePill("bf16", cap.supportsBf16)
            }
            Spacer(Modifier.height(8.dp))
            if (cap.cpuFeatures.isEmpty()) {
                Text(
                    text = stringResource(R.string.settings_cpu_features_empty),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            } else {
                Text(
                    text = stringResource(
                        R.string.settings_cpu_features_count,
                        cap.cpuFeatures.size,
                        cap.cpuFeatures.joinToString(" "),
                    ),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        // ---------------- 推理建议 ----------------
        DeviceCard(title = stringResource(R.string.settings_card_suggestions), icon = R.drawable.ic_bulb) {
            InfoRow(stringResource(R.string.settings_label_threads), stringResource(R.string.settings_threads_value, cap.recommendedThreads))
            InfoRow(
                stringResource(R.string.settings_label_budget),
                stringResource(R.string.settings_budget_value, DeviceCapabilityDetector.formatGb(cap.recommendedModelBudgetBytes)),
            )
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
        DeviceCard(title = stringResource(R.string.settings_card_t2i), icon = R.drawable.ic_tab_t2i) {
            InfoRow(stringResource(R.string.settings_label_engine), "${T2iConfig.ENGINE_NAME}（MIT 许可）+ ggml · libfern_sd_jni.so · arm64-v8a 静态链接")
            InfoRow(stringResource(R.string.settings_label_backend), "CPU（armv8-a 基线指令集，最多 8 线程，任意 arm64-v8a 设备可用；暂未提供 GPU / NPU 加速）")
            InfoRow(stringResource(R.string.settings_label_sampling), "euler_a / discrete · 默认 ${T2iConfig.STEPS_DEFAULT} 步（${T2iConfig.STEPS_MIN}–${T2iConfig.STEPS_MAX}）· CFG ${T2iConfig.CFG_DEFAULT}（${T2iConfig.CFG_MIN}–${T2iConfig.CFG_MAX}）")
            InfoRow(
                stringResource(R.string.settings_label_model),
                if (t2iModels.isEmpty()) {
                    "未安装：请在「模型库」下载 DreamShaper 8 LCM（SD1.5 · Q4_0 · 约 1.55 GB）"
                } else {
                    "已安装 ${t2iModels.size} 个：${t2iModels.joinToString("、") { it.name }}"
                },
            )
            Spacer(Modifier.height(6.dp))
            Text(
                text = "Fern 自带完整推理引擎，模型下载校验后完全离线生成；不需要安装 Local Dream 等任何外部 App，也不再申请本机 HTTP 明文访问。",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        // ---------------- 引擎信息 ----------------
        DeviceCard(title = stringResource(R.string.settings_card_engines), icon = R.drawable.ic_build) {
            InfoRow("llama.cpp", "libfern_llama_cpu.so（CPU 静态）+ libfern_llama_sd.so + Snapdragon 运行时（OpenCL / Hexagon HTP）· 版本 ${state.llamaVersion ?: stringResource(R.string.settings_detecting)} · GGUF 对话支持自动 / CPU / OpenCL GPU / Hexagon NPU")
            InfoRow("sherpa-onnx", "libsherpa-onnx-jni.so · 自编译 · ONNX Runtime 1.28.2 静态库")
            InfoRow("LiteRT-LM", "litertlm-android 0.19.1 · liblitertlm_jni.so · 对话页可切 GPU（OpenCL，失败自动回退 CPU）")
            InfoRow("LiteRT（TFLite）", "litert 2.5.0 + litert-gpu 2.5.0 · libLiteRt.so + liblitert_jni.so + libLiteRtClGlAccelerator.so · 图像分类 + 目标检测 + 图像分割（float32 / int8 / uint8 量化 I/O，页面可切 GPU OpenCL，失败回退 CPU/XNNPACK）")
            InfoRow("ExecuTorch", "executorch-android-qnn 1.5.1 · libexecutorch.so（XNNPACK + QNN 后端）+ libqnn_executorch_backend.so + libfbjni.so · 图像分类（QNN 导出的 .pte 自动走 Hexagon NPU）")
            InfoRow("ONNX Runtime", "onnxruntime-android-qnn 1.29.0 · qnn-runtime 2.43.0 · libonnxruntime.so + libonnxruntime4j_jni.so + QNN HTP 厂商库 · 图像分类（CPU / QNN NPU，float32 / float16 / int8·uint8 量化，支持 .onnx.data 外置权重）")
            InfoRow("MNN", "libllm.so + libfern_mnn_jni.so · ${state.mnnVersion ?: stringResource(R.string.settings_detecting)} · 默认 CPU（OpenCL 基准下无稳定收益，未暴露 UI）")
            InfoRow("ncnn", "libfern_ncnn_jni.so · 静态链接 ${state.ncnnVersion ?: stringResource(R.string.settings_detecting)} + glslang · Vulkan/CPU 图像超分")
            InfoRow("文生图（内置）", "${T2iConfig.ENGINE_NAME} + ggml · libfern_sd_jni.so（CPU 静态链接，非商用外接已移除）")
            InfoRow(stringResource(R.string.settings_label_abi_filter), "arm64-v8a（只打包 arm64-v8a，真机需 64 位 ARM 设备）")
        }

        // ---------------- 关于 ----------------
        DeviceCard(title = stringResource(R.string.settings_card_about), icon = R.drawable.ic_info) {
            InfoRow(stringResource(R.string.settings_label_app), "Fern ${BuildConfig.VERSION_NAME}（${BuildConfig.VERSION_CODE}）· 端侧 AI 工具箱")
            InfoRow(stringResource(R.string.settings_label_license), "Apache License 2.0 · 第三方组件声明见仓库 THIRD_PARTY_NOTICES.md")
            InfoRow(stringResource(R.string.settings_label_homepage), "github.com/ReSerendipity/Fern")
            InfoRow(stringResource(R.string.settings_label_privacy), stringResource(R.string.settings_privacy_value))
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
