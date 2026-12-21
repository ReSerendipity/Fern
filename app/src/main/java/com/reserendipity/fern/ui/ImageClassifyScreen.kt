package com.reserendipity.fern.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.reserendipity.fern.R
import com.reserendipity.fern.core.engine.onnx.OnnxExecutionBackend
import com.reserendipity.fern.core.model.ModelFormat

@Composable
fun ImageClassifyScreen(
    vm: ImageClassifyViewModel,
    onBack: () -> Unit,
    onGoLibrary: () -> Unit,
    initialModelId: String? = null,
) {
    val state by vm.state.collectAsState()
    val pickLauncher = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        vm.onImagePicked(uri)
    }

    DisposableEffect(initialModelId) {
        vm.onScreenVisible(initialModelId)
        onDispose { vm.onScreenHidden() }
    }

    val selectedModel = state.models.firstOrNull { it.id == state.selectedModelId } ?: state.models.firstOrNull()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(bottom = 30.dp),
    ) {
        ScreenHeader(
            title = "图像分类",
            subtitle = "TFLite / LiteRT、ExecuTorch 与 ONNX Runtime 三引擎离线分类 · 全流程本机推理不上传图片",
            onBack = onBack,
        )

        state.error?.let { err ->
            Card(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 4.dp),
                shape = RoundedCornerShape(14.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer),
            ) {
                InlineError(
                    text = err,
                    color = MaterialTheme.colorScheme.onErrorContainer,
                    modifier = Modifier.padding(12.dp),
                )
            }
        }

        // ============================ 模型与引擎 ============================
        Card(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
            shape = RoundedCornerShape(18.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        ) {
            Column(Modifier.fillMaxWidth().padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    FernIcon(R.drawable.ic_tab_classify, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(6.dp))
                    Text("模型与引擎", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    when {
                        state.engineLoading -> Pill("加载中…", Color(0xFFD3E8F0), Color(0xFF173E4D))
                        state.engineInfo != null -> Pill("已加载", Color(0xFFCDE9D6), Color(0xFF0F3D25))
                        state.models.isEmpty() -> Pill("未安装", Color(0xFFE7E7E2), Color(0xFF44463F))
                        else -> Pill("未加载", Color(0xFFE7E7E2), Color(0xFF44463F))
                    }
                }
                Spacer(Modifier.height(8.dp))

                if (state.models.isEmpty()) {
                    Text(
                        text = "还没有安装图像分类模型。可在模型库下载 MobileNetV4 Conv Small · LiteRT（约 14.4 MB）、int8 量化版 MobileNetV4（约 4.0 MB）、EfficientNetV2-S · ExecuTorch（约 32 MB）或 MobileNetV2 · ONNX（约 14 MB），均为 ImageNet-1k 1000 类。",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(10.dp))
                    Button(onClick = onGoLibrary) { Text("去模型库下载") }
                } else {
                    val models = state.models
                    if (models.size > 1) {
                        Row(
                            modifier = Modifier.horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            models.forEach { m ->
                                val isSel = m.id == selectedModel?.id
                                Pill(
                                    text = (if (isSel) "● " else "○ ") + m.name,
                                    container = if (isSel) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant,
                                    content = if (isSel) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurfaceVariant,
                                    modifier = Modifier.clickable(enabled = !state.running) { vm.selectModel(m.id) },
                                )
                            }
                        }
                        Spacer(Modifier.height(6.dp))
                    }
                    selectedModel?.let { m ->
                        Text(
                            text = "模型：${m.name} · ${m.sizeBytes.readableSize()} · ${m.sourceLabel}",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                        if (m.formatId == ModelFormat.TFLITE.id) {
                            Spacer(Modifier.height(6.dp))
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Column(modifier = Modifier.weight(1f)) {
                                    Text("GPU 加速（OpenCL）", style = MaterialTheme.typography.bodySmall)
                                    Text(
                                        "关闭为 CPU/XNNPACK；首次 GPU 加载约 0.4~1 秒，失败自动回退 CPU" +
                                            if (vm.supportsOpenCl) "" else "（未检测到 OpenCL）",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                }
                                Switch(
                                    checked = state.liteRtGpu,
                                    onCheckedChange = vm::selectLiteRtGpu,
                                    enabled = !state.running && !state.engineLoading,
                                )
                            }
                        }
                        if (m.formatId == ModelFormat.ONNX.id) {
                            Spacer(Modifier.height(8.dp))
                            Column {
                                Text(
                                    text = "执行后端",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                                Spacer(Modifier.height(4.dp))
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                ) {
                                    OnnxExecutionBackend.entries.forEach { b ->
                                        val isSel = b == state.onnxBackend
                                        Pill(
                                            text = (if (isSel) "● " else "○ ") + b.label +
                                                if (b == OnnxExecutionBackend.QNN && !vm.supportsQnnNpu) "（不可用）" else "",
                                            container = if (isSel) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant,
                                            content = if (isSel) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurfaceVariant,
                                            modifier = Modifier.clickable(enabled = !state.running) { vm.selectOnnxBackend(b) },
                                        )
                                    }
                                }
                            }
                            Spacer(Modifier.height(3.dp))
                            Text(
                                text = (if (vm.supportsQnnNpu) "" else "当前设备非 Qualcomm 平台：QNN NPU 不可用，选择后会回退 CPU；") +
                                    "自动：优先 XNNPACK，创建失败回退 CPU；CPU 为纯 CPU EP；NNAPI / QNN NPU 可手动选择（失败同样回退 CPU；QNN AAR 未内置 XNNPACK / NNAPI EP，选它们会显示 CPU 回退；动态 batch 模型会被 QNN 静默回退 CPU）",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                    state.engineError?.let { err ->
                        Spacer(Modifier.height(6.dp))
                        InlineError(text = err)
                    }
                    state.engineInfo?.let { info ->
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = info.summaryLine,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        Spacer(Modifier.height(3.dp))
                        Text(
                            text = if (info.labelsFile != null) {
                                "类别标签：${info.labelsFile}（${info.labelsCount} 类）"
                            } else {
                                "未找到标签文件（imagenet_classes.txt / labels.txt / classes.txt），结果将显示类别序号"
                            },
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        }

        // ============================ 选择图片 ============================
        Card(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
            shape = RoundedCornerShape(18.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        ) {
            Column(Modifier.fillMaxWidth().padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    FernIcon(R.drawable.ic_tab_classify, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(6.dp))
                    Text("选择图片", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    Pill("Top-5", Color(0xFFD8EEE8), Color(0xFF0D4438))
                }
                Spacer(Modifier.height(10.dp))

                val inputBitmap = state.inputBitmap
                if (inputBitmap != null) {
                    Image(
                        bitmap = inputBitmap.asImageBitmap(),
                        contentDescription = "待分类图片预览",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 72.dp, max = 260.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background(MaterialTheme.colorScheme.surfaceVariant),
                    )
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = "输入：${state.inputWidth}×${state.inputHeight}",
                        style = MaterialTheme.typography.bodySmall,
                        fontWeight = FontWeight.Medium,
                    )
                    state.inputNote?.let { note ->
                        Spacer(Modifier.height(3.dp))
                        Text(
                            text = note,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                } else {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(128.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background(MaterialTheme.colorScheme.surfaceVariant),
                        contentAlignment = Alignment.Center,
                    ) {
                        Column(horizontalAlignment = Alignment.CenterHorizontally) {
                            FernIcon(
                                R.drawable.ic_tab_classify,
                                size = 30.dp,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Spacer(Modifier.height(6.dp))
                            Text(
                                "还没有选择图片",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }

                Spacer(Modifier.height(12.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        onClick = {
                            pickLauncher.launch(
                                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                            )
                        },
                        enabled = !state.running,
                        modifier = Modifier.weight(1f),
                    ) { Text(if (inputBitmap == null) "选择图片" else "重新选择") }
                    Button(
                        onClick = vm::classify,
                        enabled = inputBitmap != null &&
                            state.models.isNotEmpty() &&
                            state.engineInfo != null &&
                            !state.engineLoading &&
                            !state.running,
                        modifier = Modifier.weight(1f),
                    ) { Text(if (state.running) "分类中…" else "开始分类") }
                }
                if (state.running) {
                    Spacer(Modifier.height(10.dp))
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        CircularProgressIndicator(Modifier.size(16.dp), strokeWidth = 2.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(
                            "正在预处理并推理…",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        }

        // ============================ 结果 ============================
        state.result?.let { res ->
            Card(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
                shape = RoundedCornerShape(18.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            ) {
                Column(Modifier.fillMaxWidth().padding(16.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        FernIcon(R.drawable.ic_tab_classify, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                        Spacer(Modifier.width(6.dp))
                        Text("Top-5 识别结果", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                        Spacer(Modifier.weight(1f))
                        Pill("${res.outputCount} 类", Color(0xFFD8EEE8), Color(0xFF0D4438))
                    }
                    Spacer(Modifier.height(10.dp))

                    val top1 = res.predictions.firstOrNull()
                    if (top1 != null) {
                        Text(
                            text = top1.label,
                            style = MaterialTheme.typography.titleLarge,
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.primary,
                        )
                        Spacer(Modifier.height(2.dp))
                        Text(
                            text = "Top-1 置信度 ${top1.probability.formatPercent()}%",
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.Medium,
                        )
                        Spacer(Modifier.height(12.dp))
                    }

                    res.predictions.forEachIndexed { i, p ->
                        val prob = p.probability.coerceIn(0f, 1f)
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(
                                text = "${i + 1}",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.width(16.dp),
                            )
                            Text(
                                text = p.label,
                                style = MaterialTheme.typography.bodyMedium,
                                fontWeight = if (i == 0) FontWeight.SemiBold else FontWeight.Normal,
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f),
                            )
                            Spacer(Modifier.width(8.dp))
                            Text(
                                text = "${prob.formatPercent()}%",
                                style = MaterialTheme.typography.labelMedium,
                                fontWeight = if (i == 0) FontWeight.Bold else FontWeight.Normal,
                                color = if (i == 0) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        Spacer(Modifier.height(4.dp))
                        LinearProgressIndicator(
                            progress = { prob },
                            modifier = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(50)),
                            color = if (i == 0) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.primary.copy(alpha = 0.45f),
                        )
                        if (i < res.predictions.lastIndex) Spacer(Modifier.height(10.dp))
                    }

                    Spacer(Modifier.height(12.dp))
                    Text(
                        text = "推理 ${res.inferenceMs} ms（预处理 ${res.preprocessMs} ms）· 输入 ${res.inputWidth}×${res.inputHeight} ${res.inputDtype} ${res.inputLayout} · softmax over ${res.outputCount} 类" +
                            (res.labelsSource?.let { " · 标签 $it" } ?: " · 无标签文件"),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
    }
}

private fun Float.formatPercent(): String = String.format(java.util.Locale.US, "%.1f", this * 100f)