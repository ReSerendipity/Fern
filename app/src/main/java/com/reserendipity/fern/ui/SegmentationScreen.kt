package com.reserendipity.fern.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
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
import com.reserendipity.fern.core.engine.segment.SegmentationPostprocess
import com.reserendipity.fern.core.engine.segment.SegmentClassShare
import java.util.Locale
import kotlin.math.min

@Composable
fun SegmentationScreen(
    vm: SegmentationViewModel,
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
            title = "图像分割",
            subtitle = "LiteRT（TFLite）离线图像分割 · 人像 6 类 / PASCAL VOC 21 类区域着色，图片不离开手机",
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
                    FernIcon(R.drawable.ic_tab_segment, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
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
                        text = "还没有可用的 .tflite 分割模型。可在模型库下载 MediaPipe Selfie · LiteRT（约 15.6 MB，人像 6 类）或 DeepLabV3 · int8 · LiteRT（约 1.0 MB，PASCAL VOC 21 类），下载后会自动加载。",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(10.dp))
                    Button(onClick = onGoLibrary) { Text("去模型库下载") }
                } else {
                    val models = state.models
                    if (models.size > 1) {
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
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
                        Spacer(Modifier.height(6.dp))
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text("GPU 加速（OpenCL）", style = MaterialTheme.typography.bodySmall)
                                Text(
                                    "关闭为 CPU/XNNPACK；首次 GPU 加载约 0.6~1 秒，失败自动回退 CPU" +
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
                        val classHint = when (info.classes) {
                            6 -> "类别：内置 6 类（背景 / 头发 / 身体皮肤 / 面部皮肤 / 衣服 / 其他配饰）· 逐像素 argmax"
                            21 -> "类别：PASCAL VOC 21 类（背景 / 飞机 / 自行车 / … / 狗 / 人 / 电视）· 逐像素 argmax"
                            else -> "类别：共 ${info.classes} 类（无内置标签时显示类别序号）· 逐像素 argmax"
                        }
                        Text(
                            text = classHint,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        }

        // ============================ 选择图片 + 掩码叠加预览 ============================
        Card(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
            shape = RoundedCornerShape(18.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        ) {
            Column(Modifier.fillMaxWidth().padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    FernIcon(R.drawable.ic_tab_segment, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(6.dp))
                    Text("选择图片", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    val classPill = when (state.engineInfo?.classes) {
                        6 -> "人像 6 类"
                        21 -> "PASCAL 21 类"
                        null -> "语义分割"
                        else -> "语义 ${state.engineInfo?.classes} 类"
                    }
                    Pill(classPill, Color(0xFFE6DDF5), Color(0xFF3F2A69))
                }
                Spacer(Modifier.height(10.dp))

                val inputBitmap = state.inputBitmap
                if (inputBitmap != null) {
                    BoxWithConstraints(Modifier.fillMaxWidth()) {
                        val ratio = inputBitmap.width.toFloat() / inputBitmap.height.toFloat()
                        val maxW = maxWidth
                        val maxH = 320.dp
                        val boxW = min(maxW.value, (maxH.value * ratio))
                        val boxH = boxW / ratio
                        Box(
                            modifier = Modifier.width(boxW.dp).height(boxH.dp),
                            contentAlignment = Alignment.Center,
                        ) {
                            Image(
                                bitmap = inputBitmap.asImageBitmap(),
                                contentDescription = "待分割图片预览",
                                contentScale = ContentScale.FillBounds,
                                modifier = Modifier
                                    .fillMaxSize()
                                    .clip(RoundedCornerShape(12.dp))
                                    .background(MaterialTheme.colorScheme.surfaceVariant),
                            )
                            state.overlayBitmap?.let { overlay ->
                                Image(
                                    bitmap = overlay.asImageBitmap(),
                                    contentDescription = "分割掩码叠加层",
                                    contentScale = ContentScale.FillBounds,
                                    modifier = Modifier.fillMaxSize().clip(RoundedCornerShape(12.dp)),
                                )
                            }
                        }
                    }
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
                                R.drawable.ic_tab_segment,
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
                        onClick = vm::segment,
                        enabled = inputBitmap != null &&
                            state.models.isNotEmpty() &&
                            state.engineInfo != null &&
                            !state.engineLoading &&
                            !state.running,
                        modifier = Modifier.weight(1f),
                    ) { Text(if (state.running) "分割中…" else "开始分割") }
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

        // ============================ 结果：图例 + 占比 + 耗时 ============================
        state.result?.let { res ->
            Card(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
                shape = RoundedCornerShape(18.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            ) {
                Column(Modifier.fillMaxWidth().padding(16.dp)) {
                    val sortedShares = res.shares.sortedWith(
                        compareByDescending<SegmentClassShare> { it.fraction }.thenBy { it.classIndex }
                    )
                    val dominant = res.dominant
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        FernIcon(R.drawable.ic_tab_segment, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                        Spacer(Modifier.width(6.dp))
                        Text("分割结果", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                        Spacer(Modifier.weight(1f))
                        Pill(
                            text = dominant?.let { "${it.label} ${it.percentLabel}" } ?: "无结果",
                            container = Color(0xFFE6DDF5),
                            content = Color(0xFF3F2A69),
                        )
                    }
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = if (res.classes == 6) {
                            String.format(
                                Locale.US,
                                "人物主体（非背景区域）占画面 %.1f%%，共 %d 类逐像素分类",
                                res.foregroundFraction * 100f,
                                res.classes,
                            )
                        } else {
                            String.format(
                                Locale.US,
                                "非背景区域占画面 %.1f%%，共 %d 类逐像素分类",
                                res.foregroundFraction * 100f,
                                res.classes,
                            )
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    if (res.foregroundFraction < 0.01f) {
                        Spacer(Modifier.height(4.dp))
                        Text(
                            text = if (res.classes == 6) {
                                "画面几乎全是背景：没有找到人物主体。该模型针对人像训练，动物、风景等图片通常会被整张判为背景。"
                            } else {
                                "画面几乎全是背景：没有识别出明显的非背景区域，可换一张主体更清晰的图片再试。"
                            },
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.error,
                        )
                    }
                    Spacer(Modifier.height(10.dp))

                    sortedShares.forEachIndexed { i, share ->
                        val swatch = Color(SegmentationPostprocess.paletteColor(share.classIndex))
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Box(
                                modifier = Modifier
                                    .size(14.dp)
                                    .clip(RoundedCornerShape(4.dp))
                                    .background(swatch),
                            )
                            Spacer(Modifier.width(8.dp))
                            Text(
                                text = share.label,
                                style = MaterialTheme.typography.bodyMedium,
                                fontWeight = if (share.classIndex == dominant?.classIndex) FontWeight.SemiBold else FontWeight.Normal,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f),
                            )
                            Text(
                                text = share.percentLabel,
                                style = MaterialTheme.typography.labelMedium,
                                fontWeight = if (share.classIndex == dominant?.classIndex) FontWeight.Bold else FontWeight.Normal,
                                color = if (share.classIndex == dominant?.classIndex) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        if (i < sortedShares.lastIndex) Spacer(Modifier.height(6.dp))
                    }

                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = "背景（第 1 类）不在预览图上叠加颜色；掩码 ${res.maskWidth}×${res.maskHeight} 最近邻放大到预览尺寸，其余类别以半透明彩色叠加。",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(12.dp))
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(
                            onClick = vm::saveOverlay,
                            enabled = !state.running && state.exporting == null,
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text(
                                if (state.exporting == SegmentationViewModel.EXPORT_OVERLAY) "正在保存掩码叠加图…"
                                else "保存掩码叠加图"
                            )
                        }
                        OutlinedButton(
                            onClick = vm::saveCutout,
                            enabled = !state.running && state.exporting == null && res.foregroundFraction > 0f,
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text(
                                if (state.exporting == SegmentationViewModel.EXPORT_CUTOUT) "正在保存透明背景抠图…"
                                else "保存透明背景抠图 PNG"
                            )
                        }
                    }
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = "掩码叠加图：把预览图与半透明彩色掩码合成后保存为不透明 PNG；透明背景抠图：保留非背景类别原图像素、背景类透明（RGBA PNG）。两者均经相册保存到 Pictures/Fern/，尺寸同预览图（最长边 ≤ 1024），保存后保留当前掩码叠加状态。",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    if (res.foregroundFraction <= 0f) {
                        Spacer(Modifier.height(4.dp))
                        Text(
                            text = "画面几乎全是背景，没有可抠出的前景区域，透明背景抠图不可用",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    state.savedMessage?.let { msg ->
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = msg,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.primary,
                            fontWeight = FontWeight.Medium,
                        )
                    }
                    Spacer(Modifier.height(10.dp))
                    Text(
                        text = "推理 ${res.inferenceMs} ms（预处理 ${res.preprocessMs} ms）· 输入 ${res.inputWidth}×${res.inputHeight} ${res.inputDtype} ${res.inputLayout} · 掩码 ${res.maskWidth}×${res.maskHeight}×${res.classes} · ${res.runtime}",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
    }
}