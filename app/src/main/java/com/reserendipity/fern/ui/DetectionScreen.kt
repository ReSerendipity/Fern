package com.reserendipity.fern.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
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
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.reserendipity.fern.R
import com.reserendipity.fern.core.engine.detect.DetectedObject
import com.reserendipity.fern.core.engine.detect.DetectionAnnotator
import com.reserendipity.fern.core.engine.detect.DetectionPostprocess
import kotlin.math.min

@Composable
fun DetectionScreen(
    vm: DetectionViewModel,
    onBack: () -> Unit,
    onGoLibrary: () -> Unit,
    initialModelId: String? = null,
) {
    val state by vm.state.collectAsState()
    val pickLauncher = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        vm.onImagePicked(uri)
    }
    val labelsLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        vm.importLabels(uri)
    }
    val textMeasurer = rememberTextMeasurer()

    DisposableEffect(initialModelId) {
        vm.onScreenVisible(initialModelId)
        onDispose { vm.onScreenHidden() }
    }

    val selectedModel = state.models.firstOrNull { it.id == state.selectedModelId } ?: state.models.firstOrNull()
    val objects = state.visibleObjects
    // 标签在组合阶段预排版，避免每帧 draw 里重新 measure
    val labelLayouts = remember(objects, textMeasurer) {
        objects.map { obj ->
            textMeasurer.measure(
                text = DetectionAnnotator.labelText(obj),
                style = TextStyle(color = Color.White, fontSize = 10.sp, fontWeight = FontWeight.Medium),
            )
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(bottom = 30.dp),
    ) {
        ScreenHeader(
            title = stringResource(R.string.detect_title),
            subtitle = stringResource(R.string.detect_subtitle),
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
                    FernIcon(R.drawable.ic_tab_detect, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.detect_card_model), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    EngineStatusPill(
                        loading = state.engineLoading,
                        loaded = state.engineInfo != null,
                        hasModels = state.models.isNotEmpty(),
                    )
                }
                Spacer(Modifier.height(8.dp))

                if (state.models.isEmpty()) {
                    MissingModelHint(
                        text = stringResource(R.string.detect_empty_model),
                        onGoLibrary = onGoLibrary,
                    )
                } else {
                    val models = state.models
                    ModelPillsRow(
                        models = models,
                        selectedId = selectedModel?.id,
                        enabled = !state.running,
                        onSelect = vm::selectModel,
                    )
                    if (models.size > 1) Spacer(Modifier.height(6.dp))
                    selectedModel?.let { m ->
                        Text(
                            text = stringResource(R.string.image_model_line, m.name, m.sizeBytes.readableSize(), m.sourceLabel),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Spacer(Modifier.height(6.dp))
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(stringResource(R.string.image_gpu_opencl), style = MaterialTheme.typography.bodySmall)
                                Text(
                                    text = stringResource(R.string.detect_gpu_hint) +
                                        if (vm.supportsOpenCl) "" else stringResource(R.string.image_no_opencl),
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
                        Text(
                            text = when (info.labelsFile) {
                                null -> "类别标签：内置 COCO 90 类（输出下标 = labelmap id - 1）"
                                DetectionPostprocess.CUSTOM_LABELS_NAME ->
                                    "类别标签：自定义 labels.txt（${info.labelsCount} 类，按行对应输出下标）"
                                else -> "类别标签：${info.labelsFile}（${info.labelsCount} 类）"
                            },
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        Spacer(Modifier.height(8.dp))
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            OutlinedButton(
                                onClick = { labelsLauncher.launch(arrayOf("*/*")) },
                                enabled = !state.running && !state.engineLoading && !state.labelsBusy,
                            ) { Text(if (state.labelsBusy) stringResource(R.string.detect_reading_labels) else stringResource(R.string.detect_import_labels)) }
                            if (state.hasCustomLabels) {
                                OutlinedButton(
                                    onClick = vm::resetLabels,
                                    enabled = !state.running && !state.engineLoading && !state.labelsBusy,
                                ) { Text(stringResource(R.string.detect_restore_labels)) }
                            }
                        }
                        Spacer(Modifier.height(4.dp))
                        Text(
                            text = "每行一个类别名，按行对应模型输出下标（从 0 开始，不足时回退为「类别 #n」）；保存为模型目录的 labels.txt 并自动重新加载模型。",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        state.labelsNote?.let { note ->
                            Spacer(Modifier.height(4.dp))
                            Text(
                                text = note,
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.primary,
                                fontWeight = FontWeight.Medium,
                            )
                        }
                        state.labelsError?.let { err ->
                            Spacer(Modifier.height(4.dp))
                            InlineError(text = err)
                        }
                    }
                }
            }
        }

        // ============================ 选择图片 + 画框预览 ============================
        Card(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
            shape = RoundedCornerShape(18.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        ) {
            Column(Modifier.fillMaxWidth().padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    FernIcon(R.drawable.ic_tab_detect, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.detect_card_pick), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    Pill(stringResource(R.string.detect_threshold_badge, (state.threshold * 100).toInt()), Color(0xFFD8EEE8), Color(0xFF0D4438))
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
                                contentDescription = "待检测图片预览",
                                contentScale = ContentScale.FillBounds,
                                modifier = Modifier
                                    .fillMaxSize()
                                    .clip(RoundedCornerShape(12.dp))
                                    .background(MaterialTheme.colorScheme.surfaceVariant),
                            )
                            Canvas(Modifier.fillMaxSize()) {
                                objects.forEachIndexed { i, obj ->
                                    drawDetectionBox(obj, labelLayouts.getOrNull(i))
                                }
                            }
                        }
                    }
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = stringResource(R.string.classify_input, state.inputWidth, state.inputHeight),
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
                                R.drawable.ic_tab_detect,
                                size = 30.dp,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Spacer(Modifier.height(6.dp))
                            Text(
                                stringResource(R.string.detect_empty_image),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }

                Spacer(Modifier.height(10.dp))
                Text(
                    text = stringResource(R.string.detect_threshold_label, (state.threshold * 100).toInt()),
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Slider(
                    value = state.threshold,
                    onValueChange = vm::setThreshold,
                    valueRange = 0.05f..0.95f,
                    enabled = !state.running,
                )

                Spacer(Modifier.height(2.dp))
                TaskRunButtons(
                    hasInput = inputBitmap != null,
                    pickEnabled = !state.running,
                    runEnabled = inputBitmap != null &&
                        state.models.isNotEmpty() &&
                        state.engineInfo != null &&
                        !state.engineLoading &&
                        !state.running,
                    running = state.running,
                    runningText = stringResource(R.string.detect_running),
                    idleRunText = stringResource(R.string.detect_run),
                    onPick = {
                        pickLauncher.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                        )
                    },
                    onRun = vm::detect,
                )
                if (state.running) {
                    Spacer(Modifier.height(10.dp))
                    InlineProcessing(stringResource(R.string.image_processing))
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
                        FernIcon(R.drawable.ic_tab_detect, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                        Spacer(Modifier.width(6.dp))
                        Text(stringResource(R.string.detect_result), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                        Spacer(Modifier.weight(1f))
                        Pill(stringResource(R.string.detect_object_count, objects.size), Color(0xFFD8EEE8), Color(0xFF0D4438))
                    }
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = if (objects.isEmpty()) {
                            "当前阈值下没有检测到目标（模型返回 ${res.candidateCount} 个候选框，可调低阈值再看）"
                        } else {
                            "高于阈值的 ${objects.size} 个目标（模型返回 ${res.candidateCount} 个候选框）"
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(10.dp))

                    objects.forEachIndexed { i, obj ->
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(
                                text = "${i + 1}",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.width(18.dp),
                            )
                            Text(
                                text = obj.label,
                                style = MaterialTheme.typography.bodyMedium,
                                fontWeight = if (i == 0) FontWeight.SemiBold else FontWeight.Normal,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f),
                            )
                            Text(
                                text = obj.sizeLabel,
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.padding(end = 8.dp),
                            )
                            Text(
                                text = "${(obj.score * 100).toInt()}%",
                                style = MaterialTheme.typography.labelMedium,
                                fontWeight = if (i == 0) FontWeight.Bold else FontWeight.Normal,
                                color = if (i == 0) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        if (i < objects.lastIndex) Spacer(Modifier.height(6.dp))
                    }

                    Spacer(Modifier.height(12.dp))
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Button(
                            onClick = vm::saveAnnotated,
                            enabled = objects.isNotEmpty() && !state.saving && !state.running,
                        ) { Text(if (state.saving) stringResource(R.string.detect_saving) else stringResource(R.string.detect_save)) }
                        if (objects.isEmpty()) {
                            Text(
                                text = stringResource(R.string.detect_no_savable),
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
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
                    Spacer(Modifier.height(12.dp))
                    Text(
                        text = "推理 ${res.inferenceMs} ms（预处理 ${res.preprocessMs} ms）· 输入 ${res.inputWidth}×${res.inputHeight} ${res.inputDtype} ${res.inputLayout} · " +
                            "NMS IoU ${"%.2f".format(java.util.Locale.US, res.nmsIou)}（合并 ${res.nmsDropped} 个重复框）· ${res.runtime}" +
                            (res.labelsSource?.let { " · 标签 $it" } ?: " · 标签 COCO 90 类"),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
    }
}

/** 在预览图上画一个检测框与类别标签。 */
private fun androidx.compose.ui.graphics.drawscope.DrawScope.drawDetectionBox(
    obj: DetectedObject,
    labelLayout: androidx.compose.ui.text.TextLayoutResult?,
) {
    val left = obj.left * size.width
    val top = obj.top * size.height
    val right = obj.right * size.width
    val bottom = obj.bottom * size.height
    val w = (right - left).coerceAtLeast(1f)
    val h = (bottom - top).coerceAtLeast(1f)
    val color = Color(DetectionAnnotator.BOX_COLORS[Math.floorMod(obj.classIndex, DetectionAnnotator.BOX_COLORS.size)])

    drawRect(
        color = color,
        topLeft = Offset(left, top),
        size = Size(w, h),
        style = Stroke(width = 2.5.dp.toPx()),
    )

    if (labelLayout == null) return
    val padding = 3f.dp.toPx()
    val labelW = labelLayout.size.width + padding * 2
    val labelH = labelLayout.size.height + padding * 2
    val labelTop = (top - labelH).coerceAtLeast(0f)
    drawRect(
        color = color,
        topLeft = Offset(left, labelTop),
        size = Size(labelW, labelH),
    )
    drawText(
        textLayoutResult = labelLayout,
        topLeft = Offset(left + padding, labelTop + padding),
    )
}