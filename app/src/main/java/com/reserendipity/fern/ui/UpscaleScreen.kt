package com.reserendipity.fern.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.material3.TextButton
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
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.reserendipity.fern.R

@Composable
fun UpscaleScreen(vm: UpscaleViewModel, onBack: () -> Unit, onGoLibrary: () -> Unit) {
    val state by vm.state.collectAsState()
    val pickLauncher = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        vm.onImagePicked(uri)
    }

    DisposableEffect(Unit) {
        vm.onScreenVisible()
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
            title = stringResource(R.string.upscale_title),
            subtitle = stringResource(R.string.upscale_subtitle),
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
                    FernIcon(R.drawable.ic_tab_upscale, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.upscale_card_model), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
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
                        text = stringResource(R.string.upscale_empty_model),
                        onGoLibrary = onGoLibrary,
                    )
                } else {
                    val models = state.models
                    ModelPillsRow(
                        models = models,
                        selectedId = selectedModel?.id,
                        enabled = !state.processing,
                        onSelect = vm::selectModel,
                    )
                    if (models.size > 1) Spacer(Modifier.height(6.dp))
                    selectedModel?.let { m ->
                        Text(
                            text = stringResource(R.string.upscale_model_line, m.name, m.sizeBytes.readableSize(), m.sourceLabel),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    state.engineInfo?.let { info ->
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = "ncnn ${info.version} · ${info.backendLabel} · 加载 ${info.loadMs} ms",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        if (info.gpuError.isNotBlank()) {
                            Spacer(Modifier.height(4.dp))
                            Text(
                                text = "Vulkan 不可用，已回退 CPU：${info.gpuError}",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                    Spacer(Modifier.height(6.dp))
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text(stringResource(R.string.upscale_gpu_vulkan), style = MaterialTheme.typography.bodySmall)
                            Text(
                                text = stringResource(R.string.upscale_gpu_hint),
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        Switch(
                            checked = state.preferGpu,
                            onCheckedChange = vm::setPreferGpu,
                            enabled = !state.processing && !state.engineLoading,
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
                    FernIcon(R.drawable.ic_tab_upscale, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.upscale_card_pick), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    Pill(stringResource(R.string.upscale_badge_x4), Color(0xFFE6DDF5), Color(0xFF3F2A69))
                }
                Spacer(Modifier.height(10.dp))

                val inputBitmap = state.inputBitmap
                if (inputBitmap != null) {
                    Image(
                        bitmap = inputBitmap.asImageBitmap(),
                        contentDescription = "输入图片预览",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 72.dp, max = 260.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background(MaterialTheme.colorScheme.surfaceVariant),
                    )
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = stringResource(R.string.upscale_input_output, state.inputWidth, state.inputHeight, state.inputWidth * 4, state.inputHeight * 4),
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
                                R.drawable.ic_tab_upscale,
                                size = 30.dp,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Spacer(Modifier.height(6.dp))
                            Text(
                                stringResource(R.string.upscale_empty_image),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }

                Spacer(Modifier.height(12.dp))
                TaskRunButtons(
                    hasInput = inputBitmap != null,
                    pickEnabled = !state.processing,
                    runEnabled = inputBitmap != null &&
                        state.models.isNotEmpty() &&
                        state.engineInfo != null &&
                        !state.engineLoading &&
                        !state.processing,
                    running = state.processing,
                    runningText = stringResource(R.string.upscale_run),
                    idleRunText = stringResource(R.string.upscale_run),
                    onPick = {
                        pickLauncher.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                        )
                    },
                    onRun = vm::startUpscale,
                )
            }
        }

        // ============================ 处理中 ============================
        if (state.processing) {
            Card(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
                shape = RoundedCornerShape(18.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            ) {
                Column(Modifier.fillMaxWidth().padding(16.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        CircularProgressIndicator(Modifier.size(16.dp), strokeWidth = 2.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = if (state.progressTotal > 0) {
                                stringResource(R.string.upscale_processing, state.progressDone, state.progressTotal)
                            } else {
                                stringResource(R.string.upscale_preparing)
                            },
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.Medium,
                        )
                        Spacer(Modifier.weight(1f))
                        TextButton(onClick = vm::cancelUpscale) { Text(stringResource(R.string.upscale_stop)) }
                    }
                    Spacer(Modifier.height(8.dp))
                    val progress = if (state.progressTotal > 0) {
                        state.progressDone.toFloat() / state.progressTotal.toFloat()
                    } else {
                        0f
                    }
                    LinearProgressIndicator(
                        progress = { progress },
                        modifier = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(50)),
                    )
                    Spacer(Modifier.height(6.dp))
                    Text(
                        stringResource(R.string.upscale_processing_hint),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        // ============================ 结果 ============================
        val outputBitmap = state.outputBitmap
        val outputNote = state.outputNote
        if (outputBitmap != null) {
            Card(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
                shape = RoundedCornerShape(18.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            ) {
                Column(Modifier.fillMaxWidth().padding(16.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        FernIcon(R.drawable.ic_tab_upscale, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                        Spacer(Modifier.width(6.dp))
                        Text(stringResource(R.string.upscale_result), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                        Spacer(Modifier.weight(1f))
                        Pill("×${state.outputStats?.scale ?: 4}", Color(0xFFE6DDF5), Color(0xFF3F2A69))
                    }
                    Spacer(Modifier.height(10.dp))
                    Image(
                        bitmap = outputBitmap.asImageBitmap(),
                        contentDescription = "超分结果预览",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 100.dp, max = 360.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background(MaterialTheme.colorScheme.surfaceVariant),
                    )
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = stringResource(R.string.upscale_output, state.outputWidth, state.outputHeight),
                        style = MaterialTheme.typography.bodySmall,
                        fontWeight = FontWeight.Medium,
                    )
                    state.outputNote?.takeIf { it.isNotBlank() }?.let { note ->
                        Spacer(Modifier.height(3.dp))
                        Text(
                            text = note,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Spacer(Modifier.height(12.dp))
                    Button(onClick = vm::saveOutput) { Text(stringResource(R.string.upscale_save)) }
                    state.savedMessage?.let { msg ->
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = msg,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.primary,
                        )
                    }
                }
            }
        } else if (!state.processing && outputNote != null) {
            Card(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
                shape = RoundedCornerShape(18.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            ) {
                Text(
                    text = outputNote,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(16.dp),
                )
            }
        }
    }
}