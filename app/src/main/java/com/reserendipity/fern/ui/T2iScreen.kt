package com.reserendipity.fern.ui

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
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
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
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
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.reserendipity.fern.R
import com.reserendipity.fern.core.engine.t2i.T2iConfig
import java.io.File
import java.util.Locale

@Composable
fun T2iScreen(
    vm: T2iViewModel,
    onBack: () -> Unit,
    onGoLibrary: () -> Unit,
) {
    val state by vm.state.collectAsState()
    val selectedModel = state.models.firstOrNull { it.id == state.selectedModelId } ?: state.models.firstOrNull()

    DisposableEffect(Unit) {
        vm.onScreenVisible()
        onDispose { vm.onScreenHidden() }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(bottom = 30.dp),
    ) {
        ScreenHeader(
            title = stringResource(R.string.t2i_title),
            subtitle = stringResource(R.string.t2i_subtitle, T2iConfig.ENGINE_NAME),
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

        // ============================ 文生图模型 ============================
        Card(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
            shape = RoundedCornerShape(18.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        ) {
            Column(Modifier.fillMaxWidth().padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    FernIcon(R.drawable.ic_tab_t2i, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.t2i_card_model), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    ModelStatusPill(state.modelStatus)
                }
                Spacer(Modifier.height(8.dp))
                if (selectedModel == null) {
                    Text(
                        text = stringResource(R.string.t2i_empty_model),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(10.dp))
                    Button(onClick = onGoLibrary) {
                        FernIcon(R.drawable.ic_download, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(stringResource(R.string.t2i_go_library))
                    }
                } else {
                    if (state.models.size > 1) {
                        ModelPillsRow(
                            models = state.models,
                            selectedId = state.selectedModelId,
                            enabled = !state.processing && state.modelStatus != T2iModelStatus.LOADING,
                            onSelect = vm::selectModel,
                            wrap = true,
                        )
                        Spacer(Modifier.height(8.dp))
                    }
                    InfoRow(stringResource(R.string.t2i_current_model), selectedModel.name)
                    InfoRow(
                        stringResource(R.string.t2i_model_file),
                        "${File(selectedModel.entryFile).name} · ${selectedModel.sizeBytes.readableSize()}",
                    )
                    InfoRow(stringResource(R.string.t2i_run_status), state.modelStatusText)
                    InfoRow(
                        stringResource(R.string.t2i_engine),
                        "${T2iConfig.ENGINE_NAME} · CPU（${T2iConfig.SAMPLE_METHOD} / ${T2iConfig.SCHEDULER}）",
                    )
                    if (state.modelStatus == T2iModelStatus.FAILED) {
                        Spacer(Modifier.height(8.dp))
                        OutlinedButton(
                            onClick = vm::retryLoad,
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                        ) {
                            FernIcon(R.drawable.ic_refresh, size = 16.dp)
                            Spacer(Modifier.width(6.dp))
                            Text(stringResource(R.string.t2i_retry))
                        }
                    }
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = stringResource(R.string.t2i_engine_note),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        // ============================ 提示词与参数 ============================
        Card(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
            shape = RoundedCornerShape(18.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        ) {
            Column(Modifier.fillMaxWidth().padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    FernIcon(R.drawable.ic_tab_t2i, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.t2i_card_params), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    Pill(stringResource(R.string.t2i_badge), Color(0xFFE6DDF5), Color(0xFF3F2A69))
                }
                Spacer(Modifier.height(10.dp))

                OutlinedTextField(
                    value = state.prompt,
                    onValueChange = vm::setPrompt,
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text(stringResource(R.string.t2i_prompt)) },
                    placeholder = { Text(stringResource(R.string.t2i_prompt_placeholder)) },
                    minLines = 3,
                    maxLines = 5,
                    enabled = !state.processing,
                )
                Spacer(Modifier.height(8.dp))
                OutlinedTextField(
                    value = state.negativePrompt,
                    onValueChange = vm::setNegativePrompt,
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text(stringResource(R.string.t2i_negative)) },
                    placeholder = { Text(stringResource(R.string.t2i_negative_placeholder)) },
                    minLines = 2,
                    maxLines = 3,
                    enabled = !state.processing,
                )

                Spacer(Modifier.height(12.dp))
                Text(
                    text = stringResource(R.string.t2i_size_hint),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(4.dp))
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    T2iConfig.SIZE_PRESETS.forEach { size ->
                        val selected = state.width == size.width && state.height == size.height
                        Pill(
                            text = (if (selected) "● " else "○ ") + size.label,
                            container = if (selected) {
                                MaterialTheme.colorScheme.primaryContainer
                            } else {
                                MaterialTheme.colorScheme.surfaceVariant
                            },
                            content = if (selected) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurfaceVariant
                            },
                            modifier = Modifier.clickable(enabled = !state.processing) {
                                vm.setSize(size.width, size.height)
                            },
                        )
                    }
                }

                Spacer(Modifier.height(12.dp))
                StepperRow(
                    label = stringResource(R.string.t2i_steps),
                    hint = stringResource(R.string.t2i_steps_hint),
                    valueText = stringResource(R.string.t2i_step_value, state.steps),
                    enabled = !state.processing,
                    canDec = state.steps > T2iConfig.STEPS_MIN,
                    canInc = state.steps < T2iConfig.STEPS_MAX,
                    onDec = { vm.setSteps(state.steps - 1) },
                    onInc = { vm.setSteps(state.steps + 1) },
                )
                Spacer(Modifier.height(10.dp))
                StepperRow(
                    label = stringResource(R.string.t2i_cfg),
                    hint = stringResource(R.string.t2i_cfg_hint),
                    valueText = String.format(Locale.US, "%.1f", state.cfg),
                    enabled = !state.processing,
                    canDec = state.cfg > T2iConfig.CFG_MIN + 0.001f,
                    canInc = state.cfg < T2iConfig.CFG_MAX - 0.001f,
                    onDec = { vm.setCfg(state.cfg - T2iConfig.CFG_STEP) },
                    onInc = { vm.setCfg(state.cfg + T2iConfig.CFG_STEP) },
                )
                Spacer(Modifier.height(10.dp))
                OutlinedTextField(
                    value = state.seedText,
                    onValueChange = vm::setSeedText,
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text(stringResource(R.string.t2i_seed)) },
                    supportingText = { Text(stringResource(R.string.t2i_seed_hint, T2iConfig.MAX_SEED)) },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                    enabled = !state.processing,
                )

                Spacer(Modifier.height(12.dp))
                val canStart = !state.processing &&
                    state.modelStatus == T2iModelStatus.READY &&
                    selectedModel != null &&
                    state.prompt.isNotBlank()
                Button(
                    onClick = vm::startGenerate,
                    enabled = canStart,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(
                        when {
                            state.processing -> stringResource(R.string.t2i_generating)
                            state.modelStatus == T2iModelStatus.LOADING -> stringResource(R.string.t2i_model_loading)
                            state.modelStatus == T2iModelStatus.FAILED -> stringResource(R.string.t2i_model_failed)
                            selectedModel == null -> stringResource(R.string.t2i_need_model)
                            !state.prompt.isNotBlank() -> stringResource(R.string.t2i_need_prompt)
                            else -> stringResource(R.string.t2i_start)
                        },
                    )
                }
                Spacer(Modifier.height(4.dp))
                Text(
                    text = stringResource(R.string.t2i_generate_note, T2iConfig.ENGINE_NAME),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        // ============================ 生成中 ============================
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
                                stringResource(R.string.t2i_processing, state.progressDone, state.progressTotal)
                            } else {
                                state.stageText ?: stringResource(R.string.t2i_preparing)
                            },
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.Medium,
                            modifier = Modifier.weight(1f),
                        )
                    }
                    Spacer(Modifier.height(8.dp))
                    val progress = if (state.progressTotal > 0) {
                        state.progressDone.toFloat() / state.progressTotal.toFloat()
                    } else {
                        0f
                    }
                    LinearProgressIndicator(
                        progress = { progress.coerceIn(0f, 1f) },
                        modifier = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(50)),
                    )
                    state.stageText?.takeIf { it.isNotBlank() }?.let { stage ->
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = stage,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = stringResource(R.string.t2i_leave_hint),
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
                        FernIcon(R.drawable.ic_tab_t2i, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                        Spacer(Modifier.width(6.dp))
                        Text(stringResource(R.string.t2i_result), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                        Spacer(Modifier.weight(1f))
                        Pill(stringResource(R.string.t2i_result_badge), Color(0xFFCDE9D6), Color(0xFF0F3D25))
                    }
                    Spacer(Modifier.height(10.dp))
                    Image(
                        bitmap = outputBitmap.asImageBitmap(),
                        contentDescription = "文生图结果预览",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 120.dp, max = 420.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background(MaterialTheme.colorScheme.surfaceVariant),
                    )
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = stringResource(R.string.t2i_output, state.outputWidth, state.outputHeight),
                        style = MaterialTheme.typography.bodySmall,
                        fontWeight = FontWeight.Medium,
                    )
                    outputNote?.takeIf { it.isNotBlank() }?.let { note ->
                        Spacer(Modifier.height(3.dp))
                        Text(
                            text = note,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Spacer(Modifier.height(12.dp))
                    Button(onClick = vm::saveOutput) { Text(stringResource(R.string.t2i_save)) }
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

@Composable
private fun ModelStatusPill(status: T2iModelStatus) {
    when (status) {
        T2iModelStatus.NO_MODEL -> Pill(stringResource(R.string.t2i_status_no_model), Color(0xFFE7E7E2), Color(0xFF44463F))
        T2iModelStatus.NOT_LOADED -> Pill(stringResource(R.string.t2i_status_not_loaded), Color(0xFFE7E7E2), Color(0xFF44463F))
        T2iModelStatus.LOADING -> Pill(stringResource(R.string.t2i_status_loading), Color(0xFFD3E8F0), Color(0xFF173E4D))
        T2iModelStatus.READY -> Pill(stringResource(R.string.t2i_status_ready), Color(0xFFCDE9D6), Color(0xFF0F3D25))
        T2iModelStatus.FAILED -> Pill(stringResource(R.string.t2i_status_failed), Color(0xFFFFE9C7), Color(0xFF6A4A00))
    }
}

@Composable
private fun StepperRow(
    label: String,
    hint: String,
    valueText: String,
    enabled: Boolean,
    canDec: Boolean,
    canInc: Boolean,
    onDec: () -> Unit,
    onInc: () -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f)) {
            Text(label, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
            Text(
                text = hint,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Spacer(Modifier.width(8.dp))
        OutlinedButton(
            onClick = onDec,
            enabled = enabled && canDec,
            contentPadding = PaddingValues(0.dp),
            modifier = Modifier.width(48.dp).height(40.dp),
        ) { Text("-") }
        Text(
            text = valueText,
            style = MaterialTheme.typography.bodyMedium,
            fontWeight = FontWeight.SemiBold,
            textAlign = TextAlign.Center,
            modifier = Modifier.width(68.dp),
        )
        OutlinedButton(
            onClick = onInc,
            enabled = enabled && canInc,
            contentPadding = PaddingValues(0.dp),
            modifier = Modifier.width(48.dp).height(40.dp),
        ) { Text("+") }
    }
}
