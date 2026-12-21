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
            title = "AI 绘画",
            subtitle = "内置 ${T2iConfig.ENGINE_NAME}（CPU）· 模型在 Fern 模型库内下载 · 全部离线生成，不需要安装任何其他 App",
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
                    Text("文生图模型", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    ModelStatusPill(state.modelStatus)
                }
                Spacer(Modifier.height(8.dp))
                if (selectedModel == null) {
                    Text(
                        text = "尚未安装文生图模型。Fern 已内置开源文生图引擎（stable-diffusion.cpp，MIT 许可），不需要再安装 Local Dream 等外部 App；只需在「模型库」下载 DreamShaper 8 LCM（SD1.5 · Q4_0 · 约 1.55 GB），下载完成后回到本页即可离线出图。",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(10.dp))
                    Button(onClick = onGoLibrary) {
                        FernIcon(R.drawable.ic_download, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text("去模型库下载文生图模型")
                    }
                } else {
                    if (state.models.size > 1) {
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            state.models.forEach { m ->
                                val sel = m.id == state.selectedModelId
                                Pill(
                                    text = (if (sel) "● " else "○ ") + m.name,
                                    container = if (sel) MaterialTheme.colorScheme.primaryContainer
                                    else MaterialTheme.colorScheme.surfaceVariant,
                                    content = if (sel) MaterialTheme.colorScheme.onPrimaryContainer
                                    else MaterialTheme.colorScheme.onSurfaceVariant,
                                    modifier = Modifier.clickable(
                                        enabled = !state.processing && state.modelStatus != T2iModelStatus.LOADING,
                                    ) { vm.selectModel(m.id) },
                                )
                            }
                        }
                        Spacer(Modifier.height(8.dp))
                    }
                    InfoRow("当前模型", selectedModel.name)
                    InfoRow(
                        "模型文件",
                        "${File(selectedModel.entryFile).name} · ${selectedModel.sizeBytes.readableSize()}",
                    )
                    InfoRow("运行状态", state.modelStatusText)
                    InfoRow(
                        "推理引擎",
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
                            Text("重试加载")
                        }
                    }
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = "引擎与模型文件都随本安装包 / 模型库就位：无需外接程序，不访问网络；CPU 路径采用 armv8-a 基线指令集，任意 arm64-v8a 设备均可运行。",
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
                    Text("提示词与参数", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    Pill("SD1.5 · LCM · CPU", Color(0xFFE6DDF5), Color(0xFF3F2A69))
                }
                Spacer(Modifier.height(10.dp))

                OutlinedTextField(
                    value = state.prompt,
                    onValueChange = vm::setPrompt,
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text("提示词（必填，建议英文）") },
                    placeholder = { Text("a photo of a red apple on a wooden table, soft light") },
                    minLines = 3,
                    maxLines = 5,
                    enabled = !state.processing,
                )
                Spacer(Modifier.height(8.dp))
                OutlinedTextField(
                    value = state.negativePrompt,
                    onValueChange = vm::setNegativePrompt,
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text("负面提示词（可选）") },
                    placeholder = { Text("lowres, blurry, bad anatomy, watermark") },
                    minLines = 2,
                    maxLines = 3,
                    enabled = !state.processing,
                )

                Spacer(Modifier.height(12.dp))
                Text(
                    text = "输出尺寸（SD1.5 原生 512×512 质量最稳；更大尺寸耗时按面积成倍增加，且可能出现构图重复）",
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
                            container = if (selected) MaterialTheme.colorScheme.primaryContainer
                            else MaterialTheme.colorScheme.surfaceVariant,
                            content = if (selected) MaterialTheme.colorScheme.onPrimaryContainer
                            else MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.clickable(enabled = !state.processing) {
                                vm.setSize(size.width, size.height)
                            },
                        )
                    }
                }

                Spacer(Modifier.height(12.dp))
                StepperRow(
                    label = "采样步数",
                    hint = "LCM 蒸馏模型 4 步即可出图，8 步更细但约慢一倍",
                    valueText = "${state.steps} 步",
                    enabled = !state.processing,
                    canDec = state.steps > T2iConfig.STEPS_MIN,
                    canInc = state.steps < T2iConfig.STEPS_MAX,
                    onDec = { vm.setSteps(state.steps - 1) },
                    onInc = { vm.setSteps(state.steps + 1) },
                )
                Spacer(Modifier.height(10.dp))
                StepperRow(
                    label = "CFG 引导系数",
                    hint = "LCM 推荐 1.0–2.0，默认 1.5；过高可能过曝、生硬",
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
                    label = { Text("随机种子（留空随机）") },
                    supportingText = { Text("0–${T2iConfig.MAX_SEED} 的整数；固定种子便于复现同一张图") },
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
                            state.processing -> "生成中…"
                            state.modelStatus == T2iModelStatus.LOADING -> "模型加载中…"
                            state.modelStatus == T2iModelStatus.FAILED -> "模型加载失败，请先重试加载"
                            selectedModel == null -> "请先下载文生图模型"
                            !state.prompt.isNotBlank() -> "请输入提示词"
                            else -> "开始生成"
                        },
                    )
                }
                Spacer(Modifier.height(4.dp))
                Text(
                    text = "全部在本机 CPU 上离线完成（${T2iConfig.ENGINE_NAME}，不联网、不调用外部 App）。CPU 采样较慢：512×512 / 4 步实测约 1 分 46 秒（RMX5010，8 线程 CPU），更大尺寸按面积成倍增加；采样期间无法手动中断。",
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
                                "正在生成… ${state.progressDone}/${state.progressTotal} 步"
                            } else {
                                state.stageText ?: "正在准备…"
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
                        text = "CPU 采样期间无法中断；离开页面不会终止本次生成，完成后会自动释放模型占用的内存。",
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
                        Text("生成结果", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                        Spacer(Modifier.weight(1f))
                        Pill("内置 CPU 引擎", Color(0xFFCDE9D6), Color(0xFF0F3D25))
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
                        text = "输出：${state.outputWidth}×${state.outputHeight} PNG（不透明）",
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
                    Button(onClick = vm::saveOutput) { Text("保存到相册") }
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
        T2iModelStatus.NO_MODEL -> Pill("未安装", Color(0xFFE7E7E2), Color(0xFF44463F))
        T2iModelStatus.NOT_LOADED -> Pill("未加载", Color(0xFFE7E7E2), Color(0xFF44463F))
        T2iModelStatus.LOADING -> Pill("加载中…", Color(0xFFD3E8F0), Color(0xFF173E4D))
        T2iModelStatus.READY -> Pill("已就绪", Color(0xFFCDE9D6), Color(0xFF0F3D25))
        T2iModelStatus.FAILED -> Pill("加载失败", Color(0xFFFFE9C7), Color(0xFF6A4A00))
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