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
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import com.reserendipity.fern.R
import com.reserendipity.fern.core.engine.t2i.LocalDreamConfig
import com.reserendipity.fern.core.engine.t2i.T2iScheduler
import java.util.Locale

@Composable
fun T2iScreen(vm: T2iViewModel, onBack: () -> Unit) {
    val state by vm.state.collectAsState()
    val context = LocalContext.current
    val activity = remember(context) { context.findComponentActivity() }
    var launcherMessage by remember { mutableStateOf<String?>(null) }

    DisposableEffect(Unit) {
        vm.onScreenVisible()
        onDispose { vm.onScreenHidden() }
    }

    // 从 Local Dream 或系统应用详情返回 Fern 时自动重测，不必手动点“重新检测”
    DisposableEffect(activity) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) vm.refreshConnection()
        }
        activity?.lifecycle?.addObserver(observer)
        onDispose { activity?.lifecycle?.removeObserver(observer) }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(bottom = 30.dp),
    ) {
        ScreenHeader(
            title = "AI 绘画",
            subtitle = "外接 Local Dream 本机 NPU 服务（${LocalDreamConfig.BASE_URL}）· Fern 不打包其代码与模型，图像数据不离开手机",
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

        // ============================ 本机服务 ============================
        Card(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
            shape = RoundedCornerShape(18.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        ) {
            Column(Modifier.fillMaxWidth().padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    FernIcon(R.drawable.ic_tab_t2i, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(6.dp))
                    Text("Local Dream 服务", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    ConnectionPill(state)
                }
                Spacer(Modifier.height(8.dp))
                InfoRow("服务地址", LocalDreamConfig.BASE_URL)
                InfoRow("连接状态", connectionDetailText(state))
                Spacer(Modifier.height(6.dp))
                Text(
                    text = "需另行安装并打开 Local Dream（CC BY-NC 4.0，非商用许可）；在 NPU Models 导入模型并进入该模型后，服务才会在 127.0.0.1:8081 启动。Fern 仅通过本机 HTTP（/health 探测 + /generate SSE）调用，不打包其代码、模型或原生库。",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(8.dp))
                Text(
                    text = LocalDreamConfig.BACKGROUND_FREEZE_HINT,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(10.dp))
                        .background(MaterialTheme.colorScheme.surfaceVariant)
                        .padding(10.dp),
                )
                Spacer(Modifier.height(8.dp))
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    OutlinedButton(
                        onClick = vm::refreshConnection,
                        enabled = !state.probeLoading && !state.processing,
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                    ) {
                        FernIcon(R.drawable.ic_refresh, size = 16.dp)
                        Spacer(Modifier.width(6.dp))
                        Text(if (state.probeLoading) "检测中…" else "重新检测")
                    }
                    OutlinedButton(
                        onClick = {
                            launcherMessage = null
                            if (!LocalDreamLauncher.open(context)) {
                                launcherMessage = "未安装 Local Dream（${LocalDreamLauncher.PACKAGE_NAME}），请先安装 3.0+ 版本"
                            }
                        },
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                    ) {
                        Text("打开 Local Dream")
                    }
                    OutlinedButton(
                        onClick = {
                            launcherMessage = null
                            if (!LocalDreamLauncher.isInstalled(context)) {
                                launcherMessage = "未安装 Local Dream（${LocalDreamLauncher.PACKAGE_NAME}），请先安装 3.0+ 版本"
                            } else if (!LocalDreamLauncher.openAppSettings(context)) {
                                launcherMessage = "无法打开系统应用详情页，请手动到系统设置中调整 Local Dream 的耗电管理"
                            }
                        },
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                    ) {
                        Text("后台权限设置")
                    }
                }
                launcherMessage?.let { msg ->
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = msg,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.error,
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
                    Pill("SD1.5 NPU", Color(0xFFE6DDF5), Color(0xFF3F2A69))
                }
                Spacer(Modifier.height(10.dp))

                OutlinedTextField(
                    value = state.prompt,
                    onValueChange = vm::setPrompt,
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text("提示词（必填）") },
                    placeholder = { Text("a photo of a red apple on a wooden table") },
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
                    placeholder = { Text("lowres, blurry, bad anatomy") },
                    minLines = 2,
                    maxLines = 3,
                    enabled = !state.processing,
                )

                Spacer(Modifier.height(12.dp))
                Text(
                    text = "调度器",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(4.dp))
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    T2iScheduler.entries.forEach { scheduler ->
                        val selected = scheduler == state.scheduler
                        Pill(
                            text = (if (selected) "● " else "○ ") + scheduler.label,
                            container = if (selected) MaterialTheme.colorScheme.primaryContainer
                            else MaterialTheme.colorScheme.surfaceVariant,
                            content = if (selected) MaterialTheme.colorScheme.onPrimaryContainer
                            else MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.clickable(enabled = !state.processing) {
                                vm.setScheduler(scheduler)
                            },
                        )
                    }
                }

                Spacer(Modifier.height(12.dp))
                Text(
                    text = LocalDreamConfig.SIZE_NOTE,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(4.dp))
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    LocalDreamConfig.SIZE_PRESETS.forEach { size ->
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
                    hint = "8 步快速草稿 · 20 步常规 · 30 步更细",
                    valueText = "${state.steps} 步",
                    enabled = !state.processing,
                    canDec = state.steps > LocalDreamConfig.STEPS_MIN,
                    canInc = state.steps < LocalDreamConfig.STEPS_MAX,
                    onDec = { vm.setSteps(state.steps - 1) },
                    onInc = { vm.setSteps(state.steps + 1) },
                )
                Spacer(Modifier.height(10.dp))
                StepperRow(
                    label = "CFG 引导系数",
                    hint = "默认 7.5；CFG 1.0 会跳过无条件分支（约快一倍）",
                    valueText = String.format(Locale.US, "%.1f", state.cfg),
                    enabled = !state.processing,
                    canDec = state.cfg > LocalDreamConfig.CFG_MIN + 0.001f,
                    canInc = state.cfg < LocalDreamConfig.CFG_MAX - 0.001f,
                    onDec = { vm.setCfg(state.cfg - LocalDreamConfig.CFG_STEP) },
                    onInc = { vm.setCfg(state.cfg + LocalDreamConfig.CFG_STEP) },
                )
                Spacer(Modifier.height(10.dp))
                OutlinedTextField(
                    value = state.seedText,
                    onValueChange = vm::setSeedText,
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text("随机种子（留空随机）") },
                    supportingText = { Text("0–${LocalDreamConfig.MAX_SEED} 的整数；固定种子便于复现") },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                    enabled = !state.processing,
                )

                Spacer(Modifier.height(12.dp))
                Button(
                    onClick = vm::startGenerate,
                    enabled = !state.processing && state.prompt.isNotBlank(),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(if (state.processing) "生成中…" else "开始生成")
                }
                Spacer(Modifier.height(4.dp))
                Text(
                    text = "由 Local Dream 在 NPU 上执行（QNN HTP）；512×512 / 20 步在 RMX5010 实测约 3.1 秒（需允许 Local Dream 后台运行）。进度总数可能比所选步数多 2（服务内部额外步）。",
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
                                "正在连接 Local Dream…"
                            },
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.Medium,
                            modifier = Modifier.weight(1f),
                        )
                        TextButton(onClick = vm::cancelGenerate) { Text("停止") }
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
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = "生成在本机 NPU 上执行；点击「停止」或离开页面会取消本次请求。",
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
                        Pill("NPU 服务", Color(0xFFCDE9D6), Color(0xFF0F3D25))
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
private fun ConnectionPill(state: T2iUiState) {
    when {
        state.probeLoading -> Pill("检测中…", Color(0xFFD3E8F0), Color(0xFF173E4D))
        state.connection == T2iConnection.AVAILABLE -> Pill("已连接", Color(0xFFCDE9D6), Color(0xFF0F3D25))
        state.connection == T2iConnection.UNAVAILABLE -> Pill("未连接", Color(0xFFFFE9C7), Color(0xFF6A4A00))
        else -> Pill("未检测", Color(0xFFE7E7E2), Color(0xFF44463F))
    }
}

private fun connectionDetailText(state: T2iUiState): String = when {
    state.probeLoading -> "正在检测 127.0.0.1:8081/health…"
    !state.connectionDetail.isNullOrBlank() -> state.connectionDetail
    state.connection == T2iConnection.AVAILABLE -> "127.0.0.1:8081 健康检查通过"
    state.connection == T2iConnection.UNAVAILABLE -> "未检测到本机服务：请先打开 Local Dream 并进入已导入的模型；后台服务被冻结时请允许完全后台行为"
    else -> "尚未检测；点击下方「重新检测」"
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