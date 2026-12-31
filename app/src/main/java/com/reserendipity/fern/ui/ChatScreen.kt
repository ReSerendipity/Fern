package com.reserendipity.fern.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.reserendipity.fern.R
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.engine.llama.GgufBackend
import com.reserendipity.fern.core.model.ModelFormat
import java.util.Locale

/**
 * 对话页（二级页面，从首页快捷卡片或模型库进入，顶部返回箭头回到之前的 Tab）。
 * 可在标题处切换其他已安装的对话模型（GGUF / LiteRT-LM / MNN）。
 */
@Composable
fun ChatScreen(
    vm: ChatViewModel,
    modelId: String,
    chatModels: List<InstalledModel>,
    onBack: () -> Unit,
) {
    val state by vm.state.collectAsState()
    // 不在屏幕级读取流式文本，只有承载它的气泡会随 token 重组
    val streamingState = vm.streamingText.collectAsState()
    var input by rememberSaveable { mutableStateOf("") }
    var menuOpen by remember { mutableStateOf(false) }
    val listState = rememberLazyListState()

    LaunchedEffect(modelId) { vm.openModel(modelId) }

    val messages = state.messages
    LaunchedEffect(messages.size) {
        if (messages.isNotEmpty()) listState.animateScrollToItem(0)
    }
    // 直接收集流式文本长度：只做滚动锚定，不触发 ChatScreen 重组
    LaunchedEffect(listState) {
        vm.streamingText.collect {
            if (it.isNotEmpty() && vm.state.value.messages.isNotEmpty() && listState.firstVisibleItemIndex == 0) {
                listState.scrollToItem(0)
            }
        }
    }

    Column(modifier = Modifier.fillMaxSize().imePadding()) {
        // ---------------- 顶栏 ----------------
        Surface(color = MaterialTheme.colorScheme.surface, shadowElevation = 2.dp) {
            Row(
                modifier = Modifier.fillMaxWidth().padding(start = 4.dp, end = 6.dp, top = 6.dp, bottom = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                IconButton(onClick = onBack) {
                    FernIcon(
                        R.drawable.ic_arrow_back,
                        size = 24.dp,
                        tint = MaterialTheme.colorScheme.onSurface,
                        contentDescription = stringResource(R.string.common_back),
                    )
                }
                Column(modifier = Modifier.weight(1f)) {
                    Box {
                        Row(
                            modifier = Modifier
                                .clip(RoundedCornerShape(8.dp))
                                .clickable(enabled = chatModels.size > 1 && !state.isGenerating) { menuOpen = true },
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = state.modelName.ifBlank { stringResource(R.string.chat_title) },
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f, fill = false),
                            )
                            if (chatModels.size > 1) {
                                Spacer(Modifier.width(2.dp))
                                FernIcon(
                                    R.drawable.ic_arrow_drop_down,
                                    size = 22.dp,
                                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                        }
                        DropdownMenu(expanded = menuOpen, onDismissRequest = { menuOpen = false }) {
                            chatModels.forEach { m ->
                                val current = m.id == state.modelId
                                DropdownMenuItem(
                                    text = { Text(if (current) stringResource(R.string.chat_current_model, m.name) else m.name) },
                                    onClick = {
                                        menuOpen = false
                                        if (!current) vm.openModel(m.id)
                                    },
                                )
                            }
                        }
                    }
                    val sub = when (state.loadStatus) {
                        LoadStatus.READY -> {
                            val info = state.modelInfo
                            val fmtLabel = when (state.formatId) {
                                ModelFormat.LITERT_LM.id -> "LiteRT-LM"
                                ModelFormat.MNN.id -> "MNN"
                                else -> "GGUF"
                            }
                            val extra = when {
                                info == null -> ""
                                info.nVocab > 0 -> " · ctx ${info.nCtx} · 词表 ${info.nVocab}"
                                info.nCtx > 0 -> " · max tokens ${info.nCtx}"
                                else -> ""
                            }
                            val backend = when (state.formatId) {
                                ModelFormat.LITERT_LM.id, ModelFormat.GGUF.id -> info?.backendDisplay?.takeIf { it.isNotBlank() }?.let { " · $it" }.orEmpty()
                                else -> ""
                            }
                            "$fmtLabel$backend · ${state.nThreads} 线程$extra"
                        }
                        LoadStatus.LOADING -> stringResource(R.string.chat_loading_model)
                        LoadStatus.FAILED -> stringResource(R.string.chat_status_failed)
                        LoadStatus.IDLE -> stringResource(R.string.chat_status_idle)
                    }
                    Text(
                        text = sub,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                if (state.loadStatus == LoadStatus.READY) {
                    TextButton(onClick = { vm.clearChat() }, enabled = !state.isGenerating) { Text(stringResource(R.string.chat_clear)) }
                    TextButton(onClick = { vm.unloadModel() }, enabled = !state.isGenerating) { Text(stringResource(R.string.chat_unload)) }
                }
            }
        }

        // ---------------- 加速后端选择 ----------------
        if (state.formatId == ModelFormat.GGUF.id || state.formatId == ModelFormat.LITERT_LM.id) {
            Surface(color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f)) {
                if (state.formatId == ModelFormat.GGUF.id) {
                    Column {
                        var backendMenu by remember { mutableStateOf(false) }
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(start = 14.dp, end = 10.dp, top = 2.dp, bottom = 2.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = if (vm.supportsSnapdragonRuntime) {
                                    stringResource(R.string.chat_backend_gguf)
                                } else {
                                    stringResource(R.string.chat_backend_gguf_non_qualcomm)
                                },
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.weight(1f),
                            )
                            Box {
                                TextButton(
                                    onClick = { backendMenu = true },
                                    enabled = !state.isGenerating,
                                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
                                ) {
                                    val suffix = if (state.loadStatus == LoadStatus.READY) {
                                        state.modelInfo?.backendDisplay?.let { "（当前 $it）" }.orEmpty()
                                    } else {
                                        ""
                                    }
                                    Text("${state.ggufBackend.label}$suffix", style = MaterialTheme.typography.labelMedium)
                                    FernIcon(
                                        R.drawable.ic_arrow_drop_down,
                                        size = 18.dp,
                                        tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                }
                                DropdownMenu(expanded = backendMenu, onDismissRequest = { backendMenu = false }) {
                                    GgufBackend.entries.forEach { b ->
                                        val unavailable = !vm.supportsSnapdragonRuntime && b != GgufBackend.AUTO && b != GgufBackend.CPU
                                        val suffix = when {
                                            b == state.ggufBackend && unavailable -> "（已选，当前设备不可用）"
                                            b == state.ggufBackend -> "（已选）"
                                            unavailable -> "（当前设备不可用，将回退 CPU）"
                                            else -> ""
                                        }
                                        DropdownMenuItem(
                                            text = { Text("${b.label}$suffix") },
                                            onClick = {
                                                backendMenu = false
                                                vm.setGgufBackend(b)
                                            },
                                        )
                                    }
                                }
                            }
                        }
                        if (state.thinkingToggleAvailable) {
                            Row(
                                modifier = Modifier.fillMaxWidth().padding(start = 14.dp, end = 12.dp, top = 0.dp, bottom = 2.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(
                                        text = stringResource(R.string.chat_thinking_off),
                                        style = MaterialTheme.typography.labelMedium,
                                        color = MaterialTheme.colorScheme.onSurface,
                                    )
                                    Text(
                                        text = if (state.ggufDisableThinking) {
                                            stringResource(R.string.chat_thinking_on_desc)
                                        } else {
                                            stringResource(R.string.chat_thinking_off_desc)
                                        },
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                }
                                Switch(
                                    checked = state.ggufDisableThinking,
                                    onCheckedChange = { vm.setGgufDisableThinking(it) },
                                    enabled = !state.isGenerating,
                                )
                            }
                        }
                    }
                } else {
                    Row(
                        modifier = Modifier.fillMaxWidth().padding(start = 14.dp, end = 12.dp, top = 2.dp, bottom = 2.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = stringResource(R.string.chat_gpu_opencl),
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurface,
                            )
                            Text(
                                text = stringResource(R.string.chat_gpu_desc) +
                                    if (vm.supportsOpenCl) "" else stringResource(R.string.chat_gpu_no_opencl),
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        Switch(
                            checked = state.litertLmGpu,
                            onCheckedChange = { vm.setLitertLmGpu(it) },
                            enabled = !state.isGenerating,
                        )
                    }
                }
            }
        }

        // ---------------- 主体 ----------------
        Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
            when (state.loadStatus) {
                LoadStatus.LOADING, LoadStatus.IDLE -> CenterPane(
                    title = if (state.loadStatus == LoadStatus.LOADING) {
                        stringResource(R.string.chat_loading_model)
                    } else {
                        stringResource(R.string.chat_unloaded)
                    },
                    detail = if (state.loadStatus == LoadStatus.LOADING) {
                        stringResource(R.string.chat_load_detail, state.modelPath.substringAfterLast('/'))
                    } else {
                        stringResource(R.string.chat_weight_released)
                    },
                    showSpinner = state.loadStatus == LoadStatus.LOADING,
                    primaryText = if (state.loadStatus == LoadStatus.IDLE) stringResource(R.string.chat_reload) else null,
                    onPrimary = { vm.retryLoad() },
                )
                LoadStatus.FAILED -> CenterPane(
                    title = stringResource(R.string.chat_load_failed),
                    detail = state.loadError ?: stringResource(R.string.chat_unknown_error),
                    showSpinner = false,
                    isError = true,
                    primaryText = stringResource(R.string.chat_retry),
                    onPrimary = { vm.retryLoad() },
                )
                LoadStatus.READY -> {
                    val reversed = remember(messages) { messages.asReversed() }
                    LazyColumn(
                        state = listState,
                        reverseLayout = true,
                        modifier = Modifier.fillMaxSize(),
                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 12.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        items(reversed, key = { it.id }) { msg ->
                            MessageBubble(
                                msg = msg,
                                streamingContent = if (msg.id == state.streamingMessageId) streamingState.value else null,
                            )
                        }
                    }
                }
            }
        }

        // ---------------- 输入栏 ----------------
        Surface(color = MaterialTheme.colorScheme.surface, shadowElevation = 8.dp) {
            Row(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 8.dp),
                verticalAlignment = Alignment.Bottom,
            ) {
                OutlinedTextField(
                    value = input,
                    onValueChange = { input = it },
                    modifier = Modifier.weight(1f),
                    placeholder = { Text(if (state.loadStatus == LoadStatus.READY) stringResource(R.string.chat_input_ready) else stringResource(R.string.chat_input_not_ready)) },
                    maxLines = 4,
                    shape = RoundedCornerShape(22.dp),
                    enabled = state.loadStatus == LoadStatus.READY && !state.isGenerating,
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                    keyboardActions = KeyboardActions(onSend = {
                        if (input.isNotBlank() && !state.isGenerating) {
                            vm.send(input)
                            input = ""
                        }
                    }),
                )
                Spacer(Modifier.width(8.dp))
                if (state.isGenerating) {
                    Button(
                        onClick = { vm.stopGenerating() },
                        modifier = Modifier.height(52.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error),
                        contentPadding = PaddingValues(horizontal = 14.dp),
                    ) {
                        FernIcon(R.drawable.ic_stop, size = 16.dp, tint = MaterialTheme.colorScheme.onError)
                        Spacer(Modifier.width(6.dp))
                        Text(stringResource(R.string.chat_stop))
                    }
                } else {
                    Button(
                        onClick = {
                            if (input.isNotBlank() && state.loadStatus == LoadStatus.READY) {
                                vm.send(input)
                                input = ""
                            }
                        },
                        modifier = Modifier.height(52.dp),
                        enabled = state.loadStatus == LoadStatus.READY && input.isNotBlank(),
                        contentPadding = PaddingValues(horizontal = 16.dp),
                    ) {
                        FernIcon(R.drawable.ic_send, size = 18.dp)
                        Spacer(Modifier.width(6.dp))
                        Text(stringResource(R.string.chat_send))
                    }
                }
            }
        }
    }
}

@Composable
private fun CenterPane(
    title: String,
    detail: String,
    showSpinner: Boolean,
    isError: Boolean = false,
    primaryText: String? = null,
    onPrimary: () -> Unit = {},
) {
    Column(
        modifier = Modifier.fillMaxSize().padding(horizontal = 28.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        if (showSpinner) {
            CircularProgressIndicator(modifier = Modifier.size(40.dp), strokeWidth = 3.dp)
            Spacer(Modifier.height(16.dp))
        } else {
            FernIcon(
                res = if (isError) R.drawable.ic_warning else R.drawable.ic_leaf,
                size = 44.dp,
                tint = if (isError) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary,
            )
            Spacer(Modifier.height(10.dp))
        }
        Text(
            text = title,
            style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.SemiBold,
            textAlign = TextAlign.Center,
        )
        Spacer(Modifier.height(8.dp))
        Text(
            text = detail,
            style = MaterialTheme.typography.bodySmall,
            color = if (isError) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
        )
        if (primaryText != null) {
            Spacer(Modifier.height(18.dp))
            Button(onClick = onPrimary) { Text(primaryText) }
        }
    }
}

@Composable
private fun MessageBubble(msg: ChatMessage, streamingContent: String? = null) {
    val isUser = msg.role == "user"
    val displayContent = streamingContent ?: msg.content
    val isStreaming = msg.isStreaming || streamingContent != null
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = if (isUser) Arrangement.End else Arrangement.Start,
    ) {
        Column(
            modifier = Modifier.fillMaxWidth(if (isUser) 0.86f else 0.95f),
            horizontalAlignment = if (isUser) Alignment.End else Alignment.Start,
        ) {
            Surface(
                shape = RoundedCornerShape(
                    topStart = 16.dp,
                    topEnd = 16.dp,
                    bottomStart = if (isUser) 16.dp else 4.dp,
                    bottomEnd = if (isUser) 4.dp else 16.dp,
                ),
                color = if (isUser) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surface,
                border = if (isUser) null else BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.8f)),
                shadowElevation = if (isUser) 0.dp else 1.dp,
            ) {
                Column(modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
                    if (isUser) {
                        Text(text = displayContent, color = Color.White, style = MaterialTheme.typography.bodyMedium)
                    } else {
                        val (reasoning, answer) = remember(displayContent) { splitThink(displayContent) }
                        if (isStreaming && answer.isBlank()) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                CircularProgressIndicator(modifier = Modifier.size(14.dp), strokeWidth = 2.dp)
                                Spacer(Modifier.width(8.dp))
                                Text(
                                    text = if (reasoning.isBlank()) stringResource(R.string.chat_thinking) else stringResource(R.string.chat_thinking_now),
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            val tail = reasoning.trim().takeLast(220)
                            if (tail.isNotEmpty()) {
                                Spacer(Modifier.height(4.dp))
                                Text(
                                    text = "…" + tail,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 4,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        } else {
                            val body = answer.trim()
                            val shown = if (isStreaming) body + " ▌" else body
                            Text(
                                text = shown,
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurface,
                                lineHeight = 22.sp,
                            )
                        }
                    }
                }
            }
            msg.stats?.let { s ->
                Spacer(Modifier.height(4.dp))
                val text = buildString {
                    append("生成 ${s.genTokens} tokens · ")
                    append(String.format(Locale.US, "%.1f tok/s", s.tokensPerSec))
                    append(String.format(Locale.US, " · 预填充 %.2fs", s.promptMs / 1000.0))
                    append(" · 输入 ${s.promptTokens} tokens")
                    if (s.cancelled) append(" · 已停止")
                }
                Text(
                    text = text,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(horizontal = 4.dp),
                )
            }
            msg.error?.let { e ->
                Spacer(Modifier.height(4.dp))
                InlineError(
                    text = e,
                    style = MaterialTheme.typography.labelSmall,
                    modifier = Modifier.padding(horizontal = 4.dp),
                )
            }
        }
    }
}
