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
import androidx.compose.material3.OutlinedButton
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
    var input by rememberSaveable { mutableStateOf("") }
    var menuOpen by remember { mutableStateOf(false) }
    val listState = rememberLazyListState()

    LaunchedEffect(modelId) { vm.openModel(modelId) }

    val messages = state.messages
    LaunchedEffect(messages.size) {
        if (messages.isNotEmpty()) listState.animateScrollToItem(0)
    }
    val lastLen = messages.lastOrNull()?.content?.length ?: 0
    LaunchedEffect(lastLen) {
        if (messages.isNotEmpty() && listState.firstVisibleItemIndex == 0) {
            listState.scrollToItem(0)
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
                    FernIcon(R.drawable.ic_arrow_back, size = 24.dp, tint = MaterialTheme.colorScheme.onSurface)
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
                                text = state.modelName.ifBlank { "对话" },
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
                                    text = { Text(if (current) "${m.name}（当前）" else m.name) },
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
                        LoadStatus.LOADING -> "正在加载模型…"
                        LoadStatus.FAILED -> "加载失败"
                        LoadStatus.IDLE -> "已卸载"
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
                    TextButton(onClick = { vm.clearChat() }, enabled = !state.isGenerating) { Text("清空") }
                    TextButton(onClick = { vm.unloadModel() }, enabled = !state.isGenerating) { Text("卸载") }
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
                                text = if (vm.supportsSnapdragonRuntime) "GGUF 后端" else "GGUF 后端（非 Qualcomm：仅 CPU）",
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
                                    } else ""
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
                                        text = "关闭思考（更快）",
                                        style = MaterialTheme.typography.labelMedium,
                                        color = MaterialTheme.colorScheme.onSurface,
                                    )
                                    Text(
                                        text = if (state.ggufDisableThinking) {
                                            "当前直接输出答案；关闭后模型会先输出思考过程"
                                        } else {
                                            "当前开启深度思考；开启后直接输出答案"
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
                                text = "GPU 加速（OpenCL）",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurface,
                            )
                            Text(
                                text = "关闭为 CPU；GPU 加载失败会自动回退 CPU" +
                                    if (vm.supportsOpenCl) "" else "（未检测到 OpenCL）",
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
                    title = if (state.loadStatus == LoadStatus.LOADING) "正在加载模型…" else "模型已卸载",
                    detail = if (state.loadStatus == LoadStatus.LOADING) {
                        "文件：${state.modelPath.substringAfterLast('/')}\n首次加载需要数秒，请保持应用在前台。"
                    } else {
                        "模型权重与 KV 缓存已从内存释放。"
                    },
                    showSpinner = state.loadStatus == LoadStatus.LOADING,
                    primaryText = if (state.loadStatus == LoadStatus.IDLE) "重新加载" else null,
                    onPrimary = { vm.retryLoad() },
                )
                LoadStatus.FAILED -> CenterPane(
                    title = "模型加载失败",
                    detail = state.loadError ?: "未知错误",
                    showSpinner = false,
                    isError = true,
                    primaryText = "重试",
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
                        items(reversed, key = { it.id }) { msg -> MessageBubble(msg) }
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
                    placeholder = { Text(if (state.loadStatus == LoadStatus.READY) "给 Fern 发消息…" else "模型就绪后可输入") },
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
                        Text("停止")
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
                        Text("发送")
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
private fun MessageBubble(msg: ChatMessage) {
    val isUser = msg.role == "user"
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
                        Text(text = msg.content, color = Color.White, style = MaterialTheme.typography.bodyMedium)
                    } else {
                        val (reasoning, answer) = remember(msg.content) { splitThink(msg.content) }
                        if (msg.isStreaming && answer.isBlank()) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                CircularProgressIndicator(modifier = Modifier.size(14.dp), strokeWidth = 2.dp)
                                Spacer(Modifier.width(8.dp))
                                Text(
                                    text = if (reasoning.isBlank()) "正在思考…" else "思考中…",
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
                            val shown = if (msg.isStreaming) body + " ▌" else body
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