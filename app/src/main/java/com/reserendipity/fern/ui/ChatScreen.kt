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
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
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
import java.util.Locale

/**
 * 「对话」Tab：底部导航常驻入口。
 * 默认加载上次使用的 GGUF 对话模型；可在标题处切换已安装的对话模型。
 */
@Composable
fun ChatScreen(vm: ChatViewModel, chatModels: List<InstalledModel>, onGoLibrary: () -> Unit) {
    val state by vm.state.collectAsState()
    var input by rememberSaveable { mutableStateOf("") }
    var menuOpen by remember { mutableStateOf(false) }
    val listState = rememberLazyListState()

    LaunchedEffect(Unit) { vm.ensureDefaultModel() }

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
                modifier = Modifier.fillMaxWidth().padding(start = 16.dp, end = 6.dp, top = 8.dp, bottom = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    if (state.loadStatus == LoadStatus.NO_MODEL) {
                        Text(
                            text = "对话",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.SemiBold,
                        )
                    } else {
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
                    }
                    val sub = when (state.loadStatus) {
                        LoadStatus.READY -> {
                            val info = state.modelInfo
                            "GGUF · ${state.nThreads} 线程" + if (info != null) " · ctx ${info.nCtx} · 词表 ${info.nVocab}" else ""
                        }
                        LoadStatus.LOADING -> "正在加载模型…"
                        LoadStatus.FAILED -> "加载失败"
                        LoadStatus.IDLE -> "已卸载"
                        LoadStatus.NO_MODEL -> "未安装 GGUF 对话模型"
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

        // ---------------- 主体 ----------------
        Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
            when (state.loadStatus) {
                LoadStatus.NO_MODEL -> CenterPane(
                    title = "还没有可对话的模型",
                    detail = "在模型库下载 Qwen3-0.6B 等 GGUF 对话模型，或导入本地 GGUF 文件，加载后即可在这里离线对话。",
                    showSpinner = false,
                    primaryText = "去模型库下载",
                    onPrimary = onGoLibrary,
                )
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
        if (state.loadStatus != LoadStatus.NO_MODEL) {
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