package com.reserendipity.fern.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.reserendipity.fern.R
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.model.CatalogModel
import com.reserendipity.fern.core.model.DownloadSource
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelTask
import java.util.Locale

@Composable
fun LibraryScreen(
    vm: LibraryViewModel,
    onOpenChat: (String) -> Unit,
    onOpenUpscale: () -> Unit,
    onOpenClassify: (String?) -> Unit,
    onOpenDetect: (String?) -> Unit,
    onOpenSegment: (String?) -> Unit,
    onOpenT2i: () -> Unit,
) {
    val installed by vm.installed.collectAsState()
    val downloads by vm.downloads.collectAsState()
    val importing by vm.importing.collectAsState()
    val lastImport by vm.lastImport.collectAsState()
    val snackbar = remember { SnackbarHostState() }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
        if (uris.isNotEmpty()) vm.importModels(uris)
    }

    LaunchedEffect(Unit) {
        vm.refresh()
    }
    LaunchedEffect(Unit) {
        vm.events.collect { msg -> snackbar.showSnackbar(msg) }
    }

    Box(Modifier.fillMaxSize()) {
        LazyColumn(
            modifier = Modifier.fillMaxSize(),
            contentPadding = PaddingValues(bottom = 24.dp),
        ) {
            item {
                ScreenHeader(
                    title = stringResource(R.string.library_title),
                    subtitle = stringResource(R.string.library_subtitle, ModelFormat.all.size),
                )
            }
            item {
                ImportCard(
                    importing = importing,
                    onPick = { picker.launch(arrayOf("*/*")) },
                )
            }
            lastImport?.let { outcome ->
                item(key = "import-result") {
                    ImportResultCard(
                        outcome = outcome,
                        onOpenChat = onOpenChat,
                        onOpenUpscale = onOpenUpscale,
                        onOpenClassify = onOpenClassify,
                        onOpenDetect = onOpenDetect,
                        onOpenSegment = onOpenSegment,
                        onDismiss = { vm.clearImportResult() },
                    )
                }
            }

            item { SectionTitle(stringResource(R.string.library_section_installed, installed.size)) }
            if (installed.isEmpty()) {
                item { EmptyInstalledCard() }
            } else {
                items(installed, key = { "inst-" + it.id }) { m ->
                    InstalledCard(
                        model = m,
                        onOpenChat = onOpenChat,
                        onOpenUpscale = onOpenUpscale,
                        onOpenClassify = onOpenClassify,
                        onOpenDetect = onOpenDetect,
                        onOpenSegment = onOpenSegment,
                        onOpenT2i = onOpenT2i,
                        onDelete = { vm.deleteModel(m) },
                    )
                }
            }

            item {
                Spacer(Modifier.height(8.dp))
                SectionTitle(stringResource(R.string.library_section_catalog, vm.catalog.size))
            }
            items(vm.catalog, key = { "cat-" + it.id }) { model ->
                CatalogCard(
                    model = model,
                    installedId = installed.firstOrNull { it.id == model.id }?.id,
                    dl = downloads[model.id],
                    onDownload = { src -> vm.startDownload(model, src) },
                    onPause = { vm.pauseDownload(model.id) },
                    onOpenChat = onOpenChat,
                    onOpenUpscale = onOpenUpscale,
                    onOpenClassify = onOpenClassify,
                    onOpenDetect = onOpenDetect,
                    onOpenSegment = onOpenSegment,
                    onOpenT2i = onOpenT2i,
                )
            }
        }
        SnackbarHost(hostState = snackbar, modifier = Modifier.align(Alignment.BottomCenter))
    }
}

@Composable
private fun ImportCard(importing: Boolean, onPick: () -> Unit) {
    Card(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 4.dp),
        shape = RoundedCornerShape(18.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
    ) {
        Column(Modifier.fillMaxWidth().padding(16.dp)) {
            Text(stringResource(R.string.library_import_title), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.height(4.dp))
            Text(
                text = stringResource(R.string.library_import_desc),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(12.dp))
            Button(onClick = onPick, enabled = !importing) {
                if (importing) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(16.dp),
                        strokeWidth = 2.dp,
                        color = MaterialTheme.colorScheme.onPrimary,
                    )
                    Spacer(Modifier.width(8.dp))
                    Text(stringResource(R.string.library_importing))
                } else {
                    FernIcon(R.drawable.ic_folder, size = 18.dp)
                    Spacer(Modifier.width(8.dp))
                    Text(stringResource(R.string.library_import_pick))
                }
            }
        }
    }
}

@Composable
private fun ImportResultCard(
    outcome: ImportOutcome,
    onOpenChat: (String) -> Unit,
    onOpenUpscale: () -> Unit,
    onOpenClassify: (String?) -> Unit,
    onOpenDetect: (String?) -> Unit,
    onOpenSegment: (String?) -> Unit,
    onDismiss: () -> Unit,
) {
    val probe = outcome.probe
    val borderColor = when {
        outcome.error != null -> MaterialTheme.colorScheme.error
        probe == null -> MaterialTheme.colorScheme.outline
        probe.format.runnableInApp -> MaterialTheme.colorScheme.primary
        probe.format == ModelFormat.UNKNOWN -> MaterialTheme.colorScheme.error
        else -> Color(0xFF3F5F8A)
    }
    Card(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 6.dp),
        shape = RoundedCornerShape(18.dp),
        border = BorderStroke(1.5.dp, borderColor.copy(alpha = 0.55f)),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
    ) {
        Column(Modifier.fillMaxWidth().padding(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(stringResource(R.string.library_import_result), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                Spacer(Modifier.width(8.dp))
                if (probe != null) FormatBadge(probe.format)
                Spacer(Modifier.weight(1f))
                if (probe != null) {
                    Text(
                        text = outcome.displayName,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(start = 8.dp),
                    )
                }
            }
            Spacer(Modifier.height(8.dp))

            if (outcome.error != null || probe == null) {
                Text(
                    text = outcome.error ?: stringResource(R.string.library_unknown_error),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.error,
                )
                Spacer(Modifier.height(8.dp))
                OutlinedButton(onClick = onDismiss) { Text(stringResource(R.string.library_close)) }
                return@Column
            }

            Text(
                text = probe.summary,
                style = MaterialTheme.typography.bodyLarge,
                fontWeight = FontWeight.SemiBold,
            )
            Spacer(Modifier.height(4.dp))
            Text(
                text = "${outcome.displayName} · ${probe.sizeBytes.readableSize()}",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(8.dp))

            Surface(
                shape = RoundedCornerShape(10.dp),
                color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.6f),
            ) {
                Column(Modifier.fillMaxWidth().padding(10.dp)) {
                    InfoRow(stringResource(R.string.library_confidence), probe.confidence)
                    InfoRow(stringResource(R.string.library_detector), probe.detector)
                    InfoRow(stringResource(R.string.library_engine), probe.format.engineName)
                    probe.metadata.forEach { (k, v) -> InfoRow(k, v) }
                }
            }

            if (probe.warnings.isNotEmpty()) {
                Spacer(Modifier.height(8.dp))
                probe.warnings.forEach { w ->
                    Spacer(Modifier.height(3.dp))
                    InlineError(text = w, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }

            Spacer(Modifier.height(8.dp))
            val installed = outcome.installed
            val ncnnSingle = probe.format == ModelFormat.NCNN && installed?.task == ModelTask.GENERIC
            val mnnSingle = probe.format == ModelFormat.MNN && installed?.task == ModelTask.GENERIC
            val statusText: String? = when {
                probe.format == ModelFormat.UNKNOWN ->
                    "未匹配到 ${ModelFormat.all.size} 种端侧格式，未导入该文件。"
                installed == null -> null
                ncnnSingle ->
                    "ncnn 模型需要 .param 与同名 .bin 两个文件；已保存当前文件，但还缺配对文件，暂不能运行（建议直接用内置下载）。"
                mnnSingle ->
                    "MNN 单文件已保存，但不能直接运行：MNN 对话模型是目录形式（config.json + llm.mnn + 权重 + tokenizer），建议直接用内置下载。"
                installed.task == ModelTask.CHAT ->
                    "已导入并登记为对话模型，可在「对话」页尝试用「${probe.format.engineName}」加载（模型契约不符时页面会报错）。"
                installed.task == ModelTask.CLASSIFY && probe.format == ModelFormat.TFLITE ->
                    "已导入并登记为图像分类模型（按张量契约识别），可在「图像分类」页使用 LiteRT 加载。"
                installed.task == ModelTask.CLASSIFY && probe.format == ModelFormat.EXECUTORCH ->
                    "已导入并登记；可在「图像分类」页尝试用 ExecuTorch 加载（仅支持 EfficientNetV2-S 1×3×384×384 图像分类契约，结构不符时页面会报错）。"
                installed.task == ModelTask.CLASSIFY && probe.format == ModelFormat.ONNX ->
                    "已导入并登记；可在「图像分类」页尝试用 ONNX Runtime 加载（仅单输入单输出 4 维图像分类模型可运行；语音模型 SenseVoice / VITS 请用内置下载；结构不符时页面会报错）。"
                installed.task == ModelTask.DETECT ->
                    "已导入并登记为目标检测模型（按张量契约识别），可在「目标检测」页使用 LiteRT 加载。"
                installed.task == ModelTask.SEGMENT ->
                    "已导入并登记为图像分割模型（按张量契约识别），可在「图像分割」页使用 LiteRT 加载。"
                installed.task == ModelTask.UPSCALE ->
                    "已导入并登记为图像超分模型（.param + .bin 配对），可在「图像超分」页使用 ncnn 加载。"
                else ->
                    "已导入并保存为通用模型，当前没有可直接运行的页面（仅保留文件与记录）。"
            }
            if (statusText != null) {
                val positive = installed != null &&
                    probe.format.runnableInApp &&
                    !ncnnSingle &&
                    !mnnSingle &&
                    installed.task != ModelTask.GENERIC
                if (positive) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        FernIcon(R.drawable.ic_check_circle, size = 16.dp, tint = MaterialTheme.colorScheme.primary)
                        Spacer(Modifier.width(5.dp))
                        Text(
                            text = statusText,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.primary,
                            fontWeight = FontWeight.SemiBold,
                        )
                    }
                } else {
                    Text(
                        text = statusText,
                        style = MaterialTheme.typography.bodySmall,
                        color = if (probe.format == ModelFormat.UNKNOWN) MaterialTheme.colorScheme.error else Color(0xFF2B3F63),
                    )
                }
            }

            Spacer(Modifier.height(12.dp))
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                if (outcome.canOpenChat && outcome.installed != null) {
                    Button(onClick = { onOpenChat(outcome.installed.id) }) {
                        FernIcon(R.drawable.ic_tab_chat, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(stringResource(R.string.library_start_chat))
                    }
                }
                if (outcome.canOpenUpscale && outcome.installed != null) {
                    Button(onClick = onOpenUpscale) {
                        FernIcon(R.drawable.ic_tab_upscale, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(stringResource(R.string.library_start_upscale))
                    }
                }
                if (outcome.canOpenClassify && outcome.installed != null) {
                    Button(onClick = { onOpenClassify(outcome.installed.id) }) {
                        FernIcon(R.drawable.ic_tab_classify, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(stringResource(R.string.library_start_classify))
                    }
                }
                if (outcome.canOpenDetect && outcome.installed != null) {
                    OutlinedButton(onClick = { onOpenDetect(outcome.installed.id) }) {
                        FernIcon(R.drawable.ic_tab_detect, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(stringResource(R.string.library_start_detect))
                    }
                }
                if (outcome.canOpenSegment && outcome.installed != null) {
                    OutlinedButton(onClick = { onOpenSegment(outcome.installed.id) }) {
                        FernIcon(R.drawable.ic_tab_segment, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(stringResource(R.string.library_start_segment))
                    }
                }
                OutlinedButton(onClick = onDismiss) { Text(stringResource(R.string.library_got_it)) }
            }
        }
    }
}

@Composable
private fun EmptyInstalledCard() {
    Card(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 4.dp),
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
    ) {
        Text(
            text = stringResource(R.string.library_empty_installed),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(16.dp),
        )
    }
}

@Composable
private fun InstalledCard(
    model: InstalledModel,
    onOpenChat: (String) -> Unit,
    onOpenUpscale: () -> Unit,
    onOpenClassify: (String?) -> Unit,
    onOpenDetect: (String?) -> Unit,
    onOpenSegment: (String?) -> Unit,
    onOpenT2i: () -> Unit,
    onDelete: () -> Unit,
) {
    var confirm by remember { mutableStateOf(false) }
    Card(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 4.dp),
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
    ) {
        Column(Modifier.fillMaxWidth().padding(14.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    text = model.name,
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f, fill = false),
                )
                TaskBadge(model.task)
                Pill(model.formatId.uppercase(Locale.ROOT), MaterialTheme.colorScheme.surfaceVariant, MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Spacer(Modifier.height(4.dp))
            Text(
                text = "${model.sizeBytes.readableSize()} · ${model.sourceLabel} · ${model.summary}",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(6.dp))
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                if (model.task == ModelTask.CHAT) {
                    Button(onClick = { onOpenChat(model.id) }) {
                        FernIcon(R.drawable.ic_tab_chat, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(stringResource(R.string.library_action_chat))
                    }
                } else if (model.task == ModelTask.UPSCALE) {
                    Button(onClick = onOpenUpscale) {
                        FernIcon(R.drawable.ic_tab_upscale, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(stringResource(R.string.library_action_upscale))
                    }
                } else if (model.task == ModelTask.CLASSIFY) {
                    Button(onClick = { onOpenClassify(model.id) }) {
                        FernIcon(R.drawable.ic_tab_classify, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(stringResource(R.string.library_action_classify))
                    }
                } else if (model.task == ModelTask.DETECT) {
                    Button(onClick = { onOpenDetect(model.id) }) {
                        FernIcon(R.drawable.ic_tab_detect, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(stringResource(R.string.library_action_detect))
                    }
                } else if (model.task == ModelTask.SEGMENT) {
                    Button(onClick = { onOpenSegment(model.id) }) {
                        FernIcon(R.drawable.ic_tab_segment, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(stringResource(R.string.library_action_segment))
                    }
                } else if (model.task == ModelTask.T2I) {
                    Button(onClick = onOpenT2i) {
                        FernIcon(R.drawable.ic_tab_t2i, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(stringResource(R.string.library_action_t2i))
                    }
                }
                // 入口按已登记任务收敛：导入的 .tflite 已按真实张量契约识别为分类 / 检测 / 分割，不再提供跨任务入口
                TextButton(onClick = { confirm = true }) {
                    Text(stringResource(R.string.library_delete), color = MaterialTheme.colorScheme.error)
                }
            }
        }
    }
    if (confirm) {
        AlertDialog(
            onDismissRequest = { confirm = false },
            title = { Text(stringResource(R.string.library_delete_title)) },
            text = {
                Text(
                    stringResource(
                        R.string.library_delete_message,
                        model.name,
                        model.sizeBytes.readableSize(),
                    ),
                )
            },
            confirmButton = {
                TextButton(onClick = {
                    confirm = false
                    onDelete()
                }) { Text(stringResource(R.string.library_delete), color = MaterialTheme.colorScheme.error) }
            },
            dismissButton = {
                TextButton(onClick = { confirm = false }) { Text(stringResource(R.string.library_cancel)) }
            },
        )
    }
}

@Composable
private fun SourceChip(text: String, selected: Boolean, enabled: Boolean, onClick: () -> Unit) {
    val bg = if (selected) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surface
    val fg = if (selected) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurfaceVariant
    Surface(
        shape = RoundedCornerShape(50),
        color = bg,
        border = BorderStroke(1.dp, if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant),
        modifier = Modifier.clickable(enabled = enabled) { onClick() },
    ) {
        val fgColor = if (enabled) fg else fg.copy(alpha = 0.45f)
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp),
        ) {
            FernIcon(
                if (selected) R.drawable.ic_radio_on else R.drawable.ic_radio_off,
                size = 15.dp,
                tint = fgColor,
            )
            Text(
                text = text,
                style = MaterialTheme.typography.labelMedium,
                color = fgColor,
            )
        }
    }
}

@Composable
private fun CatalogCard(
    model: CatalogModel,
    installedId: String?,
    dl: DownloadState?,
    onDownload: (DownloadSource) -> Unit,
    onPause: () -> Unit,
    onOpenChat: (String) -> Unit,
    onOpenUpscale: () -> Unit,
    onOpenClassify: (String?) -> Unit,
    onOpenDetect: (String?) -> Unit,
    onOpenSegment: (String?) -> Unit,
    onOpenT2i: () -> Unit,
) {
    var source by remember(model.id) { mutableStateOf(model.defaultSource) }
    val running = dl?.status == DownloadStatus.RUNNING

    Card(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
        shape = RoundedCornerShape(18.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        elevation = CardDefaults.cardElevation(defaultElevation = 1.dp),
    ) {
        Column(Modifier.fillMaxWidth().padding(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    text = model.name,
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f),
                )
                Spacer(Modifier.width(6.dp))
                TaskBadge(model.task)
                Spacer(Modifier.width(6.dp))
                FormatBadge(model.format)
            }
            Spacer(Modifier.height(6.dp))
            Text(
                text = model.description,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(8.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Pill(model.paramsLabel, MaterialTheme.colorScheme.surfaceVariant, MaterialTheme.colorScheme.onSurfaceVariant)
                Pill(model.sizeLabel, MaterialTheme.colorScheme.surfaceVariant, MaterialTheme.colorScheme.onSurfaceVariant)
                Pill(stringResource(R.string.library_memory, model.recommendedRam), MaterialTheme.colorScheme.surfaceVariant, MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Spacer(Modifier.height(4.dp))
            Text(
                text = stringResource(R.string.library_license, model.license),
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(10.dp))

            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(stringResource(R.string.library_source), style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                model.sources.keys.forEach { src ->
                    SourceChip(
                        text = src.label,
                        selected = src == source,
                        enabled = !running,
                        onClick = { source = src },
                    )
                }
            }
            Spacer(Modifier.height(4.dp))
            val repo = model.sources[source].orEmpty()
            Text(
                text = when {
                    model.sources.size == 1 && source == DownloadSource.HF_MIRROR ->
                        stringResource(R.string.library_source_repo_hf_only, repo)
                    else -> stringResource(R.string.library_source_repo, repo, source.label)
                },
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
            Spacer(Modifier.height(10.dp))

            when {
                dl != null && dl.status == DownloadStatus.RUNNING -> {
                    val p = dl.progress
                    if (p == null) {
                        LinearProgressIndicator(modifier = Modifier.fillMaxWidth().height(8.dp), strokeCap = StrokeCap.Round)
                        Spacer(Modifier.height(6.dp))
                        Text(stringResource(R.string.library_connecting), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    } else {
                        LinearProgressIndicator(
                            progress = { p.overallFraction },
                            modifier = Modifier.fillMaxWidth().height(8.dp),
                            strokeCap = StrokeCap.Round,
                        )
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = "文件 ${p.fileIndex.coerceAtMost(p.fileCount - 1) + 1}/${p.fileCount} · ${p.fileName}",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Spacer(Modifier.height(2.dp))
                        val speedText = if (p.bytesPerSec > 0) " · ${p.bytesPerSec.readableSize()}/s" else ""
                        Text(
                            text = "${(p.overallFraction * 100).toInt()}% · ${p.overallDownloaded.readableSize()} / ${p.overallTotal.readableSize()}$speedText",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                        Spacer(Modifier.height(8.dp))
                        OutlinedButton(onClick = onPause) {
                            FernIcon(R.drawable.ic_pause, size = 16.dp)
                            Spacer(Modifier.width(6.dp))
                            Text(stringResource(R.string.library_pause))
                        }
                    }
                }
                dl != null && dl.status == DownloadStatus.PAUSED -> {
                    val p = dl.progress
                    if (p != null) {
                        LinearProgressIndicator(
                            progress = { p.overallFraction },
                            modifier = Modifier.fillMaxWidth().height(8.dp),
                            strokeCap = StrokeCap.Round,
                            color = MaterialTheme.colorScheme.secondary,
                        )
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = "已暂停 · ${(p.overallFraction * 100).toInt()}% · ${p.overallDownloaded.readableSize()} / ${p.overallTotal.readableSize()}（已保留 .part，可断点续传）",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        Spacer(Modifier.height(8.dp))
                    }
                    Button(onClick = { onDownload(dl.source) }) {
                        FernIcon(R.drawable.ic_play, size = 16.dp)
                        Spacer(Modifier.width(6.dp))
                        Text(stringResource(R.string.library_resume, dl.source.label))
                    }
                }
                dl != null && dl.status == DownloadStatus.FAILED -> {
                    Text(
                        text = stringResource(
                            R.string.library_download_failed,
                            dl.message ?: stringResource(R.string.library_unknown_error),
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.error,
                    )
                    Spacer(Modifier.height(8.dp))
                    Button(onClick = { onDownload(dl.source) }) { Text(stringResource(R.string.library_retry, dl.source.label)) }
                }
                installedId != null -> {
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Pill(stringResource(R.string.library_installed_pill), Color(0xFFCDE9D6), Color(0xFF0F3D25), icon = R.drawable.ic_check)
                        if (model.task == ModelTask.CHAT) {
                            Button(
                                onClick = { onOpenChat(model.id) },
                                colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.primary),
                            ) {
                                FernIcon(R.drawable.ic_tab_chat, size = 18.dp)
                                Spacer(Modifier.width(8.dp))
                                Text(stringResource(R.string.library_action_chat))
                            }
                        } else if (model.task == ModelTask.UPSCALE) {
                            Button(
                                onClick = onOpenUpscale,
                                colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.primary),
                            ) {
                                FernIcon(R.drawable.ic_tab_upscale, size = 18.dp)
                                Spacer(Modifier.width(8.dp))
                                Text(stringResource(R.string.library_action_upscale))
                            }
                        } else if (model.task == ModelTask.CLASSIFY) {
                            Button(
                                onClick = { onOpenClassify(installedId) },
                                colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.primary),
                            ) {
                                FernIcon(R.drawable.ic_tab_classify, size = 18.dp)
                                Spacer(Modifier.width(8.dp))
                                Text(stringResource(R.string.library_action_classify))
                            }
                        } else if (model.task == ModelTask.DETECT) {
                            Button(
                                onClick = { onOpenDetect(installedId) },
                                colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.primary),
                            ) {
                                FernIcon(R.drawable.ic_tab_detect, size = 18.dp)
                                Spacer(Modifier.width(8.dp))
                                Text(stringResource(R.string.library_action_detect))
                            }
                        } else if (model.task == ModelTask.SEGMENT) {
                            Button(
                                onClick = { onOpenSegment(installedId) },
                                colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.primary),
                            ) {
                                FernIcon(R.drawable.ic_tab_segment, size = 18.dp)
                                Spacer(Modifier.width(8.dp))
                                Text(stringResource(R.string.library_action_segment))
                            }
                        } else if (model.task == ModelTask.T2I) {
                            Button(
                                onClick = onOpenT2i,
                                colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.primary),
                            ) {
                                FernIcon(R.drawable.ic_tab_t2i, size = 18.dp)
                                Spacer(Modifier.width(8.dp))
                                Text(stringResource(R.string.library_action_paint))
                            }
                        }
                    }
                }
                else -> {
                    Button(
                        onClick = { onDownload(source) },
                        enabled = source in model.sources,
                    ) {
                        FernIcon(R.drawable.ic_download, size = 18.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(stringResource(R.string.library_download_button, model.sizeLabel, source.label))
                    }
                }
            }
        }
    }
}
