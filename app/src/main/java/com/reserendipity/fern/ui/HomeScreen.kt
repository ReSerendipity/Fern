package com.reserendipity.fern.ui

import androidx.annotation.DrawableRes
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.reserendipity.fern.R
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelTask

@Composable
fun HomeScreen(
    libraryVm: LibraryViewModel,
    onStartChat: (String?) -> Unit,
    onOpenChat: (String) -> Unit,
    onGoLibrary: () -> Unit,
    onGoSpeech: () -> Unit,
    onGoUpscale: () -> Unit,
    onGoClassify: (String?) -> Unit,
    onGoDetect: (String?) -> Unit,
    onGoSegment: (String?) -> Unit,
    onGoT2i: () -> Unit,
) {
    val installed by libraryVm.installed.collectAsState()
    val chatModels = installed.filter { it.task == ModelTask.CHAT }
    val asrModels = installed.filter { it.task == ModelTask.ASR }
    val ttsModels = installed.filter { it.task == ModelTask.TTS }
    val upscaleModels = installed.filter { it.task == ModelTask.UPSCALE }
    val classifyModels = installed.filter { it.task == ModelTask.CLASSIFY }
    val detectModels = installed.filter { it.task == ModelTask.DETECT }
    val segmentModels = installed.filter { it.task == ModelTask.SEGMENT }
    val t2iModels = installed.filter { it.task == ModelTask.T2I }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState()),
    ) {
        ScreenHeader(
            title = "Fern",
            subtitle = "端侧 AI 工具箱 · 模型下载到本机、离线运行，对话、语音与图片数据不离开手机",
        )

        // Hero
        Card(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp),
            shape = RoundedCornerShape(22.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.primary),
        ) {
            Column(Modifier.fillMaxWidth().padding(20.dp)) {
                Text(
                    text = "在手机上运行大模型",
                    color = Color.White,
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                )
                Spacer(Modifier.height(6.dp))
                Text(
                    text = "GGUF / LiteRT-LM / MNN 对话 · ONNX 语音 · ncnn 图像超分 · LiteRT / ExecuTorch / ONNX 分类 · EfficientDet 目标检测 · LiteRT 图像分割 · 内置 CPU 文生图 · ${ModelFormat.all.size} 种端侧模型格式识别",
                    color = Color.White.copy(alpha = 0.92f),
                    style = MaterialTheme.typography.bodyMedium,
                )
                Spacer(Modifier.height(14.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Pill("已安装 ${installed.size} 个模型", Color.White.copy(alpha = 0.2f), Color.White)
                    Pill("可对话 ${chatModels.size}", Color.White.copy(alpha = 0.2f), Color.White)
                    Pill("语音 ${asrModels.size + ttsModels.size}", Color.White.copy(alpha = 0.2f), Color.White)
                }
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Pill("超分 ${upscaleModels.size}", Color.White.copy(alpha = 0.2f), Color.White)
                    Pill("分类 ${classifyModels.size}", Color.White.copy(alpha = 0.2f), Color.White)
                    Pill("检测 ${detectModels.size}", Color.White.copy(alpha = 0.2f), Color.White)
                }
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Pill("分割 ${segmentModels.size}", Color.White.copy(alpha = 0.2f), Color.White)
                    Pill("格式识别 ${ModelFormat.all.size}", Color.White.copy(alpha = 0.2f), Color.White)
                    Pill("文生图 ${t2iModels.size}", Color.White.copy(alpha = 0.2f), Color.White)
                }
            }
        }

        Spacer(Modifier.height(16.dp))

        // Quick actions（2×2：后续再加能力时只需新增卡片，不挤压底部导航）
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            QuickActionCard(
                icon = R.drawable.ic_tab_chat,
                title = "开始对话",
                subtitle = if (chatModels.isEmpty()) "去模型库下载对话模型" else "${chatModels.first().name} 已就绪",
                modifier = Modifier.weight(1f),
            ) {
                onStartChat(chatModels.firstOrNull()?.id)
            }
            QuickActionCard(
                icon = R.drawable.ic_tab_speech,
                title = "语音工具",
                subtitle = if (asrModels.isEmpty() && ttsModels.isEmpty()) "下载 ONNX 语音模型" else "识别 ${asrModels.size} · 合成 ${ttsModels.size}",
                modifier = Modifier.weight(1f),
            ) { onGoSpeech() }
        }
        Spacer(Modifier.height(12.dp))
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            QuickActionCard(
                icon = R.drawable.ic_tab_upscale,
                title = "图像超分",
                subtitle = if (upscaleModels.isEmpty()) "下载 ncnn 超分模型" else "${upscaleModels.first().name} 已就绪",
                modifier = Modifier.weight(1f),
            ) { onGoUpscale() }
            QuickActionCard(
                icon = R.drawable.ic_tab_classify,
                title = "图像分类",
                subtitle = if (classifyModels.isEmpty()) "下载 TFLite / ExecuTorch / ONNX 分类模型" else "${classifyModels.first().name} 已就绪",
                modifier = Modifier.weight(1f),
            ) { onGoClassify(null) }
        }
        Spacer(Modifier.height(12.dp))
        QuickActionRow(
            icon = R.drawable.ic_tab_detect,
            title = "目标检测",
            subtitle = if (detectModels.isEmpty()) "下载 EfficientDet-Lite0（约 4.3 MB），选图自动画框" else "${detectModels.first().name} 已就绪",
            modifier = Modifier.padding(horizontal = 20.dp),
        ) { onGoDetect(null) }
        Spacer(Modifier.height(12.dp))
        QuickActionRow(
            icon = R.drawable.ic_tab_segment,
            title = "图像分割",
            subtitle = if (segmentModels.isEmpty()) "下载 MediaPipe Selfie 或 DeepLabV3（约 1–15.6 MB），人像 6 类 / PASCAL 21 类区域着色" else "${segmentModels.first().name} 已就绪",
            modifier = Modifier.padding(horizontal = 20.dp),
        ) { onGoSegment(null) }
        Spacer(Modifier.height(12.dp))
        QuickActionRow(
            icon = R.drawable.ic_tab_t2i,
            title = "AI 绘画（内置文生图）",
            subtitle = if (t2iModels.isEmpty()) "在模型库下载 DreamShaper 8 LCM（约 1.55 GB），本机 CPU 离线出图，无需外接 App"
            else "${t2iModels.first().name} 已就绪 · 512×512 · 4 步 · 内置 CPU 引擎",
            modifier = Modifier.padding(horizontal = 20.dp),
        ) { onGoT2i() }

        Spacer(Modifier.height(8.dp))
        SectionTitle("已安装模型")
        if (installed.isEmpty()) {
            Card(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp),
                shape = RoundedCornerShape(16.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            ) {
                Column(Modifier.fillMaxWidth().padding(18.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                    FernIcon(R.drawable.ic_tab_library, size = 44.dp, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = "还没有本地模型",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = "从 ModelScope / HF 镜像内置下载，或导入手机里的 GGUF、LiteRT-LM、MNN、ONNX、ncnn、TFLite、ExecuTorch 等模型文件。",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(12.dp))
                    Button(onClick = onGoLibrary) { Text("去模型库") }
                }
            }
        } else {
            installed.forEach { model ->
                InstalledRow(
                    model = model,
                    onClick = {
                        when (model.task) {
                            ModelTask.CHAT -> onOpenChat(model.id)
                            ModelTask.ASR, ModelTask.TTS -> onGoSpeech()
                            ModelTask.UPSCALE -> onGoUpscale()
                            ModelTask.CLASSIFY -> onGoClassify(model.id)
                            ModelTask.DETECT -> onGoDetect(model.id)
                            ModelTask.SEGMENT -> onGoSegment(model.id)
                            ModelTask.T2I -> onGoT2i()
                            else -> {}
                        }
                    },
                )
            }
        }

        Spacer(Modifier.height(8.dp))
        SectionTitle("支持的 ${ModelFormat.all.size} 种端侧模型格式")
        FormatMatrixCard(Modifier.padding(horizontal = 20.dp))

        Spacer(Modifier.height(28.dp))
    }
}

@Composable
private fun QuickActionCard(
    @DrawableRes icon: Int,
    title: String,
    subtitle: String,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    Card(
        modifier = modifier.clickable { onClick() },
        shape = RoundedCornerShape(18.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        elevation = CardDefaults.cardElevation(defaultElevation = 1.dp),
    ) {
        Column(Modifier.fillMaxWidth().padding(16.dp)) {
            FernIcon(icon, size = 28.dp, tint = MaterialTheme.colorScheme.primary)
            Spacer(Modifier.height(10.dp))
            Text(title, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.height(2.dp))
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@Composable
private fun QuickActionRow(
    @DrawableRes icon: Int,
    title: String,
    subtitle: String,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    Card(
        modifier = modifier.fillMaxWidth().clickable { onClick() },
        shape = RoundedCornerShape(18.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        elevation = CardDefaults.cardElevation(defaultElevation = 1.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            FernIcon(icon, size = 26.dp, tint = MaterialTheme.colorScheme.primary)
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                Text(title, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
                Spacer(Modifier.height(2.dp))
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            FernIcon(R.drawable.ic_chevron_right, size = 18.dp, tint = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
fun InstalledRow(model: InstalledModel, onClick: () -> Unit, modifier: Modifier = Modifier) {
    Card(
        modifier = modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 4.dp).clickable { onClick() },
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(14.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f)) {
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
                }
                Spacer(Modifier.height(2.dp))
                Text(
                    text = "${model.sizeBytes.readableSize()} · ${model.sourceLabel} · ${model.summary}",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Spacer(Modifier.width(8.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    text = when (model.task) {
                        ModelTask.CHAT -> "对话"
                        ModelTask.ASR, ModelTask.TTS -> "语音"
                        ModelTask.UPSCALE -> "超分"
                        ModelTask.CLASSIFY -> "分类"
                        ModelTask.DETECT -> "检测"
                        ModelTask.SEGMENT -> "分割"
                        ModelTask.T2I -> "绘画"
                        else -> ""
                    },
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.primary,
                )
                FernIcon(R.drawable.ic_chevron_right, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
            }
        }
    }
}

@Composable
fun FormatMatrixCard(modifier: Modifier = Modifier) {
    Card(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
    ) {
        Column(Modifier.fillMaxWidth().padding(14.dp)) {
            ModelFormat.all.forEach { f ->
                Row(
                    modifier = Modifier.fillMaxWidth().padding(vertical = 5.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    FormatBadge(f, modifier = Modifier.width(104.dp))
                    Spacer(Modifier.width(10.dp))
                    Text(
                        text = f.note,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f),
                    )
                    Spacer(Modifier.width(6.dp))
                    when {
                        f.runnableInApp -> Pill("可用", Color(0xFFCDE9D6), Color(0xFF0F3D25), icon = R.drawable.ic_check)
                        else -> Pill("预留", Color(0xFFE3E9F4), Color(0xFF2B3F63))
                    }
                }
            }
        }
    }
}