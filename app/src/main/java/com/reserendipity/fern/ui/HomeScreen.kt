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
import androidx.compose.ui.res.stringResource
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
            title = stringResource(R.string.app_name),
            subtitle = stringResource(R.string.home_subtitle),
        )

        // Hero
        Card(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp),
            shape = RoundedCornerShape(22.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.primary),
        ) {
            Column(Modifier.fillMaxWidth().padding(20.dp)) {
                Text(
                    text = stringResource(R.string.home_hero_title),
                    color = Color.White,
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                )
                Spacer(Modifier.height(6.dp))
                Text(
                    text = stringResource(R.string.home_hero_desc, ModelFormat.all.size),
                    color = Color.White.copy(alpha = 0.92f),
                    style = MaterialTheme.typography.bodyMedium,
                )
                Spacer(Modifier.height(14.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Pill(stringResource(R.string.home_pill_installed, installed.size), Color.White.copy(alpha = 0.2f), Color.White)
                    Pill(stringResource(R.string.home_pill_chat, chatModels.size), Color.White.copy(alpha = 0.2f), Color.White)
                    Pill(stringResource(R.string.home_pill_speech, asrModels.size + ttsModels.size), Color.White.copy(alpha = 0.2f), Color.White)
                }
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Pill(stringResource(R.string.home_pill_upscale, upscaleModels.size), Color.White.copy(alpha = 0.2f), Color.White)
                    Pill(stringResource(R.string.home_pill_classify, classifyModels.size), Color.White.copy(alpha = 0.2f), Color.White)
                    Pill(stringResource(R.string.home_pill_detect, detectModels.size), Color.White.copy(alpha = 0.2f), Color.White)
                }
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Pill(stringResource(R.string.home_pill_segment, segmentModels.size), Color.White.copy(alpha = 0.2f), Color.White)
                    Pill(stringResource(R.string.home_pill_formats, ModelFormat.all.size), Color.White.copy(alpha = 0.2f), Color.White)
                    Pill(stringResource(R.string.home_pill_t2i, t2iModels.size), Color.White.copy(alpha = 0.2f), Color.White)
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
                title = stringResource(R.string.home_quick_chat),
                subtitle = if (chatModels.isEmpty()) {
                    stringResource(R.string.home_quick_chat_empty)
                } else {
                    stringResource(R.string.home_quick_ready, chatModels.first().name)
                },
                modifier = Modifier.weight(1f),
            ) {
                onStartChat(chatModels.firstOrNull()?.id)
            }
            QuickActionCard(
                icon = R.drawable.ic_tab_speech,
                title = stringResource(R.string.home_quick_speech),
                subtitle = if (asrModels.isEmpty() && ttsModels.isEmpty()) {
                    stringResource(R.string.home_quick_speech_empty)
                } else {
                    stringResource(R.string.home_quick_speech_counts, asrModels.size, ttsModels.size)
                },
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
                title = stringResource(R.string.home_quick_upscale),
                subtitle = if (upscaleModels.isEmpty()) {
                    stringResource(R.string.home_quick_upscale_empty)
                } else {
                    stringResource(R.string.home_quick_ready, upscaleModels.first().name)
                },
                modifier = Modifier.weight(1f),
            ) { onGoUpscale() }
            QuickActionCard(
                icon = R.drawable.ic_tab_classify,
                title = stringResource(R.string.home_quick_classify),
                subtitle = if (classifyModels.isEmpty()) {
                    stringResource(R.string.home_quick_classify_empty)
                } else {
                    stringResource(R.string.home_quick_ready, classifyModels.first().name)
                },
                modifier = Modifier.weight(1f),
            ) { onGoClassify(null) }
        }
        Spacer(Modifier.height(12.dp))
        QuickActionRow(
            icon = R.drawable.ic_tab_detect,
            title = stringResource(R.string.home_quick_detect),
            subtitle = if (detectModels.isEmpty()) {
                stringResource(R.string.home_quick_detect_empty)
            } else {
                stringResource(R.string.home_quick_ready, detectModels.first().name)
            },
            modifier = Modifier.padding(horizontal = 20.dp),
        ) { onGoDetect(null) }
        Spacer(Modifier.height(12.dp))
        QuickActionRow(
            icon = R.drawable.ic_tab_segment,
            title = stringResource(R.string.home_quick_segment),
            subtitle = if (segmentModels.isEmpty()) {
                stringResource(R.string.home_quick_segment_empty)
            } else {
                stringResource(R.string.home_quick_ready, segmentModels.first().name)
            },
            modifier = Modifier.padding(horizontal = 20.dp),
        ) { onGoSegment(null) }
        Spacer(Modifier.height(12.dp))
        QuickActionRow(
            icon = R.drawable.ic_tab_t2i,
            title = stringResource(R.string.home_quick_t2i),
            subtitle = if (t2iModels.isEmpty()) {
                stringResource(R.string.home_quick_t2i_empty)
            } else {
                stringResource(R.string.home_quick_t2i_ready, t2iModels.first().name)
            },
            modifier = Modifier.padding(horizontal = 20.dp),
        ) { onGoT2i() }

        Spacer(Modifier.height(8.dp))
        SectionTitle(stringResource(R.string.home_section_installed))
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
                        text = stringResource(R.string.home_empty_title),
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = stringResource(R.string.home_empty_desc),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(12.dp))
                    Button(onClick = onGoLibrary) { Text(stringResource(R.string.home_empty_action)) }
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
        SectionTitle(stringResource(R.string.home_section_formats, ModelFormat.all.size))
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
                        ModelTask.CHAT -> stringResource(R.string.home_task_action_chat)
                        ModelTask.ASR, ModelTask.TTS -> stringResource(R.string.home_task_action_speech)
                        ModelTask.UPSCALE -> stringResource(R.string.home_task_action_upscale)
                        ModelTask.CLASSIFY -> stringResource(R.string.home_task_action_classify)
                        ModelTask.DETECT -> stringResource(R.string.home_task_action_detect)
                        ModelTask.SEGMENT -> stringResource(R.string.home_task_action_segment)
                        ModelTask.T2I -> stringResource(R.string.home_task_action_t2i)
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
                        f.runnableInApp -> Pill(stringResource(R.string.format_available), Color(0xFFCDE9D6), Color(0xFF0F3D25), icon = R.drawable.ic_check)
                        else -> Pill(stringResource(R.string.format_reserved), Color(0xFFE3E9F4), Color(0xFF2B3F63))
                    }
                }
            }
        }
    }
}
