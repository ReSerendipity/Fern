package com.reserendipity.fern.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import com.reserendipity.fern.R
import com.reserendipity.fern.core.data.InstalledModel

/** 各推理页共用的引擎状态胶囊：加载中 / 已加载 / 未安装 / 未加载。 */
@Composable
internal fun EngineStatusPill(
    loading: Boolean,
    loaded: Boolean,
    hasModels: Boolean,
    modifier: Modifier = Modifier,
) {
    when {
        loading -> Pill(
            text = stringResource(R.string.engine_status_loading),
            container = Color(0xFFD3E8F0),
            content = Color(0xFF173E4D),
            modifier = modifier,
        )
        loaded -> Pill(
            text = stringResource(R.string.engine_status_loaded),
            container = Color(0xFFCDE9D6),
            content = Color(0xFF0F3D25),
            modifier = modifier,
        )
        !hasModels -> Pill(
            text = stringResource(R.string.engine_status_not_installed),
            container = Color(0xFFE7E7E2),
            content = Color(0xFF44463F),
            modifier = modifier,
        )
        else -> Pill(
            text = stringResource(R.string.engine_status_not_loaded),
            container = Color(0xFFE7E7E2),
            content = Color(0xFF44463F),
            modifier = modifier,
        )
    }
}

/**
 * 已安装模型的多选一胶囊行：四个图像页、语音页与文生图页共用。
 * [scrollable] 用于模型可能很多的分类页，[wrap] 用于文生图的自动换行布局。
 */
@Composable
internal fun ModelPillsRow(
    models: List<InstalledModel>,
    selectedId: String?,
    enabled: Boolean,
    onSelect: (String) -> Unit,
    modifier: Modifier = Modifier,
    scrollable: Boolean = false,
    wrap: Boolean = false,
) {
    if (models.size <= 1) return
    val content: @Composable () -> Unit = {
        models.forEach { m ->
            val selected = m.id == selectedId
            Pill(
                text = stringResource(
                    if (selected) R.string.model_pill_selected else R.string.model_pill_unselected,
                    m.name,
                ),
                container = if (selected) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant,
                content = if (selected) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.clickable(enabled = enabled) { onSelect(m.id) },
            )
        }
    }
    when {
        wrap -> FlowRow(
            modifier = modifier,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) { content() }
        scrollable -> Row(
            modifier = modifier.horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) { content() }
        else -> Row(
            modifier = modifier,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) { content() }
    }
}

/** 未安装模型时的空态提示 + 去模型库按钮。 */
@Composable
internal fun MissingModelHint(text: String, onGoLibrary: () -> Unit) {
    Text(
        text = text,
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
    Spacer(Modifier.height(10.dp))
    Button(onClick = onGoLibrary) { Text(stringResource(R.string.action_go_library)) }
}

/** 图像任务页的「选择图片 / 开始推理」按钮对。 */
@Composable
internal fun TaskRunButtons(
    hasInput: Boolean,
    pickEnabled: Boolean,
    runEnabled: Boolean,
    running: Boolean,
    runningText: String,
    idleRunText: String,
    onPick: () -> Unit,
    onRun: () -> Unit,
) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(
            onClick = onPick,
            enabled = pickEnabled,
            modifier = Modifier.weight(1f),
        ) {
            Text(stringResource(if (hasInput) R.string.action_pick_another_image else R.string.action_pick_image))
        }
        Button(
            onClick = onRun,
            enabled = runEnabled,
            modifier = Modifier.weight(1f),
        ) {
            Text(if (running) runningText else idleRunText)
        }
    }
}

/** 推理进行中的一行提示（转圈 + 文案）。 */
@Composable
internal fun InlineProcessing(text: String) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        CircularProgressIndicator(Modifier.size(16.dp), strokeWidth = 2.dp)
        Spacer(Modifier.width(8.dp))
        Text(
            text = text,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}
