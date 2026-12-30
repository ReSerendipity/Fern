package com.reserendipity.fern.ui

import androidx.annotation.DrawableRes
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.reserendipity.fern.R
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelProbe
import com.reserendipity.fern.core.model.ModelTask

fun Long.readableSize(): String = ModelProbe.formatBytes(this)

@Composable
fun ScreenHeader(
    title: String,
    subtitle: String,
    modifier: Modifier = Modifier,
    onBack: (() -> Unit)? = null,
) {
    Column(
        modifier = modifier
            .fillMaxWidth()
            .padding(
                start = if (onBack != null) 4.dp else 20.dp,
                end = 20.dp,
                top = 14.dp,
                bottom = 14.dp,
            ),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            if (onBack != null) {
                IconButton(onClick = onBack) {
                    FernIcon(
                        R.drawable.ic_arrow_back,
                        size = 24.dp,
                        tint = MaterialTheme.colorScheme.onSurface,
                        contentDescription = stringResource(R.string.common_back),
                    )
                }
            }
            FernIcon(R.drawable.ic_leaf, size = 26.dp, tint = MaterialTheme.colorScheme.primary)
            Spacer(Modifier.width(8.dp))
            Text(
                text = title,
                style = MaterialTheme.typography.headlineSmall,
                fontWeight = FontWeight.Bold,
                color = MaterialTheme.colorScheme.onBackground,
            )
        }
        Spacer(Modifier.height(4.dp))
        Text(
            text = subtitle,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
fun SectionTitle(text: String, modifier: Modifier = Modifier) {
    Text(
        text = text,
        style = MaterialTheme.typography.titleMedium,
        fontWeight = FontWeight.SemiBold,
        color = MaterialTheme.colorScheme.onBackground,
        modifier = modifier.padding(horizontal = 20.dp, vertical = 8.dp),
    )
}

@Composable
fun Pill(
    text: String,
    container: Color,
    content: Color,
    modifier: Modifier = Modifier,
    @DrawableRes icon: Int? = null,
) {
    Row(
        modifier = modifier
            .clip(RoundedCornerShape(50))
            .background(container)
            .padding(horizontal = 8.dp, vertical = 3.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(3.dp),
    ) {
        if (icon != null) {
            FernIcon(icon, size = 12.dp, tint = content)
        }
        Text(
            text = text,
            style = MaterialTheme.typography.labelSmall,
            color = content,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

/** 带矢量警示图标的一行错误/警告文本。 */
@Composable
fun InlineError(
    text: String,
    modifier: Modifier = Modifier,
    color: Color = MaterialTheme.colorScheme.error,
    style: TextStyle = MaterialTheme.typography.bodySmall,
) {
    Row(modifier = modifier, verticalAlignment = Alignment.CenterVertically) {
        FernIcon(R.drawable.ic_warning, size = 16.dp, tint = color)
        Spacer(Modifier.width(5.dp))
        Text(text = text, style = style, color = color)
    }
}

@Composable
fun TaskBadge(task: ModelTask, modifier: Modifier = Modifier) {
    val (bg, fg) = when (task) {
        ModelTask.CHAT -> Color(0xFFD2EBD9) to Color(0xFF12402A)
        ModelTask.ASR -> Color(0xFFD3E8F0) to Color(0xFF173E4D)
        ModelTask.TTS -> Color(0xFFF6E3C9) to Color(0xFF6B4A17)
        ModelTask.UPSCALE -> Color(0xFFE6DDF5) to Color(0xFF3F2A69)
        ModelTask.CLASSIFY -> Color(0xFFD8EEE8) to Color(0xFF0D4438)
        ModelTask.DETECT -> Color(0xFFFFE9C7) to Color(0xFF6A4A00)
        ModelTask.SEGMENT -> Color(0xFFD7ECFF) to Color(0xFF0E3D66)
        ModelTask.T2I -> Color(0xFFF5DCE6) to Color(0xFF6B1F45)
        ModelTask.GENERIC -> Color(0xFFE7E7E2) to Color(0xFF44463F)
    }
    Pill(text = task.badge, container = bg, content = fg, modifier = modifier)
}

@Composable
fun FormatBadge(format: ModelFormat, modifier: Modifier = Modifier) {
    val (bg, fg) = when {
        format.runnableInApp -> Color(0xFFCDE9D6) to Color(0xFF0F3D25)
        format == ModelFormat.UNKNOWN -> Color(0xFFE7E7E2) to Color(0xFF44463F)
        else -> Color(0xFFE3E9F4) to Color(0xFF2B3F63)
    }
    Pill(text = format.displayName, container = bg, content = fg, modifier = modifier)
}

@Composable
fun InfoRow(label: String, value: String, modifier: Modifier = Modifier) {
    Row(
        modifier = modifier.fillMaxWidth().padding(vertical = 2.dp),
        verticalAlignment = Alignment.Top,
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.width(96.dp),
        )
        Spacer(Modifier.width(8.dp))
        Text(
            text = value,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurface,
            modifier = Modifier.weight(1f),
        )
    }
}

@Composable
fun RowOfPills(texts: List<String>, modifier: Modifier = Modifier) {
    Row(
        modifier = modifier,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        texts.forEach { t ->
            Pill(t, MaterialTheme.colorScheme.surfaceVariant, MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}