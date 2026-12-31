package com.reserendipity.fern.ui

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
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
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import com.reserendipity.fern.R
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.device.AudioRecorder
import com.reserendipity.fern.core.model.ModelTask
import kotlinx.coroutines.delay
import java.util.Locale

@Composable
fun SpeechScreen(vm: SpeechViewModel, onBack: () -> Unit, onGoLibrary: () -> Unit) {
    val context = LocalContext.current
    val clipboard = LocalClipboardManager.current
    val state by vm.state.collectAsState()
    val installed by vm.installed.collectAsState()
    val asrModels = installed.filter { it.task == ModelTask.ASR }
    val ttsModels = installed.filter { it.task == ModelTask.TTS }

    val recording by vm.recorder.recording.collectAsState()
    val amplitude by vm.recorder.amplitude.collectAsState()
    val elapsedMs by vm.recorder.elapsedMs.collectAsState()
    val reachedLimit by vm.recorder.reachedLimit.collectAsState()

    var hasPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED,
        )
    }
    var startAfterGrant by remember { mutableStateOf(false) }
    val permLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        hasPermission = granted
        if (granted && startAfterGrant) vm.startRecording()
        startAfterGrant = false
    }

    var copied by remember { mutableStateOf(false) }
    LaunchedEffect(copied) {
        if (copied) {
            delay(1500)
            copied = false
        }
    }

    DisposableEffect(Unit) {
        vm.onScreenVisible()
        onDispose { vm.onScreenHidden() }
    }
    LaunchedEffect(reachedLimit) {
        if (reachedLimit) vm.stopRecordingAndTranscribe()
    }

    val canRecord = asrModels.isNotEmpty() && state.asrLoaded && !state.isTranscribing
    val onMicClick = {
        when {
            recording -> vm.stopRecordingAndTranscribe()
            state.isTranscribing -> Unit
            !hasPermission -> {
                startAfterGrant = true
                permLauncher.launch(Manifest.permission.RECORD_AUDIO)
            }
            canRecord -> vm.startRecording()
            else -> Unit
        }
    }

    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
    ) {
        ScreenHeader(
            title = stringResource(R.string.speech_title),
            subtitle = stringResource(R.string.speech_subtitle),
            onBack = onBack,
        )

        state.engineError?.let { err ->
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

        // ============================ ASR ============================
        Card(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
            shape = RoundedCornerShape(18.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        ) {
            Column(Modifier.fillMaxWidth().padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    FernIcon(R.drawable.ic_tab_speech, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.speech_asr), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    EngineStatusPill(
                        loading = state.loadingAsr,
                        loaded = state.asrLoaded,
                        hasModels = asrModels.isNotEmpty(),
                    )
                }
                Spacer(Modifier.height(8.dp))

                if (asrModels.isEmpty()) {
                    Text(
                        text = stringResource(R.string.speech_empty_asr),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(10.dp))
                    Button(onClick = onGoLibrary) { Text(stringResource(R.string.action_go_library)) }
                } else {
                    ModelSelectorRow(
                        models = asrModels,
                        selectedId = state.selectedAsrId,
                        onSelect = vm::selectAsr,
                    )
                    Spacer(Modifier.height(12.dp))

                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Box(contentAlignment = Alignment.Center) {
                            if (recording) {
                                val a = amplitude.coerceIn(0f, 1f)
                                Box(
                                    Modifier
                                        .size(84.dp + (24 * a).dp)
                                        .clip(CircleShape)
                                        .background(MaterialTheme.colorScheme.error.copy(alpha = 0.14f)),
                                )
                            }
                            val micEnabled = recording || canRecord || !hasPermission
                            val bg = when {
                                recording -> MaterialTheme.colorScheme.error
                                canRecord -> MaterialTheme.colorScheme.primary
                                else -> MaterialTheme.colorScheme.surfaceVariant
                            }
                            Box(
                                modifier = Modifier
                                    .size(84.dp)
                                    .clip(CircleShape)
                                    .background(bg)
                                    .clickable(enabled = micEnabled && !state.isTranscribing) { onMicClick() },
                                contentAlignment = Alignment.Center,
                            ) {
                                FernIcon(
                                    res = if (recording) R.drawable.ic_stop else R.drawable.ic_tab_speech,
                                    size = 34.dp,
                                    tint = if (recording || canRecord) Color.White else MaterialTheme.colorScheme.onSurfaceVariant,
                                    contentDescription = if (recording) {
                                        stringResource(R.string.speech_stop_recording)
                                    } else {
                                        stringResource(R.string.speech_start_recording)
                                    },
                                )
                            }
                        }
                        Spacer(Modifier.width(16.dp))
                        Column(Modifier.weight(1f)) {
                            val statusText = when {
                                recording -> stringResource(R.string.speech_status_recording)
                                state.isTranscribing -> stringResource(R.string.speech_status_transcribing)
                                state.loadingAsr -> stringResource(R.string.speech_status_loading)
                                !state.asrLoaded -> stringResource(R.string.speech_status_not_ready)
                                else -> stringResource(R.string.speech_status_idle, AudioRecorder.MAX_SECONDS)
                            }
                            Text(statusText, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                            Spacer(Modifier.height(6.dp))
                            val mm = (elapsedMs / 1000) / 60
                            val ss = (elapsedMs / 1000) % 60
                            Text(
                                text = String.format(Locale.US, "%02d:%02d / %02d:00", mm, ss, AudioRecorder.MAX_SECONDS / 60),
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Spacer(Modifier.height(6.dp))
                            LinearProgressIndicator(
                                progress = { (elapsedMs / (AudioRecorder.MAX_SECONDS * 1000f)).coerceIn(0f, 1f) },
                                modifier = Modifier.fillMaxWidth().height(5.dp),
                                strokeCap = StrokeCap.Round,
                                color = if (recording) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary,
                            )
                            if (recording) {
                                Spacer(Modifier.height(5.dp))
                                LinearProgressIndicator(
                                    progress = { amplitude.coerceIn(0f, 1f) },
                                    modifier = Modifier.fillMaxWidth().height(5.dp),
                                    strokeCap = StrokeCap.Round,
                                    color = MaterialTheme.colorScheme.tertiary,
                                    trackColor = MaterialTheme.colorScheme.surfaceVariant,
                                )
                            }
                        }
                    }

                    if (recording) {
                        Spacer(Modifier.height(6.dp))
                        TextButton(onClick = { vm.cancelRecording() }) { Text(stringResource(R.string.speech_cancel_recording)) }
                    }

                    if (state.isTranscribing) {
                        Spacer(Modifier.height(8.dp))
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
                            Spacer(Modifier.width(8.dp))
                            Text(stringResource(R.string.speech_status_transcribing), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }

                    state.recordError?.let { err ->
                        Spacer(Modifier.height(6.dp))
                        InlineError(text = err)
                    }

                    if (state.transcript.isNotEmpty() || state.transcriptMeta.isNotEmpty()) {
                        Spacer(Modifier.height(10.dp))
                        Surface(
                            shape = RoundedCornerShape(12.dp),
                            color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.55f),
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Column(Modifier.fillMaxWidth().padding(12.dp)) {
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Text(stringResource(R.string.speech_result), style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                                    Spacer(Modifier.weight(1f))
                                    if (state.transcript.isNotEmpty()) {
                                        TextButton(
                                            onClick = {
                                                clipboard.setText(AnnotatedString(state.transcript))
                                                copied = true
                                            },
                                            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp),
                                        ) {
                                            if (copied) {
                                                FernIcon(R.drawable.ic_check, size = 15.dp)
                                                Spacer(Modifier.width(4.dp))
                                                Text(stringResource(R.string.speech_copied))
                                            } else {
                                                Text(stringResource(R.string.speech_copy))
                                            }
                                        }
                                    }
                                }
                                if (state.transcript.isNotEmpty()) {
                                    Text(state.transcript, style = MaterialTheme.typography.bodyLarge)
                                }
                                if (state.transcriptMeta.isNotEmpty()) {
                                    Spacer(Modifier.height(4.dp))
                                    Text(
                                        text = state.transcriptMeta,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        // ============================ TTS ============================
        Card(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 5.dp),
            shape = RoundedCornerShape(18.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        ) {
            Column(Modifier.fillMaxWidth().padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    FernIcon(R.drawable.ic_volume, size = 18.dp, tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.speech_tts), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    Spacer(Modifier.weight(1f))
                    EngineStatusPill(
                        loading = state.loadingTts,
                        loaded = state.ttsLoaded,
                        hasModels = ttsModels.isNotEmpty(),
                    )
                }
                Spacer(Modifier.height(8.dp))

                if (ttsModels.isEmpty()) {
                    Text(
                        text = stringResource(R.string.speech_empty_tts),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(10.dp))
                    Button(onClick = onGoLibrary) { Text(stringResource(R.string.action_go_library)) }
                } else {
                    ModelSelectorRow(
                        models = ttsModels,
                        selectedId = state.selectedTtsId,
                        onSelect = vm::selectTts,
                    )
                    Spacer(Modifier.height(10.dp))

                    OutlinedTextField(
                        value = state.ttsText,
                        onValueChange = vm::updateTtsText,
                        modifier = Modifier.fillMaxWidth(),
                        label = { Text(stringResource(R.string.speech_tts_input)) },
                        minLines = 2,
                        maxLines = 5,
                        enabled = !state.isSynthesizing,
                        shape = RoundedCornerShape(14.dp),
                    )
                    Spacer(Modifier.height(8.dp))

                    if (state.ttsNumSpeakers > 1) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(stringResource(R.string.speech_speaker), style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                            Spacer(Modifier.width(10.dp))
                            OutlinedButton(
                                onClick = { vm.setSid(state.ttsSid - 1) },
                                enabled = state.ttsSid > 0 && !state.isSynthesizing,
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                                modifier = Modifier.height(34.dp),
                            ) { FernIcon(R.drawable.ic_remove, size = 16.dp, contentDescription = stringResource(R.string.speech_prev_speaker)) }
                            Text(
                                text = "${state.ttsSid + 1} / ${state.ttsNumSpeakers}",
                                style = MaterialTheme.typography.bodyMedium,
                                modifier = Modifier.padding(horizontal = 12.dp),
                            )
                            OutlinedButton(
                                onClick = { vm.setSid(state.ttsSid + 1) },
                                enabled = state.ttsSid < state.ttsNumSpeakers - 1 && !state.isSynthesizing,
                                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                                modifier = Modifier.height(34.dp),
                            ) { FernIcon(R.drawable.ic_add, size = 16.dp, contentDescription = stringResource(R.string.speech_next_speaker)) }
                        }
                        Spacer(Modifier.height(4.dp))
                    }

                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(
                            text = stringResource(R.string.speech_speed, String.format(Locale.US, "%.2f", state.ttsSpeed)),
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.width(78.dp),
                        )
                        Slider(
                            value = state.ttsSpeed,
                            onValueChange = vm::setSpeed,
                            valueRange = 0.5f..2.0f,
                            enabled = !state.isSynthesizing,
                            modifier = Modifier.weight(1f),
                        )
                    }

                    Spacer(Modifier.height(4.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                        Button(
                            onClick = { vm.synthesizeAndPlay() },
                            enabled = state.ttsLoaded && !state.isSynthesizing && state.ttsText.isNotBlank(),
                        ) {
                            if (state.isSynthesizing) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(16.dp),
                                    strokeWidth = 2.dp,
                                    color = MaterialTheme.colorScheme.onPrimary,
                                )
                                Spacer(Modifier.width(8.dp))
                                Text(stringResource(R.string.speech_synthesizing))
                            } else {
                                FernIcon(R.drawable.ic_volume, size = 18.dp)
                                Spacer(Modifier.width(6.dp))
                                Text(stringResource(R.string.speech_synthesize))
                            }
                        }
                        if (state.ttsWavPath != null && !state.isSynthesizing) {
                            OutlinedButton(onClick = vm::togglePlayback) {
                                FernIcon(if (state.isPlaying) R.drawable.ic_stop else R.drawable.ic_play, size = 16.dp)
                                Spacer(Modifier.width(6.dp))
                                Text(stringResource(if (state.isPlaying) R.string.speech_stop_playback else R.string.speech_play))
                            }
                        }
                    }

                    if (state.isPlaying || state.playbackDurMs > 0) {
                        Spacer(Modifier.height(8.dp))
                        val frac = if (state.playbackDurMs > 0) {
                            (state.playbackPosMs.toFloat() / state.playbackDurMs).coerceIn(0f, 1f)
                        } else {
                            0f
                        }
                        LinearProgressIndicator(
                            progress = { frac },
                            modifier = Modifier.fillMaxWidth().height(5.dp),
                            strokeCap = StrokeCap.Round,
                            color = MaterialTheme.colorScheme.tertiary,
                        )
                        Spacer(Modifier.height(3.dp))
                        Text(
                            text = String.format(
                                Locale.US,
                                "%d:%02d / %d:%02d",
                                state.playbackPosMs / 60000,
                                (state.playbackPosMs / 1000) % 60,
                                state.playbackDurMs / 60000,
                                (state.playbackDurMs / 1000) % 60,
                            ),
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }

                    if (state.ttsResultInfo.isNotEmpty()) {
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = state.ttsResultInfo,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    state.ttsError?.let { err ->
                        Spacer(Modifier.height(6.dp))
                        InlineError(text = err)
                    }
                }
            }
        }

        Text(
            text = stringResource(R.string.speech_footer),
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(horizontal = 22.dp, vertical = 12.dp),
        )
        Spacer(Modifier.height(20.dp))
    }
}

@Composable
private fun ModelSelectorRow(
    models: List<InstalledModel>,
    selectedId: String?,
    onSelect: (String) -> Unit,
) {
    val selected = models.firstOrNull { it.id == selectedId } ?: models.first()
    if (models.size > 1) {
        ModelPillsRow(
            models = models,
            selectedId = selected.id,
            enabled = true,
            onSelect = onSelect,
        )
        Spacer(Modifier.height(6.dp))
    }
    Text(
        text = stringResource(R.string.speech_model_line, selected.name, selected.sizeBytes.readableSize(), selected.sourceLabel),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
    )
}
