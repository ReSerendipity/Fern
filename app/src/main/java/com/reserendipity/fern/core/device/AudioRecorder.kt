package com.reserendipity.fern.core.device

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import androidx.core.content.ContextCompat
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * 16 kHz / 单声道 / PCM16 录音器，最长 60 秒。
 * 输出 float PCM（[-1,1]）直接喂给 SenseVoice。
 */
class AudioRecorder(private val context: Context) {

    @Volatile
    private var record: AudioRecord? = null

    @Volatile
    private var thread: Thread? = null

    private val pcm = ShortArray(MAX_SAMPLES)

    @Volatile private var count = 0

    @Volatile private var active = false

    /**
     * 录音线程读到的持久性错误（如麦克风被其他应用抢占 / 设备断开）；正常停止或取消时为 null。
     * stop() 之后可读取该字段：非空时 UI 应优先提示录音失败原因，而不是「录音太短」。
     */
    @Volatile
    var readError: String? = null
        private set

    private val _recording = MutableStateFlow(false)
    val recording: StateFlow<Boolean> = _recording.asStateFlow()

    private val _amplitude = MutableStateFlow(0f)
    val amplitude: StateFlow<Float> = _amplitude.asStateFlow()

    private val _elapsedMs = MutableStateFlow(0L)
    val elapsedMs: StateFlow<Long> = _elapsedMs.asStateFlow()

    private val _reachedLimit = MutableStateFlow(false)
    val reachedLimit: StateFlow<Boolean> = _reachedLimit.asStateFlow()

    /** 校验权限并开始录音；未授权或初始化失败会抛出异常。 */
    @SuppressLint("MissingPermission")
    fun start() {
        if (active) return
        val granted = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        if (!granted) throw SecurityException("未授予麦克风权限")

        val minBuf = AudioRecord.getMinBufferSize(SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        if (minBuf <= 0) throw IllegalStateException("设备不支持 16kHz 单声道录音")
        val bufSize = max(minBuf * 2, 4096)
        val rec = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufSize,
        )
        if (rec.state != AudioRecord.STATE_INITIALIZED) {
            rec.release()
            throw IllegalStateException("麦克风初始化失败")
        }

        count = 0
        readError = null
        _reachedLimit.value = false
        _amplitude.value = 0f
        _elapsedMs.value = 0L
        record = rec
        active = true
        _recording.value = true
        try {
            rec.startRecording()
        } catch (e: Exception) {
            active = false
            _recording.value = false
            record = null
            rec.release()
            throw e
        }
        thread = Thread({
            val raw = ShortArray(2048)
            try {
                while (active) {
                    val n = rec.read(raw, 0, raw.size)
                    if (n < 0) {
                        // 持久性错误（ERROR_DEAD_OBJECT=-6 / ERROR_INVALID_OPERATION=-3 等）：
                        // 继续读只会空转占满 CPU，记录原因后结束；正常停止时 stop() 已先把
                        // active 置 false，不会在此误报（F-07）
                        if (active) {
                            readError = when (n) {
                                AudioRecord.ERROR_INVALID_OPERATION -> "麦克风不可用（录音状态异常）"
                                AudioRecord.ERROR_DEAD_OBJECT -> "麦克风被其他应用占用或设备已断开"
                                AudioRecord.ERROR_BAD_VALUE -> "录音参数无效"
                                else -> "录音读取失败（错误码 $n）"
                            }
                        }
                        active = false
                        break
                    }
                    if (n == 0) {
                        // 偶发返回 0 字节：短暂让出 CPU，避免空转（F-07）
                        Thread.sleep(2)
                        continue
                    }
                    val remain = MAX_SAMPLES - count
                    if (remain > 0) {
                        val take = min(n, remain)
                        System.arraycopy(raw, 0, pcm, count, take)
                        count += take
                        if (count >= MAX_SAMPLES) {
                            _reachedLimit.value = true
                            active = false
                        }
                    } else {
                        _reachedLimit.value = true
                        active = false
                    }
                    var peak = 0
                    for (i in 0 until n) {
                        val a = abs(raw[i].toInt())
                        if (a > peak) peak = a
                    }
                    _amplitude.value = (peak / 32768f).coerceIn(0f, 1f)
                    _elapsedMs.value = count * 1000L / SAMPLE_RATE
                }
            } catch (_: Exception) {
                // 读取异常（设备被抢占等）：停止并保留已录部分
            } finally {
                _recording.value = false
                _amplitude.value = 0f
            }
        }, "fern-recorder").apply { start() }
    }

    /** 结束录音并返回 16 kHz float PCM；没有有效数据时返回空数组。 */
    fun stop(): FloatArray {
        val rec = record
        val t = thread
        active = false
        // 先 stop() 唤醒阻塞在 read() 上的采集线程，再短暂 join，最后才 release（F-03）：
        // 调用线程最多等待 200ms，不再出现原来「join 800ms 且先 join 后 stop」的阻塞
        if (rec != null) runCatching { rec.stop() }
        if (t != null && t !== Thread.currentThread()) runCatching { t.join(200) }
        if (rec != null) runCatching { rec.release() }
        record = null
        thread = null
        _recording.value = false
        _amplitude.value = 0f
        val n = count
        return FloatArray(n) { pcm[it] / 32768f }
    }

    /** 取消录音并丢弃数据。 */
    fun cancel() {
        stop()
        count = 0
        _elapsedMs.value = 0L
        _reachedLimit.value = false
    }

    companion object {
        const val SAMPLE_RATE = 16000
        const val MAX_SECONDS = 60
        const val MAX_SAMPLES = SAMPLE_RATE * MAX_SECONDS
    }
}
