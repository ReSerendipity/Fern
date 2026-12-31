package com.reserendipity.fern.core.engine.speech

import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsVitsModelConfig
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** 一次离线语音识别的结果。 */
data class AsrResult(
    val text: String,
    val lang: String,
    val emotion: String,
    val event: String,
    val isAsr: Boolean,
    val elapsedMs: Long,
)

/** 一次语音合成的结果（WAV 文件已写到缓存目录）。 */
data class TtsResult(
    val wavFile: File,
    val sampleRate: Int,
    val sampleCount: Int,
    val elapsedMs: Long,
) {
    val durationMs: Long get() = if (sampleRate > 0) sampleCount * 1000L / sampleRate else 0L
}

/**
 * 基于 sherpa-onnx（自编译 JNI：libsherpa-onnx-jni.so）的离线语音引擎。
 *  - ASR：SenseVoice-Small（model.int8.onnx + tokens.txt）
 *  - TTS：MeloTTS 中英 TTS（model.int8.onnx / model.onnx + tokens.txt + lexicon.txt + *.fst）
 * 所有方法都会做阻塞式原生调用，请务必在 Dispatchers.IO 上调用。
 */
class SpeechEngine {

    // isAsrLoaded / isTtsLoaded 会在 UI 线程读取，必须可见
    @Volatile
    private var recognizer: OfflineRecognizer? = null
    private var recognizerDir: String? = null

    @Volatile
    private var tts: OfflineTts? = null
    private var ttsDir: String? = null

    val isAsrLoaded: Boolean get() = recognizer != null
    val isTtsLoaded: Boolean get() = tts != null

    // ------------------------------------------------------------------ ASR

    @Synchronized
    fun loadAsr(modelDir: File, numThreads: Int = 2): Result<Unit> = runCatching {
        val model = File(modelDir, "model.int8.onnx")
        val tokens = File(modelDir, "tokens.txt")
        require(model.exists() && model.length() > 0) { "缺少 ASR 模型文件 model.int8.onnx" }
        require(tokens.exists() && tokens.length() > 0) { "缺少 ASR 词表文件 tokens.txt" }
        if (recognizer != null && recognizerDir == modelDir.absolutePath) return@runCatching

        releaseAsrLocked()
        val config = OfflineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = 16000, featureDim = 80),
            modelConfig = OfflineModelConfig(
                senseVoice = OfflineSenseVoiceModelConfig(
                    model = model.absolutePath,
                    language = "auto",
                    useInverseTextNormalization = true,
                ),
                tokens = tokens.absolutePath,
                numThreads = numThreads,
                debug = false,
                provider = "cpu",
            ),
            decodingMethod = "greedy_search",
        )
        recognizer = OfflineRecognizer(assetManager = null, config = config)
        recognizerDir = modelDir.absolutePath
    }

    @Synchronized
    fun releaseAsr() {
        releaseAsrLocked()
    }

    private fun releaseAsrLocked() {
        val r = recognizer
        recognizer = null
        recognizerDir = null
        r?.let { runCatching { it.release() } }
    }

    /**
     * 离线转写：[samples] 为单声道 float PCM，取值 [-1, 1]，采样率必须为 16 kHz。
     */
    @Synchronized
    fun transcribe(samples: FloatArray, sampleRate: Int = 16000): AsrResult {
        val rec = recognizer ?: throw IllegalStateException("ASR 模型未加载")
        require(samples.isNotEmpty()) { "录音为空" }
        val start = System.currentTimeMillis()
        val stream = rec.createStream()
        try {
            stream.acceptWaveform(samples, sampleRate)
            rec.decode(stream)
            val result = rec.getResult(stream)
            val elapsed = System.currentTimeMillis() - start
            val rawText = stripTags(result.text)
            return AsrResult(
                text = if (isPunctuationOnly(rawText)) "" else rawText,
                lang = stripTags(result.lang),
                emotion = stripTags(result.emotion),
                event = stripTags(result.event),
                isAsr = true,
                elapsedMs = elapsed,
            )
        } finally {
            // 解码/取结果抛错时也必须释放原生 stream，否则每次失败泄漏一块原生内存（F-04）
            runCatching { stream.release() }
        }
    }

    // ------------------------------------------------------------------ TTS

    @Synchronized
    fun loadTts(modelDir: File, numThreads: Int = 2): Result<Unit> = runCatching {
        // 优先 int8 导出（内置 MeloTTS 为 model.int8.onnx），兼容 fp32 的 model.onnx
        val model = listOf("model.int8.onnx", "model.onnx")
            .map { File(modelDir, it) }
            .firstOrNull { it.exists() && it.length() > 0 }
        val tokens = File(modelDir, "tokens.txt")
        val lexicon = File(modelDir, "lexicon.txt")
        require(model != null) { "缺少 TTS 模型文件 model.int8.onnx / model.onnx" }
        require(tokens.exists()) { "缺少 TTS tokens.txt" }
        require(lexicon.exists()) { "缺少 TTS lexicon.txt" }
        if (tts != null && ttsDir == modelDir.absolutePath) return@runCatching

        releaseTtsLocked()
        val fstNames = listOf("phone.fst", "date.fst", "number.fst", "new_heteronym.fst")
        val ruleFsts = fstNames.map { File(modelDir, it) }.filter { it.exists() }.joinToString(",") { it.absolutePath }

        val config = OfflineTtsConfig(
            model = OfflineTtsModelConfig(
                vits = OfflineTtsVitsModelConfig(
                    model = model.absolutePath,
                    lexicon = lexicon.absolutePath,
                    tokens = tokens.absolutePath,
                ),
                numThreads = numThreads,
                debug = false,
                provider = "cpu",
            ),
            ruleFsts = ruleFsts,
            maxNumSentences = 1,
        )
        tts = OfflineTts(assetManager = null, config = config)
        ttsDir = modelDir.absolutePath
    }

    @Synchronized
    fun releaseTts() {
        releaseTtsLocked()
    }

    private fun releaseTtsLocked() {
        val t = tts
        tts = null
        ttsDir = null
        t?.let { runCatching { it.free() } }
    }

    @Synchronized
    fun ttsNumSpeakers(): Int = tts?.numSpeakers() ?: 0

    @Synchronized
    fun ttsSampleRate(): Int = tts?.sampleRate() ?: 0

    /**
     * 离线合成：生成 [text] 对应的语音并写入 [outWav]（16-bit PCM 单声道 WAV）。
     */
    @Synchronized
    fun synthesize(text: String, sid: Int, speed: Float, outWav: File): TtsResult {
        val engine = tts ?: throw IllegalStateException("TTS 模型未加载")
        val clean = text.trim()
        require(clean.isNotEmpty()) { "朗读文本为空" }
        val start = System.currentTimeMillis()
        val safeSpeed = speed.coerceIn(0.5f, 2.0f)
        // 说话人编号必须落在模型声明的范围内，否则 sherpa-onnx JNI 层直接越界（F-17）
        val speakers = runCatching { engine.numSpeakers() }.getOrDefault(0)
        require(speakers <= 0 || sid in 0 until speakers) {
            "说话人编号超出范围：$sid（模型共 $speakers 个说话人）"
        }
        val audio = engine.generate(clean, sid, safeSpeed)
        val elapsed = System.currentTimeMillis() - start
        outWav.parentFile?.mkdirs()
        writeWavPcm16(outWav, audio.samples, audio.sampleRate)
        return TtsResult(
            wavFile = outWav,
            sampleRate = audio.sampleRate,
            sampleCount = audio.samples.size,
            elapsedMs = elapsed,
        )
    }

    @Synchronized
    fun releaseAll() {
        releaseAsrLocked()
        releaseTtsLocked()
    }

    /** 模型被删除时按目录匹配释放：只释放由 [modelDir] 加载的识别/合成引擎。 */
    @Synchronized
    fun releaseIfLoaded(modelDir: String) {
        if (recognizerDir == modelDir) releaseAsrLocked()
        if (ttsDir == modelDir) releaseTtsLocked()
    }

    companion object {
        /** SenseVoice 在无语音/未知时会返回 <|nospeech|>、<|EMO_UNKNOWN|>、<|Event_UNK|> 这类特殊标记 */
        private val TAG_REGEX = Regex("<\\|[^|]*\\|>")

        fun stripTags(s: String): String = s.replace(TAG_REGEX, "").trim()

        private fun isPunctuationOnly(s: String): Boolean =
            s.isEmpty() || s.all { it.isWhitespace() || it in "·.。、，,!！?？…-—~" }

        /** 将 [-1,1] float 采样写成 16-bit PCM 单声道 WAV。 */
        fun writeWavPcm16(file: File, samples: FloatArray, sampleRate: Int) {
            val dataLen = samples.size * 2
            val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            header.put("RIFF".toByteArray(Charsets.US_ASCII))
            header.putInt(36 + dataLen)
            header.put("WAVE".toByteArray(Charsets.US_ASCII))
            header.put("fmt ".toByteArray(Charsets.US_ASCII))
            header.putInt(16)
            header.putShort(1) // PCM
            header.putShort(1) // mono
            header.putInt(sampleRate)
            header.putInt(sampleRate * 2) // byte rate
            header.putShort(2) // block align
            header.putShort(16) // bits per sample
            header.put("data".toByteArray(Charsets.US_ASCII))
            header.putInt(dataLen)

            file.outputStream().buffered().use { out ->
                out.write(header.array())
                val buf = ByteArray(16 * 1024)
                var bi = 0
                for (s in samples) {
                    val v = (s.coerceIn(-1f, 1f) * 32767f).toInt()
                    buf[bi++] = (v and 0xFF).toByte()
                    buf[bi++] = ((v shr 8) and 0xFF).toByte()
                    if (bi >= buf.size) {
                        out.write(buf, 0, bi)
                        bi = 0
                    }
                }
                if (bi > 0) out.write(buf, 0, bi)
            }
        }
    }
}
