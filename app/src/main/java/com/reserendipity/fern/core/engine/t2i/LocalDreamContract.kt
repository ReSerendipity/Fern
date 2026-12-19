package com.reserendipity.fern.core.engine.t2i

import org.json.JSONObject
import java.util.Base64

/** Local Dream 本机 HTTP 服务（127.0.0.1:8081）的固定参数与限制。 */
object LocalDreamConfig {
    const val HOST = "127.0.0.1"
    const val PORT = 8081
    const val BASE_URL = "http://$HOST:$PORT"
    const val GENERATE_PATH = "/generate"
    const val HEALTH_PATH = "/health"

    /** ColorOS 等系统会把后台本地服务整组冻结，页面与错误提示共用这段操作指引。 */
    const val BACKGROUND_FREEZE_HINT =
        "实测部分系统（如 ColorOS）会在 Local Dream 切到后台约 6 秒后冻结其本机服务：请到系统「应用详情 → 耗电管理 → 完全允许后台行为」，或用分屏/悬浮窗保持 Local Dream 可见。"

    const val STEPS_MIN = 1
    const val STEPS_MAX = 50
    const val CFG_MIN = 1f
    const val CFG_MAX = 15f
    const val CFG_STEP = 0.5f
    const val MAX_SEED = 0xFFFF_FFFFL

    /**
     * 当前外接页面面向 Local Dream 的 SD1.5 / QNN NPU 模型（如 anythingv5npu）。
     * 这类模型按固定 512×512 导出；实测向 /generate 传 512×768 会返回 200 与 512×768 PNG，
     * 但图像内容是噪声，因此 UI 仅开放 512×512。协议校验仍接受 64–2048 的其他合法尺寸，便于后续适配其他模型。
     */
    val SIZE_PRESETS = listOf(
        T2iSize(512, 512),
    )

    const val SIZE_NOTE =
        "输出尺寸（当前 SD1.5 NPU 模型如 anythingv5npu 固定 512×512；实测传其他尺寸会返回成功但图像为噪声，暂仅开放 512×512）"
}

data class T2iSize(val width: Int, val height: Int) {
    val label: String get() = "${width}×${height}"
}

/** Local Dream `/generate` 的调度器取值（与官方 HTTP API 文档一致）。 */
enum class T2iScheduler(val id: String, val label: String) {
    DPM_KARRAS("dpm_karras", "DPM++ 2M Karras"),
    DPM("dpm", "DPM++ 2M"),
    EULER_A("euler_a", "Euler A"),
    EULER("euler", "Euler"),
    LCM("lcm", "LCM"),
}

data class T2iRequest(
    val prompt: String,
    val negativePrompt: String = "",
    val steps: Int = 20,
    val cfg: Float = 7f,
    val seed: Long? = null,
    val width: Int = 512,
    val height: Int = 512,
    val scheduler: T2iScheduler = T2iScheduler.DPM_KARRAS,
) {
    /** 返回中文校验错误；合法时返回 null。 */
    fun validate(): String? = when {
        prompt.isBlank() -> "请输入提示词"
        steps !in LocalDreamConfig.STEPS_MIN..LocalDreamConfig.STEPS_MAX ->
            "采样步数需在 ${LocalDreamConfig.STEPS_MIN}–${LocalDreamConfig.STEPS_MAX} 之间"
        cfg.isNaN() || cfg !in LocalDreamConfig.CFG_MIN..LocalDreamConfig.CFG_MAX ->
            "CFG 需在 ${LocalDreamConfig.CFG_MIN}–${LocalDreamConfig.CFG_MAX} 之间"
        seed != null && seed !in 0L..LocalDreamConfig.MAX_SEED ->
            "随机种子需为 0–${LocalDreamConfig.MAX_SEED} 的整数，留空则随机"
        width !in 64..2048 || height !in 64..2048 || width % 8 != 0 || height % 8 != 0 ->
            "输出尺寸需在 64–2048 之间且为 8 的倍数"
        else -> null
    }

    fun toJson(): JSONObject = JSONObject().apply {
        put("prompt", prompt)
        put("negative_prompt", negativePrompt)
        put("steps", steps)
        put("cfg", cfg.toDouble())
        seed?.let { put("seed", it) }
        put("scheduler", scheduler.id)
        put("width", width)
        put("height", height)
    }
}

/** Local Dream 返回的原始 RGB 图像（`complete.image` 是 base64 编码的字节，不是 PNG）。 */
class RgbImage(
    val width: Int,
    val height: Int,
    val channels: Int,
    val rgb: ByteArray,
) {
    init {
        require(width > 0 && height > 0) { "图像尺寸无效：${width}×${height}" }
        require(channels == 3) { "仅支持 3 通道 RGB 图像（实际 $channels）" }
        val expected = width.toLong() * height.toLong() * channels.toLong()
        require(rgb.size.toLong() == expected) {
            "RGB 字节数不匹配：期望 $expected，实际 ${rgb.size}"
        }
    }

    /** 转成 Android `Bitmap.Config.ARGB_8888` 所需的像素数组（不透明）。 */
    fun toArgbIntArray(): IntArray {
        val pixels = IntArray(width * height)
        var src = 0
        var dst = 0
        while (src < rgb.size) {
            val r = rgb[src].toInt() and 0xFF
            val g = rgb[src + 1].toInt() and 0xFF
            val b = rgb[src + 2].toInt() and 0xFF
            pixels[dst++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            src += 3
        }
        return pixels
    }

    companion object {
        fun fromBase64(width: Int, height: Int, channels: Int, base64: String): RgbImage {
            require(base64.isNotBlank()) { "图像 base64 为空" }
            val bytes = try {
                Base64.getDecoder().decode(base64.trim())
            } catch (e: IllegalArgumentException) {
                throw IllegalArgumentException("图像 base64 解码失败", e)
            }
            return RgbImage(width, height, channels, bytes)
        }
    }
}

data class T2iResult(
    val image: RgbImage,
    val seed: Long?,
    val generationTimeMs: Long?,
    val firstStepTimeMs: Long?,
)

sealed interface T2iEvent {
    data class Progress(val step: Int, val totalSteps: Int) : T2iEvent
    data class Complete(val result: T2iResult) : T2iEvent
    data class Error(val message: String) : T2iEvent
    data class Unknown(val type: String) : T2iEvent
}

sealed interface T2iConnectionResult {
    /** 只要 127.0.0.1:8081 返回了任意 HTTP 响应（含 404），就说明服务已经启动。 */
    data class Connected(val httpCode: Int) : T2iConnectionResult
    data class Unavailable(val reason: String) : T2iConnectionResult
}

open class LocalDreamException(message: String, cause: Throwable? = null) : Exception(message, cause)

class LocalDreamConnectionException(message: String, cause: Throwable? = null) : LocalDreamException(message, cause)

/**
 * 解析 Local Dream `/generate` 的 SSE 流。
 * 逐行喂入 [feedLine]，遇到空行或结束 [finish] 时分发事件；纯 Kotlin，无 Android 依赖，便于 JVM 单测。
 */
class LocalDreamSseParser {
    private var eventName: String? = null
    private val dataLines = mutableListOf<String>()

    fun feedLine(rawLine: String): List<T2iEvent> {
        val line = rawLine.trimEnd('\r')
        if (line.isEmpty()) return dispatch()
        if (line.startsWith(":")) return emptyList()
        val colon = line.indexOf(':')
        val field = if (colon >= 0) line.substring(0, colon) else line
        var value = if (colon >= 0) line.substring(colon + 1) else ""
        if (value.startsWith(" ")) value = value.substring(1)
        return when (field) {
            "event" -> {
                eventName = value.trim()
                emptyList()
            }
            "data" -> {
                dataLines.add(value)
                emptyList()
            }
            else -> emptyList()
        }
    }

    fun finish(): List<T2iEvent> = dispatch()

    private fun dispatch(): List<T2iEvent> {
        if (dataLines.isEmpty()) {
            eventName = null
            return emptyList()
        }
        val payload = dataLines.joinToString("\n")
        val event = eventName
        dataLines.clear()
        eventName = null
        if (payload.isBlank()) return emptyList()
        val json = try {
            JSONObject(payload)
        } catch (t: Throwable) {
            return listOf(T2iEvent.Error("无法解析 Local Dream 事件：${payload.take(160)}"))
        }
        val type = json.optString("type").trim().ifBlank { event.orEmpty().trim() }
        return listOf(parseTypedEvent(type, json))
    }

    private fun parseTypedEvent(type: String, json: JSONObject): T2iEvent = when (type) {
        "progress" -> T2iEvent.Progress(
            step = json.optInt("step", 0).coerceAtLeast(0),
            totalSteps = json.optInt("total_steps", json.optInt("totalSteps", 0)).coerceAtLeast(0),
        )
        "complete" -> parseComplete(json)
        "error" -> T2iEvent.Error(extractErrorMessage(json) ?: "Local Dream 返回未知错误")
        else -> T2iEvent.Unknown(type)
    }

    private fun parseComplete(json: JSONObject): T2iEvent = try {
        val width = json.optInt("width", 0)
        val height = json.optInt("height", 0)
        val channels = json.optInt("channels", 3)
        val base64 = json.optString("image", "")
        val image = RgbImage.fromBase64(width, height, channels, base64)
        T2iEvent.Complete(
            T2iResult(
                image = image,
                seed = json.optNullableLong("seed"),
                generationTimeMs = json.optNullableLong("generation_time_ms"),
                firstStepTimeMs = json.optNullableLong("first_step_time_ms"),
            )
        )
    } catch (t: Throwable) {
        T2iEvent.Error("完成事件无效：${t.message ?: t.javaClass.simpleName}")
    }

    private fun JSONObject.optNullableLong(name: String): Long? = when (val value = opt(name)) {
        null, JSONObject.NULL -> null
        is Number -> value.toLong()
        is String -> value.toLongOrNull()
        else -> null
    }
}

/** 从错误 JSON 中提取可读消息（兼容 `message`、`error.message`、`error` 字符串与 `detail`）。 */
fun extractErrorMessage(json: JSONObject): String? {
    (json.opt("message") as? String)?.trim()?.takeIf { it.isNotEmpty() }?.let { return it }
    when (val error = json.opt("error")) {
        is JSONObject -> (error.opt("message") as? String)?.trim()?.takeIf { it.isNotEmpty() }?.let { return it }
        is String -> error.trim().takeIf { it.isNotEmpty() }?.let { return it }
        else -> Unit
    }
    (json.opt("detail") as? String)?.trim()?.takeIf { it.isNotEmpty() }?.let { return it }
    return null
}