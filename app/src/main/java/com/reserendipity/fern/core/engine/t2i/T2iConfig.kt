package com.reserendipity.fern.core.engine.t2i

/**
 * Fern 内置文生图（stable-diffusion.cpp · CPU）的固定参数与纯函数校验。
 * 模型为 LCM 蒸馏的 SD1.5 GGUF（DreamShaper 8 LCM Q4_0）：4 步即可出图，CFG 用 1.0–2.0 附近。
 * 采样器/调度器固定 euler_a + discrete（与 sd.cpp 对 SD1.5 GGUF 的默认解析一致）。
 */
object T2iConfig {
    const val ENGINE_NAME = "stable-diffusion.cpp 0.4.7"
    const val SAMPLE_METHOD = "euler_a"
    const val SCHEDULER = "discrete"

    const val STEPS_MIN = 2
    const val STEPS_MAX = 12
    const val STEPS_DEFAULT = 4

    const val CFG_MIN = 1.0f
    const val CFG_MAX = 4.0f
    const val CFG_STEP = 0.5f
    const val CFG_DEFAULT = 1.5f

    /** 种子范围 0..2^31-1；留空表示随机。 */
    const val MAX_SEED = 2_147_483_647L

    data class SizePreset(val label: String, val width: Int, val height: Int, val hint: String)

    /** SD1.5 原生 512×512 质量最稳；更大尺寸面积翻倍、耗时明显增加，且可能出现构图重复。 */
    val SIZE_PRESETS = listOf(
        SizePreset("512×512", 512, 512, "原生分辨率 · 推荐"),
        SizePreset("512×768", 512, 768, "竖图 · 约 1.5 倍耗时"),
        SizePreset("768×512", 768, 512, "横图 · 约 1.5 倍耗时"),
        SizePreset("768×768", 768, 768, "方图 · 约 2.25 倍耗时"),
    )

    val DEFAULT_SIZE: SizePreset = SIZE_PRESETS.first()

    fun isSupportedSize(width: Int, height: Int): Boolean =
        SIZE_PRESETS.any { it.width == width && it.height == height }

    fun clampSteps(value: Int): Int = value.coerceIn(STEPS_MIN, STEPS_MAX)

    /** 夹到 [CFG_MIN, CFG_MAX] 后按 [CFG_STEP] 对齐，避免浮点累计误差。 */
    fun clampCfg(value: Float): Float {
        val clamped = value.coerceIn(CFG_MIN, CFG_MAX)
        val steps = Math.round((clamped - CFG_MIN) / CFG_STEP)
        return CFG_MIN + steps * CFG_STEP
    }

    /**
     * 解析种子输入框：
     *  - 空白 → [SeedParse.Random]（随机）
     *  - 0..[MAX_SEED] 的十进制整数 → [SeedParse.Fixed]
     *  - 其他 → [SeedParse.Invalid]
     */
    sealed interface SeedParse {
        data object Random : SeedParse
        data class Fixed(val seed: Long) : SeedParse
        data object Invalid : SeedParse
    }

    fun parseSeed(text: String): SeedParse {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return SeedParse.Random
        val value = trimmed.toLongOrNull() ?: return SeedParse.Invalid
        return if (value in 0L..MAX_SEED) SeedParse.Fixed(value) else SeedParse.Invalid
    }

    fun seedErrorText(): String = "随机种子需为 0–$MAX_SEED 的整数，留空则随机"

    /** 失败时的中文提示映射（OOM 单独给出可操作建议）；[action] 为前缀，如「生成失败」「加载失败」。 */
    fun friendlyErrorMessage(t: Throwable, action: String = "生成失败"): String = when (t) {
        is OutOfMemoryError -> "内存不足：请关闭后台应用后重试"
        is IllegalStateException -> t.message?.takeIf { it.isNotBlank() }?.let { "$action：$it" } ?: action
        else -> "$action：${t.message ?: t.javaClass.simpleName}"
    }
}
