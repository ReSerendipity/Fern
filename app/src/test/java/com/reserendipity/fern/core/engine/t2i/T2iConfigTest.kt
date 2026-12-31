package com.reserendipity.fern.core.engine.t2i

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** 校验内置文生图参数：步数 / CFG / 种子 / 尺寸白名单与默认 LCM 配置。 */
class T2iConfigTest {

    @Test
    fun defaults_are_valid_and_within_ranges() {
        assertTrue(T2iConfig.STEPS_DEFAULT in T2iConfig.STEPS_MIN..T2iConfig.STEPS_MAX)
        assertTrue(T2iConfig.CFG_DEFAULT in T2iConfig.CFG_MIN..T2iConfig.CFG_MAX)
        assertEquals(T2iConfig.CFG_DEFAULT, T2iConfig.clampCfg(T2iConfig.CFG_DEFAULT), 0f)
        assertTrue(T2iConfig.isSupportedSize(T2iConfig.DEFAULT_SIZE.width, T2iConfig.DEFAULT_SIZE.height))
        assertEquals(512, T2iConfig.DEFAULT_SIZE.width)
        assertEquals(512, T2iConfig.DEFAULT_SIZE.height)
        assertEquals("euler_a", T2iConfig.SAMPLE_METHOD)
        assertEquals("discrete", T2iConfig.SCHEDULER)
        assertTrue(T2iConfig.ENGINE_NAME.contains("stable-diffusion.cpp"))
    }

    @Test
    fun steps_are_clamped_to_supported_range() {
        assertEquals(T2iConfig.STEPS_MIN, T2iConfig.clampSteps(-5))
        assertEquals(T2iConfig.STEPS_MIN, T2iConfig.clampSteps(0))
        assertEquals(4, T2iConfig.clampSteps(4))
        assertEquals(T2iConfig.STEPS_MAX, T2iConfig.clampSteps(99))
    }

    @Test
    fun cfg_is_clamped_and_aligned_to_step() {
        assertEquals(T2iConfig.CFG_MIN, T2iConfig.clampCfg(0.1f), 0f)
        assertEquals(T2iConfig.CFG_MIN, T2iConfig.clampCfg(-3f), 0f)
        assertEquals(1.5f, T2iConfig.clampCfg(1.5f), 0f)
        assertEquals(2.0f, T2iConfig.clampCfg(1.8f), 0f)
        assertEquals(1.5f, T2iConfig.clampCfg(1.7f), 0f)
        assertEquals(T2iConfig.CFG_MAX, T2iConfig.clampCfg(99f), 0f)
        // 多次步进不累积浮点误差
        var cfg = T2iConfig.CFG_DEFAULT
        repeat(5) { cfg = T2iConfig.clampCfg(cfg + T2iConfig.CFG_STEP) }
        assertEquals(T2iConfig.CFG_MAX, cfg, 0f)
        repeat(6) { cfg = T2iConfig.clampCfg(cfg - T2iConfig.CFG_STEP) }
        assertEquals(T2iConfig.CFG_MIN, cfg, 0f)
    }

    @Test
    fun seed_parsing_handles_random_fixed_and_invalid() {
        assertEquals(T2iConfig.SeedParse.Random, T2iConfig.parseSeed(""))
        assertEquals(T2iConfig.SeedParse.Random, T2iConfig.parseSeed("   "))
        assertEquals(T2iConfig.SeedParse.Fixed(0L), T2iConfig.parseSeed("0"))
        assertEquals(T2iConfig.SeedParse.Fixed(42L), T2iConfig.parseSeed(" 42 "))
        assertEquals(T2iConfig.SeedParse.Fixed(T2iConfig.MAX_SEED), T2iConfig.parseSeed("2147483647"))
        assertEquals(T2iConfig.SeedParse.Invalid, T2iConfig.parseSeed("2147483648"))
        assertEquals(T2iConfig.SeedParse.Invalid, T2iConfig.parseSeed("9999999999"))
        assertEquals(T2iConfig.SeedParse.Invalid, T2iConfig.parseSeed("abc"))
        assertEquals(T2iConfig.SeedParse.Invalid, T2iConfig.parseSeed("-1"))
    }

    @Test
    fun size_presets_are_unique_and_whitelisted() {
        assertTrue(T2iConfig.SIZE_PRESETS.isNotEmpty())
        assertEquals(T2iConfig.SIZE_PRESETS.size, T2iConfig.SIZE_PRESETS.map { it.label }.toSet().size)
        assertEquals(T2iConfig.SIZE_PRESETS.size, T2iConfig.SIZE_PRESETS.map { it.width to it.height }.toSet().size)
        T2iConfig.SIZE_PRESETS.forEach { p ->
            assertTrue(p.width >= 256 && p.height >= 256)
            assertTrue(p.width % 64 == 0 && p.height % 64 == 0)
            assertTrue(T2iConfig.isSupportedSize(p.width, p.height))
        }
        assertFalse(T2iConfig.isSupportedSize(1024, 1024))
        assertFalse(T2iConfig.isSupportedSize(512, 513))
        assertFalse(T2iConfig.isSupportedSize(0, 0))
    }

    @Test
    fun friendly_error_messages_are_actionable() {
        assertTrue(T2iConfig.friendlyErrorMessage(OutOfMemoryError("oom")).contains("内存不足"))
        assertEquals(
            "生成失败：提示词不能为空",
            T2iConfig.friendlyErrorMessage(IllegalStateException("提示词不能为空")),
        )
        assertEquals(
            "加载模型失败：可用内存不足",
            T2iConfig.friendlyErrorMessage(IllegalStateException("可用内存不足"), action = "加载模型失败"),
        )
        assertTrue(T2iConfig.seedErrorText().contains(T2iConfig.MAX_SEED.toString()))
    }
}
