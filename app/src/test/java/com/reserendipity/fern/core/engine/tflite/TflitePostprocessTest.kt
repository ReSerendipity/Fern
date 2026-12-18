package com.reserendipity.fern.core.engine.tflite

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** 纯 JVM 单元测试：TFLite 分类后处理（标签解析 / softmax / Top-K）。 */
class TflitePostprocessTest {

    @Test
    fun parse_labels_ignores_blank_lines_and_normalizes_underscores() {
        val labels = TflitePostprocess.parseLabels("tench\n\ngreat_white_shark\n  hammerhead  \n")
        assertEquals(listOf("tench", "great white shark", "hammerhead"), labels)
    }

    @Test
    fun softmax_is_stable_and_sums_to_one() {
        val probs = TflitePostprocess.softmax(floatArrayOf(1f, 3f, 2f))
        assertEquals(3, probs.size)
        assertEquals(1f, probs.sum(), 1e-5f)
        assertTrue(probs[1] > probs[2] && probs[2] > probs[0])

        // 大数值 logits 不应产生 NaN / Infinity
        val large = TflitePostprocess.softmax(floatArrayOf(1000f, 1001f, 999f))
        assertEquals(1f, large.sum(), 1e-5f)
        assertTrue(large.none { it.isNaN() || it.isInfinite() })
    }

    @Test
    fun topk_orders_by_probability_and_fills_missing_labels() {
        val logits = floatArrayOf(0.2f, 4.0f, 1.5f, 3.0f, -1f)
        val labels = listOf("cat", "dog")
        val top = TflitePostprocess.topK(logits, labels, k = 3)
        assertEquals(listOf(1, 3, 2), top.map { it.index })
        assertEquals("dog", top[0].label)
        assertEquals("类别 #4", top[1].label)
        assertEquals("类别 #3", top[2].label)
        assertTrue(top[0].probability > 0.6f && top[0].probability <= 1f)
        assertTrue(top[0].probability > top[1].probability && top[1].probability > top[2].probability)
    }
}