package com.reserendipity.fern.core.engine.classify

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/** 纯 JVM 单元测试：图像分类共用的标签解析、softmax 与 Top-K。 */
class ClassifyPostprocessTest {

    @Test
    fun parseLabels_ignoresBlankLinesAndReplacesUnderscores() {
        val labels = ClassifyPostprocess.parseLabels("\n  tench \n\ngolden_retriever\n  \nlabrador_retriever\n")
        assertEquals(listOf("tench", "golden retriever", "labrador retriever"), labels)
    }

    @Test
    fun softmax_isStableAndSumsToOne() {
        val logits = floatArrayOf(1000f, 999f, -1000f, 0f)
        val probs = ClassifyPostprocess.softmax(logits)
        assertEquals(logits.size, probs.size)
        probs.forEach {
            assertFalse(it.isNaN())
            assertTrue(it >= 0f && it <= 1f)
        }
        assertEquals(1f, probs.sum(), 1e-4f)
        assertTrue(probs[0] > probs[1])
        assertTrue(abs(probs[0] - 0.7311f) < 1e-3f)
        assertEquals(0f, probs[2], 1e-12f)
        assertEquals(0f, ClassifyPostprocess.softmax(FloatArray(0)).size.toFloat(), 0f)
    }

    @Test
    fun topK_returnsSortedPredictionsAndFallsBackToClassIndex() {
        val logits = floatArrayOf(1f, 3f, 2f, 0f)
        val labels = listOf("class_a", "class_b") // 缺少后两个类别的标签
        val top = ClassifyPostprocess.topK(logits, labels, k = 3)
        assertEquals(listOf(1, 2, 0), top.map { it.index })
        assertEquals("class_b", top[0].label)
        assertEquals("类别 #3", top[1].label)
        assertEquals("class_a", top[2].label)
        assertTrue(top[0].probability > top[1].probability && top[1].probability > top[2].probability)
        assertTrue(abs(top[0].probability - 0.6439f) < 1e-3f)
        assertTrue(ClassifyPostprocess.topK(FloatArray(0), labels).isEmpty())
    }

    @Test
    fun looksLikeProbabilities_accepts_quantized_distribution_and_rejects_logits() {
        // MobileNetV4 int8 狗图实际反量化输出：总和 0.96875（量化舍入），应判定为概率分布
        assertTrue(ClassifyPostprocess.looksLikeProbabilities(floatArrayOf(0.9531f, 0.0039f, 0.0039f, 0.0039f, 0.0039f)))
        // 常见 logits（有负值、总和不接近 1）不能误判为概率
        assertFalse(ClassifyPostprocess.looksLikeProbabilities(floatArrayOf(6.2f, 1.1f, -2.3f, 0.4f)))
        assertFalse(ClassifyPostprocess.looksLikeProbabilities(floatArrayOf(-1f, -2f, -3f)))
        assertFalse(ClassifyPostprocess.looksLikeProbabilities(FloatArray(0)))
        assertFalse(ClassifyPostprocess.looksLikeProbabilities(floatArrayOf(Float.NaN, 0.5f)))
    }

    @Test
    fun topKFromProbabilities_ranks_without_extra_softmax_and_normalizes() {
        val raw = floatArrayOf(0.9531f, 0.0039f, 0.0039f, 0.0039f, 0.0039f, 0f)
        val labels = listOf("golden retriever", "b", "c", "d", "e", "f")
        val top = ClassifyPostprocess.topKFromProbabilities(raw, labels, k = 3)
        assertEquals(listOf(0, 1, 2), top.map { it.index })
        assertEquals("golden retriever", top[0].label)
        assertTrue(abs(top[0].probability - 0.9531f / 0.9687f) < 1e-3f)
        // 取全部类别时归一化后总和为 1
        val all = ClassifyPostprocess.topKFromProbabilities(raw, labels, k = 6)
        assertEquals(1f, all.sumOf { it.probability.toDouble() }.toFloat(), 1e-4f)
        // 概率全 0 时回退为均匀分布；缺失标签回退类别序号
        val uniform = ClassifyPostprocess.topKFromProbabilities(FloatArray(4), emptyList(), k = 2)
        assertEquals(listOf(0, 1), uniform.map { it.index })
        assertEquals(0.25f, uniform[0].probability, 1e-6f)
        assertEquals("类别 #1", uniform[0].label)
        assertTrue(ClassifyPostprocess.topKFromProbabilities(FloatArray(0), labels).isEmpty())
    }
}
