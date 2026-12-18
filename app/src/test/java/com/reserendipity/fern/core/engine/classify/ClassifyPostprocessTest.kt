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
        probs.forEach { assertFalse(it.isNaN()); assertTrue(it >= 0f && it <= 1f) }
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
}