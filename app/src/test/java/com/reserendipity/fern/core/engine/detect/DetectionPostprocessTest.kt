package com.reserendipity.fern.core.engine.detect

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** 校验目标检测后处理：COCO 类别映射、阈值过滤、排序与坐标裁剪。 */
class DetectionPostprocessTest {

    @Test
    fun coco_labels_follow_labelmap_id_minus_one() {
        val labels = DetectionPostprocess.COCO_LABELS
        assertEquals(90, labels.size)
        // 官方 mscoco_label_map 的 id - 1：person=0、dog=17、handbag=30、sports ball=36、cell phone=76
        assertEquals("person", labels[0])
        assertEquals("dog", labels[17])
        assertEquals("handbag", labels[30])
        assertEquals("sports ball", labels[36])
        assertEquals("cell phone", labels[76])
        assertEquals("toothbrush", labels[89])
        // 洞位（N/A 类别）不可见，直接给占位名
        assertEquals("类别 #12", labels[11])
        assertEquals("类别 #1000", DetectionPostprocess.labelFor(999, labels))
    }

    @Test
    fun pick_filters_by_threshold_and_sorts_by_score() {
        val boxes = floatArrayOf(
            0.10f, 0.20f, 0.50f, 0.60f, // 0.44
            0.00f, 0.00f, 1.00f, 1.00f, // 0.85
            0.30f, 0.30f, 0.40f, 0.40f, // 0.12（低于阈值）
        )
        val classes = floatArrayOf(17f, 0f, 32f)
        val scores = floatArrayOf(0.44f, 0.85f, 0.12f)

        val all = DetectionPostprocess.pick(boxes, classes, scores, count = 3, threshold = 0f)
        assertEquals(3, all.size)
        assertEquals("person", all[0].label)
        assertEquals(0.85f, all[0].score, 1e-6f)
        assertEquals("dog", all[1].label)

        val filtered = DetectionPostprocess.pick(boxes, classes, scores, count = 3, threshold = 0.3f)
        assertEquals(2, filtered.size)
        assertTrue(filtered.all { it.score >= 0.3f })

        val top1 = DetectionPostprocess.pick(boxes, classes, scores, count = 3, threshold = 0f, maxResults = 1)
        assertEquals(1, top1.size)
        assertEquals("person", top1[0].label)
    }

    @Test
    fun pick_clamps_boxes_and_skips_degenerate_ones() {
        val boxes = floatArrayOf(
            -0.20f, 0.10f, 1.30f, 0.90f,
            0.50f, 0.50f, 0.50f, 0.50f, // 宽高为 0，应丢弃
        )
        val classes = floatArrayOf(0f, 0f)
        val scores = floatArrayOf(0.9f, 0.8f)

        val out = DetectionPostprocess.pick(boxes, classes, scores, count = 2, threshold = 0f)
        assertEquals(1, out.size)
        assertEquals(0f, out[0].top, 1e-6f)
        assertEquals(1f, out[0].bottom, 1e-6f)
        assertEquals(0.1f, out[0].left, 1e-6f)
        assertEquals(0.9f, out[0].right, 1e-6f)

        // count 大于实际数组长度时按最短的那个截断，不越界
        val truncated = DetectionPostprocess.pick(boxes, classes, scores, count = 25, threshold = 0f)
        assertEquals(1, truncated.size)
    }

    @Test
    fun parse_labels_drops_placeholder_first_line() {
        val ninetyOne = buildString {
            appendLine("???")
            appendLine("person")
            appendLine("dog")
            repeat(88) { appendLine("cls$it") }
        }
        assertEquals(90, DetectionPostprocess.parseLabels(ninetyOne).size)
        assertEquals("person", DetectionPostprocess.parseLabels(ninetyOne).first())

        val plain = "person\nbicycle\n\ncar\n"
        assertEquals(listOf("person", "bicycle", "car"), DetectionPostprocess.parseLabels(plain))
    }
}