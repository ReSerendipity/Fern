package com.reserendipity.fern.core.engine.detect

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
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
            -0.20f,
            0.10f,
            1.30f,
            0.90f,
            0.50f,
            0.50f,
            0.50f,
            0.50f, // 宽高为 0，应丢弃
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

    @Test
    fun iou_computes_overlap_and_handles_degenerate_cases() {
        val a = box(17, "dog", 0.9f, 0.10f, 0.10f, 0.50f, 0.50f)
        val identical = box(17, "dog", 0.8f, 0.10f, 0.10f, 0.50f, 0.50f)
        val halfShift = box(17, "dog", 0.8f, 0.30f, 0.10f, 0.70f, 0.50f) // 交集 0.2×0.4=0.08，并集 0.16+0.16-0.08=0.24 → 1/3
        val disjoint = box(0, "person", 0.7f, 0.60f, 0.60f, 0.90f, 0.90f)
        assertEquals(1f, DetectionPostprocess.iou(a, identical), 1e-6f)
        assertEquals(1f / 3f, DetectionPostprocess.iou(a, halfShift), 1e-4f)
        assertEquals(0f, DetectionPostprocess.iou(a, disjoint), 1e-6f)
    }

    @Test
    fun nms_keeps_top_scoring_boxes_and_suppresses_overlaps() {
        val top = box(17, "dog", 0.90f, 0.10f, 0.10f, 0.50f, 0.50f)
        val dup = box(17, "dog", 0.80f, 0.12f, 0.12f, 0.52f, 0.52f) // 与 top 高度重叠
        val crossClass = box(0, "person", 0.85f, 0.11f, 0.11f, 0.51f, 0.51f) // 与 top 几乎重合但类别不同
        val disjoint = box(0, "person", 0.70f, 0.60f, 0.60f, 0.90f, 0.90f)
        val smallInside = box(17, "dog", 0.60f, 0.20f, 0.20f, 0.40f, 0.40f) // IoU = 0.04/0.16 = 0.25 < 0.45，保留
        val all = listOf(dup, disjoint, top, smallInside)

        // 默认类别无关：高分 top 把 dup 与 crossClass 合并掉
        val classAgnostic = DetectionPostprocess.nms(all, iouThreshold = 0.45f)
        assertEquals(listOf(0.90f, 0.70f, 0.60f), classAgnostic.map { it.score })

        // 类别敏感：跨类别的重叠框保留
        val classAware = DetectionPostprocess.nms(listOf(top, crossClass, disjoint), iouThreshold = 0.45f, classAware = true)
        assertEquals(listOf(0.90f, 0.85f, 0.70f), classAware.map { it.score })

        // maxResults 在 NMS 之后截断
        assertEquals(listOf(0.90f), DetectionPostprocess.nms(all, maxResults = 1).map { it.score })
        assertTrue(DetectionPostprocess.nms(emptyList()).isEmpty())
    }

    @Test
    fun pickDetailed_merges_duplicate_boxes_and_reports_dropped() {
        val boxes = floatArrayOf(
            0.10f, 0.10f, 0.50f, 0.50f, // 0.80 dog
            0.11f, 0.11f, 0.51f, 0.51f, // 0.75 dog（与上一个几乎重合，应被 NMS 合并）
            0.60f, 0.60f, 0.90f, 0.90f, // 0.60 person
        )
        val classes = floatArrayOf(17f, 17f, 0f)
        val scores = floatArrayOf(0.80f, 0.75f, 0.60f)

        val outcome = DetectionPostprocess.pickDetailed(boxes, classes, scores, count = 3, threshold = 0f)
        assertEquals(2, outcome.objects.size)
        assertEquals(1, outcome.nmsDropped)
        assertEquals(0.80f, outcome.objects[0].score, 1e-6f)
        assertEquals("dog", outcome.objects[0].label)
        assertEquals("person", outcome.objects[1].label)
        // 保持原签名的 pick 也走同一套 NMS
        assertEquals(2, DetectionPostprocess.pick(boxes, classes, scores, count = 3, threshold = 0f).size)
        // 阈值过滤在 NMS 之前：低于阈值的重复框不计入 nmsDropped
        val filtered = DetectionPostprocess.pickDetailed(boxes, classes, scores, count = 3, threshold = 0.78f)
        assertEquals(1, filtered.objects.size)
        assertEquals(0, filtered.nmsDropped)
    }

    @Test
    fun parse_custom_labels_cleans_input_and_validates_limits() {
        // UTF-8 BOM + CRLF + 空行
        assertEquals(listOf("人物", "小狗"), DetectionPostprocess.parseCustomLabels("\uFEFF人物\r\n\r\n小狗\r\n"))
        // 91 行且首行是「???」占位时丢弃占位行
        val ninetyOne = buildString {
            appendLine("???")
            repeat(90) { appendLine("c$it") }
        }
        assertEquals(90, DetectionPostprocess.parseCustomLabels(ninetyOne).size)
        // 空文件 / 全空行失败
        assertTrue(runCatching { DetectionPostprocess.parseCustomLabels(" \n\n\t") }.isFailure)
        // 超过上限失败
        val tooMany = (0..DetectionPostprocess.MAX_CUSTOM_LABEL_LINES).joinToString("\n") { "c$it" }
        assertTrue(runCatching { DetectionPostprocess.parseCustomLabels(tooMany) }.isFailure)
        // 恰好等于上限可以通过
        val atLimit = (0 until DetectionPostprocess.MAX_CUSTOM_LABEL_LINES).joinToString("\n") { "c$it" }
        assertEquals(DetectionPostprocess.MAX_CUSTOM_LABEL_LINES, DetectionPostprocess.parseCustomLabels(atLimit).size)
        assertFalse(DetectionPostprocess.CUSTOM_LABELS_NAME.isEmpty())
    }

    private fun box(
        classIndex: Int,
        label: String,
        score: Float,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
    ) = DetectedObject(classIndex, label, score, left, top, right, bottom)
}
