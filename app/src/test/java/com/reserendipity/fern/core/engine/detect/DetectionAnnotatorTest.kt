package com.reserendipity.fern.core.engine.detect

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** 校验标注图渲染用到的纯数据部分：调色板与标签文案（与预览页一致）。 */
class DetectionAnnotatorTest {

    @Test
    fun palette_has_six_distinct_opaque_colors() {
        val colors = DetectionAnnotator.BOX_COLORS
        assertEquals(6, colors.size)
        assertEquals(6, colors.toSet().size)
        assertTrue(colors.all { (it ushr 24) == 0xFF })
        // 与检测页预览原配色一致
        assertEquals(0xFF2E7D32.toInt(), colors[0])
        assertEquals(0xFF00838F.toInt(), colors[5])
    }

    @Test
    fun label_text_matches_preview_format() {
        val obj = DetectedObject(17, "dog", 0.583f, 0.1f, 0.1f, 0.5f, 0.5f)
        assertEquals("dog 58%", DetectionAnnotator.labelText(obj))
    }
}
