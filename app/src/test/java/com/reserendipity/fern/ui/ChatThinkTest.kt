package com.reserendipity.fern.ui

import org.junit.Assert.assertEquals
import org.junit.Test

/** 校验思考段拆分：兼容标准 <think> 输出与 MiniCPM5 prompt 自带开启标签的输出。 */
class ChatThinkTest {

    @Test
    fun splits_standard_think_block() {
        assertEquals("先算 9.90" to "\n\n9.9 更大", splitThink("<think>先算 9.90</think>\n\n9.9 更大"))
    }

    @Test
    fun splits_minicpm5_output_with_closing_tag_only() {
        assertEquals("先比较十分位\n" to "\n\n9.9 更大", splitThink("先比较十分位\n</think>\n\n9.9 更大"))
    }

    @Test
    fun plain_answer_has_no_reasoning() {
        assertEquals("" to "9.9 更大", splitThink("9.9 更大"))
    }

    @Test
    fun swallows_trailing_partial_think_prefix() {
        assertEquals("" to "答案", splitThink("答案<thi"))
    }
}
