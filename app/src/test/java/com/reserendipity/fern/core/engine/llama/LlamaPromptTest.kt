package com.reserendipity.fern.core.engine.llama

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** 校验 MiniCPM5 官方 enable_thinking 模板拼装逻辑。 */
class LlamaPromptTest {

    @Test
    fun minicpm5_prompt_with_thinking_disabled_matches_official_template() {
        val prompt = buildMiniCpm5Prompt(
            listOf(
                ChatTurn("system", "你是 Fern"),
                ChatTurn("user", "9.11 和 9.9 哪个大？"),
            ),
            disableThinking = true,
        )
        assertEquals(
            "<|im_start|>system\n你是 Fern<|im_end|>\n" +
                "<|im_start|>user\n9.11 和 9.9 哪个大？<|im_end|>\n" +
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            prompt,
        )
    }

    @Test
    fun minicpm5_prompt_with_thinking_enabled_ends_with_open_think_block() {
        val prompt = buildMiniCpm5Prompt(
            listOf(
                ChatTurn("system", "你是 Fern"),
                ChatTurn("user", "鸡兔同笼"),
            ),
            disableThinking = false,
        )
        assertTrue(prompt.endsWith("<|im_start|>assistant\n<think>\n"))
        assertFalse(prompt.contains("<think>\n\n</think>\n\n"))
    }

    @Test
    fun minicpm5_history_assistant_gets_empty_think_block() {
        val prompt = buildMiniCpm5Prompt(
            listOf(
                ChatTurn("system", "你是 Fern"),
                ChatTurn("user", "第一问"),
                ChatTurn("assistant", "第一答"),
                ChatTurn("user", "第二问"),
            ),
            disableThinking = true,
        )
        assertTrue(prompt.contains("<|im_start|>assistant\n<think>\n\n</think>\n\n第一答<|im_end|>\n"))
        assertTrue(prompt.endsWith("<|im_start|>user\n第二问<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))
    }

    @Test
    fun minicpm5_detection_uses_desc_or_path() {
        assertTrue(isMiniCpm5Model("minicpm5_moe 15B IQ2_S", "model.gguf"))
        assertTrue(isMiniCpm5Model("unknown", "MiniCPM5-15B-A2.5B-IQ2_S.gguf"))
        assertFalse(isMiniCpm5Model("Qwen3 8B Q4_K_M", "Qwen3-8B-Q4_K_M.gguf"))
        assertFalse(isMiniCpm5Model("qwen2.5 1.5B", "qwen2.5-1.5b-instruct-q4_k_m.gguf"))
    }

    @Test
    fun phi4_mini_prompt_matches_official_template() {
        val prompt = buildPhi4MiniPrompt(
            listOf(
                ChatTurn("system", "你是 Fern"),
                ChatTurn("user", "9.11 和 9.9 哪个大？"),
            ),
        )
        assertEquals(
            "<|system|>你是 Fern<|end|><|user|>9.11 和 9.9 哪个大？<|end|><|assistant|>",
            prompt,
        )
    }

    @Test
    fun phi4_mini_prompt_keeps_multi_turn_history_without_extra_newlines() {
        val prompt = buildPhi4MiniPrompt(
            listOf(
                ChatTurn("system", "你是 Fern"),
                ChatTurn("user", "第一问"),
                ChatTurn("assistant", "第一答"),
                ChatTurn("user", "第二问"),
            ),
        )
        assertEquals(
            "<|system|>你是 Fern<|end|><|user|>第一问<|end|><|assistant|>第一答<|end|><|user|>第二问<|end|><|assistant|>",
            prompt,
        )
    }

    @Test
    fun phi4_mini_detection_uses_path_or_desc() {
        assertTrue(isPhi4MiniModel("phi3 3B Q4_K - Medium", "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"))
        assertTrue(isPhi4MiniModel("unknown", "Phi-4-mini-instruct-Q4_K_M.gguf"))
        assertTrue(isPhi4MiniModel("unknown", "phi_4_mini-instruct.gguf"))
        assertFalse(isPhi4MiniModel("Qwen3 8B Q4_K_M", "Qwen3-8B-Q4_K_M.gguf"))
        assertFalse(isPhi4MiniModel("minicpm5_moe", "MiniCPM5-15B-A2.5B-IQ2_S.gguf"))
    }
}