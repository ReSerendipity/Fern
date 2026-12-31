package com.reserendipity.fern.core.engine.llama

/**
 * MiniCPM5 系列（minicpm5_moe）GGUF 的官方聊天模板在 ChatML 基础上增加了
 * `enable_thinking` 控制：非思考模式时在 assistant 生成提示后插入空的 `<think>` 块。
 * llama.cpp 的 `llama_chat_apply_template` 只按启发式识别为普通 ChatML，不会读取
 * `enable_thinking`，因此这里按官方 chat_template.jinja 的语义手工拼装 prompt。
 */
internal fun isMiniCpm5Model(desc: String, path: String): Boolean =
    desc.contains("minicpm5", ignoreCase = true) || path.contains("minicpm5", ignoreCase = true)

internal fun buildMiniCpm5Prompt(messages: List<ChatTurn>, disableThinking: Boolean): String {
    val out = StringBuilder()
    for (message in messages) {
        when (message.role) {
            "system" -> {
                out.append("<|im_start|>system\n")
                    .append(message.content)
                    .append("<|im_end|>\n")
            }
            "user" -> {
                out.append("<|im_start|>user\n")
                    .append(message.content)
                    .append("<|im_end|>\n")
            }
            "assistant" -> {
                val content = message.content
                out.append("<|im_start|>assistant\n")
                if (content.contains("<think>") || content.contains("</think>")) {
                    out.append(content)
                } else {
                    out.append("<think>\n\n</think>\n\n")
                        .append(content.trimStart('\n'))
                }
                out.append("<|im_end|>\n")
            }
            else -> {
                out.append("<|im_start|>").append(message.role).append("\n")
                    .append(message.content)
                    .append("<|im_end|>\n")
            }
        }
    }
    out.append("<|im_start|>assistant\n")
    if (disableThinking) {
        out.append("<think>\n\n</think>\n\n")
    } else {
        out.append("<think>\n")
    }
    return out.toString()
}

/**
 * Phi-4-mini-instruct 的 GGUF 文件未携带 tokenizer.chat_template 元数据，
 * llama.cpp 会退回 ChatML 兜底，导致指令遵循和推理质量明显下降。
 * 官方 tokenizer_config.json 中的模板为：
 * `<|role|>content<|end|>` 拼接，最后追加 `<|assistant|>`。
 */
internal fun isPhi4MiniModel(desc: String, path: String): Boolean {
    val d = desc.lowercase()
    val p = path.lowercase()
    return d.contains("phi-4-mini") ||
        d.contains("phi4-mini") ||
        p.contains("phi-4-mini") ||
        p.contains("phi4-mini") ||
        p.contains("phi_4_mini")
}

internal fun buildPhi4MiniPrompt(messages: List<ChatTurn>): String {
    val out = StringBuilder()
    for (message in messages) {
        out.append('<')
            .append('|')
            .append(message.role)
            .append("|>")
            .append(message.content)
            .append("<|end|>")
    }
    out.append("<|assistant|>")
    return out.toString()
}

// ---------------------------------------------------------------------------
// 上下文预算：消息级预裁剪（F-06）
// 原生 llama_jni.cpp 在 prompt 超出 n_ctx 时会从 token 序列头部硬截断，可能切掉 chat
// template 头（system 与其角色标记）。Kotlin 侧在拼 prompt 前按「整条消息」粒度裁剪历史，
// 让原生兜底截断在正常情况下不会触发。
// ---------------------------------------------------------------------------

/** 每条消息在模板里的固定开销（角色标记、起止符等）的保守估计（token）。 */
internal const val MESSAGE_TEMPLATE_OVERHEAD_TOKENS = 12

/** 模板结尾的 assistant 生成提示等固定开销（token）。 */
internal const val PROMPT_TAIL_OVERHEAD_TOKENS = 8

/**
 * 估算文本在 llama.cpp 词表下的 token 数上界（保守偏大，只用于预算判断，不追求精确）：
 *  - ASCII 字符按 3 字符 / token（英文散文通常 3.5~4 字符 / token）
 *  - 其余字符（CJK、emoji 等）按 1 字符 / token
 */
internal fun estimateTokensUpperBound(text: String): Int {
    var ascii = 0
    var nonAscii = 0
    for (ch in text) {
        if (ch.code < 0x80) ascii++ else nonAscii++
    }
    return nonAscii + (ascii + 2) / 3 + 1
}

/** 估算一组消息渲染进模板后的 token 数上界。 */
internal fun estimateTurnsTokens(turns: List<ChatTurn>): Int =
    turns.sumOf {
        estimateTokensUpperBound(it.role) + estimateTokensUpperBound(it.content) + MESSAGE_TEMPLATE_OVERHEAD_TOKENS
    }

/**
 * 在预算 `nCtx - maxReplyTokens - 4`（下限 256）内裁剪历史：从最旧的消息开始整条丢弃，
 * 至少保留最后一条历史消息（本轮用户提问）。system 不参与裁剪，由调用方单独放在最前。
 */
internal fun trimHistoryForContext(
    systemPrompt: String,
    history: List<ChatTurn>,
    nCtx: Int,
    maxReplyTokens: Int,
): List<ChatTurn> {
    if (history.isEmpty()) return history
    val budget = (nCtx - maxReplyTokens - 4).coerceAtLeast(256)
    val systemTurn = ChatTurn("system", systemPrompt)
    var total = estimateTurnsTokens(listOf(systemTurn)) + PROMPT_TAIL_OVERHEAD_TOKENS + estimateTurnsTokens(history)
    if (total <= budget) return history
    val kept = ArrayDeque(history)
    while (kept.size > 1 && total > budget) {
        val removed = kept.removeFirst()
        total -= estimateTokensUpperBound(removed.role) +
            estimateTokensUpperBound(removed.content) +
            MESSAGE_TEMPLATE_OVERHEAD_TOKENS
    }
    return kept.toList()
}
