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
    return d.contains("phi-4-mini") || d.contains("phi4-mini") ||
        p.contains("phi-4-mini") || p.contains("phi4-mini") || p.contains("phi_4_mini")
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