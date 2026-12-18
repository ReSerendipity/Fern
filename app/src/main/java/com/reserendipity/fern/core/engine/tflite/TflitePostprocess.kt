package com.reserendipity.fern.core.engine.tflite

/** 一条 Top-K 分类结果：类别下标、展示用标签与 softmax 概率。 */
data class ClassPrediction(
    val index: Int,
    val label: String,
    val probability: Float,
)

/**
 * 纯 Kotlin 后处理：标签解析、数值稳定 softmax 与 Top-K。
 * 不依赖 Android / TFLite，可被纯 JVM 单元测试直接覆盖。
 */
object TflitePostprocess {

    /** 每行一个类别名；忽略空行，下划线转为空格便于阅读。 */
    fun parseLabels(text: String): List<String> =
        text.lineSequence()
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .map { it.replace('_', ' ') }
            .toList()

    /** 数值稳定 softmax；输入为模型原始 logits。 */
    fun softmax(logits: FloatArray): FloatArray {
        if (logits.isEmpty()) return FloatArray(0)
        var max = logits[0]
        for (v in logits) if (v > max) max = v
        val exps = FloatArray(logits.size) {
            kotlin.math.exp((logits[it] - max).toDouble()).toFloat()
        }
        var sum = 0f
        for (v in exps) sum += v
        if (sum <= 0f || sum.isNaN() || sum.isInfinite()) {
            return FloatArray(logits.size) { 1f / logits.size }
        }
        return FloatArray(logits.size) { exps[it] / sum }
    }

    /** 对 logits 做 softmax 后取概率最高的 k 个类别；缺少标签时回退为类别序号。 */
    fun topK(logits: FloatArray, labels: List<String>, k: Int = 5): List<ClassPrediction> {
        if (logits.isEmpty() || k <= 0) return emptyList()
        val probs = softmax(logits)
        val order = probs.indices
            .sortedWith(compareByDescending<Int> { probs[it] }.thenBy { it })
            .take(k)
        return order.map { idx ->
            val label = labels.getOrNull(idx)?.takeIf { it.isNotBlank() } ?: "类别 #${idx + 1}"
            ClassPrediction(index = idx, label = label, probability = probs[idx])
        }
    }
}