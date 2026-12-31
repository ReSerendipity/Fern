package com.reserendipity.fern.core.engine.classify

/**
 * 纯 Kotlin 分类后处理：标签解析、数值稳定 softmax 与 Top-K。
 * 不依赖 Android / 任何推理引擎，可被纯 JVM 单元测试直接覆盖。
 */
object ClassifyPostprocess {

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
        return rank(probs, labels, k)
    }

    /**
     * 判断模型输出是否已经是概率分布（例如图内带 softmax 的量化分类模型）：
     * 所有值必须是有限数且落在 [0, 1] 附近，总和接近 1（允许量化舍入误差）。
     */
    fun looksLikeProbabilities(values: FloatArray): Boolean {
        if (values.isEmpty()) return false
        var sum = 0f
        for (v in values) {
            if (v.isNaN() || v.isInfinite()) return false
            if (v < -0.05f || v > 1.05f) return false
            sum += v
        }
        return sum in 0.5f..1.5f
    }

    /**
     * 直接对模型已输出的概率做 Top-K（不再做 softmax），并按总和归一化以抵消量化舍入；
     * 缺少标签时回退为类别序号。
     */
    fun topKFromProbabilities(probabilities: FloatArray, labels: List<String>, k: Int = 5): List<ClassPrediction> {
        if (probabilities.isEmpty() || k <= 0) return emptyList()
        val clamped = FloatArray(probabilities.size) {
            val v = probabilities[it]
            if (v.isFinite() && v > 0f) v else 0f
        }
        val sum = clamped.sum()
        val probs = if (sum > 0f) {
            FloatArray(clamped.size) { clamped[it] / sum }
        } else {
            FloatArray(clamped.size) { 1f / clamped.size }
        }
        return rank(probs, labels, k)
    }

    private fun rank(probs: FloatArray, labels: List<String>, k: Int): List<ClassPrediction> {
        val order = probs.indices
            .sortedWith(compareByDescending<Int> { probs[it] }.thenBy { it })
            .take(k)
        return order.map { idx ->
            val label = labels.getOrNull(idx)?.takeIf { it.isNotBlank() } ?: "类别 #${idx + 1}"
            ClassPrediction(index = idx, label = label, probability = probs[idx])
        }
    }
}
