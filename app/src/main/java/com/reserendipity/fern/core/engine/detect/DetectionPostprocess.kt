package com.reserendipity.fern.core.engine.detect

/**
 * 目标检测后处理：把 TFLite Detection_PostProcess 的四个输出（boxes / classes / scores / count）
 * 整理成可展示的 [DetectedObject] 列表。
 *
 * 类别下标约定：TFLite 检测模型输出的是 COCO labelmap 的 id - 1
 * （官方 mscoco_label_map.pbtxt 的 id 为 1..90 且跳过 N/A 项，共 80 个真实类别）。
 * 实测 EfficientDet-Lite0：person → 0、dog → 17、handbag → 30、sports ball → 36、cell phone → 76，
 * 因此按下标查 [COCO_LABELS]（长度 90，洞位填占位名）即可。
 */
object DetectionPostprocess {

    /** 应用层 NMS 的默认 IoU 阈值：与模型内置的 fast NMS（use_regular_nms=0）同样的贪心策略。 */
    const val DEFAULT_NMS_IOU = 0.45f

    /** 自定义标签文件名（放在模型所在目录，优先于内置 COCO 映射与 coco_labels.txt / classes.txt）。 */
    const val CUSTOM_LABELS_NAME = "labels.txt"

    /** 自定义标签文件最多支持的类别行数。 */
    const val MAX_CUSTOM_LABEL_LINES = 1000

    /** 官方 COCO labelmap（id → 名称），id 跳过 12/26/29/30/45/66/68/69/71/83 这些 N/A 项。 */
    private val COCO_BY_ID: Map<Int, String> = mapOf(
        1 to "person", 2 to "bicycle", 3 to "car", 4 to "motorcycle", 5 to "airplane",
        6 to "bus", 7 to "train", 8 to "truck", 9 to "boat", 10 to "traffic light",
        11 to "fire hydrant", 13 to "stop sign", 14 to "parking meter", 15 to "bench",
        16 to "bird", 17 to "cat", 18 to "dog", 19 to "horse", 20 to "sheep",
        21 to "cow", 22 to "elephant", 23 to "bear", 24 to "zebra", 25 to "giraffe",
        27 to "backpack", 28 to "umbrella", 31 to "handbag", 32 to "tie", 33 to "suitcase",
        34 to "frisbee", 35 to "skis", 36 to "snowboard", 37 to "sports ball", 38 to "kite",
        39 to "baseball bat", 40 to "baseball glove", 41 to "skateboard", 42 to "surfboard",
        43 to "tennis racket", 44 to "bottle", 46 to "wine glass", 47 to "cup", 48 to "fork",
        49 to "knife", 50 to "spoon", 51 to "bowl", 52 to "banana", 53 to "apple",
        54 to "sandwich", 55 to "orange", 56 to "broccoli", 57 to "carrot", 58 to "hot dog",
        59 to "pizza", 60 to "donut", 61 to "cake", 62 to "chair", 63 to "couch",
        64 to "potted plant", 65 to "bed", 67 to "dining table", 70 to "toilet", 72 to "tv",
        73 to "laptop", 74 to "mouse", 75 to "remote", 76 to "keyboard", 77 to "cell phone",
        78 to "microwave", 79 to "oven", 80 to "toaster", 81 to "sink", 82 to "refrigerator",
        84 to "book", 85 to "clock", 86 to "vase", 87 to "scissors", 88 to "teddy bear",
        89 to "hair drier", 90 to "toothbrush",
    )

    /** 长度 90 的类别表：下标 = 模型输出类别下标，洞位显示「类别 #n」。 */
    val COCO_LABELS: List<String> = (0 until 90).map { i -> COCO_BY_ID[i + 1] ?: "类别 #${i + 1}" }

    /** 解析用户放在模型目录里的标签文件（每行一个类别；若首行是「???」占位则丢弃）。 */
    fun parseLabels(text: String): List<String> {
        val lines = text.lineSequence()
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .toList()
        return if (lines.size == 91 && (lines.first() == "???" || lines.first() == "—")) lines.drop(1) else lines
    }

    /**
     * 解析用户在检测页导入的自定义 labels.txt：去掉 UTF-8 BOM、空行，兼容「???」占位的 91 行 COCO 文件；
     * 至少要有 1 行，最多 [MAX_CUSTOM_LABEL_LINES] 行，否则抛出带中文说明的 [IllegalArgumentException]。
     */
    fun parseCustomLabels(text: String): List<String> {
        val lines = parseLabels(text.removePrefix("\uFEFF"))
        require(lines.isNotEmpty()) { "labels.txt 为空或不含有效类别名（每行一个类别）" }
        require(lines.size <= MAX_CUSTOM_LABEL_LINES) {
            "labels.txt 类别过多（${lines.size} 行，上限 $MAX_CUSTOM_LABEL_LINES 行）"
        }
        return lines
    }

    fun labelFor(classIndex: Int, labels: List<String>): String =
        labels.getOrNull(classIndex) ?: "类别 #${classIndex + 1}"

    /** 两个归一化框的交并比（IoU）；退化框或不相交返回 0。 */
    fun iou(a: DetectedObject, b: DetectedObject): Float {
        val ix1 = maxOf(a.left, b.left)
        val iy1 = maxOf(a.top, b.top)
        val ix2 = minOf(a.right, b.right)
        val iy2 = minOf(a.bottom, b.bottom)
        val inter = (ix2 - ix1).coerceAtLeast(0f) * (iy2 - iy1).coerceAtLeast(0f)
        if (inter <= 0f) return 0f
        val union = a.widthFraction * a.heightFraction + b.widthFraction * b.heightFraction - inter
        return if (union > 0f) inter / union else 0f
    }

    /**
     * 贪心非极大值抑制：按置信度从高到低保留框，与已保留框 IoU 超过 [iouThreshold] 的低分框被视为重复框合并掉。
     * 默认类别无关（与 EfficientDet-Lite0 `use_regular_nms=0` 的 fast NMS 一致）；[classAware] 为 true 时只合并同类别。
     */
    fun nms(
        objects: List<DetectedObject>,
        iouThreshold: Float = DEFAULT_NMS_IOU,
        classAware: Boolean = false,
        maxResults: Int = Int.MAX_VALUE,
    ): List<DetectedObject> {
        if (objects.isEmpty() || maxResults <= 0) return emptyList()
        val sorted = objects.sortedByDescending { it.score }
        val kept = ArrayList<DetectedObject>(minOf(sorted.size, maxResults))
        for (candidate in sorted) {
            if (kept.size >= maxResults) break
            var suppressed = false
            for (k in kept) {
                if (classAware && k.classIndex != candidate.classIndex) continue
                if (iou(k, candidate) > iouThreshold) {
                    suppressed = true
                    break
                }
            }
            if (!suppressed) kept += candidate
        }
        return kept
    }

    /** [pickDetailed] 的结果：过滤 + NMS 后的目标，以及被应用层 NMS 合并掉的重复框数量。 */
    data class PickOutcome(
        val objects: List<DetectedObject>,
        val nmsDropped: Int,
    )

    /**
     * 从四个输出张量中挑出检测结果（含应用层 NMS）。
     *
     * @param boxes [1,N,4] 展平后的归一化坐标，顺序为 ymin,xmin,ymax,xmax
     * @param classes [1,N] 类别下标
     * @param scores [1,N] 置信度
     * @param count 模型返回的有效候选框数量（通常是 max_detections）
     * @param nmsIou 贪心 NMS 的 IoU 阈值，类别无关
     */
    fun pick(
        boxes: FloatArray,
        classes: FloatArray,
        scores: FloatArray,
        count: Int,
        labels: List<String> = COCO_LABELS,
        threshold: Float = 0f,
        maxResults: Int = 25,
        nmsIou: Float = DEFAULT_NMS_IOU,
    ): List<DetectedObject> =
        pickDetailed(boxes, classes, scores, count, labels, threshold, maxResults, nmsIou).objects

    fun pickDetailed(
        boxes: FloatArray,
        classes: FloatArray,
        scores: FloatArray,
        count: Int,
        labels: List<String> = COCO_LABELS,
        threshold: Float = 0f,
        maxResults: Int = 25,
        nmsIou: Float = DEFAULT_NMS_IOU,
    ): PickOutcome {
        val n = minOf(count, scores.size, classes.size, boxes.size / 4)
        if (n <= 0) return PickOutcome(emptyList(), 0)
        val raw = ArrayList<DetectedObject>(n)
        for (i in 0 until n) {
            val score = scores[i]
            if (!score.isFinite() || score < threshold) continue
            val idx = classes[i].toInt()
            val b = i * 4
            val ymin = boxes[b].coerceIn(0f, 1f)
            val xmin = boxes[b + 1].coerceIn(0f, 1f)
            val ymax = boxes[b + 2].coerceIn(0f, 1f)
            val xmax = boxes[b + 3].coerceIn(0f, 1f)
            if (xmax <= xmin || ymax <= ymin) continue
            raw += DetectedObject(
                classIndex = idx,
                label = labelFor(idx, labels),
                score = score,
                left = xmin,
                top = ymin,
                right = xmax,
                bottom = ymax,
            )
        }
        raw.sortByDescending { it.score }
        val kept = nms(raw, iouThreshold = nmsIou, classAware = false, maxResults = maxResults)
        return PickOutcome(objects = kept, nmsDropped = (raw.size - kept.size).coerceAtLeast(0))
    }
}
