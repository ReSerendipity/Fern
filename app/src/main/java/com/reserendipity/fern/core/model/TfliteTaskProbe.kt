package com.reserendipity.fern.core.model

import com.reserendipity.fern.core.engine.litert.TfliteInputContract
import org.tensorflow.lite.Interpreter
import java.io.File

/**
 * 导入的 .tflite 模型任务推断：用 LiteRT 解释器读取张量契约，再按纯规则映射到分类 / 检测 / 分割 / 通用。
 * 输入布局支持 NHWC `[1,H,W,3]` 与 NCHW `[1,3,H,W]`（第 1 维与第 3 维同时为 3 的歧义形状按 NCHW 处理，
 * 与分类/分割引擎的 [TfliteInputContract] 一致）；目标检测目前只支持 NHWC 输入。
 * 旧版本会把所有导入的 .tflite 一律登记为 CLASSIFY，这里也供历史记录迁移复用。
 */
object TfliteTaskProbe {

    /** 纯形状规则，直接由 JVM 单测覆盖（不依赖 Android / LiteRT 原生库）。 */
    fun inferTask(inputShapes: List<List<Int>>, outputShapes: List<List<Int>>): ModelTask {
        val input = inputShapes.singleOrNull() ?: return ModelTask.GENERIC
        val spec = TfliteInputContract.resolveSpec(input.toIntArray()) ?: return ModelTask.GENERIC
        val h = spec.height
        val w = spec.width

        if (spec.layout == TfliteInputContract.Layout.NHWC && isDetectionContract(outputShapes)) return ModelTask.DETECT

        if (outputShapes.size == 1) {
            val out = outputShapes[0]
            if (out.size == 4 && out[0] == 1 && out[1] == h && out[2] == w && out[3] in 2..64) {
                return ModelTask.SEGMENT
            }
            val count = product(out) ?: return ModelTask.GENERIC
            if (out.isNotEmpty() && out.size <= 3 && count > 0) return ModelTask.CLASSIFY
        }
        return ModelTask.GENERIC
    }

    /** 用 LiteRT 解释器读取真实 .tflite 文件的输入/输出形状；文件无法解析时返回 failure。 */
    fun probeFile(file: File): Result<ModelTask> = runCatching {
        val options = Interpreter.Options().setNumThreads(1).setUseXNNPACK(true)
        val interp = Interpreter(file, options)
        try {
            // 与图像分割引擎一致：部分模型的输出 shape 在 allocateTensors() 之后才有效
            interp.allocateTensors()
            val inputs = (0 until interp.inputTensorCount).map { interp.getInputTensor(it).shape().toList() }
            val outputs = (0 until interp.outputTensorCount).map { interp.getOutputTensor(it).shape().toList() }
            inferTask(inputs, outputs)
        } finally {
            runCatching { interp.close() }
        }
    }

    private fun isDetectionContract(outputShapes: List<List<Int>>): Boolean {
        if (outputShapes.size != 4) return false
        val boxes = outputShapes[0]
        if (boxes.size != 3 || boxes[0] != 1 || boxes[2] != 4) return false
        val n = boxes[1]
        if (n <= 0) return false
        return product(outputShapes[1]) == n &&
            product(outputShapes[2]) == n &&
            product(outputShapes[3]) == 1
    }

    /** 各维乘积；任一维非正返回 null。 */
    private fun product(shape: List<Int>): Int? {
        if (shape.isEmpty()) return null
        var acc = 1
        for (v in shape) {
            if (v <= 0) return null
            acc *= v
        }
        return acc
    }
}
