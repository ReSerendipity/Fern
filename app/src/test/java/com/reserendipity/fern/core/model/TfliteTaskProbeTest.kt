package com.reserendipity.fern.core.model

import org.junit.Assert.assertEquals
import org.junit.Test

/** 纯 JVM 规则测试：导入的 .tflite 张量契约 → 任务推断。 */
class TfliteTaskProbeTest {

    @Test
    fun mobilenet_v4_contract_is_classify() {
        val task = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 224, 224, 3)),
            outputShapes = listOf(listOf(1, 1000)),
        )
        assertEquals(ModelTask.CLASSIFY, task)
    }

    @Test
    fun quantized_mobilenetv4_and_deeplabv3_shapes_map_to_classify_and_segment() {
        // 量化只改变 dtype 与量化参数，不改变 NHWC 形状规则；导入探测只按形状推断任务
        val classify = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 224, 224, 3)),
            outputShapes = listOf(listOf(1, 1000)),
        )
        assertEquals(ModelTask.CLASSIFY, classify)

        val segment = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 257, 257, 3)),
            outputShapes = listOf(listOf(1, 257, 257, 21)),
        )
        assertEquals(ModelTask.SEGMENT, segment)
    }

    @Test
    fun efficientdet_four_outputs_is_detect() {
        val task = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 320, 320, 3)),
            outputShapes = listOf(listOf(1, 10, 4), listOf(1, 10), listOf(1, 10), listOf(1)),
        )
        assertEquals(ModelTask.DETECT, task)
    }

    @Test
    fun selfie_multiclass_contract_is_segment() {
        val task = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 256, 256, 3)),
            outputShapes = listOf(listOf(1, 256, 256, 6)),
        )
        assertEquals(ModelTask.SEGMENT, task)
    }

    @Test
    fun rank4_output_must_match_input_hw_to_be_segment() {
        val task = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 256, 256, 3)),
            outputShapes = listOf(listOf(1, 128, 128, 6)),
        )
        assertEquals(ModelTask.GENERIC, task)
    }

    @Test
    fun four_outputs_with_wrong_shapes_are_generic_not_detect() {
        val task = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 320, 320, 3)),
            outputShapes = listOf(listOf(1, 10, 3), listOf(1, 10), listOf(1, 10), listOf(1)),
        )
        assertEquals(ModelTask.GENERIC, task)

        val mismatchN = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 320, 320, 3)),
            outputShapes = listOf(listOf(1, 10, 4), listOf(1, 9), listOf(1, 10), listOf(1)),
        )
        assertEquals(ModelTask.GENERIC, mismatchN)
    }

    @Test
    fun nchw_inputs_are_recognized_as_classify_and_segment() {
        val classify = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 3, 224, 224)),
            outputShapes = listOf(listOf(1, 1000)),
        )
        assertEquals(ModelTask.CLASSIFY, classify)

        val segment = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 3, 257, 257)),
            outputShapes = listOf(listOf(1, 257, 257, 21)),
        )
        assertEquals(ModelTask.SEGMENT, segment)

        // 输出高宽与 NCHW 输入的 h/w 不一致时不算分割
        val mismatchSegment = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 3, 257, 257)),
            outputShapes = listOf(listOf(1, 256, 256, 21)),
        )
        assertEquals(ModelTask.GENERIC, mismatchSegment)
    }

    @Test
    fun nchw_detection_ambiguous_shapes_and_invalid_inputs() {
        // 检测引擎目前只接 NHWC 输入，NCHW + 检测输出契约不登记为 DETECT
        val nchwDetect = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 3, 320, 320)),
            outputShapes = listOf(listOf(1, 10, 4), listOf(1, 10), listOf(1, 10), listOf(1)),
        )
        assertEquals(ModelTask.GENERIC, nchwDetect)

        // 歧义形状（第 1 维与第 3 维同为 3）按 NCHW 处理，与引擎布局判定一致
        val ambiguousClassify = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 3, 224, 3)),
            outputShapes = listOf(listOf(1, 1000)),
        )
        assertEquals(ModelTask.CLASSIFY, ambiguousClassify)

        val multiInput = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 224, 224, 3), listOf(1, 16)),
            outputShapes = listOf(listOf(1, 1000)),
        )
        assertEquals(ModelTask.GENERIC, multiInput)

        val wrongChannels = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 4, 224, 224)),
            outputShapes = listOf(listOf(1, 1000)),
        )
        assertEquals(ModelTask.GENERIC, wrongChannels)
    }

    @Test
    fun too_many_segment_classes_or_invalid_dims_are_generic() {
        val tooManyClasses = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 64, 64, 3)),
            outputShapes = listOf(listOf(1, 64, 64, 65)),
        )
        assertEquals(ModelTask.GENERIC, tooManyClasses)

        val zeroClass = TfliteTaskProbe.inferTask(
            inputShapes = listOf(listOf(1, 64, 64, 3)),
            outputShapes = listOf(listOf(1, 0)),
        )
        assertEquals(ModelTask.GENERIC, zeroClass)
    }
}
