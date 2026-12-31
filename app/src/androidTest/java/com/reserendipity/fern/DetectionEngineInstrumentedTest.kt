package com.reserendipity.fern

import android.graphics.BitmapFactory
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.reserendipity.fern.core.engine.tflite.TfliteDetectionEngine
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * 真机验证 LiteRT 目标检测路径（EfficientDet-Lite0 契约）：
 * 1) 解释器能加载带 TFLite_Detection_PostProcess 的 .tflite（原生库已注册该自定义算子）；
 * 2) 4 个输出张量的形状在 allocateTensors() 后可解析为 [1,N,4] / [1,N] / [1,N] / [1]；
 * 3) uint8 量化输入的预处理与后处理能给出合理类别（狗图应命中 dog 类）。
 *
 * 模型与图片由 adb 预置到应用私有目录（缺失时本测试跳过，不影响 CI）：
 *   adb push efficientdet_lite0_detection.tflite /data/local/tmp/
 *   adb push dog.jpg /data/local/tmp/
 *   adb shell run-as com.reserendipity.fern cp /data/local/tmp/efficientdet_lite0_detection.tflite files/
 *   adb shell run-as com.reserendipity.fern cp /data/local/tmp/dog.jpg files/
 */
@RunWith(AndroidJUnit4::class)
class DetectionEngineInstrumentedTest {

    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test
    fun efficientDetLite0_runsOnDevice() {
        val model = File(context.filesDir, "efficientdet_lite0_detection.tflite")
        val image = File(context.filesDir, "dog.jpg")
        assumeTrue("模型或测试图片未预置，跳过", model.exists() && image.exists())

        val bitmap = BitmapFactory.decodeFile(image.absolutePath)
        assertTrue("测试图片解码失败", bitmap != null && bitmap.width > 0)

        val engine = TfliteDetectionEngine()
        val loaded = engine.load(model.absolutePath, threads = 4)
        assertTrue("加载失败：${loaded.exceptionOrNull()?.message}", loaded.isSuccess)
        val info = loaded.getOrThrow()
        println("DETECT_LOAD shape=${info.inputShape} dtype=${info.inputDtype} cand=${info.candidateCount} ms=${info.loadMs}")
        assertTrue("输入应为 NHWC 四维形状，实际 ${info.inputShape}", info.inputShape.split("×").size == 4)
        assertTrue("候选框数量应 > 0", info.candidateCount > 0)

        val result = engine.detect(bitmap)
        val top = result.objects.take(5).joinToString("; ") {
            "${it.label}=${"%.3f".format(it.score)}@[${"%.2f".format(it.left)},${"%.2f".format(it.top)}]"
        }
        println(
            "DETECT_RUN pre=${result.preprocessMs}ms infer=${result.inferenceMs}ms " +
                "in=${result.inputWidth}x${result.inputHeight} ${result.inputDtype} " +
                "cand=${result.candidateCount} labels=${result.labelsSource} top=$top",
        )

        assertTrue("检测结果为空", result.objects.isNotEmpty())
        assertTrue("最高分应 > 0.3，实际 ${result.objects.firstOrNull()?.score}", (result.objects.first().score) > 0.3f)
        assertTrue(
            "狗图应命中 dog / 动物类，实际 ${result.objects.first().label}",
            result.objects.take(3).any { it.label == "dog" || it.label == "cat" || it.label == "teddy bear" },
        )
        engine.unload()
    }
}
