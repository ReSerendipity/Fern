package com.reserendipity.fern

import android.graphics.BitmapFactory
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.reserendipity.fern.core.engine.segment.TfliteSegmentationEngine
import com.reserendipity.fern.core.engine.tflite.TfliteEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.Locale

/**
 * 真机验证 LiteRT 量化模型链路（int8 NHWC 输入/输出）：
 *  - MobileNetV4 Conv Small int8（anan19990108/mobilenetv4-conv-small-int8-onnx-tflite-qnn）：
 *    输入 int8 [1,224,224,3]（图内归一化）、输出 int8 概率（图内 softmax）→ 狗图 Top-1 golden retriever。
 *  - DeepLabV3 int8（anan19990108/deeplabv3-257-int8-onnx-tflite-qnn）：
 *    输入 int8 [1,257,257,3]（-1..1）、输出 int8 [1,257,257,21] logits → 狗图含「狗」类、人像含「人」类。
 *
 * 模型与图片由 adb 预置到应用私有目录（缺失时本测试跳过，不影响 CI）：
 *   files/bench/quant/mobilenetv4_int8.tflite、imagenet_classes.txt、deeplabv3_int8.tflite
 *   files/bench/images/fern_dog.jpg、fern_portrait.png
 */
@RunWith(AndroidJUnit4::class)
class TfliteQuantInstrumentedTest {

    private val ctx = InstrumentationRegistry.getInstrumentation().targetContext
    private val bench = File(ctx.filesDir, "bench")
    private val quantDir = File(bench, "quant")

    private fun loadBitmap(name: String) = File(bench, "images/$name")
        .takeIf { it.exists() }
        ?.let { BitmapFactory.decodeFile(it.absolutePath) }

    @Test
    fun classifyQuantizedMobileNetV4CpuAndGpu() {
        val model = File(quantDir, "mobilenetv4_int8.tflite")
        val dog = loadBitmap("fern_dog.jpg")
        val portrait = loadBitmap("fern_portrait.png")
        assumeTrue("量化分类模型或测试图片未预置，跳过", model.exists() && dog != null && portrait != null)
        val dogBmp = dog!!
        val portraitBmp = portrait!!

        val cpu = TfliteEngine(ctx)
        try {
            val info = cpu.load(model.absolutePath, 4, preferGpu = false).getOrThrow()
            assertTrue("输入应为 int8 量化：${info.summaryLine}", info.inputDtype?.contains("int8") == true)
            assertTrue("输入形状应为 1×224×224×3：${info.summaryLine}", info.inputShape == "1×224×224×3")
            assertTrue("输出形状应为 1×1000：${info.summaryLine}", info.outputShape == "1×1000")
            assertEquals("imagenet_classes.txt", info.labelsFile)

            val dogRes = cpu.classify(dogBmp)
            val dogTop = dogRes.predictions.first()
            Log.i(
                TAG,
                "QCLS CPU dog load=${info.loadMs}ms pre=${dogRes.preprocessMs}ms infer=${dogRes.inferenceMs}ms " +
                    "dtype=${dogRes.inputDtype} top=${dogRes.predictions.joinToString { "${it.label}:${"%.4f".format(Locale.US, it.probability)}" }}",
            )
            assertEquals("golden retriever", dogTop.label)
            assertTrue("狗图 Top-1 概率应 > 0.9（按概率归一化后），实际 ${dogTop.probability}", dogTop.probability > 0.9f)

            val portraitRes = cpu.classify(portraitBmp)
            val portraitTop = portraitRes.predictions.first()
            Log.i(
                TAG,
                "QCLS CPU portrait pre=${portraitRes.preprocessMs}ms infer=${portraitRes.inferenceMs}ms " +
                    "top=${portraitRes.predictions.take(3).joinToString { "${it.label}:${"%.4f".format(Locale.US, it.probability)}" }}",
            )
            assertEquals("pajama", portraitTop.label)
        } finally {
            cpu.unload()
        }

        // GPU（OpenCL）为可选项：记录实际行为；若 GPU 能加载则验证 Top-1 与 CPU 一致
        val gpu = TfliteEngine(ctx)
        try {
            val loaded = gpu.load(model.absolutePath, 4, preferGpu = true)
            if (loaded.isSuccess) {
                val gpuInfo = loaded.getOrThrow()
                val attempt = runCatching { gpu.classify(dogBmp) }
                attempt.onSuccess { res ->
                    Log.i(
                        TAG,
                        "QCLS GPU runtime=${res.runtime} pre=${res.preprocessMs}ms infer=${res.inferenceMs}ms " +
                            "top=${res.predictions.take(3).joinToString { "${it.label}:${"%.4f".format(Locale.US, it.probability)}" }}",
                    )
                    assertEquals("golden retriever", res.predictions.first().label)
                    assertTrue(
                        "GPU 狗图 Top-1 概率应 > 0.9（按概率归一化后），实际 ${res.predictions.first().probability}",
                        res.predictions.first().probability > 0.9f,
                    )
                }.onFailure { t ->
                    Log.w(TAG, "QCLS GPU runtime=${gpuInfo.runtime} classify failed: ${t.javaClass.simpleName}: ${t.message}")
                    throw t
                }
            } else {
                Log.w(TAG, "QCLS GPU load failed, engine reported: ${loaded.exceptionOrNull()?.message}")
            }
        } finally {
            gpu.unload()
        }
    }

    @Test
    fun segmentQuantizedDeepLabV3CpuAndGpu() {
        val model = File(quantDir, "deeplabv3_int8.tflite")
        val dog = loadBitmap("fern_dog.jpg")
        val portrait = loadBitmap("fern_portrait.png")
        assumeTrue("量化分割模型或测试图片未预置，跳过", model.exists() && dog != null && portrait != null)
        val dogBmp = dog!!
        val portraitBmp = portrait!!

        val cpu = TfliteSegmentationEngine(ctx)
        try {
            val info = cpu.load(model.absolutePath, 4, preferGpu = false).getOrThrow()
            Log.i(TAG, "QSEG CPU load=${info.loadMs}ms ${info.summaryLine}")
            assertTrue("输入应为 int8 量化：${info.summaryLine}", info.inputDtype.contains("int8"))
            assertEquals(21, info.classes)
            assertTrue("输入形状应为 1×257×257×3：${info.summaryLine}", info.inputShape == "1×257×257×3")
            assertTrue("输出形状应为 1×257×257×21：${info.summaryLine}", info.outputShape == "1×257×257×21")

            val dogRes = cpu.segment(dogBmp)
            val dogShare = dogRes.shares.first { it.classIndex == 12 }
            val dogBg = dogRes.shares.first { it.classIndex == 0 }
            Log.i(
                TAG,
                "QSEG CPU dog pre=${dogRes.preprocessMs}ms infer=${dogRes.inferenceMs}ms dtype=${dogRes.inputDtype} " +
                    "shares=${dogRes.shares.filter { it.fraction > 0f }.joinToString { "${it.label}:${it.percentLabel}" }}",
            )
            assertEquals("狗", dogShare.label)
            assertTrue("狗图应含狗类，实际 ${dogShare.percentLabel}", dogShare.fraction > 0.25f)
            assertTrue("狗图背景占比应 > 0.5，实际 ${dogBg.percentLabel}", dogBg.fraction > 0.5f)
            assertEquals(257, dogRes.maskWidth)
            assertEquals(257, dogRes.maskHeight)

            val portraitRes = cpu.segment(portraitBmp)
            val personShare = portraitRes.shares.first { it.classIndex == 15 }
            Log.i(
                TAG,
                "QSEG CPU portrait pre=${portraitRes.preprocessMs}ms infer=${portraitRes.inferenceMs}ms " +
                    "shares=${portraitRes.shares.filter { it.fraction > 0f }.joinToString { "${it.label}:${it.percentLabel}" }}",
            )
            assertEquals("人", personShare.label)
            assertTrue("人像应含人类，实际 ${personShare.percentLabel}", personShare.fraction > 0.45f)
        } finally {
            cpu.unload()
        }

        // GPU（OpenCL）为可选项：记录实际行为；若 GPU 能加载则验证与 CPU 掩码一致度
        val gpu = TfliteSegmentationEngine(ctx)
        try {
            val loaded = gpu.load(model.absolutePath, 4, preferGpu = true)
            if (loaded.isSuccess) {
                val gpuInfo = loaded.getOrThrow()
                val attempt = runCatching { gpu.segment(dogBmp) }
                attempt.onSuccess { res ->
                    Log.i(
                        TAG,
                        "QSEG GPU runtime=${res.runtime} pre=${res.preprocessMs}ms infer=${res.inferenceMs}ms " +
                            "shares=${res.shares.filter { it.fraction > 0f }.joinToString { "${it.label}:${it.percentLabel}" }}",
                    )
                    val dogShare = res.shares.first { it.classIndex == 12 }
                    assertTrue("GPU 狗类占比应 > 0.25，实际 ${dogShare.percentLabel}", dogShare.fraction > 0.25f)
                }.onFailure { t ->
                    Log.w(TAG, "QSEG GPU runtime=${gpuInfo.runtime} segment failed: ${t.javaClass.simpleName}: ${t.message}")
                    throw t
                }
            } else {
                Log.w(TAG, "QSEG GPU load failed, engine reported: ${loaded.exceptionOrNull()?.message}")
            }
        } finally {
            gpu.unload()
        }
    }

    companion object {
        private const val TAG = "FERN_QUANT"
    }
}
