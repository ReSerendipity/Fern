package com.reserendipity.fern

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.reserendipity.fern.core.engine.tflite.TfliteEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.Locale

/**
 * 真机验证 LiteRT NCHW 输入链路（P0-A）：
 *  - litert-community MobileNet-v2 int8 channelwise：输入 int8 [1,3,224,224] NCHW（ImageNet mean/std 域，
 *    scale=0.017586、zp=-14），输出 int8 logits [1,1000]（scale=0.065948、zp=-82）→ 狗图 golden retriever、
 *    人像 lab coat（与主机探针一致）。
 *  - Arm MobileNetV3-Small int8：输入 float32 [1,3,224,224] NCHW（ImageNet mean/std），输出 int8 logits [1,1000]
 *    （scale=0.165593、zp=-14）→ 狗图 golden retriever（>0.9）、人像 lab coat。
 * 两个模型都记录 CPU 与 GPU（OpenCL；模型不支持 GPU 或运行失败时由引擎自动回退 CPU，
 * runtime 标注「GPU 不可用回退」/「GPU 运行失败回退」）的 Top-1、概率、耗时与 runtime。
 *
 * 模型与图片由 adb 预置到应用私有目录（缺失时本测试跳过，不影响 CI）：
 *   files/bench/quant/mobilenet_v2_int8_channelwise.tflite、mobilenetv3_small_int8.tflite、imagenet_classes.txt
 *   files/bench/images/fern_dog.jpg、fern_portrait.png
 */
@RunWith(AndroidJUnit4::class)
class TfliteNchwInstrumentedTest {

    private val ctx = InstrumentationRegistry.getInstrumentation().targetContext
    private val bench = File(ctx.filesDir, "bench")
    private val quantDir = File(bench, "quant")

    private fun loadBitmap(name: String) = File(bench, "images/$name")
        .takeIf { it.exists() }
        ?.let { BitmapFactory.decodeFile(it.absolutePath) }

    private fun topString(res: com.reserendipity.fern.core.engine.classify.ClassifyResult): String =
        res.predictions.take(3).joinToString { "${it.label}:${"%.4f".format(Locale.US, it.probability)}" }

    @Test
    fun classifyNchwInt8MobileNetV2CpuAndGpu() {
        val model = File(quantDir, "mobilenet_v2_int8_channelwise.tflite")
        val dog = loadBitmap("fern_dog.jpg")
        val portrait = loadBitmap("fern_portrait.png")
        assumeTrue("NCHW int8 分类模型或测试图片未预置，跳过", model.exists() && dog != null && portrait != null)
        val dogBmp = dog!!
        val portraitBmp = portrait!!

        val cpu = TfliteEngine(ctx)
        try {
            val info = cpu.load(model.absolutePath, 4, preferGpu = false).getOrThrow()
            Log.i(TAG, "NCHW-V2 CPU load=${info.loadMs}ms ${info.summaryLine}")
            assertTrue("输入应为 int8 量化：${info.summaryLine}", info.inputDtype?.contains("int8") == true)
            assertEquals("NCHW", info.inputLayout)
            assertEquals("1×3×224×224", info.inputShape)
            assertEquals("1×1000", info.outputShape)
            assertEquals("imagenet_classes.txt", info.labelsFile)

            val dogRes = cpu.classify(dogBmp)
            val dogTop = dogRes.predictions.first()
            Log.i(TAG, "NCHW-V2 CPU dog load=${info.loadMs}ms pre=${dogRes.preprocessMs}ms infer=${dogRes.inferenceMs}ms " +
                "dtype=${dogRes.inputDtype} layout=${dogRes.inputLayout} runtime=${dogRes.runtime} top=${topString(dogRes)}")
            assertEquals("NCHW", dogRes.inputLayout)
            assertEquals("golden retriever", dogTop.label)
            assertTrue("狗图 Top-1 概率应 > 0.4，实际 ${dogTop.probability}", dogTop.probability > 0.4f)

            val portraitRes = cpu.classify(portraitBmp)
            val portraitTop = portraitRes.predictions.first()
            Log.i(TAG, "NCHW-V2 CPU portrait pre=${portraitRes.preprocessMs}ms infer=${portraitRes.inferenceMs}ms " +
                "top=${topString(portraitRes)}")
            // int8 channelwise 对这张合成人像的置信度本就偏低（主机 lab coat 0.0678），断言 Top-3 含 lab coat 即可
            val portraitTop3 = portraitRes.predictions.take(3).map { it.label }
            assertTrue("人像 Top-3 应含 lab coat，实际 $portraitTop3", "lab coat" in portraitTop3)
            assertTrue("人像 Top-1 概率应 > 0.03，实际 ${portraitTop.probability}", portraitTop.probability > 0.03f)
        } finally {
            cpu.unload()
        }

        // GPU（OpenCL）为可选项：模型卡标注不支持 GPU；记录实际行为，引擎应回退 CPU 而不是失败
        val gpu = TfliteEngine(ctx)
        try {
            val loaded = gpu.load(model.absolutePath, 4, preferGpu = true)
            if (loaded.isSuccess) {
                val gpuInfo = loaded.getOrThrow()
                Log.i(TAG, "NCHW-V2 GPU load=${gpuInfo.loadMs}ms runtime=${gpuInfo.runtime}")
                val attempt = runCatching { gpu.classify(dogBmp) }
                attempt.onSuccess { res ->
                    Log.i(TAG, "NCHW-V2 GPU runtime=${res.runtime} pre=${res.preprocessMs}ms infer=${res.inferenceMs}ms " +
                        "top=${topString(res)}")
                    assertEquals("golden retriever", res.predictions.first().label)
                    assertTrue(
                        "GPU/回退路径狗图 Top-1 概率应 > 0.4，实际 ${res.predictions.first().probability}",
                        res.predictions.first().probability > 0.4f,
                    )
                }.onFailure { t ->
                    Log.w(TAG, "NCHW-V2 GPU runtime=${gpuInfo.runtime} classify failed: ${t.javaClass.simpleName}: ${t.message}")
                    throw t
                }
            } else {
                Log.w(TAG, "NCHW-V2 GPU load failed, engine reported: ${loaded.exceptionOrNull()?.message}")
            }
        } finally {
            gpu.unload()
        }
    }

    @Test
    fun classifyNchwFloatInputInt8OutputMobileNetV3CpuAndGpu() {
        val model = File(quantDir, "mobilenetv3_small_int8.tflite")
        val dog = loadBitmap("fern_dog.jpg")
        val portrait = loadBitmap("fern_portrait.png")
        assumeTrue("NCHW float32 分类模型或测试图片未预置，跳过", model.exists() && dog != null && portrait != null)
        val dogBmp = dog!!
        val portraitBmp = portrait!!

        val cpu = TfliteEngine(ctx)
        try {
            val info = cpu.load(model.absolutePath, 4, preferGpu = false).getOrThrow()
            Log.i(TAG, "NCHW-V3 CPU load=${info.loadMs}ms ${info.summaryLine}")
            assertEquals("float32", info.inputDtype)
            assertEquals("NCHW", info.inputLayout)
            assertEquals("1×3×224×224", info.inputShape)
            assertEquals("1×1000", info.outputShape)
            assertEquals("imagenet_classes.txt", info.labelsFile)

            val dogRes = cpu.classify(dogBmp)
            val dogTop = dogRes.predictions.first()
            Log.i(TAG, "NCHW-V3 CPU dog load=${info.loadMs}ms pre=${dogRes.preprocessMs}ms infer=${dogRes.inferenceMs}ms " +
                "dtype=${dogRes.inputDtype} layout=${dogRes.inputLayout} runtime=${dogRes.runtime} top=${topString(dogRes)}")
            assertEquals("NCHW", dogRes.inputLayout)
            assertEquals("float32", dogRes.inputDtype)
            assertEquals("golden retriever", dogTop.label)
            assertTrue("狗图 Top-1 概率应 > 0.9，实际 ${dogTop.probability}", dogTop.probability > 0.9f)

            val portraitRes = cpu.classify(portraitBmp)
            val portraitTop = portraitRes.predictions.first()
            Log.i(TAG, "NCHW-V3 CPU portrait pre=${portraitRes.preprocessMs}ms infer=${portraitRes.inferenceMs}ms " +
                "top=${topString(portraitRes)}")
            assertEquals("lab coat", portraitTop.label)
            assertTrue("人像 Top-1 概率应 > 0.2，实际 ${portraitTop.probability}", portraitTop.probability > 0.2f)
        } finally {
            cpu.unload()
        }

        // GPU（OpenCL）为可选项：记录实际行为；若 GPU 能加载/运行则验证 Top-1 与 CPU 一致
        val gpu = TfliteEngine(ctx)
        try {
            val loaded = gpu.load(model.absolutePath, 4, preferGpu = true)
            if (loaded.isSuccess) {
                val gpuInfo = loaded.getOrThrow()
                Log.i(TAG, "NCHW-V3 GPU load=${gpuInfo.loadMs}ms runtime=${gpuInfo.runtime}")
                val attempt = runCatching { gpu.classify(dogBmp) }
                attempt.onSuccess { res ->
                    Log.i(TAG, "NCHW-V3 GPU runtime=${res.runtime} pre=${res.preprocessMs}ms infer=${res.inferenceMs}ms " +
                        "top=${topString(res)}")
                    assertEquals("golden retriever", res.predictions.first().label)
                    assertTrue(
                        "GPU/回退路径狗图 Top-1 概率应 > 0.9，实际 ${res.predictions.first().probability}",
                        res.predictions.first().probability > 0.9f,
                    )
                }.onFailure { t ->
                    Log.w(TAG, "NCHW-V3 GPU runtime=${gpuInfo.runtime} classify failed: ${t.javaClass.simpleName}: ${t.message}")
                    throw t
                }
            } else {
                Log.w(TAG, "NCHW-V3 GPU load failed, engine reported: ${loaded.exceptionOrNull()?.message}")
            }
        } finally {
            gpu.unload()
        }
    }

    companion object {
        private const val TAG = "FERN_NCHW"
    }
}