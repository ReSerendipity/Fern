package com.reserendipity.fern

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.reserendipity.fern.core.engine.segment.TfliteSegmentationEngine
import com.reserendipity.fern.core.engine.tflite.TfliteDetectionEngine
import com.reserendipity.fern.core.engine.tflite.TfliteEngine
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.Locale

/** 页面引擎（TfliteEngine / Detection / Segmentation）CPU 与 GPU（CompiledModel OpenCL）真实推理对比。 */
@RunWith(AndroidJUnit4::class)
class GpuPageVerificationInstrumentedTest {

    private val ctx = InstrumentationRegistry.getInstrumentation().targetContext
    private val root = File(ctx.filesDir, "bench")

    private fun log(msg: String) = Log.i("FERN_VERIFY", msg)

    private fun loadBitmap(rel: String): Bitmap? {
        val f = File(root, rel)
        if (!f.exists()) return null
        return BitmapFactory.decodeFile(f.absolutePath)
    }

    @Test
    fun verifyLitertClassifyCpuVsGpu() {
        val bmp = loadBitmap("images/fern_dog.jpg") ?: return
        val model = File(root, "tflite/mobilenetv4.tflite").absolutePath
        val cpu = TfliteEngine(ctx)
        val gpu = TfliteEngine(ctx)
        try {
            val cLoad = cpu.load(model, 4, preferGpu = false).getOrThrow()
            var cRes = cpu.classify(bmp) // 预热，不计入统计
            val cTimes = ArrayList<Long>()
            repeat(5) {
                cRes = cpu.classify(bmp)
                cTimes.add(cRes.inferenceMs)
            }
            log("CLS CPU load=${cLoad.loadMs}ms median=${cTimes.sorted()[2]}ms runs=$cTimes runtime=${cRes.runtime} top=${cRes.predictions.take(3).joinToString { "${it.label}:${"%.3f".format(Locale.US, it.probability)}" }}")
            val gLoad = gpu.load(model, 4, preferGpu = true).getOrThrow()
            var gRes = gpu.classify(bmp) // 预热（首次含 shader 编译），不计入统计
            val gTimes = ArrayList<Long>()
            repeat(5) {
                gRes = gpu.classify(bmp)
                gTimes.add(gRes.inferenceMs)
            }
            log("CLS GPU load=${gLoad.loadMs}ms median=${gTimes.sorted()[2]}ms runs=$gTimes runtime=${gRes.runtime} top=${gRes.predictions.take(3).joinToString { "${it.label}:${"%.3f".format(Locale.US, it.probability)}" }}")
            val same = cRes.predictions.firstOrNull()?.label == gRes.predictions.firstOrNull()?.label
            log("CLS COMPARE top1Same=$same cpuTop1=${cRes.predictions.firstOrNull()?.label} gpuTop1=${gRes.predictions.firstOrNull()?.label}")
        } finally {
            cpu.unload()
            gpu.unload()
        }
    }

    @Test
    fun verifyLitertDetectCpuVsGpu() {
        val bmp = loadBitmap("images/fern_dog.jpg") ?: return
        val model = File(root, "detect/efficientdet_lite0_detection.tflite").absolutePath
        val cpu = TfliteDetectionEngine(ctx)
        val gpu = TfliteDetectionEngine(ctx)
        try {
            val cLoad = cpu.load(model, 4, preferGpu = false).getOrThrow()
            var cRes = cpu.detect(bmp)
            val cTimes = ArrayList<Long>()
            repeat(5) {
                cRes = cpu.detect(bmp)
                cTimes.add(cRes.inferenceMs)
            }
            log("DET CPU load=${cLoad.loadMs}ms median=${cTimes.sorted()[2]}ms runs=$cTimes runtime=${cRes.runtime} dtype=${cRes.inputDtype} count=${cRes.objects.size} top=${cRes.objects.take(3).joinToString { "${it.label}:${"%.3f".format(Locale.US, it.score)}" }}")
            val gLoad = gpu.load(model, 4, preferGpu = true).getOrThrow()
            var gRes = gpu.detect(bmp)
            val gTimes = ArrayList<Long>()
            repeat(5) {
                gRes = gpu.detect(bmp)
                gTimes.add(gRes.inferenceMs)
            }
            log("DET GPU load=${gLoad.loadMs}ms median=${gTimes.sorted()[2]}ms runs=$gTimes runtime=${gRes.runtime} count=${gRes.objects.size} top=${gRes.objects.take(3).joinToString { "${it.label}:${"%.3f".format(Locale.US, it.score)}" }}")
            val cTop = cRes.objects.maxByOrNull { it.score }
            val gTop = gRes.objects.maxByOrNull { it.score }
            log("DET COMPARE cpuTop=${cTop?.label}:${cTop?.score} gpuTop=${gTop?.label}:${gTop?.score}")
        } finally {
            cpu.unload()
            gpu.unload()
        }
    }

    @Test
    fun verifyLitertSegmentCpuVsGpu() {
        val bmp = loadBitmap("images/fern_portrait.png") ?: return
        val model = File(root, "segment/selfie_multiclass.tflite").absolutePath
        val cpu = TfliteSegmentationEngine(ctx)
        val gpu = TfliteSegmentationEngine(ctx)
        try {
            val cLoad = cpu.load(model, 4, preferGpu = false).getOrThrow()
            var cRes = cpu.segment(bmp)
            val cTimes = ArrayList<Long>()
            repeat(3) {
                cRes = cpu.segment(bmp)
                cTimes.add(cRes.inferenceMs)
            }
            log("SEG CPU load=${cLoad.loadMs}ms median=${cTimes.sorted()[1]}ms runs=$cTimes runtime=${cRes.runtime} shares=${cRes.shares.joinToString { "${it.label}:${it.percentLabel}" }}")
            val gLoad = gpu.load(model, 4, preferGpu = true).getOrThrow()
            var gRes = gpu.segment(bmp)
            val gTimes = ArrayList<Long>()
            repeat(5) {
                gRes = gpu.segment(bmp)
                gTimes.add(gRes.inferenceMs)
            }
            log("SEG GPU load=${gLoad.loadMs}ms median=${gTimes.sorted()[2]}ms runs=$gTimes runtime=${gRes.runtime} shares=${gRes.shares.joinToString { "${it.label}:${it.percentLabel}" }}")
            val diff = cRes.shares.indices.maxOfOrNull { kotlin.math.abs(cRes.shares[it].fraction - gRes.shares[it].fraction) } ?: 0f
            val maskDiff = cRes.mask.indices.count { cRes.mask[it] != gRes.mask[it] }
            log("SEG COMPARE maxShareDiff=${"%.4f".format(Locale.US, diff)} maskDiffPixels=$maskDiff/${cRes.mask.size}")
        } finally {
            cpu.unload()
            gpu.unload()
        }
    }
}
