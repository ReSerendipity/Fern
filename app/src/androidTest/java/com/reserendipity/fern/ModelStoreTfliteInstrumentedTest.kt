package com.reserendipity.fern

import android.content.ContextWrapper
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.reserendipity.fern.core.data.ModelStore
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelProbe
import com.reserendipity.fern.core.model.ModelTask
import com.reserendipity.fern.core.model.TfliteTaskProbe
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * 真机验证：用 bench 目录里的真实 .tflite 模型验证导入任务推断（分类 / 检测 / 分割）与历史 CLASSIFY 记录迁移。
 * bench 模型缺失时自动跳过，不污染应用真实的 files/models 目录（使用 cacheDir 下的隔离目录）。
 */
@RunWith(AndroidJUnit4::class)
class ModelStoreTfliteInstrumentedTest {

    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val bench = File(context.filesDir, "bench")

    private class FakeContext(private val dir: File) : ContextWrapper(null) {
        override fun getFilesDir(): File = dir
    }

    private fun requireModel(rel: String): File {
        val f = File(bench, rel)
        assumeTrue("缺少基准模型 $rel，跳过", f.exists() && f.length() > 0L)
        return f
    }

    @Test
    fun realTfliteModels_areInferredAsClassifyDetectSegment() {
        val cases = listOf(
            "tflite/mobilenetv4.tflite" to ModelTask.CLASSIFY,
            "detect/efficientdet_lite0_detection.tflite" to ModelTask.DETECT,
            "segment/selfie_multiclass.tflite" to ModelTask.SEGMENT,
        )
        var checked = 0
        for ((rel, expected) in cases) {
            val file = File(bench, rel)
            if (!file.exists() || file.length() == 0L) continue
            val actual = TfliteTaskProbe.probeFile(file).getOrThrow()
            assertEquals("$rel inferred task", expected, actual)
            checked++
        }
        assumeTrue("bench 目录没有可用的 .tflite 模型，跳过", checked > 0)
    }

    @Test
    fun importAndHistoricalReclassify_useRealTensorContract() {
        val mobile = requireModel("tflite/mobilenetv4.tflite")
        val detect = requireModel("detect/efficientdet_lite0_detection.tflite")
        val segment = requireModel("segment/selfie_multiclass.tflite")
        val tempRoot = File(context.cacheDir, "model_store_tflite_test").apply {
            deleteRecursively()
            mkdirs()
        }
        val isolatedFiles = File(tempRoot, "files").apply { mkdirs() }
        val store = ModelStore(FakeContext(isolatedFiles))
        try {
            val inputDir = File(tempRoot, "inputs").apply { mkdirs() }
            fun importCopy(src: File, name: String): ModelTask {
                val tmp = File(inputDir, name)
                src.copyTo(tmp, overwrite = true)
                val probe = ModelProbe.probe(tmp)
                assertEquals(ModelFormat.TFLITE, probe.format)
                val rec = store.registerImport(tmp, probe)
                assertNotNull("registerImport failed for $name", rec)
                return rec!!.task
            }
            assertEquals(ModelTask.CLASSIFY, importCopy(mobile, "mobile.tflite"))
            assertEquals(ModelTask.DETECT, importCopy(detect, "detect.tflite"))
            assertEquals(ModelTask.SEGMENT, importCopy(segment, "segment.tflite"))
            assertEquals(3, store.installed.value.size)

            // 模拟旧版本写下的 installed.json：detect.tflite 被一律登记为 CLASSIFY
            val importsDir = File(store.rootDir, "imports")
            val oldDetect = File(importsDir, "old-detect.tflite")
            detect.copyTo(oldDetect, overwrite = true)
            val arr = JSONArray()
            val o = JSONObject()
            o.put("id", "import-old-detect.tflite")
            o.put("name", "old-detect.tflite")
            o.put("task", ModelTask.CLASSIFY.name)
            o.put("formatId", ModelFormat.TFLITE.id)
            o.put("dir", importsDir.absolutePath)
            o.put("entryFile", oldDetect.absolutePath)
            o.put("sizeBytes", oldDetect.length())
            o.put("addedAt", 1L)
            o.put("sourceLabel", "本地导入")
            o.put("summary", "旧版摘要")
            o.put("fromCatalog", false)
            arr.put(o)
            File(store.rootDir, "installed.json").writeText(arr.toString(), Charsets.UTF_8)
            val reopened = ModelStore(FakeContext(isolatedFiles))
            assertEquals(ModelTask.CLASSIFY, reopened.installed.value.single().task)

            assertTrue(reopened.reclassifyImportedTflite())
            val migrated = reopened.installed.value.single()
            assertEquals(ModelTask.DETECT, migrated.task)
            assertTrue(migrated.summary.contains("目标检测"))
            // 每个进程只迁移一次
            assertTrue(!reopened.reclassifyImportedTflite())
        } finally {
            tempRoot.deleteRecursively()
        }
    }
}
