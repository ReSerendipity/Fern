package com.reserendipity.fern

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.reserendipity.fern.core.data.DownloadManager
import com.reserendipity.fern.core.model.DownloadSource
import com.reserendipity.fern.core.model.ModelCatalog
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.IOException

/**
 * 真机/仪器验证（F-08）：DownloadManager 的可用空间探测支持注入，
 * 用 usableBytes = 0 在设备上直接触发低存储预检拒绝，确认不会发起网络请求、不会创建 .part 文件。
 *
 * 注意：`connectedDebugAndroidTest` 默认会在测试结束后卸载 app，连同 /data/user/0 下的已安装模型一起清除。
 * 务必使用 `adb shell am instrument -w` 直接运行，或仅在空数据的测试设备上执行，切勿在存有用户模型的设备上直接跑该任务。
 */
@RunWith(AndroidJUnit4::class)
class DownloadLowSpaceInstrumentedTest {

    @Test
    fun lowStorageRejectsBeforeNetworkAndWritesNothing() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(context.cacheDir, "low-space-instrumented").apply {
            deleteRecursively()
            mkdirs()
        }
        var urlRequested = false
        val manager = DownloadManager(
            rootDir = root,
            usableBytes = { 0L },
            urlFor = { _, _, _ ->
                urlRequested = true
                "https://example.invalid/should-not-request"
            },
        )
        val model = ModelCatalog.models.first { it.id == "qwen3-0.6b-q4km" }

        val error = try {
            runBlocking { manager.download(model, DownloadSource.HF_MIRROR) { } }
            null
        } catch (e: IOException) {
            e
        }

        val message = error?.message.orEmpty()
        assertTrue("应抛出存储空间不足，实际：${error ?: "无异常"}", message.contains("存储空间不足"))
        assertTrue("错误应包含 128 MB 余量说明，实际：$message", message.contains("另需预留"))
        assertFalse("低空间预检失败时不应发起网络请求", urlRequested)
        val modelDir = File(root, model.id)
        val leftovers = if (modelDir.exists()) modelDir.listFiles()?.toList().orEmpty() else emptyList()
        assertTrue("低空间预检失败时不应写入任何文件，实际：$leftovers", leftovers.isEmpty())
        root.deleteRecursively()
    }
}
