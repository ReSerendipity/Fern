package com.reserendipity.fern

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.reserendipity.fern.core.engine.llama.GenParams
import com.reserendipity.fern.core.engine.llama.GgufBackend
import com.reserendipity.fern.core.engine.llama.LlamaEngine
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * 真机/仪器验证（F-01/F-02）：GGUF 引擎在同一次生成期间并发 cancel + unload，
 * 验证 JNI 句柄表改为 shared_ptr 后不会因 UAF 崩溃，生成线程能在超时内正常退出。
 * 使用已安装的 Qwen3-0.6B GGUF（CPU 静态库，避免 GPU/NPU 启动差异）；模型缺失时跳过。
 *
 * 注意：`connectedDebugAndroidTest` 默认会在测试结束后卸载 app，连同 /data/user/0 下的已安装模型一起清除。
 * 务必使用 `adb shell am instrument -w` 直接运行，或仅在空数据的测试设备上执行，切勿在存有用户模型的设备上直接跑该任务。
 */
@RunWith(AndroidJUnit4::class)
class LlamaConcurrentStressInstrumentedTest {

    @Test
    fun concurrentGenerateCancelUnloadSurvives() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val model = File(
            File(context.filesDir, "models/qwen3-0.6b-q4km"),
            "Qwen3-0.6B-Q4_K_M.gguf",
        )
        assumeTrue("Qwen3-0.6B GGUF 未安装，跳过并发压测", model.exists() && model.length() > 0L)

        val engine = LlamaEngine(snapdragonRuntimeAllowed = false)
        try {
            repeat(4) { round ->
                val loaded = engine.load(
                    path = model.absolutePath,
                    nThreads = 2,
                    nCtx = 1024,
                    nBatch = 256,
                    backend = GgufBackend.CPU,
                )
                assertTrue("第 $round 轮加载失败：${loaded.exceptionOrNull()?.message}", loaded.isSuccess)

                val genError = AtomicReference<Throwable?>(null)
                val genDone = CountDownLatch(1)
                val genStarted = CountDownLatch(1)
                val generator = Thread({
                    try {
                        engine.generate(
                            prompt = "Count from one to twenty slowly.",
                            params = GenParams(maxTokens = 96, temperature = 0.7f, topP = 0.9f, topK = 40, repeatPenalty = 1.1f),
                            onToken = { genStarted.countDown() },
                        )
                    } catch (t: Throwable) {
                        genError.set(t)
                    } finally {
                        genDone.countDown()
                    }
                }, "fern-gen-$round").apply { isDaemon = true }

                val canceller = Thread({
                    repeat(20) {
                        engine.cancel()
                        Thread.sleep(3)
                    }
                }, "fern-cancel-$round").apply { isDaemon = true }
                val unloader = Thread({
                    repeat(3) {
                        engine.unload()
                        Thread.sleep(8)
                    }
                }, "fern-unload-$round").apply { isDaemon = true }

                generator.start()
                assertTrue("第 $round 轮生成未在 20 秒内开始", genStarted.await(20, TimeUnit.SECONDS))
                canceller.start()
                unloader.start()

                assertTrue("第 $round 轮生成线程未在 15 秒内退出", genDone.await(15, TimeUnit.SECONDS))
                canceller.join(5_000)
                unloader.join(5_000)
                assertNull("第 $round 轮生成抛出异常：${genError.get()}", genError.get())
            }
        } finally {
            engine.unload()
        }
    }
}
