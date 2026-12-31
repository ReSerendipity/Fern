package com.reserendipity.fern.core.data

import com.reserendipity.fern.core.model.CatalogModel
import com.reserendipity.fern.core.model.DownloadSource
import com.reserendipity.fern.core.model.ModelFormat
import com.reserendipity.fern.core.model.ModelTask
import com.reserendipity.fern.core.model.RemoteFile
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.io.OutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/** 纯 JVM 测试：用本地 HTTP 桩验证下载完整性、跳过重下、Range 续传、Content-Range 校验与取消。 */
class DownloadManagerTest {

    @get:Rule
    val tmp = TemporaryFolder()

    private data class StubRequest(
        val method: String,
        val path: String,
        val headers: Map<String, String>,
    )

    private class StubServer(
        private val handler: (StubRequest, OutputStream) -> Unit,
    ) : Closeable {
        val socket = ServerSocket(0, 50, InetAddress.getByName("127.0.0.1"))
        private val executor = Executors.newCachedThreadPool { r ->
            Thread(r, "stub-http-worker").apply { isDaemon = true }
        }

        @Volatile
        private var closed = false
        val requests = CopyOnWriteArrayList<StubRequest>()

        init {
            Thread({
                while (!closed) {
                    val client = try {
                        socket.accept()
                    } catch (_: Exception) {
                        break
                    }
                    executor.execute {
                        client.use { s ->
                            try {
                                val reader = s.getInputStream().bufferedReader(Charsets.ISO_8859_1)
                                val line = reader.readLine() ?: return@use
                                val parts = line.split(" ")
                                val headers = linkedMapOf<String, String>()
                                while (true) {
                                    val h = reader.readLine() ?: break
                                    if (h.isEmpty()) break
                                    val idx = h.indexOf(':')
                                    if (idx > 0) headers[h.substring(0, idx).trim().lowercase()] = h.substring(idx + 1).trim()
                                }
                                val req = StubRequest(
                                    method = parts.getOrElse(0) { "" },
                                    path = parts.getOrElse(1) { "" },
                                    headers = headers,
                                )
                                requests += req
                                handler(req, s.getOutputStream())
                            } catch (_: Exception) {
                                // 客户端取消/断开导致的异常在测试中属正常现象
                            }
                        }
                    }
                }
            }, "stub-http-accept").apply {
                isDaemon = true
                start()
            }
        }

        fun url(path: String): String = "http://127.0.0.1:${socket.localPort}$path"

        override fun close() {
            closed = true
            runCatching { socket.close() }
            executor.shutdownNow()
        }
    }

    private fun respond(
        out: OutputStream,
        code: Int,
        reason: String,
        body: ByteArray,
        headers: Map<String, String> = emptyMap(),
    ) {
        val head = buildString {
            append("HTTP/1.1 ").append(code).append(' ').append(reason).append("\r\n")
            headers.forEach { (k, v) -> append(k).append(": ").append(v).append("\r\n") }
            append("Content-Length: ").append(body.size).append("\r\n")
            append("Connection: close\r\n\r\n")
        }
        out.write(head.toByteArray(Charsets.ISO_8859_1))
        out.write(body)
        out.flush()
    }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it.toInt() and 0xFF) }

    private fun modelFor(id: String, fileName: String, data: ByteArray): CatalogModel {
        val remote = RemoteFile(fileName, data.size.toLong(), sha256(data))
        return CatalogModel(
            id = id,
            name = "Test $id",
            task = ModelTask.CLASSIFY,
            format = ModelFormat.TFLITE,
            paramsLabel = "test",
            description = "test model",
            files = listOf(remote),
            sources = mapOf(DownloadSource.HF_MIRROR to "test/repo"),
            entryFile = fileName,
            recommendedRam = "≥ 1 GB",
            tags = emptyList(),
            license = "test",
        )
    }

    private fun managerFor(root: File, url: String, retryDelayMs: Long = 1L): DownloadManager =
        DownloadManager(
            rootDir = root,
            nowMs = { 0L },
            retryBaseDelayMs = retryDelayMs,
            urlFor = { _, _, _ -> url },
        )

    private fun managerWithSpace(root: File, url: String, usableBytes: Long): DownloadManager =
        DownloadManager(
            rootDir = root,
            nowMs = { 0L },
            retryBaseDelayMs = 1L,
            urlFor = { _, _, _ -> url },
            usableBytes = { usableBytes },
        )

    @Test
    fun insufficient_space_fails_fast_without_network() = runBlocking {
        val payload = ByteArray(4096) { (it % 29).toByte() }
        val model = modelFor("no-space", "nospace.bin", payload)
        StubServer { _, out -> respond(out, 500, "Should Not Be Called", ByteArray(0)) }.use { server ->
            val root = tmp.newFolder("nospace-root")
            // 可用空间远小于所需字节 + 128MB 余量 → 下载开始前就应失败，不发起任何网络请求
            try {
                managerWithSpace(root, server.url("/nospace.bin"), usableBytes = 1024L)
                    .download(model, DownloadSource.HF_MIRROR) {}
                fail("expected IOException")
            } catch (e: IOException) {
                assertTrue(e.message.orEmpty().contains("存储空间不足"))
            }
            assertEquals(0, server.requests.size)
            assertFalse(File(root, "no-space/nospace.bin").exists())
            assertFalse(File(root, "no-space/nospace.bin.part").exists())
        }
    }

    @Test
    fun space_check_skips_complete_files_and_counts_partial_bytes() = runBlocking {
        val payload = ByteArray(4096) { (it % 37).toByte() }
        val model = modelFor("space-ok", "spaceok.bin", payload)
        StubServer { _, out -> respond(out, 200, "OK", payload) }.use { server ->
            val root = tmp.newFolder("space-ok-root")
            val dir = File(root, "space-ok").apply { mkdirs() }
            File(dir, "spaceok.bin.part").writeBytes(payload.copyOf(2048))
            // 还需 2048 字节 + 128MB 余量；给 128MB + 4096 字节 → 应通过预检并续传成功
            managerWithSpace(root, server.url("/spaceok.bin"), usableBytes = 128L * 1024 * 1024 + 4096L)
                .download(model, DownloadSource.HF_MIRROR) {}
            assertArrayEquals(payload, File(dir, "spaceok.bin").readBytes())
            assertEquals(1, server.requests.size)
            assertTrue(server.requests[0].headers.containsKey("range"))
        }
    }

    @Test
    fun download_writes_verified_file_and_reports_progress() = runBlocking {
        val payload = ByteArray(128 * 1024) { (it % 251).toByte() }
        val model = modelFor("valid", "valid.bin", payload)
        StubServer { _, out -> respond(out, 200, "OK", payload) }.use { server ->
            val root = tmp.newFolder("valid-root")
            val progressCount = mutableListOf<Float>()
            managerFor(root, server.url("/valid.bin")).download(model, DownloadSource.HF_MIRROR) {
                progressCount += it.overallFraction
            }
            val dest = File(root, "valid/valid.bin")
            assertTrue(dest.exists())
            assertArrayEquals(payload, dest.readBytes())
            assertEquals(1, server.requests.size)
            assertTrue(progressCount.isNotEmpty())
            assertEquals(1f, progressCount.last())
        }
    }

    @Test
    fun valid_existing_file_is_skipped_without_network() = runBlocking {
        val payload = ByteArray(4096) { (it % 97).toByte() }
        val model = modelFor("skip", "skip.bin", payload)
        StubServer { _, out -> respond(out, 500, "Should Not Be Called", ByteArray(0)) }.use { server ->
            val root = tmp.newFolder("skip-root")
            val dest = File(root, "skip/skip.bin")
            dest.parentFile?.mkdirs()
            dest.writeBytes(payload)
            managerFor(root, server.url("/skip.bin")).download(model, DownloadSource.HF_MIRROR) {}
            assertEquals(0, server.requests.size)
            assertArrayEquals(payload, dest.readBytes())
        }
    }

    @Test
    fun same_size_corrupted_file_is_deleted_and_redownloaded() = runBlocking {
        val payload = ByteArray(4096) { (it % 53).toByte() }
        val corrupted = ByteArray(4096) { 7 }
        val model = modelFor("corrupt", "corrupt.bin", payload)
        StubServer { _, out -> respond(out, 200, "OK", payload) }.use { server ->
            val root = tmp.newFolder("corrupt-root")
            val dest = File(root, "corrupt/corrupt.bin")
            dest.parentFile?.mkdirs()
            dest.writeBytes(corrupted)
            managerFor(root, server.url("/corrupt.bin")).download(model, DownloadSource.HF_MIRROR) {}
            assertEquals(1, server.requests.size)
            assertArrayEquals(payload, dest.readBytes())
        }
    }

    @Test
    fun truncated_download_is_retried_and_then_succeeds() = runBlocking {
        val payload = ByteArray(4096) { (it % 31).toByte() }
        val model = modelFor("retry-size", "retry.bin", payload)
        val attempts = AtomicInteger()
        StubServer { _, out ->
            if (attempts.getAndIncrement() == 0) {
                respond(out, 200, "OK", payload.copyOf(1024))
            } else {
                respond(out, 200, "OK", payload)
            }
        }.use { server ->
            val root = tmp.newFolder("retry-root")
            managerFor(root, server.url("/retry.bin")).download(model, DownloadSource.HF_MIRROR) {}
            assertEquals(2, attempts.get())
            assertArrayEquals(payload, File(root, "retry-size/retry.bin").readBytes())
        }
    }

    @Test
    fun sha256_mismatch_fails_after_three_attempts_and_cleans_partial() = runBlocking {
        val payload = ByteArray(4096) { (it % 41).toByte() }
        val wrong = payload.copyOf().also { it[100] = (it[100] + 1).toByte() }
        val model = modelFor("bad-hash", "bad.bin", payload)
        val attempts = AtomicInteger()
        StubServer { _, out ->
            attempts.incrementAndGet()
            respond(out, 200, "OK", wrong)
        }.use { server ->
            val root = tmp.newFolder("badhash-root")
            try {
                managerFor(root, server.url("/bad.bin")).download(model, DownloadSource.HF_MIRROR) {}
                fail("expected IOException")
            } catch (e: IOException) {
                assertTrue(e.message.orEmpty().contains("SHA-256 校验失败"))
            }
            assertEquals(3, attempts.get())
            val dest = File(root, "bad-hash/bad.bin")
            assertFalse(dest.exists())
            assertFalse(File(dest.path + ".part").exists())
        }
    }

    @Test
    fun range_resume_sends_offset_and_appends_206_body() = runBlocking {
        val payload = ByteArray(4096) { (it % 71).toByte() }
        val model = modelFor("resume", "resume.bin", payload)
        val prefixLen = 1000
        StubServer { req, out ->
            assertEquals("bytes=$prefixLen-", req.headers["range"])
            respond(
                out,
                206,
                "Partial Content",
                payload.copyOfRange(prefixLen, payload.size),
                mapOf("Content-Range" to "bytes $prefixLen-${payload.size - 1}/${payload.size}"),
            )
        }.use { server ->
            val root = tmp.newFolder("resume-root")
            val dir = File(root, "resume").apply { mkdirs() }
            File(dir, "resume.bin.part").writeBytes(payload.copyOf(prefixLen))
            managerFor(root, server.url("/resume.bin")).download(model, DownloadSource.HF_MIRROR) {}
            assertArrayEquals(payload, File(dir, "resume.bin").readBytes())
            assertEquals(1, server.requests.size)
        }
    }

    @Test
    fun mismatched_content_range_discards_partial_and_restarts_from_zero() = runBlocking {
        val payload = ByteArray(4096) { (it % 67).toByte() }
        val model = modelFor("bad-range", "badrange.bin", payload)
        val prefixLen = 1000
        val attempts = AtomicInteger()
        StubServer { req, out ->
            val n = attempts.getAndIncrement()
            if (req.headers.containsKey("range")) {
                respond(
                    out,
                    206,
                    "Partial Content",
                    payload.copyOfRange(prefixLen, payload.size),
                    mapOf("Content-Range" to "bytes 0-${payload.size - 1 - prefixLen}/${payload.size}"),
                )
            } else {
                // 续传范围不符后已删除 .part，第二次应从 0 全量重下
                assertEquals(1, n)
                respond(out, 200, "OK", payload)
            }
        }.use { server ->
            val root = tmp.newFolder("badrange-root")
            val dir = File(root, "bad-range").apply { mkdirs() }
            File(dir, "badrange.bin.part").writeBytes(payload.copyOf(prefixLen))
            managerFor(root, server.url("/badrange.bin")).download(model, DownloadSource.HF_MIRROR) {}
            assertEquals(2, server.requests.size)
            assertTrue(server.requests[0].headers.containsKey("range"))
            assertFalse(server.requests[1].headers.containsKey("range"))
            assertArrayEquals(payload, File(dir, "badrange.bin").readBytes())
        }
    }

    @Test
    fun cancel_interrupts_blocking_read_and_keeps_partial_file() = runBlocking {
        val payload = ByteArray(1024 * 1024) { 1 }
        val model = modelFor("cancel", "cancel.bin", payload)
        val started = CountDownLatch(1)
        StubServer { _, out ->
            val head = "HTTP/1.1 200 OK\r\nContent-Length: ${payload.size}\r\nConnection: close\r\n\r\n"
            out.write(head.toByteArray(Charsets.ISO_8859_1))
            out.write(ByteArray(1024))
            out.flush()
            started.countDown()
            try {
                Thread.sleep(10_000)
            } catch (_: InterruptedException) {
            }
        }.use { server ->
            val root = tmp.newFolder("cancel-root")
            val manager = managerFor(root, server.url("/cancel.bin"), retryDelayMs = 50L)
            val job = launch(Dispatchers.IO) {
                manager.download(model, DownloadSource.HF_MIRROR) {}
            }
            assertTrue("server did not start streaming", started.await(3, TimeUnit.SECONDS))
            delay(150)
            val t0 = System.nanoTime()
            job.cancel()
            job.join()
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000
            assertTrue("cancel took ${elapsedMs}ms", elapsedMs < 3000)
            assertTrue(File(root, "cancel/cancel.bin.part").exists())
        }
    }
}
