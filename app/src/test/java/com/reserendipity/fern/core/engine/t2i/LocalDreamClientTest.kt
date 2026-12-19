package com.reserendipity.fern.core.engine.t2i

import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.util.Base64
import java.util.concurrent.atomic.AtomicReference

/** 用本机临时 HTTP 服务校验 LocalDreamClient 的请求格式、SSE 流式解析与错误映射。 */
class LocalDreamClientTest {

    private data class ResponseSpec(
        val status: String = "200 OK",
        val contentType: String = "text/event-stream",
        val body: String,
    )

    private class Capture {
        @Volatile var requestLine: String = ""
        @Volatile var headers: Map<String, String> = emptyMap()
        @Volatile var body: String = ""
    }

    @Test
    fun generate_streams_progress_and_decodes_complete_raw_rgb() {
        val raw = byteArrayOf(0xFF.toByte(), 0, 0, 1, 2, 3)
        val b64 = Base64.getEncoder().encodeToString(raw)
        val completeJson = JSONObject().apply {
            put("type", "complete")
            put("image", b64)
            put("seed", 123)
            put("width", 2)
            put("height", 1)
            put("channels", 3)
            put("generation_time_ms", 1666)
            put("first_step_time_ms", 280)
        }
        val sse = buildString {
            append("event: progress\n")
            append("data: {\"type\":\"progress\",\"step\":1,\"total_steps\":4}\n\n")
            append("event: progress\n")
            append("data: {\"type\":\"progress\",\"step\":2,\"total_steps\":4}\n\n")
            append("event: complete\n")
            append("data: ").append(completeJson).append("\n\n")
        }

        withServer(ResponseSpec(body = sse)) { port, capture ->
            val client = LocalDreamClient(baseUrl = "http://127.0.0.1:$port")
            val request = T2iRequest(
                prompt = "a photo of a red apple on a wooden table",
                negativePrompt = "lowres",
                steps = 8,
                cfg = 7f,
                seed = 42L,
                width = 512,
                height = 768,
                scheduler = T2iScheduler.EULER_A,
            )
            val progress = mutableListOf<T2iEvent.Progress>()
            val result = runBlocking {
                client.generate(request) { progress += it }
            }

            assertEquals(listOf(T2iEvent.Progress(1, 4), T2iEvent.Progress(2, 4)), progress)
            assertEquals(2, result.image.width)
            assertEquals(1, result.image.height)
            assertArrayEquals(raw, result.image.rgb)
            assertEquals(123L, result.seed)
            assertEquals(1666L, result.generationTimeMs)
            assertEquals(280L, result.firstStepTimeMs)

            assertTrue(capture.requestLine.startsWith("POST /generate HTTP/1.1"))
            assertTrue(capture.headers["content-type"].orEmpty().contains("application/json"))
            assertTrue(capture.headers["accept"].orEmpty().contains("text/event-stream"))
            assertEquals("close", capture.headers["connection"])
            val sent = JSONObject(capture.body)
            assertEquals("a photo of a red apple on a wooden table", sent.getString("prompt"))
            assertEquals("lowres", sent.getString("negative_prompt"))
            assertEquals(8, sent.getInt("steps"))
            assertEquals(7.0, sent.getDouble("cfg"), 0.0001)
            assertEquals(42L, sent.getLong("seed"))
            assertEquals("euler_a", sent.getString("scheduler"))
            assertEquals(512, sent.getInt("width"))
            assertEquals(768, sent.getInt("height"))
            assertTrue(!sent.has("size"))
        }
    }

    @Test
    fun generate_maps_sse_error_event_to_local_dream_exception() {
        val sse = "event: progress\ndata: {\"type\":\"progress\",\"step\":1,\"total_steps\":20}\n\n" +
            "event: error\ndata: {\"type\":\"error\",\"message\":\"模型分辨率不匹配\"}\n\n"
        withServer(ResponseSpec(body = sse)) { port, _ ->
            val error = runCatching {
                runBlocking { LocalDreamClient("http://127.0.0.1:$port").generate(T2iRequest(prompt = "cat")) }
            }.exceptionOrNull()
            assertTrue("实际异常：$error", error is LocalDreamException)
            assertEquals("模型分辨率不匹配", error?.message)
        }
    }

    @Test
    fun generate_maps_http_json_error_body_to_message() {
        val spec = ResponseSpec(
            status = "400 Bad Request",
            contentType = "application/json",
            body = "{\"error\":{\"message\":\"prompt is required\",\"type\":\"invalid_request_error\"}}",
        )
        withServer(spec) { port, _ ->
            val error = runCatching {
                runBlocking { LocalDreamClient("http://127.0.0.1:$port").generate(T2iRequest(prompt = "cat")) }
            }.exceptionOrNull()
            assertTrue(error is LocalDreamException)
            assertTrue(error!!.message!!.contains("HTTP 400"))
            assertTrue(error.message!!.contains("prompt is required"))
        }
    }

    @Test
    fun generate_rejects_non_sse_success_response_and_truncated_stream() {
        withServer(ResponseSpec(contentType = "application/json", body = "{\"error\":\"backend busy\"}")) { port, _ ->
            val error = runCatching {
                runBlocking { LocalDreamClient("http://127.0.0.1:$port").generate(T2iRequest(prompt = "cat")) }
            }.exceptionOrNull()
            assertTrue(error is LocalDreamException)
            assertTrue(error!!.message!!.contains("非流式响应"))
            assertTrue(error.message!!.contains("backend busy"))
        }
        val truncated = "event: progress\ndata: {\"type\":\"progress\",\"step\":1,\"total_steps\":8}\n\n"
        withServer(ResponseSpec(body = truncated)) { port, _ ->
            val error = runCatching {
                runBlocking { LocalDreamClient("http://127.0.0.1:$port").generate(T2iRequest(prompt = "cat")) }
            }.exceptionOrNull()
            assertTrue(error is LocalDreamException)
            assertTrue(error!!.message!!.contains("连接已中断"))
        }
    }

    @Test
    fun probe_uses_health_endpoint_and_accepts_200() {
        withServer(ResponseSpec(status = "200 OK", contentType = "text/plain", body = "")) { port, capture ->
            val result = runBlocking { LocalDreamClient("http://127.0.0.1:$port").probeConnection() }
            assertEquals(T2iConnectionResult.Connected(200), result)
            assertTrue(capture.requestLine.startsWith("GET /health HTTP/1.1"))
        }
    }

    @Test
    fun probe_reports_non_200_health_response_as_unavailable() {
        withServer(ResponseSpec(status = "404 Not Found", contentType = "text/plain", body = "")) { port, _ ->
            val result = runBlocking { LocalDreamClient("http://127.0.0.1:$port").probeConnection() }
            assertTrue("实际结果：$result", result is T2iConnectionResult.Unavailable)
            assertTrue((result as T2iConnectionResult.Unavailable).reason.contains("HTTP 404"))
        }
    }

    @Test
    fun probe_evicts_stale_pooled_connection_between_probes() {
        val server = ServerSocket(0, 4, InetAddress.getByName("127.0.0.1"))
        val thread = Thread {
            try {
                repeat(2) {
                    server.accept().use { socket ->
                        socket.soTimeout = 3000
                        readRequestHead(socket.getInputStream())
                        val out = socket.getOutputStream()
                        // 故意返回 keep-alive 后立即关闭：若客户端复用连接，第二次探测会读到 EOF
                        out.write(
                            "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n"
                                .toByteArray(Charsets.UTF_8)
                        )
                        out.flush()
                    }
                }
            } catch (_: Throwable) {
                // 测试收尾时 server.close() 会打断剩余 accept
            }
        }.apply {
            isDaemon = true
            start()
        }
        try {
            val client = LocalDreamClient("http://127.0.0.1:${server.localPort}")
            val first = runBlocking { client.probeConnection() }
            val second = runBlocking { client.probeConnection() }
            assertEquals(T2iConnectionResult.Connected(200), first)
            assertEquals(T2iConnectionResult.Connected(200), second)
        } finally {
            runCatching { server.close() }
            thread.join(1000)
        }
    }

    @Test
    fun probe_and_generate_report_connection_failure_when_port_closed() {
        val port = ServerSocket(0, 1, InetAddress.getByName("127.0.0.1")).use { it.localPort }
        val client = LocalDreamClient(baseUrl = "http://127.0.0.1:$port")

        val probe = runBlocking { client.probeConnection() }
        assertTrue(probe is T2iConnectionResult.Unavailable)
        assertTrue((probe as T2iConnectionResult.Unavailable).reason.contains("未检测到本机服务"))

        val error = runCatching {
            runBlocking { client.generate(T2iRequest(prompt = "cat")) }
        }.exceptionOrNull()
        assertTrue("实际异常：$error", error is LocalDreamConnectionException)
        assertTrue(error!!.message!!.contains("无法连接 Local Dream 服务"))
    }

    @Test
    fun generate_rejects_invalid_request_before_network_call() {
        val client = LocalDreamClient(baseUrl = "http://127.0.0.1:1")
        val error = runCatching {
            runBlocking { client.generate(T2iRequest(prompt = "  ")) }
        }.exceptionOrNull()
        assertTrue(error is LocalDreamException)
        assertTrue(error!!.message!!.contains("提示词"))
    }

    private fun <T> withServer(spec: ResponseSpec, block: (port: Int, capture: Capture) -> T): T {
        val server = ServerSocket(0, 1, InetAddress.getByName("127.0.0.1"))
        val capture = Capture()
        val failure = AtomicReference<Throwable?>(null)
        val thread = Thread {
            try {
                server.accept().use { socket ->
                    socket.soTimeout = 5000
                    val input = socket.getInputStream()
                    capture.requestLine = readHttpLine(input).orEmpty()
                    val headers = linkedMapOf<String, String>()
                    while (true) {
                        val line = readHttpLine(input) ?: break
                        if (line.isEmpty()) break
                        val colon = line.indexOf(':')
                        if (colon > 0) {
                            headers[line.substring(0, colon).trim().lowercase()] = line.substring(colon + 1).trim()
                        }
                    }
                    capture.headers = headers
                    val length = headers["content-length"]?.toIntOrNull() ?: 0
                    val bodyBytes = ByteArray(length)
                    var read = 0
                    while (read < length) {
                        val n = input.read(bodyBytes, read, length - read)
                        if (n < 0) break
                        read += n
                    }
                    capture.body = String(bodyBytes, 0, read, Charsets.UTF_8)

                    val payload = spec.body.toByteArray(Charsets.UTF_8)
                    val head = "HTTP/1.1 ${spec.status}\r\n" +
                        "Content-Type: ${spec.contentType}\r\n" +
                        "Content-Length: ${payload.size}\r\n" +
                        "Connection: close\r\n\r\n"
                    val out = socket.getOutputStream()
                    out.write(head.toByteArray(Charsets.UTF_8))
                    out.write(payload)
                    out.flush()
                }
            } catch (t: Throwable) {
                failure.set(t)
            }
        }.apply {
            isDaemon = true
            start()
        }
        try {
            val result = block(server.localPort, capture)
            thread.join(2000)
            failure.get()?.let { throw AssertionError("测试 HTTP 服务异常", it) }
            return result
        } finally {
            runCatching { server.close() }
            thread.join(1000)
        }
    }

    private fun readRequestHead(input: InputStream) {
        while (true) {
            val line = readHttpLine(input) ?: break
            if (line.isEmpty()) break
        }
    }

    private fun readHttpLine(input: InputStream): String? {
        val buffer = ByteArrayOutputStream()
        while (true) {
            val b = input.read()
            if (b < 0) {
                return if (buffer.size() == 0) null else buffer.toString(Charsets.UTF_8.name())
            }
            if (b == '\n'.code) {
                var bytes = buffer.toByteArray()
                if (bytes.isNotEmpty() && bytes.last() == '\r'.code.toByte()) {
                    bytes = bytes.copyOf(bytes.size - 1)
                }
                return String(bytes, Charsets.UTF_8)
            }
            buffer.write(b)
            if (buffer.size() > 64 * 1024) return buffer.toString(Charsets.UTF_8.name())
        }
    }
}