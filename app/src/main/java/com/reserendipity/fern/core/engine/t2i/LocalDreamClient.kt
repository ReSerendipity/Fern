package com.reserendipity.fern.core.engine.t2i

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.withContext
import okhttp3.Call
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.IOException
import java.io.InterruptedIOException
import java.net.ConnectException
import java.net.SocketTimeoutException
import java.net.UnknownHostException
import java.util.concurrent.TimeUnit

/**
 * 外接 Local Dream 本机 HTTP 服务（`127.0.0.1:8081`）的客户端。
 * Fern 只调用本机 HTTP 接口，不打包 Local Dream 的代码、模型或原生库。
 */
class LocalDreamClient(
    baseUrl: String = LocalDreamConfig.BASE_URL,
    private val httpClient: OkHttpClient = defaultHttpClient(),
) {
    private val baseUrl: String = baseUrl.trimEnd('/')

    // SSE 的读超时需要放宽，探测则必须快速失败；探测使用独立连接池，
    // 并允许 OkHttp 在遇到空闲连接被服务端关闭时自动重试 GET。
    private val probeHttpClient: OkHttpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(1500, TimeUnit.MILLISECONDS)
            .readTimeout(2000, TimeUnit.MILLISECONDS)
            .callTimeout(3000, TimeUnit.MILLISECONDS)
            .retryOnConnectionFailure(true)
            .build()
    }

    @Volatile
    private var activeCall: Call? = null

    fun cancel() {
        activeCall?.cancel()
    }

    suspend fun probeConnection(): T2iConnectionResult = withContext(Dispatchers.IO) {
        // Local Dream 的 /health 返回 200 才代表生图后端确实在监听；
        // 其他 HTTP 响应可能只是端口被别的服务占用。
        val request = Request.Builder()
            .url("$baseUrl${LocalDreamConfig.HEALTH_PATH}")
            .header("Connection", "close")
            .get()
            .build()
        // 每次探测都用新连接，避免复用已被 Local Dream 静默关闭的空闲连接
        probeHttpClient.connectionPool.evictAll()
        val call = probeHttpClient.newCall(request)
        try {
            call.execute().use { response ->
                if (response.code in 200..299) {
                    T2iConnectionResult.Connected(response.code)
                } else {
                    T2iConnectionResult.Unavailable(
                        "127.0.0.1:8081 已响应但不是 Local Dream 健康检查接口（HTTP ${response.code}）：请确认端口未被其他服务占用"
                    )
                }
            }
        } catch (t: Throwable) {
            if (t is CancellationException) throw t
            T2iConnectionResult.Unavailable(unreachableReason(t))
        }
    }

    /**
     * 调用 `/generate` 并读取 SSE 流。进度回调在 IO 线程触发；取消协程或调用 [cancel] 会中断连接。
     * @throws LocalDreamConnectionException 无法连接 / 超时（服务未启动）
     * @throws LocalDreamException 服务返回错误、SSE 错误事件或未收到最终图像
     * @throws CancellationException 请求被取消
     */
    suspend fun generate(
        request: T2iRequest,
        onProgress: (T2iEvent.Progress) -> Unit = {},
    ): T2iResult = withContext(Dispatchers.IO) {
        request.validate()?.let { throw LocalDreamException(it) }
        val body = request.toJson().toString().toRequestBody(JSON_MEDIA_TYPE)
        // 每次生成都强制建立新连接：Local Dream 的空闲 keep-alive 连接可能已被
    // 服务端关闭，而复用旧连接在关闭重试（避免重复生成）下会直接报 unexpected end of stream。
        httpClient.connectionPool.evictAll()
        val httpRequest = Request.Builder()
            .url("$baseUrl${LocalDreamConfig.GENERATE_PATH}")
            .header("Accept", "text/event-stream")
            .header("Connection", "close")
            .post(body)
            .build()
        val call = httpClient.newCall(httpRequest)
        activeCall = call
        val completionHandle = coroutineContext[Job]?.invokeOnCompletion { cause ->
            if (cause != null) call.cancel()
        }
        try {
            val response = try {
                call.execute()
            } catch (e: IOException) {
                if (call.isCanceled()) throw CancellationException("已取消本次生成")
                throw mapIoFailure(e)
            }
            response.use { resp ->
                if (!resp.isSuccessful) {
                    val text = resp.body?.string().orEmpty()
                    throw LocalDreamException(httpErrorMessage(resp.code, text))
                }
                val contentType = resp.header("Content-Type").orEmpty()
                if (!contentType.contains("text/event-stream", ignoreCase = true)) {
                    val text = resp.body?.string().orEmpty()
                    val detail = bodyErrorMessage(text)
                    throw LocalDreamException(
                        if (detail != null) "Local Dream 返回非流式响应：$detail"
                        else "Local Dream 返回了非流式响应（HTTP ${resp.code}）"
                    )
                }
                val source = resp.body?.source() ?: throw LocalDreamException("Local Dream 返回空响应")
                val parser = LocalDreamSseParser()
                var completed: T2iResult? = null

                fun handle(events: List<T2iEvent>) {
                    for (event in events) {
                        when (event) {
                            is T2iEvent.Progress -> onProgress(event)
                            is T2iEvent.Complete -> completed = event.result
                            is T2iEvent.Error -> throw LocalDreamException(event.message)
                            is T2iEvent.Unknown -> Unit
                        }
                    }
                }

                while (completed == null) {
                    val line = source.readUtf8Line() ?: break
                    handle(parser.feedLine(line))
                }
                if (completed == null) handle(parser.finish())
                val result = completed
                result ?: throw LocalDreamException("连接已中断，未收到生成结果")
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: IOException) {
            if (call.isCanceled()) throw CancellationException("已取消本次生成")
            throw mapIoFailure(e)
        } finally {
            completionHandle?.dispose()
            if (activeCall === call) activeCall = null
        }
    }

    private fun mapIoFailure(e: IOException): LocalDreamException = when (e) {
        is ConnectException -> LocalDreamConnectionException(
            "无法连接 Local Dream 服务（$baseUrl）：请先打开 Local Dream 并进入已导入的模型；若切到了后台，请在系统耗电管理中允许完全后台行为或用分屏保持可见。",
            e,
        )
        is SocketTimeoutException, is InterruptedIOException -> LocalDreamConnectionException(
            "连接 Local Dream 超时（$baseUrl）：服务可能被系统冻结；请让 Local Dream 保持前台/分屏，或在耗电管理中允许完全后台行为。",
            e,
        )
        is UnknownHostException -> LocalDreamConnectionException(
            "无法解析 Local Dream 地址 $baseUrl。",
            e,
        )
        else -> LocalDreamException("与 Local Dream 通信失败：${e.message ?: e.javaClass.simpleName}", e)
    }

    private fun unreachableReason(t: Throwable): String = when (t) {
        is ConnectException -> "未检测到本机服务：请先打开 Local Dream 并进入已导入的模型（模型加载后才会监听 $baseUrl）"
        is SocketTimeoutException, is InterruptedIOException ->
            "连接 $baseUrl 超时：Local Dream 可能被系统冻结，请保持其前台/分屏或允许完全后台行为"
        is UnknownHostException -> "无法解析地址 $baseUrl"
        else -> if ((t.message ?: "").contains("unexpected end of stream", ignoreCase = true)) {
            "本地服务连接被中断：Local Dream 可能正在重启或被系统冻结，请重试"
        } else {
            "连接 $baseUrl 失败：${t.message ?: t.javaClass.simpleName}"
        }
    }

    private fun httpErrorMessage(code: Int, body: String): String {
        val detail = bodyErrorMessage(body)
        return if (detail != null) "Local Dream 返回 HTTP $code：$detail"
        else "Local Dream 返回 HTTP $code"
    }

    private fun bodyErrorMessage(body: String): String? {
        val trimmed = body.trim()
        if (trimmed.isEmpty()) return null
        val json = runCatching { JSONObject(trimmed) }.getOrNull()
        json?.let { extractErrorMessage(it) }?.let { return it }
        return trimmed.take(240)
    }

    companion object {
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()

        private fun defaultHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(2, TimeUnit.SECONDS)
            .writeTimeout(10, TimeUnit.SECONDS)
            .readTimeout(120, TimeUnit.SECONDS)
            .retryOnConnectionFailure(false)
            .build()
    }
}