package com.reserendipity.fern.core.data

import com.reserendipity.fern.core.model.CatalogModel
import com.reserendipity.fern.core.model.DownloadSource
import com.reserendipity.fern.core.model.ModelProbe
import com.reserendipity.fern.core.model.RemoteFile
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import okhttp3.Call
import okhttp3.Callback
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
import java.util.concurrent.TimeUnit
import kotlin.coroutines.coroutineContext
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

/** 文件内容 SHA-256（小写十六进制），供下载与模型登记校验使用。 */
internal fun sha256Hex(file: File): String {
    val md = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { input ->
        val buf = ByteArray(64 * 1024)
        while (true) {
            val n = input.read(buf)
            if (n < 0) break
            md.update(buf, 0, n)
        }
    }
    return md.digest().joinToString("") { "%02x".format(it.toInt() and 0xFF) }
}

/** 文件存在、大小与 SHA-256 都与目录条目一致。 */
internal fun remoteFileMatches(file: File, rf: RemoteFile): Boolean =
    file.exists() && file.length() == rf.sizeBytes && sha256Hex(file).equals(rf.sha256, ignoreCase = true)

/**
 * 内置模型下载器：OkHttp + .part 临时文件 + HTTP Range 断点续传。
 * 取消（协程被 cancel）或网络中断时保留 .part，下次调用 download() 会从已下载字节处继续。
 * 开始下载前会做磁盘空间预检（F-08）：按各文件还需补齐的字节 + 128 MB 余量与可用空间比较，
 * 不足时直接抛出带中文说明的 IOException，不会下载到一半才写爆存储。
 */
class DownloadManager(
    private val rootDir: File,
    private val nowMs: () -> Long = { System.nanoTime() / 1_000_000L },
    private val retryBaseDelayMs: Long = 1000L,
    private val urlFor: (CatalogModel, DownloadSource, RemoteFile) -> String? = { model, source, rf ->
        model.buildUrl(source, rf)
    },
    /** 可用空间探测（测试可注入）；默认使用目录所在分区的 usableSpace */
    private val usableBytes: (File) -> Long = { it.usableSpace },
) {

    private val client = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
        .retryOnConnectionFailure(true)
        .build()

    data class Progress(
        val fileIndex: Int,
        val fileCount: Int,
        val fileName: String,
        val fileDownloaded: Long,
        val fileTotal: Long,
        val overallDownloaded: Long,
        val overallTotal: Long,
        val bytesPerSec: Long,
    ) {
        val overallFraction: Float
            get() = if (overallTotal > 0) (overallDownloaded.toFloat() / overallTotal).coerceIn(0f, 1f) else 0f
        val fileFraction: Float
            get() = if (fileTotal > 0) (fileDownloaded.toFloat() / fileTotal).coerceIn(0f, 1f) else 0f
    }

    /**
     * 顺序下载目录下所有文件到 [rootDir]/[CatalogModel.id]/。
     * 每个文件最多重试 3 次（带退避），仍然失败则抛出 IOException。
     */
    suspend fun download(
        model: CatalogModel,
        source: DownloadSource,
        onProgress: (Progress) -> Unit,
    ) = withContext(Dispatchers.IO) {
        val job: Job? = coroutineContext[Job]
        val dir = File(rootDir, model.id).apply { mkdirs() }
        ensureEnoughSpace(dir, model)
        val fileCount = model.files.size
        val overallTotal = model.totalBytes
        var overallDone = 0L

        for ((index, rf) in model.files.withIndex()) {
            val dest = File(dir, rf.path)
            dest.parentFile?.mkdirs()

            // 已完整且内容校验通过 → 直接跳过，支持增量补全；大小相同但内容不符会删除重下
            if (remoteFileMatches(dest, rf)) {
                overallDone += dest.length()
                onProgress(Progress(index, fileCount, rf.path, dest.length(), rf.sizeBytes, overallDone, overallTotal, 0))
                continue
            }
            if (dest.exists()) dest.delete()

            val part = File(dest.path + ".part")
            if (part.exists() && part.length() > rf.sizeBytes) part.delete()

            var attempt = 0
            while (true) {
                attempt++
                try {
                    val url = urlFor(model, source, rf) ?: throw IOException("源 ${source.label} 没有该模型的仓库")
                    var lastReport = 0L
                    downloadSingle(
                        url = url,
                        part = part,
                        expectedSize = rf.sizeBytes,
                    ) { fileDone, fileTotal, bps ->
                        val now = nowMs()
                        if (now - lastReport >= 200 || fileDone >= fileTotal) {
                            lastReport = now
                            onProgress(
                                Progress(
                                    fileIndex = index,
                                    fileCount = fileCount,
                                    fileName = rf.path,
                                    fileDownloaded = fileDone,
                                    fileTotal = fileTotal,
                                    overallDownloaded = overallDone + fileDone,
                                    overallTotal = overallTotal,
                                    bytesPerSec = bps,
                                ),
                            )
                        }
                    }
                    // 大小与 SHA-256 都在重试循环内校验：不一致时删掉坏文件并整文件重下
                    if (part.length() != rf.sizeBytes) {
                        val actual = part.length()
                        part.delete()
                        throw IOException("文件大小不符：${rf.path} 期望 ${rf.sizeBytes} 字节，实际 $actual 字节")
                    }
                    if (!sha256Hex(part).equals(rf.sha256, ignoreCase = true)) {
                        part.delete()
                        throw IOException("SHA-256 校验失败：${rf.path}")
                    }
                    break
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    if (job?.isActive == false) throw CancellationException("已取消")
                    if (attempt >= 3) {
                        throw IOException("${rf.path}（${e.message ?: "网络错误"}）", e)
                    }
                    delay(retryBaseDelayMs * attempt)
                }
            }

            if (dest.exists()) dest.delete()
            if (!part.renameTo(dest)) {
                part.copyTo(dest, overwrite = true)
                part.delete()
            }
            overallDone += dest.length()
        }

        onProgress(Progress(fileCount, fileCount, "全部完成", overallTotal, overallTotal, overallTotal, overallTotal, 0))
    }

    /**
     * 下载前空间预检（F-08）：每个文件按「还需补齐的字节」累加（已存在同尺寸文件跳过，
     * 合法 .part 已下载部分抵扣），加 [SPACE_MARGIN_BYTES] 余量后与可用空间比较，不足立即失败。
     */
    private fun ensureEnoughSpace(dir: File, model: CatalogModel) {
        var required = 0L
        for (rf in model.files) {
            val dest = File(dir, rf.path)
            // 与 download() 的跳过策略一致：大小一致即视为已完整（内容校验由下载流程负责）
            if (dest.exists() && dest.length() == rf.sizeBytes) continue
            val part = File(dest.path + ".part")
            val have = if (part.exists() && part.length() in 1..rf.sizeBytes) part.length() else 0L
            required += (rf.sizeBytes - have).coerceAtLeast(0L)
        }
        if (required <= 0L) return
        val available = usableBytes(rootDir)
        if (available < required + SPACE_MARGIN_BYTES) {
            throw IOException(
                "存储空间不足：下载还需 ${ModelProbe.formatBytes(required)}，" +
                    "另需预留 ${ModelProbe.formatBytes(SPACE_MARGIN_BYTES)}，" +
                    "当前可用 ${ModelProbe.formatBytes(available)}；请清理存储空间后重试",
            )
        }
    }

    private suspend fun downloadSingle(
        url: String,
        part: File,
        expectedSize: Long,
        onChunk: (fileDone: Long, fileTotal: Long, bytesPerSec: Long) -> Unit,
    ) {
        var start = if (part.exists()) part.length() else 0L
        if (expectedSize > 0 && start >= expectedSize) {
            if (start == expectedSize) return
            part.delete()
            start = 0
        }

        val request = Request.Builder()
            .url(url)
            .header("User-Agent", "Fern-Android/0.1")
            .header("Accept", "*/*")
            .apply { if (start > 0) header("Range", "bytes=$start-") }
            .build()

        val call = client.newCall(request)
        // 用 OkHttp 异步回调执行阻塞流读取：取消协程时 invokeOnCancellation 会立刻 call.cancel()，
        // 直接打断阻塞中的 socket read（不再最长等 60s readTimeout），同时把流式进度回调留在 OkHttp 线程。
        suspendCancellableCoroutine<Unit> { cont ->
            cont.invokeOnCancellation { runCatching { call.cancel() } }
            call.enqueue(object : Callback {
                override fun onFailure(call: Call, e: IOException) {
                    if (cont.isActive) cont.resumeWithException(e)
                }

                override fun onResponse(call: Call, response: Response) {
                    try {
                        if (!cont.isActive) {
                            response.close()
                            return
                        }
                        response.use { resp ->
                            if (resp.code == 416) {
                                // Range 不被接受：如果本地已经完整则直接成功，否则从头再来
                                if (expectedSize > 0 && part.exists() && part.length() == expectedSize) {
                                    return@use
                                }
                                part.delete()
                                throw IOException("HTTP 416（续传范围无效）")
                            }
                            if (!resp.isSuccessful) throw IOException("HTTP ${resp.code}")
                            val body = resp.body ?: throw IOException("空响应体")

                            val append = resp.code == 206 && start > 0
                            if (append) {
                                val contentRange = resp.header("Content-Range").orEmpty()
                                val responseStart = Regex("""bytes\s+(\d+)-""", RegexOption.IGNORE_CASE)
                                    .find(contentRange)?.groupValues?.getOrNull(1)?.toLongOrNull()
                                if (responseStart != start) {
                                    part.delete()
                                    throw IOException("续传响应范围不匹配：期望从 $start 开始，收到 ${contentRange.ifBlank { "无 Content-Range" }}")
                                }
                            }
                            val total = when {
                                expectedSize > 0 -> expectedSize
                                resp.code == 206 -> start + (body.contentLength().takeIf { it > 0 } ?: 0L)
                                else -> body.contentLength().takeIf { it > 0 } ?: 0L
                            }
                            val baseDone = if (append) start else 0L

                            FileOutputStream(part, append).use { out ->
                                body.byteStream().use { input ->
                                    val buf = ByteArray(64 * 1024)
                                    var done = baseDone
                                    var windowStart = nowMs()
                                    var windowBytes = 0L
                                    var speed = 0L
                                    onChunk(done, total, 0)
                                    while (true) {
                                        if (cont.isCancelled) throw CancellationException("已取消")
                                        val n = input.read(buf)
                                        if (n < 0) break
                                        out.write(buf, 0, n)
                                        done += n
                                        windowBytes += n
                                        val now = nowMs()
                                        val dt = now - windowStart
                                        if (dt >= 500) {
                                            speed = windowBytes * 1000L / dt
                                            windowBytes = 0
                                            windowStart = now
                                        }
                                        onChunk(done, total, speed)
                                    }
                                    out.flush()
                                    out.fd.sync()
                                }
                            }
                        }
                        if (cont.isActive) cont.resume(Unit)
                    } catch (t: Throwable) {
                        if (cont.isActive) cont.resumeWithException(t)
                    }
                }
            })
        }
    }

    private companion object {
        /** 磁盘预检额外预留余量：给 .part 改名、日志与系统写入留出缓冲 */
        const val SPACE_MARGIN_BYTES = 128L * 1024 * 1024
    }
}
