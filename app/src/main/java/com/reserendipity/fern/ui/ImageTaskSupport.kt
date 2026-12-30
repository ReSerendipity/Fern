package com.reserendipity.fern.ui

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.view.Choreographer
import kotlin.math.max
import kotlin.math.roundToInt

/** LiteRT 三页共用的 GPU 开关偏好（同一物理设置，切换后各页在进入时同步）。 */
internal object LiteRtPrefs {
    const val FILE = "fern_litert_prefs"
    const val KEY_GPU = "gpu_enabled"
}

/** 统一解码后的图片：预览位图 + 原图/实际尺寸，用于各页生成各自的说明文案。 */
internal data class DecodedImage(
    val bitmap: Bitmap,
    val width: Int,
    val height: Int,
    val originalWidth: Int,
    val originalHeight: Int,
    val scaled: Boolean,
)

/**
 * 从 SAF Uri 解码预览位图，最长边超过 [maxSide] 时在解码阶段等比降采样，
 * 避免超大原图整张进内存（超分 / 分类 / 检测 / 分割四页共用）。
 */
internal fun decodeImage(uri: Uri, resolver: ContentResolver, maxSide: Int): DecodedImage {
    var originalWidth = 0
    var originalHeight = 0
    var scaled = false
    val decoded = ImageDecoder.decodeBitmap(ImageDecoder.createSource(resolver, uri)) { decoder, info, _ ->
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
        decoder.isMutableRequired = false
        originalWidth = info.size.width
        originalHeight = info.size.height
        val longest = max(originalWidth, originalHeight)
        if (longest > maxSide) {
            scaled = true
            val ratio = maxSide.toFloat() / longest
            decoder.setTargetSize(
                max(1, (originalWidth * ratio).roundToInt()),
                max(1, (originalHeight * ratio).roundToInt()),
            )
        }
    }
    return DecodedImage(
        bitmap = decoded,
        width = decoded.width,
        height = decoded.height,
        originalWidth = originalWidth,
        originalHeight = originalHeight,
        scaled = scaled,
    )
}

/** 各推理页面共用的原生库缺失/契约错误提示（统一走 EngineError 结构化映射）。 */
internal fun engineErrorMessage(t: Throwable): String = t.toUserMessage()

/**
 * 等下一帧绘制完成后再回收位图，避免 State 已移除但当前帧仍在绘制导致的
 * "trying to use a recycled bitmap" 崩溃。
 */
internal fun recycleAfterFrame(vararg bitmaps: Bitmap?) {
    val targets = bitmaps.filterNotNull()
    if (targets.isEmpty()) return
    Choreographer.getInstance().postFrameCallback {
        targets.forEach { runCatching { it.recycle() } }
    }
}
