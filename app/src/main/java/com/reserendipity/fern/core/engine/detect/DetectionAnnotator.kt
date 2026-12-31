package com.reserendipity.fern.core.engine.detect

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Typeface
import kotlin.math.max
import kotlin.math.min

/**
 * 把检测框与类别标签烧录进原图副本，用于「保存标注图到相册」。
 *
 * 配色与预览页共用 [BOX_COLORS]；线宽与字号按图片短边等比缩放，
 * 保证 199×188 的小图与 1024px 的预览图观感接近，同时不在原图上就地绘制。
 */
object DetectionAnnotator {

    /** 与预览页一致的 6 色框线/标签底色（ARGB，按类别下标轮换）。 */
    val BOX_COLORS: IntArray = intArrayOf(
        0xFF2E7D32.toInt(),
        0xFF1565C0.toInt(),
        0xFFC62828.toInt(),
        0xFF6A1B9A.toInt(),
        0xFFEF6C00.toInt(),
        0xFF00838F.toInt(),
    )

    /** 与预览页一致的标签文案，例如「dog 58%」。 */
    fun labelText(obj: DetectedObject): String = "${obj.label} ${(obj.score * 100).toInt()}%"

    /**
     * 返回带检测框的新位图（ARGB_8888、可变），原 [source] 不会被修改。
     * [objects] 为空时返回原图的纯拷贝。
     */
    fun render(source: Bitmap, objects: List<DetectedObject>): Bitmap {
        val out = source.copy(Bitmap.Config.ARGB_8888, true)
            ?: error("无法创建标注图画布")
        if (objects.isEmpty()) return out
        val canvas = Canvas(out)
        val w = out.width.toFloat()
        val h = out.height.toFloat()
        val minSide = min(w, h)
        val stroke = max(2f, minSide * 0.008f)
        val textPx = max(14f, minSide * 0.034f)
        val pad = max(3f, textPx * 0.28f)

        val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = stroke
            strokeJoin = Paint.Join.ROUND
        }
        val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = 0xFFFFFFFF.toInt()
            textSize = textPx
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.LEFT
        }
        val fm = textPaint.fontMetrics
        val textH = fm.descent - fm.ascent

        objects.forEach { obj ->
            val color = BOX_COLORS[Math.floorMod(obj.classIndex, BOX_COLORS.size)]
            val left = (obj.left * w).coerceIn(0f, w)
            val top = (obj.top * h).coerceIn(0f, h)
            val right = (obj.right * w).coerceIn(0f, w)
            val bottom = (obj.bottom * h).coerceIn(0f, h)
            if (right <= left || bottom <= top) return@forEach

            boxPaint.color = color
            canvas.drawRect(left, top, right, bottom, boxPaint)

            val label = labelText(obj)
            val textW = textPaint.measureText(label)
            val bgW = min(w, textW + pad * 2)
            val bgH = textH + pad * 2
            var bgLeft = left
            if (bgLeft + bgW > w) bgLeft = (w - bgW).coerceAtLeast(0f)
            val bgTop = if (top - bgH >= 0f) {
                top - bgH
            } else {
                (top + stroke).coerceAtMost((h - bgH).coerceAtLeast(0f))
            }

            fillPaint.color = color
            canvas.drawRect(bgLeft, bgTop, bgLeft + bgW, bgTop + bgH, fillPaint)
            val baseline = bgTop + pad - fm.ascent
            canvas.save()
            canvas.clipRect(bgLeft, bgTop, bgLeft + bgW, bgTop + bgH)
            canvas.drawText(label, bgLeft + pad, baseline, textPaint)
            canvas.restore()
        }
        return out
    }
}
