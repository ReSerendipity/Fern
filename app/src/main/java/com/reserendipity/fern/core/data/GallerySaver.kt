package com.reserendipity.fern.core.data

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.media.MediaScannerConnection
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.File
import java.io.FileOutputStream

/**
 * 把位图以 PNG 保存到系统相册的 `Pictures/Fern/` 下（图像超分页与目标检测页共用）：
 *  - Android 10+：MediaStore + RELATIVE_PATH，无需存储权限；
 *  - Android 9：写入应用专属外部图片目录并通知媒体库扫描（无需存储权限）。
 *
 * @param namePrefix 文件名前缀，最终文件名为 `<namePrefix>_<毫秒时间戳>.png`
 * @return Android 10+ 返回 `Pictures/Fern/<文件名>`；Android 9 返回绝对路径
 */
object GallerySaver {

    fun savePng(context: Context, bitmap: Bitmap, namePrefix: String): String {
        val app = context.applicationContext
        val name = "${namePrefix}_${System.currentTimeMillis()}.png"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val resolver = app.contentResolver
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, name)
                put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/Fern")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                ?: error("无法创建相册条目")
            try {
                resolver.openOutputStream(uri)?.use { out ->
                    if (!bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) error("PNG 编码失败")
                } ?: error("无法打开发表输出流")
                val done = ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }
                resolver.update(uri, done, null, null)
            } catch (t: Throwable) {
                runCatching { resolver.delete(uri, null, null) }
                throw t
            }
            return "Pictures/Fern/$name"
        }
        val dir = (app.getExternalFilesDir(Environment.DIRECTORY_PICTURES) ?: app.filesDir)
            .resolve("Fern").apply { mkdirs() }
        val file = File(dir, name)
        FileOutputStream(file).use { out ->
            if (!bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) error("PNG 编码失败")
        }
        MediaScannerConnection.scanFile(app, arrayOf(file.absolutePath), arrayOf("image/png"), null)
        return file.absolutePath
    }
}
