package com.reserendipity.fern

import android.app.Application
import android.system.Os

class FernApp : Application() {

    lateinit var container: AppContainer
        private set

    override fun onCreate() {
        super.onCreate()
        // QNN HTP Stub 通过 ADSP_LIBRARY_PATH 查找预编译的 libQnnHtpV*Skel.so（已由 useLegacyPackaging 提取）
        runCatching {
            val libDir = applicationInfo.nativeLibraryDir
            val old = runCatching { Os.getenv("ADSP_LIBRARY_PATH") }.getOrNull().orEmpty()
            val paths = listOf(libDir, old).filter { it.isNotBlank() }.distinct()
            Os.setenv("ADSP_LIBRARY_PATH", paths.joinToString(":"), true)
        }
        container = AppContainer(this)
    }
}