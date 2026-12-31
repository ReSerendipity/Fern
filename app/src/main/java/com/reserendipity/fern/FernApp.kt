package com.reserendipity.fern

import android.app.Application
import android.os.StrictMode
import android.system.Os

class FernApp : Application() {

    lateinit var container: AppContainer
        private set

    override fun onCreate() {
        super.onCreate()
        if (BuildConfig.DEBUG) {
            StrictMode.setThreadPolicy(
                StrictMode.ThreadPolicy.Builder()
                    .detectDiskReads()
                    .detectDiskWrites()
                    .detectNetwork()
                    .penaltyLog()
                    .build(),
            )
            StrictMode.setVmPolicy(
                StrictMode.VmPolicy.Builder()
                    .detectLeakedClosableObjects()
                    .penaltyLog()
                    .build(),
            )
        }
        // QNN HTP Stub 通过 ADSP_LIBRARY_PATH 查找预编译的 libQnnHtpV*Skel.so（已由 useLegacyPackaging 提取）
        runCatching {
            val libDir = applicationInfo.nativeLibraryDir
            val old = runCatching { Os.getenv("ADSP_LIBRARY_PATH") }.getOrNull().orEmpty()
            val paths = listOf(libDir, old).filter { it.isNotBlank() }.distinct()
            Os.setenv("ADSP_LIBRARY_PATH", paths.joinToString(":"), true)
        }
        container = AppContainer(this)
        // 设备能力探测读 /proc、/sys 并加载 OpenCL 库（毫秒级 IO）：放后台线程预热，
        // 避免首次进入页面时在主线程同步执行（F-16）；懒加载会在并发访问时等待探测完成
        Thread({
            runCatching { container.deviceCapability }
        }, "fern-device-warmup").apply {
            isDaemon = true
            start()
        }
    }
}
