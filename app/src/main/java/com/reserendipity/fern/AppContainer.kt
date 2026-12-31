package com.reserendipity.fern

import android.content.Context
import com.reserendipity.fern.core.data.DownloadManager
import com.reserendipity.fern.core.data.InstalledModel
import com.reserendipity.fern.core.data.ModelStore
import com.reserendipity.fern.core.device.AudioRecorder
import com.reserendipity.fern.core.device.DeviceCapability
import com.reserendipity.fern.core.device.DeviceCapabilityDetector
import com.reserendipity.fern.core.engine.classify.ImageClassifyEngine
import com.reserendipity.fern.core.engine.executorch.ExecuTorchEngine
import com.reserendipity.fern.core.engine.litertlm.LitertLmEngine
import com.reserendipity.fern.core.engine.llama.LlamaEngine
import com.reserendipity.fern.core.engine.mnn.MnnEngine
import com.reserendipity.fern.core.engine.ncnn.NcnnEngine
import com.reserendipity.fern.core.engine.onnx.OnnxClassifyEngine
import com.reserendipity.fern.core.engine.segment.TfliteSegmentationEngine
import com.reserendipity.fern.core.engine.speech.SpeechEngine
import com.reserendipity.fern.core.engine.tflite.TfliteDetectionEngine
import com.reserendipity.fern.core.engine.tflite.TfliteEngine
import com.reserendipity.fern.engine.sd.SdEngine
import java.io.File

/** 应用级依赖容器：全局单例的模型仓库、下载器与引擎。 */
class AppContainer(context: Context) {

    val appContext: Context = context.applicationContext

    /** 设备能力快照：先于引擎创建，供 Qualcomm / arm64 / OpenCL 门控使用 */
    val deviceCapability: DeviceCapability by lazy { DeviceCapabilityDetector.detect(appContext) }
    private val socSummary: String get() = "${deviceCapability.socVendor.label} ${deviceCapability.soc}"
    val modelStore = ModelStore(appContext, initAsync = true)

    // filesDir 解析与 OkHttpClient 构造延后到首次下载（IO 线程），避免冷启动主线程磁盘访问（F-22）
    val downloadManager by lazy { DownloadManager(File(appContext.filesDir, "models")) }

    // 以下引擎依赖 deviceCapability（探测会读 /proc、/sys 并加载 OpenCL 库）：改为懒加载，
    // 由 FernApp 在后台线程提前预热，避免 AppContainer 构造时在主线程同步探测（F-16）。
    val llamaEngine by lazy { LlamaEngine(snapdragonRuntimeAllowed = deviceCapability.supportsSnapdragonLlamaRuntime) }
    val litertLmEngine by lazy { LitertLmEngine(File(appContext.cacheDir, "litertlm")) }
    val mnnEngine = MnnEngine()
    val ncnnEngine = NcnnEngine()
    val tfliteEngine = TfliteEngine(appContext)
    val tfliteDetectionEngine = TfliteDetectionEngine(appContext)
    val tfliteSegmentationEngine = TfliteSegmentationEngine(appContext)
    val executorchEngine by lazy {
        ExecuTorchEngine(
            supportsQnnNpu = deviceCapability.supportsQnnNpu,
            socLabel = socSummary,
        )
    }
    val onnxClassifyEngine by lazy { OnnxClassifyEngine(supportsQnnNpu = deviceCapability.supportsQnnNpu) }

    /** 图像分类页可切换的引擎（按模型格式分发） */
    val classifyEngines: List<ImageClassifyEngine> by lazy { listOf(tfliteEngine, executorchEngine, onnxClassifyEngine) }
    val speechEngine = SpeechEngine()
    val audioRecorder by lazy { AudioRecorder(appContext) }

    /** 内置文生图引擎（stable-diffusion.cpp，CPU JNI）；模型来自模型库下载，不依赖任何外部 App */
    val sdEngine by lazy { SdEngine() }

    val cacheDir: File get() = appContext.cacheDir

    /**
     * 删除模型前释放仍在内存中的对应引擎（按入口路径/目录匹配，未加载时不做任何事）。
     * 只处理 load/unload 与推理共用同一把锁的引擎；三个 LLM 引擎的 generate 不持锁，
     * 并发 unload 会造成 native use-after-free，仍由对话页在离开时自行卸载。
     */
    fun releaseModel(model: InstalledModel) {
        val entry = model.entryFile
        runCatching { if (ncnnEngine.loadedModelPath == entry) ncnnEngine.unload() }
        runCatching { if (sdEngine.loadedModelPath == entry) sdEngine.release() }
        runCatching { if (tfliteEngine.loadedModelPath == entry) tfliteEngine.unload() }
        runCatching { if (tfliteDetectionEngine.loadedModelPath == entry) tfliteDetectionEngine.unload() }
        runCatching { if (tfliteSegmentationEngine.loadedModelPath == entry) tfliteSegmentationEngine.unload() }
        runCatching { if (executorchEngine.loadedModelPath == entry) executorchEngine.unload() }
        runCatching { if (onnxClassifyEngine.loadedModelPath == entry) onnxClassifyEngine.unload() }
        runCatching { speechEngine.releaseIfLoaded(model.dir) }
    }
}
