package com.reserendipity.fern

import android.content.Context
import com.reserendipity.fern.core.data.DownloadManager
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
import java.io.File

/** 应用级依赖容器：全局单例的模型仓库、下载器与引擎。 */
class AppContainer(context: Context) {

    val appContext: Context = context.applicationContext
    val modelStore = ModelStore(appContext)
    val downloadManager = DownloadManager(File(appContext.filesDir, "models"))
    val llamaEngine = LlamaEngine()
    val litertLmEngine by lazy { LitertLmEngine(File(appContext.cacheDir, "litertlm")) }
    val mnnEngine = MnnEngine()
    val ncnnEngine = NcnnEngine()
    val tfliteEngine = TfliteEngine(appContext)
    val tfliteDetectionEngine = TfliteDetectionEngine(appContext)
    val tfliteSegmentationEngine = TfliteSegmentationEngine(appContext)
    val executorchEngine = ExecuTorchEngine()
    val onnxClassifyEngine = OnnxClassifyEngine()
    /** 图像分类页可切换的引擎（按模型格式分发） */
    val classifyEngines: List<ImageClassifyEngine> = listOf(tfliteEngine, executorchEngine, onnxClassifyEngine)
    val speechEngine = SpeechEngine()
    val audioRecorder by lazy { AudioRecorder(appContext) }
    val deviceCapability: DeviceCapability by lazy { DeviceCapabilityDetector.detect(appContext) }

    val cacheDir: File get() = appContext.cacheDir
}