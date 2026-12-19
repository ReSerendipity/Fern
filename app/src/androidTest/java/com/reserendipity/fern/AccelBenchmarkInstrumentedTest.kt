package com.reserendipity.fern

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtLoggingLevel
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.reserendipity.fern.core.engine.executorch.ExecuTorchEngine
import com.reserendipity.fern.core.engine.litertlm.LitertLmEngine
import com.reserendipity.fern.core.engine.llama.ChatTurn
import com.reserendipity.fern.core.engine.llama.GenParams
import com.reserendipity.fern.core.engine.llama.GgufBackend
import com.reserendipity.fern.core.engine.llama.LlamaEngine
import com.reserendipity.fern.core.engine.mnn.MnnEngine
import com.reserendipity.fern.core.engine.ncnn.NcnnEngine
import com.reserendipity.fern.core.engine.onnx.OnnxClassifyEngine
import com.reserendipity.fern.core.engine.onnx.OnnxExecutionBackend
import com.reserendipity.fern.core.engine.segment.TfliteSegmentationEngine
import com.reserendipity.fern.core.engine.tflite.TfliteDetectionEngine
import com.reserendipity.fern.core.engine.tflite.TfliteEngine
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.util.Locale

/**
 * 真机加速前后对比基准（缺失模型自动跳过对应项）。
 * 模型统一预置在 /data/user/0/com.reserendipity.fern/files/bench/：
 *   onnx/mobilenetv2-12-qdq-static.onnx, onnx/imagenet_classes.txt
 *   tflite/mobilenetv4.tflite, tflite/imagenet_classes.txt
 *   segment/selfie_multiclass.tflite
 *   detect/efficientdet_lite0_detection.tflite
 *   ncnn/RealESRGAN_x4plus_anime_6B.{param,bin}
 *   executorch/efficientnet_v2_s_xnnpack_int8.pte
 *   executorch/efficientnet_v2_s_qnn_fp16.pte（QNN HTP/Hexagon NPU 对照）
 *   executorch/efficientnet_v2_s_xnnpack_fp32.pte（XNNPACK fp32 对照）
 *   litertlm/Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm
 *   gguf/Qwen3-0.6B-Q4_K_M.gguf
 *   mnn/{config.json,llm_config.json,llm.mnn,llm.mnn.weight,tokenizer.mtok}
 *   images/fern_dog.jpg, images/fern_portrait.png
 */
@RunWith(AndroidJUnit4::class)
class AccelBenchmarkInstrumentedTest {

    private val ctx = InstrumentationRegistry.getInstrumentation().targetContext
    private val root = File(ctx.filesDir, "bench")
    private val tag = "FERN_BENCH"

    private fun log(msg: String) = Log.i(tag, msg)

    @Before
    fun keepForeground() {
        // 真机（ColorOS）会冻结无可见界面的后台进程，导致长基准在中途被暂停；
        // 启动 MainActivity 让被测进程保持前台（不操作界面）。
        val inst = InstrumentationRegistry.getInstrumentation()
        runCatching {
            inst.startActivitySync(Intent(ctx, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        }
    }

    private fun <T> safe(section: String, block: () -> T): T? = try {
        log("$section start")
        block()
    } catch (t: Throwable) {
        log("$section FAIL: ${t.javaClass.simpleName}: ${t.message}")
        null
    }

    private fun loadDog(): Bitmap? = File(root, "images/fern_dog.jpg").takeIf { it.exists() }?.let {
        BitmapFactory.decodeFile(it.absolutePath)
    }

    private fun loadPortrait(): Bitmap? = File(root, "images/fern_portrait.png").takeIf { it.exists() }?.let {
        BitmapFactory.decodeFile(it.absolutePath)
    }

    @Test
    fun benchmarkImageModels() {
        log("IMG start")
        val dog = loadDog()
        val portrait = loadPortrait()

        // ---------- ONNX Runtime ----------
        val onnx = File(root, "onnx/mobilenetv2-12-qdq-static.onnx")
        if (onnx.exists() && dog != null) {
            for (b in OnnxExecutionBackend.entries) {
                safe("ONNX[$b]") {
                    val e = OnnxClassifyEngine()
                    e.backend = b
                    val r = e.load(onnx.absolutePath, 4)
                    val info = r.getOrThrow()
                    val times = ArrayList<Long>()
                    var top = ""
                    repeat(5) {
                        val cr = e.classify(dog)
                        times.add(cr.inferenceMs)
                        top = cr.predictions.firstOrNull()?.let { p -> "${p.label} ${"%.3f".format(Locale.US, p.probability)}" }.orEmpty()
                    }
                    times.sort()
                    log("ONNX[${b.name}] OK load=${info.loadMs}ms inferMedian=${times[times.size / 2]}ms runs=$times runtime=${info.runtime} top=$top")
                    e.unload()
                }
            }
        }

        // ---------- LiteRT / TFLite ----------
        val det = File(root, "detect/efficientdet_lite0_detection.tflite")
        if (det.exists() && dog != null) {
            safe("TFLITE_DETECT") {
                val e = TfliteDetectionEngine()
                val info = e.load(det.absolutePath, 4).getOrThrow()
                val times = ArrayList<Long>()
                var top = ""
                repeat(5) {
                    val r = e.detect(dog)
                    times.add(r.inferenceMs)
                    top = r.objects.firstOrNull()?.let { "${it.label} ${"%.3f".format(Locale.US, it.score)}" }.orEmpty()
                }
                times.sort()
                log("TFLITE_DETECT OK load=${info.loadMs}ms inferMedian=${times[times.size / 2]}ms runs=$times runtime=${info.runtime} top=$top")
                e.unload()
            }
        }
        val seg = File(root, "segment/selfie_multiclass.tflite")
        if (seg.exists() && portrait != null) {
            safe("TFLITE_SEGMENT") {
                val e = TfliteSegmentationEngine()
                val info = e.load(seg.absolutePath, 4).getOrThrow()
                val times = ArrayList<Long>()
                var top = ""
                repeat(5) {
                    val r = e.segment(portrait)
                    times.add(r.inferenceMs)
                    top = r.dominant?.let { "${it.label} ${it.percentLabel}" }.orEmpty()
                }
                times.sort()
                log("TFLITE_SEGMENT OK load=${info.loadMs}ms inferMedian=${times[times.size / 2]}ms runs=$times runtime=${info.runtime} top=$top")
                e.unload()
            }
        }
        val cls = File(root, "tflite/mobilenetv4.tflite")
        if (cls.exists() && dog != null) {
            safe("TFLITE_CLASSIFY") {
                val e = TfliteEngine()
                val info = e.load(cls.absolutePath, 4).getOrThrow()
                val times = ArrayList<Long>()
                var top = ""
                repeat(5) {
                    val r = e.classify(dog)
                    times.add(r.inferenceMs)
                    top = r.predictions.firstOrNull()?.let { p -> "${p.label} ${"%.3f".format(Locale.US, p.probability)}" }.orEmpty()
                }
                times.sort()
                log("TFLITE_CLASSIFY OK load=${info.loadMs}ms inferMedian=${times[times.size / 2]}ms runs=$times runtime=${info.runtime} top=$top")
                e.unload()
            }
        }

        // ---------- ExecuTorch ----------
        val pte = File(root, "executorch/efficientnet_v2_s_xnnpack_int8.pte")
        if (pte.exists() && dog != null) {
            safe("EXECUTORCH") {
                val e = ExecuTorchEngine()
                val info = e.load(pte.absolutePath, 4).getOrThrow()
                val times = ArrayList<Long>()
                var top = ""
                repeat(5) {
                    val r = e.classify(dog)
                    times.add(r.inferenceMs)
                    top = r.predictions.firstOrNull()?.let { p -> "${p.label} ${"%.3f".format(Locale.US, p.probability)}" }.orEmpty()
                }
                times.sort()
                log("EXECUTORCH OK load=${info.loadMs}ms inferMedian=${times[times.size / 2]}ms runs=$times runtime=${info.runtime} top=$top")
                e.unload()
            }
        }

        }

    @Test
    fun benchmarkExecuTorchQnn() {
        benchmarkExecuTorchFile("executorch/efficientnet_v2_s_qnn_fp16.pte", "EXECUTORCH_QNN")
    }

    @Test
    fun benchmarkExecuTorchXnnFp32() {
        benchmarkExecuTorchFile("executorch/efficientnet_v2_s_xnnpack_fp32.pte", "EXECUTORCH_XNN_FP32")
    }

    private fun benchmarkExecuTorchFile(rel: String, label: String) {
        val dog = loadDog() ?: return
        val pte = File(root, rel)
        if (!pte.exists()) return
        safe(label) {
            val e = ExecuTorchEngine()
            val info = e.load(pte.absolutePath, 4).getOrThrow()
            val maps = runCatching { File("/proc/self/maps").readText() }.getOrDefault("")
            log("$label libqnn=${maps.contains("libqnn_executorch_backend.so")} libQnnHtp=${maps.contains("libQnnHtp.so")} libvulkan=${maps.contains("libvulkan.so")}")
            val times = ArrayList<Long>()
            var top = ""
            repeat(5) {
                val r = e.classify(dog)
                times.add(r.inferenceMs)
                top = r.predictions.firstOrNull()?.let { p -> "${p.label} ${"%.3f".format(Locale.US, p.probability)}" }.orEmpty()
            }
            times.sort()
            log("$label OK load=${info.loadMs}ms inferMedian=${times[times.size / 2]}ms runs=$times runtime=${info.runtime} top=$top")
            e.unload()
        }
    }

    @Test
    fun benchmarkNcnn() {
        benchmarkNcnnSizes(256)
    }

    @Test
    fun benchmarkNcnnLarge() {
        benchmarkNcnnSizes(512)
    }

    private fun benchmarkNcnnSizes(size: Int) {
        log("NCNN start input=$size")
        val dog = loadDog()
        val param = File(root, "ncnn/RealESRGAN_x4plus_anime_6B.param")
        val bin = File(root, "ncnn/RealESRGAN_x4plus_anime_6B.bin")
        if (param.exists() && bin.exists() && dog != null) {
            val src = if (dog.width >= size && dog.height >= size) {
                Bitmap.createBitmap(dog, 0, 0, size, size)
            } else {
                Bitmap.createScaledBitmap(dog, size, size, true)
            }
            for (gpu in listOf(false, true)) {
                val name = if (gpu) "VULKAN" else "CPU"
                safe("NCNN[$name][${size}x${size}]") {
                    val e = NcnnEngine()
                    val info = e.load(param.absolutePath, bin.absolutePath, 4, gpu).getOrThrow()
                    val times = ArrayList<Long>()
                    repeat(2) {
                        val out = e.upscale(src).getOrThrow()
                        times.add(out.stats?.inferenceMs ?: -1L)
                    }
                    times.sort()
                    log("NCNN[$name][${size}x${size}] OK backend=${info.backendLabel} gpuErr=${info.gpuError} load=${info.loadMs}ms inferMedian=${times[times.size / 2]}ms runs=$times")
                    e.unload()
                }
            }
        }
    }

    @Test
    fun qnnTune() {
        val onnx = File(root, "onnx/mobilenetv2-12-qdq-static.onnx")
        if (!onnx.exists()) return
        val configs = linkedMapOf(
            "soc69" to mapOf("backend_type" to "htp", "soc_model" to "69"),
            "soc69_dev0" to mapOf("backend_type" to "htp", "soc_model" to "69", "device_id" to "0"),
            "soc69_burst" to mapOf("backend_type" to "htp", "soc_model" to "69", "htp_performance_mode" to "burst"),
            "soc69_arch81" to mapOf("backend_type" to "htp", "soc_model" to "69", "htp_arch" to "81"),
            "path_soc69" to mapOf("backend_path" to "libQnnHtp.so", "soc_model" to "69"),
            "gpu69" to mapOf("backend_type" to "gpu", "soc_model" to "69"),
            "cpu69" to mapOf("backend_type" to "cpu", "soc_model" to "69"),
        )
        for ((name, cfg) in configs) {
            safe("QNN_TUNE[$name]") {
                val env = OrtEnvironment.getEnvironment()
                val opts = OrtSession.SessionOptions()
                opts.setIntraOpNumThreads(4)
                opts.setInterOpNumThreads(1)
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                opts.addQnn(cfg)
                opts.enableProfiling(File(root, "prof_$name").absolutePath)
                val sess = env.createSession(onnx.absolutePath, opts)
                val inName = sess.inputNames.first()
                val info = sess.inputInfo[inName]!!.info as TensorInfo
                val shape = info.shape.map { if (it <= 0) 1L else it }.toLongArray()
                val count = shape.fold(1L) { a, b -> a * b }.toInt()
                val t = OnnxTensor.createTensor(env, java.nio.FloatBuffer.wrap(FloatArray(count) { 1f }), shape)
                var total = 0L
                repeat(3) {
                    val t0 = System.nanoTime()
                    val r = sess.run(mapOf(inName to t))
                    total += System.nanoTime() - t0
                    r.get(0).close()
                    r.close()
                }
                t.close()
                val profPath = sess.endProfiling()
                val json = File(profPath).takeIf { it.exists() }?.readText().orEmpty()
                val qnnRefs = Regex("QNNExecutionProvider").findAll(json).count()
                val cpuRefs = Regex("CPUExecutionProvider").findAll(json).count()
                log("QNN_TUNE[$name] OK avg=${total / 3 / 1_000_000}ms qnnRefs=$qnnRefs cpuRefs=$cpuRefs profile=$profPath")
                sess.close()
                opts.close()
            }
        }
    }

    @Test
    fun qnnProbe() {
        val onnx = File(root, "onnx/mobilenetv2-12-qdq-static.onnx")
        if (!onnx.exists()) return
        safe("QNN_PROBE") {
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions()
            opts.setIntraOpNumThreads(4)
            opts.setInterOpNumThreads(1)
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            opts.addQnn(mapOf("backend_type" to "htp", "soc_model" to "69"))
            val profilePrefix = File(root, "qnn_profile").absolutePath
            opts.enableProfiling(profilePrefix)
            val sess = env.createSession(onnx.absolutePath, opts)
            val inName = sess.inputNames.first()
            val outName = sess.outputNames.first()
            val info = sess.inputInfo[inName]!!.info as TensorInfo
            val shape = info.shape.map { if (it <= 0) 1L else it }.toLongArray()
                val count = shape.fold(1L) { a, b -> a * b }.toInt()
            val arr = FloatArray(count) { 1f }
            val t = OnnxTensor.createTensor(env, java.nio.FloatBuffer.wrap(arr), shape)
            repeat(3) {
                val r = sess.run(mapOf(inName to t))
                r.get(0).close()
                r.close()
            }
            t.close()
            val profPath = sess.endProfiling()
            val jsonFile = File(profPath)
            val json = if (jsonFile.exists()) jsonFile.readText() else ""
            val qnnCount = Regex("QNNExecutionProvider").findAll(json).count()
            val cpuCount = Regex("CPUExecutionProvider").findAll(json).count()
            log("QNN_PROBE OK session created inputShape=${shape.joinToString("x")} profPath=$profPath profileBytes=${json.length} qnnRefs=$qnnCount cpuRefs=$cpuCount")
            sess.close()
            opts.close()
        }
    }

    @Test
    fun benchmarkLitert2Gpu() = benchmarkLitert2(useGpu = true)

    @Test
    fun benchmarkLitert2Cpu() = benchmarkLitert2(useGpu = false)

    /**
     * LiteRT 2.5.0 新 CompiledModel API：GPU（OpenCL/OpenGL 加速器，litert-gpu）+ 自动回退 CPU。
     * 输入用零填充（只测推理耗时，不验证精度）；输出是否为非 CPU 全加速由 SDK 的
     * isFullyAccelerated / isNonCpuFullyAccelerated 判定，避免"以为走 GPU 实际回退 CPU"。
     */
    private fun benchmarkLitert2(useGpu: Boolean) {
        val label = if (useGpu) "GPU" else "CPU"
        log("LITERT2 start backend=$label")
        val specs = listOf(
            Triple("classify", "tflite/mobilenetv4.tflite", "images/fern_dog.jpg"),
            Triple("segment", "segment/selfie_multiclass.tflite", "images/fern_portrait.png"),
            Triple("detect", "detect/efficientdet_lite0_detection.tflite", "images/fern_dog.jpg"),
        )
        safe("LITERT2[$label]") {
            val env = runCatching { Environment.create(ctx) }.getOrElse {
                log("LITERT2[$label] FAIL env: ${it.message}")
                return@safe
            }
            log("LITERT2[$label] env created")
            for ((name, rel, _) in specs) {
                safe("LITERT2[$label][$name]") {
                    val file = File(root, rel)
                    if (!file.exists()) return@safe
                    val probe = Interpreter(file)
                    val inTensor = probe.getInputTensor(0)
                    val inShape = inTensor.shape()
                    val inDtype = inTensor.dataType()
                    probe.close()
                    val elemCount = inShape.fold(1) { a, b -> a * b }
                    val opts = CompiledModel.Options(
                        if (useGpu) Accelerator.GPU else Accelerator.CPU,
                        Accelerator.CPU,
                    )
                    if (useGpu) {
                        opts.gpuOptions = CompiledModel.GpuOptions(backend = CompiledModel.GpuOptions.Backend.OPENCL)
                    }
                    val t0 = System.currentTimeMillis()
                    val model = CompiledModel.create(file.absolutePath, opts, env)
                    val loadMs = System.currentTimeMillis() - t0
                    val inputs = model.createInputBuffers()
                    val outputs = model.createOutputBuffers()
                    when (inDtype) {
                        DataType.FLOAT32 -> inputs[0].writeFloat(FloatArray(elemCount) { 0.25f })
                        DataType.UINT8, DataType.INT8 -> inputs[0].writeInt8(ByteArray(elemCount) { 0 })
                        else -> error("不支持的输入类型 $inDtype")
                    }
                    val w0 = System.nanoTime()
                    model.run(inputs, outputs)
                    val warmMs = (System.nanoTime() - w0) / 1_000_000
                    val runs = LongArray(5) { i ->
                        val s = System.nanoTime()
                        model.run(inputs, outputs)
                        (System.nanoTime() - s) / 1_000_000
                    }
                    val median = runs.sorted()[runs.size / 2]
                    val full = runCatching { model.isFullyAccelerated() }.getOrNull()
                    val nonCpu = runCatching { model.isNonCpuFullyAccelerated() }.getOrNull()
                    log("LITERT2[$label][$name] OK load=${loadMs}ms warm=${warmMs}ms inferMedian=${median}ms runs=${runs.toList()} fullyAccel=$full nonCpuFull=$nonCpu inShape=${inShape.joinToString("×")} inDtype=$inDtype inBufs=${inputs.size} outBufs=${outputs.size}")
                    model.close()
                }
            }
            env.close()
        }
    }

    @Test
    fun benchmarkLitertLm() {
        benchmarkLitertLmBackend(preferGpu = false)
    }

    @Test
    fun benchmarkLitertLmGpu() {
        benchmarkLitertLmBackend(preferGpu = true)
    }

    private fun benchmarkLitertLmBackend(preferGpu: Boolean) {
        val label = if (preferGpu) "GPU" else "CPU"
        log("LITERTLM start backend=$label")
        val litertlm = File(root, "litertlm/Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm")
        if (!litertlm.exists()) return
        safe("LITERTLM[$label]") {
            val e = LitertLmEngine(File(root, "litertlm_cache"))
            val t0 = System.currentTimeMillis()
            val r = e.load(litertlm.absolutePath, 4, maxNumTokens = 1024, preferGpu = preferGpu)
            val loadMs = System.currentTimeMillis() - t0
            if (r.isFailure) {
                log("LITERTLM[$label] FAIL load=${loadMs}ms: ${r.exceptionOrNull()?.message}")
                return@safe
            }
            val maps = runCatching { File("/proc/self/maps").readText() }.getOrDefault("")
            log("LITERTLM[$label] loaded load=${loadMs}ms libOpenCL=${maps.contains("libOpenCL.so")} libOpenCLAdreno=${maps.contains("OpenCL")} libGpuAccelerator=${maps.contains("gpu_accelerator")}")
            val prompt = "用一句话介绍你自己"
            for (round in 1..3) {
                val sb = StringBuilder()
                val stats = e.generate(prompt, 128) { sb.append(it) }
                val preview = sb.take(60).toString().replace('\n', ' ')
                log("LITERTLM[$label] OK round=$round load=${loadMs}ms genTokens=${stats.genTokens} promptTokens=${stats.promptTokens} promptMs=${stats.promptMs} genMs=${stats.genMs} tok/s=${"%.2f".format(Locale.US, stats.tokensPerSec)} text=$preview")
            }
            e.unload()
        }
    }

    @Test
    fun benchmarkGguf() {
        benchmarkGgufBackend(GgufBackend.CPU)
    }

    @Test
    fun benchmarkGgufGpu() {
        benchmarkGgufBackend(GgufBackend.AUTO)
    }

    @Test
    fun benchmarkGgufOpenCl() {
        benchmarkGgufBackend(GgufBackend.OPENCL)
    }

    @Test
    fun benchmarkGgufHtp() {
        benchmarkGgufBackend(GgufBackend.HTP)
    }

    private fun benchmarkGgufBackend(backend: GgufBackend) {
        val label = backend.name
        log("GGUF start backend=$backend")
        val gguf = File(root, "gguf/Qwen3-0.6B-Q4_K_M.gguf")
        if (!gguf.exists()) return
        safe("GGUF[$label]") {
            val e = LlamaEngine()
            val t0 = System.currentTimeMillis()
            val r = e.load(gguf.absolutePath, 4, 2048, 512, backend = backend)
            val loadMs = System.currentTimeMillis() - t0
            if (r.isFailure) {
                log("GGUF[$label] FAIL load=${loadMs}ms: ${r.exceptionOrNull()?.message}")
                return@safe
            }
            val maps = runCatching { File("/proc/self/maps").readText() }.getOrDefault("")
            log("GGUF[$label] loaded load=${loadMs}ms native=${e.activeNativeLabel} backend=${r.getOrNull()?.backend} libOpenCL=${maps.contains("libOpenCL.so")} desc=${r.getOrNull()?.backendDisplay} ${r.getOrNull()?.desc}")
            val prompt = "用一句话介绍你自己"
            val p = e.buildPrompt(listOf(ChatTurn("system", "你是 Fern，一个运行在手机本地的 AI 助手。"), ChatTurn("user", prompt)))
            for (round in 1..3) {
                val sb = StringBuilder()
                val stats = e.generate(p, GenParams(maxTokens = 128), { sb.append(it) })
                val preview = sb.take(60).toString().replace('\n', ' ')
                log("GGUF[$label] OK round=$round load=${loadMs}ms genTokens=${stats.genTokens} promptTokens=${stats.promptTokens} promptMs=${stats.promptMs} genMs=${stats.genMs} tok/s=${"%.2f".format(Locale.US, stats.tokensPerSec)} text=$preview")
            }
            e.unload()
        }
    }

    @Test
    fun benchmarkMnnOpenCl() {
        benchmarkMnnBackend(openCl = true)
    }

    @Test
    fun benchmarkMnn() {
        benchmarkMnnBackend(openCl = false)
    }

    private fun benchmarkMnnBackend(openCl: Boolean) {
        log("MNN start openCl=$openCl")
        val mnnCfg = File(root, "mnn/config.json")
        if (!mnnCfg.exists()) return
        safe("MNN[${if (openCl) "OPENCL" else "CPU"}]") {
            val e = MnnEngine()
            val t0 = System.currentTimeMillis()
            val r = e.load(mnnCfg.absolutePath, 4, 1024, preferOpenCl = openCl)
            val loadMs = System.currentTimeMillis() - t0
            if (r.isFailure) {
                log("MNN FAIL openCl=$openCl load=${loadMs}ms: ${r.exceptionOrNull()?.message}")
                return@safe
            }
            val maps = runCatching { File("/proc/self/maps").readText() }.getOrDefault("")
            log("MNN[${if (openCl) "OPENCL" else "CPU"}] loaded load=${loadMs}ms libMNN_CL=${maps.contains("libMNN_CL.so")} libOpenCL=${maps.contains("libOpenCL.so")} desc=${r.getOrNull()?.desc}")
            val turns = listOf(
                ChatTurn("system", "你是 Fern，一个运行在手机本地的 AI 助手。"),
                ChatTurn("user", "用一句话介绍你自己"),
            )
            for (round in 1..3) {
                val sb = StringBuilder()
                val stats = e.generate(turns, 128) { sb.append(it) }
                val preview = sb.take(60).toString().replace('\n', ' ')
                log("MNN OK round=$round load=${loadMs}ms genTokens=${stats.genTokens} promptTokens=${stats.promptTokens} promptMs=${stats.promptMs} genMs=${stats.genMs} tok/s=${"%.2f".format(Locale.US, stats.tokensPerSec)} text=$preview")
            }
            e.unload()
        }
    }

    @Test
    fun benchmarkChatModels() {
        log("CHAT start")
        val prompt = "用一句话介绍你自己"

        // ---------- LiteRT-LM ----------
        val litertlm = File(root, "litertlm/Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm")
        if (litertlm.exists()) {
            safe("LITERTLM") {
                val e = LitertLmEngine(File(root, "litertlm_cache"))
                val t0 = System.currentTimeMillis()
                val r = e.load(litertlm.absolutePath, 4, maxNumTokens = 1024)
                val loadMs = System.currentTimeMillis() - t0
                if (r.isFailure) {
                    log("LITERTLM FAIL load=${loadMs}ms: ${r.exceptionOrNull()?.message}")
                    return@safe
                }
                for (round in 1..3) {
                    val sb = StringBuilder()
                    val stats = e.generate(prompt, 128) { sb.append(it) }
                    val preview = sb.take(60).toString().replace('\n', ' ')
                    log("LITERTLM OK round=$round load=${loadMs}ms genTokens=${stats.genTokens} promptTokens=${stats.promptTokens} promptMs=${stats.promptMs} genMs=${stats.genMs} tok/s=${"%.2f".format(Locale.US, stats.tokensPerSec)} text=$preview")
                }
                e.unload()
            }
        }

        // ---------- GGUF / llama.cpp ----------
        val gguf = File(root, "gguf/Qwen3-0.6B-Q4_K_M.gguf")
        if (gguf.exists()) {
            safe("GGUF") {
                val e = LlamaEngine()
                val t0 = System.currentTimeMillis()
                val r = e.load(gguf.absolutePath, 4, 2048, 512)
                val loadMs = System.currentTimeMillis() - t0
                if (r.isFailure) {
                    log("GGUF FAIL load=${loadMs}ms: ${r.exceptionOrNull()?.message}")
                    return@safe
                }
                val p = e.buildPrompt(listOf(ChatTurn("system", "你是 Fern，一个运行在手机本地的 AI 助手。"), ChatTurn("user", prompt)))
                for (round in 1..3) {
                    val sb = StringBuilder()
                    val stats = e.generate(p, GenParams(maxTokens = 128), { sb.append(it) })
                    val preview = sb.take(60).toString().replace('\n', ' ')
                    log("GGUF OK round=$round load=${loadMs}ms genTokens=${stats.genTokens} promptTokens=${stats.promptTokens} promptMs=${stats.promptMs} genMs=${stats.genMs} tok/s=${"%.2f".format(Locale.US, stats.tokensPerSec)} text=$preview")
                }
                e.unload()
            }
        }

        // ---------- MNN ----------
        val mnnCfg = File(root, "mnn/config.json")
        if (mnnCfg.exists()) {
            safe("MNN") {
                val e = MnnEngine()
                val t0 = System.currentTimeMillis()
                val r = e.load(mnnCfg.absolutePath, 4, 1024)
                val loadMs = System.currentTimeMillis() - t0
                if (r.isFailure) {
                    log("MNN FAIL load=${loadMs}ms: ${r.exceptionOrNull()?.message}")
                    return@safe
                }
                val turns = listOf(
                    ChatTurn("system", "你是 Fern，一个运行在手机本地的 AI 助手。"),
                    ChatTurn("user", prompt),
                )
                for (round in 1..3) {
                    val sb = StringBuilder()
                    val stats = e.generate(turns, 128) { sb.append(it) }
                    val preview = sb.take(60).toString().replace('\n', ' ')
                    log("MNN OK round=$round load=${loadMs}ms genTokens=${stats.genTokens} promptTokens=${stats.promptTokens} promptMs=${stats.promptMs} genMs=${stats.genMs} tok/s=${"%.2f".format(Locale.US, stats.tokensPerSec)} text=$preview")
                }
                e.unload()
            }
        }
    }
}