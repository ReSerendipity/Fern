package com.reserendipity.fern

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.reserendipity.fern.core.device.DeviceCapabilityDetector
import com.reserendipity.fern.core.device.SocVendor
import com.reserendipity.fern.core.engine.executorch.ExecuTorchEngine
import com.reserendipity.fern.core.engine.llama.GgufBackend
import com.reserendipity.fern.core.engine.llama.LlamaEngine
import com.reserendipity.fern.core.engine.onnx.OnnxClassifyEngine
import com.reserendipity.fern.core.engine.onnx.OnnxExecutionBackend
import com.reserendipity.fern.core.engine.tflite.TfliteEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * 适配性 / 安全降级真机回归：
 * 1) 设备能力探测（SoC 厂商、arm64、OpenCL、QNN 平台前提）；
 * 2) 通过注入“非 Qualcomm 设备”策略模拟跨厂商设备，验证各引擎不崩溃并按预期回退或给出可读提示。
 */
@RunWith(AndroidJUnit4::class)
class AdaptabilityFallbackInstrumentedTest {

    private val ctx = InstrumentationRegistry.getInstrumentation().targetContext
    private val root = File(ctx.filesDir, "bench")
    private val tag = "FERN_ADAPT"

    private fun log(msg: String) = Log.i(tag, msg)

    private fun requireModel(rel: String): File {
        val f = File(root, rel)
        assumeTrue("缺少基准模型 $rel，跳过", f.exists())
        return f
    }

    @Test
    fun capabilityDetectionOnDevice() {
        val cap = DeviceCapabilityDetector.detect(ctx)
        log(
            "CAP socVendor=${cap.socVendor} soc=${cap.soc} hardware=${cap.hardware} " +
                "isArm64=${cap.isArm64} openCl=${cap.supportsOpenCl} vulkan=${cap.supportsVulkan} " +
                "qnn=${cap.supportsQnnNpu} snapdragonLlama=${cap.supportsSnapdragonLlamaRuntime}",
        )
        assertEquals(cap.socVendor == SocVendor.QUALCOMM && cap.isArm64, cap.supportsQnnNpu)
        assertEquals(cap.socVendor == SocVendor.QUALCOMM && cap.isArm64, cap.supportsSnapdragonLlamaRuntime)
        if (cap.socVendor == SocVendor.QUALCOMM && cap.isArm64) {
            // 当前真机 RMX5010 (SM8750) 应能探测到 OpenCL；若个别系统屏蔽则记录日志供排查
            log("CAP OpenCL probe result=${cap.supportsOpenCl}")
        }
    }

    @Test
    fun ggufCpuOnlyPolicySkipsSnapdragonRuntime() {
        val file = requireModel("gguf/Qwen3-0.6B-Q4_K_M.gguf")
        val engine = LlamaEngine(snapdragonRuntimeAllowed = false)
        try {
            val info = engine.load(
                path = file.absolutePath,
                nThreads = 4,
                nCtx = 1024,
                nBatch = 256,
                backend = GgufBackend.AUTO,
            ).getOrThrow()
            log("GGUF non-Snapdragon fallback: backend=${info.backend} native=${engine.activeNativeLabel}")
            assertEquals("CPU", info.backend)
            assertEquals("CPU 静态", engine.activeNativeLabel)
        } finally {
            engine.unload()
        }
    }

    @Test
    fun litertGpuInitFailureFallsBackToCpuInterpreter() {
        val file = requireModel("tflite/mobilenetv4.tflite")
        // 传入 null Context 模拟“GPU 会话初始化失败”（真实设备缺少 OpenCL 时走同一 catch 回退分支）
        val engine = TfliteEngine(null)
        try {
            val info = engine.load(file.absolutePath, 4, preferGpu = true).getOrThrow()
            log("LITERT gpu-init-failure fallback runtime=${info.runtime}")
            assertTrue(info.runtime.contains("GPU 不可用回退"))
            assertTrue(info.runtime.contains("CPU/XNNPACK"))
        } finally {
            engine.unload()
        }
    }

    @Test
    fun onnxQnnRequestOnNonQualcommFallsBackToCpu() {
        val file = requireModel("onnx/mobilenetv2-12-qdq-static.onnx")
        val engine = OnnxClassifyEngine(supportsQnnNpu = false)
        try {
            engine.backend = OnnxExecutionBackend.QNN
            val info = engine.load(file.absolutePath, 4, preferGpu = false).getOrThrow()
            log("ONNX QNN unavailable fallback runtime=${info.runtime}")
            assertTrue(info.runtime.contains("非 Qualcomm"))
            assertTrue(info.runtime.contains("CPU"))
        } finally {
            engine.unload()
        }
    }

    @Test
    fun execuTorchQnnRejectedOnNonQualcommButXnnpackStillWorks() {
        val qnnFile = requireModel("executorch/efficientnet_v2_s_qnn_fp16.pte")
        val rejected = ExecuTorchEngine(supportsQnnNpu = false, socLabel = "MediaTek Dimensity 9300")
        val result = rejected.load(qnnFile.absolutePath, 4, preferGpu = false)
        val msg = result.exceptionOrNull()?.message.orEmpty()
        log("EXECUTORCH QNN rejected: $msg")
        assertTrue(result.isFailure)
        assertTrue(msg.contains("仅支持 Qualcomm"))
        assertFalse(rejected.isLoaded)

        val xnnFile = requireModel("executorch/efficientnet_v2_s_xnnpack_int8.pte")
        val cpuEngine = ExecuTorchEngine(supportsQnnNpu = false, socLabel = "MediaTek Dimensity 9300")
        try {
            val info = cpuEngine.load(xnnFile.absolutePath, 4, preferGpu = false).getOrThrow()
            log("EXECUTORCH XNNPACK on non-Qualcomm policy runtime=${info.runtime}")
            assertTrue(info.runtime.contains("XNNPACK"))
        } finally {
            cpuEngine.unload()
        }
    }
}
