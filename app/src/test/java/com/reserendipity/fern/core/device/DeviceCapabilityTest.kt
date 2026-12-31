package com.reserendipity.fern.core.device

import com.reserendipity.fern.core.engine.executorch.execuTorchQnnLoadFailureMessage
import com.reserendipity.fern.core.engine.executorch.execuTorchQnnUnavailableMessage
import com.reserendipity.fern.core.engine.llama.GgufBackend
import com.reserendipity.fern.core.engine.llama.ggufBackendPlan
import com.reserendipity.fern.core.engine.onnx.OnnxBackendAttempt
import com.reserendipity.fern.core.engine.onnx.OnnxExecutionBackend
import com.reserendipity.fern.core.engine.onnx.parseStoredOnnxBackend
import com.reserendipity.fern.core.engine.onnx.planOnnxAttempts
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DeviceCapabilityTest {

    @Test
    fun socVendorClassifiesKnownHints() {
        assertEquals(SocVendor.QUALCOMM, SocVendor.fromHints("Qualcomm", "SM8750", "sun"))
        assertEquals(SocVendor.QUALCOMM, SocVendor.fromHints("", "", "qcom", "kalama"))
        assertEquals(SocVendor.MEDIATEK, SocVendor.fromHints("MediaTek", "MT6989"))
        assertEquals(SocVendor.MEDIATEK, SocVendor.fromHints("", "", "mt6989"))
        assertEquals(SocVendor.SAMSUNG, SocVendor.fromHints("Samsung", "Exynos 2400"))
        assertEquals(SocVendor.GOOGLE, SocVendor.fromHints("Google", "Tensor G4"))
        assertEquals(SocVendor.HUAWEI, SocVendor.fromHints("HiSilicon", "Kirin 9000S"))
        assertEquals(SocVendor.UNISOC, SocVendor.fromHints("UNISOC", "T820"))
    }

    @Test
    fun socVendorDoesNotTreatBlankOrBrandOnlyAsKnownVendor() {
        assertEquals(SocVendor.OTHER, SocVendor.fromHints())
        assertEquals(SocVendor.OTHER, SocVendor.fromHints("", "  "))
        assertEquals(SocVendor.OTHER, SocVendor.fromHints("realme", "RMX5010"))
    }

    @Test
    fun capabilityDerivedFlagsRequireArm64Qualcomm() {
        assertTrue(cap(SocVendor.QUALCOMM, arm64 = true).supportsQnnNpu)
        assertTrue(cap(SocVendor.QUALCOMM, arm64 = true).supportsSnapdragonLlamaRuntime)
        assertFalse(cap(SocVendor.MEDIATEK, arm64 = true).supportsQnnNpu)
        assertFalse(cap(SocVendor.MEDIATEK, arm64 = true).supportsSnapdragonLlamaRuntime)
        assertFalse(cap(SocVendor.QUALCOMM, arm64 = false).supportsQnnNpu)
        assertFalse(cap(SocVendor.QUALCOMM, arm64 = false).supportsSnapdragonLlamaRuntime)
    }

    @Test
    fun ggufPlanFallsBackToCpuOnNonSnapdragon() {
        for (backend in GgufBackend.entries) {
            assertEquals(listOf(GgufBackend.CPU), ggufBackendPlan(backend, snapdragonAvailable = false))
        }
    }

    @Test
    fun ggufPlanMatchesExpectedOrderOnSnapdragon() {
        assertEquals(
            listOf(GgufBackend.HTP, GgufBackend.OPENCL, GgufBackend.CPU),
            ggufBackendPlan(GgufBackend.AUTO, snapdragonAvailable = true),
        )
        assertEquals(listOf(GgufBackend.CPU), ggufBackendPlan(GgufBackend.CPU, snapdragonAvailable = true))
        assertEquals(
            listOf(GgufBackend.OPENCL, GgufBackend.CPU),
            ggufBackendPlan(GgufBackend.OPENCL, snapdragonAvailable = true),
        )
        assertEquals(
            listOf(GgufBackend.HTP, GgufBackend.CPU),
            ggufBackendPlan(GgufBackend.HTP, snapdragonAvailable = true),
        )
    }

    @Test
    fun onnxQnnPlanSkipsQnnWhenUnsupported() {
        val unsupported = planOnnxAttempts(OnnxExecutionBackend.QNN, qnnSupported = false)
        assertEquals(1, unsupported.size)
        assertEquals(OnnxExecutionBackend.CPU, unsupported[0].mode)
        assertTrue(unsupported[0].label.contains("非 Qualcomm"))

        val supported = planOnnxAttempts(OnnxExecutionBackend.QNN, qnnSupported = true)
        assertEquals(
            listOf(OnnxExecutionBackend.QNN, OnnxExecutionBackend.CPU),
            supported.map { it.mode },
        )
        assertTrue(supported[1].label.contains("QNN 回退"))
    }

    @Test
    fun onnxCpuPlanIsAlwaysPlainCpu() {
        val expected = listOf(OnnxBackendAttempt(OnnxExecutionBackend.CPU, "CPU"))
        assertEquals(expected, planOnnxAttempts(OnnxExecutionBackend.CPU, qnnSupported = true))
        assertEquals(expected, planOnnxAttempts(OnnxExecutionBackend.CPU, qnnSupported = false))
    }

    @Test
    fun onnxBackendEnumExposesOnlyCpuAndQnn() {
        assertEquals(
            listOf(OnnxExecutionBackend.CPU, OnnxExecutionBackend.QNN),
            OnnxExecutionBackend.entries,
        )
        assertEquals(listOf("CPU", "QNN NPU"), OnnxExecutionBackend.entries.map { it.label })
    }

    @Test
    fun onnxStoredBackendMigratesLegacyValuesToCpu() {
        assertEquals(OnnxExecutionBackend.CPU, parseStoredOnnxBackend(null))
        assertEquals(OnnxExecutionBackend.CPU, parseStoredOnnxBackend("CPU"))
        assertEquals(OnnxExecutionBackend.QNN, parseStoredOnnxBackend("QNN"))
        assertEquals(OnnxExecutionBackend.CPU, parseStoredOnnxBackend("AUTO"))
        assertEquals(OnnxExecutionBackend.CPU, parseStoredOnnxBackend("XNNPACK"))
        assertEquals(OnnxExecutionBackend.CPU, parseStoredOnnxBackend("NNAPI"))
        assertEquals(OnnxExecutionBackend.CPU, parseStoredOnnxBackend("unknown"))
    }

    @Test
    fun execuTorchQnnGateRejectsOnlyUnsupportedQnnModels() {
        assertNull(execuTorchQnnUnavailableMessage(qnn = false, qnnSupported = false, socLabel = "MediaTek"))
        assertNull(execuTorchQnnUnavailableMessage(qnn = true, qnnSupported = true, socLabel = "Qualcomm SM8750"))

        val msg = execuTorchQnnUnavailableMessage(qnn = true, qnnSupported = false, socLabel = "MediaTek Dimensity")
        assertNotNull(msg)
        assertTrue(msg!!.contains("仅支持 Qualcomm"))
        assertTrue(msg.contains("MediaTek Dimensity"))
        assertTrue(msg.contains("XNNPACK"))
    }

    @Test
    fun execuTorchQnnLoadFailureExplainsSocBinding() {
        assertEquals("raw failure", execuTorchQnnLoadFailureMessage(qnn = false, socLabel = "Qualcomm SM8750", raw = "raw failure"))
        val msg = execuTorchQnnLoadFailureMessage(qnn = true, socLabel = "Qualcomm SM8750", raw = "boom")
        assertTrue(msg.contains("Qualcomm SM8750"))
        assertTrue(msg.contains("HTP"))
        assertTrue(msg.contains("XNNPACK"))
    }

    private fun cap(vendor: SocVendor, arm64: Boolean): DeviceCapability = DeviceCapability(
        manufacturer = "Test",
        model = "Test",
        soc = vendor.label,
        hardware = "test",
        androidRelease = "16",
        apiLevel = 36,
        abis = if (arm64) listOf("arm64-v8a") else listOf("armeabi-v7a"),
        cpuCores = 8,
        cpuMaxFreqGhz = null,
        cpuFeatures = emptyList(),
        supportsI8mm = false,
        supportsDotprod = false,
        supportsBf16 = false,
        totalRamBytes = 0,
        availRamBytes = 0,
        appHeapLimitBytes = 0,
        dataFreeBytes = 0,
        dataTotalBytes = 0,
        recommendedThreads = 4,
        recommendedModelBudgetBytes = 0,
        suggestions = emptyList(),
        socVendor = vendor,
        isArm64 = arm64,
        supportsOpenCl = true,
        supportsVulkan = true,
    )
}
