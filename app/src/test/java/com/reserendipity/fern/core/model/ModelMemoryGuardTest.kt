package com.reserendipity.fern.core.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelMemoryGuardTest {

    private val mib = 1024L * 1024L

    @Test
    fun llm_uses_at_least_512_mib_reserve() {
        val size = 396L * mib
        assertEquals((396 + 512) * mib, ModelMemoryGuard.requiredBytes(size, ModelFormat.GGUF.id))
        assertEquals((396 + 512) * mib, ModelMemoryGuard.requiredBytes(size, ModelFormat.LITERT_LM.id))
        assertEquals((396 + 512) * mib, ModelMemoryGuard.requiredBytes(size, ModelFormat.MNN.id))
    }

    @Test
    fun llm_reserve_grows_with_model_size_beyond_512_mib() {
        val size = 3_000L * mib
        assertEquals(size + size / 3, ModelMemoryGuard.requiredBytes(size, ModelFormat.GGUF.id))
    }

    @Test
    fun non_llm_formats_use_256_mib_reserve() {
        val size = 100L * mib
        assertEquals(356L * mib, ModelMemoryGuard.requiredBytes(size, ModelFormat.TFLITE.id))
        assertEquals(356L * mib, ModelMemoryGuard.requiredBytes(size, ModelFormat.ONNX.id))
        assertEquals(356L * mib, ModelMemoryGuard.requiredBytes(size, ModelFormat.NCNN.id))
    }

    @Test
    fun memory_error_only_when_available_is_below_required() {
        val size = 396L * mib
        val required = ModelMemoryGuard.requiredBytes(size, ModelFormat.GGUF.id)
        assertNull(ModelMemoryGuard.memoryLoadError(required, size, ModelFormat.GGUF.id))
        assertNull(ModelMemoryGuard.memoryLoadError(required + 1, size, ModelFormat.GGUF.id))

        val error = ModelMemoryGuard.memoryLoadError(required - 1, size, ModelFormat.GGUF.id)
        assertNotNull(error)
        assertTrue(error!!.contains("可用内存不足"))
        assertTrue(error.contains("运行预留"))
    }

    @Test
    fun unknown_values_do_not_block_loading() {
        assertNull(ModelMemoryGuard.memoryLoadError(0L, 396L * mib, ModelFormat.GGUF.id))
        assertNull(ModelMemoryGuard.memoryLoadError(-1L, 396L * mib, ModelFormat.GGUF.id))
        assertNull(ModelMemoryGuard.memoryLoadError(1024L * mib, 0L, ModelFormat.GGUF.id))
        assertEquals(0L, ModelMemoryGuard.requiredBytes(0L, ModelFormat.GGUF.id))
    }

    @Test
    fun parses_mem_available_from_proc_meminfo() {
        val text = "MemTotal:       15469988 kB\nMemFree:          319068 kB\nMemAvailable:    8978400 kB\n"
        assertEquals(8_978_400L * 1024L, ModelMemoryGuard.parseMemAvailableBytes(text))
        assertEquals(0L, ModelMemoryGuard.parseMemAvailableBytes("MemTotal: 15469988 kB\n"))
        assertEquals(0L, ModelMemoryGuard.parseMemAvailableBytes("MemAvailable: not-a-number kB\n"))
    }
}