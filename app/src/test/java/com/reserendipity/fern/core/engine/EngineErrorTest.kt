package com.reserendipity.fern.core.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class EngineErrorTest {

    @Test
    fun known_library_in_message_is_classified_with_readable_name() {
        val error = IllegalStateException("dlopen failed: libLiteRt.so not found").toEngineError()
        assertTrue(error is EngineError.NativeLibraryMissing)
        assertEquals("LiteRT", (error as EngineError.NativeLibraryMissing).library)
    }

    @Test
    fun unsatisfied_link_error_is_classified_with_readable_name() {
        val error = UnsatisfiedLinkError("dlopen failed: library \"libfern_ncnn_jni.so\" not found").toEngineError()
        assertTrue(error is EngineError.NativeLibraryMissing)
        assertEquals("ncnn", (error as EngineError.NativeLibraryMissing).library)
    }

    @Test
    fun custom_op_is_unsupported_contract() {
        val error = IllegalStateException("unresolved custom op: TFLite_Detection_PostProcess").toEngineError()
        assertTrue(error is EngineError.UnsupportedContract)
    }

    @Test
    fun out_of_memory_error_is_classified() {
        assertTrue(OutOfMemoryError("failed to allocate").toEngineError() is EngineError.OutOfMemory)
    }

    @Test
    fun not_loaded_message_is_classified() {
        assertTrue(IllegalStateException("模型未加载").toEngineError() is EngineError.ModelNotLoaded)
    }

    @Test
    fun unknown_error_keeps_raw_detail() {
        val error = IllegalStateException("something odd").toEngineError()
        assertTrue(error is EngineError.Unknown)
        assertEquals("something odd", error.detail)
    }
}
