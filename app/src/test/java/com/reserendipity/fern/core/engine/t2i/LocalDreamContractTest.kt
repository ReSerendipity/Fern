package com.reserendipity.fern.core.engine.t2i

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Base64

/** 校验 Local Dream HTTP API 的请求 JSON、原始 RGB 解码与 SSE 事件解析（纯 JVM）。 */
class LocalDreamContractTest {

    @Test
    fun request_json_contains_documented_fields_and_omits_null_seed() {
        val request = T2iRequest(
            prompt = "a photo of a red apple on a wooden table",
            negativePrompt = "lowres, blurry",
            steps = 20,
            cfg = 7.5f,
            seed = 42L,
            width = 512,
            height = 768,
            scheduler = T2iScheduler.EULER_A,
        )
        val json = request.toJson()
        assertEquals("a photo of a red apple on a wooden table", json.getString("prompt"))
        assertEquals("lowres, blurry", json.getString("negative_prompt"))
        assertEquals(20, json.getInt("steps"))
        assertEquals(7.5, json.getDouble("cfg"), 0.0001)
        assertEquals(42L, json.getLong("seed"))
        assertEquals("euler_a", json.getString("scheduler"))
        assertEquals(512, json.getInt("width"))
        assertEquals(768, json.getInt("height"))
        // width/height 与 size 互斥：显式传宽高时不传 size 快捷字段
        assertFalse(json.has("size"))

        val noSeed = request.copy(seed = null).toJson()
        assertFalse(noSeed.has("seed"))
        assertNull(request.validate())
    }

    @Test
    fun ui_size_presets_only_expose_native_512() {
        // RMX5010 实测：anythingv5npu 传 512×768 会返回 200 + 512×768 PNG，但内容是噪声
        assertEquals(listOf(T2iSize(512, 512)), LocalDreamConfig.SIZE_PRESETS)
        assertTrue(LocalDreamConfig.SIZE_NOTE.contains("512×512"))
        assertTrue(LocalDreamConfig.SIZE_NOTE.contains("噪声"))
    }

    @Test
    fun request_validation_accepts_edges_and_rejects_invalid_values() {
        val valid = T2iRequest(prompt = "cat", steps = 1, cfg = 1f, seed = 0L, width = 64, height = 2048)
        assertNull(valid.validate())
        assertNull(valid.copy(steps = 50, cfg = 15f, seed = LocalDreamConfig.MAX_SEED, width = 2048, height = 64).validate())

        assertTrue(T2iRequest(prompt = "  ").validate()!!.contains("提示词"))
        assertTrue(T2iRequest(prompt = "cat", steps = 0).validate()!!.contains("采样步数"))
        assertTrue(T2iRequest(prompt = "cat", steps = 51).validate()!!.contains("采样步数"))
        assertTrue(T2iRequest(prompt = "cat", cfg = 0.5f).validate()!!.contains("CFG"))
        assertTrue(T2iRequest(prompt = "cat", cfg = 15.5f).validate()!!.contains("CFG"))
        assertTrue(T2iRequest(prompt = "cat", cfg = Float.NaN).validate()!!.contains("CFG"))
        assertTrue(T2iRequest(prompt = "cat", seed = -1L).validate()!!.contains("种子"))
        assertTrue(T2iRequest(prompt = "cat", seed = LocalDreamConfig.MAX_SEED + 1).validate()!!.contains("种子"))
        assertTrue(T2iRequest(prompt = "cat", width = 513).validate()!!.contains("8 的倍数"))
        assertTrue(T2iRequest(prompt = "cat", height = 56).validate()!!.contains("64–2048"))
        assertTrue(T2iRequest(prompt = "cat", width = 2056).validate()!!.contains("64–2048"))
    }

    @Test
    fun rgb_image_decodes_base64_and_converts_to_opaque_argb_pixels() {
        // 2×1：像素 0 红色 (255,0,0)，像素 1 (1,2,3)
        val raw = byteArrayOf(
            0xFF.toByte(), 0, 0,
            1, 2, 3,
        )
        val image = RgbImage.fromBase64(2, 1, 3, Base64.getEncoder().encodeToString(raw))
        assertEquals(2, image.width)
        assertEquals(1, image.height)
        assertEquals(3, image.channels)
        assertArrayEquals(raw, image.rgb)

        val argb = image.toArgbIntArray()
        assertArrayEquals(
            intArrayOf(
                0xFFFF0000.toInt(),
                0xFF010203.toInt(),
            ),
            argb,
        )
    }

    @Test
    fun rgb_image_rejects_bad_size_channels_length_and_base64() {
        assertThrows(IllegalArgumentException::class.java) {
            RgbImage(2, 1, 3, byteArrayOf(1, 2, 3))
        }
        assertThrows(IllegalArgumentException::class.java) {
            RgbImage(2, 1, 4, ByteArray(8))
        }
        assertThrows(IllegalArgumentException::class.java) {
            RgbImage(0, 1, 3, ByteArray(0))
        }
        assertThrows(IllegalArgumentException::class.java) {
            RgbImage.fromBase64(1, 1, 3, "not-base64!!!")
        }
        assertThrows(IllegalArgumentException::class.java) {
            RgbImage.fromBase64(1, 1, 3, "   ")
        }
    }

    @Test
    fun sse_parser_emits_progress_complete_and_error_events() {
        val raw = byteArrayOf(10, 20, 30, 40, 50, 60)
        val b64 = Base64.getEncoder().encodeToString(raw)
        val parser = LocalDreamSseParser()
        val events = mutableListOf<T2iEvent>()

        events += parser.feedLine(": keep-alive comment")
        events += parser.feedLine("event: progress")
        events += parser.feedLine("data: {\"type\":\"progress\",\"step\":3,\"total_steps\":10,\"image\":\"ignored\"}")
        events += parser.feedLine("")
        events += parser.feedLine("event: progress\r")
        events += parser.feedLine("data: {\"type\":\"progress\",\"step\":4,\"total_steps\":10}")
        events += parser.feedLine("\r")
        events += parser.feedLine("event: complete")
        events += parser.feedLine(
            "data: " + JSONObject().apply {
                put("type", "complete")
                put("image", b64)
                put("seed", 42)
                put("width", 2)
                put("height", 1)
                put("channels", 3)
                put("generation_time_ms", 3054)
                put("first_step_time_ms", 320)
            }.toString()
        )
        events += parser.feedLine("")
        events += parser.feedLine("event: error")
        events += parser.feedLine("data: {\"type\":\"error\",\"message\":\"模型分辨率不匹配\"}")
        events += parser.feedLine("")
        // 结束时没有空行也会 flush
        events += parser.feedLine("event: unknown")
        events += parser.feedLine("data: {\"type\":\"heartbeat\"}")
        events += parser.finish()

        assertEquals(5, events.size)
        assertEquals(T2iEvent.Progress(3, 10), events[0])
        assertEquals(T2iEvent.Progress(4, 10), events[1])

        val complete = events[2] as T2iEvent.Complete
        assertEquals(2, complete.result.image.width)
        assertEquals(1, complete.result.image.height)
        assertArrayEquals(raw, complete.result.image.rgb)
        assertEquals(42L, complete.result.seed)
        assertEquals(3054L, complete.result.generationTimeMs)
        assertEquals(320L, complete.result.firstStepTimeMs)

        val error = events[3] as T2iEvent.Error
        assertEquals("模型分辨率不匹配", error.message)
        assertEquals(T2iEvent.Unknown("heartbeat"), events[4])
    }

    @Test
    fun sse_parser_falls_back_to_event_name_and_reports_malformed_complete() {
        val parser = LocalDreamSseParser()
        val noType = parser.feedLine("event: progress") +
            parser.feedLine("data: {\"step\":1,\"total_steps\":12}") +
            parser.feedLine("")
        assertEquals(listOf<T2iEvent>(T2iEvent.Progress(1, 12)), noType)

        val malformed = parser.feedLine("data: {not-json") + parser.feedLine("")
        assertEquals(1, malformed.size)
        assertTrue((malformed[0] as T2iEvent.Error).message.contains("无法解析"))

        val badImage = parser.feedLine("event: complete") +
            parser.feedLine("data: {\"type\":\"complete\",\"image\":\"%%%\",\"width\":2,\"height\":1,\"channels\":3}") +
            parser.feedLine("")
        assertEquals(1, badImage.size)
        assertTrue((badImage[0] as T2iEvent.Error).message.contains("完成事件无效"))

        val unsupportedChannels = parser.feedLine("event: complete") +
            parser.feedLine("data: {\"type\":\"complete\",\"image\":\"AAAA\",\"width\":1,\"height\":1,\"channels\":4}") +
            parser.feedLine("")
        assertTrue((unsupportedChannels[0] as T2iEvent.Error).message.contains("3 通道"))
    }

    @Test
    fun error_message_extractor_supports_nested_and_plain_shapes() {
        assertEquals("bad prompt", extractErrorMessage(JSONObject("{\"message\":\"bad prompt\"}")))
        assertEquals(
            "invalid resolution",
            extractErrorMessage(JSONObject("{\"error\":{\"message\":\"invalid resolution\",\"type\":\"runtime\"}}")),
        )
        assertEquals("backend down", extractErrorMessage(JSONObject("{\"error\":\"backend down\"}")))
        assertEquals("missing field", extractErrorMessage(JSONObject("{\"detail\":\"missing field\"}")))
        assertNull(extractErrorMessage(JSONObject("{\"type\":\"error\"}")))
    }

    private fun assertThrows(expected: Class<out Throwable>, block: () -> Unit) {
        try {
            block()
        } catch (t: Throwable) {
            assertTrue("期望 ${expected.simpleName}，实际 ${t.javaClass.simpleName}", expected.isInstance(t))
            return
        }
        throw AssertionError("期望抛出 ${expected.simpleName}")
    }
}