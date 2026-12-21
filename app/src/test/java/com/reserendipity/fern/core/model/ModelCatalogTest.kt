package com.reserendipity.fern.core.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** 校验内置模型目录：仓库、文件大小、下载 URL 与默认源。 */
class ModelCatalogTest {

    @Test
    fun catalog_has_expected_models() {
        assertEquals(29, ModelCatalog.models.size)
        assertEquals(29, ModelCatalog.models.map { it.id }.toSet().size)
        assertEquals(14, ModelCatalog.models.count { it.task == ModelTask.CHAT && it.format == ModelFormat.GGUF })
        assertEquals(1, ModelCatalog.models.count { it.task == ModelTask.CHAT && it.format == ModelFormat.LITERT_LM })
        assertEquals(1, ModelCatalog.models.count { it.task == ModelTask.CHAT && it.format == ModelFormat.MNN })
        assertEquals(1, ModelCatalog.models.count { it.task == ModelTask.ASR && it.format == ModelFormat.ONNX })
        assertEquals(1, ModelCatalog.models.count { it.task == ModelTask.TTS && it.format == ModelFormat.ONNX })
        assertEquals(1, ModelCatalog.models.count { it.task == ModelTask.UPSCALE && it.format == ModelFormat.NCNN })
        assertEquals(4, ModelCatalog.models.count { it.task == ModelTask.CLASSIFY && it.format == ModelFormat.TFLITE })
        assertEquals(1, ModelCatalog.models.count { it.task == ModelTask.CLASSIFY && it.format == ModelFormat.EXECUTORCH })
        assertEquals(1, ModelCatalog.models.count { it.task == ModelTask.CLASSIFY && it.format == ModelFormat.ONNX })
        assertEquals(1, ModelCatalog.models.count { it.task == ModelTask.DETECT && it.format == ModelFormat.TFLITE })
        assertEquals(2, ModelCatalog.models.count { it.task == ModelTask.SEGMENT && it.format == ModelFormat.TFLITE })
        assertEquals(1, ModelCatalog.models.count { it.task == ModelTask.T2I })
    }

    @Test
    fun t2i_model_is_builtin_dreamshaper_lcm_with_official_checksum() {
        val t2i = ModelCatalog.byId("dreamshaper8-lcm-q4_0")
        assertNotNull(t2i)
        t2i!!
        assertEquals(ModelTask.T2I, t2i.task)
        assertEquals(ModelFormat.GGUF, t2i.format)
        assertEquals("DreamShaper8_LCM_q4_0.gguf", t2i.entryFile)
        val file = t2i.files.single()
        assertEquals("DreamShaper8_LCM_q4_0.gguf", file.path)
        assertEquals(1_625_373_856L, file.sizeBytes)
        assertEquals("a59b01541f145b1f799390922d99eb1182274e05f9e3037b7f627c5577b78866", file.sha256)
        assertEquals(setOf(DownloadSource.HF_MIRROR), t2i.sources.keys)
        assertEquals("haven-ai-companion/dreamshaper8-lcm-gguf", t2i.sources[DownloadSource.HF_MIRROR])
        assertEquals(DownloadSource.HF_MIRROR, t2i.defaultSource)
        assertEquals(
            "https://hf-mirror.com/haven-ai-companion/dreamshaper8-lcm-gguf/resolve/main/DreamShaper8_LCM_q4_0.gguf",
            t2i.buildUrl(DownloadSource.HF_MIRROR, file),
        )
        assertTrue(t2i.license.contains("CreativeML OpenRAIL-M"))
        assertTrue(t2i.recommendedRam.isNotBlank())
    }

    @Test
    fun default_sources_prefer_modelscope_then_hf_mirror() {
        ModelCatalog.models.forEach { m ->
            if (m.sources.containsKey(DownloadSource.MODELSCOPE)) {
                assertEquals(DownloadSource.MODELSCOPE, m.defaultSource)
            } else {
                assertEquals(DownloadSource.HF_MIRROR, m.defaultSource)
            }
        }
        ModelCatalog.models.filter { it.task == ModelTask.CHAT && it.format == ModelFormat.GGUF }.forEach {
            assertTrue(it.sources.containsKey(DownloadSource.MODELSCOPE))
            assertTrue(it.sources.containsKey(DownloadSource.HF_MIRROR))
        }
        // LiteRT-LM 官方容器目前只在 HF 镜像有：默认源必须回退到 HF_MIRROR
        ModelCatalog.models.filter { it.format == ModelFormat.LITERT_LM }.forEach {
            assertEquals(setOf(DownloadSource.HF_MIRROR), it.sources.keys)
            assertEquals(DownloadSource.HF_MIRROR, it.defaultSource)
        }
        // MNN 目录模型在 ModelScope 的 MNN/Qwen3-0.6B-MNN：默认源为 ModelScope，入口为 config.json
        ModelCatalog.models.filter { it.format == ModelFormat.MNN }.forEach {
            assertEquals(setOf(DownloadSource.MODELSCOPE), it.sources.keys)
            assertEquals(DownloadSource.MODELSCOPE, it.defaultSource)
            assertEquals("config.json", it.entryFile)
        }
        // ncnn 超分模型只在 HF 镜像有：默认源回退 HF_MIRROR，入口为 .param，同目录需有同名 .bin
        ModelCatalog.models.filter { it.format == ModelFormat.NCNN }.forEach {
            assertEquals(setOf(DownloadSource.HF_MIRROR), it.sources.keys)
            assertEquals(DownloadSource.HF_MIRROR, it.defaultSource)
            assertTrue(it.entryFile.endsWith(".param"))
            val base = it.entryFile.removeSuffix(".param")
            assertTrue(it.files.any { f -> f.path == "$base.bin" })
            assertEquals(ModelTask.UPSCALE, it.task)
        }
        // TFLite 模型都只在 HF 镜像有：入口为 .tflite；图像分类附带 imagenet_classes.txt，目标检测用内置 COCO 标签，图像分割用内置 6 / 21 类标签
        ModelCatalog.models.filter { it.format == ModelFormat.TFLITE }.forEach {
            assertEquals(setOf(DownloadSource.HF_MIRROR), it.sources.keys)
            assertEquals(DownloadSource.HF_MIRROR, it.defaultSource)
            assertTrue(it.entryFile.endsWith(".tflite"))
            when (it.task) {
                ModelTask.CLASSIFY -> assertTrue(it.files.any { f -> f.path == "imagenet_classes.txt" })
                ModelTask.DETECT -> {
                    assertEquals(1, it.files.size)
                    assertTrue(it.description.contains("Detection_PostProcess"))
                }
                ModelTask.SEGMENT -> {
                    assertEquals(1, it.files.size)
                    when (it.id) {
                        "selfie-multiclass-tflite" -> {
                            assertEquals(16_371_837L, it.totalBytes)
                            assertTrue(it.description.contains("6 类"))
                            assertEquals("litert-community/MediaPipe-Selfie-Segmentation", it.sources[DownloadSource.HF_MIRROR])
                        }
                        "deeplabv3-257-int8-tflite" -> {
                            assertEquals(1_025_056L, it.totalBytes)
                            assertEquals("tflite/model.tflite", it.entryFile)
                            assertEquals("tflite/model.tflite", it.files.single().path)
                            assertTrue(
                                it.buildUrl(DownloadSource.HF_MIRROR, it.files.single())!!
                                    .endsWith("/resolve/main/tflite/model.tflite"),
                            )
                            assertTrue(it.description.contains("21 类"))
                            assertEquals("anan19990108/deeplabv3-257-int8-onnx-tflite-qnn", it.sources[DownloadSource.HF_MIRROR])
                        }
                        else -> throw AssertionError("unexpected TFLite segment model ${it.id}")
                    }
                }
                else -> throw AssertionError("unexpected TFLite task ${it.task} for ${it.id}")
            }
        }
        // LiteRT 量化分类模型：int8 NHWC 输入 + 图内 softmax 的 int8 概率输出，标签复用同一 ImageNet 标签文件
        val quantClassify = ModelCatalog.byId("mobilenetv4-int8-tflite")
        assertNotNull(quantClassify)
        assertEquals(ModelTask.CLASSIFY, quantClassify!!.task)
        assertEquals(ModelFormat.TFLITE, quantClassify.format)
        assertEquals("anan19990108/mobilenetv4-conv-small-int8-onnx-tflite-qnn", quantClassify.sources[DownloadSource.HF_MIRROR])
        assertEquals("tflite/model.tflite", quantClassify.entryFile)
        val quantMain = quantClassify.files.first { it.path == "tflite/model.tflite" }
        assertEquals(4_152_048L, quantMain.sizeBytes)
        assertTrue(
            quantClassify.buildUrl(DownloadSource.HF_MIRROR, quantMain)!!
                .endsWith("/resolve/main/tflite/model.tflite"),
        )
        assertEquals("byoussef/MobileNetV4_Conv_Small_TFLite_224", quantClassify.files.first { it.path == "imagenet_classes.txt" }.overrideRepo)
        assertTrue(quantClassify.description.contains("int8"))
        // NCHW 分类模型 1：litert-community MobileNet-v2 int8 channelwise（int8 NCHW 输入、int8 logits 输出、许可证未声明）
        val nchwV2 = ModelCatalog.byId("mobilenetv2-int8-tflite")
        assertNotNull(nchwV2)
        assertEquals(ModelTask.CLASSIFY, nchwV2!!.task)
        assertEquals(ModelFormat.TFLITE, nchwV2.format)
        assertEquals("litert-community/MobileNet-v2", nchwV2.sources[DownloadSource.HF_MIRROR])
        assertEquals("mobilenet_v2_int8_channelwise.tflite", nchwV2.entryFile)
        val nchwV2Main = nchwV2.files.first { it.path == "mobilenet_v2_int8_channelwise.tflite" }
        assertEquals(4_005_520L, nchwV2Main.sizeBytes)
        assertEquals("8ec776c5b4cd99a024f7dd3f2c9eced750d80f5ebeca6de7bc8021ecf922c9c3", nchwV2Main.sha256)
        assertEquals("byoussef/MobileNetV4_Conv_Small_TFLite_224", nchwV2.files.first { it.path == "imagenet_classes.txt" }.overrideRepo)
        assertTrue(nchwV2.description.contains("NCHW"))
        assertTrue(nchwV2.description.contains("int8"))
        assertTrue(nchwV2.license.contains("未声明"))
        // NCHW 分类模型 2：Arm MobileNetV3-Small int8（float32 NCHW 输入、int8 logits 输出、BSD-3-Clause）
        val nchwV3 = ModelCatalog.byId("mobilenetv3-small-int8-tflite")
        assertNotNull(nchwV3)
        assertEquals(ModelTask.CLASSIFY, nchwV3!!.task)
        assertEquals(ModelFormat.TFLITE, nchwV3.format)
        assertEquals("Arm/mobilenet-v3-small-int8-litert", nchwV3.sources[DownloadSource.HF_MIRROR])
        assertEquals("mobilenet_v3_small_android_litert_optimized.tflite", nchwV3.entryFile)
        val nchwV3Main = nchwV3.files.first { it.path == "mobilenet_v3_small_android_litert_optimized.tflite" }
        assertEquals(2_952_376L, nchwV3Main.sizeBytes)
        assertEquals("6a6b1d103220c1c2b45e297c58659b8dad5664850c0234791311ea8de6bfbb6e", nchwV3Main.sha256)
        assertEquals("byoussef/MobileNetV4_Conv_Small_TFLite_224", nchwV3.files.first { it.path == "imagenet_classes.txt" }.overrideRepo)
        assertTrue(nchwV3.description.contains("NCHW"))
        assertTrue(nchwV3.description.contains("float32"))
        assertTrue(nchwV3.license.contains("BSD-3-Clause"))
        // ExecuTorch 图像分类模型只在 HF 镜像有：入口为 .pte（xnnpack/ 子目录），标签复用同一 hf-mirror 上的 ImageNet 类别文件
        ModelCatalog.models.filter { it.format == ModelFormat.EXECUTORCH }.forEach {
            assertEquals(setOf(DownloadSource.HF_MIRROR), it.sources.keys)
            assertEquals(DownloadSource.HF_MIRROR, it.defaultSource)
            assertTrue(it.entryFile.endsWith(".pte"))
            assertEquals(ModelTask.CLASSIFY, it.task)
            val labels = it.files.firstOrNull { f -> f.path == "imagenet_classes.txt" }
            assertNotNull(labels)
            assertTrue(labels!!.overrideRepo!!.startsWith("byoussef/"))
        }
        // ONNX 图像分类模型（MobileNetV2）只在 HF 镜像有：单文件 .onnx + 共享 imagenet_classes.txt
        ModelCatalog.models.filter { it.format == ModelFormat.ONNX && it.task == ModelTask.CLASSIFY }.forEach {
            assertEquals(setOf(DownloadSource.HF_MIRROR), it.sources.keys)
            assertEquals(DownloadSource.HF_MIRROR, it.defaultSource)
            assertTrue(it.entryFile.endsWith(".onnx"))
            assertEquals("mobilenetv2-onnx", it.id)
            assertEquals("onnxmodelzoo/mobilenet_v2_Opset17", it.sources[DownloadSource.HF_MIRROR])
            val model = it.files.firstOrNull { f -> f.path == it.entryFile }
            assertNotNull(model)
            assertEquals(13_992_248L, model!!.sizeBytes)
            assertTrue(it.description.contains("ONNX Runtime"))
            val labels = it.files.firstOrNull { f -> f.path == "imagenet_classes.txt" }
            assertNotNull(labels)
            assertEquals("byoussef/MobileNetV4_Conv_Small_TFLite_224", labels!!.overrideRepo)
            assertEquals(10_472L, labels.sizeBytes)
        }
    }

    @Test
    fun download_urls_use_hf_mirror_or_modelscope() {
        ModelCatalog.models.forEach { m ->
            m.sources.forEach { (source, repo) ->
                m.files.forEach { rf ->
                    val url = m.buildUrl(source, rf)
                    assertNotNull("url missing for ${m.id}/${rf.path}", url)
                    val targetRepo = rf.overrideRepo ?: repo
                    val expectedPrefix = when (source) {
                        DownloadSource.HF_MIRROR -> "https://hf-mirror.com/$targetRepo/resolve/main/"
                        DownloadSource.MODELSCOPE -> "https://modelscope.cn/models/$targetRepo/resolve/master/"
                    }
                    assertTrue("unexpected url: $url", url!!.startsWith(expectedPrefix))
                    assertTrue(url.endsWith(rf.path))
                }
            }
        }
    }

    @Test
    fun entry_file_is_part_of_files_and_sizes_are_positive() {
        ModelCatalog.models.forEach { m ->
            assertTrue("${m.id} entryFile missing", m.files.any { it.path == m.entryFile })
            assertTrue("${m.id} has no files", m.files.isNotEmpty())
            m.files.forEach {
                assertTrue("${m.id}/${it.path} size", it.sizeBytes > 0)
                assertTrue("${m.id}/${it.path} sha256 必须是 64 位小写十六进制", it.sha256.matches(Regex("[0-9a-f]{64}")))
            }
            assertEquals(m.files.sumOf { it.sizeBytes }, m.totalBytes)
            assertTrue(m.recommendedRam.isNotBlank())
        }
    }

    @Test
    fun license_metadata_matches_upstream_reality() {
        val vits = ModelCatalog.byId("vits-zh-ll")
        assertNotNull(vits)
        assertTrue(vits!!.license.contains("未声明"))
        assertTrue(vits.license.contains("个人学习"))
        val senseVoice = ModelCatalog.models.firstOrNull { it.id == "sensevoice-small-int8" }
        assertNotNull(senseVoice)
        assertTrue(senseVoice!!.license.contains("Apache-2.0"))
        val minicpm5 = ModelCatalog.byId("minicpm5-15b-a2.5b-iq2s")
        assertNotNull(minicpm5)
        assertEquals("bartowski/MiniCPM5-15B-A2.5B-GGUF", minicpm5!!.sources[DownloadSource.HF_MIRROR])
        assertEquals("bartowski/MiniCPM5-15B-A2.5B-GGUF", minicpm5.sources[DownloadSource.MODELSCOPE])
        assertEquals(5_289_284_896L, minicpm5.totalBytes)
        assertEquals("MiniCPM5-15B-A2.5B-IQ2_S.gguf", minicpm5.entryFile)
        assertEquals("Apache-2.0", minicpm5.license)
        assertTrue(minicpm5.recommendedRam.contains("16"))
    }

    @Test
    fun speech_models_are_hf_mirror_only() {
        ModelCatalog.models.filter { it.task == ModelTask.ASR || it.task == ModelTask.TTS }.forEach {
            assertEquals(setOf(DownloadSource.HF_MIRROR), it.sources.keys)
        }
    }

    @Test
    fun tested_family_gguf_models_are_registered_with_licenses() {
        val expected = mapOf(
            "gemma3-1b-it-q4km" to "Gemma Terms of Use",
            "glm-edge-1.5b-chat-q4km" to "GLM-Edge License",
            "smollm2-1.7b-instruct-q4km" to "Apache-2.0",
            "deepseek-r1-distill-qwen-1.5b-q4km" to "MIT",
            "llama-3.2-3b-instruct-q4km" to "Llama 3.2 Community License",
            "mistral-7b-instruct-v0.3-q4km" to "Apache-2.0",
            "internlm2.5-7b-chat-q4km" to "InternLM 自定义许可",
            "phi-4-mini-instruct-q4km" to "MIT",
        )
        expected.forEach { (id, licensePart) ->
            val model = ModelCatalog.byId(id)
            assertNotNull("missing $id", model)
            assertEquals(ModelTask.CHAT, model!!.task)
            assertEquals(ModelFormat.GGUF, model.format)
            assertTrue("$id license=${model.license}", model.license.contains(licensePart))
            assertTrue("$id should describe RMX5010 test data", model.description.contains("RMX5010 真机实测"))
            assertNotNull("$id must have both sources", model.sources[DownloadSource.MODELSCOPE])
            assertNotNull("$id must have both sources", model.sources[DownloadSource.HF_MIRROR])
        }
        // GLM-Edge 在 ModelScope 与 hf-mirror 的仓库组织名不同
        assertEquals(
            "ZhipuAI/glm-edge-1.5b-chat-gguf",
            ModelCatalog.byId("glm-edge-1.5b-chat-q4km")!!.sources[DownloadSource.MODELSCOPE],
        )
        assertEquals(
            "zai-org/glm-edge-1.5b-chat-gguf",
            ModelCatalog.byId("glm-edge-1.5b-chat-q4km")!!.sources[DownloadSource.HF_MIRROR],
        )
    }
}