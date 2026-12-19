package com.reserendipity.fern.core.model

import java.net.URLEncoder

enum class ModelTask(val label: String, val badge: String) {
    CHAT("对话 LLM", "LLM"),
    ASR("语音识别", "ASR"),
    TTS("语音合成", "TTS"),
    UPSCALE("图像超分", "超分"),
    CLASSIFY("图像分类", "分类"),
    DETECT("目标检测", "检测"),
    SEGMENT("图像分割", "分割"),
    GENERIC("通用模型", "MODEL"),
}

enum class DownloadSource(val label: String) {
    MODELSCOPE("ModelScope"),
    HF_MIRROR("HF 镜像"),
}

/** 内置模型的文件条目；[overrideRepo] 用于从另一个（同样只在 hf-mirror / ModelScope 上的）仓库取配套文件，如共享的类别标签。 */
data class RemoteFile(
    val path: String,
    val sizeBytes: Long,
    val overrideRepo: String? = null,
)

data class CatalogModel(
    val id: String,
    val name: String,
    val task: ModelTask,
    val format: ModelFormat,
    val paramsLabel: String,
    val description: String,
    val files: List<RemoteFile>,
    /** 各下载源对应的仓库 id，例如 "unsloth/Qwen3-0.6B-GGUF" */
    val sources: Map<DownloadSource, String>,
    /** 任务入口文件（相对模型目录），例如 Qwen3-0.6B-Q4_K_M.gguf 或 model.int8.onnx */
    val entryFile: String,
    val recommendedRam: String,
    val tags: List<String>,
    val license: String,
) {
    val totalBytes: Long get() = files.sumOf { it.sizeBytes }
    val sizeLabel: String get() = ModelProbe.formatBytes(totalBytes)

    /** 默认下载源：优先国内直连的 ModelScope，没有时才用 HF 镜像 */
    val defaultSource: DownloadSource
        get() = if (sources.containsKey(DownloadSource.MODELSCOPE)) DownloadSource.MODELSCOPE else DownloadSource.HF_MIRROR

    fun buildUrl(source: DownloadSource, file: RemoteFile): String? {
        val repo = sources[source] ?: return null
        val targetRepo = file.overrideRepo ?: repo
        val encodedPath = file.path.split('/').joinToString("/") {
            URLEncoder.encode(it, "UTF-8").replace("+", "%20")
        }
        return when (source) {
            DownloadSource.HF_MIRROR -> "https://hf-mirror.com/$targetRepo/resolve/main/$encodedPath"
            DownloadSource.MODELSCOPE -> "https://modelscope.cn/models/$targetRepo/resolve/master/$encodedPath"
        }
    }
}

/**
 * 内置模型目录：所有下载地址均为 hf-mirror.com 或 modelscope.cn 上的真实仓库
 * （2026-12-19 实测文件大小与可访问性）。
 * ONNX 语音模型目前只在 HF 镜像上有完整的 sherpa-onnx 配套文件。
 */
object ModelCatalog {

    private const val REPO_QWEN3_06 = "unsloth/Qwen3-0.6B-GGUF"
    private const val REPO_QWEN3_17 = "unsloth/Qwen3-1.7B-GGUF"
    private const val REPO_QWEN25_15 = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
    private const val REPO_QWEN3_06_LITERTLM = "litert-community/Qwen3-0.6B"
    private const val REPO_QWEN3_06_MNN = "MNN/Qwen3-0.6B-MNN"
    private const val REPO_REALESRGAN_ANIME_NCNN = "HNoise7676/RealESRGAN_x4plus_anime_6B_NCNN"
    private const val REPO_MOBILENETV4_TFLITE = "byoussef/MobileNetV4_Conv_Small_TFLite_224"
    private const val REPO_EFFICIENTNETV2S_EXECUTORCH = "software-mansion/EfficientNetV2-S-ExecuTorch"
    private const val REPO_MOBILENETV2_ONNX = "onnxmodelzoo/mobilenet_v2_Opset17"
    private const val REPO_EFFICIENTDET_TFLITE = "litert-community/efficientdet"
    private const val REPO_SELFIE_SEG = "litert-community/MediaPipe-Selfie-Segmentation"
    private const val REPO_SENSEVOICE = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    private const val REPO_VITS_ZH = "csukuangfj/sherpa-onnx-vits-zh-ll"

    val models: List<CatalogModel> = listOf(
        CatalogModel(
            id = "qwen3-0.6b-q4km",
            name = "Qwen3-0.6B",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "0.6B · Q4_K_M",
            description = "最轻的一档中文对话模型，约 378 MB，4GB 内存手机也能跑；建议先用它验证整条对话链路。",
            files = listOf(RemoteFile("Qwen3-0.6B-Q4_K_M.gguf", 396_705_472L)),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_QWEN3_06,
                DownloadSource.HF_MIRROR to REPO_QWEN3_06,
            ),
            entryFile = "Qwen3-0.6B-Q4_K_M.gguf",
            recommendedRam = "≥ 4 GB",
            tags = listOf("推荐首选", "Qwen3", "混合思考（默认关闭）"),
            license = "Apache-2.0",
        ),
        CatalogModel(
            id = "qwen3-1.7b-q4km",
            name = "Qwen3-1.7B",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "1.7B · Q4_K_M",
            description = "能力与速度平衡的中文对话模型，约 1.03 GB，适合 8GB 级手机。",
            files = listOf(RemoteFile("Qwen3-1.7B-Q4_K_M.gguf", 1_107_409_472L)),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_QWEN3_17,
                DownloadSource.HF_MIRROR to REPO_QWEN3_17,
            ),
            entryFile = "Qwen3-1.7B-Q4_K_M.gguf",
            recommendedRam = "≥ 8 GB",
            tags = listOf("Qwen3", "均衡"),
            license = "Apache-2.0",
        ),
        CatalogModel(
            id = "qwen2.5-1.5b-instruct-q4km",
            name = "Qwen2.5-1.5B-Instruct",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "1.5B · Q4_K_M",
            description = "非思考模式的经典中文对话模型，回答直接、不产生思考片段，约 1.04 GB。",
            files = listOf(RemoteFile("qwen2.5-1.5b-instruct-q4_k_m.gguf", 1_117_320_736L)),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_QWEN25_15,
                DownloadSource.HF_MIRROR to REPO_QWEN25_15,
            ),
            entryFile = "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            recommendedRam = "≥ 8 GB",
            tags = listOf("Qwen2.5", "非思考"),
            license = "Apache-2.0",
        ),
        CatalogModel(
            id = "qwen3-0.6b-litertlm",
            name = "Qwen3-0.6B · LiteRT-LM",
            task = ModelTask.CHAT,
            format = ModelFormat.LITERT_LM,
            paramsLabel = "0.6B · 动态 int4",
            description = "Google LiteRT-LM 官方容器版本，约 328 MB，由 litertlm-android SDK 直接加载，用于验证第 3 种可运行格式。",
            files = listOf(RemoteFile("Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm", 343_490_560L)),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_QWEN3_06_LITERTLM),
            entryFile = "Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm",
            recommendedRam = "≥ 4 GB",
            tags = listOf("LiteRT-LM", "Qwen3", "动态 int4"),
            license = "Apache-2.0",
        ),
        CatalogModel(
            id = "qwen3-0.6b-mnn",
            name = "Qwen3-0.6B · MNN",
            task = ModelTask.CHAT,
            format = ModelFormat.MNN,
            paramsLabel = "0.6B · HQQ 4-bit",
            description = "阿里 MNN 官方导出的 Qwen3-0.6B 目录模型（HQQ 4-bit 量化，约 419 MB），由 MNN 3.6.2 libllm JNI 直接加载，用于验证第 4 种可运行格式。",
            files = listOf(
                RemoteFile("config.json", 457L),
                RemoteFile("llm_config.json", 4_865L),
                RemoteFile("llm.mnn", 1_285_272L),
                RemoteFile("llm.mnn.weight", 413_503_970L),
                RemoteFile("tokenizer.mtok", 4_111_426L),
            ),
            sources = mapOf(DownloadSource.MODELSCOPE to REPO_QWEN3_06_MNN),
            entryFile = "config.json",
            recommendedRam = "≥ 4 GB",
            tags = listOf("MNN", "Qwen3", "HQQ 4-bit"),
            license = "Apache-2.0",
        ),
        CatalogModel(
            id = "realesrgan-x4plus-anime-ncnn",
            name = "Real-ESRGAN x4plus anime · ncnn",
            task = ModelTask.UPSCALE,
            format = ModelFormat.NCNN,
            paramsLabel = "Real-ESRGAN 6B · ×4",
            description = "轻量动漫 / 插画超分模型（6 个 RRDB 块，×4 放大，约 17.9 MB），由 ncnn Vulkan/CPU JNI 分块推理；低清截图、线稿、二次元图片放大效果最佳。",
            files = listOf(
                RemoteFile("RealESRGAN_x4plus_anime_6B.param", 43_719L),
                RemoteFile("RealESRGAN_x4plus_anime_6B.bin", 17_871_500L),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_REALESRGAN_ANIME_NCNN),
            entryFile = "RealESRGAN_x4plus_anime_6B.param",
            recommendedRam = "≥ 4 GB",
            tags = listOf("ncnn", "Real-ESRGAN", "×4 超分"),
            license = "BSD-3-Clause（Real-ESRGAN）",
        ),
        CatalogModel(
            id = "mobilenetv4-tflite",
            name = "MobileNetV4 Conv Small · LiteRT",
            task = ModelTask.CLASSIFY,
            format = ModelFormat.TFLITE,
            paramsLabel = "MobileNetV4 · 1000 类",
            description = "ImageNet-1k 图像分类模型（timm MobileNetV4 Conv Small，float32，约 14.4 MB），由 LiteRT 2.5.0 解释器加载（默认 CPU/XNNPACK，页面可切 GPU/OpenCL）；选择任意图片识别 Top-5 类别，用于验证第 6 种可运行格式。",
            files = listOf(
                RemoteFile("mobilenetv4_conv_small.e2400_r224_in1k_float32.tflite", 15_079_718L),
                RemoteFile("imagenet_classes.txt", 10_472L),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_MOBILENETV4_TFLITE),
            entryFile = "mobilenetv4_conv_small.e2400_r224_in1k_float32.tflite",
            recommendedRam = "≥ 4 GB",
            tags = listOf("LiteRT", "MobileNetV4", "ImageNet-1k"),
            license = "Apache-2.0（MobileNetV4 / timm）",
        ),
        CatalogModel(
            id = "efficientnetv2s-executorch",
            name = "EfficientNetV2-S · ExecuTorch",
            task = ModelTask.CLASSIFY,
            format = ModelFormat.EXECUTORCH,
            paramsLabel = "EfficientNetV2-S · 1000 类",
            description = "ImageNet-1k 图像分类模型（torchvision EfficientNetV2-S，XNNPACK 后端 int8 量化，约 32 MB），由 ExecuTorch 1.5.1 运行时在 CPU 上加载（XNNPACK 后端；在 Qualcomm 设备上导入 QNN 导出的 .pte 可自动改用 Hexagon NPU，非 Qualcomm 设备请使用 XNNPACK 版 .pte）；输入 1×3×384×384，选择任意图片识别 Top-5 类别，用于验证第 7 种可运行格式。",
            files = listOf(
                RemoteFile("xnnpack/efficientnet_v2_s_xnnpack_int8.pte", 33_572_128L),
                RemoteFile("imagenet_classes.txt", 10_472L, overrideRepo = REPO_MOBILENETV4_TFLITE),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_EFFICIENTNETV2S_EXECUTORCH),
            entryFile = "xnnpack/efficientnet_v2_s_xnnpack_int8.pte",
            recommendedRam = "≥ 4 GB",
            tags = listOf("ExecuTorch", "EfficientNetV2-S", "ImageNet-1k"),
            license = "Apache-2.0（EfficientNetV2-S / torchvision）",
        ),
        CatalogModel(
            id = "mobilenetv2-onnx",
            name = "MobileNetV2 · ONNX",
            task = ModelTask.CLASSIFY,
            format = ModelFormat.ONNX,
            paramsLabel = "MobileNetV2 · 1000 类",
            description = "ImageNet-1k 图像分类模型（torchvision MobileNetV2，float32，约 14 MB，单文件 .onnx，IR 8 / opset 17，输入 1×3×224×224 NCHW、输出 1×1000），由 ONNX Runtime 1.29.0 在 CPU 上加载（Qualcomm 设备可选 QNN HTP NPU 后端，其他设备选择 QNN 会回退 CPU）；选择任意图片识别 Top-5 类别，用于验证 ONNX 图像分类链路。",
            files = listOf(
                RemoteFile("mobilenet_v2_Opset17.onnx", 13_992_248L),
                RemoteFile("imagenet_classes.txt", 10_472L, overrideRepo = REPO_MOBILENETV4_TFLITE),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_MOBILENETV2_ONNX),
            entryFile = "mobilenet_v2_Opset17.onnx",
            recommendedRam = "≥ 4 GB",
            tags = listOf("ONNX Runtime", "MobileNetV2", "ImageNet-1k"),
            license = "Apache-2.0（MobileNetV2 / torchvision）",
        ),
        CatalogModel(
            id = "efficientdet-lite0-tflite",
            name = "EfficientDet-Lite0 · LiteRT",
            task = ModelTask.DETECT,
            format = ModelFormat.TFLITE,
            paramsLabel = "EfficientDet-Lite0 · 90 类",
            description = "COCO 目标检测模型（EfficientDet-Lite0，int8 量化，320×320 uint8 输入，约 4.3 MB），模型内置 TFLite Detection_PostProcess，直接输出框 / 类别 / 分数；由 LiteRT 2.5.0 解释器加载（默认 CPU/XNNPACK，页面可切 GPU/OpenCL），选图后自动在图上画框。",
            files = listOf(RemoteFile("efficientdet_lite0_detection.tflite", 4_561_184L)),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_EFFICIENTDET_TFLITE),
            entryFile = "efficientdet_lite0_detection.tflite",
            recommendedRam = "≥ 4 GB",
            tags = listOf("LiteRT", "EfficientDet-Lite0", "COCO 90 类"),
            license = "Apache-2.0（EfficientDet-Lite0 / TensorFlow Model Garden）",
        ),
        CatalogModel(
            id = "selfie-multiclass-tflite",
            name = "MediaPipe Selfie · LiteRT",
            task = ModelTask.SEGMENT,
            format = ModelFormat.TFLITE,
            paramsLabel = "Selfie Multiclass · 6 类",
            description = "MediaPipe 人像多类分割模型（Selfie Multiclass 256×256，float32，约 15.6 MB），输出 [1,256,256,6] 逐像素 6 类 logits：背景 / 头发 / 身体皮肤 / 面部皮肤 / 衣服 / 其他配饰；由 LiteRT 2.5.0 解释器加载（默认 CPU/XNNPACK，页面可切 GPU/OpenCL），选人像图后在图上叠加彩色半透明掩码。",
            files = listOf(RemoteFile("selfie_multiclass.tflite", 16_371_837L)),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_SELFIE_SEG),
            entryFile = "selfie_multiclass.tflite",
            recommendedRam = "≥ 4 GB",
            tags = listOf("LiteRT", "MediaPipe", "人像 6 类"),
            license = "Apache-2.0（MediaPipe Selfie Segmentation）",
        ),
        CatalogModel(
            id = "sensevoice-small-int8",
            name = "SenseVoice-Small",
            task = ModelTask.ASR,
            format = ModelFormat.ONNX,
            paramsLabel = "int8 · 228 MB",
            description = "中英日韩粤五语种离线语音识别，带逆文本正则化（ITN），3~5 秒音频识别耗时 <1 秒。",
            files = listOf(
                RemoteFile("model.int8.onnx", 239_233_841L),
                RemoteFile("tokens.txt", 315_894L),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_SENSEVOICE),
            entryFile = "model.int8.onnx",
            recommendedRam = "≥ 4 GB",
            tags = listOf("ASR", "多语种", "int8"),
            license = "Apache-2.0（模型条款见仓库）",
        ),
        CatalogModel(
            id = "vits-zh-ll",
            name = "VITS-zh-ll 中文 TTS",
            task = ModelTask.TTS,
            format = ModelFormat.ONNX,
            paramsLabel = "VITS · 116 MB",
            description = "中文多说话人语音合成（sherpa-onnx vits-zh-ll），带数字/日期文本正则规则，离线合成 WAV。",
            files = listOf(
                RemoteFile("model.onnx", 121_100_803L),
                RemoteFile("tokens.txt", 331L),
                RemoteFile("lexicon.txt", 376_868L),
                RemoteFile("phone.fst", 88_630L),
                RemoteFile("date.fst", 59_154L),
                RemoteFile("number.fst", 64_482L),
                RemoteFile("new_heteronym.fst", 21_974L),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_VITS_ZH),
            entryFile = "model.onnx",
            recommendedRam = "≥ 4 GB",
            tags = listOf("TTS", "中文", "多说话人"),
            license = "Apache-2.0（模型条款见仓库）",
        ),
    )

    fun byId(id: String): CatalogModel? = models.firstOrNull { it.id == id }
}