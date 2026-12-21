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
    T2I("文生图", "T2I"),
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
    /** 文件内容的 SHA-256（小写十六进制），下载/跳过/登记时均会校验。 */
    val sha256: String,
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
    private const val REPO_QWEN3_4B_2507 = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
    private const val REPO_QWEN3_8B = "Qwen/Qwen3-8B-GGUF"
    private const val REPO_MINICPM5_15B = "bartowski/MiniCPM5-15B-A2.5B-GGUF"
    private const val REPO_GEMMA3_1B = "bartowski/google_gemma-3-1b-it-GGUF"
    private const val REPO_GLM_EDGE_15B_MS = "ZhipuAI/glm-edge-1.5b-chat-gguf"
    private const val REPO_GLM_EDGE_15B_HF = "zai-org/glm-edge-1.5b-chat-gguf"
    private const val REPO_SMOLLM2_17B = "bartowski/SmolLM2-1.7B-Instruct-GGUF"
    private const val REPO_DEEPSEEK_R1_QWEN_15B = "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF"
    private const val REPO_LLAMA32_3B = "bartowski/Llama-3.2-3B-Instruct-GGUF"
    private const val REPO_MISTRAL_7B_V03 = "bartowski/Mistral-7B-Instruct-v0.3-GGUF"
    private const val REPO_INTERNLM25_7B = "bartowski/internlm2_5-7b-chat-gguf"
    private const val REPO_PHI4_MINI = "bartowski/microsoft_Phi-4-mini-instruct-GGUF"
    private const val REPO_QWEN3_06_LITERTLM = "litert-community/Qwen3-0.6B"
    private const val REPO_QWEN3_06_MNN = "MNN/Qwen3-0.6B-MNN"
    private const val REPO_DREAMSHAPER8_LCM = "haven-ai-companion/dreamshaper8-lcm-gguf"
    private const val REPO_REALESRGAN_ANIME_NCNN = "HNoise7676/RealESRGAN_x4plus_anime_6B_NCNN"
    private const val REPO_MOBILENETV4_TFLITE = "byoussef/MobileNetV4_Conv_Small_TFLite_224"
    private const val REPO_MOBILENETV4_INT8_TFLITE = "anan19990108/mobilenetv4-conv-small-int8-onnx-tflite-qnn"
    private const val REPO_DEEPLABV3_INT8_TFLITE = "anan19990108/deeplabv3-257-int8-onnx-tflite-qnn"
    private const val REPO_MOBILENETV2_INT8_TFLITE = "litert-community/MobileNet-v2"
    private const val REPO_MOBILENETV3_SMALL_INT8_TFLITE = "Arm/mobilenet-v3-small-int8-litert"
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
            files = listOf(RemoteFile("Qwen3-0.6B-Q4_K_M.gguf", 396_705_472L, "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a")),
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
            files = listOf(RemoteFile("Qwen3-1.7B-Q4_K_M.gguf", 1_107_409_472L, "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897")),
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
            files = listOf(RemoteFile("qwen2.5-1.5b-instruct-q4_k_m.gguf", 1_117_320_736L, "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e")),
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
            id = "qwen3-4b-instruct-2507-q4km",
            name = "Qwen3-4B-Instruct-2507",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "4B · Q4_K_M · 非思考",
            description = "非思考模式的 4B 中文对话模型，约 2.33 GB；真机实测 Hexagon HTP 约 20.7 tok/s、OpenCL 约 17.9 tok/s、CPU 约 6.9–10.9 tok/s，回答直接、无思考段，适合 8GB 及以上内存手机。",
            files = listOf(RemoteFile("Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2_497_281_120L, "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597")),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_QWEN3_4B_2507,
                DownloadSource.HF_MIRROR to REPO_QWEN3_4B_2507,
            ),
            entryFile = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            recommendedRam = "≥ 8 GB",
            tags = listOf("Qwen3", "4B", "非思考", "推荐大模型"),
            license = "Apache-2.0",
        ),
        CatalogModel(
            id = "qwen3-8b-q4km",
            name = "Qwen3-8B",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "8B · Q4_K_M",
            description = "更大一档的 Qwen3 对话模型，约 4.68 GB；真机实测 Hexagon HTP 约 11.4 tok/s、OpenCL 约 10.6 tok/s、CPU 约 3.8 tok/s，建议 16GB 内存手机（加载门槛约需 6.7GB 可用内存，低内存设备会提前拦截提示）。",
            files = listOf(RemoteFile("Qwen3-8B-Q4_K_M.gguf", 5_027_783_488L, "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785")),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_QWEN3_8B,
                DownloadSource.HF_MIRROR to REPO_QWEN3_8B,
            ),
            entryFile = "Qwen3-8B-Q4_K_M.gguf",
            recommendedRam = "≥ 12 GB",
            tags = listOf("Qwen3", "8B", "需 16GB 内存"),
            license = "Apache-2.0",
        ),
        CatalogModel(
            id = "minicpm5-15b-a2.5b-iq2s",
            name = "MiniCPM5-15B-A2.5B",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "15B-A2.5B · IQ2_S",
            description = "15B 总参 / 2.5B 激活的 MoE 对话模型（IQ2_S，约 4.93 GiB）；真机实测 Hexagon HTP 约 10 tok/s、CPU 约 8–10 tok/s，支持深度思考与非思考模式；建议 16GB 内存机型（加载门槛约需 7GB 可用内存，低内存设备会提前拦截提示）。",
            files = listOf(RemoteFile("MiniCPM5-15B-A2.5B-IQ2_S.gguf", 5_289_284_896L, "b6cba7ba0131a7aaab72d463a6ef2ca1c57ceb99f6ba805bd3f9b829147f6d5c")),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_MINICPM5_15B,
                DownloadSource.HF_MIRROR to REPO_MINICPM5_15B,
            ),
            entryFile = "MiniCPM5-15B-A2.5B-IQ2_S.gguf",
            recommendedRam = "≥ 16 GB",
            tags = listOf("MiniCPM5", "MoE", "15B-A2.5B", "需 16GB 内存"),
            license = "Apache-2.0",
        ),
        CatalogModel(
            id = "gemma3-1b-it-q4km",
            name = "Gemma 3 1B IT",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "1B · Q4_K_M",
            description = "Google Gemma 3 1B IT，约 806 MB，内嵌 Gemma 3 聊天模板。RMX5010 真机实测（n_ctx=4096、4 线程、默认采样 0.7/0.8/topK 40/repeat 1.1）：Hexagon HTP0 约 58–59 tok/s、OpenCL 约 45 tok/s、CPU 约 30–31 tok/s，三后端可稳定运行；HTP 下 P1/P2/P4 正确、鸡兔同笼 P3 未答对。",
            files = listOf(RemoteFile("google_gemma-3-1b-it-Q4_K_M.gguf", 806_058_496L, "12bf0fff8815d5f73a3c9b586bd8fee8e7b248c935de70dec367679873d0f29d")),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_GEMMA3_1B,
                DownloadSource.HF_MIRROR to REPO_GEMMA3_1B,
            ),
            entryFile = "google_gemma-3-1b-it-Q4_K_M.gguf",
            recommendedRam = "≥ 8 GB",
            tags = listOf("Gemma 3", "Google", "轻量"),
            license = "Gemma Terms of Use",
        ),
        CatalogModel(
            id = "glm-edge-1.5b-chat-q4km",
            name = "GLM-Edge-1.5B-Chat",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "1.5B · Q4_K_M",
            description = "智谱 GLM-Edge-1.5B-Chat，约 980 MB，内嵌 GLM-Edge 模板，训练上下文 2048（应用固定 n_ctx=4096）。RMX5010 真机实测（4 线程、默认采样）：Hexagon HTP0 约 50–52 tok/s、OpenCL 约 42 tok/s、CPU 约 25 tok/s，三后端可运行；HTP 下 P1/P2/P4 正确、P3 错误；许可证 GLM-Edge License，商用需登记并标注 Built with GLM-Edge。",
            files = listOf(RemoteFile("ggml-model-Q4_K_M.gguf", 980_470_144L, "c78e1b978b44cd4d88d4bdc81ada1ca26b0089c502704c4e527ff6dc11e08f75")),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_GLM_EDGE_15B_MS,
                DownloadSource.HF_MIRROR to REPO_GLM_EDGE_15B_HF,
            ),
            entryFile = "ggml-model-Q4_K_M.gguf",
            recommendedRam = "≥ 8 GB",
            tags = listOf("GLM-Edge", "智谱", "中文", "2K 训练上下文"),
            license = "GLM-Edge License（商用需登记并标注 Built with GLM-Edge）",
        ),
        CatalogModel(
            id = "smollm2-1.7b-instruct-q4km",
            name = "SmolLM2-1.7B-Instruct",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "1.7B · Q4_K_M",
            description = "HuggingFace SmolLM2-1.7B-Instruct，约 1.06 GB，内嵌 ChatML 模板，英文单语模型。RMX5010 真机实测（n_ctx=4096、4 线程、默认采样）：HTP0 约 44–46 tok/s、OpenCL 约 37 tok/s、CPU 约 15–22 tok/s，三后端可运行；默认中文系统提示下中文输出乱码、简单算术也不稳定，更适合英文场景。",
            files = listOf(RemoteFile("SmolLM2-1.7B-Instruct-Q4_K_M.gguf", 1_055_609_824L, "77665ea4815999596525c636fbeb56ba8b080b46ae85efef4f0d986a139834d7")),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_SMOLLM2_17B,
                DownloadSource.HF_MIRROR to REPO_SMOLLM2_17B,
            ),
            entryFile = "SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
            recommendedRam = "≥ 8 GB",
            tags = listOf("SmolLM2", "HuggingFace", "英文单语"),
            license = "Apache-2.0",
        ),
        CatalogModel(
            id = "deepseek-r1-distill-qwen-1.5b-q4km",
            name = "DeepSeek-R1-Distill-Qwen-1.5B",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "1.5B · Q4_K_M · 思考型",
            description = "DeepSeek-R1-Distill-Qwen-1.5B，约 1.12 GB，qwen2 架构并内嵌 DeepSeek 思考模板。RMX5010 真机实测（n_ctx=4096、4 线程、默认采样）：HTP0 约 47 tok/s、CPU 约 18–19 tok/s、OpenCL 约 31–34 tok/s，三后端可运行；思考输出约 80–300 tokens，P3 在 HTP 触及 1024 token 上限，OpenCL 出现反复自我否定与答错，建议优先 HTP0/CPU。",
            files = listOf(RemoteFile("DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf", 1_117_320_800L, "1741e5b2d062b07acf048bf0d2c514dadf2a48f94e2b4aa0cfe069af3838ee2f")),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_DEEPSEEK_R1_QWEN_15B,
                DownloadSource.HF_MIRROR to REPO_DEEPSEEK_R1_QWEN_15B,
            ),
            entryFile = "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
            recommendedRam = "≥ 8 GB",
            tags = listOf("DeepSeek", "R1 蒸馏", "思考型"),
            license = "MIT",
        ),
        CatalogModel(
            id = "llama-3.2-3b-instruct-q4km",
            name = "Llama 3.2 3B Instruct",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "3B · Q4_K_M",
            description = "Meta Llama 3.2 3B Instruct，约 2.02 GB，内嵌 Llama 3 模板。RMX5010 真机实测（n_ctx=4096、4 线程、默认采样）：HTP0 约 24–25 tok/s、OpenCL 约 20–21 tok/s、CPU 约 13 tok/s，三后端可运行、中文表达好；限定只答数字的 P1/P2 在三后端均答错（394 / 9.11），HTP 下应用题 P3、开放题 P5 与巴黎 P4 正确，质量受提示方式影响。",
            files = listOf(RemoteFile("Llama-3.2-3B-Instruct-Q4_K_M.gguf", 2_019_377_696L, "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff")),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_LLAMA32_3B,
                DownloadSource.HF_MIRROR to REPO_LLAMA32_3B,
            ),
            entryFile = "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            recommendedRam = "≥ 8 GB",
            tags = listOf("Llama", "Meta", "3B", "中文友好"),
            license = "Llama 3.2 Community License",
        ),
        CatalogModel(
            id = "mistral-7b-instruct-v0.3-q4km",
            name = "Mistral-7B-Instruct-v0.3",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "7B · Q4_K_M",
            description = "Mistral-7B-Instruct-v0.3，约 4.37 GB，内嵌 Mistral 模板。RMX5010 真机实测（n_ctx=4096、4 线程、默认采样）：HTP0 约 12 tok/s（加载约 4.7 s）、OpenCL 约 11.2–11.4 tok/s（加载约 13.1 s）、CPU 约 4.1 tok/s（预填充约 22–23 s，PSS 约 4.82 GB），三后端可运行；CPU/OpenCL 的 P1/P2 答对，HTP 的 P1 与 P3/P5 答错、P4 正确。",
            files = listOf(RemoteFile("Mistral-7B-Instruct-v0.3-Q4_K_M.gguf", 4_372_812_000L, "1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6")),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_MISTRAL_7B_V03,
                DownloadSource.HF_MIRROR to REPO_MISTRAL_7B_V03,
            ),
            entryFile = "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
            recommendedRam = "≥ 12 GB",
            tags = listOf("Mistral", "7B", "需 12GB 内存"),
            license = "Apache-2.0",
        ),
        CatalogModel(
            id = "internlm2.5-7b-chat-q4km",
            name = "InternLM2.5-7B-Chat",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "7B · Q4_K_M",
            description = "上海 AI Lab InternLM2.5-7B-Chat，约 4.71 GB，internlm2 架构并内嵌 ChatML 模板。RMX5010 真机实测（n_ctx=4096、4 线程、默认采样）：HTP0 约 11.7 tok/s（加载约 5.4 s）、OpenCL 约 10.9 tok/s（加载约 13.7 s）、CPU 约 4.0 tok/s（预填充约 20 s，PSS 约 5.0 GB），三后端可运行；OpenCL 的 P3/P4 正确，P2 在三后端均误答 9.11；该 GGUF 特殊 token 被改写，输出可能夹带 <|im_end|> 或 [UNUSED_TOKEN_*]。",
            files = listOf(RemoteFile("internlm2_5-7b-chat-Q4_K_M.gguf", 4_712_768_640L, "97b4f99b2e342831e0f9220f64f2f056f8836cc4b17c018fcabcdd292d2a6076")),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_INTERNLM25_7B,
                DownloadSource.HF_MIRROR to REPO_INTERNLM25_7B,
            ),
            entryFile = "internlm2_5-7b-chat-Q4_K_M.gguf",
            recommendedRam = "≥ 12 GB",
            tags = listOf("InternLM", "上海 AI Lab", "7B", "ChatML 模板"),
            license = "InternLM 自定义许可（代码 Apache-2.0，权重商用需申请）",
        ),
        CatalogModel(
            id = "phi-4-mini-instruct-q4km",
            name = "Phi-4-mini-instruct",
            task = ModelTask.CHAT,
            format = ModelFormat.GGUF,
            paramsLabel = "3.8B · Q4_K_M",
            description = "Microsoft Phi-4-mini-instruct，约 2.49 GB，GGUF 无内嵌 chat_template，由应用按官方模板手工渲染。RMX5010 真机实测（n_ctx=4096、4 线程、默认采样）：HTP0 约 18.9–20.5 tok/s、OpenCL 约 15.6–16.4 tok/s、CPU 约 6.9–7.9 tok/s，三后端可运行；P1/P4 正确，P2/P3 数学推理不稳定。",
            files = listOf(RemoteFile("microsoft_Phi-4-mini-instruct-Q4_K_M.gguf", 2_491_874_688L, "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2")),
            sources = mapOf(
                DownloadSource.MODELSCOPE to REPO_PHI4_MINI,
                DownloadSource.HF_MIRROR to REPO_PHI4_MINI,
            ),
            entryFile = "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
            recommendedRam = "≥ 8 GB",
            tags = listOf("Phi-4", "Microsoft", "3.8B", "官方模板手工渲染"),
            license = "MIT",
        ),
        CatalogModel(
            id = "qwen3-0.6b-litertlm",
            name = "Qwen3-0.6B · LiteRT-LM",
            task = ModelTask.CHAT,
            format = ModelFormat.LITERT_LM,
            paramsLabel = "0.6B · 动态 int4",
            description = "Google LiteRT-LM 官方容器版本，约 328 MB，由 litertlm-android SDK 直接加载，用于验证第 3 种可运行格式。",
            files = listOf(RemoteFile("Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm", 343_490_560L, "bf1aba9ce8d963124407353c6aa4cbf72eba78db21ae133de983eac672ce83e0")),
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
                RemoteFile("config.json", 457L, "10d7ed81ce99ca30ffe2058c7c7c97db144d266c418ff0cea4a38d7d90a67c71"),
                RemoteFile("llm_config.json", 4_865L, "546d4256db2b055e19079d18d48f7ca03a33bc760f8cf47e23d025df98300df0"),
                RemoteFile("llm.mnn", 1_285_272L, "81bf8a623eeda0128be91bfaf1663bf8fbadbe0d3222a1990d12a7929880f019"),
                RemoteFile("llm.mnn.weight", 413_503_970L, "47395a161f60e9aede2d86966a4067b388bdecd2759443ec2c8402b38e3442cd"),
                RemoteFile("tokenizer.mtok", 4_111_426L, "259f6da772b8c3535a778455f3820f529d8ed8cc8c854d14b799917ed8d319d0"),
            ),
            sources = mapOf(DownloadSource.MODELSCOPE to REPO_QWEN3_06_MNN),
            entryFile = "config.json",
            recommendedRam = "≥ 4 GB",
            tags = listOf("MNN", "Qwen3", "HQQ 4-bit"),
            license = "Apache-2.0",
        ),
        CatalogModel(
            id = "dreamshaper8-lcm-q4_0",
            name = "DreamShaper 8 LCM",
            task = ModelTask.T2I,
            format = ModelFormat.GGUF,
            paramsLabel = "SD1.5 · LCM · Q4_0",
            description = "SD1.5 蒸馏模型 DreamShaper 8 LCM 的 GGUF 量化版（Q4_0，约 1.55 GB），由 APK 内置的 stable-diffusion.cpp（CPU JNI）直接加载：LCM 只需 4 步、CFG 1.5 即可出图，默认 512×512，也可选 512×768 / 768×512 / 768×768；下载后完全离线运行，不需要安装 Local Dream 等任何外部 App。",
            files = listOf(
                RemoteFile(
                    "DreamShaper8_LCM_q4_0.gguf",
                    1_625_373_856L,
                    "a59b01541f145b1f799390922d99eb1182274e05f9e3037b7f627c5577b78866",
                ),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_DREAMSHAPER8_LCM),
            entryFile = "DreamShaper8_LCM_q4_0.gguf",
            recommendedRam = "≥ 6 GB（峰值约 2 GB）",
            tags = listOf("文生图", "SD1.5", "LCM 4 步", "CPU"),
            license = "CreativeML OpenRAIL-M",
        ),
        CatalogModel(
            id = "realesrgan-x4plus-anime-ncnn",
            name = "Real-ESRGAN x4plus anime · ncnn",
            task = ModelTask.UPSCALE,
            format = ModelFormat.NCNN,
            paramsLabel = "Real-ESRGAN 6B · ×4",
            description = "轻量动漫 / 插画超分模型（6 个 RRDB 块，×4 放大，约 17.9 MB），由 ncnn Vulkan/CPU JNI 分块推理；低清截图、线稿、二次元图片放大效果最佳。",
            files = listOf(
                RemoteFile("RealESRGAN_x4plus_anime_6B.param", 43_719L, "d8a1420b67aeb1287a72b4bc1cac9dc9d89ad825afd2685f20c3676b9b658c7e"),
                RemoteFile("RealESRGAN_x4plus_anime_6B.bin", 17_871_500L, "6dbcb8f9571a5eeac8ee832b1ebf4cd228e51d10a1ece7bef3b0fcaad38edfa5"),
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
                RemoteFile("mobilenetv4_conv_small.e2400_r224_in1k_float32.tflite", 15_079_718L, "7d26fc5674350f75559cebefceb500960352537304fe9f829b5c832bf9d507be"),
                RemoteFile("imagenet_classes.txt", 10_472L, "1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5"),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_MOBILENETV4_TFLITE),
            entryFile = "mobilenetv4_conv_small.e2400_r224_in1k_float32.tflite",
            recommendedRam = "≥ 4 GB",
            tags = listOf("LiteRT", "MobileNetV4", "ImageNet-1k"),
            license = "Apache-2.0（MobileNetV4 / timm）",
        ),
        CatalogModel(
            id = "mobilenetv4-int8-tflite",
            name = "MobileNetV4 Conv Small · int8 · LiteRT",
            task = ModelTask.CLASSIFY,
            format = ModelFormat.TFLITE,
            paramsLabel = "MobileNetV4 · int8 · 1000 类",
            description = "ImageNet-1k 图像分类模型（timm MobileNetV4 Conv Small，静态 int8 量化 W8A8，约 4.0 MB），输入 1×224×224×3 int8 NHWC（图内完成 RGB 归一化），输出 int8 概率（图内已含 softmax）；由 LiteRT 2.5.0 解释器加载（默认 CPU/XNNPACK，页面可切 GPU/OpenCL），选择任意图片识别 Top-5 类别，用于验证 LiteRT 量化模型链路。",
            files = listOf(
                RemoteFile("tflite/model.tflite", 4_152_048L, "3ec2f2c8969dab274d9cf4c85bb381d03d2b9ff3181b68764d8d6f4b710f15b9"),
                RemoteFile("imagenet_classes.txt", 10_472L, "1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5", overrideRepo = REPO_MOBILENETV4_TFLITE),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_MOBILENETV4_INT8_TFLITE),
            entryFile = "tflite/model.tflite",
            recommendedRam = "≥ 4 GB",
            tags = listOf("LiteRT", "MobileNetV4", "int8 量化", "ImageNet-1k"),
            license = "Apache-2.0（MobileNetV4 / timm；anan19990108 转换）",
        ),
        CatalogModel(
            id = "mobilenetv2-int8-tflite",
            name = "MobileNetV2 · int8 · LiteRT",
            task = ModelTask.CLASSIFY,
            format = ModelFormat.TFLITE,
            paramsLabel = "MobileNetV2 · int8 · 1000 类",
            description = "ImageNet-1k 图像分类模型（PyTorch torchvision MobileNetV2，静态 int8 W8A8 per-channel 权重量化，约 3.8 MB），输入 1×3×224×224 int8 NCHW（ImageNet mean/std 归一化），输出 int8 logits [1,1000]；由 LiteRT 2.5.0 解释器加载（默认 CPU/XNNPACK，模型卡标注不支持 GPU，页面切 GPU 或运行失败会自动回退 CPU），选择任意图片识别 Top-5 类别，用于验证 LiteRT NCHW 量化分类链路。",
            files = listOf(
                RemoteFile("mobilenet_v2_int8_channelwise.tflite", 4_005_520L, "8ec776c5b4cd99a024f7dd3f2c9eced750d80f5ebeca6de7bc8021ecf922c9c3"),
                RemoteFile("imagenet_classes.txt", 10_472L, "1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5", overrideRepo = REPO_MOBILENETV4_TFLITE),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_MOBILENETV2_INT8_TFLITE),
            entryFile = "mobilenet_v2_int8_channelwise.tflite",
            recommendedRam = "≥ 4 GB",
            tags = listOf("LiteRT", "MobileNetV2", "int8 量化", "NCHW", "ImageNet-1k"),
            license = "未声明（上游模型卡注明原模型许可证缺失；原权重来自 torchvision MobileNetV2，BSD-3-Clause）",
        ),
        CatalogModel(
            id = "mobilenetv3-small-int8-tflite",
            name = "MobileNetV3-Small · int8 · LiteRT",
            task = ModelTask.CLASSIFY,
            format = ModelFormat.TFLITE,
            paramsLabel = "MobileNetV3-Small · int8 · 1000 类",
            description = "ImageNet-1k 图像分类模型（torchvision MobileNetV3-Small，Arm 静态 int8 per-channel 权重量化，约 2.8 MB；模型卡 ImageNet Top-1 65.28% / Top-5 86.01%），输入 1×3×224×224 float32 NCHW（ImageNet mean/std 归一化），输出 int8 logits [1,1000]（scale 0.165593、zp -14）；由 LiteRT 2.5.0 解释器加载（默认 CPU/XNNPACK，页面可切 GPU/OpenCL，失败回退 CPU），选择任意图片识别 Top-5 类别，用于验证 LiteRT NCHW float32 输入 + int8 输出链路。",
            files = listOf(
                RemoteFile("mobilenet_v3_small_android_litert_optimized.tflite", 2_952_376L, "6a6b1d103220c1c2b45e297c58659b8dad5664850c0234791311ea8de6bfbb6e"),
                RemoteFile("imagenet_classes.txt", 10_472L, "1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5", overrideRepo = REPO_MOBILENETV4_TFLITE),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_MOBILENETV3_SMALL_INT8_TFLITE),
            entryFile = "mobilenet_v3_small_android_litert_optimized.tflite",
            recommendedRam = "≥ 4 GB",
            tags = listOf("LiteRT", "MobileNetV3", "int8 量化", "NCHW", "ImageNet-1k"),
            license = "BSD-3-Clause（Arm 模型卡声明；原模型 torchvision MobileNetV3-Small）",
        ),
        CatalogModel(
            id = "efficientnetv2s-executorch",
            name = "EfficientNetV2-S · ExecuTorch",
            task = ModelTask.CLASSIFY,
            format = ModelFormat.EXECUTORCH,
            paramsLabel = "EfficientNetV2-S · 1000 类",
            description = "ImageNet-1k 图像分类模型（torchvision EfficientNetV2-S，XNNPACK 后端 int8 量化，约 32 MB），由 ExecuTorch 1.5.1 运行时在 CPU 上加载（XNNPACK 后端；在 Qualcomm 设备上导入 QNN 导出的 .pte 可自动改用 Hexagon NPU，非 Qualcomm 设备请使用 XNNPACK 版 .pte）；输入 1×3×384×384，选择任意图片识别 Top-5 类别，用于验证第 7 种可运行格式。",
            files = listOf(
                RemoteFile("xnnpack/efficientnet_v2_s_xnnpack_int8.pte", 33_572_128L, "27d760cbf439e9ce97329009ec24ed9dd73adc5e8cc918862676bed1a34e05b8"),
                RemoteFile("imagenet_classes.txt", 10_472L, "1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5", overrideRepo = REPO_MOBILENETV4_TFLITE),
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
                RemoteFile("mobilenet_v2_Opset17.onnx", 13_992_248L, "1acdc7323ff91c6e47866b8507af26514b1c2d94f765afc0d210277ea084eb47"),
                RemoteFile("imagenet_classes.txt", 10_472L, "1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5", overrideRepo = REPO_MOBILENETV4_TFLITE),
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
            files = listOf(RemoteFile("efficientdet_lite0_detection.tflite", 4_561_184L, "33a3b622c7cac0762f96089353cd61495f3e993968d133af7871bfc2d5396704")),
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
            files = listOf(RemoteFile("selfie_multiclass.tflite", 16_371_837L, "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0")),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_SELFIE_SEG),
            entryFile = "selfie_multiclass.tflite",
            recommendedRam = "≥ 4 GB",
            tags = listOf("LiteRT", "MediaPipe", "人像 6 类"),
            license = "Apache-2.0（MediaPipe Selfie Segmentation）",
        ),
        CatalogModel(
            id = "deeplabv3-257-int8-tflite",
            name = "DeepLabV3 · int8 · LiteRT",
            task = ModelTask.SEGMENT,
            format = ModelFormat.TFLITE,
            paramsLabel = "DeepLabV3 · PASCAL VOC 21 类 · int8",
            description = "TensorFlow DeepLabv3 PASCAL VOC 21 类语义分割模型（257×257，静态 int8 W8A8，约 1.0 MB），输入 1×257×257×3 int8 NHWC（像素 / 127.5 - 1），输出 [1,257,257,21] int8 logits：背景 / 飞机 / 自行车 / … / 狗 / 人 / … / 电视；由 LiteRT 2.5.0 解释器加载（默认 CPU/XNNPACK，页面可切 GPU/OpenCL），选图后在图上叠加 21 类彩色半透明掩码。",
            files = listOf(
                RemoteFile("tflite/model.tflite", 1_025_056L, "3824742bb0a5711d992dec09f188c51c7c42438c48a61bab71ac8980d3c2fdfb"),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_DEEPLABV3_INT8_TFLITE),
            entryFile = "tflite/model.tflite",
            recommendedRam = "≥ 4 GB",
            tags = listOf("LiteRT", "DeepLabV3", "int8 量化", "PASCAL VOC 21 类"),
            license = "Apache-2.0（DeepLabV3 / TensorFlow；anan19990108 转换）",
        ),
        CatalogModel(
            id = "sensevoice-small-int8",
            name = "SenseVoice-Small",
            task = ModelTask.ASR,
            format = ModelFormat.ONNX,
            paramsLabel = "int8 · 228 MB",
            description = "中英日韩粤五语种离线语音识别，带逆文本正则化（ITN），3~5 秒音频识别耗时 <1 秒。",
            files = listOf(
                RemoteFile("model.int8.onnx", 239_233_841L, "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"),
                RemoteFile("tokens.txt", 315_894L, "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc"),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_SENSEVOICE),
            entryFile = "model.int8.onnx",
            recommendedRam = "≥ 4 GB",
            tags = listOf("ASR", "多语种", "int8"),
            license = "Apache-2.0（FunASR MODEL_LICENSE，需署名并保留模型名）",
        ),
        CatalogModel(
            id = "vits-zh-ll",
            name = "VITS-zh-ll 中文 TTS",
            task = ModelTask.TTS,
            format = ModelFormat.ONNX,
            paramsLabel = "VITS · 116 MB",
            description = "中文多说话人语音合成（sherpa-onnx vits-zh-ll），带数字/日期文本正则规则，离线合成 WAV。",
            files = listOf(
                RemoteFile("model.onnx", 121_100_803L, "6c349bdd73dc928234dd7bc86929748bba32cd5264d32d915bf7b7aa0595965b"),
                RemoteFile("tokens.txt", 331L, "34b035b9aeb070df6188b022f29c00e0e142c7ade9f25611ced65db5e9cc8402"),
                RemoteFile("lexicon.txt", 376_868L, "b3a82f16b286c424953dea3686039e7ab465fa8e15d87ef8abd0ec69175beb21"),
                RemoteFile("phone.fst", 88_630L, "1ac2b6fa56b1442320c4de7db08353bab8963a2b57f365eebcdd3a2d3562f8d7"),
                RemoteFile("date.fst", 59_154L, "eb8aa079ae3cb81d8f4404992f39d61a0cb990947512b5b8d1e54d1f6980e718"),
                RemoteFile("number.fst", 64_482L, "743f402181fcfebf76cc2f0546b71fa26476e626fbe4e460fb7b4c3a7a8bd5bd"),
                RemoteFile("new_heteronym.fst", 21_974L, "ca14b2127e27baa571664e4bb791e143e7425f56a6bc29db08d74f97e6aa4e29"),
            ),
            sources = mapOf(DownloadSource.HF_MIRROR to REPO_VITS_ZH),
            entryFile = "model.onnx",
            recommendedRam = "≥ 4 GB",
            tags = listOf("TTS", "中文", "多说话人"),
            license = "未声明（上游未声明许可证，仅建议个人学习）",
        ),
    )

    fun byId(id: String): CatalogModel? = models.firstOrNull { it.id == id }
}