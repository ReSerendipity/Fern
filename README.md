# Fern · 端侧 AI 工具箱（Android / Kotlin + Jetpack Compose）

[![Android CI](https://github.com/ReSerendipity/Fern/actions/workflows/android.yml/badge.svg)](https://github.com/ReSerendipity/Fern/actions/workflows/android.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](CHANGELOG.md)
[![Android](https://img.shields.io/badge/Android-API%2028%2B%20%7C%20arm64--v8a-3DDC84.svg)](app/build.gradle.kts)
[![语言](https://img.shields.io/badge/语言-中文%20%7C%20English-lightgrey.svg)](#english-summary)

Fern 把端侧模型「下载 / 导入 → 识别 → 加载 → 运行」做完整：模型保存在手机本地，对话、语音、图像超分 / 分类 / 检测 / 分割与文生图全部离线推理，数据不离开设备。文生图由 APK 内置的 stable-diffusion.cpp（MIT，CPU）直接运行，不依赖外接 App 或本机服务。

- 技术栈：Kotlin · Jetpack Compose（Material 3）· 单 Activity + Navigation Compose，3 个底部 Tab（首页 / 模型库 / 设置），对话与各类视觉 / 语音任务为二级页面；图标均为 VectorDrawable
- 包名 `com.reserendipity.fern` · 版本 `0.1.0` · `minSdk 28` · `targetSdk 36` · 仅 `arm64-v8a`
- 推理引擎：llama.cpp（GGUF）、sherpa-onnx（ONNX 语音）、ONNX Runtime（ONNX 分类）、litertlm-android、MNN 3.6.2、ncnn、LiteRT / TFLite 2.5.0、ExecuTorch 1.5.1、stable-diffusion.cpp 0.4.7（内置 CPU 文生图）

![Fern 能力总览：7 种端侧格式 → 4 类离线任务](docs/assets/readme-fern-1-overview-20261229-r1.svg)

<details>
<summary>English summary</summary>

Fern is an offline on-device AI toolkit for Android (`arm64-v8a`, API 28+), built with Kotlin and Jetpack Compose. It covers the full model lifecycle — download or import, format detection, local registration, engine loading and on-device inference. All prompts, audio and images stay on the phone.

- **7 model formats**: GGUF, ONNX, LiteRT-LM, TFLite/LiteRT, ncnn, MNN and ExecuTorch, detected by `ModelProbe` with confidence, metadata and handling advice.
- **Tasks**: streaming chat (GGUF / LiteRT-LM / MNN), speech recognition and synthesis (SenseVoice / MeloTTS via sherpa-onnx), image super-resolution (ncnn Real-ESRGAN ×4), classification (LiteRT / ExecuTorch / ONNX), object detection and segmentation (LiteRT), and built-in CPU text-to-image (stable-diffusion.cpp 0.4.7, DreamShaper 8 LCM GGUF).
- **Model delivery**: 28 built-in catalog entries from hf-mirror and ModelScope with HTTP Range resume and SHA-256 verification; arbitrary local files can be imported via SAF.
- **Hardware acceleration**: optional OpenCL / Vulkan / Hexagon HTP / QNN NPU backends with automatic CPU fallback; model memory guard before loading.
- **Build**: JDK 21 + Android SDK 36 + NDK r27; `./gradlew :app:assembleDebug :app:testDebugUnitTest`. Native binaries use Git LFS (`git lfs pull`).

See [ARCHITECTURE.md](ARCHITECTURE.md) and [docs/data-flow.md](docs/data-flow.md) for the engine architecture and call chain.
</details>

![Fern 模型链路：下载/导入 → 识别 → 登记 → 引擎加载 → 运行](docs/assets/readme-fern-2-workflow-20261229-r1.svg)

![Fern 竖屏首页：7 种端侧格式与功能入口](docs/assets/readme-fern-3-home-20261229-r2.png)

![Fern 竖屏模型库：已安装模型与 28 个内置目录](docs/assets/readme-fern-4-library-20261229-r2.png)

![Fern 竖屏对话页：Qwen3-0.6B 本地加载完成](docs/assets/readme-fern-5-chat-20261229-r2.png)

> 展示图说明：前两张为依据真实源码绘制的 B 类架构 / 流程图（见 §8.1）；后三张为 A 类竖屏真实运行截图（MuMu 模拟器 · Android 15 / API 35 · 1080×1920，`adb exec-out screencap -p` 采集，模型 `Qwen3-0.6B Q4_K_M` 以 CPU 后端加载）。截图来源清单与真机核验数据见 [docs/device-verification-log.md](docs/device-verification-log.md)。

## 当前能力

| 模块 | 说明 |
| --- | --- |
| 7 种格式识别 | `ModelProbe` 对任意文件判定 GGUF / LiteRT-LM / TFLite(LiteRT) / ONNX / MNN / ncnn / ExecuTorch，并给出置信度、判定依据、元数据与处理建议 |
| 内置模型下载 | 28 个内置模型，地址来自 **ModelScope** 与 **hf-mirror**；OkHttp 异步回调 + `.part` 临时文件 + HTTP Range 断点续传，可暂停/继续/重试（暂停会立即取消底层请求，不用等 60s 读超时），实时显示文件序号、字节数与速度；每个目录文件都带真实 **SHA-256**：已有文件大小与哈希都匹配才跳过，206 续传校验 `Content-Range` 起点，大小或 SHA-256 不符会删除残片并在重试循环内整文件重下（最多 3 次）；配套文件（如共享 ImageNet 标签）支持 `RemoteFile.overrideRepo` 从另一个 hf-mirror 仓库取，仍只走 hf-mirror / ModelScope |
| 本地导入 | 系统文件选择器（SAF）任意文件 → 拷贝到 `models/imports/<import-group>/` 独立子目录（普通文件 `import-<safeName>`；`.onnx` + 同名 `.onnx.data` 同组；ncnn `.param`/`.bin` 同组）→ 探测格式 → 登记到已安装索引；旧版平铺在 `imports/` 根目录的记录在启动/刷新时自动迁入独立子目录，各导入模型的自定义标签与配套文件互不串扰；ncnn 导入同名 `.param` + `.bin` 会自动配对为一个图像超分模型（单个 ncnn 文件只保存并提示缺配对文件） |
| 对话 | GGUF 模型加载进 llama.cpp（CPU 静态库或 Snapdragon 运行时，支持自动 / CPU / OpenCL GPU / Hexagon NPU 后端选择），LiteRT-LM 模型加载进 litertlm-android（可切 GPU OpenCL），MNN 目录模型加载进 MNN 3.6.2 libllm（三者都可在对话页标题处切换，同一模型不重复加载；LiteRT-LM 开关切换时自动重载并在加载失败时回退 CPU）；流式输出（UTF-8 安全切块）、停止生成、清空、卸载、统计 tok/s。GGUF 路径对支持思考的 Qwen3 / MiniCPM5 显示「关闭思考（更快）」开关（默认开启，持久化到 `fern_chat_prefs/gguf_disable_thinking`，生成中禁用，下次发送生效无需重载）：Qwen3 开启时在系统提示词追加 `/no_think`；MiniCPM5 由 `LlamaPrompt.isMiniCpm5Model` 按架构/名称/路径识别，并按官方 chat_template 手工拼装 prompt——`enable_thinking=false` 时在 assistant 生成提示后插入空 `<think>\n\n</think>\n\n`，开启思考时以 `<think>\n` 结尾；同时把 `<think>…</think>` 思考段从正文剥离（兼容只有 `</think>` 的情况，思考中显示“思考中…”与尾部预览）；LiteRT-LM 路径关闭 thinking、系统提示词与多轮历史由 SDK 的 `Conversation` 维护；MNN 路径每轮把 system + 最近 ≤12 条历史交给模型自带 Jinja chat template 渲染（模板上下文 `enable_thinking=false` 关闭思考段），固定 `reuse_kv=false` 做无状态全量预填充。对话页标题副标题显示实际后端（`Hexagon NPU` / `OpenCL GPU` / `GPU` / `CPU` 等） |
| 图像超分 | Real-ESRGAN x4plus anime 6B（ncnn，×4）：Photo Picker 选图（最长边 > 1024 px 自动等比缩小）→ ncnn JNI 分块推理（256 px tile + 16 px 重叠防接缝）→ 预览 ×4 结果、显示耗时/块数/后端 → 保存到相册 `Pictures/Fern/fern_upscale_<ts>.png`；支持 GPU（Vulkan）/ CPU 开关、处理中「停止」（当前块结束后中止）、进度显示；离开页面自动卸载模型 |
| 图像分类 | 三引擎：LiteRT（MobileNetV4 Conv Small · LiteRT：.tflite，224×224 NHWC，float32 约 14.4 MB 或 int8 量化约 4.0 MB；MobileNetV3-Small · LiteRT：int8 量化约 2.8 MB，1×3×224×224 float32 NCHW 输入 + int8 logits 输出；页面可切 GPU OpenCL，失败回退 CPU/XNNPACK，GPU 运行期失败同样关闭 GPU 会话并回退 CPU）、EfficientNetV2-S · ExecuTorch（.pte，384×384 NCHW；内置 int8 XNNPACK 走 CPU，QNN 导出的 .pte 自动走 Hexagon NPU）、MobileNetV2 · ONNX（.onnx，224×224 NCHW/NHWC 自适应，ONNX Runtime 1.29.0，float32 / float16 / int8·uint8 量化 I/O，CPU / QNN NPU 后端（默认 CPU，QNN 走 HTP、失败回退 CPU），支持同名 `.onnx.data` 外置权重）。Photo Picker 选图（最长边 > 1024 px 自动等比缩小）→ 按模型格式分发到 `TfliteEngine`（支持 float32 / int8 / uint8 的 NHWC `[1,H,W,3]` 或 NCHW `[1,3,H,W]` 输入与 1~3 维 float32 / int8 / uint8 输出，布局判定与打包由纯 Kotlin 的 `TfliteInputContract` 负责：保持输入宽高比中心裁剪 → 面积重采样 antialias 到 H×W；量化输入由 `LiteRtQuantContract` 按 scale / zeroPoint 推断实数域（[0,1] 像素/255、[-1,1] 像素/127.5-1、其他 ImageNet mean/std）并量化为 int8/uint8 缓冲；默认 LiteRT 2.5.0 CPU/XNNPACK 或 `CompiledModel` GPU OpenCL，GPU 运行期失败自动回退 CPU）、`ExecuTorchEngine`（短边双线性缩放到 384 → 中心裁剪 384×384，XNNPACK CPU 或 QNN NPU）或 `OnnxClassifyEngine`（从会话元数据读取输入/输出形状与 dtype：NCHW `[1,3,H,W]` 或 NHWC `[1,H,W,3]`，动态维度回退 224×224，拉伸缩放后写入直接缓冲：float32 `FloatBuffer`、float16 `ShortBuffer`、int8/uint8 按 scale/zero_point 量化后写 `ByteBuffer`，ImageNet 归一化）→ 推理 → 输出按 dtype 读回（int8/uint8 先反量化；TFLite 若输出已是概率分布则直接归一化排序，否则对 logits 做 softmax）后显示 Top-5 标签、概率条、Runtime 标签及预处理/推理耗时。标签读取模型同目录（嵌套目录模型如 `tflite/model.tflite` 还会查上一级模型目录，上一级目录名为 `imports` 时跳过防串扰）`imagenet_classes.txt` / `labels.txt` / `classes.txt`，缺失时显示「类别 #n」；可在多个已安装的 `.tflite` / `.pte` / `.onnx` 分类模型间用胶囊切换，从模型卡片「分类」或「开始分类」进入时自动选中对应模型；离开页面自动卸载模型 |
| 目标检测 | EfficientDet-Lite0 · LiteRT（int8，320×320，COCO 90 类）：Photo Picker 选图（最长边 > 1024 px 自动等比缩小）→ `TfliteDetectionEngine` 拉伸缩放到 320×320、按模型量化参数（scale 0.0078125 / zeroPoint 127）写入 UINT8 输入 → 默认 CPU/XNNPACK `runForMultipleInputsOutputs`，页面可开启「GPU 加速（OpenCL）」走 `CompiledModel`（266/267 节点加速，1 节点回退 CPU，加载失败自动回退 CPU）→ 一次拿 4 个输出 → `DetectionPostprocess.pickDetailed` 过滤（NaN 不胜出）、坐标裁剪到 0..1、按分数降序，并做**应用层类别无关贪心 NMS（IoU 0.45）合并重复框** → 预览图叠加彩色检测框与标签（Canvas 绘制，配色与导出共用 `DetectionAnnotator.BOX_COLORS`），滑杆实时调阈值（只过滤显示、不重推理）；结果卡列出每个目标的类别、框大小占比与分数，显示预处理/推理耗时、输入尺寸与 dtype、候选框数量与 `NMS IoU 0.45（合并 N 个重复框）`；**「保存标注图到相册」**把当前阈值下可见的框与标签烧录进预览图副本（`DetectionAnnotator.render`，线宽/字号按短边等比缩放，超出上边界时标签改画在框内），经与超分页共用的 `GallerySaver` 写入 `Pictures/Fern/fern_detect_<ts>.png`；**自定义标签**：模型卡显示当前标签来源，提供「导入 labels.txt」（系统文件选择器，≤ 256 KB，UTF-8 可带 BOM，去空行并兼容 91 行 COCO 的 `???` 占位首行，有效 1..1000 行）与「恢复默认标签」：导入后把标签规范化为每行一类的 `labels.txt` 写入模型所在目录并强制重载模型，加载时优先于 `coco_labels.txt` / `classes.txt` 与内置 COCO 90 类映射（下标 = labelmap id − 1），不足的类别回退为「类别 #n」，非法文件（空 / 过多行 / 过大）给出内联报错且不改动现有标签；离开页面自动卸载模型 |
| 图像分割 | LiteRT（TFLite）语义分割：MediaPipe Selfie Multiclass（float32，256×256，6 类人像区域）与 DeepLabV3（int8 量化，257×257，PASCAL VOC 21 类）。Photo Picker 选图（最长边 > 1024 px 自动等比缩小）→ `TfliteSegmentationEngine` 拉伸缩放到模型输入 W×H：float32 输入像素 / 255 到 [0,1]（MediaPipe ImageToTensor 约定；该模型若直接传 raw 0..255 会输出 NaN）；int8/uint8 输入由 `LiteRtQuantContract` 按 scale / zeroPoint 推断实数域（Selfie 不涉及，DeepLabV3 为像素 / 127.5 - 1）并量化。默认 CPU/XNNPACK `runForMultipleInputsOutputs`，页面可开启「GPU 加速（OpenCL）」走 `CompiledModel`（Selfie 175/175 节点全加速，DeepLabV3 OpenCL 全加速；加载失败自动回退 CPU）→ 取 `[1,H,W,C]` 逐像素输出（float32 logits，或 int8/uint8 输出先反量化/按码值 argmax）→ `SegmentationPostprocess.argmaxMask` 逐像素 argmax（Selfie：0 背景 / 1 头发 / 2 身体皮肤 / 3 面部皮肤 / 4 衣服 / 5 其他配饰；DeepLabV3：PASCAL VOC 21 类中文标签：背景 / 飞机 / 自行车 / 鸟 / 船 / 瓶子 / 公交车 / 汽车 / 猫 / 椅子 / 牛 / 餐桌 / 狗 / 马 / 摩托车 / 人 / 盆栽 / 绵羊 / 沙发 / 火车 / 电视）与 `shares` 统计各占比 → `overlayPixels` 把掩码最近邻放大到预览图尺寸并着色成半透明 ARGB 叠加层（Selfie 背景类不着色，其余 5 类固定色；DeepLabV3 与通用模型 `paletteColor` 保留前 6 色、≥6 类按黄金角 HSV 生成互异颜色，背景类不着色，alpha 0.55）→ 预览图叠加掩码，结果卡显示主类 Pill、按占比降序的色块图例与百分比（Selfie 额外显示人物主体占比与几乎全背景提示），并显示预处理 / 推理耗时、输入 dtype / 掩码尺寸与 Runtime；结果卡提供「保存掩码叠加图」（预览图与半透明彩色掩码合成的不透明 PNG）与「保存透明背景抠图 PNG」（非背景类保留原图像素、背景类透明 RGBA PNG）两个导出按钮，均经与超分 / 检测页共用的 `GallerySaver` 写入 `Pictures/Fern/fern_segment_overlay_<ts>.png` / `fern_segment_cutout_<ts>.png`，保存期间两个按钮禁用并切换为「正在保存掩码叠加图… / 正在保存透明背景抠图…」，完成后结果卡显示「已保存掩码叠加图 / 透明背景抠图到相册：<路径>（W×H）」且保留当前掩码叠加与图例，抠图在前景占比为 0 时显示「画面几乎全是背景，没有可抠出的前景区域，透明背景抠图不可用」并禁用按钮；可在多个已安装的 `.tflite`（`SEGMENT` 或 `CLASSIFY`）模型间用胶囊切换，结构或量化参数不符时给出明确加载错误；离开页面自动卸载模型 |
| 语音识别（ASR） | SenseVoice-Small int8：`AudioRecord` 16 kHz 单声道录音（最长 60 秒）→ 离线转写 → 语种/情绪/事件/耗时 |
| 语音合成（TTS） | MeloTTS 中英 TTS（MIT）：中英双语文本（单女声）→ 语速可调 → 生成 WAV → 应用内播放 |
| 文生图（内置 CPU 引擎） | 完全内置、无外接依赖：APK 静态链接 stable-diffusion.cpp 0.4.7（MIT，CPU 基线 armv8-a）+ `libfern_sd_jni.so`，模型在 Fern 模型库内下载（内置 DreamShaper 8 LCM Q4_0，约 1.55 GB，hf-mirror，SHA-256 校验）。AI 绘画页：提示词 / 负面提示词、尺寸预设（512×512 原生推荐 / 512×768 / 768×512 / 768×768）、步数 2–12（默认 4）、CFG 1.0–4.0（默认 1.5，步长 0.5）、固定或随机种子（0–2147483647）、`开始生成`；采样固定 `euler_a` + `discrete`，进度条与阶段文案（采样 → 正在解码图像 VAE），结果预览 + `输出：W×H PNG（不透明）` + 参数/耗时/线程记录 + `保存到相册`（`Pictures/Fern/fern_t2i_<ts>.png`）。进入页面时按内存守卫（`ModelMemoryGuard`）自动加载已选模型，离开页面卸载引擎；生成在 CPU 上串行执行且无法中途停止（无「停止」按钮，生成中禁用再次生成）；无模型时页面与首页入口直接引导去模型库下载。详见「内置 CPU 文生图（P3）」一节 |
| 设备信息（设置页） | SoC、Android、ABI、CPU 核心/最高频、dotprod/i8mm/bf16 指令集、内存、存储、推荐线程数与模型预算；推理引擎卡片列出 llama.cpp（CPU 静态库 + Snapdragon OpenCL/Hexagon 运行时）/ sherpa-onnx / LiteRT-LM / LiteRT（TFLite + litert-gpu） / ExecuTorch（QNN + XNNPACK） / ONNX Runtime（qnn-runtime 2.43.0） / MNN / ncnn（`ncnn 1.0.20261020`） / stable-diffusion.cpp 0.4.7（内置 CPU 文生图）版本与后端能力 |

### 7 种端侧格式

| 格式 | 识别依据 | 本版状态 |
| --- | --- | --- |
| GGUF | 文件头 magic `GGUF` + v2/v3 KV 元数据解析（架构、量化档、上下文长度等） | ✅ 可对话（llama.cpp；对话页 GGUF 后端可选 自动 / CPU / OpenCL GPU / Hexagon NPU，AUTO 优先 HTP0）/ 可文生图（stable-diffusion.cpp 0.4.7 CPU，DreamShaper 8 LCM Q4_0） |
| ONNX | 无公开 magic：protobuf wire 结构解析（`ir_version`、`graph`、`opset_import`、节点/initializer 计数），失败时退回扩展名并警告；`*.onnx.data` 按文件名识别为外置权重文件（B 级），并与同名 `.onnx` 互相关联 | ✅ 可图像分类（ONNX Runtime 1.29.0，float32 / float16 / int8·uint8，CPU / QNN NPU，`.onnx.data` 外置权重）/ 语音（sherpa-onnx） |
| LiteRT-LM | ZIP 容器且条目/内容含 `litertlm_manifest`（或 `.litertlm` 扩展名） | ✅ 可对话（litertlm-android 0.19.1，对话页可切 GPU OpenCL，失败回退 CPU） |
| TFLite / LiteRT | 偏移 4 字节处 FlatBuffer 标识 `TFL3` | ✅ 可图像分类 / 目标检测 / 图像分割（LiteRT 2.5.0 + litert-gpu，分类与分割支持 float32 / int8 / uint8 量化 I/O 与 NHWC / NCHW 输入，三页默认 CPU/XNNPACK，可切 GPU OpenCL） |
| ncnn | `.param` 首行文本魔数 `7767517`；`.bin` 先找同名 `.param` 校验（找不到时按 `.bin` 扩展名给出 C 级候选，由导入逻辑在同目录配对） | ✅ 可图像超分（ncnn 1.0.20261020，Vulkan/CPU JNI） |
| MNN | `.mnn` 扩展名（无公开 magic，置信度标注 C 级）；对话模型为目录形式（config.json + llm.mnn + llm.mnn.weight + tokenizer.mtok） | ✅ 可对话（MNN 3.6.2 libllm，目录模型；保持 CPU） |
| ExecuTorch | 偏移 4 字节处 FlatBuffer 文件标识 `ET12`（B 级）；无该标识时退回 `.pte` 扩展名（C 级并警告） | ✅ 可图像分类（executorch-android-qnn 1.5.1，XNNPACK int8 走 CPU，QNN 导出的 `.pte` 自动走 Hexagon NPU，EfficientNetV2-S） |

### 内置模型目录（`core/model/ModelCatalog.kt`）

| 模型 | 任务 | 格式 | 大小 | 默认源 / 可用源 | 仓库 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B Q4_K_M | 对话 | GGUF | 378.3 MB | ModelScope、HF 镜像 | `unsloth/Qwen3-0.6B-GGUF` |
| Qwen3-1.7B Q4_K_M | 对话 | GGUF | 1.03 GB | ModelScope、HF 镜像 | `unsloth/Qwen3-1.7B-GGUF` |
| Qwen2.5-1.5B-Instruct Q4_K_M | 对话 | GGUF | 1.04 GB | ModelScope、HF 镜像 | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` |
| Qwen3-4B-Instruct-2507 Q4_K_M | 对话 | GGUF | 2.33 GB（2,497,281,120 B） | ModelScope、HF 镜像 | `unsloth/Qwen3-4B-Instruct-2507-GGUF` |
| Qwen3-8B Q4_K_M | 对话 | GGUF | 4.68 GB（5,027,783,488 B） | ModelScope、HF 镜像 | `Qwen/Qwen3-8B-GGUF` |
| MiniCPM5-15B-A2.5B IQ2_S | 对话（MoE） | GGUF | 4.93 GB（5,289,284,896 B） | ModelScope、HF 镜像 | `bartowski/MiniCPM5-15B-A2.5B-GGUF` |
| Gemma 3 1B IT Q4_K_M | 对话 | GGUF | 806.1 MB（806,058,496 B） | ModelScope、HF 镜像 | `bartowski/google_gemma-3-1b-it-GGUF` |
| GLM-Edge-1.5B-Chat Q4_K_M | 对话 | GGUF | 980.5 MB（980,470,144 B） | ModelScope、HF 镜像 | `ZhipuAI/glm-edge-1.5b-chat-gguf`（ModelScope）/ `zai-org/glm-edge-1.5b-chat-gguf`（HF 镜像） |
| SmolLM2-1.7B-Instruct Q4_K_M | 对话 | GGUF | 1.06 GB（1,055,609,824 B） | ModelScope、HF 镜像 | `bartowski/SmolLM2-1.7B-Instruct-GGUF` |
| DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M | 对话（思考型） | GGUF | 1.12 GB（1,117,320,800 B） | ModelScope、HF 镜像 | `bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF` |
| Llama 3.2 3B Instruct Q4_K_M | 对话 | GGUF | 2.02 GB（2,019,377,696 B） | ModelScope、HF 镜像 | `bartowski/Llama-3.2-3B-Instruct-GGUF` |
| Mistral-7B-Instruct-v0.3 Q4_K_M | 对话 | GGUF | 4.37 GB（4,372,812,000 B） | ModelScope、HF 镜像 | `bartowski/Mistral-7B-Instruct-v0.3-GGUF` |
| InternLM2.5-7B-Chat Q4_K_M | 对话 | GGUF | 4.71 GB（4,712,768,640 B） | ModelScope、HF 镜像 | `bartowski/internlm2_5-7b-chat-gguf` |
| Phi-4-mini-instruct Q4_K_M | 对话 | GGUF | 2.49 GB（2,491,874,688 B） | ModelScope、HF 镜像 | `bartowski/microsoft_Phi-4-mini-instruct-GGUF` |
| Qwen3-0.6B · LiteRT-LM（动态 int4） | 对话 | LiteRT-LM | 327.6 MB（343,490,560 B） | 仅 HF 镜像 | `litert-community/Qwen3-0.6B` |
| Qwen3-0.6B · MNN（HQQ 4-bit） | 对话 | MNN | 399.5 MB（418,905,990 B：`config.json`、`llm_config.json`、`llm.mnn`、`llm.mnn.weight`、`tokenizer.mtok`） | 仅 ModelScope | `MNN/Qwen3-0.6B-MNN` |
| SenseVoice-Small int8 | ASR | ONNX | 228.3 MB（`model.int8.onnx` + `tokens.txt`） | 仅 HF 镜像 | `csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` |
| MeloTTS 中英 TTS | TTS | ONNX | 60.6 MB（`model.int8.onnx` 53,517,430 B、`tokens.txt`、`lexicon.txt`、4 个 `.fst`） | 仅 HF 镜像 | `csukuangfj/vits-melo-tts-zh_en` |
| Real-ESRGAN x4plus anime · ncnn（6B） | 图像超分（×4） | ncnn | 17.1 MB（`RealESRGAN_x4plus_anime_6B.param` 43,719 B + `RealESRGAN_x4plus_anime_6B.bin` 17,871,500 B） | 仅 HF 镜像 | `HNoise7676/RealESRGAN_x4plus_anime_6B_NCNN` |
| MobileNetV4 Conv Small · LiteRT | 图像分类（1000 类） | TFLite | 14.4 MB（`mobilenetv4_conv_small.e2400_r224_in1k_float32.tflite` 15,079,718 B + `imagenet_classes.txt` 10,472 B） | 仅 HF 镜像 | `byoussef/MobileNetV4_Conv_Small_TFLite_224` |
| MobileNetV4 Conv Small · int8 · LiteRT | 图像分类（1000 类，int8 量化） | TFLite | 4.0 MB（`tflite/model.tflite` 4,152,048 B + 共享 `imagenet_classes.txt` 10,472 B） | 仅 HF 镜像 | `anan19990108/mobilenetv4-conv-small-int8-onnx-tflite-qnn`（标签经 `overrideRepo` 取自 `byoussef/MobileNetV4_Conv_Small_TFLite_224`） |
| MobileNetV3-Small · int8 · LiteRT | 图像分类（1000 类，int8 量化，float32 NCHW 输入） | TFLite | 2.8 MB（`mobilenet_v3_small_android_litert_optimized.tflite` 2,952,376 B + 共享 `imagenet_classes.txt` 10,472 B） | 仅 HF 镜像 | `Arm/mobilenet-v3-small-int8-litert`（标签经 `overrideRepo` 取自 `byoussef/MobileNetV4_Conv_Small_TFLite_224`） |
| EfficientNetV2-S · ExecuTorch（XNNPACK int8） | 图像分类（1000 类） | ExecuTorch | 32.0 MB（`xnnpack/efficientnet_v2_s_xnnpack_int8.pte` 33,572,128 B + 共享 `imagenet_classes.txt` 10,472 B） | 仅 HF 镜像 | `software-mansion/EfficientNetV2-S-ExecuTorch`（标签经 `overrideRepo` 取自 `byoussef/MobileNetV4_Conv_Small_TFLite_224`） |
| MobileNetV2 · ONNX | 图像分类（1000 类） | ONNX | 13.4 MB（`mobilenet_v2_Opset17.onnx` 13,992,248 B + 共享 `imagenet_classes.txt` 10,472 B） | 仅 HF 镜像 | `onnxmodelzoo/mobilenet_v2_Opset17`（标签经 `overrideRepo` 取自 `byoussef/MobileNetV4_Conv_Small_TFLite_224`） |
| EfficientDet-Lite0 · LiteRT | 目标检测（COCO 90 类，25 个候选框） | TFLite | 4.3 MB（`efficientdet_lite0_detection.tflite` 4,561,184 B） | 仅 HF 镜像 | `litert-community/efficientdet` |
| MediaPipe Selfie · LiteRT | 图像分割（6 类人像区域） | TFLite | 15.6 MB（`selfie_multiclass.tflite` 16,371,837 B） | 仅 HF 镜像 | `litert-community/MediaPipe-Selfie-Segmentation` |
| DeepLabV3 · int8 · LiteRT | 图像分割（PASCAL VOC 21 类，int8 量化） | TFLite | 1.0 MB（`tflite/model.tflite` 1,025,056 B） | 仅 HF 镜像 | `anan19990108/deeplabv3-257-int8-onnx-tflite-qnn` |
| DreamShaper 8 LCM · 文生图 | 文生图（SD1.5 · LCM · Q4_0） | GGUF | 1.55 GB（1,625,373,856 B） | 仅 HF 镜像 | `haven-ai-companion/dreamshaper8-lcm-gguf` |

下载 URL 规则：HF 镜像 `https://hf-mirror.com/{repo}/resolve/main/{file}`；ModelScope `https://modelscope.cn/models/{repo}/resolve/master/{file}`。每个目录文件登记真实大小与 SHA-256，支持断点续传与完整性校验；各模型源的下载校验记录见 [docs/device-verification-log.md](docs/device-verification-log.md)。

## 工程结构

```
Fern/
├── app/
│   ├── build.gradle.kts            # AGP 8.10.1 · Kotlin 2.4.21 · Compose BOM 2025.04.01 · Spotless/ktlint + detekt · externalNativeBuild(CMake 3.22.1) · litert 2.5.0 + litert-gpu 2.5.0 · executorch-android-qnn 1.5.1 · onnxruntime-android-qnn 1.29.0 + qnn-runtime 2.43.0
│   └── src/
│       ├── main/
│       │   ├── AndroidManifest.xml # INTERNET + RECORD_AUDIO；FernApp / MainActivity
│       │   ├── cpp/                # CMakeLists.txt（fern_llama_cpu 静态编入 llama.cpp；fern_llama_sd 动态链接 Snapdragon 运行时；动态链接 MNN prebuilt；静态链接 ncnn + glslang；fern_sd_jni 静态链接 stable-diffusion.cpp + ggml；FERN_ASAN 开关）+ fern_jni_utils.h（共享 UTF-8 / JSON 转义 / HandleTable）+ llama_jni.cpp + mnn_jni.cpp + ncnn_jni.cpp + sd_jni.cpp
│       │   ├── asan/               # 仅 -PfernAsan=true 打包的 lib/arm64-v8a/wrap.sh（LD_PRELOAD ASan 运行时）
│       │   ├── jniLibs/arm64-v8a/  # 12 个 GGUF Snapdragon 运行时 .so（libllama/libggml*/libadreno-opencl-kernels）+ libsherpa-onnx-jni.so（约 25 MB）+ MNN 3.6.2 prebuilt 7 个 .so（约 8.2 MB）
│       │   ├── java/
│       │   │   ├── com/k2fsa/sherpa/onnx/        # sherpa-onnx 官方 Kotlin API（Apache-2.0，30 个文件，取自 sherpa-onnx 仓库）
│       │   │   └── com/reserendipity/fern/
│       │   │       ├── FernApp.kt / AppContainer.kt / MainActivity.kt
│       │   │       ├── core/model/     # ModelFormat · GgufParser · ModelProbe · ModelCatalog
│       │   │       ├── core/data/      # InstalledModel · ModelStore · DownloadManager · GallerySaver
│       │   │       ├── core/engine/    # EngineAdapter · ModelLabelDirs · llama/LlamaEngine · litertlm/LitertLmEngine · mnn/MnnEngine · ncnn/NcnnEngine · tflite/TfliteEngine · tflite/TfliteDetectionEngine · litert/LiteRtGpuSession · executorch/ExecuTorchEngine · onnx/OnnxClassifyEngine+OnnxClassifyContract · classify/ClassifyContract+ClassifyPostprocess · detect/DetectionContract+DetectionPostprocess+DetectionAnnotator · segment/SegmentationContract+SegmentationPostprocess · segment/TfliteSegmentationEngine · speech/SpeechEngine · t2i/T2iConfig
│       │   │       ├── core/device/    # AudioRecorder · DeviceCapability(Detector)
│       │   │       ├── engine/llama/   # LlamaNative（CPU JNI 声明）
│       │   │       ├── engine/llama/sd/ # LlamaNativeSd（Snapdragon JNI 声明）
│       │   │       ├── engine/mnn/     # MnnNative（JNI 声明）
│       │   │       ├── engine/ncnn/    # NcnnNative（JNI 声明 + 进度回调接口）
│       │   │       ├── engine/sd/      # SdNative（stable-diffusion.cpp JNI 声明 + 进度回调接口）· SdEngine（加载/生成/释放、推荐线程数）
│       │   │       └── ui/             # Theme · Home/Library/Chat/Speech/Upscale/ImageClassify/Detection/Segmentation/T2i/Settings 屏、ViewModel 与 FernIcon 矢量图标入口
│       │   └── res/                # 图标（自适应启动图标 + drawable/ic_*.xml 矢量图标，含 ic_tab_upscale.xml、ic_tab_classify.xml、ic_tab_detect.xml、ic_tab_segment.xml、ic_tab_t2i.xml）、主题、字符串
│       └── test/                   # JVM 单测（ModelProbeTest · ModelCatalogTest · T2iConfigTest · ClassifyPostprocessTest · OnnxClassifyContractTest · OnnxQuantParamReaderTest · DetectionPostprocessTest · DetectionAnnotatorTest · SegmentationPostprocessTest · ModelStoreTest · ModelLabelDirsTest 等，当前数量见「已知限制与后续」）；cpp/ 下为纯逻辑原生单测
├── config/detekt/                 # detekt.yml 与 baseline.xml
├── .clang-tidy                     # 原生纯逻辑代码 clang-tidy 检查配置
├── scripts/test-native.ps1         # clang-tidy + 交叉编译并经 adb 运行 C++ 纯逻辑单测（-CompileOnly 仅编译、-SkipTidy 跳过静态检查）
├── scripts/build-sherpa-android.ps1  # 可复现构建 libsherpa-onnx-jni.so
└── third_party/                    # llama.cpp · sherpa-onnx（不入库，按需克隆）；mnn/include（MNN 3.6.2 公共头文件，已入库）；ncnn/（ncnn 20261020 头文件 + arm64-v8a 静态库，已入库）；stable-diffusion/（stable-diffusion.cpp 0.4.7 头文件 + arm64-v8a 静态库分卷，已入库）；licenses/LICENSE-adreno-opencl-kernels.txt（Adreno OpenCL kernels 许可，已入库）
```

详细调用链见 [docs/data-flow.md](docs/data-flow.md)，架构说明见 [ARCHITECTURE.md](ARCHITECTURE.md)。

## 构建与使用

环境要求：JDK 21、Android SDK（platform 36 / build-tools 36.1.0）、NDK 27.0.12077973、CMake 3.22.1（Gradle 使用）、Git LFS。

```powershell
# 设置 JAVA_HOME 与 ANDROID_HOME 后执行
.\gradlew.bat :app:externalNativeBuildDebug      # 首次构建 llama.cpp JNI（约 1.5 分钟）
.\gradlew.bat :app:spotlessCheck :app:detekt :app:testDebugUnitTest :app:lintDebug :app:assembleDebug
pwsh -File scripts\test-native.ps1                # 交叉编译并在已连接真机上运行 C++ 纯逻辑单测（加 -CompileOnly 仅编译）
.\gradlew.bat :app:assembleDebug -PfernAsan=true  # ASan JNI 调试变体（自动打包 libclang_rt.asan 与 wrap.sh）
```

产物：`app\build\outputs\apk\debug\app-debug.apk`（`arm64-v8a`）。克隆后先执行 `git lfs pull` 拉取原生大二进制（`*.so` / `*.a`）。

- **Release / 签名 / CI**：正式 release 用 `.\gradlew.bat :app:assembleRelease`（R8 + 资源压缩），签名读根目录 `keystore.properties`（已 gitignore，**请自行备份 keystore 与密码，丢失后已发布应用无法升级**）。CI `android.yml` 在 push main / PR 时跑 `spotlessCheck` + `detekt` + `testDebugUnitTest` + `lintDebug` + `assembleDebug`，并编译原生纯逻辑单测。发布链与回滚规范见 [docs/release-governance.md](docs/release-governance.md)。
- **第三方源码**：`third_party/llama.cpp`（`0e66cad`）与 `third_party/sherpa-onnx`（`f33ae9e`）按需浅克隆；MNN / ncnn / stable-diffusion.cpp 的头文件与预编译库已入库，详见 `THIRD_PARTY_NOTICES.md`。重建 sherpa-onnx JNI 使用 `pwsh -File scripts\build-sherpa-android.ps1`（从 `ANDROID_HOME` / `JAVA_HOME` / PATH 解析工具链）。
- **加速基准**：[docs/accelerator-benchmark.md](docs/accelerator-benchmark.md)；GPU / NPU 不可用时自动降级 CPU。

## 验收路径（真机）

1. `adb install -r app\build\outputs\apk\debug\app-debug.apk`（仅 `arm64-v8a` 真机）。
2. 模型库 → 选择内置模型下载（或「选择文件并识别」导入本地模型）→ 识别卡片确认格式与元数据。
3. 按模型任务进入对话 / 超分 / 分类 / 检测 / 分割 / 语音 / AI 绘画页面，选择图片或输入文本运行推理，结果可保存到相册。
4. 设置页查看 SoC、指令集、内存、推荐线程数与模型预算。

逐引擎、逐模型的真机实测与历史验证记录见 [docs/device-verification-log.md](docs/device-verification-log.md)，已知限制见 [docs/known-limitations.md](docs/known-limitations.md)，版本沿革见 [CHANGELOG.md](CHANGELOG.md)。

## 文档索引

| 文档 | 说明 |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | 分层架构、引擎与构建链 |
| [docs/data-flow.md](docs/data-flow.md) | 逐模块数据流与引擎调用链 |
| [docs/accelerator-benchmark.md](docs/accelerator-benchmark.md) | GPU / NPU 加速实测与降级行为 |
| [docs/device-verification-log.md](docs/device-verification-log.md) | 真机实测与历史验证沿革 |
| [docs/known-limitations.md](docs/known-limitations.md) | 各引擎契约与已知限制 |
| [docs/release-governance.md](docs/release-governance.md) | 发布 / 回滚规范 |
| [docs/agent-contract.md](docs/agent-contract.md) | 公开代理契约 |
| [docs/INDEX.md](docs/INDEX.md) | 文档索引 |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) | 参与、安全披露与行为准则 |

## 许可证

- 本项目源代码以 **Apache License 2.0** 发布，见 `LICENSE`。
- 随 APK 分发的第三方组件（llama.cpp 0e66cad（含 Snapdragon OpenCL/Hexagon 运行时与 Adreno OpenCL kernels 许可）、stable-diffusion.cpp 0.4.7 + 内置 ggml（MIT，静态链接进 `libfern_sd_jni.so`）、sherpa-onnx、ONNX Runtime（静态链接 1.28.2 + `onnxruntime-android-qnn` 1.29.0 / Qualcomm QNN Runtime 2.43.0）、litertlm-android / LiteRT-LM 0.19.1、LiteRT 2.5.0 + litert-gpu 2.5.0 / TFLite、executorch-android-qnn 1.5.1 / ExecuTorch、fbjni 0.7.0、nativeloader 0.10.5、MNN 3.6.2 prebuilt、ncnn 20261020 + glslang、AndroidX / Compose、OkHttp、Gson 等）及其静态链接依赖的署名与许可信息见 `THIRD_PARTY_NOTICES.md`。构建未启用 espeak-ng（GPL-3.0）。
- **Fern 不再依赖、不打包也不分发 Local Dream**：P3 起已删除全部 Local Dream 外接代码、本机 HTTP 调用、`<queries>` 与网络安全配置；文生图由内置的开源 stable-diffusion.cpp（MIT）与用户从 hf-mirror 下载的 DreamShaper 8 LCM 模型（CreativeML OpenRAIL-M，不随 APK 分发，使用时须遵守其许可条款）完成，应用装上即可独立使用，无需安装任何其他 App。
- 界面图标的路径形状参考 Google Material Icons（Apache-2.0），以 VectorDrawable 形式内嵌于 `app/src/main/res/drawable/ic_*.xml`。
- 内置目录的模型权重在运行期由用户自行下载、不随 APK 分发：Qwen3 / Qwen2.5 / Qwen3-0.6B-MNN（`MNN/Qwen3-0.6B-MNN` 仓库 LICENSE）、SmolLM2、Mistral-7B-Instruct-v0.3 为 Apache-2.0，MiniCPM5-15B-A2.5B IQ2_S（`bartowski/MiniCPM5-15B-A2.5B-GGUF`，沿用 OpenBMB/MiniCPM5-15B-A2.5B 的 Apache-2.0 许可）为 Apache-2.0，SenseVoice-Small 为 Apache-2.0（FunASR MODEL_LICENSE 要求署名并保留模型名），Real-ESRGAN x4plus anime 6B ncnn 版按上游 Real-ESRGAN / HF 仓库 `HNoise7676/RealESRGAN_x4plus_anime_6B_NCNN` 声明为 BSD-3-Clause，MobileNetV4 Conv Small TFLite（`byoussef/MobileNetV4_Conv_Small_TFLite_224`，原权重为 timm `mobilenetv4_conv_small.e2400_r224_in1k`，模型卡声明 Apache-2.0）为 Apache-2.0，EfficientNetV2-S ExecuTorch（`software-mansion/EfficientNetV2-S-ExecuTorch`，模型卡声明 Apache-2.0；底层网络与权重来自 PyTorch torchvision EfficientNetV2-S，BSD-3-Clause）为 Apache-2.0，MobileNetV2 ONNX（`onnxmodelzoo/mobilenet_v2_Opset17`，模型卡声明 Apache-2.0；由 PyTorch torchvision MobileNetV2 导出，torchvision 为 BSD-3-Clause）为 Apache-2.0，EfficientDet-Lite0 TFLite（`litert-community/efficientdet`，模型卡声明 Apache-2.0，与 TensorFlow Model Garden `efficientdet/lite0/int8/1` 为同一权重）为 Apache-2.0，MediaPipe Selfie Multiclass TFLite（`litert-community/MediaPipe-Selfie-Segmentation`，模型卡声明 Apache-2.0，权重来自 Google MediaPipe Selfie Segmentation）为 Apache-2.0，MobileNetV4 Conv Small int8 TFLite（`anan19990108/mobilenetv4-conv-small-int8-onnx-tflite-qnn`，模型卡声明 Apache-2.0，权重来自 timm `mobilenetv4_conv_small`）为 Apache-2.0，DeepLabV3 int8 TFLite（`anan19990108/deeplabv3-257-int8-onnx-tflite-qnn`，模型卡声明 Apache-2.0，权重来自 torchvision DeepLabV3）为 Apache-2.0，MobileNetV3-Small int8 TFLite（`Arm/mobilenet-v3-small-int8-litert`，模型卡声明 BSD-3-Clause，原模型为 torchvision MobileNetV3-Small）为 BSD-3-Clause；Gemma 3 1B 为 **Gemma Terms of Use**，GLM-Edge-1.5B 为 **GLM-Edge License**（商用需按上游要求登记并标注 Built with GLM-Edge），DeepSeek-R1-Distill-Qwen-1.5B 与 Phi-4-mini 为 **MIT**，Llama 3.2 3B Instruct 为 **Llama 3.2 Community License**，InternLM2.5-7B 为 **InternLM 自定义许可**（代码 Apache-2.0，权重商用需申请），MeloTTS 中英 TTS（`csukuangfj/vits-melo-tts-zh_en`，仓库 LICENSE 为 MIT，Copyright (c) 2024 MyShell.ai）为 **MIT**。
