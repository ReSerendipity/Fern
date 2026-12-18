# Fern · 端侧 AI 工具箱（Android / Kotlin + Jetpack Compose）

Fern 是一个把端侧模型「下载 / 导入 → 识别 → 加载 → 运行」做完整的安卓应用：
模型文件全部保存在手机本地，对话、语音、图像超分、图像分类、目标检测与图像分割推理离线完成，数据不离开设备。

- 语言与界面：Kotlin · Jetpack Compose（Material 3）· 单 Activity + Navigation Compose，3 个底部 Tab（首页 / 模型库 / 设置），对话、语音、图像超分、图像分类、目标检测与图像分割是二级页面（从首页快捷卡片或模型库进入，顶部返回箭头回到原 Tab）；首页快捷入口为 2×2 卡片 + 两条全宽入口（「目标检测」「图像分割」）；界面图标全部为 `res/drawable` 下的 VectorDrawable（SVG 路径），不使用 emoji
- 包名：`com.reserendipity.fern` · 版本 `0.1.0` · `minSdk 28` · `targetSdk 36` · 仅打包 `arm64-v8a`
- 推理引擎：
  - **GGUF → llama.cpp**：自编译 JNI `libfern_llama.so`（`app/src/main/cpp/llama_jni.cpp`）
  - **ONNX 语音 → sherpa-onnx**：自编译 JNI `libsherpa-onnx-jni.so`（`scripts/build-sherpa-android.ps1` 构建，静态链接 ONNX Runtime 1.28.2）
  - **ONNX 图像分类 → ONNX Runtime**：微软官方 `com.microsoft.onnxruntime:onnxruntime-android:1.20.0`（MIT，随 AAR 打包 `libonnxruntime.so` + `libonnxruntime4j_jni.so` 与 `ai.onnxruntime.*` Java API）；`OnnxClassifyEngine` 使用 `OrtEnvironment` / `OrtSession` / `OnnxTensor` 加载单输入单输出 float32 `.onnx`，从模型读取输入输出形状，支持 NCHW 与 NHWC 输入（动态维度回退 224×224），拉伸缩放 + ImageNet mean/std 归一化，CPU 推理（IntraOp 线程 1..8、OptLevel.ALL_OPT），面向 MobileNetV2 等分类网络
  - **LiteRT-LM → litertlm-android**：Google 官方 SDK `com.google.ai.edge.litertlm:litertlm-android:0.19.1`（Apache-2.0，随 Maven 构件打包 `liblitertlm_jni.so`）
  - **MNN → MNN 3.6.2 libllm**：官方 Android prebuilt `libllm.so` / `libMNN*.so`（Apache-2.0，置于 `app/src/main/jniLibs/arm64-v8a/`）+ 自写 JNI `libfern_mnn_jni.so`（`app/src/main/cpp/mnn_jni.cpp`，头文件在 `third_party/mnn/include/`）
  - **ncnn → 图像超分**：静态链接 ncnn 20261020 官方 Android Vulkan prebuilt（`third_party/ncnn/` 内的 `libncnn.a` + `libglslang*.a`，BSD-3-Clause）+ 自写 JNI `libfern_ncnn_jni.so`（`app/src/main/cpp/ncnn_jni.cpp`）；Vulkan GPU 优先、失败自动回退 CPU，面向 Real-ESRGAN 类 ×4 超分网络
  - **TFLite / LiteRT → 图像分类**：Google 官方 `com.google.ai.edge.litert:litert:1.4.2`（Apache-2.0，随 Maven 构件打包 `libtensorflowlite_jni.so` + `litert-api`）；`TfliteEngine` 使用 `org.tensorflow.lite.Interpreter`（CPU/XNNPACK，4 线程），面向 float32 NHWC 输入的单输入单输出分类网络（内置 MobileNetV4 Conv Small）
  - **ExecuTorch → 图像分类**：PyTorch 官方 `org.pytorch:executorch-android:1.5.1`（Apache-2.0，随 AAR 打包 `libexecutorch.so`（已内置 XNNPACK 后端），传递依赖 fbjni 0.7.0 提供 `libfbjni.so`、nativeloader 0.10.5）；`ExecuTorchEngine` 使用 `org.pytorch.executorch.Module` 加载 `.pte`，面向 EfficientNetV2-S 分类契约（float32 NCHW 输入 1×3×384×384、1000 类输出，XNNPACK CPU 推理）
  - **LiteRT → 目标检测**：复用同一个 `com.google.ai.edge.litert:litert:1.4.2`（不新增依赖）；`TfliteDetectionEngine` 跑 EfficientDet-Lite0（int8，320×320 UINT8 输入，模型内置 `TFLite_Detection_PostProcess` 自定义算子，25 个候选框、COCO 90 类），读取 boxes / classes / scores / count 四个输出张量，CPU/XNNPACK；应用层再用类别无关贪心 NMS（IoU 0.45）合并重复框，并支持自定义 `labels.txt`、把检测框烧录进原图保存到相册
  - **LiteRT → 图像分割**：复用同一个 `com.google.ai.edge.litert:litert:1.4.2`（不新增依赖）；`TfliteSegmentationEngine` 跑 MediaPipe Selfie Multiclass（`selfie_multiclass.tflite`，256×256 float32 NHWC 输入、`[1,256,256,6]` float32 逐像素 logits 输出，175 个算子全部为内置算子、无自定义 op），逐像素 argmax 为背景 / 头发 / 身体皮肤 / 面部皮肤 / 衣服 / 其他配饰 6 类，CPU/XNNPACK

## 当前能力

| 模块 | 说明 |
| --- | --- |
| 8 种格式识别 | `ModelProbe` 对任意文件判定 GGUF / LiteRT-LM / TFLite(LiteRT) / ONNX / MNN / ncnn / ExecuTorch / safetensors，并给出置信度、判定依据、元数据与处理建议 |
| 内置模型下载 | 13 个内置模型，地址来自 **ModelScope** 与 **hf-mirror**；OkHttp + `.part` 临时文件 + HTTP Range 断点续传，可暂停/继续/重试，实时显示文件序号、字节数与速度；配套文件（如共享 ImageNet 标签）支持 `RemoteFile.overrideRepo` 从另一个 hf-mirror 仓库取，仍只走 hf-mirror / ModelScope |
| 本地导入 | 系统文件选择器（SAF）任意文件 → 拷贝到 `models/imports/` → 探测格式 → 登记到已安装索引；ncnn 导入同名 `.param` + `.bin` 会自动配对为一个图像超分模型（单个 ncnn 文件只保存并提示缺配对文件） |
| 对话 | GGUF 模型加载进 llama.cpp，LiteRT-LM 模型加载进 litertlm-android，MNN 目录模型加载进 MNN 3.6.2 libllm（三者都可在对话页标题处切换，同一模型不重复加载）；流式输出（UTF-8 安全切块）、停止生成、清空、卸载、统计 tok/s。GGUF 路径中 Qwen3 自动在系统提示词追加 `/no_think`，并把 `<think>…</think>` 思考段从正文剥离（思考中显示“思考中…”与尾部预览）；LiteRT-LM 路径关闭 thinking、系统提示词与多轮历史由 SDK 的 `Conversation` 维护；MNN 路径每轮把 system + 最近 ≤12 条历史交给模型自带 Jinja chat template 渲染（模板上下文 `enable_thinking=false` 关闭思考段），固定 `reuse_kv=false` 做无状态全量预填充 |
| 图像超分 | Real-ESRGAN x4plus anime 6B（ncnn，×4）：Photo Picker 选图（最长边 > 1024 px 自动等比缩小）→ ncnn JNI 分块推理（256 px tile + 16 px 重叠防接缝）→ 预览 ×4 结果、显示耗时/块数/后端 → 保存到相册 `Pictures/Fern/fern_upscale_<ts>.png`；支持 GPU（Vulkan）/ CPU 开关、处理中「停止」（当前块结束后中止）、进度显示；离开页面自动卸载模型 |
| 图像分类 | 三引擎：MobileNetV4 Conv Small · LiteRT（.tflite，224×224 NHWC）与 EfficientNetV2-S · ExecuTorch（.pte，384×384 NCHW，int8 XNNPACK）、MobileNetV2 · ONNX（.onnx，224×224 NCHW/NHWC 自适应，ONNX Runtime 1.20.0 CPU）。Photo Picker 选图（最长边 > 1024 px 自动等比缩小）→ 按模型格式分发到 `TfliteEngine`（拉伸缩放到模型输入 H×W，LiteRT 1.4.2 XNNPACK）、`ExecuTorchEngine`（短边双线性缩放到 384 → 中心裁剪 384×384，XNNPACK）或 `OnnxClassifyEngine`（从会话元数据读取输入/输出形状：NCHW `[1,3,H,W]` 或 NHWC `[1,H,W,3]`，动态维度回退 224×224，拉伸缩放后写入直接 `FloatBuffer`，ImageNet 归一化）→ 推理 → 对 logits 做 softmax 显示 Top-5 标签、概率条及预处理/推理耗时。标签读取模型同目录（ExecuTorch 与 ONNX 还会查上一级模型目录）`imagenet_classes.txt` / `labels.txt` / `classes.txt`，缺失时显示「类别 #n」；可在多个已安装的 `.tflite` / `.pte` / `.onnx` 分类模型间用胶囊切换，从模型卡片「分类」或「开始分类」进入时自动选中对应模型；离开页面自动卸载模型 |
| 目标检测 | EfficientDet-Lite0 · LiteRT（int8，320×320，COCO 90 类）：Photo Picker 选图（最长边 > 1024 px 自动等比缩小）→ `TfliteDetectionEngine` 拉伸缩放到 320×320、按模型量化参数（scale 0.0078125 / zeroPoint 127）写入 UINT8 输入 → `runForMultipleInputsOutputs` 一次拿 4 个输出 → `DetectionPostprocess.pickDetailed` 过滤（NaN 不胜出）、坐标裁剪到 0..1、按分数降序，并做**应用层类别无关贪心 NMS（IoU 0.45）合并重复框** → 预览图叠加彩色检测框与标签（Canvas 绘制，配色与导出共用 `DetectionAnnotator.BOX_COLORS`），滑杆实时调阈值（只过滤显示、不重推理）；结果卡列出每个目标的类别、框大小占比与分数，显示预处理/推理耗时、输入尺寸与 dtype、候选框数量与 `NMS IoU 0.45（合并 N 个重复框）`；**「保存标注图到相册」**把当前阈值下可见的框与标签烧录进预览图副本（`DetectionAnnotator.render`，线宽/字号按短边等比缩放，超出上边界时标签改画在框内），经与超分页共用的 `GallerySaver` 写入 `Pictures/Fern/fern_detect_<ts>.png`；**自定义标签**：模型卡显示当前标签来源，提供「导入 labels.txt」（系统文件选择器，≤ 256 KB，UTF-8 可带 BOM，去空行并兼容 91 行 COCO 的 `???` 占位首行，有效 1..1000 行）与「恢复默认标签」：导入后把标签规范化为每行一类的 `labels.txt` 写入模型所在目录并强制重载模型，加载时优先于 `coco_labels.txt` / `classes.txt` 与内置 COCO 90 类映射（下标 = labelmap id − 1），不足的类别回退为「类别 #n」，非法文件（空 / 过多行 / 过大）给出内联报错且不改动现有标签；离开页面自动卸载模型 |
| 图像分割 | MediaPipe Selfie Multiclass · LiteRT（float32，256×256，6 类人像区域）：Photo Picker 选图（最长边 > 1024 px 自动等比缩小）→ `TfliteSegmentationEngine` 拉伸缩放到 256×256、像素 / 255 归一化到 [0,1]（MediaPipe ImageToTensor 约定；该模型若直接传 raw 0..255 会输出 NaN）写入 float32 NHWC 输入 → `runForMultipleInputsOutputs` 取 `[1,256,256,6]` 逐像素原始 logits（无 softmax）→ `SegmentationPostprocess.argmaxMask` 逐像素 argmax（0 背景 / 1 头发 / 2 身体皮肤 / 3 面部皮肤 / 4 衣服 / 5 其他配饰）与 `shares` 统计各占比 → `overlayPixels` 把 256×256 掩码最近邻放大到预览图尺寸并着色成半透明 ARGB 叠加层（背景类不着色，其余 5 类固定色：头发红 `#E53935` / 身体皮肤橙 `#FB8C00` / 面部皮肤黄 `#FFD600` / 衣服蓝 `#1E88E5` / 其他配饰紫 `#8E24AA`，alpha 0.55）→ 预览图叠加掩码，结果卡显示主类 Pill、`人物主体（非背景区域）占画面 N%`、按占比降序的 6 类色块图例与百分比，并显示预处理 / 推理耗时、输入 / 掩码尺寸与 Runtime；人物主体 < 1% 时提示「画面几乎全是背景：没有找到人物主体」（模型针对人像训练，动物/风景常被整张判为背景）；可在多个已安装的 `.tflite`（`SEGMENT` 或 `CLASSIFY`）模型间用胶囊切换，结构不符时给出明确加载错误；离开页面自动卸载模型 |
| 语音识别（ASR） | SenseVoice-Small int8：`AudioRecord` 16 kHz 单声道录音（最长 60 秒）→ 离线转写 → 语种/情绪/事件/耗时 |
| 语音合成（TTS） | VITS-zh-ll：文本 → 多说话人 / 语速可调 → 生成 WAV → 应用内播放 |
| 设备信息（设置页） | SoC、Android、ABI、CPU 核心/最高频、dotprod/i8mm/bf16 指令集、内存、存储、推荐线程数与模型预算；推理引擎卡片列出 llama.cpp / sherpa-onnx / LiteRT-LM / LiteRT（TFLite） / ExecuTorch / ONNX Runtime / MNN / ncnn（`ncnn 1.0.20261020`）版本 |
| 预留适配器 | 8 种格式中仅 safetensors 无运行时适配器（`ModelFormat.SAFETENSORS` 仅识别并提示转换为 GGUF / ONNX）；其余 7 种均已接入真实引擎 |

### 8 种端侧格式

| 格式 | 识别依据 | 本版状态 |
| --- | --- | --- |
| GGUF | 文件头 magic `GGUF` + v2/v3 KV 元数据解析（架构、量化档、上下文长度等） | ✅ 可对话（llama.cpp） |
| ONNX | 无公开 magic：protobuf wire 结构解析（`ir_version`、`graph`、`opset_import`、节点/initializer 计数），失败时退回扩展名并警告 | ✅ 可图像分类（ONNX Runtime 1.20.0）/ 语音（sherpa-onnx） |
| LiteRT-LM | ZIP 容器且条目/内容含 `litertlm_manifest`（或 `.litertlm` 扩展名） | ✅ 可对话（litertlm-android 0.19.1） |
| TFLite / LiteRT | 偏移 4 字节处 FlatBuffer 标识 `TFL3` | ✅ 可图像分类 / 目标检测 / 图像分割（LiteRT 1.4.2，CPU/XNNPACK） |
| ncnn | `.param` 首行文本魔数 `7767517`；`.bin` 先找同名 `.param` 校验（找不到时按 `.bin` 扩展名给出 C 级候选，由导入逻辑在同目录配对） | ✅ 可图像超分（ncnn 1.0.20261020，Vulkan/CPU JNI） |
| MNN | `.mnn` 扩展名（无公开 magic，置信度标注 C 级）；对话模型为目录形式（config.json + llm.mnn + llm.mnn.weight + tokenizer.mtok） | ✅ 可对话（MNN 3.6.2 libllm，目录模型） |
| ExecuTorch | 偏移 4 字节处 FlatBuffer 文件标识 `ET12`（B 级）；无该标识时退回 `.pte` 扩展名（C 级并警告） | ✅ 可图像分类（executorch-android 1.5.1 + XNNPACK，EfficientNetV2-S） |
| safetensors | 前 8 字节小端 u64 header 长度 + JSON header 校验（`dtype` / `data_offsets`） | 仅识别 · 提示转换为 GGUF/ONNX |

### 内置模型目录（`core/model/ModelCatalog.kt`）

| 模型 | 任务 | 格式 | 大小 | 默认源 / 可用源 | 仓库 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B Q4_K_M | 对话 | GGUF | 378.3 MB | ModelScope、HF 镜像 | `unsloth/Qwen3-0.6B-GGUF` |
| Qwen3-1.7B Q4_K_M | 对话 | GGUF | 1.03 GB | ModelScope、HF 镜像 | `unsloth/Qwen3-1.7B-GGUF` |
| Qwen2.5-1.5B-Instruct Q4_K_M | 对话 | GGUF | 1.04 GB | ModelScope、HF 镜像 | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` |
| Qwen3-0.6B · LiteRT-LM（动态 int4） | 对话 | LiteRT-LM | 327.6 MB（343,490,560 B） | 仅 HF 镜像 | `litert-community/Qwen3-0.6B` |
| Qwen3-0.6B · MNN（HQQ 4-bit） | 对话 | MNN | 399.5 MB（418,905,990 B：`config.json`、`llm_config.json`、`llm.mnn`、`llm.mnn.weight`、`tokenizer.mtok`） | 仅 ModelScope | `MNN/Qwen3-0.6B-MNN` |
| SenseVoice-Small int8 | ASR | ONNX | 228.3 MB（`model.int8.onnx` + `tokens.txt`） | 仅 HF 镜像 | `csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` |
| VITS-zh-ll 中文 TTS | TTS | ONNX | 116.1 MB（`model.onnx`、`tokens.txt`、`lexicon.txt`、4 个 `.fst`） | 仅 HF 镜像 | `csukuangfj/sherpa-onnx-vits-zh-ll` |
| Real-ESRGAN x4plus anime · ncnn（6B） | 图像超分（×4） | ncnn | 17.1 MB（`RealESRGAN_x4plus_anime_6B.param` 43,719 B + `RealESRGAN_x4plus_anime_6B.bin` 17,871,500 B） | 仅 HF 镜像 | `HNoise7676/RealESRGAN_x4plus_anime_6B_NCNN` |
| MobileNetV4 Conv Small · LiteRT | 图像分类（1000 类） | TFLite | 14.4 MB（`mobilenetv4_conv_small.e2400_r224_in1k_float32.tflite` 15,079,718 B + `imagenet_classes.txt` 10,472 B） | 仅 HF 镜像 | `byoussef/MobileNetV4_Conv_Small_TFLite_224` |
| EfficientNetV2-S · ExecuTorch（XNNPACK int8） | 图像分类（1000 类） | ExecuTorch | 32.0 MB（`xnnpack/efficientnet_v2_s_xnnpack_int8.pte` 33,572,128 B + 共享 `imagenet_classes.txt` 10,472 B） | 仅 HF 镜像 | `software-mansion/EfficientNetV2-S-ExecuTorch`（标签经 `overrideRepo` 取自 `byoussef/MobileNetV4_Conv_Small_TFLite_224`） |
| MobileNetV2 · ONNX | 图像分类（1000 类） | ONNX | 13.4 MB（`mobilenet_v2_Opset17.onnx` 13,992,248 B + 共享 `imagenet_classes.txt` 10,472 B） | 仅 HF 镜像 | `onnxmodelzoo/mobilenet_v2_Opset17`（标签经 `overrideRepo` 取自 `byoussef/MobileNetV4_Conv_Small_TFLite_224`） |
| EfficientDet-Lite0 · LiteRT | 目标检测（COCO 90 类，25 个候选框） | TFLite | 4.3 MB（`efficientdet_lite0_detection.tflite` 4,561,184 B） | 仅 HF 镜像 | `litert-community/efficientdet` |
| MediaPipe Selfie · LiteRT | 图像分割（6 类人像区域） | TFLite | 15.6 MB（`selfie_multiclass.tflite` 16,371,837 B） | 仅 HF 镜像 | `litert-community/MediaPipe-Selfie-Segmentation` |

下载 URL 规则：

- HF 镜像：`https://hf-mirror.com/{repo}/resolve/main/{file}`
- ModelScope：`https://modelscope.cn/models/{repo}/resolve/master/{file}`

> 2026-12-18 实测：两条通道均支持 `Range`（返回 206 与 `Content-Range` 总长度，与目录中登记的文件大小一致），
> 可断点续传；ModelScope CDN 要求带 `User-Agent`（不带会 403），下载器已统一附带 `User-Agent: Fern-Android/0.1`。
> 语音模型与 LiteRT-LM 官方容器在 ModelScope 上没有同名仓库，因此只能走 HF 镜像；MNN 官方目录模型（`MNN/Qwen3-0.6B-MNN`）目前登记的是 ModelScope 源（2026-12-18 实测 5 个文件均可下载、字节数一致）。
> ncnn 超分模型只登记 HF 镜像源 `HNoise7676/RealESRGAN_x4plus_anime_6B_NCNN`（2026-12-18 实测 `.param` 43,719 B 与 `.bin` 17,871,500 B 均可从 hf-mirror 下载，落盘字节数与远端一致）。
> TFLite 分类模型只登记 HF 镜像源 `byoussef/MobileNetV4_Conv_Small_TFLite_224`（2026-12-18 实测 `.tflite` 15,079,718 B 与 `imagenet_classes.txt` 10,472 B / 1000 行均可从 hf-mirror 下载，落盘字节数一致；该仓库仅提供 HF 镜像）。
> ExecuTorch 分类模型只登记 HF 镜像源 `software-mansion/EfficientNetV2-S-ExecuTorch`（2026-12-18 实测 `xnnpack/efficientnet_v2_s_xnnpack_int8.pte` 33,572,128 B 与经 `overrideRepo` 指向同一 hf-mirror 的共享标签 `imagenet_classes.txt` 10,472 B 均可下载，落盘字节数一致；模型卡标注对应 ExecuTorch runtime v1.4.1，实测 1.5.1 运行时可直接加载并推理）。
> ONNX 分类模型只登记 HF 镜像源 `onnxmodelzoo/mobilenet_v2_Opset17`（2026-12-19 实测 `mobilenet_v2_Opset17.onnx` 13,992,248 B / SHA-256 `1acdc7323ff91c6e47866b8507af26514b1c2d94f765afc0d210277ea084eb47` 与经 `overrideRepo` 指向同一 hf-mirror 的共享标签 `imagenet_classes.txt` 10,472 B 均可下载，落盘字节数一致；模型卡声明 apache-2.0，由 PyTorch torchvision MobileNetV2 导出，IR 8 / opset 17，输入 `x` `[1,3,224,224]` float32（NCHW），输出 `[1,1000]` logits，不随 APK 分发标签或权重）。
> EfficientDet-Lite0 检测模型只登记 HF 镜像源 `litert-community/efficientdet`（2026-12-18 实测 `efficientdet_lite0_detection.tflite` 4,561,184 B 可下载；模型卡标注 apache-2.0，并写明与 `tensorflow/efficientdet/lite0/int8/1` 为同一 TFLite 模型；仓库不含标签文件，类别名由 App 内置 COCO 映射提供）。
> MediaPipe Selfie 分割模型只登记 HF 镜像源 `litert-community/MediaPipe-Selfie-Segmentation`（2026-12-18 实测 `selfie_multiclass.tflite` 16,371,837 B 可下载，落盘字节数与 SHA-256 `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0` 与 hf-mirror 一致；仓库无独立标签/调色板文件，类别名与配色由 App 内置）。

## 工程结构

```
Fern/
├── app/
│   ├── build.gradle.kts            # AGP 8.10.1 · Kotlin 2.2.21 · Compose BOM 2025.04.01 · externalNativeBuild(CMake 3.22.1) · litert 1.4.2 · executorch-android 1.5.1 · onnxruntime-android 1.20.0
│   └── src/
│       ├── main/
│       │   ├── AndroidManifest.xml # INTERNET + RECORD_AUDIO；FernApp / MainActivity
│       │   ├── cpp/                # CMakeLists.txt（静态编入 llama.cpp；动态链接 MNN prebuilt；静态链接 ncnn + glslang）+ llama_jni.cpp + mnn_jni.cpp + ncnn_jni.cpp
│       │   ├── jniLibs/arm64-v8a/  # libsherpa-onnx-jni.so（约 25 MB）+ MNN 3.6.2 prebuilt：libllm.so、libMNN.so、libMNN_Express.so、libMNN_CL.so、libMNN_Vulkan.so、libMNNAudio.so、libMNNOpenCV.so（约 8.2 MB）
│       │   ├── java/
│       │   │   ├── com/k2fsa/sherpa/onnx/        # sherpa-onnx 官方 Kotlin API（Apache-2.0，30 个文件，取自 sherpa-onnx 仓库）
│       │   │   └── com/reserendipity/fern/
│       │   │       ├── FernApp.kt / AppContainer.kt / MainActivity.kt
│       │   │       ├── core/model/     # ModelFormat · GgufParser · ModelProbe · ModelCatalog
│       │   │       ├── core/data/      # InstalledModel · ModelStore · DownloadManager · GallerySaver
│       │   │       ├── core/engine/    # EngineAdapter · llama/LlamaEngine · litertlm/LitertLmEngine · mnn/MnnEngine · ncnn/NcnnEngine · tflite/TfliteEngine · tflite/TfliteDetectionEngine · executorch/ExecuTorchEngine · onnx/OnnxClassifyEngine+OnnxClassifyContract · classify/ClassifyContract+ClassifyPostprocess · detect/DetectionContract+DetectionPostprocess+DetectionAnnotator · segment/SegmentationContract+SegmentationPostprocess · segment/TfliteSegmentationEngine · speech/SpeechEngine
│       │   │       ├── core/device/    # AudioRecorder · DeviceCapability(Detector)
│       │   │       ├── engine/llama/   # LlamaNative（JNI 声明）
│       │   │       ├── engine/mnn/     # MnnNative（JNI 声明）
│       │   │       ├── engine/ncnn/    # NcnnNative（JNI 声明 + 进度回调接口）
│       │   │       └── ui/             # Theme · Home/Library/Chat/Speech/Upscale/ImageClassify/Detection/Segmentation/Settings 屏、ViewModel 与 FernIcon 矢量图标入口
│       │   └── res/                # 图标（自适应启动图标 + drawable/ic_*.xml 矢量图标，含 ic_tab_upscale.xml、ic_tab_classify.xml、ic_tab_detect.xml、ic_tab_segment.xml）、主题、字符串
│       └── test/                   # ModelProbeTest（17 项）· ModelCatalogTest（5 项）· ClassifyPostprocessTest（3 项）· OnnxClassifyContractTest（4 项）· DetectionPostprocessTest（8 项）· DetectionAnnotatorTest（2 项）· SegmentationPostprocessTest（6 项）
├── scripts/build-sherpa-android.ps1  # 可复现构建 libsherpa-onnx-jni.so
└── third_party/                    # llama.cpp · sherpa-onnx（不入库，按需克隆）；mnn/include（MNN 3.6.2 公共头文件，已入库）；ncnn/（ncnn 20261020 头文件 + arm64-v8a 静态库，已入库）
```

### 数据流

1. **导入/下载 → 识别**：`ModelProbe.probe(file)` → `ProbeResult(format, confidence, detector, metadata, summary, warnings)` → `ModelStore` 写入 `filesDir/models/installed.json`（目录模型在 `filesDir/models/<id>/`，导入模型在 `filesDir/models/imports/`）。
2. **加载 → 对话**：`ChatViewModel.ensureModel(id)` 按格式分流——
   - GGUF：`LlamaEngine.load(path, threads, nCtx=4096, nBatch=512)` → `buildPrompt(roles, contents)`（模型自带 chat template，无模板时 ChatML 兜底）→ `generate(prompt, GenParams, TokenSink)` 在 `Dispatchers.IO` 阻塞执行，token 经 JNI 回调按完整 UTF-8 字符刷新 `StateFlow`；`cancel()` 触发 C++ abort 回调实现「停止生成」。
   - LiteRT-LM：`LitertLmEngine.load(path, threads, systemPrompt, maxNumTokens=2048)`（`Backend.CPU` + `EngineConfig` + `ConversationConfig`）→ `generate(prompt, maxTokens, onToken)` 调 `Conversation.sendMessageAsync`，回调线程按增量文本块推送；历史与系统提示词由 `Conversation` 内部维护。`cancel()` 调 `cancelProcess()`，SDK 会把该会话置为 cancelled 且不可再发消息，因此取消后（以及「清空」时）由 `resetConversation(turns)` 重建会话，并把已完成轮次 + 半截回复作为 `initialMessages` 补回历史。
   - MNN：`MnnEngine.load(configJsonPath, threads, maxTokens=1024)` 校验同目录必需文件后用 `MnnNative.create(config.json, overrideJson)` 加载（覆盖项：`thread_num`、`backend_type=cpu`、`max_new_tokens`、`reuse_kv=false`、`prompt_cache=false`、`jinja.context.enable_thinking=false`）；`generate(history, maxTokens, onToken)` 把 system + 历史作为 `ChatMessages` 传给 `Llm::response(messages, ostream, end_with, max_new_tokens)`，自定义 `std::streambuf` 剥离结束标记并按完整 UTF-8 字符回调 `TokenSink`；`cancel()` 从其他线程把 `LlmContext::status` 置为 `USER_CANCEL`，MNN 解码循环在当前 token 后退出，原生侧随后 `reset()` 并把状态恢复为 `RUNNING`，所以取消后可直接继续追问；`reset()` 供「清空」使用。
3. **语音**：从首页「语音工具」卡片进入 → `SpeechEngine.loadAsr / loadTts`（离开页面自动 `releaseAll()` 归还内存）；ASR：`AudioRecorder` 16 kHz PCM16 → float PCM → `OfflineRecognizer.decode`；TTS：`OfflineTts.generate` → 手写 PCM16 WAV 到 `cacheDir/tts/` → `MediaPlayer` 播放。
4. **图像超分**：从首页「图像超分」卡片（或模型库已安装卡片 / 导入结果里的「超分」按钮）进入 → `UpscaleViewModel.onScreenVisible` 筛选已安装的 NCNN + UPSCALE 模型并 `NcnnEngine.load(param, bin, threads, preferGpu)`（Vulkan 优先，`create_gpu_instance` 探测到 `Adreno (TM) 830` 等设备；加载失败自动回退 CPU；同一模型不重复加载）→ Photo Picker（`PickVisualMedia`）选图，`ImageDecoder` 按最长边 ≤ 1024 px 等比降采样（超限时页面提示原图尺寸）→「开始超分」：`NcnnEngine.upscale(bitmap, scale=4, tileSize=256)` 在 `Dispatchers.IO` 执行，JNI 逐 tile 新建 `Extractor` 推理、回调 `(done, total)` 刷新进度，块间检查取消标志 → 返回 RGBA 位图与 `UpscaleStats`（耗时、tiles、backend）→「保存到相册」经共用的 `GallerySaver.savePng` 写入 `Pictures/Fern/fern_upscale_<ts>.png`（API ≥ 29 走 MediaStore + IS_PENDING，API 28 走应用外部图片目录 + MediaScanner）。`onScreenHidden` 时取消观察并在处理中先 `cancel()`、完成或直接 `unload()`。
5. **图像分类**：从首页「图像分类」卡片（或模型库已安装卡片 / 导入结果里的「分类」「开始分类」按钮）进入 → `ImageClassifyViewModel.onScreenVisible(preferredId)` 记录本次要定位的模型 id，筛选已安装的 `TFLITE`/`EXECUTORCH`/`ONNX` + `CLASSIFY` 模型，优先选中 `preferredId`（无指定时沿用上次选择或第一个）并只保留一个引擎加载：`.tflite` 走 `TfliteEngine.load(path, threads)`（`Interpreter.Options().setNumThreads(2..4).setUseXNNPACK(true)`；从输入张量读取 [1,H,W,3] float32 尺寸、输出张量读取类别数）；`.pte` 走 `ExecuTorchEngine.load(path, threads)`（`Module.load(path, LOAD_MODE_FILE)` + 校验 `forward` 方法，固定契约输入 1×3×384×384 NCHW float32、输出 1000 类）；`.onnx` 走 `OnnxClassifyEngine.load(path, threads)`（`OrtEnvironment.getEnvironment()` + `SessionOptions`：`IntraOpNumThreads(1..8)`、`InterOpNumThreads(1)`、`OptLevel.ALL_OPT`，`createSession` 后校验单输入单输出且均为 float32，`OnnxClassifyContract.resolveInput` 按输入形状判定 NCHW `[1,3,H,W]` / NHWC `[1,H,W,3]`（动态 batch/边长按 1/224 归一），`resolveOutputCount` 按输出元素数确定类别数，分配直接 `ByteBuffer` 作为输入缓冲）。三种引擎都在模型目录（ExecuTorch / ONNX 依次查模型文件目录与上一级模型目录）扫描 `imagenet_classes.txt` / `labels.txt` / `classes.txt` 作为类别名；切换模型时先卸载另一引擎，同一模型不重复加载 → Photo Picker（`PickVisualMedia`）选图，`ImageDecoder` 按最长边 ≤ 1024 px 等比降采样预览 →「开始分类」：在 `Dispatchers.IO` 调用对应引擎 `classify(bitmap)`：TFLite 与 ONNX 拉伸缩放到 H×W；ExecuTorch 短边双线性缩放到 384 → 中心裁剪 384×384；均按 ImageNet mean `[0.485,0.456,0.406]` / std `[0.229,0.224,0.225]` 归一化（TFLite 写入 `FloatBuffer`，ExecuTorch 写入 NCHW `FloatArray`，ONNX 用 `OnnxClassifyContract.fillImageNet` 按 NCHW 平面或 NHWC 交错写入 `FloatArray` 再灌入直接 `FloatBuffer`）→ 解释器 / `Module.execute("forward", EValue.from(Tensor.fromBlob(...)))` / `OnnxTensor.createTensor(env, floats, shape)` + `session.run(mapOf(inputName to tensor))` 推理 → `ClassifyPostprocess.softmax` + `topK(5)`（标签缺失时回退「类别 #n」）→ 界面展示 Top-1 高亮、Top-5 概率条、预处理/推理耗时与输入布局。`onScreenHidden` 时取消观察，推理中则完成后自动 `unload()`，否则立即取消加载并卸载全部分类引擎；加载/推理返回后若页面已离开或已切换模型，会主动卸载过期模型避免占内存。ONNX 卸载时只关闭 `OrtSession`，不关闭进程级 `OrtEnvironment` 单例。
6. **目标检测**：从首页「目标检测」入口（或模型库已安装卡片 / 导入结果里的「检测」「开始检测」按钮）进入 → `DetectionViewModel.onScreenVisible(preferredId)` 筛选已安装的 `TFLITE` + `DETECT`（也允许 `.tflite` 分类模型试跑）模型并 `TfliteDetectionEngine.load(path, threads)`（校验 NHWC `[1,H,W,3]`、dtype ∈ float32/uint8/int8、量化 scale > 0；`allocateTensors()` 后校验 4 个输出为 `[1,N,4]` / `[1,N]` / `[1,N]` / `[1]`，用直接 `ByteBuffer` 承接；标签按 `labels.txt` → `coco_labels.txt` → `classes.txt` → 内置 COCO 90 类顺序在模型目录与上一级目录查找）→ Photo Picker 选图（最长边 ≤ 1024 px 等比降采样）→「开始检测」：`Dispatchers.IO` 中 Canvas 拉伸到 W×H 并按 dtype 写输入（float32 `v/255*2-1`，uint8/int8 `real/scale + zeroPoint`）→ `runForMultipleInputsOutputs` → `DetectionPostprocess.pickDetailed`（阈值 0.35 起、坐标裁剪、按分数降序、最多 25 个，再做类别无关贪心 NMS：IoU > 0.45 的低分重叠框合并，`nmsDropped` 统计合并数量）→ 预览图用 Canvas 叠加检测框 + 标签 + 分数，滑杆调整阈值仅做显示过滤；结果卡「保存标注图到相册」调用 `DetectionAnnotator.render` 把当前可见框烧录到预览图副本并经 `GallerySaver` 写入 `Pictures/Fern/fern_detect_<ts>.png`；模型卡「导入 labels.txt」把校验后的标签写入模型目录 `labels.txt` 并 `loadModel(force=true)` 重载生效，「恢复默认标签」删除该文件后重载；`onScreenHidden` 与分类页一致的「离开卸载、推理中则完成后卸载」生命周期。
7. **图像分割**：从首页「图像分割」入口（或模型库已安装卡片 / 导入结果里的「分割」「开始分割」按钮）进入 → `SegmentationViewModel.onScreenVisible(preferredId)` 筛选已安装的 `TFLITE` +（`SEGMENT` 或 `CLASSIFY`）模型并优先选中 `preferredId` / 沿用上次选择 / 首个（`SEGMENT` 排前）→ `TfliteSegmentationEngine.load(path, threads)`（校验输入 float32 NHWC `[1,H,W,3]`、`allocateTensors()` 后校验单输出 float32 `[1,H,W,C]` 且 H/W 与输入一致、C ∈ 2..64；XNNPACK；线程 `min(availableProcessors, 4)` 并限制在 1..8）→ Photo Picker（`PickVisualMedia`）选图，`ImageDecoder` 按最长边 ≤ 1024 px 等比降采样 →「开始分割」：在 `Dispatchers.IO` 中 Canvas 拉伸到 W×H、像素 / 255 写入 float32 NHWC 输入 → `runForMultipleInputsOutputs` 取 `[1,256,256,6]` logits（即输出 `[1,H,W,C]`） → `SegmentationPostprocess.argmaxMask`（NaN 不胜出、输入不足回退 0）+ `shares`（以有效像素为分母，含 0 占比类别）→ `overlayPixels` 把掩码最近邻放大到预览图尺寸并着色 → 预览图叠加半透明掩码，结果卡展示主类 Pill、人物主体占比、按占比降序的 6 类图例与百分比及耗时。`onScreenHidden` 与检测页一致的「离开卸载、推理中则完成后卸载」生命周期。
8. **设置**：`DeviceCapabilityDetector` 读 `Build`、`ActivityManager.MemoryInfo`、`StatFs`、`/proc/cpuinfo`、`cpufreq`，给出推荐线程数与模型预算，并展示推理引擎（含 llama.cpp、sherpa-onnx、LiteRT-LM、LiteRT（TFLite）、ExecuTorch、MNN、ncnn 版本）与开源许可信息。

## 构建

环境（本机已验证）：JDK 21、Android SDK（platform 36 / build-tools 36.1.0）、NDK 27.0.12077973、CMake 3.22.1（Gradle 用）、Gradle 8.14.3（wrapper）。

```powershell
cd C:\Users\Doro\APP\repository\Android\Fern
$env:JAVA_HOME = 'C:\Program Files\Eclipse Adoptium\jdk-21.0.13.9-hotspot'

# 1) 构建 llama.cpp JNI（Gradle 自动触发，首次约 1.5 分钟）
.\gradlew.bat :app:externalNativeBuildDebug

# 2) 构建 APK + 跑单元测试
.\gradlew.bat :app:assembleDebug :app:testDebugUnitTest
```

产物：`app\build\outputs\apk\debug\app-debug.apk`（debug 155,404,496 B / 148.21 MB，19 个 arm64-v8a `.so`：`libsherpa-onnx-jni.so` 25.2 MB、`liblitertlm_jni.so` 21.6 MB、`libonnxruntime.so` 16.8 MB（17,571,152 B，ONNX Runtime 1.20.0）、`libfern_ncnn_jni.so` 10.2 MB（10,727,968 B，APK 内已 strip）、`libexecutorch.so` 8.6 MB（9,057,072 B，ExecuTorch 1.5.1，内置 XNNPACK）、MNN 3.6.2 prebuilt 7 个 `.so`（`libllm.so` + 6 个 `libMNN*.so`）合计约 8.2 MB、`libfern_llama.so` 6.0 MB、`libtensorflowlite_jni.so` 4.3 MB（4,475,248 B，LiteRT 1.4.2）、`libc++_shared.so` 1.2 MB（1,292,896 B）、`libfbjni.so` 0.17 MB（177,000 B）、`libonnxruntime4j_jni.so` 0.08 MB（82,056 B）、`libfern_mnn_jni.so` 0.05 MB、`libandroidx.graphics.path.so` 0.01 MB）。
`litertlm-android` 选用 0.19.1 而非更新的 0.20/0.21：后者的 class 文件是 Java 25（major 69），AGP 8.10.1 的 D8 无法脱糖；0.19.1 为 Java 21，可直接打包。其元数据由 Kotlin 2.4 编译，故 `app/build.gradle.kts` 加了 `-Xskip-metadata-version-check` 并把传递依赖 `kotlin-reflect` 对齐到项目版本 2.2.21。LiteRT 选用 `com.google.ai.edge.litert:litert:1.4.2` 而非 2.5.0：1.4.2 的 `litert-api` POM 无额外传递依赖且 class 为 Java 8（minSdk 21），2.5.0 会引入 lifecycle 2.10.0 / guava / kotlinx-coroutines-guava 等依赖；两者原生库均只打包 `arm64-v8a`。ExecuTorch 选用 `org.pytorch:executorch-android:1.5.1`（Maven Central 当前最新）：AAR 7.6 MB，class 为 Java 11、minSdk 23，JNI 只含 `arm64-v8a`（9,057,072 B）与 `x86_64`，`libexecutorch.so` 已静态内置 XNNPACK 后端（无需额外 delegate 库）；传递依赖 `fbjni:0.7.0`（带 `libfbjni.so` 与 `libc++_shared.so`）与 `nativeloader:0.10.5`。fbjni AAR 自带的 `libc++_shared.so` 未进入最终 APK——实测 APK 内 `libc++_shared.so`（1,292,896 B）SHA-256 与 NDK 27 自带库 strip 后一致，不影响既有 llama.cpp / sherpa-onnx / ncnn 原生库。ONNX Runtime 选用 `com.microsoft.onnxruntime:onnxruntime-android:1.20.0`：POM 无传递依赖，class 文件为 Java 8（major 52），AAR 27.8 MB（含 4 个 ABI），仅打包 arm64-v8a 时新增 `libonnxruntime.so`（strip 后 17,571,152 B，ELF LOAD 段 16 KB 页对齐 `0x4000`）与 `libonnxruntime4j_jni.so`（strip 后 82,056 B），APK 体积由 137,824,304 B 增至 155,404,496 B（+17,580,192 B）；未选更新的 1.28/1.32（AAR 45.6 / 59.2 MB，体积增长过大）。

### 第三方源码与 MNN 预编译库

`third_party/llama.cpp`、`third_party/sherpa-onnx` 已写入 `.gitignore`，克隆仓库后重建 native 库前需按下表把源码放到对应目录（版本为验证时的 commit）：

| 目录 | 仓库 | commit |
| --- | --- | --- |
| `third_party/llama.cpp` | https://github.com/ggml-org/llama.cpp | `0e66cad`（2026-12-17） |
| `third_party/sherpa-onnx` | https://github.com/k2-fsa/sherpa-onnx | `f33ae9e`（2026-12-18） |

```powershell
git clone --depth 1 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
git clone --depth 1 https://github.com/k2-fsa/sherpa-onnx third_party/sherpa-onnx
```

MNN 不克隆源码：公共头文件（`third_party/mnn/include/`，取自 tag `3.6.2` 的 `include/MNN/**` 与 `transformers/llm/engine/include/llm/**`）与官方 Android prebuilt（`app/src/main/jniLibs/arm64-v8a/libllm.so`、`libMNN*.so`，来自 GitHub release `mnn_3.6.2_android_armv7_armv8_cpu_opencl_vulkan.zip` 的 `arm64-v8a/`）均已随仓库提交，克隆后可直接构建 APK。`libc++_shared.so` 使用 NDK 自带版本（未用 MNN zip 里的同名文件）。

ncnn 同样不克隆源码：`third_party/ncnn/` 已入库（36 个文件，约 18.6 MB），包含 `include/ncnn/**` 头文件与 `lib/arm64-v8a/` 下的官方静态库——`libncnn.a`（11.5 MB）、`libglslang.a`（6.6 MB）、`libglslang-default-resource-limits.a`（52.7 KB）以及 `libSPIRV.a` / `libOSDependent.a` / `libMachineIndependent.a` / `libGenericCodeGen.a`（后四者为 1,348 B 空桩），来自 GitHub release `20261020` 的 `ncnn-20261020-android-vulkan.zip`（`arm64-v8a/`）。CMake 目标 `fern_ncnn_jni` 以 `--start-group ... --end-group` 将上述静态库全部链入 `libfern_ncnn_jni.so`，并链接 `-fopenmp -static-openmp android log jnigraphics dl`。两个构建要点：

- ncnn 20261020 prebuilt 用比 NDK 27 更新的 libc++ 构建，glslang 引用了 NDK 27 `libc++_shared.so` 未导出的 `std::__ndk1::__hash_memory(const void*, size_t)`；`ncnn_jni.cpp` 内补了一个隐藏可见性的 FNV-1a 64-bit 兼容符号 `_ZNSt6__ndk113__hash_memoryEPKvm` 解决链接。
- `ncnn::Extractor` 是一次性的：每个 tile 必须 `net.create_extractor()` 新建，复用会让后续 tile 返回首个 tile 的结果/尺寸（多 tile 时直接报「输出尺寸异常」）。

ncnn prebuilt 下载 URL（本机验证时 GitHub release 直连缓慢，经 Chenc 代理下载）：`https://github.com/Tencent/ncnn/releases/download/20261020/ncnn-20261020-android-vulkan.zip`。

### 重新构建 sherpa-onnx JNI

`libsherpa-onnx-jni.so` 是预编译产物（`app/src/main/jniLibs/arm64-v8a/`，已随仓库提交，克隆后可直接构建 APK），只有修改 sherpa-onnx 或更换 onnxruntime 时才需要重建：

```powershell
pwsh -File scripts\build-sherpa-android.ps1 -Configure   # 首次或清理后
pwsh -File scripts\build-sherpa-android.ps1              # 增量编译、安装并 llvm-strip
```

要点（脚本内已固化）：

- 必须使用 **CMake ≥ 3.24**（kaldifst 的 `$<LINK_LIBRARY:WHOLE_ARCHIVE>`）；便携版 CMake 路径不能含空格；ninja 用 SDK 里的 `cmake/3.22.1/bin/ninja.exe`。
- onnxruntime 静态库放在 `third_party/sherpa-onnx/build-android-arm64-v8a/1.28.2-static/{lib,include}`，通过 `SHERPA_ONNXRUNTIME_LIB_DIR` / `SHERPA_ONNXRUNTIME_INCLUDE_DIR` 与 `SHERPA_ONNX_USE_PRE_INSTALLED_ONNXRUNTIME_IF_AVAILABLE=ON` 传入。
- FetchContent 的 12 个依赖包需预先放在 `third_party/sherpa-onnx-build/android-arm64-v8a/`（Windows 上 CMake 内置下载会得到 0 字节文件）。
- `BUILD_SHARED_LIBS=OFF` → 单个 `libsherpa-onnx-jni.so` 静态包含 core 与 onnxruntime；**未 strip 时约 860 MB，strip 后约 25 MB**（`llvm-strip --strip-unneeded`）。

## 验收路径（真机）

1. `adb install -r app\build\outputs\apk\debug\app-debug.apk`
2. **导入 → 识别 → 加载 → 对话**：模型库 →「选择文件并识别」→ 选一个 `.gguf` → 识别卡片显示 `GGUF · A 级置信度 · 量化类型 Q4_K_M · ctx …` →「开始对话」→ 等待加载 → 提问 → 流式回复与 tok/s 统计。
3. **内置下载 → 对话**：模型库选 Qwen3-0.6B（默认 ModelScope，可切 HF 镜像）→ 下载（可暂停/继续）→ 已安装 →「对话」。
4. **LiteRT-LM → 对话**：模型库选「Qwen3-0.6B · LiteRT-LM」（HF 镜像，327.6 MB）→ 下载 → 已安装卡片点「对话」→ 标题下显示 `LiteRT-LM · 4 线程 · max tokens 2048` → 提问 → 流式回复，多轮追问、清空、停止生成、在标题处与 GGUF 模型互切均可用。
4b. **MNN → 对话**：模型库选「Qwen3-0.6B · MNN」（ModelScope，399.5 MB 目录模型）→ 下载（5 个文件）→ 已安装卡片点「对话」→ 标题下显示 `MNN · 4 线程 · max tokens 1024` → 提问 → 流式回复（约 90 tok/s），多轮追问、清空、停止生成后再追问、卸载/重新加载、与 GGUF / LiteRT-LM 互切均可用。
4c. **ncnn → 图像超分**：模型库选「Real-ESRGAN x4plus anime · ncnn」（HF 镜像，17.1 MB，`.param` + `.bin` 两个文件）→ 下载 → 已安装卡片点「超分」→ 模型与引擎卡片显示 `已加载` 与 `ncnn 1.0.20261020 · Vulkan · Adreno (TM) 830 · 加载 N ms` → 「选择图片」从 Photo Picker 选图（> 1024 px 会提示已等比缩小）→「开始超分」→ 结果卡片显示输出尺寸、`N ms · K 块（NxM，每块 256px） · Vulkan GPU` →「保存到相册」提示 `Pictures/Fern/fern_upscale_*.png`；关闭「GPU 加速（Vulkan）」开关后重新加载变为 `CPU · 6 线程`；处理中可点「停止」；从模型库导入同名 `.param` + `.bin` 会自动配对为 `xxx（ncnn 超分）` 并带「超分 / 开始超分」入口；离开页面再进入会重新加载模型。
4d. **TFLite / LiteRT → 图像分类**：模型库选「MobileNetV4 Conv Small · LiteRT」（HF 镜像，14.4 MB，`.tflite` + `imagenet_classes.txt` 两个文件）→ 下载 → 已安装卡片点「分类」→ 模型与引擎卡片显示 `已加载`、`LiteRT 1.4.2 · CPU/XNNPACK · 4 线程 · 输入 1×224×224×3（NHWC）· 输出 1×1000 · 加载 N ms` 与 `类别标签：imagenet_classes.txt（1000 类）` →「选择图片」从 Photo Picker 选一张狗的照片 →「开始分类」→ 结果卡片显示 Top-1 标签与置信度、Top-5 概率条及 `推理 N ms（预处理 N ms）· 输入 224×224 float32 NHWC`（2026-12-18 真机选金毛照片得到 `golden retriever 66.4%`）；从模型库导入任意单个 `.tflite` 会识别为 TFLITE 并带「开始分类」入口，无标签文件时结果回退为「类别 #n」；离开页面再进入会重新加载模型。
4e. **ExecuTorch → 图像分类**：模型库选「EfficientNetV2-S · ExecuTorch」（HF 镜像，32.0 MB，`xnnpack/efficientnet_v2_s_xnnpack_int8.pte` + 共享标签 `imagenet_classes.txt`）→ 下载 → 已安装卡片点「分类」→ 模型与引擎卡片显示 `已加载`、`ExecuTorch 1.5.1 · XNNPACK（CPU） · 输入 1×3×384×384（NCHW）· 输出 1×1000 · 加载 N ms` 与 `类别标签：imagenet_classes.txt（1000 类）` → 选同一张金毛照片 →「开始分类」→ 结果卡片 Top-1 `golden retriever`（实测 78.3%）、Top-5 及 `推理 77 ms（预处理 34 ms）· 输入 384×384 float32 NCHW`；分类页模型胶囊可在 MobileNetV4 与 EfficientNetV2-S 间互切（切换时另一引擎自动卸载）；从模型库导入任意带 `ET12` 标识的 `.pte` 会识别为 B 级 `FlatBuffer 标识 ET12 @ offset 4` 并带「开始分类」入口（无标签显示「类别 #n」）；从某个模型卡片点「分类」进入时页面自动选中该模型。
4f. **LiteRT → 目标检测**：模型库选「EfficientDet-Lite0 · LiteRT」（HF 镜像，4.3 MB，单文件 `.tflite`）→ 下载 → 已安装卡片点「检测」（分类页的 `.tflite` 模型也会多一个「检测」按钮）→ 检测页显示 `已加载`、`LiteRT 1.4.2 · 输入 [1,320,320,3]（UINT8）· 候选框 25 · 加载 N ms` 与标签来源行 →「选择图片」→「开始检测」→ 预览图叠加检测框与标签，结果卡显示 `高于阈值的 N 个目标（模型返回 25 个候选框）` 与每项分数、`推理 N ms（预处理 N ms）· 输入 320×320 uint8 NHWC · NMS IoU 0.45（合并 N 个重复框）`；拖动阈值滑杆只改变显示的目标数量；离开页面再进入会重新加载模型，导入单个含 `TFLite_Detection_PostProcess` 的 `.tflite` 也会出现「开始检测」入口。
4h. **目标检测补强（NMS / 保存标注图 / 自定义 labels.txt）**：在 4f 的结果卡点「保存标注图到相册」→ 提示 `已保存到相册：Pictures/Fern/fern_detect_<ts>.png（含 N 个检测框）`，相册中可见带框与 `类别 置信度%` 标签的标注图（与预览解码图同分辨率，最长边 ≤ 1024 px；Android 10+ 写入 `Pictures/Fern/` 无需存储权限；阈值下 0 个目标时按钮禁用并提示调低阈值）；在检测页模型卡点「导入 labels.txt」→ 系统文件选择器选一个每行一个类别名的 UTF-8 文本 → 模型目录写入 `labels.txt` 并自动重载，标签行变为 `类别标签：自定义 labels.txt（N 类，按行对应输出下标）`，重新检测后类别名按行替换；点「恢复默认标签」→ 删除 `labels.txt` 并重载，标签行回到 `内置 COCO 90 类`；导入空文件 / 超过 1000 行 / 超过 256 KB 的文件会显示 `导入标签失败：…` 且不影响现有标签。
4i. **ONNX Runtime → 图像分类**：模型库选「MobileNetV2 · ONNX」（HF 镜像，13.4 MB，`mobilenet_v2_Opset17.onnx` + 共享 `imagenet_classes.txt`）→ 下载 → 已安装卡片点「分类」→ 模型与引擎卡片显示 `已加载`、`ONNX Runtime 1.20.0 · CPU · 4 线程 · 输入 1×3×224×224（NCHW）· 输出 1×1000 · 加载 N ms` 与 `类别标签：imagenet_classes.txt（1000 类）` → 选一张狗的照片 →「开始分类」→ 结果卡片 Top-1 `golden retriever`（2026-12-19 真机实测 30.2%）、Top-5 及 `推理 N ms（预处理 N ms）· 输入 224×224 float32 NCHW · softmax over 1000 类 · 标签 imagenet_classes.txt`；分类页模型胶囊可在 `.tflite` / `.pte` / `.onnx` 分类模型间互切（切换时前一引擎自动卸载，切回 ONNX 可重新加载）；从模型库导入单个 `.onnx`（单输入单输出 float32，NCHW 或 NHWC、允许动态 batch/边长）会识别为 ONNX 并带「开始分类」入口（无标签文件时显示「类别 #n」），结构不符（如通道数不为 3）时显示 `ONNX Runtime 模型加载失败：…` 内联错误；离开页面再进入会重新加载模型。
4g. **LiteRT → 图像分割**：模型库选「MediaPipe Selfie · LiteRT」（HF 镜像，15.6 MB，单文件 `selfie_multiclass.tflite`）→ 下载 → 已安装卡片点「分割」→ 分割页显示 `已加载`、`LiteRT 1.4.2 · CPU/XNNPACK · 输入 1×256×256×3（float32 NHWC）· 输出 1×256×256×6 · 6 类 · 加载 N ms` 与 `类别：内置 6 类（背景 / 头发 / 身体皮肤 / 面部皮肤 / 衣服 / 其他配饰）· 逐像素 argmax` →「选择图片」从 Photo Picker 选一张人像图 →「开始分割」→ 预览图叠加半透明彩色掩码（头发红 / 面部皮肤黄 / 身体皮肤橙 / 衣服蓝 / 背景无色），结果卡显示主类 Pill、`人物主体（非背景区域）占画面 N%，共 6 类逐像素分类`、按占比降序的 6 类色块图例与百分比及 `推理 N ms（预处理 N ms）· 输入 256×256 float32 NHWC · 掩码 256×256×6 · LiteRT 1.4.2 · CPU/XNNPACK`；离开页面再进入会重新加载模型；从模型库导入单个 `.tflite` 后，分割页模型胶囊可在内置模型与导入模型间切换，结构不符（如 uint8 输入、多输出检测模型）时显示明确的加载错误而不崩溃；未安装模型时分割页提供「去模型库下载」按钮。
5. **语音**：模型库下载 SenseVoice-Small 与 VITS-zh-ll → 首页点「语音工具」等模型加载 → 授权麦克风 → 录音 → 识别结果卡片；输入文本 → 合成并播放。
6. **设置**：查看 SoC / 指令集 / 内存 / 推荐线程数 / 开源许可。

> realme RMX5010（ColorOS）上 `adb install -r` 会被系统安装向导拦截，改用 `adb push app-debug.apk /data/local/tmp/fern.apk` + `adb shell pm install -r /data/local/tmp/fern.apk` 可直接安装；`pm grant` 授予 `RECORD_AUDIO` 会被 ColorOS 拒绝，需在录音时点系统弹窗「使用时允许」。

### 真机实测记录（2026-12-18 ~ 12-19 · realme RMX5010 · Android 16 / API 36 · SM8750 · 14.75 GB RAM）

| 项目 | 实测结果 |
| --- | --- |
| 首页 / 设置页 | 显示 RMX5010 · SM8750 · Android 16 · 8 核 4.32 GHz · dotprod / i8mm / bf16 ✓ · llama.cpp `1.2.0-dev` 加载成功 |
| 本地导入 → 识别 | `adb push` 的 Qwen3-0.6B GGUF（396,705,472 B）经系统文件选择器导入 → 识别为 `GGUF v3 · qwen3 · ctx 40960`（A 级，张量 310、KV 32、嵌入 1024、28 层、Tokenizer gpt2）→ 登记 |
| 对话（GGUF / llama.cpp） | 加载 225–763 ms（4 线程，ctx 4096）；`What is 7 plus 8? One sentence.` → 回复「7加8等于15。」，生成 11 tokens · **44.9 tok/s** · 预填充 0.58 s（78 tokens）；思考标签不出现在气泡中 |
| 内置下载 · ModelScope | Qwen3-0.6B Q4_K_M（378.3 MB）约 22 秒下完（约 11–17 MB/s，带暂停/进度），完成后卡片显示「已安装到本机」并可直接对话 |
| 内置下载 · HF 镜像 | VITS-zh-ll 7 个文件（116.1 MB）与 SenseVoice-Small 2 个文件（228.5 MB）均下载成功，落盘字节数与远端一致（`model.int8.onnx` 239,233,841 B、`tokens.txt` 315,894 B） |
| 语音合成（VITS） | 文本「你好，我是 Fern，一个运行在手机本地的 AI 助手。」→ 3.41 秒音频、16 kHz、合成耗时 1.19 秒，应用内 `MediaPlayer` 播放正常（词典对 `Fern`、`AI` 报 OOV 属正常忽略） |
| 语音识别（SenseVoice） | 录音 → 解码 → 转写全链路无崩溃，3.8 秒音频识别耗时 0.08 秒；元信息正确显示「语种 未知 · 情绪 未知 · 事件 无事件」。自动化只能录到扬声器回放且被系统回声消除削弱，真实识别效果需真人说话验证 |
| 内置下载 · LiteRT-LM（HF 镜像） | 「Qwen3-0.6B · LiteRT-LM」（327.6 MB）约 55 秒下完（约 6 MB/s），落盘 343,490,560 B 与远端一致；卡片带 `LITERTLM` 标签与「对话」按钮 |
| 对话（LiteRT-LM / litertlm-android 0.19.1） | 加载成功，标题下显示 `LiteRT-LM · 4 线程 · max tokens 2048`；`Tell me a fun fact about the ocean.` → 中文回复，生成 39 tokens · **29.1 tok/s** · 预填充 0.89 s（77 tokens）；多轮追问（先告知名字再问「What is my name?」→「您的名字是Doro。」）上下文保持；「清空」后重新开始正常 |
| 停止生成 / 取消后恢复（LiteRT-LM） | 生成中点「停止」→ 保留已输出半截回复并收尾；SDK 会话被取消后不可复用，应用自动重建会话并把已完成轮次 + 半截回复作为初始历史，随后追问仍能答出「Doro」（输入 162 tokens） |
| 内置下载 · MNN（ModelScope） | 「Qwen3-0.6B · MNN」（399.5 MB，5 个文件）约 45 秒下完（峰值约 10.8 MB/s），落盘 `llm.mnn.weight` 413,503,970 B、`tokenizer.mtok` 4,111,426 B 等均与远端一致；卡片带 `MNN` 标签与「对话」按钮 |
| 对话（MNN / libllm 3.6.2） | 加载 466 ms，标题下显示 `MNN · 4 线程 · max tokens 1024`；`Tell me a fun fact about the ocean.` → 英文回复（无 `<think>` 段），生成 83 tokens · **90.6 tok/s** · 预填充 0.22 s（76 tokens）；多轮「My name is Doro.」→「What is my name?」→「我的名字是 Doro。」（输入 213 tokens）；清空后恢复欢迎语正常 |
| 停止生成 / 取消后恢复（MNN） | 长文生成中 1.8 秒点「停止」→ 保留半截回复（32 tokens，`status=3 cancelled=1`）；随后追问「What is 2 + 2?」→ 正常回答「2加2等于4。」（7 tokens · 89.7 tok/s，输入 534 tokens），无需重建会话 |
| 模型互切（同会话） | 对话页标题下拉：LiteRT-LM → GGUF Qwen3-0.6B 加载成功并正常回复（17 tokens · 46.4 tok/s）；再切回 LiteRT-LM 正常回复「2 + 2 = 4.」（8 tokens · 33.5 tok/s）；MNN ↔ LiteRT-LM 往复切换并继续对话均正常，卸载 / 重新加载 MNN 正常，各引擎先后卸载/加载无冲突 |
| 删除模型 | 已安装卡片「删除」→ 确认弹窗 → 目录与索引记录同步移除 |
| 内置下载 · ncnn（HF 镜像） | 「Real-ESRGAN x4plus anime · ncnn」（17.1 MB，2 个文件）约 8 秒下完，落盘 `RealESRGAN_x4plus_anime_6B.param` 43,719 B、`.bin` 17,871,500 B 与远端一致；卡片变「已安装到本机」并带「超分」按钮 |
| 图像超分（ncnn / Vulkan） | 加载约 1.1–1.5 s，日志 `probe_gpu: Adreno (TM) 830 (count=1)`、`loaded ... backend=vulkan`，UI 显示 `ncnn 1.0.20261020 · Vulkan · Adreno (TM) 830 · 加载 1469 ms`；256×256 → 1024×1024 单 tile Vulkan 1202 ms（首次 1694 ms）；1024×1024 → 4096×4096 共 16 块（4×4，每块 256px）17,137 ms，进度卡实时显示 `正在超分… 9/16 块`；保存 PNG 1024×1024（507,150 B）与 4096×4096（6,128,100 B），抽检四角颜色与通道顺序正确，tile 接缝（x=1023→1024、y=1023→1024）像素连续无色差 |
| 图像超分 · 停止 / CPU 回退 | 处理中点「停止」→ 显示「已取消本次超分」，按钮恢复可用、可重新开始；关闭「GPU 加速（Vulkan）」后加载 `backend=cpu` 33 ms，UI 显示 `CPU · 6 线程`，128×128 → 512×512 单 tile 404 ms，结果正确 |
| ncnn 本地导入配对 | 通过系统文件选择器先后导入同名 `fernpair.param` 与 `fernpair.bin`：单个文件仅保存并提示需配对 `.bin`/`.param`；配对后索引合并为一条 `import-ncnn-fernpair`（UPSCALE，17.1 MB），卡片与导入结果均出现「超分 / 开始超分」，从导入模型进入超分页 Vulkan 加载成功（1107 ms） |
| 页面生命周期 / 设置页 | 离开超分页再进入会卸载并重新加载模型（日志 `loaded id` 递增，重新加载 1165 ms）；设置页「推理引擎」卡片显示 `libfern_ncnn_jni.so · 静态链接 ncnn 1.0.20261020 + glslang · Vulkan/CPU 图像超分` |
| 内置下载 · TFLite（HF 镜像） | 「MobileNetV4 Conv Small · LiteRT」（14.4 MB，2 个文件）从 hf-mirror 下载成功，落盘 `mobilenetv4_conv_small.e2400_r224_in1k_float32.tflite` 15,079,718 B + `imagenet_classes.txt` 10,472 B，索引记录 15,090,190 B；卡片变「已安装到本机」并带「分类」按钮 |
| 图像分类（TFLite / LiteRT 1.4.2） | 加载成功（38 ms；离开重进 8–18 ms），UI 显示 `CPU/XNNPACK · 4 线程 · 输入 1×224×224×3 · 输出 1×1000` 与 `imagenet_classes.txt（1000 类）`；选金毛寻回犬照片（533×800）→ 推理 5–9 ms、预处理 10–25 ms → Top-1 `golden retriever 66.4%`，Top-5 依次 `Labrador retriever 2.8%`、`chow 2.2%`、`ice bear 2.1%`、`teddy 1.3%` |
| TFLite 本地导入 | 通过系统文件选择器导入单个 `fern_tflite_test.tflite`（15,079,718 B）：识别为 `TFLite / LiteRT`（B 级，`FlatBuffer 标识 TFL3 @ offset 4`），登记为 `CLASSIFY` 并出现「开始分类」按钮；分类页模型胶囊可切换「fern_tflite_test.tflite / MobileNetV4」，无标签文件时提示并显示 `类别 #208`（对应 ImageNet 索引 207 golden retriever，显示为索引 +1）/ Top-1 66.4%，推理 9 ms；UI「删除」后模型文件与索引记录同步移除 |
| 页面生命周期 / 设置页（TFLite） | 首页快捷入口变为 2×2 卡片（开始对话 / 语音工具 / 图像超分 / 图像分类），Hero 显示「已安装 7 个模型 · 可对话 3 · 语音 2 · 超分 1 · 分类 1 · 格式识别 8」；设置页「推理引擎」新增 `LiteRT（TFLite） · litert 1.4.2 · libtensorflowlite_jni.so · CPU/XNNPACK 图像分类` |
| 内置下载 · ExecuTorch（HF 镜像） | 「EfficientNetV2-S · ExecuTorch」（32.0 MB，2 个文件）从 hf-mirror 下载成功（约 2 秒完成），落盘 `xnnpack/efficientnet_v2_s_xnnpack_int8.pte` 33,572,128 B + `imagenet_classes.txt` 10,472 B；卡片变「已安装到本机」并带 `PTE` 标签与「分类」按钮 |
| 图像分类（ExecuTorch 1.5.1 / XNNPACK） | 加载成功（首次约 22 ms，重进 35 ms），UI 显示 `ExecuTorch 1.5.1 · XNNPACK（CPU） · 输入 1×3×384×384（NCHW）· 输出 1×1000 · 加载 35 ms` 与 `类别标签：imagenet_classes.txt（1000 类）`；选金毛寻回犬照片（533×800）→ 预处理 34 ms、推理 77 ms（另一次预处理 4 ms / 推理 38 ms）→ Top-1 `golden retriever 78.3%`，Top-5 依次 `Labrador retriever 1.3%`、`tennis ball 0.5%`、`kuvasz 0.3%`、`chow 0.2%` |
| 双引擎切换 / 回归（TFLite） | 在分类页点胶囊切回 MobileNetV4：`LiteRT 1.4.2 · CPU/XNNPACK · 4 线程 · 输入 1×224×224×3（NHWC）· 输出 1×1000 · 加载 24 ms`，同一张金毛照片结果仍为 `golden retriever 66.4%`（4 ms / 预热 23 ms），说明 ExecuTorch 依赖引入与 `libc++_shared.so` 覆盖未破坏 LiteRT 路径 |
| ExecuTorch 本地导入 | 通过系统文件选择器导入单个 `fern_executorch_test.pte`（33,572,128 B）：识别为 `ExecuTorch / B · 文件头特征 / FlatBuffer 标识 ET12 @ offset 4`，目标引擎 `ExecuTorch 1.5.1（XNNPACK）`，容器 `FlatBuffer (ET12)`，登记为 `CLASSIFY` 并出现「开始分类」按钮；分类页胶囊切换 `fern_executorch_test.pte / EfficientNetV2-S · ExecuTorch`，从模型库该模型「分类」进入时自动选中导入模型，无标签文件时显示 `类别 #208`（ImageNet 索引 207 = golden retriever）/ 78.3%，推理 78 ms；UI「删除」后模型文件与索引记录同步移除（`imports/` 为空，records 回到 8 条） |
| 页面生命周期 / 设置页（ExecuTorch） | 首页 Hero 显示「已安装 8 个模型 · 可对话 3 · 语音 2 · 超分 1 · 分类 2 · 格式识别 8」，分类快捷卡片显示 `EfficientNetV2-S · ExecuTorch 已就绪`；设置页「推理引擎」新增 `ExecuTorch · executorch-android 1.5.1 · libexecutorch.so（含 XNNPACK）+ libfbjni.so · CPU 图像分类`；APK 共 17 个 arm64-v8a 原生库，`libc++_shared.so` 仍为 NDK 27 版本 |
| 内置下载 · 检测（HF 镜像） | 「EfficientDet-Lite0 · LiteRT」（4.3 MB，单文件）从 hf-mirror 下载成功，落盘 `efficientdet_lite0_detection.tflite` 4,561,184 B；卡片变「已安装到本机」并带「检测」按钮（注：首次下载时手机 Wi-Fi 掉线导致 DNS 解析失败，提示 `Unable to resolve host "hf-mirror.com"`，重连后点「重试」续传成功） |
| 目标检测（LiteRT 1.4.2 / CPU XNNPACK） | 加载成功（首次 50 ms，重进 9–23 ms），UI 显示 `LiteRT 1.4.2 · CPU/XNNPACK · 输入 1×320×320×3（uint8）· 候选框 25 · 加载 50 ms` 与 `类别标签：内置 COCO 90 类（输出下标 = labelmap id - 1）`；选相册里的狗照片（191×240）→「开始检测」→ 推理 16 ms（预处理 37 ms）→ 1 个目标 `dog 58%`（框 99% × 90%），预览图叠加检测框与 `dog 58%` 标签；阈值滑杆拖到 81% →「0 个目标（当前阈值下没有检测到目标）」，拖到 18% → 2 个目标（`dog 58%` + `keyboard 27%`），滑杆只影响显示不重推理 |
| 检测本地导入 / 模型切换 | 通过系统文件选择器导入单个 `efficientdet_lite0_detection.tflite`（4.3 MB）：识别为 `TFLite / LiteRT`（B 级，`FlatBuffer 标识 TFL3 @ offset 4`），登记为 CLASSIFY，导入结果卡与已安装卡片均出现「开始检测 / 检测」入口；从结果卡进入检测页自动选中导入模型，模型胶囊可在「EfficientDet-Lite0 · LiteRT」与导入模型间互切（切回内置加载 9 ms）；导入模型推理 18 ms（预处理 19 ms）→ 2 个目标 `dog 58%`、`keyboard 27%`；UI「删除」后提示 `已删除「efficientdet_lite0_detection.tflite」`，`imports/` 为空、已安装回到 1 条 |
| 页面入口 / 取消 / 设置页（检测） | 首页「目标检测」全宽快捷卡片显示 `EfficientDet-Lite0 · LiteRT 已就绪`，Hero 显示「已安装 1 个模型 · 可对话 0 · 语音 0 · 超分 0 · 分类 0 · 检测 1 · 格式识别 8」；从已安装卡片「检测」、首页卡片、导入结果卡「开始检测」三个入口进入均正常，离开再进入会重新加载模型；设置页「推理引擎」LiteRT 行显示 `litert 1.4.2 · libtensorflowlite_jni.so · 图像分类 + 目标检测（CPU/XNNPACK）`；首次冷启动曾因 `FernViewModelFactory` 缺少 `DetectionViewModel` 分支崩溃（`IllegalArgumentException: Unknown ViewModel class`），补齐后启动、进入检测页与多次切换均无 crash |
| 目标检测 · NMS 合并（回归） | 选相册里的金毛照片 `fern_dog.jpg`（533×800）回归：加载 25 ms，推理 16 ms（预处理 46 ms）→ 应用层 NMS IoU 0.45 合并 4 个重复框 → 阈值 35% 下显示 `1 个目标`（模型返回 25 个候选框）：`dog 85%`（框 78% × 65%），预览图只画一个 `dog 85%` 框（青色 `#00838F`，类别下标 17 % 6 = 5）；结果卡 footer 显示 `NMS IoU 0.45（合并 4 个重复框）`（自定义标签下再次检测：推理 22 ms、预处理 20 ms，同样合并 4 个重复框）；NMS 的 IoU 计算、类别无关/类别敏感合并、maxResults 截断与 `nmsDropped` 统计另由 `DetectionPostprocessTest` 的 `iou_computes_overlap_and_handles_degenerate_cases` / `nms_keeps_top_scoring_boxes_and_suppresses_overlaps` / `pickDetailed_merges_duplicate_boxes_and_reports_dropped` 覆盖 |
| 目标检测 · 保存标注图到相册 | 点「保存标注图到相册」→ 提示 `已保存到相册：Pictures/Fern/fern_detect_1797608405979.png（含 1 个检测框）`，落盘 615,117 B PNG（533×800），拉回查看框线与左上角标签底色一致、`dog 85%` 文字完整无裁切且框位于犬身范围内；自定义标签下再次保存得到 `fern_detect_1797608531946.png`（615,156 B），标签变为 `小狗 85%`；超分页经共用 `GallerySaver` 保存回归 `fern_upscale_1797608702944.png`（6,458,228 B，2132×3200，9226 ms / 12 块 Vulkan GPU）提示与落盘均正常（验证后删除临时下载的 Real-ESRGAN 模型，恢复 2 个已安装模型） |
| 目标检测 · 自定义 labels.txt | 准备 90 行测试标签（第 1 行 `人物`、第 18 行 `小狗`、第 77 行 `键盘`，其余 `class_<i>`）经检测页「导入 labels.txt」→ 系统文件选择器选中 `fern_labels_test.txt`（885 B）→ 模型目录写入规范化 `labels.txt`（794 B）并自动重载：标签行显示 `类别标签：自定义 labels.txt（90 类，按行对应输出下标）`，绿色提示 `已导入自定义标签「fern_labels_test.txt」（90 类），已按新标签重新加载模型`，出现「恢复默认标签」按钮；重新检测同一张狗图 → 目标显示 `小狗 85%`，footer 末尾为 `标签 labels.txt`；点「恢复默认标签」→ 提示 `已删除自定义 labels.txt，恢复默认标签`、`labels.txt` 从设备目录删除、标签行回到 `内置 COCO 90 类（输出下标 = labelmap id - 1）`、「恢复默认标签」按钮消失；再导入仅含空行的文件 → 显示 `导入标签失败：labels.txt 为空或不含有效类别名（每行一个类别）`，模型保持已加载、标签仍为 COCO 90 类（测试文件已从设备清理） |
| 内置下载 · 分割（HF 镜像） | 「MediaPipe Selfie · LiteRT」（15.6 MB，单文件）从 hf-mirror 下载成功（约 2 秒），落盘 `selfie_multiclass.tflite` 16,371,837 B，SHA-256 `c6748b12…e07e0e0` 与 hf-mirror 一致；卡片变「已安装到本机」并带「分割 / TFLite / LiteRT / Selfie Multiclass · 6 类 / 15.6 MB / 内存 ≥ 4 GB」标签与「分割」按钮，已安装索引记录 `task=SEGMENT` / `formatId=tflite`；模型库标题 `内置可下载模型（12）`，下载源仅 HF 镜像（仓库 `litert-community/MediaPipe-Selfie-Segmentation`） |
| 图像分割（MediaPipe Selfie Multiclass / LiteRT 1.4.2） | 加载成功（首次 58 ms，离开重进 44 / 35 / 29 ms），UI 显示 `LiteRT 1.4.2 · CPU/XNNPACK · 输入 1×256×256×3（float32 NHWC）· 输出 1×256×256×6 · 6 类 · 加载 58 ms` 与 `类别：内置 6 类（背景 / 头发 / 身体皮肤 / 面部皮肤 / 衣服 / 其他配饰）· 逐像素 argmax`；选模型仓示例人像图（199×188）→「开始分割」→ 推理 91 ms（预处理 22 ms），占比 背景 50.0% / 衣服 24.7% / 面部皮肤 10.3% / 头发 8.8% / 身体皮肤 6.2% / 其他（配饰）0.0%，与 Python ai-edge-litert 2.5.0 参考结果完全一致；真机截图确认头顶红色头发、黄色面部、橙色颈胸皮肤、蓝色衣服、背景无色 |
| 分割 · 非人像图片 | 选金毛犬照片（533×800）：推理 104 ms（预处理 13 ms）→ 背景 90.6% / 衣服 5.1% / 其他（配饰）2.9% / 头发 1.0% / 身体皮肤 0.3% / 面部皮肤 0.1%（人物主体 9.4%；Selfie 模型对人像以外内容会产生零散误分类，属模型能力限制；人物主体 < 1% 时界面显示「画面几乎全是背景」提示） |
| 分割本地导入 / 模型切换 / 错误提示 | 通过系统文件选择器导入 `fern_efficientdet_test.tflite`（4.3 MB，EfficientDet-Lite0）：识别为 `TFLite / LiteRT`（B 级，`FlatBuffer 标识 TFL3 @ offset 4`），登记为 CLASSIFY，导入结果卡出现「分类 / 检测 / 分割」，已安装卡片出现「分类 / 检测 / 分割 / 删除」；从该卡片「分割」进入分割页，模型胶囊列出 `MediaPipe Selfie · LiteRT` 与该导入模型（导入模型被自动选中），加载失败并显示 `分割模型加载失败：图像分割仅支持 float32 输入的 .tflite 模型（当前输入类型 UINT8）`（不崩溃）；点胶囊切回 MediaPipe Selfie 后加载 35 ms；UI「删除」导入模型并确认后提示 `已删除「fern_efficientdet_test.tflite」`，`imports/` 为空、已安装回到 2 条、`installed.json` 仅剩 EfficientDet 与 MediaPipe Selfie |
| 页面入口 / 生命周期 / 设置页（分割） | 首页快捷入口为 2×2 卡片 + 两条全宽卡片（「目标检测」「图像分割」），分割卡片显示 `MediaPipe Selfie · LiteRT 已就绪`（未安装时显示 `下载 MediaPipe Selfie（约 15.6 MB），6 类人像区域着色`），Hero 显示「已安装 2 个模型 · 可对话 0 · 语音 0 · 超分 0 · 分类 0 · 检测 1 · 分割 1 · 格式识别 8」；从首页卡片、已安装卡片「分割」、导入结果卡「开始分割」三个入口进入均正常，离开再进入会卸载并重新加载模型；设置页「推理引擎」LiteRT 行显示 `litert 1.4.2 · libtensorflowlite_jni.so · 图像分类 + 目标检测 + 图像分割（CPU/XNNPACK）` |
| 内置下载 · ONNX 分类（HF 镜像） | 「MobileNetV2 · ONNX」（13.4 MB，2 个文件）从 hf-mirror 下载成功（约 5 秒），落盘 `mobilenet_v2_Opset17.onnx` 13,992,248 B + `imagenet_classes.txt` 10,472 B（与本地下载副本 SHA-256 `1acdc7323ff91c6e47866b8507af26514b1c2d94f765afc0d210277ea084eb47` 一致）；卡片带「分类 / ONNX」标签并变为「已安装到本机」，已安装索引记录 `task=CLASSIFY` / `formatId=onnx`；模型库标题 `内置可下载模型（13）`，下载源仅 HF 镜像（仓库 `onnxmodelzoo/mobilenet_v2_Opset17`） |
| 图像分类（ONNX Runtime 1.20.0 / MobileNetV2 Opset17） | 加载成功（首次 71 ms；与 TFLite 互切后重载 41 ms），UI 显示 `ONNX Runtime 1.20.0 · CPU · 4 线程 · 输入 1×3×224×224（NCHW）· 输出 1×1000 · 加载 71 ms` 与 `类别标签：imagenet_classes.txt（1000 类）`；选金毛照片 `fern_dog.jpg`（533×800）→ 推理 18 ms（预处理 12 ms；重进后 16 ms / 9 ms）→ Top-1 `golden retriever 30.2%`，Top-5 依次 `Labrador retriever 2.7%`、`kuvasz 1.6%`、`Pembroke 1.2%`、`chow 1.0%`，footer `推理 18 ms（预处理 12 ms）· 输入 224×224 float32 NCHW · softmax over 1000 类 · 标签 imagenet_classes.txt`；本地 Python onnxruntime 1.20.0 用 PIL 双线性拉伸 224×224 参考推理为 `golden retriever 60.2%`（Top-5 类别一致），端侧 Canvas 缩放滤波导致概率数值略低但 Top-1 相同 |
| 三引擎切换 / 回归（TFLite） | 临时下载 MobileNetV4 Conv Small · LiteRT 后在分类页胶囊 `MobileNetV2 · ONNX` → `MobileNetV4 Conv Small · LiteRT` 互切：TFLite 加载 35 ms，显示 `LiteRT 1.4.2 · CPU/XNNPACK · 4 线程 · 输入 1×224×224×3（NHWC）· 输出 1×1000`，同一张金毛照片结果 `golden retriever 74.7%`（推理 6 ms / 预处理 24 ms，Top-5 `chow 5.0%`、`Labrador retriever 2.9%`、`kuvasz 0.9%`、`cocker spaniel 0.7%`）；再切回 ONNX 重新加载 41 ms 并再次推理仍为 `golden retriever 30.2%`（16 ms / 9 ms），说明引入 `libonnxruntime.so` 未破坏 LiteRT 路径，ONNX 卸载后可重复加载 |
| ONNX 本地导入 / NHWC / 动态尺寸 / 错误提示 | 经系统文件选择器导入 3 个自制小模型（均识别为 `ONNX`，A 级 `protobuf 结构 + 扩展名`，目标引擎 `ONNX Runtime（Java）/ sherpa-onnx（JNI）`，登记为 `CLASSIFY`，卡片与导入结果出现「分类 / 开始分类」）：① `fern_onnx_nhwc.onnx`（152 B，输入 `images [1,224,224,3]` NHWC → 输出 `[1]`）→ 加载 7 ms，`输入 1×224×224×3（NHWC）· 输出 1`、无标签提示，推理 0 ms / 预处理 12 ms → `1 类 · 类别 #1 100.0%`，footer `输入 224×224 float32 NHWC · softmax over 1 类 · 无标签文件`；② `fern_onnx_dynamic.onnx`（174 B，输入 `[batch,3,height,width]` 动态 → 输出 `[batch,3,1,1]`）→ 加载 2 ms，`输入 1×3×224×224（NCHW）· 输出 1×3×1×1`，推理 0 ms / 预处理 2 ms → `3 类 · 类别 #1 38.8% / 类别 #2 33.4% / 类别 #3 27.8%`；③ `fern_onnx_bad_channels.onnx`（119 B，输入 `[1,1,224,224]`）→ 状态 `未加载`，内联错误 `ONNX Runtime 模型加载失败：ONNX 图像分类仅支持 3 通道 RGB 输入（NCHW [1,3,H,W] 或 NHWC [1,H,W,3]），当前输入形状 [1, 1, 224, 224]`，不崩溃；验证后逐个经 UI「删除」并确认，`imports/` 为空、`installed.json` 与模型目录回到 2 条（EfficientDet + MediaPipe Selfie），`/sdcard/Download` 测试模型已清理 |
| 页面入口 / 设置页（ONNX Runtime） | 首页 Hero 副标题更新为 `GGUF / LiteRT-LM / MNN 对话 · ONNX 语音 · ncnn 图像超分 · LiteRT / ExecuTorch / ONNX 分类 · EfficientDet 目标检测 · LiteRT 图像分割 · 8 种端侧模型格式识别`，图像分类卡片未安装时显示 `下载 TFLite / ExecuTorch / ONNX 分类模型`；分类页副标题显示 `TFLite / LiteRT、ExecuTorch 与 ONNX Runtime 三引擎离线分类 · 全流程本机推理不上传图片`，空状态提示列出 `MobileNetV2 · ONNX（约 14 MB）`；ONNX 模型加载页 footer 显示 `ONNX Runtime 1.20.0 · CPU · 4 线程`；设置页「推理引擎」新增 `ONNX Runtime · onnxruntime-android 1.20.0 · libonnxruntime.so + libonnxruntime4j_jni.so · CPU 图像分类`；APK 共 19 个 arm64-v8a 原生库（新增 `libonnxruntime.so` 17,571,152 B + `libonnxruntime4j_jni.so` 82,056 B；APK 155,404,496 B），`libc++_shared.so` 仍为 NDK 27 版本（1,292,896 B）；验证后删除临时模型，恢复 2 个已安装模型（Hero「已安装 2 个模型 · 可对话 0 · 语音 0 · 超分 0 · 分类 0 · 检测 1 · 分割 1 · 格式识别 8」） |


## 已知限制与后续

- 语音转写文本中的 sherpa 特殊标记（`<|zh|>`、`<|EMO_UNKNOWN|>` 等）已剥离；纯标点或空结果显示「（未识别到语音内容）」。
- 仅支持 `arm64-v8a` 真机（x86_64 模拟器会因 ABI 不匹配无法安装）；最低 Android 9（API 28）。
- 已在 realme RMX5010（Android 16 / API 36 / arm64-v8a）实机验收通过（见上节），45 项单元测试通过（ModelProbeTest 17 项 + ModelCatalogTest 5 项 + ClassifyPostprocessTest 3 项 + OnnxClassifyContractTest 4 项 + DetectionPostprocessTest 8 项 + DetectionAnnotatorTest 2 项 + SegmentationPostprocessTest 6 项）。
- `app/src/main/cpp/CMakeLists.txt` 为 Debug 构建强制追加 `-O3 -DNDEBUG`：CMake 默认 Debug 下 ggml 无优化（实测仅 1.4 tok/s），加后在真机达到 45 tok/s。若要进一步提速可开 `GGML_CPU_ALL_VARIANTS`（dotprod/i8mm 多版本动态 CPU 后端），当前 45 tok/s 已够用。
- ONNX 目前接入两条路径：语音（SenseVoice / VITS，`sherpa-onnx` JNI）与图像分类（`onnxruntime-android` 1.20.0 Java API，CPU EP）。图像分类仅支持单输入单输出、float32 的 4 维图像输入网络：输入须为 NCHW `[1,3,H,W]`（或动态 batch `[-1,3,H,W]`）或 NHWC `[1,H,W,3]`（或动态 batch），通道数必须为 3，H/W 从模型读取、动态维度回退 224×224（单边上限 4096，batch > 1 拒绝）；输出为任意秩 float32 张量（元素数即类别数 1..100000，动态 batch 如 `[-1,1000]` 按 1 归一化，其余维度必须为静态正值）；仅 CPU（IntraOp 线程 1..8、InterOp 1、OptLevel.ALL_OPT，未启用 XNNPACK/NNAPI/GPU EP），不加载量化（uint8 / int8）或 float16 模型，也不支持多输入/多输出或非图像 ONNX 任务；预处理固定为拉伸缩放到 H×W（Canvas 双线性）+ ImageNet mean/std 归一化（与 torchvision 的 `Resize(256)+CenterCrop(224)` 不同，实测内置 MobileNetV2 对金毛照片仍给出正确 Top-1）；标签查找模型目录及上一级目录的 `imagenet_classes.txt` / `labels.txt` / `classes.txt`（≤ 4 MB，每行一个类别，截断到类别数），缺失时显示「类别 #n」；本地导入单个 `.onnx` 一律登记为 CLASSIFY 并可在分类页试跑（内置语音 ONNX 模型不走导入）；`OrtEnvironment` 为进程级单例，卸载时只关闭 `OrtSession` 不关闭环境；当前只接单文件、无外置权重（`.onnx.data`）的模型。
- LiteRT（TFLite）分类路径目前只接 float32 NHWC 输入（`[1,H,W,3]`，H/W 从模型读取，内置 MobileNetV4 为 224×224）、float32 输出（秩 1~3）的单输出图像分类网络，仅 CPU/XNNPACK（未启用 NNAPI/GPU delegate），不加载量化（uint8/int8）模型，也不支持多输入/输出或分割等其他任务结构；输入预处理为拉伸缩放到 H×W（Canvas 双线性过滤，近似模型卡的 PIL BICUBIC），归一化固定 ImageNet mean/std；分类结果对输出做 softmax 后取 Top-5；标签读取模型同目录 `imagenet_classes.txt` / `labels.txt` / `classes.txt`（≤4 MB，每行一个类别），缺失时显示「类别 #n」；内置标签为英文 ImageNet-1k 类名；本地导入单个 `.tflite` 模型直接可用（无标签文件），`.task`（MediaPipe 任务包，ZIP 容器）目前不会被 `TFL3` 文件头识别；safetensors 仅提示转换。MNN 单文件导入仍只识别保存，只有内置下载的目录模型（`config.json` + `llm.mnn` + `llm.mnn.weight` + `tokenizer.mtok` + `llm_config.json`）可在对话页运行。
- 目标检测目前只接 EfficientDet-Lite0 这一种契约：模型必须自带 `TFLite_Detection_PostProcess` 后处理算子、输出 4 个张量（`[1,N,4]` boxes / `[1,N]` classes / `[1,N]` scores / `[1]` count，均为 float32）、输入为单张 NHWC 图像（H/W 从模型读取，内置 320×320）；输出张量在 FlatBuffer 里 shape 为空，需 `allocateTensors()` 之后才能读到尺寸；box 坐标按 `ymin,xmin,ymax,xmax` 归一化返回，代码裁剪到 0..1；类别下标等于 COCO labelmap 的 `id − 1`（官方 pbtxt 的 id 1..90 跳过 N/A 项），所以 `labels[index]` 才是类名，缺失标签时显示 `类别 #(index+1)`；仅 CPU/XNNPACK（未启用 GPU/NNAPI delegate）；模型内置的 `use_regular_nms=0` 已是类别无关 fast NMS，应用层仍固定再做一次类别无关贪心 NMS（IoU 0.45，不可调，阈值过滤在 NMS 之前，最多取 `candidateCount` 个）作为去重兜底，`nmsDropped` 只统计应用层合并掉的数量；阈值滑杆只影响显示、不改变推理结果；标签查找顺序为 模型目录/上一级目录的 `labels.txt`（检测页导入的自定义标签）→ `coco_labels.txt` → `classes.txt` → 内置 COCO 90 类；自定义标签仅通过检测页「导入 labels.txt」写入当前模型文件所在目录（本地导入的模型共用 `imports/labels.txt`），文件 ≤ 256 KB、有效 1..1000 行、按行对应输出下标（从 0 开始），规范化写回时保留行序并丢弃空行，类别不足时回退「类别 #n」，不校验行数与模型类别数是否一致；「恢复默认标签」直接删除该 `labels.txt` 并重载模型；保存标注图使用当前阈值过滤后的可见框，烧录到预览解码图（最长边 ≤ 1024 px）的副本上（不导出原分辨率原图，0 个目标时不可保存），框线与标签样式与预览页共用 `DetectionAnnotator`（6 色轮换、`类别 置信度%`），Android 10+ 经 MediaStore 写入 `Pictures/Fern/fern_detect_<ts>.png`、Android 9 写入应用专属外部图片目录并触发 MediaScanner（与超分页共用 `GallerySaver`）；本地导入的 `.tflite` 一律登记为 CLASSIFY，只有检测页的模型选择器会同时列出 `DETECT` 与 `.tflite` 分类模型供试跑。
- 图像分割目前只接单输入单输出、float32 的语义分割契约：模型输入须为 float32 NHWC `[1,H,W,3]`（H/W 从模型读取，内置 256×256），归一化固定为像素 / 255 到 [0,1]（MediaPipe ImageToTensor 约定；该模型若直接传 raw 0..255 会输出 NaN），输出须为与输入同高宽的 float32 `[1,H,W,C]` 逐像素 logits（C ∈ 2..64，内置 6 类，模型末尾无 softmax，由应用逐像素 argmax）；仅 CPU/XNNPACK（线程 `min(availableProcessors, 4)` 并限制在 1..8，未启用 GPU/NNAPI delegate）；类别名与配色内置在 `SegmentationPostprocess`（0 背景 = 蓝灰 `#90A4AE` 仅图例不着色，1 头发红 `#E53935` / 2 身体皮肤橙 `#FB8C00` / 3 面部皮肤黄 `#FFD600` / 4 衣服蓝 `#1E88E5` / 5 其他配饰紫 `#8E24AA`，OVERLAY_ALPHA 0.55，掩码按最近邻放大到预览尺寸），不读取外部标签/调色板文件，类别数非 6 的兼容模型仍可运行但超出 6 的类别名回退为「类别 #n」；本地导入的 `.tflite` 一律登记为 CLASSIFY，只有分割页的模型选择器会同时列出 `SEGMENT` 与 `.tflite` 分类模型供试跑，结构不符（如 uint8 输入、多输出检测模型）时给出明确加载错误；不支持 MediaPipe `.task` 打包格式与量化分割模型；模型针对人像训练，动物、风景等非人像图片可能被误分为其它类别（人物主体 < 1% 时提示几乎全是背景）；只展示占比、图例与掩码叠加，不导出掩码图或抠图结果。
- ExecuTorch 目前只接 EfficientNetV2-S 图像分类契约：要求 `Module.getMethods()` 含 `forward`，输入固定 float32 NCHW `[1,3,384,384]`、输出固定 1000 个 float32 logits（ExecuTorch Java API 不暴露输入/输出张量形状元数据，引擎无法像 TFLite 那样从模型读取尺寸，不符合该契约的 `.pte` 会加载失败或报错）；仅 XNNPACK CPU 后端（使用其默认线程池，未启用 GPU/NPU 或量化委托，未支持动态形状、多方法、LLM 等其它模型结构）；`Module.load` 以 `LOAD_MODE_FILE` 整文件读入内存，32 MB 级分类模型可用，更大的 LLM `.pte` 不在当前范围；预处理为短边双线性缩放到 384 → 中心裁剪 384×384 → ImageNet mean/std 归一化（近似 torchvision `Resize(384)+CenterCrop(384)` 的 antialias 双线性）；输入预处理与推理均在调用线程同步执行；标签查找 `.pte` 所在目录及上一级目录的 `imagenet_classes.txt` / `labels.txt` / `classes.txt`（≤4 MB），缺失时显示「类别 #n」；`.pte` 以偏移 4 字节 `ET12` 识别为 B 级，无该标识时退回扩展名 C 级并警告；实测运行时 1.5.1 可加载 v1.4.1 导出的模型，但 ExecuTorch 官方不保证跨版本前向/后向兼容，升级运行时前需重新验证。
- ncnn 目前只接图像超分（Real-ESRGAN 类单输入单输出 ×4 网络）：输入最长边 ≤ 1024 px 且总像素 ≤ 1,048,576（超限在解码阶段等比缩小），输出最长边 ≤ 6144 px；仅支持 `scale=4`；输入 blob 名固定 `data`、输出固定 `output`，其它结构（多输入/多输出、检测/分割等 ncnn 网络）加载会失败；输入位图透明通道被忽略，输出为不透明 PNG；分块固定 `tile=256`、`pad=16`，取消在块间生效（当前块结束后中止）；CPU 线程数 `min(availableProcessors, 6)`；Vulkan GPU 实例 `create_gpu_instance()` 进程内只探测一次且常驻、不随模型卸载销毁；Vulkan 加载/推理失败会自动回退 CPU；仅打包 `arm64-v8a` 预编译库；超分页可在多个已安装的 ncnn 超分模型间切换（下拉选择），但放大倍数固定 ×4、tile 大小固定 256（界面不可调）；可通过本地导入同名 `.param` + `.bin` 使用结构兼容的模型。
- MNN 目前只接 CPU 后端（`backend_type=cpu`，线程数取设备推荐值）；固定 `reuse_kv=false` + `prompt_cache=false`，每轮都用最近 ≤12 条历史做全量重预填充（取消 / 清空绝对干净，代价是长对话预填充变慢：480 tokens 约 1.5 s）；为兼容 Qwen3 混合思考模型，模板上下文固定 `enable_thinking=false`（不展示思考段）；停止生成在 prefill 阶段无法打断，只在 decode 的 token 粒度生效。统计（输入 / 生成 tokens、预填充 / 解码耗时）取自 `LlmContext`（`prompt_len`、`output_tokens.size()`、`prefill_us`、`decode_us`）。
- LiteRT-LM 目前只接了 CPU 后端（`Backend.CPU`，线程数取设备推荐值）；SDK 0.19.1 虽带 GPU 后端但未启用。其生成的统计为近似值：首字延迟记为「预填充」，生成 token 数取流式增量文本块数，输入 token 数 = 会话 `tokenCount` 增量 − 生成块数。多轮历史由 SDK 内部保存，取消/清空重建会话时只回填最近 ≤12 条已完成消息。0.6B 动态 int4 模型质量有限（如会原样复述用户句子），属模型本身能力。
- GGUF 对话每次生成都会清空 KV 缓存并重建完整 prompt（无 token 级增量复用），长对话靠截断头部保证不超 `n_ctx`（默认 4096，最大生成 1024 tokens）；LiteRT-LM 的上下文由 SDK `Conversation` 累加，`maxNumTokens` 默认 2048、单轮最大输出 1024 tokens。
- 下载仅在前台运行（离开应用后协程随进程结束；`.part` 保留，下次点击可续传）。
- 内置目录中对话模型有 GGUF / LiteRT-LM / MNN，语音模型为 ONNX，图像超分为 ncnn，图像分类为 TFLite、ExecuTorch 与 ONNX，目标检测为 TFLite（EfficientDet-Lite0），图像分割为 TFLite（MediaPipe Selfie Multiclass）；若需更多模型，只需往 `ModelCatalog.models` 追加条目（仓库、文件清单与字节数）。

## 许可证

- 本项目源代码以 **Apache License 2.0** 发布，见 `LICENSE`。
- 随 APK 分发的第三方组件（llama.cpp、sherpa-onnx、ONNX Runtime（静态链接 1.28.2 + `onnxruntime-android` 1.20.0）、litertlm-android / LiteRT-LM、LiteRT 1.4.2 / TFLite、executorch-android 1.5.1 / ExecuTorch、fbjni 0.7.0、nativeloader 0.10.5、MNN 3.6.2 prebuilt、ncnn 20261020 + glslang、AndroidX / Compose、OkHttp、Gson 等）及其静态链接依赖的署名与许可信息见 `THIRD_PARTY_NOTICES.md`。构建未启用 espeak-ng（GPL-3.0）。
- 界面图标的路径形状参考 Google Material Icons（Apache-2.0），以 VectorDrawable 形式内嵌于 `app/src/main/res/drawable/ic_*.xml`。
- 内置目录的模型权重在运行期由用户自行下载、不随 APK 分发：Qwen3 / Qwen2.5 / Qwen3-0.6B-MNN（`MNN/Qwen3-0.6B-MNN` 仓库 LICENSE）为 Apache-2.0，SenseVoice-Small 为 Apache-2.0（FunASR MODEL_LICENSE 要求署名并保留模型名），Real-ESRGAN x4plus anime 6B ncnn 版按上游 Real-ESRGAN / HF 仓库 `HNoise7676/RealESRGAN_x4plus_anime_6B_NCNN` 声明为 BSD-3-Clause，MobileNetV4 Conv Small TFLite（`byoussef/MobileNetV4_Conv_Small_TFLite_224`，原权重为 timm `mobilenetv4_conv_small.e2400_r224_in1k`，模型卡声明 Apache-2.0）为 Apache-2.0，EfficientNetV2-S ExecuTorch（`software-mansion/EfficientNetV2-S-ExecuTorch`，模型卡声明 Apache-2.0；底层网络与权重来自 PyTorch torchvision EfficientNetV2-S，BSD-3-Clause）为 Apache-2.0，MobileNetV2 ONNX（`onnxmodelzoo/mobilenet_v2_Opset17`，模型卡声明 Apache-2.0；由 PyTorch torchvision MobileNetV2 导出，torchvision 为 BSD-3-Clause）为 Apache-2.0，EfficientDet-Lite0 TFLite（`litert-community/efficientdet`，模型卡声明 Apache-2.0，与 TensorFlow Model Garden `efficientdet/lite0/int8/1` 为同一权重）为 Apache-2.0，MediaPipe Selfie Multiclass TFLite（`litert-community/MediaPipe-Selfie-Segmentation`，模型卡声明 Apache-2.0，权重来自 Google MediaPipe Selfie Segmentation）为 Apache-2.0，**VITS-zh-ll 上游未声明许可证**，仅建议个人学习使用；商用或上架前请替换为许可证明确的 TTS 模型。