# Fern · 端侧 AI 工具箱（Android / Kotlin + Jetpack Compose）

Fern 是一个把端侧模型「下载 / 导入 → 识别 → 加载 → 运行」做完整的安卓应用：
模型文件全部保存在手机本地，对话、语音、图像超分、图像分类、目标检测与图像分割推理离线完成，数据不离开设备；文生图通过外接本机 Local Dream NPU 服务完成（不打包其代码、模型或原生库）。

- 语言与界面：Kotlin · Jetpack Compose（Material 3）· 单 Activity + Navigation Compose，3 个底部 Tab（首页 / 模型库 / 设置），对话、语音、图像超分、图像分类、目标检测、图像分割与 AI 绘画（外接）是二级页面（从首页快捷卡片或模型库进入，顶部返回箭头回到原 Tab）；首页快捷入口为 2×2 卡片 + 三条全宽入口（「目标检测」「图像分割」「AI 绘画（外接 Local Dream）」）；界面图标全部为 `res/drawable` 下的 VectorDrawable（SVG 路径），不使用 emoji
- 包名：`com.reserendipity.fern` · 版本 `0.1.0` · `minSdk 28` · `targetSdk 36` · 仅打包 `arm64-v8a`
- 推理引擎：
  - **GGUF → llama.cpp**：双 JNI 构建——`libfern_llama_cpu.so`（`app/src/main/cpp/llama_jni.cpp`，NDK 静态编入 CPU 基线）与 `libfern_llama_sd.so`（定义 `FERN_LLAMA_SNAPDRAGON=1`，链接官方 Snapdragon 工具链产出的 `libllama.so` / `libggml.so` 等 12 个运行时库，支持 Adreno OpenCL GPU 与 Hexagon HTP NPU）
  - **ONNX 语音 → sherpa-onnx**：自编译 JNI `libsherpa-onnx-jni.so`（`scripts/build-sherpa-android.ps1` 构建，静态链接 ONNX Runtime 1.28.2）
  - **ONNX 图像分类 → ONNX Runtime**：微软官方 `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0`（MIT，显式升级 `com.qualcomm.qti:qnn-runtime:2.43.0`，随 AAR 打包 `libonnxruntime.so` + `libonnxruntime4j_jni.so` + QNN HTP 厂商库与 `ai.onnxruntime.*` Java API）；`OnnxClassifyEngine` 使用 `OrtEnvironment` / `OrtSession` / `OnnxTensor` 加载单输入单输出图像分类 `.onnx`，从模型读取输入输出形状与数据类型（float32 / float16 / int8 / uint8），int8·uint8 输入输出由纯 Kotlin 的 `OnnxQuantParamReader` 从模型 protobuf 解析标量 scale / zero_point（支持 graph `quantization_annotation`、DequantizeLinear / QuantizeLinear 与 QLinearConv / QLinearMatMul / QLinearAveragePool / QLinearGlobalAveragePool / QGemm）并在端侧量化输入、反量化输出；支持 NCHW 与 NHWC 输入（动态维度回退 224×224）、同名 `.onnx.data` 外置权重、执行后端「自动（优先 XNNPACK，失败回退 CPU）/ CPU / XNNPACK / NNAPI / QNN NPU（HTP，失败回退 CPU）」，拉伸缩放 + ImageNet mean/std 归一化，面向 MobileNetV2 等分类网络。注意 QNN 版 AAR 未内置 XNNPACK / NNAPI EP，这两个选项会显示 CPU 回退；静态 QDQ 图才会真正走 HTP，动态 batch 模型会被 QNN 静默回退 CPU
  - **LiteRT-LM → litertlm-android**：Google 官方 SDK `com.google.ai.edge.litertlm:litertlm-android:0.19.1`（Apache-2.0，随 Maven 构件打包 `liblitertlm_jni.so`）；`LitertLmEngine.load(..., preferGpu = false)` 支持 `Backend.GPU()`（OpenCL）并自动回退 CPU，对话页提供「GPU 加速（OpenCL）」开关（默认关）与持久化，实测 decode +45–65%，load 从 0.77 s 增至 2.9–4.35 s
  - **MNN → MNN 3.6.2 libllm**：官方 Android prebuilt `libllm.so` / `libMNN*.so`（Apache-2.0，置于 `app/src/main/jniLibs/arm64-v8a/`）+ 自写 JNI `libfern_mnn_jni.so`（`app/src/main/cpp/mnn_jni.cpp`，头文件在 `third_party/mnn/include/`）；`MnnEngine.load` 预留 `preferOpenCl` 实验参数，默认仍为 CPU
  - **ncnn → 图像超分**：静态链接 ncnn 20261020 官方 Android Vulkan prebuilt（`third_party/ncnn/` 内的 `libncnn.a` + `libglslang*.a`，BSD-3-Clause）+ 自写 JNI `libfern_ncnn_jni.so`（`app/src/main/cpp/ncnn_jni.cpp`）；Vulkan GPU 优先、失败自动回退 CPU，面向 Real-ESRGAN 类 ×4 超分网络
  - **TFLite / LiteRT → 图像分类 / 目标检测 / 图像分割**：Google 官方 `com.google.ai.edge.litert:litert:2.5.0` + `com.google.ai.edge.litert:litert-gpu:2.5.0`（Apache-2.0，随 Maven 构件打包 `libLiteRt.so` + `liblitert_jni.so` + `libLiteRtClGlAccelerator.so`）；legacy `org.tensorflow.lite.Interpreter` 负责 CPU/XNNPACK 与模型契约校验，新增 `LiteRtGpuSession`（`CompiledModel` + `Accelerator.GPU` + OpenCL）在分类/检测/分割三页提供「GPU 加速（OpenCL）」开关，失败自动回退 CPU/XNNPACK 并在 Runtime 标签中标注（见 `docs/accelerator-benchmark.md`）；图像分类与图像分割均支持 float32 / int8 / uint8 量化 I/O（含内置 MobileNetV4 int8 与 DeepLabV3 int8）
  - **ExecuTorch → 图像分类**：PyTorch 官方 `org.pytorch:executorch-android-qnn:1.5.1`（BSD-3-Clause，随 AAR 打包 `libexecutorch.so`（内置 XNNPACK + QNN 后端）与 `libqnn_executorch_backend.so`，传递依赖 fbjni 0.7.0 提供 `libfbjni.so`、nativeloader 0.10.5）；`ExecuTorchEngine` 使用 `org.pytorch.executorch.Module` 加载 `.pte`，面向 EfficientNetV2-S 分类契约（float32 NCHW 输入 1×3×384×384、1000 类输出）；普通 XNNPACK 导出（内置 int8 模型）走 CPU，QNN 导出的 `.pte`（文件头含 `QnnBackend` 委托）自动走 Hexagon NPU（HTP），当前 QNN 导出为 `efficientnet_v2_s_qnn_fp16.pte`（45.5 MB，median 7 ms），由用户导入使用
  - **LiteRT → 目标检测**：复用同一个 `com.google.ai.edge.litert:litert:2.5.0`（不新增依赖）；`TfliteDetectionEngine` 跑 EfficientDet-Lite0（int8，320×320 UINT8 输入，模型内置 `TFLite_Detection_PostProcess` 自定义算子，25 个候选框、COCO 90 类），读取 boxes / classes / scores / count 四个输出张量，默认 CPU/XNNPACK，页面可切 GPU（OpenCL，266/267 节点加速，1 节点回退 CPU）；应用层再用类别无关贪心 NMS（IoU 0.45）合并重复框，并支持自定义 `labels.txt`、把检测框烧录进原图保存到相册
  - **LiteRT → 图像分割**：复用同一个 `com.google.ai.edge.litert:litert:2.5.0`（不新增依赖）；`TfliteSegmentationEngine` 支持 float32 / int8 / uint8 NHWC 输入与 float32 / int8 / uint8 输出：内置 MediaPipe Selfie Multiclass（`selfie_multiclass.tflite`，256×256 float32 输入、`[1,256,256,6]` float32 逐像素 logits，背景 / 头发 / 身体皮肤 / 面部皮肤 / 衣服 / 其他配饰 6 类）与 DeepLabV3 int8（`deeplabv3_int8` 目录条目，257×257 int8 输入、`[1,257,257,21]` int8 21 类 logits，PASCAL VOC 21 类中文标签与动态调色板），默认 CPU/XNNPACK，页面可切 GPU（OpenCL 全加速）

## 当前能力

| 模块 | 说明 |
| --- | --- |
| 7 种格式识别 | `ModelProbe` 对任意文件判定 GGUF / LiteRT-LM / TFLite(LiteRT) / ONNX / MNN / ncnn / ExecuTorch，并给出置信度、判定依据、元数据与处理建议 |
| 内置模型下载 | 26 个内置模型，地址来自 **ModelScope** 与 **hf-mirror**；OkHttp 异步回调 + `.part` 临时文件 + HTTP Range 断点续传，可暂停/继续/重试（暂停会立即取消底层请求，不用等 60s 读超时），实时显示文件序号、字节数与速度；每个目录文件都带真实 **SHA-256**：已有文件大小与哈希都匹配才跳过，206 续传校验 `Content-Range` 起点，大小或 SHA-256 不符会删除残片并在重试循环内整文件重下（最多 3 次）；配套文件（如共享 ImageNet 标签）支持 `RemoteFile.overrideRepo` 从另一个 hf-mirror 仓库取，仍只走 hf-mirror / ModelScope |
| 本地导入 | 系统文件选择器（SAF）任意文件 → 拷贝到 `models/imports/` → 探测格式 → 登记到已安装索引；ncnn 导入同名 `.param` + `.bin` 会自动配对为一个图像超分模型（单个 ncnn 文件只保存并提示缺配对文件） |
| 对话 | GGUF 模型加载进 llama.cpp（CPU 静态库或 Snapdragon 运行时，支持自动 / CPU / OpenCL GPU / Hexagon NPU 后端选择），LiteRT-LM 模型加载进 litertlm-android（可切 GPU OpenCL），MNN 目录模型加载进 MNN 3.6.2 libllm（三者都可在对话页标题处切换，同一模型不重复加载；LiteRT-LM 开关切换时自动重载并在加载失败时回退 CPU）；流式输出（UTF-8 安全切块）、停止生成、清空、卸载、统计 tok/s。GGUF 路径对支持思考的 Qwen3 / MiniCPM5 显示「关闭思考（更快）」开关（默认开启，持久化到 `fern_chat_prefs/gguf_disable_thinking`，生成中禁用，下次发送生效无需重载）：Qwen3 开启时在系统提示词追加 `/no_think`；MiniCPM5 由 `LlamaPrompt.isMiniCpm5Model` 按架构/名称/路径识别，并按官方 chat_template 手工拼装 prompt——`enable_thinking=false` 时在 assistant 生成提示后插入空 `<think>\n\n</think>\n\n`，开启思考时以 `<think>\n` 结尾；同时把 `<think>…</think>` 思考段从正文剥离（兼容只有 `</think>` 的情况，思考中显示“思考中…”与尾部预览）；LiteRT-LM 路径关闭 thinking、系统提示词与多轮历史由 SDK 的 `Conversation` 维护；MNN 路径每轮把 system + 最近 ≤12 条历史交给模型自带 Jinja chat template 渲染（模板上下文 `enable_thinking=false` 关闭思考段），固定 `reuse_kv=false` 做无状态全量预填充。对话页标题副标题显示实际后端（`Hexagon NPU` / `OpenCL GPU` / `GPU` / `CPU` 等） |
| 图像超分 | Real-ESRGAN x4plus anime 6B（ncnn，×4）：Photo Picker 选图（最长边 > 1024 px 自动等比缩小）→ ncnn JNI 分块推理（256 px tile + 16 px 重叠防接缝）→ 预览 ×4 结果、显示耗时/块数/后端 → 保存到相册 `Pictures/Fern/fern_upscale_<ts>.png`；支持 GPU（Vulkan）/ CPU 开关、处理中「停止」（当前块结束后中止）、进度显示；离开页面自动卸载模型 |
| 图像分类 | 三引擎：MobileNetV4 Conv Small · LiteRT（.tflite，224×224 NHWC，float32 约 14.4 MB 或 int8 量化约 4.0 MB；页面可切 GPU OpenCL，失败回退 CPU/XNNPACK）、EfficientNetV2-S · ExecuTorch（.pte，384×384 NCHW；内置 int8 XNNPACK 走 CPU，QNN 导出的 .pte 自动走 Hexagon NPU）、MobileNetV2 · ONNX（.onnx，224×224 NCHW/NHWC 自适应，ONNX Runtime 1.29.0，float32 / float16 / int8·uint8 量化 I/O，自动 / CPU / XNNPACK / NNAPI / QNN NPU 后端，支持同名 `.onnx.data` 外置权重）。Photo Picker 选图（最长边 > 1024 px 自动等比缩小）→ 按模型格式分发到 `TfliteEngine`（支持 float32 / int8 / uint8 NHWC 输入与 1~3 维 float32 / int8 / uint8 输出：保持输入宽高比中心裁剪 → 面积重采样 antialias 到 H×W；量化输入由 `LiteRtQuantContract` 按 scale / zeroPoint 推断实数域（[0,1] 像素/255、[-1,1] 像素/127.5-1、其他 ImageNet mean/std）并量化为 int8/uint8 缓冲；默认 LiteRT 2.5.0 CPU/XNNPACK 或 `CompiledModel` GPU OpenCL）、`ExecuTorchEngine`（短边双线性缩放到 384 → 中心裁剪 384×384，XNNPACK CPU 或 QNN NPU）或 `OnnxClassifyEngine`（从会话元数据读取输入/输出形状与 dtype：NCHW `[1,3,H,W]` 或 NHWC `[1,H,W,3]`，动态维度回退 224×224，拉伸缩放后写入直接缓冲：float32 `FloatBuffer`、float16 `ShortBuffer`、int8/uint8 按 scale/zero_point 量化后写 `ByteBuffer`，ImageNet 归一化）→ 推理 → 输出按 dtype 读回（int8/uint8 先反量化；TFLite 若输出已是概率分布则直接归一化排序，否则对 logits 做 softmax）后显示 Top-5 标签、概率条、Runtime 标签及预处理/推理耗时。标签读取模型同目录（ExecuTorch 与 ONNX 还会查上一级模型目录）`imagenet_classes.txt` / `labels.txt` / `classes.txt`，缺失时显示「类别 #n」；可在多个已安装的 `.tflite` / `.pte` / `.onnx` 分类模型间用胶囊切换，从模型卡片「分类」或「开始分类」进入时自动选中对应模型；离开页面自动卸载模型 |
| 目标检测 | EfficientDet-Lite0 · LiteRT（int8，320×320，COCO 90 类）：Photo Picker 选图（最长边 > 1024 px 自动等比缩小）→ `TfliteDetectionEngine` 拉伸缩放到 320×320、按模型量化参数（scale 0.0078125 / zeroPoint 127）写入 UINT8 输入 → 默认 CPU/XNNPACK `runForMultipleInputsOutputs`，页面可开启「GPU 加速（OpenCL）」走 `CompiledModel`（266/267 节点加速，1 节点回退 CPU，加载失败自动回退 CPU）→ 一次拿 4 个输出 → `DetectionPostprocess.pickDetailed` 过滤（NaN 不胜出）、坐标裁剪到 0..1、按分数降序，并做**应用层类别无关贪心 NMS（IoU 0.45）合并重复框** → 预览图叠加彩色检测框与标签（Canvas 绘制，配色与导出共用 `DetectionAnnotator.BOX_COLORS`），滑杆实时调阈值（只过滤显示、不重推理）；结果卡列出每个目标的类别、框大小占比与分数，显示预处理/推理耗时、输入尺寸与 dtype、候选框数量与 `NMS IoU 0.45（合并 N 个重复框）`；**「保存标注图到相册」**把当前阈值下可见的框与标签烧录进预览图副本（`DetectionAnnotator.render`，线宽/字号按短边等比缩放，超出上边界时标签改画在框内），经与超分页共用的 `GallerySaver` 写入 `Pictures/Fern/fern_detect_<ts>.png`；**自定义标签**：模型卡显示当前标签来源，提供「导入 labels.txt」（系统文件选择器，≤ 256 KB，UTF-8 可带 BOM，去空行并兼容 91 行 COCO 的 `???` 占位首行，有效 1..1000 行）与「恢复默认标签」：导入后把标签规范化为每行一类的 `labels.txt` 写入模型所在目录并强制重载模型，加载时优先于 `coco_labels.txt` / `classes.txt` 与内置 COCO 90 类映射（下标 = labelmap id − 1），不足的类别回退为「类别 #n」，非法文件（空 / 过多行 / 过大）给出内联报错且不改动现有标签；离开页面自动卸载模型 |
| 图像分割 | LiteRT（TFLite）语义分割：MediaPipe Selfie Multiclass（float32，256×256，6 类人像区域）与 DeepLabV3（int8 量化，257×257，PASCAL VOC 21 类）。Photo Picker 选图（最长边 > 1024 px 自动等比缩小）→ `TfliteSegmentationEngine` 拉伸缩放到模型输入 W×H：float32 输入像素 / 255 到 [0,1]（MediaPipe ImageToTensor 约定；该模型若直接传 raw 0..255 会输出 NaN）；int8/uint8 输入由 `LiteRtQuantContract` 按 scale / zeroPoint 推断实数域（Selfie 不涉及，DeepLabV3 为像素 / 127.5 - 1）并量化。默认 CPU/XNNPACK `runForMultipleInputsOutputs`，页面可开启「GPU 加速（OpenCL）」走 `CompiledModel`（Selfie 175/175 节点全加速，DeepLabV3 OpenCL 全加速；加载失败自动回退 CPU）→ 取 `[1,H,W,C]` 逐像素输出（float32 logits，或 int8/uint8 输出先反量化/按码值 argmax）→ `SegmentationPostprocess.argmaxMask` 逐像素 argmax（Selfie：0 背景 / 1 头发 / 2 身体皮肤 / 3 面部皮肤 / 4 衣服 / 5 其他配饰；DeepLabV3：PASCAL VOC 21 类中文标签：背景 / 飞机 / 自行车 / 鸟 / 船 / 瓶子 / 公交车 / 汽车 / 猫 / 椅子 / 牛 / 餐桌 / 狗 / 马 / 摩托车 / 人 / 盆栽 / 绵羊 / 沙发 / 火车 / 电视）与 `shares` 统计各占比 → `overlayPixels` 把掩码最近邻放大到预览图尺寸并着色成半透明 ARGB 叠加层（Selfie 背景类不着色，其余 5 类固定色；DeepLabV3 与通用模型 `paletteColor` 保留前 6 色、≥6 类按黄金角 HSV 生成互异颜色，背景类不着色，alpha 0.55）→ 预览图叠加掩码，结果卡显示主类 Pill、按占比降序的色块图例与百分比（Selfie 额外显示人物主体占比与几乎全背景提示），并显示预处理 / 推理耗时、输入 dtype / 掩码尺寸与 Runtime；可在多个已安装的 `.tflite`（`SEGMENT` 或 `CLASSIFY`）模型间用胶囊切换，结构或量化参数不符时给出明确加载错误；离开页面自动卸载模型 |
| 语音识别（ASR） | SenseVoice-Small int8：`AudioRecord` 16 kHz 单声道录音（最长 60 秒）→ 离线转写 → 语种/情绪/事件/耗时 |
| 语音合成（TTS） | VITS-zh-ll：文本 → 多说话人 / 语速可调 → 生成 WAV → 应用内播放 |
| 文生图（外接 Local Dream） | 不把 Local Dream 代码、模型或原生库打包进 Fern（其 CC BY-NC 4.0 与 Fern Apache-2.0 隔离）：用户另行安装并打开 Local Dream（3.0+，导入 NPU 模型如 anythingv5npu 并进入模型），Fern 经本机 `http://127.0.0.1:8081` 调用 NPU 推理。`LocalDreamClient` 用 `GET /health` 探测（只把 2xx 当已连接；`Connection: close` + 探测前清空连接池，避免复用被服务端静默关闭的 keep-alive 连接），生成走 `POST /generate` SSE（进度事件 + `complete.image` base64 原始 RGB，非 PNG），解析后转 Bitmap 预览并可保存到相册 `Pictures/Fern/fern_t2i_<ts>.png`；支持 5 种调度器、步数 1–50、CFG 1–15、0–4294967295 固定/随机种子、取消（「停止」，服务可恢复）、错误卡片与后台冻结指引；页面/设置均有「重新检测」「打开 Local Dream」「后台权限设置」，`ON_RESUME` 自动重测；当前只开放 512×512（SD1.5 NPU 模型固定输出，实测其他尺寸返回噪声图）。详见「外接 Local Dream NPU 文生图」一节 |
| 设备信息（设置页） | SoC、Android、ABI、CPU 核心/最高频、dotprod/i8mm/bf16 指令集、内存、存储、推荐线程数与模型预算；推理引擎卡片列出 llama.cpp（CPU 静态库 + Snapdragon OpenCL/Hexagon 运行时）/ sherpa-onnx / LiteRT-LM / LiteRT（TFLite + litert-gpu） / ExecuTorch（QNN + XNNPACK） / ONNX Runtime（qnn-runtime 2.43.0） / MNN / ncnn（`ncnn 1.0.20261020`）版本与后端能力 |

### 7 种端侧格式

| 格式 | 识别依据 | 本版状态 |
| --- | --- | --- |
| GGUF | 文件头 magic `GGUF` + v2/v3 KV 元数据解析（架构、量化档、上下文长度等） | ✅ 可对话（llama.cpp；对话页 GGUF 后端可选 自动 / CPU / OpenCL GPU / Hexagon NPU，AUTO 优先 HTP0） |
| ONNX | 无公开 magic：protobuf wire 结构解析（`ir_version`、`graph`、`opset_import`、节点/initializer 计数），失败时退回扩展名并警告；`*.onnx.data` 按文件名识别为外置权重文件（B 级），并与同名 `.onnx` 互相关联 | ✅ 可图像分类（ONNX Runtime 1.29.0，float32 / float16 / int8·uint8，CPU / XNNPACK / NNAPI / QNN NPU，`.onnx.data` 外置权重）/ 语音（sherpa-onnx） |
| LiteRT-LM | ZIP 容器且条目/内容含 `litertlm_manifest`（或 `.litertlm` 扩展名） | ✅ 可对话（litertlm-android 0.19.1，对话页可切 GPU OpenCL，失败回退 CPU） |
| TFLite / LiteRT | 偏移 4 字节处 FlatBuffer 标识 `TFL3` | ✅ 可图像分类 / 目标检测 / 图像分割（LiteRT 2.5.0 + litert-gpu，分类与分割支持 float32 / int8 / uint8 量化 I/O，三页默认 CPU/XNNPACK，可切 GPU OpenCL） |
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
| VITS-zh-ll 中文 TTS | TTS | ONNX | 116.1 MB（`model.onnx`、`tokens.txt`、`lexicon.txt`、4 个 `.fst`） | 仅 HF 镜像 | `csukuangfj/sherpa-onnx-vits-zh-ll` |
| Real-ESRGAN x4plus anime · ncnn（6B） | 图像超分（×4） | ncnn | 17.1 MB（`RealESRGAN_x4plus_anime_6B.param` 43,719 B + `RealESRGAN_x4plus_anime_6B.bin` 17,871,500 B） | 仅 HF 镜像 | `HNoise7676/RealESRGAN_x4plus_anime_6B_NCNN` |
| MobileNetV4 Conv Small · LiteRT | 图像分类（1000 类） | TFLite | 14.4 MB（`mobilenetv4_conv_small.e2400_r224_in1k_float32.tflite` 15,079,718 B + `imagenet_classes.txt` 10,472 B） | 仅 HF 镜像 | `byoussef/MobileNetV4_Conv_Small_TFLite_224` |
| MobileNetV4 Conv Small · int8 · LiteRT | 图像分类（1000 类，int8 量化） | TFLite | 4.0 MB（`model.tflite` 4,152,048 B + 共享 `imagenet_classes.txt` 10,472 B） | 仅 HF 镜像 | `anan19990108/mobilenetv4-conv-small-int8-onnx-tflite-qnn`（标签经 `overrideRepo` 取自 `byoussef/MobileNetV4_Conv_Small_TFLite_224`） |
| EfficientNetV2-S · ExecuTorch（XNNPACK int8） | 图像分类（1000 类） | ExecuTorch | 32.0 MB（`xnnpack/efficientnet_v2_s_xnnpack_int8.pte` 33,572,128 B + 共享 `imagenet_classes.txt` 10,472 B） | 仅 HF 镜像 | `software-mansion/EfficientNetV2-S-ExecuTorch`（标签经 `overrideRepo` 取自 `byoussef/MobileNetV4_Conv_Small_TFLite_224`） |
| MobileNetV2 · ONNX | 图像分类（1000 类） | ONNX | 13.4 MB（`mobilenet_v2_Opset17.onnx` 13,992,248 B + 共享 `imagenet_classes.txt` 10,472 B） | 仅 HF 镜像 | `onnxmodelzoo/mobilenet_v2_Opset17`（标签经 `overrideRepo` 取自 `byoussef/MobileNetV4_Conv_Small_TFLite_224`） |
| EfficientDet-Lite0 · LiteRT | 目标检测（COCO 90 类，25 个候选框） | TFLite | 4.3 MB（`efficientdet_lite0_detection.tflite` 4,561,184 B） | 仅 HF 镜像 | `litert-community/efficientdet` |
| MediaPipe Selfie · LiteRT | 图像分割（6 类人像区域） | TFLite | 15.6 MB（`selfie_multiclass.tflite` 16,371,837 B） | 仅 HF 镜像 | `litert-community/MediaPipe-Selfie-Segmentation` |
| DeepLabV3 · int8 · LiteRT | 图像分割（PASCAL VOC 21 类，int8 量化） | TFLite | 1.0 MB（`model.tflite` 1,025,056 B） | 仅 HF 镜像 | `anan19990108/deeplabv3-257-int8-onnx-tflite-qnn` |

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
> MobileNetV4 量化分类模型只登记 HF 镜像源 `anan19990108/mobilenetv4-conv-small-int8-onnx-tflite-qnn`（2026-12-21 实测 `model.tflite` 4,152,048 B、SHA-256 `3ec2f2c8969dab274d9cf4c85bb381d03d2b9ff3181b68764d8d6f4b710f15b9`；模型卡声明 Apache-2.0，输入 int8 `[1,224,224,3]`（scale=1/255、zp=-128，图内完成 RGB 归一化）、输出 int8 `[1,1000]` 概率（图内已含 softmax），标签经 `overrideRepo` 复用 `byoussef/MobileNetV4_Conv_Small_TFLite_224` 的 `imagenet_classes.txt` 10,472 B / SHA-256 `1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5`）。
> DeepLabV3 量化分割模型只登记 HF 镜像源 `anan19990108/deeplabv3-257-int8-onnx-tflite-qnn`（2026-12-21 实测 `model.tflite` 1,025,056 B、SHA-256 `3824742bb0a5711d992dec09f188c51c7c42438c48a61bab71ac8980d3c2fdfb`；模型卡声明 Apache-2.0，输入 int8 `[1,257,257,3]`（scale=1/127.5、zp=-1，即像素 / 127.5 - 1）、输出 int8 `[1,257,257,21]` logits（scale=0.22541315853595734、zp=-80），PASCAL VOC 21 类中文标签由 App 内置）。
> MiniCPM5-15B-A2.5B IQ2_S 同时登记 ModelScope 与 HF 镜像源（2026-12-19 实测 ModelScope 分片断点续传补齐到 5,289,284,896 B，SHA-256 `b6cba7ba0131a7aaab72d463a6ef2ca1c57ceb99f6ba805bd3f9b829147f6d5c` 与目录一致；模型卡沿用 OpenBMB/MiniCPM5-15B-A2.5B 的 Apache-2.0 许可）。
> 2026-12-20 新增的 8 个模型家族 GGUF（Gemma 3 / GLM-Edge / SmolLM2 / DeepSeek-R1-Distill / Llama 3.2 / Mistral / InternLM2.5 / Phi-4-mini）均同时登记 ModelScope 与 HF 镜像源，ModelScope 下载落盘文件的大小与 SHA-256 已逐一校验；GLM-Edge 在两个源上的仓库组织名不同（见上表），其余两源同仓库。

## 工程结构

```
Fern/
├── app/
│   ├── build.gradle.kts            # AGP 8.10.1 · Kotlin 2.2.21 · Compose BOM 2025.04.01 · externalNativeBuild(CMake 3.22.1) · litert 2.5.0 + litert-gpu 2.5.0 · executorch-android-qnn 1.5.1 · onnxruntime-android-qnn 1.29.0 + qnn-runtime 2.43.0
│   └── src/
│       ├── main/
│       │   ├── AndroidManifest.xml # INTERNET + RECORD_AUDIO；FernApp / MainActivity
│       │   ├── cpp/                # CMakeLists.txt（fern_llama_cpu 静态编入 llama.cpp；fern_llama_sd 动态链接 Snapdragon 运行时；动态链接 MNN prebuilt；静态链接 ncnn + glslang）+ llama_jni.cpp + mnn_jni.cpp + ncnn_jni.cpp
│       │   ├── jniLibs/arm64-v8a/  # 12 个 GGUF Snapdragon 运行时 .so（libllama/libggml*/libadreno-opencl-kernels）+ libsherpa-onnx-jni.so（约 25 MB）+ MNN 3.6.2 prebuilt 7 个 .so（约 8.2 MB）
│       │   ├── java/
│       │   │   ├── com/k2fsa/sherpa/onnx/        # sherpa-onnx 官方 Kotlin API（Apache-2.0，30 个文件，取自 sherpa-onnx 仓库）
│       │   │   └── com/reserendipity/fern/
│       │   │       ├── FernApp.kt / AppContainer.kt / MainActivity.kt
│       │   │       ├── core/model/     # ModelFormat · GgufParser · ModelProbe · ModelCatalog
│       │   │       ├── core/data/      # InstalledModel · ModelStore · DownloadManager · GallerySaver
│       │   │       ├── core/engine/    # EngineAdapter · llama/LlamaEngine · litertlm/LitertLmEngine · mnn/MnnEngine · ncnn/NcnnEngine · tflite/TfliteEngine · tflite/TfliteDetectionEngine · litert/LiteRtGpuSession · executorch/ExecuTorchEngine · onnx/OnnxClassifyEngine+OnnxClassifyContract · classify/ClassifyContract+ClassifyPostprocess · detect/DetectionContract+DetectionPostprocess+DetectionAnnotator · segment/SegmentationContract+SegmentationPostprocess · segment/TfliteSegmentationEngine · speech/SpeechEngine
│       │   │       ├── core/device/    # AudioRecorder · DeviceCapability(Detector)
│       │   │       ├── engine/llama/   # LlamaNative（CPU JNI 声明）
│       │   │       ├── engine/llama/sd/ # LlamaNativeSd（Snapdragon JNI 声明）
│       │   │       ├── engine/mnn/     # MnnNative（JNI 声明）
│       │   │       ├── engine/ncnn/    # NcnnNative（JNI 声明 + 进度回调接口）
│       │   │       └── ui/             # Theme · Home/Library/Chat/Speech/Upscale/ImageClassify/Detection/Segmentation/Settings 屏、ViewModel 与 FernIcon 矢量图标入口
│       │   └── res/                # 图标（自适应启动图标 + drawable/ic_*.xml 矢量图标，含 ic_tab_upscale.xml、ic_tab_classify.xml、ic_tab_detect.xml、ic_tab_segment.xml）、主题、字符串
│       └── test/                   # ModelProbeTest（18 项）· ModelCatalogTest（5 项）· ClassifyPostprocessTest（3 项）· OnnxClassifyContractTest（7 项）· OnnxQuantParamReaderTest（4 项）· DetectionPostprocessTest（8 项）· DetectionAnnotatorTest（2 项）· SegmentationPostprocessTest（6 项），共 53 项
├── scripts/build-sherpa-android.ps1  # 可复现构建 libsherpa-onnx-jni.so
└── third_party/                    # llama.cpp · sherpa-onnx（不入库，按需克隆）；mnn/include（MNN 3.6.2 公共头文件，已入库）；ncnn/（ncnn 20261020 头文件 + arm64-v8a 静态库，已入库）；licenses/LICENSE-adreno-opencl-kernels.txt（Adreno OpenCL kernels 许可，已入库）
```

### 数据流

1. **导入/下载 → 识别**：`ModelProbe.probe(file)` → `ProbeResult(format, confidence, detector, metadata, summary, warnings)` → `ModelStore` 写入 `filesDir/models/installed.json`（目录模型在 `filesDir/models/<id>/`，导入模型在 `filesDir/models/imports/`）。
2. **加载 → 对话**：`ChatViewModel.ensureModel(id)` 按格式分流——
   - GGUF：`LlamaEngine.load(path, threads, nCtx=4096, nBatch=512, backend)`（`GgufBackend.AUTO` 依次尝试 Snapdragon HTP0 → GPUOpenCL → CPU 静态库，失败记录原因并继续；`CPU` / `OPENCL` / `HTP` 手动指定单一后端并在失败时回退 CPU）→ `buildPrompt(roles, contents)`（模型自带 chat template，无模板时 ChatML 兜底）→ `generate(prompt, GenParams, TokenSink)` 在 `Dispatchers.IO` 阻塞执行，token 经 JNI 回调按完整 UTF-8 字符刷新 `StateFlow`；`cancel()` 触发 C++ abort 回调实现「停止生成」。对话页「GGUF 后端」下拉持久化到 `fern_chat_prefs` 的 `gguf_backend`，切换时卸载并重载当前模型。
   - LiteRT-LM：`LitertLmEngine.load(path, threads, systemPrompt, maxNumTokens=2048, preferGpu)`（CPU 或 `Backend.GPU()` + `EngineConfig` + `ConversationConfig`；GPU 加载失败释放后以 CPU 重试并在 `actualBackend` 标注）→ `generate(prompt, maxTokens, onToken)` 调 `Conversation.sendMessageAsync`，回调线程按增量文本块推送；历史与系统提示词由 `Conversation` 内部维护。对话页「GPU 加速（OpenCL）」开关持久化到 `fern_chat_prefs` 的 `litertlm_gpu`，切换时卸载并重载。`cancel()` 调 `cancelProcess()`，SDK 会把该会话置为 cancelled 且不可再发消息，因此取消后（以及「清空」时）由 `resetConversation(turns)` 重建会话，并把已完成轮次 + 半截回复作为 `initialMessages` 补回历史。
   - MNN：`MnnEngine.load(configJsonPath, threads, maxTokens=1024)` 校验同目录必需文件后用 `MnnNative.create(config.json, overrideJson)` 加载（覆盖项：`thread_num`、`backend_type=cpu`、`max_new_tokens`、`reuse_kv=false`、`prompt_cache=false`、`jinja.context.enable_thinking=false`）；`generate(history, maxTokens, onToken)` 把 system + 历史作为 `ChatMessages` 传给 `Llm::response(messages, ostream, end_with, max_new_tokens)`，自定义 `std::streambuf` 剥离结束标记并按完整 UTF-8 字符回调 `TokenSink`；`cancel()` 从其他线程把 `LlmContext::status` 置为 `USER_CANCEL`，MNN 解码循环在当前 token 后退出，原生侧随后 `reset()` 并把状态恢复为 `RUNNING`，所以取消后可直接继续追问；`reset()` 供「清空」使用。
3. **语音**：从首页「语音工具」卡片进入 → `SpeechEngine.loadAsr / loadTts`（离开页面自动 `releaseAll()` 归还内存）；ASR：`AudioRecorder` 16 kHz PCM16 → float PCM → `OfflineRecognizer.decode`；TTS：`OfflineTts.generate` → 手写 PCM16 WAV 到 `cacheDir/tts/` → `MediaPlayer` 播放。
4. **图像超分**：从首页「图像超分」卡片（或模型库已安装卡片 / 导入结果里的「超分」按钮）进入 → `UpscaleViewModel.onScreenVisible` 筛选已安装的 NCNN + UPSCALE 模型并 `NcnnEngine.load(param, bin, threads, preferGpu)`（Vulkan 优先，`create_gpu_instance` 探测到 `Adreno (TM) 830` 等设备；加载失败自动回退 CPU；同一模型不重复加载）→ Photo Picker（`PickVisualMedia`）选图，`ImageDecoder` 按最长边 ≤ 1024 px 等比降采样（超限时页面提示原图尺寸）→「开始超分」：`NcnnEngine.upscale(bitmap, scale=4, tileSize=256)` 在 `Dispatchers.IO` 执行，JNI 逐 tile 新建 `Extractor` 推理、回调 `(done, total)` 刷新进度，块间检查取消标志 → 返回 RGBA 位图与 `UpscaleStats`（耗时、tiles、backend）→「保存到相册」经共用的 `GallerySaver.savePng` 写入 `Pictures/Fern/fern_upscale_<ts>.png`（API ≥ 29 走 MediaStore + IS_PENDING，API 28 走应用外部图片目录 + MediaScanner）。`onScreenHidden` 时取消观察并在处理中先 `cancel()`、完成或直接 `unload()`。
5. **图像分类**：从首页「图像分类」卡片（或模型库已安装卡片 / 导入结果里的「分类」「开始分类」按钮）进入 → `ImageClassifyViewModel.onScreenVisible(preferredId)` 记录本次要定位的模型 id，筛选已安装的 `TFLITE`/`EXECUTORCH`/`ONNX` + `CLASSIFY` 模型，优先选中 `preferredId`（无指定时沿用上次选择或第一个）并只保留一个引擎加载：`.tflite` 走 `TfliteEngine.load(path, threads, preferGpu)`（`preferGpu` 来自持久化 `fern_litert_prefs/gpu_enabled`：先用 legacy `Interpreter` 校验并读取 [1,H,W,3] float32 尺寸/类别数，再尝试 `LiteRtGpuSession`（`CompiledModel` + `Accelerator.GPU` + OpenCL），失败保留 legacy CPU/XNNPACK 并在 Runtime 标注回退）；`.pte` 走 `ExecuTorchEngine.load(path, threads)`（`Module.load(path, LOAD_MODE_FILE)` + 校验 `forward` 方法，固定契约输入 1×3×384×384 NCHW float32、输出 1000 类；扫描 `.pte` 前 64 KB 判断是否含 `QnnBackend`，QNN 导出自动走 Hexagon NPU，否则走 XNNPACK CPU）；`.onnx` 走 `OnnxClassifyEngine.load(path, threads)`（`OrtEnvironment.getEnvironment()` + `SessionOptions`：`IntraOpNumThreads(1..8)`、`InterOpNumThreads(1)`、`OptLevel.ALL_OPT`，按所选/保存的执行后端 `AUTO`（尝试 `addXnnpack(emptyMap())`，失败回退纯 CPU）/ `CPU` / `XNNPACK`（`addXnnpack(emptyMap())`，失败回退 CPU）/ `NNAPI`（`addNnapi()`，失败回退 CPU）/ `QNN`（`addQnn(mapOf("backend_type" to "htp"))`，失败回退 CPU）创建会话并在运行时字符串标注实际后端；`createSession` 后校验单输入单输出，`resolveIoDtype` 解析 float32 / float16 / int8 / uint8 类型，int8·uint8 侧用 `OnnxQuantParamReader` 解析标量 scale / zero_point 并校验范围，`OnnxClassifyContract.resolveInput` 按输入形状判定 NCHW `[1,3,H,W]` / NHWC `[1,H,W,3]`（动态 batch/边长按 1/224 归一），`resolveOutputCount` 按输出元素数确定类别数，按 dtype 分配直接缓冲：float32 `FloatBuffer`、float16 `ShortArray`/`ShortBuffer`、int8/uint8 `ByteArray`/`ByteBuffer`；外置权重 `.onnx` 与同名 `.onnx.data` 由 ORT 自动从同目录加载，缺少数据文件时转中文报错）。三种引擎都在模型目录（ExecuTorch / ONNX 依次查模型文件目录与上一级模型目录）扫描 `imagenet_classes.txt` / `labels.txt` / `classes.txt` 作为类别名；切换模型时先卸载另一引擎，同一模型不重复加载 → Photo Picker（`PickVisualMedia`）选图，`ImageDecoder` 按最长边 ≤ 1024 px 等比降采样预览 →「开始分类」：在 `Dispatchers.IO` 调用对应引擎 `classify(bitmap)`：TFLite 与 ONNX 拉伸缩放到 H×W；ExecuTorch 短边双线性缩放到 384 → 中心裁剪 384×384；均按 ImageNet mean `[0.485,0.456,0.406]` / std `[0.229,0.224,0.225]` 归一化（TFLite 写入 `FloatBuffer`，ExecuTorch 写入 NCHW `FloatArray`，ONNX 用 `OnnxClassifyContract.fillImageNet` 按 NCHW 平面或 NHWC 交错写入 `FloatArray`，再按输入 dtype 转成直接缓冲：float32 直接灌入 `FloatBuffer`、float16 经 `floatsToFloat16` 写入 `ShortBuffer`、int8/uint8 经 `quantizeNormalized`（`clamp(round(x/scale)+zp)`）写入 `ByteBuffer`）→ 解释器 / `LiteRtGpuSession`（GPU：`inputs[0].writeFloat/writeInt8` + `model.run` + `outputs[i].readFloat`） / `Module.execute("forward", EValue.from(Tensor.fromBlob(...)))` / `OnnxTensor.createTensor(env, buffer, shape, OnnxJavaType)` + `session.run(mapOf(inputName to tensor))` 推理 → 输出按 dtype 读回（float32 `FloatBuffer`、float16 `getShortBuffer` + `float16ToFloats`、int8/uint8 `getByteBuffer` + `dequantizeToFloat`）→ `ClassifyPostprocess.softmax` + `topK(5)`（标签缺失时回退「类别 #n」）→ 界面展示 Top-1 高亮、Top-5 概率条、预处理/推理耗时与输入布局。`onScreenHidden` 时取消观察，推理中则完成后自动 `unload()`，否则立即取消加载并卸载全部分类引擎；加载/推理返回后若页面已离开或已切换模型，会主动卸载过期模型避免占内存。ONNX 卸载时只关闭 `OrtSession`，不关闭进程级 `OrtEnvironment` 单例。
6. **目标检测**：从首页「目标检测」入口（或模型库已安装卡片 / 导入结果里的「检测」「开始检测」按钮）进入 → `DetectionViewModel.onScreenVisible(preferredId)` 筛选已安装的 `TFLITE` + `DETECT`（也允许 `.tflite` 分类模型试跑）模型并 `TfliteDetectionEngine.load(path, threads, preferGpu)`（校验 NHWC `[1,H,W,3]`、dtype ∈ float32/uint8/int8、量化 scale > 0；`allocateTensors()` 后校验 4 个输出为 `[1,N,4]` / `[1,N]` / `[1,N]` / `[1]`，用直接 `ByteBuffer` 承接；`preferGpu` 时尝试 `LiteRtGpuSession` 失败回退；标签按 `labels.txt` → `coco_labels.txt` → `classes.txt` → 内置 COCO 90 类顺序在模型目录与上一级目录查找）→ Photo Picker 选图（最长边 ≤ 1024 px 等比降采样）→「开始检测」：`Dispatchers.IO` 中 Canvas 拉伸到 W×H 并按 dtype 写输入（float32 `v/255*2-1`，uint8/int8 `real/scale + zeroPoint`）→ `runForMultipleInputsOutputs`（GPU 为 `inputs[0].writeInt8` + `model.run`）→ `DetectionPostprocess.pickDetailed`（阈值 0.35 起、坐标裁剪、按分数降序、最多 25 个，再做类别无关贪心 NMS：IoU > 0.45 的低分重叠框合并，`nmsDropped` 统计合并数量）→ 预览图用 Canvas 叠加检测框 + 标签 + 分数，滑杆调整阈值仅做显示过滤；结果卡「保存标注图到相册」调用 `DetectionAnnotator.render` 把当前可见框烧录到预览图副本并经 `GallerySaver` 写入 `Pictures/Fern/fern_detect_<ts>.png`；模型卡「导入 labels.txt」把校验后的标签写入模型目录 `labels.txt` 并 `loadModel(force=true)` 重载生效，「恢复默认标签」删除该文件后重载；`onScreenHidden` 与分类页一致的「离开卸载、推理中则完成后卸载」生命周期。
7. **图像分割**：从首页「图像分割」入口（或模型库已安装卡片 / 导入结果里的「分割」「开始分割」按钮）进入 → `SegmentationViewModel.onScreenVisible(preferredId)` 筛选已安装的 `TFLITE` +（`SEGMENT` 或 `CLASSIFY`）模型并优先选中 `preferredId` / 沿用上次选择 / 首个（`SEGMENT` 排前）→ `TfliteSegmentationEngine.load(path, threads, preferGpu)`（校验输入 float32 NHWC `[1,H,W,3]`、`allocateTensors()` 后校验单输出 float32 `[1,H,W,C]` 且 H/W 与输入一致、C ∈ 2..64；默认 XNNPACK CPU，`preferGpu` 时尝试 `LiteRtGpuSession` 失败回退；线程 `min(availableProcessors, 4)` 并限制在 1..8）→ Photo Picker（`PickVisualMedia`）选图，`ImageDecoder` 按最长边 ≤ 1024 px 等比降采样 →「开始分割」：在 `Dispatchers.IO` 中 Canvas 拉伸到 W×H、像素 / 255 写入 float32 NHWC 输入 → `runForMultipleInputsOutputs` 取 `[1,256,256,6]` logits（即输出 `[1,H,W,C]`） → `SegmentationPostprocess.argmaxMask`（NaN 不胜出、输入不足回退 0）+ `shares`（以有效像素为分母，含 0 占比类别）→ `overlayPixels` 把掩码最近邻放大到预览图尺寸并着色 → 预览图叠加半透明掩码，结果卡展示主类 Pill、人物主体占比、按占比降序的 6 类图例与百分比及耗时。`onScreenHidden` 与检测页一致的「离开卸载、推理中则完成后卸载」生命周期。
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

产物：`app\build\outputs\apk\debug\app-debug.apk`（debug clean 构建 **163,809,945 B / 约 156.2 MiB**（2026-12-19 外接 T2I 后全量测试 15 suites / 106 tests 通过；仅增量 `assembleDebug` 可能因打包空洞多约 10 MiB，记录体积请以 clean 构建为准），54 个 arm64-v8a `.so`，解压后原生库合计 318.7 MiB / 压缩 124.7 MiB；相比硬件加速调研前的 166,202,809 B 增加约 6.6 MiB）。主要原生库（最终 APK 打包时由 AGP strip）：`libQnnHtpPrepare.so` 80.1 MiB、`libsherpa-onnx-jni.so` 25.2 MiB、`libonnxruntime.so` 22.9 MiB（ONNX Runtime 1.29.0 QNN 版）、`liblitertlm_jni.so` 21.6 MiB、QNN HTP/DSP Skel/Stub 与 QNN 运行库 19 个（`libQnnHtpV68/69/73/75/79/81Skel.so`、`libQnnHtp/System/Gpu/Dsp.so` 等，解压后合计 181.2 MiB / 压缩 65.7 MiB，来自 `qnn-runtime:2.43.0`）、`libfern_ncnn_jni.so` 10.2 MiB、`libexecutorch.so` 8.4 MiB + `libqnn_executorch_backend.so` 1.05 MiB（ExecuTorch 1.5.1 QNN AAR，含 XNNPACK + QNN 后端）、`libLiteRt.so` 5.9 MiB + `libLiteRtClGlAccelerator.so` 4.0 MiB + `liblitert_jni.so` 0.23 MiB（LiteRT 2.5.0 + litert-gpu）、`libfern_llama_cpu.so` 5.2 MiB（CPU 静态基线）与 GGUF Snapdragon 运行时 12 个库（`libfern_llama_sd.so` 0.06 MiB、`libllama.so` 4.45 MiB、`libggml.so`、`libggml-base.so`、`libggml-cpu.so`、`libggml-opencl.so`、`libadreno-opencl-kernels.so`、`libggml-hexagon.so`、`libggml-htp-v73/75/79/81/85.so`，合计约 23 MiB 解压 / 10.8 MiB 压缩）、MNN 3.6.2 prebuilt 7 个 `.so` 合计约 8.2 MiB、`libc++_shared.so` 1.23 MiB、`libfbjni.so` 0.17 MiB、`libonnxruntime4j_jni.so` 0.08 MiB、`libfern_mnn_jni.so` 0.05 MiB、`libandroidx.graphics.path.so` 0.01 MiB。由于 `packaging.jniLibs.useLegacyPackaging = true`（QNN Skel/Stub 需以真实文件路径解压到 `nativeLibraryDir`），APK 内原生库采用 deflate 压缩存储，但安装后实际占用空间明显大于 APK 体积；体积优化（动态特性模块、仅保留目标 HTP Skel 等）未在本轮实施。
`litertlm-android` 选用 0.19.1 而非更新的 0.20/0.21：后者的 class 文件是 Java 25（major 69），AGP 8.10.1 的 D8 无法脱糖；0.19.1 为 Java 21，可直接打包。其元数据由 Kotlin 2.4 编译，故 `app/build.gradle.kts` 加了 `-Xskip-metadata-version-check` 并把传递依赖 `kotlin-reflect` 对齐到项目版本 2.2.21。LiteRT 使用 `com.google.ai.edge.litert:litert:2.5.0` + `com.google.ai.edge.litert:litert-gpu:2.5.0`：2.5.0 会引入 lifecycle 2.10.0 / guava / kotlinx-coroutines-guava 等传递依赖，但保留了 legacy `org.tensorflow.lite.Interpreter` API 且提供 `CompiledModel` GPU 加速器，已接入分类/检测/分割三页开关，真机数据见 `docs/accelerator-benchmark.md`。ExecuTorch 使用 `org.pytorch:executorch-android-qnn:1.5.1`（BSD-3-Clause）：AAR 含 XNNPACK 与 QNN 后端（`libexecutorch.so` + `libqnn_executorch_backend.so`），可加载原有 int8 XNNPACK `.pte`，也支持 QNN HTP 导出的 `.pte`；与 `executorch-android-vulkan` 共用同名 `libexecutorch.so` 互斥，切换后不再包含 Vulkan Delegate；传递依赖 `fbjni:0.7.0`（带 `libfbjni.so` 与 `libc++_shared.so`）与 `nativeloader:0.10.5`。fbjni AAR 自带的 `libc++_shared.so` 未进入最终 APK——实测 APK 内 `libc++_shared.so`（1,292,896 B）SHA-256 与 NDK 27 自带库 strip 后一致。ONNX Runtime 使用 `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0` 并显式加入 `com.qualcomm.qti:qnn-runtime:2.43.0` 覆盖其传递的 2.42.0（QNN 2.43 SDK 导出的 context binary 在 2.42 运行时会报 `expected magic number: 0x5678abcd but get: 0x2000000`，升级后 ONNX QNN 与 ExecuTorch QNN 均正常）；代价是打包 19 个 QNN 原生库且该 AAR 未内置 XNNPACK / NNAPI EP（两者在基准中显示 CPU 回退）。GGUF Snapdragon 运行时来自官方 `llama.cpp`（commit `0e66cad`）在 Docker 镜像 `ghcr.nju.edu.cn/snapdragon-toolchain/arm64-android:v0.8` 中的构建产物，许可证见 `third_party/licenses/LICENSE-adreno-opencl-kernels.txt` 与 `THIRD_PARTY_NOTICES.md`。Manifest 声明 `libcdsprpc.so` / `libadsprpc.so` / `libOpenCL.so` / `libvndksupport.so`，`FernApp` 设置 `ADSP_LIBRARY_PATH` 指向 `nativeLibraryDir`。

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
4d. **TFLite / LiteRT → 图像分类**：模型库选「MobileNetV4 Conv Small · LiteRT」（HF 镜像，14.4 MB，`.tflite` + `imagenet_classes.txt` 两个文件）→ 下载 → 已安装卡片点「分类」→ 模型与引擎卡片显示 `已加载`、`LiteRT 2.5.0 · CPU/XNNPACK · 4 线程 · 输入 1×224×224×3（NHWC）· 输出 1×1000 · 加载 N ms` 与 `类别标签：imagenet_classes.txt（1000 类）` →「选择图片」从 Photo Picker 选一张狗的照片 →「开始分类」→ 结果卡片显示 Top-1 标签与置信度、Top-5 概率条及 `推理 N ms（预处理 N ms）· 输入 224×224 float32 NHWC`（2026-12-18 真机选金毛照片得到 `golden retriever 66.4%`；2026-12-21 改为中心裁剪 + 面积重采样预处理后为 `golden retriever 94.3%`）；从模型库导入单个 `.tflite` 会按张量契约自动识别任务（`CLASSIFY` / `DETECT` / `SEGMENT` / `GENERIC`），只有分类模型会带「开始分类」入口，无标签文件时结果回退为「类别 #n」；离开页面再进入会重新加载模型。
4d2. **LiteRT 量化分类（int8）**：模型库选「MobileNetV4 Conv Small · int8 · LiteRT」（HF 镜像，4.0 MB，`model.tflite` + 经 `overrideRepo` 复用的 `imagenet_classes.txt`）→ 下载 → 已安装卡片点「分类」→ 模型与引擎卡片显示 `已加载`、`LiteRT 2.5.0 · CPU/XNNPACK · 4 线程 · 输入 1×224×224×3（int8（量化） NHWC）· 输出 1×1000 · 加载 N ms` 与 `类别标签：imagenet_classes.txt（1000 类）` → 选同一张金毛照片 →「开始分类」→ 结果卡片 Top-1 `golden retriever`（2026-12-21 真机引擎实测按概率归一化 0.9798，CPU 4 线程推理 2 ms；开启 GPU OpenCL 后 0.9757、推理 3 ms）、Top-5 概率条；结果 footer 标注 `输入 224×224 int8（量化） NHWC`；从模型库导入量化 `.tflite` 同样按 NHWC 形状契约识别任务。
4e. **ExecuTorch → 图像分类**：模型库选「EfficientNetV2-S · ExecuTorch」（HF 镜像，32.0 MB，`xnnpack/efficientnet_v2_s_xnnpack_int8.pte` + 共享标签 `imagenet_classes.txt`）→ 下载 → 已安装卡片点「分类」→ 模型与引擎卡片显示 `已加载`、`ExecuTorch 1.5.1 · XNNPACK（CPU） · 输入 1×3×384×384（NCHW）· 输出 1×1000 · 加载 N ms` 与 `类别标签：imagenet_classes.txt（1000 类）` → 选同一张金毛照片 →「开始分类」→ 结果卡片 Top-1 `golden retriever`（实测 78.3%）、Top-5 及 `推理 77 ms（预处理 34 ms）· 输入 384×384 float32 NCHW`；分类页模型胶囊可在 MobileNetV4 与 EfficientNetV2-S 间互切（切换时另一引擎自动卸载）；从模型库导入任意带 `ET12` 标识的 `.pte` 会识别为 B 级 `FlatBuffer 标识 ET12 @ offset 4` 并带「开始分类」入口（无标签显示「类别 #n」）；从某个模型卡片点「分类」进入时页面自动选中该模型。
4f. **LiteRT → 目标检测**：模型库选「EfficientDet-Lite0 · LiteRT」（HF 镜像，4.3 MB，单文件 `.tflite`）→ 下载 → 已安装卡片点「检测」→ 检测页只列出任务为 `DETECT` 的模型 → 检测页显示 `已加载`、`LiteRT 2.5.0 · 输入 [1,320,320,3]（UINT8）· 候选框 25 · 加载 N ms` 与标签来源行 →「选择图片」→「开始检测」→ 预览图叠加检测框与标签，结果卡显示 `高于阈值的 N 个目标（模型返回 25 个候选框）` 与每项分数、`推理 N ms（预处理 N ms）· 输入 320×320 uint8 NHWC · NMS IoU 0.45（合并 N 个重复框）`；拖动阈值滑杆只改变显示的目标数量；离开页面再进入会重新加载模型，导入单个含 4 输出 `Detection_PostProcess` 契约的 `.tflite` 会被识别为 `DETECT` 并出现「开始检测」入口。
4h. **目标检测补强（NMS / 保存标注图 / 自定义 labels.txt）**：在 4f 的结果卡点「保存标注图到相册」→ 提示 `已保存到相册：Pictures/Fern/fern_detect_<ts>.png（含 N 个检测框）`，相册中可见带框与 `类别 置信度%` 标签的标注图（与预览解码图同分辨率，最长边 ≤ 1024 px；Android 10+ 写入 `Pictures/Fern/` 无需存储权限；阈值下 0 个目标时按钮禁用并提示调低阈值）；在检测页模型卡点「导入 labels.txt」→ 系统文件选择器选一个每行一个类别名的 UTF-8 文本 → 模型目录写入 `labels.txt` 并自动重载，标签行变为 `类别标签：自定义 labels.txt（N 类，按行对应输出下标）`，重新检测后类别名按行替换；点「恢复默认标签」→ 删除 `labels.txt` 并重载，标签行回到 `内置 COCO 90 类`；导入空文件 / 超过 1000 行 / 超过 256 KB 的文件会显示 `导入标签失败：…` 且不影响现有标签。
4i. **ONNX Runtime → 图像分类**：模型库选「MobileNetV2 · ONNX」（HF 镜像，13.4 MB，`mobilenet_v2_Opset17.onnx` + 共享 `imagenet_classes.txt`）→ 下载 → 已安装卡片点「分类」→ 模型与引擎卡片显示 `已加载`、`ONNX Runtime 1.29.0 · CPU · 4 线程 · 输入 1×3×224×224（NCHW）· 输出 1×1000 · 加载 N ms` 与 `类别标签：imagenet_classes.txt（1000 类）` → 选一张狗的照片 →「开始分类」→ 结果卡片 Top-1 `golden retriever`（2026-12-19 真机实测 30.2%）、Top-5 及 `推理 N ms（预处理 N ms）· 输入 224×224 float32 NCHW · softmax over 1000 类 · 标签 imagenet_classes.txt`；分类页模型胶囊可在 `.tflite` / `.pte` / `.onnx` 分类模型间互切（切换时前一引擎自动卸载，切回 ONNX 可重新加载）；从模型库导入单个 `.onnx`（单输入单输出 float32，NCHW 或 NHWC、允许动态 batch/边长）会识别为 ONNX 并带「开始分类」入口（无标签文件时显示「类别 #n」），结构不符（如通道数不为 3）时显示 `ONNX Runtime 模型加载失败：…` 内联错误；离开页面再进入会重新加载模型。分类页 ONNX 模型信息卡新增「执行后端」行，五枚胶囊「自动 / CPU / XNNPACK / NNAPI / QNN NPU」切换后立即重载当前 ONNX 模型并在引擎卡片显示实际后端（当前 QNN 版 AAR 未内置 XNNPACK / NNAPI EP，选这两项会显示 `CPU（XNNPACK 回退）` / `CPU（NNAPI 回退）`；静态 QDQ 图选 QNN 会进入 HTP，动态 batch 图会静默回退 CPU）；int8·uint8 / float16 模型加载后模型信息卡与结果 footer 会标注输入 dtype（如 `float16`、`int8`、`uint8`）。
4g. **LiteRT → 图像分割**：模型库选「MediaPipe Selfie · LiteRT」（HF 镜像，15.6 MB，单文件 `selfie_multiclass.tflite`）→ 下载 → 已安装卡片点「分割」→ 分割页显示 `已加载`、`LiteRT 2.5.0 · CPU/XNNPACK · 输入 1×256×256×3（float32 NHWC）· 输出 1×256×256×6 · 6 类 · 加载 N ms` 与 `类别：内置 6 类（背景 / 头发 / 身体皮肤 / 面部皮肤 / 衣服 / 其他配饰）· 逐像素 argmax` →「选择图片」从 Photo Picker 选一张人像图 →「开始分割」→ 预览图叠加半透明彩色掩码（头发红 / 面部皮肤黄 / 身体皮肤橙 / 衣服蓝 / 背景无色），结果卡显示主类 Pill、`人物主体（非背景区域）占画面 N%，共 6 类逐像素分类`、按占比降序的 6 类色块图例与百分比及 `推理 N ms（预处理 N ms）· 输入 256×256 float32 NHWC · 掩码 256×256×6 · LiteRT 2.5.0 · CPU/XNNPACK`；离开页面再进入会重新加载模型；从模型库导入单个 `.tflite` 会按张量契约识别任务：`SEGMENT` 模型进入分割页，`DETECT` / `CLASSIFY` 不会混入分割页；历史版本一律登记为 `CLASSIFY` 的导入记录在首次进入模型库时自动重新探测迁移；离开页面再进入会重新加载模型；未安装模型时分割页提供「去模型库下载」按钮。
4g2. **LiteRT 量化分割（DeepLabV3 int8）**：模型库选「DeepLabV3 · int8 · LiteRT」（HF 镜像，1.0 MB，单文件 `model.tflite`）→ 下载 → 已安装卡片点「分割」→ 分割页显示 `已加载`、`LiteRT 2.5.0 · CPU/XNNPACK · 输入 1×257×257×3（int8（量化） NHWC）· 输出 1×257×257×21 · 21 类 · 加载 N ms` 与 `类别：内置 21 类（PASCAL VOC：背景 / 飞机 / 自行车 / … / 狗 / 人 / … / 电视）· 逐像素 argmax` → 选金毛照片 → 结果卡按占比显示 21 类中文图例与百分比（2026-12-21 真机引擎实测背景 67.1% / 狗 32.9%，GPU OpenCL 结果与 CPU 完全一致）、预览图叠加 21 类互异色半透明掩码；选人像图 → 背景 48.3% / 人 51.7%。
5. **语音**：模型库下载 SenseVoice-Small 与 VITS-zh-ll → 首页点「语音工具」等模型加载 → 授权麦克风 → 录音 → 识别结果卡片；输入文本 → 合成并播放。
6. **设置**：查看 SoC / 指令集 / 内存 / 推荐线程数 / 开源许可。

> realme RMX5010（ColorOS）上 `adb install -r` 会被系统安装向导拦截，改用 `adb push app-debug.apk /data/local/tmp/fern.apk` + `adb shell pm install -r /data/local/tmp/fern.apk` 可直接安装；`pm grant` 授予 `RECORD_AUDIO` 会被 ColorOS 拒绝，需在录音时点系统弹窗「使用时允许」。

### 真机实测记录（2026-12-18 ~ 12-19 · realme RMX5010 · Android 16 / API 36 · SM8750 · 14.75 GB RAM）

> 下表保留 2026-12-18 ~ 12-19 各功能落地时的实测记录与当时版本号；2026-12-19 的硬件加速调研与接入已将依赖升级为 LiteRT 2.5.0 + litert-gpu、ExecuTorch QNN AAR、ONNX Runtime QNN 1.29.0 + qnn-runtime 2.43.0，并把 GGUF Snapdragon（OpenCL/Hexagon）、LiteRT 2.5 GPU 页面、LiteRT-LM GPU 开关、ExecuTorch QNN NPU 接入应用，完整数据见 [`docs/accelerator-benchmark.md`](docs/accelerator-benchmark.md) 与下节「硬件加速调研与接入」。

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
| 页面生命周期 / 设置页（TFLite） | 首页快捷入口变为 2×2 卡片（开始对话 / 语音工具 / 图像超分 / 图像分类），Hero 显示「已安装 7 个模型 · 可对话 3 · 语音 2 · 超分 1 · 分类 1 · 格式识别 7」；设置页「推理引擎」新增 `LiteRT（TFLite） · litert 1.4.2 · libtensorflowlite_jni.so · CPU/XNNPACK 图像分类` |
| 内置下载 · ExecuTorch（HF 镜像） | 「EfficientNetV2-S · ExecuTorch」（32.0 MB，2 个文件）从 hf-mirror 下载成功（约 2 秒完成），落盘 `xnnpack/efficientnet_v2_s_xnnpack_int8.pte` 33,572,128 B + `imagenet_classes.txt` 10,472 B；卡片变「已安装到本机」并带 `PTE` 标签与「分类」按钮 |
| 图像分类（ExecuTorch 1.5.1 / XNNPACK） | 加载成功（首次约 22 ms，重进 35 ms），UI 显示 `ExecuTorch 1.5.1 · XNNPACK（CPU） · 输入 1×3×384×384（NCHW）· 输出 1×1000 · 加载 35 ms` 与 `类别标签：imagenet_classes.txt（1000 类）`；选金毛寻回犬照片（533×800）→ 预处理 34 ms、推理 77 ms（另一次预处理 4 ms / 推理 38 ms）→ Top-1 `golden retriever 78.3%`，Top-5 依次 `Labrador retriever 1.3%`、`tennis ball 0.5%`、`kuvasz 0.3%`、`chow 0.2%` |
| 双引擎切换 / 回归（TFLite） | 在分类页点胶囊切回 MobileNetV4：`LiteRT 1.4.2 · CPU/XNNPACK · 4 线程 · 输入 1×224×224×3（NHWC）· 输出 1×1000 · 加载 24 ms`，同一张金毛照片结果仍为 `golden retriever 66.4%`（4 ms / 预热 23 ms），说明 ExecuTorch 依赖引入与 `libc++_shared.so` 覆盖未破坏 LiteRT 路径 |
| ExecuTorch 本地导入 | 通过系统文件选择器导入单个 `fern_executorch_test.pte`（33,572,128 B）：识别为 `ExecuTorch / B · 文件头特征 / FlatBuffer 标识 ET12 @ offset 4`，目标引擎 `ExecuTorch 1.5.1（XNNPACK）`，容器 `FlatBuffer (ET12)`，登记为 `CLASSIFY` 并出现「开始分类」按钮；分类页胶囊切换 `fern_executorch_test.pte / EfficientNetV2-S · ExecuTorch`，从模型库该模型「分类」进入时自动选中导入模型，无标签文件时显示 `类别 #208`（ImageNet 索引 207 = golden retriever）/ 78.3%，推理 78 ms；UI「删除」后模型文件与索引记录同步移除（`imports/` 为空，records 回到 8 条） |
| 页面生命周期 / 设置页（ExecuTorch） | 首页 Hero 显示「已安装 8 个模型 · 可对话 3 · 语音 2 · 超分 1 · 分类 2 · 格式识别 7」，分类快捷卡片显示 `EfficientNetV2-S · ExecuTorch 已就绪`；设置页「推理引擎」新增 `ExecuTorch · executorch-android 1.5.1 · libexecutorch.so（含 XNNPACK）+ libfbjni.so · CPU 图像分类`；APK 共 17 个 arm64-v8a 原生库，`libc++_shared.so` 仍为 NDK 27 版本 |
| 内置下载 · 检测（HF 镜像） | 「EfficientDet-Lite0 · LiteRT」（4.3 MB，单文件）从 hf-mirror 下载成功，落盘 `efficientdet_lite0_detection.tflite` 4,561,184 B；卡片变「已安装到本机」并带「检测」按钮（注：首次下载时手机 Wi-Fi 掉线导致 DNS 解析失败，提示 `Unable to resolve host "hf-mirror.com"`，重连后点「重试」续传成功） |
| 目标检测（LiteRT 1.4.2 / CPU XNNPACK） | 加载成功（首次 50 ms，重进 9–23 ms），UI 显示 `LiteRT 1.4.2 · CPU/XNNPACK · 输入 1×320×320×3（uint8）· 候选框 25 · 加载 50 ms` 与 `类别标签：内置 COCO 90 类（输出下标 = labelmap id - 1）`；选相册里的狗照片（191×240）→「开始检测」→ 推理 16 ms（预处理 37 ms）→ 1 个目标 `dog 58%`（框 99% × 90%），预览图叠加检测框与 `dog 58%` 标签；阈值滑杆拖到 81% →「0 个目标（当前阈值下没有检测到目标）」，拖到 18% → 2 个目标（`dog 58%` + `keyboard 27%`），滑杆只影响显示不重推理 |
| 检测本地导入 / 模型切换 | 通过系统文件选择器导入单个 `efficientdet_lite0_detection.tflite`（4.3 MB）：识别为 `TFLite / LiteRT`（B 级，`FlatBuffer 标识 TFL3 @ offset 4`），登记为 CLASSIFY，导入结果卡与已安装卡片均出现「开始检测 / 检测」入口；从结果卡进入检测页自动选中导入模型，模型胶囊可在「EfficientDet-Lite0 · LiteRT」与导入模型间互切（切回内置加载 9 ms）；导入模型推理 18 ms（预处理 19 ms）→ 2 个目标 `dog 58%`、`keyboard 27%`；UI「删除」后提示 `已删除「efficientdet_lite0_detection.tflite」`，`imports/` 为空、已安装回到 1 条 |
| 页面入口 / 取消 / 设置页（检测） | 首页「目标检测」全宽快捷卡片显示 `EfficientDet-Lite0 · LiteRT 已就绪`，Hero 显示「已安装 1 个模型 · 可对话 0 · 语音 0 · 超分 0 · 分类 0 · 检测 1 · 格式识别 7」；从已安装卡片「检测」、首页卡片、导入结果卡「开始检测」三个入口进入均正常，离开再进入会重新加载模型；设置页「推理引擎」LiteRT 行显示 `litert 1.4.2 · libtensorflowlite_jni.so · 图像分类 + 目标检测（CPU/XNNPACK）`；首次冷启动曾因 `FernViewModelFactory` 缺少 `DetectionViewModel` 分支崩溃（`IllegalArgumentException: Unknown ViewModel class`），补齐后启动、进入检测页与多次切换均无 crash |
| 目标检测 · NMS 合并（回归） | 选相册里的金毛照片 `fern_dog.jpg`（533×800）回归：加载 25 ms，推理 16 ms（预处理 46 ms）→ 应用层 NMS IoU 0.45 合并 4 个重复框 → 阈值 35% 下显示 `1 个目标`（模型返回 25 个候选框）：`dog 85%`（框 78% × 65%），预览图只画一个 `dog 85%` 框（青色 `#00838F`，类别下标 17 % 6 = 5）；结果卡 footer 显示 `NMS IoU 0.45（合并 4 个重复框）`（自定义标签下再次检测：推理 22 ms、预处理 20 ms，同样合并 4 个重复框）；NMS 的 IoU 计算、类别无关/类别敏感合并、maxResults 截断与 `nmsDropped` 统计另由 `DetectionPostprocessTest` 的 `iou_computes_overlap_and_handles_degenerate_cases` / `nms_keeps_top_scoring_boxes_and_suppresses_overlaps` / `pickDetailed_merges_duplicate_boxes_and_reports_dropped` 覆盖 |
| 目标检测 · 保存标注图到相册 | 点「保存标注图到相册」→ 提示 `已保存到相册：Pictures/Fern/fern_detect_1797608405979.png（含 1 个检测框）`，落盘 615,117 B PNG（533×800），拉回查看框线与左上角标签底色一致、`dog 85%` 文字完整无裁切且框位于犬身范围内；自定义标签下再次保存得到 `fern_detect_1797608531946.png`（615,156 B），标签变为 `小狗 85%`；超分页经共用 `GallerySaver` 保存回归 `fern_upscale_1797608702944.png`（6,458,228 B，2132×3200，9226 ms / 12 块 Vulkan GPU）提示与落盘均正常（验证后删除临时下载的 Real-ESRGAN 模型，恢复 2 个已安装模型） |
| 目标检测 · 自定义 labels.txt | 准备 90 行测试标签（第 1 行 `人物`、第 18 行 `小狗`、第 77 行 `键盘`，其余 `class_<i>`）经检测页「导入 labels.txt」→ 系统文件选择器选中 `fern_labels_test.txt`（885 B）→ 模型目录写入规范化 `labels.txt`（794 B）并自动重载：标签行显示 `类别标签：自定义 labels.txt（90 类，按行对应输出下标）`，绿色提示 `已导入自定义标签「fern_labels_test.txt」（90 类），已按新标签重新加载模型`，出现「恢复默认标签」按钮；重新检测同一张狗图 → 目标显示 `小狗 85%`，footer 末尾为 `标签 labels.txt`；点「恢复默认标签」→ 提示 `已删除自定义 labels.txt，恢复默认标签`、`labels.txt` 从设备目录删除、标签行回到 `内置 COCO 90 类（输出下标 = labelmap id - 1）`、「恢复默认标签」按钮消失；再导入仅含空行的文件 → 显示 `导入标签失败：labels.txt 为空或不含有效类别名（每行一个类别）`，模型保持已加载、标签仍为 COCO 90 类（测试文件已从设备清理） |
| 内置下载 · 分割（HF 镜像） | 「MediaPipe Selfie · LiteRT」（15.6 MB，单文件）从 hf-mirror 下载成功（约 2 秒），落盘 `selfie_multiclass.tflite` 16,371,837 B，SHA-256 `c6748b12…e07e0e0` 与 hf-mirror 一致；卡片变「已安装到本机」并带「分割 / TFLite / LiteRT / Selfie Multiclass · 6 类 / 15.6 MB / 内存 ≥ 4 GB」标签与「分割」按钮，已安装索引记录 `task=SEGMENT` / `formatId=tflite`；模型库标题 `内置可下载模型（12）`，下载源仅 HF 镜像（仓库 `litert-community/MediaPipe-Selfie-Segmentation`） |
| 图像分割（MediaPipe Selfie Multiclass / LiteRT 1.4.2） | 加载成功（首次 58 ms，离开重进 44 / 35 / 29 ms），UI 显示 `LiteRT 1.4.2 · CPU/XNNPACK · 输入 1×256×256×3（float32 NHWC）· 输出 1×256×256×6 · 6 类 · 加载 58 ms` 与 `类别：内置 6 类（背景 / 头发 / 身体皮肤 / 面部皮肤 / 衣服 / 其他配饰）· 逐像素 argmax`；选模型仓示例人像图（199×188）→「开始分割」→ 推理 91 ms（预处理 22 ms），占比 背景 50.0% / 衣服 24.7% / 面部皮肤 10.3% / 头发 8.8% / 身体皮肤 6.2% / 其他（配饰）0.0%，与 Python ai-edge-litert 2.5.0 参考结果完全一致；真机截图确认头顶红色头发、黄色面部、橙色颈胸皮肤、蓝色衣服、背景无色 |
| 分割 · 非人像图片 | 选金毛犬照片（533×800）：推理 104 ms（预处理 13 ms）→ 背景 90.6% / 衣服 5.1% / 其他（配饰）2.9% / 头发 1.0% / 身体皮肤 0.3% / 面部皮肤 0.1%（人物主体 9.4%；Selfie 模型对人像以外内容会产生零散误分类，属模型能力限制；人物主体 < 1% 时界面显示「画面几乎全是背景」提示） |
| 分割本地导入 / 模型切换 / 错误提示 | 通过系统文件选择器导入 `fern_efficientdet_test.tflite`（4.3 MB，EfficientDet-Lite0）：识别为 `TFLite / LiteRT`（B 级，`FlatBuffer 标识 TFL3 @ offset 4`），登记为 CLASSIFY，导入结果卡出现「分类 / 检测 / 分割」，已安装卡片出现「分类 / 检测 / 分割 / 删除」；从该卡片「分割」进入分割页，模型胶囊列出 `MediaPipe Selfie · LiteRT` 与该导入模型（导入模型被自动选中），加载失败并显示 `分割模型加载失败：图像分割仅支持 float32 输入的 .tflite 模型（当前输入类型 UINT8）`（不崩溃）；点胶囊切回 MediaPipe Selfie 后加载 35 ms；UI「删除」导入模型并确认后提示 `已删除「fern_efficientdet_test.tflite」`，`imports/` 为空、已安装回到 2 条、`installed.json` 仅剩 EfficientDet 与 MediaPipe Selfie |
| 页面入口 / 生命周期 / 设置页（分割） | 首页快捷入口为 2×2 卡片 + 两条全宽卡片（「目标检测」「图像分割」），分割卡片显示 `MediaPipe Selfie · LiteRT 已就绪`（未安装时显示 `下载 MediaPipe Selfie（约 15.6 MB），6 类人像区域着色`），Hero 显示「已安装 2 个模型 · 可对话 0 · 语音 0 · 超分 0 · 分类 0 · 检测 1 · 分割 1 · 格式识别 7」；从首页卡片、已安装卡片「分割」、导入结果卡「开始分割」三个入口进入均正常，离开再进入会卸载并重新加载模型；设置页「推理引擎」LiteRT 行显示 `litert 1.4.2 · libtensorflowlite_jni.so · 图像分类 + 目标检测 + 图像分割（CPU/XNNPACK）` |
| 内置下载 · ONNX 分类（HF 镜像） | 「MobileNetV2 · ONNX」（13.4 MB，2 个文件）从 hf-mirror 下载成功（约 5 秒），落盘 `mobilenet_v2_Opset17.onnx` 13,992,248 B + `imagenet_classes.txt` 10,472 B（与本地下载副本 SHA-256 `1acdc7323ff91c6e47866b8507af26514b1c2d94f765afc0d210277ea084eb47` 一致）；卡片带「分类 / ONNX」标签并变为「已安装到本机」，已安装索引记录 `task=CLASSIFY` / `formatId=onnx`；模型库标题 `内置可下载模型（13）`，下载源仅 HF 镜像（仓库 `onnxmodelzoo/mobilenet_v2_Opset17`） |
| 图像分类（ONNX Runtime 1.20.0 / MobileNetV2 Opset17） | 加载成功（首次 71 ms；与 TFLite 互切后重载 41 ms），UI 显示 `ONNX Runtime 1.20.0 · CPU · 4 线程 · 输入 1×3×224×224（NCHW）· 输出 1×1000 · 加载 71 ms` 与 `类别标签：imagenet_classes.txt（1000 类）`；选金毛照片 `fern_dog.jpg`（533×800）→ 推理 18 ms（预处理 12 ms；重进后 16 ms / 9 ms）→ Top-1 `golden retriever 30.2%`，Top-5 依次 `Labrador retriever 2.7%`、`kuvasz 1.6%`、`Pembroke 1.2%`、`chow 1.0%`，footer `推理 18 ms（预处理 12 ms）· 输入 224×224 float32 NCHW · softmax over 1000 类 · 标签 imagenet_classes.txt`；本地 Python onnxruntime 1.20.0 用 PIL 双线性拉伸 224×224 参考推理为 `golden retriever 60.2%`（Top-5 类别一致），端侧 Canvas 缩放滤波导致概率数值略低但 Top-1 相同 |
| 三引擎切换 / 回归（TFLite） | 临时下载 MobileNetV4 Conv Small · LiteRT 后在分类页胶囊 `MobileNetV2 · ONNX` → `MobileNetV4 Conv Small · LiteRT` 互切：TFLite 加载 35 ms，显示 `LiteRT 1.4.2 · CPU/XNNPACK · 4 线程 · 输入 1×224×224×3（NHWC）· 输出 1×1000`，同一张金毛照片结果 `golden retriever 74.7%`（推理 6 ms / 预处理 24 ms，Top-5 `chow 5.0%`、`Labrador retriever 2.9%`、`kuvasz 0.9%`、`cocker spaniel 0.7%`）；再切回 ONNX 重新加载 41 ms 并再次推理仍为 `golden retriever 30.2%`（16 ms / 9 ms），说明引入 `libonnxruntime.so` 未破坏 LiteRT 路径，ONNX 卸载后可重复加载 |
| ONNX 本地导入 / NHWC / 动态尺寸 / 错误提示 | 经系统文件选择器导入 3 个自制小模型（均识别为 `ONNX`，A 级 `protobuf 结构 + 扩展名`，目标引擎 `ONNX Runtime（Java）/ sherpa-onnx（JNI）`，登记为 `CLASSIFY`，卡片与导入结果出现「分类 / 开始分类」）：① `fern_onnx_nhwc.onnx`（152 B，输入 `images [1,224,224,3]` NHWC → 输出 `[1]`）→ 加载 7 ms，`输入 1×224×224×3（NHWC）· 输出 1`、无标签提示，推理 0 ms / 预处理 12 ms → `1 类 · 类别 #1 100.0%`，footer `输入 224×224 float32 NHWC · softmax over 1 类 · 无标签文件`；② `fern_onnx_dynamic.onnx`（174 B，输入 `[batch,3,height,width]` 动态 → 输出 `[batch,3,1,1]`）→ 加载 2 ms，`输入 1×3×224×224（NCHW）· 输出 1×3×1×1`，推理 0 ms / 预处理 2 ms → `3 类 · 类别 #1 38.8% / 类别 #2 33.4% / 类别 #3 27.8%`；③ `fern_onnx_bad_channels.onnx`（119 B，输入 `[1,1,224,224]`）→ 状态 `未加载`，内联错误 `ONNX Runtime 模型加载失败：ONNX 图像分类仅支持 3 通道 RGB 输入（NCHW [1,3,H,W] 或 NHWC [1,H,W,3]），当前输入形状 [1, 1, 224, 224]`，不崩溃；验证后逐个经 UI「删除」并确认，`imports/` 为空、`installed.json` 与模型目录回到 2 条（EfficientDet + MediaPipe Selfie），`/sdcard/Download` 测试模型已清理 |
| 页面入口 / 设置页（ONNX Runtime） | 首页 Hero 副标题更新为 `GGUF / LiteRT-LM / MNN 对话 · ONNX 语音 · ncnn 图像超分 · LiteRT / ExecuTorch / ONNX 分类 · EfficientDet 目标检测 · LiteRT 图像分割 · 7 种端侧模型格式识别`，图像分类卡片未安装时显示 `下载 TFLite / ExecuTorch / ONNX 分类模型`；分类页副标题显示 `TFLite / LiteRT、ExecuTorch 与 ONNX Runtime 三引擎离线分类 · 全流程本机推理不上传图片`，空状态提示列出 `MobileNetV2 · ONNX（约 14 MB）`；ONNX 模型加载页 footer 显示 `ONNX Runtime 1.20.0 · CPU · 4 线程`；设置页「推理引擎」新增 `ONNX Runtime · onnxruntime-android 1.20.0 · libonnxruntime.so + libonnxruntime4j_jni.so · CPU 图像分类`；APK 共 19 个 arm64-v8a 原生库（新增 `libonnxruntime.so` 17,571,152 B + `libonnxruntime4j_jni.so` 82,056 B；APK 155,404,496 B），`libc++_shared.so` 仍为 NDK 27 版本（1,292,896 B）；验证后删除临时模型，恢复 2 个已安装模型（Hero「已安装 2 个模型 · 可对话 0 · 语音 0 · 超分 0 · 分类 0 · 检测 1 · 分割 1 · 格式识别 7」） |
| ONNX 量化模型（内部 QDQ）与多模型切换 | 经系统文件选择器一次多选导入 5 个 ONNX 模型（`fern_onnx_noquant.onnx`、`fern_onnx_qio.onnx`、`fern_onnx_u8in_f16out.onnx`、`fern_onnx_f16io.onnx`、`mobilenetv2-12-int8.onnx`，3.66 MB）→ 提示 `已导入 5 个文件`，全部登记为 ONNX / CLASSIFY；分类页模型胶囊行可横向滑动切换 7 个 ONNX 模型（`mobilenetv2-12-int8.onnx` 至 `fern_onnx_noquant.onnx`）。选中官方 `mobilenetv2-12-int8.onnx`（float32 I/O，内部 QDQ/QLinear）：默认「自动」创建 `XNNPACK+CPU` 会话，加载 46 ms，显示 `输入 1×3×224×224（NCHW · float32）· 输出 1×1000` 与 `类别标签：imagenet_classes.txt（1000 类）`；金毛照片推理 10 ms（预处理 15 ms）→ Top-1 `golden retriever 84.8%`（Top-5 `Labrador retriever 6.5%`、`ice bear 5.6%`、`cocker spaniel 0.8%`、`chow 0.4%`）；切到 `NNAPI+CPU` 加载 22 ms、推理 6 ms（预处理 2 ms），Top-1 仍为 `golden retriever 84.8%` |
| ONNX 量化 / float16 I/O 自制模型 | 三个自制小模型分别在 ONNX Runtime 1.20.0 / XNNPACK+CPU 上加载并推理成功，结果与 Python onnxruntime 1.32.0 参考一致：① `fern_onnx_qio.onnx`（输入 `x [1,3,224,224] INT8`，DequantizeLinear(scale=0.02, zp=0) → ReduceMean → QuantizeLinear(scale=0.1, zp=10)，输出 `y [1,3] UINT8`）→ 加载 12 ms，显示 `输入 1×3×224×224（NCHW · int8（量化））· 输出 1×3`，图像量化为 int8、uint8 输出反量化后再 softmax：推理 0 ms（预处理 49 ms）→ `tench 40.2% / goldfish 32.9% / great white shark 26.9%`，footer `输入 224×224 int8（量化） NCHW · softmax over 3 类`；② `fern_onnx_u8in_f16out.onnx`（输入 `x [1,224,224,3] UINT8` NHWC，zp=128 → DequantizeLinear → ReduceMean → Cast FLOAT16，输出 `[1,3] FLOAT16`）→ 加载 24 ms，显示 `输入 1×224×224×3（NHWC · uint8（量化））· 输出 1×3`，推理 0 ms（预处理 21 ms）→ `tench 40.4% / goldfish 32.7% / great white shark 26.9%`，footer `输入 224×224 uint8（量化） NHWC`；③ `fern_onnx_f16io.onnx`（输入 `[1,3,224,224] FLOAT16` → Cast FLOAT → ReduceMean → Cast FLOAT16，输出 `[1,3] FLOAT16`）→ 加载 8 ms，显示 `输入 1×3×224×224（NCHW · float16）· 输出 1×3`，推理 0 ms（预处理 30 ms）→ `tench 40.4% / goldfish 32.7% / great white shark 26.9%`，footer `输入 224×224 float16 NCHW`。④ `fern_onnx_noquant.onnx`（INT8 输入但图中无任何量化参数）→ 状态 `未加载`，内联中文错误 `ONNX Runtime 模型加载失败：ONNX 量化输入（int8）缺少量化参数：模型图中未找到输入张量的 scale / zero_point（支持 graph 量化注解，或首层 DequantizeLinear / QLinearConv / QLinearMatMul 等算子引用初始化的 scale 与 zero_point）`，不崩溃 |
| ONNX 执行后端切换（自动 / CPU / XNNPACK / NNAPI） | 在 `fern_onnx_f16io.onnx` 上依次点选四枚胶囊并自动重载：`自动` → `ONNX Runtime 1.20.0 · XNNPACK+CPU · 4 线程 · 输入 1×3×224×224（NCHW · float16）· 输出 1×3 · 加载 9 ms`；`CPU` → `CPU · 4 线程 · 加载 6 ms`；`XNNPACK` → `XNNPACK+CPU · 加载 9 ms`；`NNAPI` → `NNAPI+CPU · 4 线程 · 加载 16 ms`，NNAPI 下推理 7 ms（预处理 6 ms）→ 结果 `tench 40.4% / goldfish 32.7% / great white shark 26.9%` 与自动/CPU/XNNPACK 一致；`fern_onnx_ext.onnx` 在 NNAPI+CPU 下加载 8 ms，`mobilenetv2-12-int8.onnx` 在 NNAPI+CPU 下加载 22 ms、推理 6 ms 均正常；修改后端后状态持久化到 `fern_litert_prefs/onnx_backend`（`OnnxExecutionBackend.name`），下次启动读取并同步到引擎，并在下次加载生效 |
| ONNX 外置权重 `.onnx.data`（缺失报错 / 单导关联 / 多选导入 / 删除） | ① 仅导入 `fern_onnx_ext.onnx`（216 B，权重 W 存于 external data `fern_onnx_ext.onnx.data`）后打开分类页 → `未加载`，中文错误 `ONNX Runtime 模型加载失败：ONNX 模型缺少外置权重文件（.onnx.data）：请将同名 .onnx.data 与 .onnx 一起导入（放在同一目录）；原始错误：java.io.IOException: External data path validation failed for initializer: W ...`（不崩溃）；② 删除该模型后仅导入孤立 `lone.onnx.data`（48 B）→ 识别结果卡显示错误 `已保存外置权重 lone.onnx.data，但未找到同名 .onnx 模型：请把同名的 .onnx 与本文件一起多选导入（或先导入 .onnx 再导入本文件）`，未登记为新模型；③ 先导入 `fern_onnx_ext.onnx` 再单独导入 `fern_onnx_ext.onnx.data` → 自动关联成功，索引更新为 `264 B` 且 summary 追加 `含外置权重 fern_onnx_ext.onnx.data（48 B）`，分类页加载 `XNNPACK+CPU · 加载 44 ms / 28 ms`，输出 `1×4`，金毛照片推理 14 ms（预处理 12 ms）→ Top-1 `类别 #2 34.9%`（Top-5 `类别 #2 34.9% / 类别 #1 27.1% / 类别 #4 26.5% / 类别 #3 11.5%`，无标签文件时）；④ 删除模型后 `imports/` 中 `fern_onnx_ext.onnx` 与 `fern_onnx_ext.onnx.data` 同时移除；⑤ 再次经文件选择器同时多选 `fern_onnx_ext.onnx` + `fern_onnx_ext.onnx.data` → 导入结果合并为 `fern_onnx_ext.onnx + fern_onnx_ext.onnx.data`（`ONNX 模型 · IR 8 · opset ai.onnx v17 · 2 节点`），索引为 1 条 `import-fern_onnx_ext.onnx`（264 B，含外置权重），分类页加载 `NNAPI+CPU · 加载 8 ms` 成功 |
| 页面布局 / 设置页（量化 / float16 / EP / 外置权重） | 分类页模型胶囊行改为横向滚动（7 个 ONNX 模型可横滑找到全部胶囊，不再被截断）；「执行后端」标签独占一行，四枚胶囊 `● 自动 / ○ CPU / ○ XNNPACK / ○ NNAPI` 在 1264 px 宽屏上完整显示（修复首版 NNAPI 胶囊被挤成省略号的问题）；设置页「推理引擎」ONNX Runtime 行更新为 `onnxruntime-android 1.20.0 · libonnxruntime.so + libonnxruntime4j_jni.so · 图像分类（CPU / XNNPACK / NNAPI，float32 / float16 / int8·uint8 量化，支持 .onnx.data 外置权重）`；`OnnxClassifyContractTest` 7 项 + `OnnxQuantParamReaderTest` 4 项 + `ModelProbeTest` 18 项等共 53 项 JVM 单测通过，Debug APK 155,404,496 B（19 个 arm64-v8a 原生库不变）；验证后清理导入的 7 个 ONNX 测试模型、`imagenet_classes.txt` 与 `/sdcard/Download/FernTest`，恢复 2 个已安装模型（EfficientDet + MediaPipe Selfie），未发布新版本 |
| 移除未支持格式占位（7 种格式） | 删除未支持格式的枚举项、探测分支、占位适配器、格式徽标颜色分支、UI 占位徽标与导入示例/提示，未知文件 else 分支同步清理；首页 Hero 副标题与静默 Pill 改为动态计数 `7 种端侧模型格式识别` / `格式识别 7`，「支持的 7 种端侧模型格式」卡片仅列 GGUF / LiteRT-LM / TFLite / LiteRT / ONNX / MNN / ncnn / ExecuTorch 且全部「可用」；模型库副标题 `导入本地 7 种端侧格式`、导入卡示例 `.gguf / .onnx / .litertlm / .tflite / .mnn / .param / .pte 等`；未识别文件不再落盘、不登记为模型（`imports/` 保持为空、`installed.json` 仍 2 条），导入结果卡显示 `未知格式`、`未识别为 7 种端侧模型格式之一`、警告仅列支持的 7 种格式及 `未匹配到 7 种端侧格式，未导入该文件。`；`ModelProbeTest` 新增 `all_seven_formats_are_declared_and_runnable` 与 `unknown_file_lists_only_supported_formats`，全仓检索旧占位标识、旧计数与旧占位文案均为 0 命中；真机 RMX5010 安装新 Debug APK 完成首页、模型库与未知文件导入验证，53 项单测通过，未发布新版本 |


### 硬件加速调研与接入（2026-12-19 · 真机实测 · 不发布新版本）

先逐个格式调研现成的 GPU / NPU 方案并采集前后对比，再把质量/功能优先、验证通过的方案接入 Fern；随后完成适配性加固与 APK 体积优化（见下）。详细表格、口径与复现命令见 [`docs/accelerator-benchmark.md`](docs/accelerator-benchmark.md)。核心结果：

| 格式 | 方案 | 启用前 → 启用后 | 接入状态 |
| --- | --- | --- | --- |
| GGUF | llama.cpp 官方 Snapdragon 工具链（OpenCL / Hexagon HTP0） | 应用内 CPU 48.37 tok/s → HTP0 104.61–106.22 tok/s（load 599 ms）；`llama-bench` CPU pp64 332.82 / tg32 41.49 → GPUOpenCL 1191.91 / 71.32 → HTP0 3618.97 / 114.74 tok/s；OpenCL 首次加载约 29.6 s | ✅ 已接入 APK：新增 `libfern_llama_sd.so` + 12 个 Snapdragon 运行时库，双 JNI；对话页「GGUF 后端」下拉（自动 / CPU / OpenCL GPU / Hexagon NPU，AUTO 优先 HTP0） |
| LiteRT（分类/检测/分割） | LiteRT 2.5.0 `CompiledModel` GPU（OpenCL） | 页面引擎：分类 9 → 1 ms（load 443 ms）、分割 129 → 5 ms（load 976 ms）、检测 12 → 7 ms（load 1079 ms）；直接基准分割约 25×、检测约 2.1× | ✅ 已接入：三页新增「GPU 加速（OpenCL）」开关并持久化，失败回退 CPU/XNNPACK；检测 266/267 节点加速（1 节点回退），CPU/GPU 最高分一致 |
| LiteRT-LM | 0.19.1 `Backend.GPU()` | decode 58–60 → 82–96 tok/s（+45–65%）；load 774 ms → 2896–4352 ms | ✅ 已接入：对话页「GPU 加速（OpenCL）」开关 + 持久化，失败自动回退 CPU 并在实际后端标注 |
| ExecuTorch | `executorch-android-qnn:1.5.1` + QNN SDK 2.43 导出的 HTP `.pte` | XNNPACK fp32 100 ms → QNN HTP 7 ms（约 14.3×）；相对 int8 XNNPACK 37 ms 约 5.3×（跨精度）；模型 45.5 MB vs 85.2 MB；Top-1 与 XNNPACK fp32 一致（`类别 #777 0.001`） | ✅ 已接入：依赖切 QNN AAR（替换 Vulkan AAR）+ `qnn-runtime:2.43.0`；QNN `.pte` 自动识别走 Hexagon NPU，XNNPACK `.pte` 仍走 CPU |
| MNN | `backend_type=opencl`（`thread_num=68`） | CPU prefill 95–107 ms / decode 105–112 tok/s → OpenCL 稳态 prefill 60 ms / decode 91–94 tok/s；首次 prefill 1206 ms | ⏸ 小模型 decode 反而慢，默认保持 CPU；`preferOpenCl` 参数保留，不暴露 UI |
| ncnn | 既有 Vulkan 后端（补充 512² 大图） | 256²：1624 → 1329 ms；512²：6432 → 4655 ms（约 +28%）；load +1.2 s | ✅ 原 UI 已默认 Vulkan 优先、失败回退 CPU |
| ONNX | `onnxruntime-android-qnn:1.29.0` + `qnn-runtime:2.43.0` + QNN HTP | CPU load 17–18 ms / infer 1–2 ms / Top-1 0.805 → QNN HTP load 475 ms / infer 1 ms / Top-1 0.849（静态 QDQ 图） | ✅ 已接入手动可选「QNN NPU」；qnn-runtime 升级到 2.43.0 后回归通过；动态 batch 图静默回退 CPU，XNNPACK/NNAPI 显示 CPU 回退 |

最终 Debug APK 为 **163,573,224 B（约 156.0 MiB，arm64-v8a，53 个 `.so`）**：原生库压缩后约 128.5 MB、`classes*.dex` 约 34.5 MB、其余资源约 0.53 MB。62 项 JVM 单测通过（0 失败）；最终 APK 在 RMX5010 上通过 `benchmarkImageModels`（含 ONNX QNN `QNN HTP+CPU` 1 ms / Top-1 0.849）、`GpuPageVerificationInstrumentedTest`（3 项）、`benchmarkExecuTorchQnn`（QNN NPU 7 ms）、`benchmarkGgufHtp`（HTP0 105.0–106.2 tok/s，load 666 ms）以及适配性降级回归 `AdaptabilityFallbackInstrumentedTest`（5 项全过），启动应用无崩溃。本轮未创建 tag / Release。


### 适配性矩阵与降级行为（2026-12-19）

为保证不止在 RMX5010（Qualcomm SM8750）上可用，`DeviceCapability` 新增 `socVendor` / `isArm64` / `supportsOpenCl` / `supportsVulkan` 探测，并把「设备平台前提」下沉到各引擎；设置页新增「加速适配」卡片直接展示当前设备判定：

| 后端 | Qualcomm arm64 | 其他 arm64（MediaTek / Exynos / Tensor 等） | 失败 / 缺库时 |
| --- | --- | --- | --- |
| GGUF Snapdragon 运行时 | AUTO：HTP0 → OpenCL → CPU；可手动选 CPU / OpenCL / HTP | 直接跳过 Snapdragon 运行时，仅 CPU 静态库；下拉项标「当前设备不可用，将回退 CPU」 | 任何加载失败继续回退 CPU 静态库 |
| LiteRT 2.5 GPU（分类/检测/分割） | 可选 OpenCL GPU | 可选 OpenCL GPU（不依赖 SoC 厂商） | GPU 会话创建失败自动回退 CPU/XNNPACK 并标注「GPU 不可用回退」 |
| LiteRT-LM GPU | 可选 OpenCL GPU | 可选 OpenCL GPU（不依赖 SoC 厂商） | GPU 初始化失败释放资源后重试 CPU，后端标「CPU（GPU 加载失败回退）」 |
| ONNX QNN NPU | 可选 QNN NPU（失败回退 CPU） | 不进入 QNN EP，直接 CPU，标签「CPU（非 Qualcomm 设备，QNN 不可用回退）」 | 其他 EP 失败各自回退 CPU |
| ExecuTorch QNN `.pte` | 需 Qualcomm arm64 且 HTP 匹配 | 在 `Module.load` 前拒绝并提示改用 XNNPACK 版 `.pte` | Qualcomm 上加载失败提示 context binary 与导出 SoC/HTP 绑定；XNNPACK `.pte` 始终可走 CPU |
| ncnn Vulkan / CPU | 支持 | 支持（按设备 Vulkan 能力） | Vulkan 加载/推理失败回退 CPU |

- 适配性真机模拟回归（`AdaptabilityFallbackInstrumentedTest`）：非 Qualcomm 策略下 GGUF 实际走 `CPU 静态`、ONNX 选择 QNN 实际回退 `CPU（非 Qualcomm 设备，QNN 不可用回退）`、ExecuTorch QNN `.pte` 被前置拒绝而 XNNPACK `.pte` 正常加载、LiteRT 模拟 GPU 初始化失败显示 `GPU 不可用回退`；本机能力探测为 `QUALCOMM / QTI SM8750 / arm64 / OpenCL=true / Vulkan=true`。
- 适配性边界：APK 仅打包 `arm64-v8a`（`minSdk 28`），32 位或 x86 设备无法安装；QNN `.pte` / context binary 与导出 SoC、HTP 架构绑定，SM8750 导出物不保证其他骁龙机型可用；`OpenCL` 探测仅作 UI 提示，最终以引擎运行时回退为准。

详细记录与测试日志见 [`docs/accelerator-benchmark.md`](docs/accelerator-benchmark.md) 的「适配性审计与降级回归」一节。


### 模型接入审查与修复（2026-12-19 · 未发布新版本）

按审查清单逐项落地：2 个 P1、5 个 P2 与若干 P3。

| 优先级 | 问题 | 修复 |
| --- | --- | --- |
| P1-1 | 下载/登记只比长度，无内容校验；206 续传不校验起点；暂停最长等 60s 读超时；`refresh()` 只检查入口存在 | 目录 13 个模型全部填入已核对的真实 SHA-256（`RemoteFile.sha256` 必填）；`DownloadManager` 跳过已有文件须同时匹配大小与 SHA-256，大小/哈希校验移入重试循环（不符删除 `.part` 整文件重下，最多 3 次），206 校验 `Content-Range` 起点；改用 OkHttp 异步回调 + `suspendCancellableCoroutine`，取消时立即 `call.cancel()` 打断阻塞读；`ModelStore.registerCatalog` 严格校验全部文件大小+SHA-256，`refresh()` 校验目录全文件、导入 ncnn `.bin`、ONNX `.onnx.data` 配套；索引原子替换（回退覆盖）、损坏索引备份 `installed.json.corrupt`、删除路径边界收紧（canonical 根目录/imports 双校验，禁止删根） |
| P1-2 | VITS-zh-ll 许可证元数据写 Apache-2.0 与上游未声明矛盾，UI 不展示 | 目录元数据改为「未声明（上游未声明许可证，仅建议个人学习）」，SenseVoice 写清 FunASR MODEL_LICENSE 署名要求；模型库目录卡片显示「许可证：…」 |
| P2-1 | 导入 `.tflite` 一律登记 CLASSIFY，分类卡片额外显示检测/分割入口 | 新增 `TfliteTaskProbe`：纯规则由形状契约推断 `CLASSIFY` / `DETECT` / `SEGMENT` / `GENERIC`（真机用 LiteRT 解释器读取 shape），导入与历史记录迁移共用；`ImportOutcome` 与已安装卡片按任务收敛入口，移除 TFLITE+CLASSIFY 的额外检测/分割按钮；检测/分割页仅列 `DETECT` / `SEGMENT` |
| P2-2 | `.task` 虚假支持（扩展名声明支持但探测只认 TFL3/ET12） | `ModelFormat.TFLITE.extensions` 去掉 `task`，探测文案统一为 `.tflite`；`.task` 明确返回 `UNKNOWN` 并提示改用 `.tflite` |
| P2-3 | 「可直接加载运行」文案过乐观（MNN 单文件、语音 ONNX、跨任务等） | `ProbeResult.canRunNow` 不再把独立 `.onnx.data` 与单文件 MNN 标为可运行；导入结果卡按格式+任务给出收敛后的文案（MNN 单文件仅保存、ONNX/ExecuTorch/TFLite 契约提示、GENERIC 仅保存） |
| P2-4 | ONNX 执行后端未真正持久化 | `ImageClassifyViewModel` 初始化读取 `fern_litert_prefs/onnx_backend` 并同步 `OnnxClassifyEngine.backend`，切换时写回 SharedPreferences |
| P2-5 | 低内存设备加载 LLM 无门槛 | 新增纯函数 `ModelMemoryGuard`（LLM 预留 max(512 MiB, size/3)，其它 256 MiB），`ChatViewModel.ensureModel` 加载前用 `ActivityManager.MemoryInfo.availMem` 检查，不足直接中文报错，不触发原生 OOM |
| P3 | 索引/路径/临时重名与测试缺口 | `saveIndex` 原子替换、`readIndex` 损坏备份；`copyToTemp` 同批次重名文件放独立临时子目录避免互相覆盖；新增 JVM 测试 `DownloadManagerTest`（8 项）、`ModelStoreTest`（5 项）、`TfliteTaskProbeTest`（7 项）、`ModelMemoryGuardTest`（5 项）与真机 `ModelStoreTfliteInstrumentedTest`（覆盖真实 MobileNetV4 / EfficientDet / Selfie 任务识别与历史迁移） |

测试结果：JVM 单测共 **89 项全部通过**（新增 8 项 DownloadManager、5 项 ModelStore、7 项 TfliteTaskProbe、5 项 ModelMemoryGuard；ModelProbeTest 新增 `.task` 拒绝用例并更新 MNN / 外置权重断言，ModelCatalogTest 新增 SHA-256 与许可证断言）；RMX5010 真机仪器化测试全部通过：`ModelStoreTfliteInstrumentedTest` 2 项（真实 MobileNetV4 / EfficientDet / Selfie 任务识别 + 历史 CLASSIFY 迁移）、`AdaptabilityFallbackInstrumentedTest` 5 项、`GpuPageVerificationInstrumentedTest` 3 项、`AccelBenchmarkInstrumentedTest` 18 项、`DetectionEngineInstrumentedTest` 1 项；升级安装后原有 6 个已安装模型在更严格过滤下仍全部可见，`mobilenetv4.tflite` 旧摘要已自动迁移为「TFLite / LiteRT 图像分类模型（float32 NHWC 输入、1~3 维 float32 输出）」，模型库卡片只保留单一「分类」入口并显示许可证行，启动无崩溃。Debug APK 163,597,976 B；本轮不创建 tag / Release。


### 更大规模 GGUF 模型实测（2026-12-19 · RMX5010）

在 14.75 GiB RAM 的 RMX5010 上，用与对话页一致的 Qwen3 `/no_think` 系统提示对 5 个 GGUF 模型做 CPU / OpenCL / Hexagon HTP0 三后端实测（固定 n_ctx=2048、maxTokens=128；`P1` 为「用一句话介绍你自己」，`P2` 为「9.11 和 9.9 哪个大？说明理由」；缺失模型会跳过）：

| 模型（Q4_K_M） | 文件大小 | 加载 CPU / OpenCL / HTP0 | 生成 CPU / OpenCL / HTP0（tok/s） | 生成表现 |
| --- | --- | --- | --- | --- |
| Qwen3-0.6B | 378 MiB | 0.37 / 2.32 / 0.51 s | 48–52 / 68–71 / 105–107 | 小数比较答错（称 9.11 大于 9.9） |
| Qwen3-1.7B | 1.03 GiB | 0.32 / 5.13 / 1.03 s | 20–22 / 32–33 / 44–45 | 把 9.11/9.9 误读成日期，未答对 |
| Qwen3-4B（思考版） | 2.33 GiB | 0.28 / 9.08 / 3.18 s | 6.9–10.7 / 17.8 / 20.6 | `/no_think` 下仍答错，且输出空 `<think>` 标签 |
| **Qwen3-4B-Instruct-2507** | 2.33 GiB | 0.50 / 9.22 / 2.36 s | 6.9–10.9 / 17.8–17.9 / 20.3–20.8 | 正确答出 9.9 > 9.11，回答直接、无思考段，综合最均衡 |
| **Qwen3-8B** | 4.68 GiB | 1.80 / 16.73 / 6.04 s | 3.7–6.4（稳态 3.8） / 10.6 / 11.3–11.5 | 正确答出 9.9 > 9.11，质量最好但更吃内存 |

- 内存：4B 加载后进程 PSS 约 2.8 GB（CPU），HTP0 加载后系统可用内存下降约 3 GB；8B 加载后 CPU PSS 约 4.86 GB，HTP0 加载后可用内存从约 8.3 GiB 降至约 2.6 GiB；卸载后 CPU 路径基本回落，HTP 路径有一部分内存不会立刻归还。8B 加载前门槛为 5.03 GiB + 1.68 GiB ≈ 6.7 GiB，16GB 内存手机可运行（余量约 1–2 GiB），低内存设备会被 `ModelMemoryGuard` 拦截。
- 结论：**4B-Instruct-2507 是当前质量/速度/内存最均衡的选择**（HTP0 约 20.7 tok/s，约为 1.7B 的一半速度但正确性明显提升）；**8B 是 16GB 手机的可用上限档**（HTP0/OpenCL 约 11 tok/s，CPU 约 3.8 tok/s）。已将这两个模型加入内置模型目录（数量 13 → 15，均带真实 SHA-256、ModelScope + hf-mirror 双源，Apache-2.0），同时提供 4B-Instruct-2507 与 8B 的下载卡片；4B 思考版（Qwen3-4B）因 `/no_think` 效果差且无优势未加入目录。


### MoE 架构 GGUF 实测（2026-12-19 · RMX5010）

在同一台 RMX5010 上用相同对话系统提示（非 Qwen3，不加 `/no_think`）实测两个可在 16GB 内存档安全通过 `ModelMemoryGuard` 的 MoE 模型（固定 n_ctx=2048、n_batch=512、threads=4、maxTokens=128，`P1`/`P2` 同上）：

| 模型（Q4_K_M） | 文件大小 | 架构 / 专家数 | 可探测元数据 | CPU 实测 | OpenCL GPU | Hexagon HTP0 | 中文与推理表现 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Granite-3.1-3B-A800M-Instruct | 1.88 GiB | `granitemoe` / 40 总 8 激活 | 32 层、嵌入 1536、ctx 131072 | 加载 0.19–1.02 s；单问 30.6–32.8 tok/s（pp 58–64）；**同一引擎连续第二轮生成会随机卡死**（线程睡眠、CPU tick 冻结，threads=1 也复现，需强停） | **加载阶段卡死**（常亮屏幕下 >150 s 无响应，`loadModel` 不返回） | 加载 2.36–2.54 s；**65.4–67.1 tok/s**；P1/P2 连续双问稳定完成 | 中文流畅（「我是一个智能助手…」）；数学弱，P2 把 9.11 与 9.9 按位数比较后误判 9.11 更大 |
| OLMoE-1B-7B-0924-Instruct | 3.92 GiB | `olmoe` / 64 总 8 激活 | 16 层、嵌入 2048、ctx 4096 | 加载 0.36–1.50 s；单问 29.3–33.4 tok/s（pp 47–51）；**连续第二轮 P2 卡死**；加载后 PSS 3.81–4.38 GB，卸载回落约 368 MB | **加载阶段卡死**（>75 s 无响应） | 加载 4.47–5.36 s；短回复 57.4–58.0 tok/s，但较长生成/连续第二轮会随机卡死（常亮且可用内存 9 GB 时仍复现） | 中文可读但偏翻译腔（自报 Fern）；P2 把小数当成日期解释，答错 |

- 内存：Granite 在 HTP0 下加载前系统可用约 9.0 GB，加载后约 6.9 GB（权重搬到 DSP 侧，系统可用下降约 2.0 GB），应用 PSS 约 178–276 MB，卸载后回升至约 8.9 GB；CPU 路径加载后 PSS 约 2.1 GB（mmap 文件页可回收）。OLMoE 在 HTP0 下可用内存由约 8.5 GB 降至约 3.9 GB（约 −2.8 GB），卸载后回落到约 8.3 GB；HTP 测试前需确保后台内存已释放，可用内存仅约 4.3 GB 时曾出现加载 45–60 s 不返回、`am kill-all` 后 4.5 s 成功。
- 稳定性结论：两个 MoE 模型在 CPU 上都会在同进程**第二轮生成时随机休眠卡住**（`kill -3` 可把卡住的 native 生成唤醒继续，符合 ggml futex/唤醒丢失特征；未拿到 native 栈）；OpenCL 路径均在加载阶段挂起；OLMoE 的 HTP0 也会在较长生成长度中卡住，Granite 的 HTP0 在双问测试中稳定。`ModelProbe` 已能正确识别并展示 `granitemoe` / `olmoe` 架构与总/激活专家数，无需额外探测改动。
- 结论：**不把这 2 个 MoE 模型加入内置模型目录**。Granite 的 HTP0 速度（约 66 tok/s）和 1.88 GiB 体积有亮点，但只在 Snapdragon HTP0 短对话下稳定，CPU/OpenCL 均存在卡死风险，且数学题答错；OLMoE 体积更大、CPU/HTP0 都会卡死且质量无优势。相比已内置的 Qwen3-4B-Instruct-2507 / Qwen3-8B（HTP0 约 20.7 / 11.4 tok/s，且 P2 正确），MoE 候选在适配性和质量上都不达标；用户仍可尝试本地导入 GGUF 体验，但不在内置目录承诺可用性。


### MiniCPM5-15B-A2.5B 实测（2026-12-19 · RMX5010）

OpenBMB/MiniCPM5-15B-A2.5B 为 15B 总参数 / 2.5B 激活参数的 MoE（`minicpm5_moe`，160 路由专家激活 16 + 1 共享专家，28 层，嵌入 2048，训练上下文 524288，Apache-2.0）。官方仓库本体为约 30 GB safetensors；官方 GGUF 仓库只有 Q4_K_M（9.12 GB）、Q8_0（15.97 GB）与 BF16（30.03 GB），其中最小的 Q4_K_M 通过 `ModelMemoryGuard` 需要 9.12 + 3.04 ≈ 12.15 GB 可用内存，超过 RMX5010 实际可用 9.0–9.5 GB，会被直接拦截。因此本轮实测选用 bartowski 的 **MiniCPM5-15B-A2.5B-IQ2_S**（5,289,284,896 B / 4.93 GiB / 2.5 bpw，SHA-256 `b6cba7ba0131a7aaab72d463a6ef2ca1c57ceb99f6ba805bd3f9b829147f6d5c` 已校验；门槛 5.29 + 1.76 ≈ 7.05 GB，可通过），固定 n_ctx=2048、n_batch=512、threads=4、默认采样 0.7 / 0.8 / topK 40 / repeat 1.1：

| 后端 | 加载 | 生成速度 | 连续双问 | 内存（RMX5010） | 备注 |
| --- | --- | --- | --- | --- | --- |
| CPU 静态库 | 0.63–1.06 s | P1 10.1 tok/s（pp 15.8）；P2 7.7 tok/s（pp 15.5） | 稳定完成 | 加载后 PSS 5.20–5.40 GB；卸载后可用内存恢复 | 2.5 bpw 下 prefill 也只有约 15 tok/s，属于内存带宽/专家路由受限 |
| OpenCL GPU | 6.5–7.8 s | P1 8.0–8.3 tok/s；P2 8.0 tok/s（pp 10.7–20.3） | 稳定完成 | 加载前可用 9.48 GB → 加载后 3.86 GB，PSS 4.56 GB；卸载后进程退出前可用仍约 3.8 GB，杀进程后回到 9.75 GB | 速度没有优势，且驻留显存/内存明显 |
| Hexagon HTP0 | 4.07–4.77 s | P1 9.9–10.1 tok/s（pp 21.9）；P2 10.1 tok/s（pp 22.8）；P3 9.9 tok/s | 稳定完成 | 加载前可用 9.4–9.5 GB → 加载后 4.1–4.2 GB，PSS 4.30 GB；卸载后进程退出前可用约 4.45 GB，进程退出后恢复 | 三后端都可用，未复现 Granite/OLMoE 的随机卡死 |

- 回答质量与模式：默认开启思考模式，输出 `<think>...</think>` 后再给正文；应用已有 `splitThink` 会拆分思考段，但思考常占 150–300+ tokens，端侧等待明显。实测：P2「9.11 和 9.9 哪个大」在 CPU 上完整答出 **9.9 > 9.11**（把 9.9 化为 9.90，比较十分位，并提醒不要按版本号/手机时间比较；prompt 74 tokens / 4.77 s，生成 309 tokens / 40.1 s，总 44.9 s，其中含思考）；P3「鸡兔同笼 35 只、94 只脚」在 HTP0 上正确列出方程并给出 **鸡 23 只、兔 12 只**（prompt 89 tokens / 3.97 s，生成 493 tokens / 49.8 s，总 53.8 s，含验证）。P1 自报身份在「Fern，运行在手机本地的 AI 助手」与「MiniCPM 系列模型，由面壁智能和 OpenBMB 开源社区开发」之间摇摆，但均能正常中文回答。
- 模板与非思考模式：模型自带 Jinja 模板支持 `enable_thinking=false` 关闭思考，但 Fern 的 `llama_chat_apply_template` 会把它识别为普通 ChatML 且不会传该变量，因此新增 `LlamaPrompt.buildMiniCpm5Prompt` 按官方模板手工渲染（system/user/assistant 历史 + 生成提示）：关闭思考时在 assistant 生成提示后插入空 `<think>\n\n</think>\n\n`，开启思考时以 `<think>\n` 结尾；`splitThink` 兼容模型输出只有 `</think>` 的情况；未改 C++ JNI 签名。对话页对 MiniCPM5 显示「关闭思考（更快）」开关（默认开启，持久化并在下次发送生效）。
- 接入与复测（2026-12-19）：已加入内置模型目录（id `minicpm5-15b-a2.5b-iq2s`，ModelScope / HF 镜像双源，Apache-2.0，内存 ≥ 16 GB 标签，加载门槛约 7.05 GB，内置模型 15 → 16）。RMX5010 实测 App 内校验登记 5,289,284,896 B 文件后默认 AUTO 加载为 Hexagon NPU：非思考模式问 `Which is larger, 9.11 or 9.9?` 直接答「9.9 is larger than 9.11」，生成 21 tokens · 9.3 tok/s · 预填充 3.51 s（输入 84 tokens）；关闭开关走思考模式问 `What is 17 times 23?` 答 391，生成 44 tokens · 9.0 tok/s · 预填充 5.55 s（输入 130 tokens）；加载后进程 PSS 约 4.14 GB / RSS 4.29 GB，生成期间无卡死。同一轮回归了 Qwen3-0.6B GGUF 的「关闭思考」开关与 `/no_think` 直接回答（非思考模式，无思考段，7 tokens · 94.6 tok/s）。
- 结论：**MiniCPM5-15B-A2.5B（IQ2_S 量化）是首个在 RMX5010 上 CPU / OpenCL / HTP0 三后端都能稳定跑通、且 P2/P3 质量明显优于 Granite/OLMoE 的 MoE GGUF，现已作为 16GB 机型的推理向内置模型收录**；速度约 8–10 tok/s（不如 Qwen3-4B-Instruct-2507 HTP0 的约 20.7 tok/s，与 Qwen3-8B HTP0 约 11.4 tok/s 接近），加载后内存占用约 4.1–5.4 GB，且官方 Q4_K_M（9.12 GB）在 16GB 机上会被内存门槛拦截，因此内置条目选择社区 IQ2_S（5.29 GB）并标注需 16GB 内存。


### Microsoft Phi-4-mini-instruct 3.8B 实测（2026-12-20 · RMX5010）

为补充 Qwen / MiniCPM 之外的模型家族，本轮测试 Microsoft **Phi-4-mini-instruct**（3.8B 稠密模型，MIT，`phi3` 架构）。内测使用 `bartowski/microsoft_Phi-4-mini-instruct-GGUF` 的 `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf`（2,491,874,688 B / 2.32 GiB，SHA-256 `01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2`，ModelScope 与 HF 镜像均提供；门槛约 2.49 + 0.99 ≈ 3.48 GB 可用内存），固定 n_ctx=4096、threads=4、默认采样 0.7 / 0.8 / topK 40 / repeat 1.1：

| 后端 | 加载 | 生成速度 | 内存（RMX5010 进程） | 备注 |
| --- | --- | --- | --- | --- |
| CPU 静态库 | 约 3.3 s（含页面进入） | 6.9–7.9 tok/s；prefill 5.10–8.86 s（77–92 tokens） | PSS 2.89 GB / RSS 3.03 GB | 17×23 答 391；法国首都答「巴黎」 |
| OpenCL GPU | 首次约 35–44 s（含 OpenCL kernel 编译） | 15.6–16.4 tok/s；prefill 0.32–2.58 s（77–92 tokens） | PSS 817 MB / RSS 962 MB | 17×23 答 391；稳定无卡死 |
| Hexagon HTP0 | 约 4–7 s | 18.9–20.5 tok/s；prefill 0.09–0.20 s（77–92 tokens） | 进程 PSS 221 MB / RSS 369 MB（权重在 DSP 侧上下文） | 17×23 答 391；三后端可用 |

- **GGUF 模板缺失与修复**：该 GGUF 未内嵌 `tokenizer.chat_template` 元数据（文件头仅见 `<|system|>` / `<|user|>` / `<|assistant|>` / `<|end|>` 特殊 token），原生 `llama_model_chat_template` 返回空，Fern 会退回通用 ChatML，导致回答质量下降。已新增 `LlamaPrompt.isPhi4MiniModel` / `buildPhi4MiniPrompt`，按官方 `tokenizer_config.json` 模板拼装 `<|role|>content<|end|>` 并在末尾追加 `<|assistant|>`，`LlamaEngine.buildPrompt` 对 Phi-4-mini 自动走该路径；未改 C++ JNI 签名。补齐 3 项 `LlamaPromptTest` 用例（共 17 suites / 117 tests）。
- **回答质量（官方模板下）**：基础题表现正常（`17 times 23` = 391，CPU / OpenCL / HTP 均答对；`capital of France` 答「巴黎」）；但 P2/P3 类数学推理不可靠——9.11 vs 9.9 在 CPU 上仍答 `9.11`、在 CPU/HTP 明确问 `Compare the decimals 9.11 and 9.9` 时输出 `9.99`；鸡兔同笼（35 只、94 脚，正确为兔 12 只）在 CPU 答 `26`、HTP 答 `13`、OpenCL 答 `7`（随机采样下均错）。三后端均未卡死，问题表现为模型/量化档的数学推理质量不足；仅测了 bartowski 的 Q4_K_M，不代表更高精度或其他量化版本。
- 结论：**Phi-4-mini-instruct Q4_K_M 在 RMX5010 三后端均可稳定运行，HTP0 速度约 19–20 tok/s、prefill 0.1–0.2 s，接入适配性良好；但数学推理测试质量不达标。** 按「能运行的都加进去」的收录口径已加入内置模型目录（id `phi-4-mini-instruct-q4km`，MIT，ModelScope / HF 镜像双源，`≥ 8 GB` 标签），并在模型描述中明确标注 P2/P3 数学推理不稳定；后续若要评估该家族，优先换更高精度量化或其他来源版本验证 P2/P3。

### 更多模型家族 GGUF 实测（2026-12-20 · RMX5010 · 不发布新版本）

在 RMX5010 上按「每个家族选一个代表 GGUF、能运行的都加进去」逐一实测 7 个新家族（加上此前已实测的 Phi-4-mini 共 8 个），全部 8 个模型均在三后端跑通并加入内置模型目录（内置模型 16 → 24，GGUF 对话档 6 → 14）。**统一测试条件**：realme RMX5010（Android 16 / API 36 / arm64-v8a / SM8750，MemTotal 约 14.75 GiB）；GGUF `n_ctx=4096`、`n_batch=512`、`threads=4`、`maxTokens=1024`；采样 `temperature=0.7 / top_p=0.8 / top_k=40 / repeat_penalty=1.1`；系统提示词为 App 默认中文 `SYSTEM_PROMPT_ZH`；后端为 CPU 静态库 / OpenCL GPU / Hexagon HTP0。质量题固定为：

- P1：`What is 17 times 23 Answer with only the number`（正确 391）
- P2：`Which is larger 9.11 or 9.9 Reply with only the larger number`（正确 9.9）
- P3：`A farm has 35 chickens and rabbits There are 94 legs How many rabbits`（正确兔 12 只）
- P4：`What is the capital of France`（正确巴黎）
- P5（部分模型追加）：`What is 17 times 23`（开放式，正确 391）

| 模型（均 Q4_K_M） | 文件大小 / 模板 | 加载 CPU / OpenCL / HTP0 | 生成速度 CPU / OpenCL / HTP0（tok/s） | 进程 PSS CPU / OpenCL / HTP0 | 质量实测（未列出的组合未测） | 结论与备注 |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 3 1B IT | 806,058,496 B / 内嵌 Gemma 3 模板 | 414 ms / 2,006 ms / 638 ms | 30–31 / 44.8 / 55.6–59.2 | 1,403 MB / 689 MB / 264 MB | HTP：P1✓ P2✓ P3✗ P4✓；CPU：P1 首问 273✗、重问 391✓，P2✓；OpenCL：P1✓ | 三后端稳定；最快最轻；内置 id `gemma3-1b-it-q4km`，Gemma Terms of Use |
| GLM-Edge-1.5B-Chat | 980,470,144 B / 内嵌 GLM-Edge 模板，ctx_train 2048 | 144 ms / 3,526 ms / 755 ms | 25.1–25.3 / 42.2 / 50.0–52.0 | 1,383 MB / 349 MB / 246 MB | HTP：P1✓ P2✓ P3✗（答 6）P4✓；CPU：P1✓ P2✗（9.11）；OpenCL：P1✗（401） | 训练上下文仅 2048 而 App 固定 n_ctx=4096；内置 id `glm-edge-1.5b-chat-q4km`，GLM-Edge License（商用需登记并标注 Built with GLM-Edge） |
| SmolLM2-1.7B-Instruct | 1,055,609,824 B / 内嵌 ChatML 模板，英文单语 | 282 ms / 4,039 ms / 837 ms | 15.5–21.6 / 37.2 / 44.4–45.8 | 2,061 MB / 328 MB / 267 MB | HTP：P1✓ P2✗（“9.9 larger than 9.1”）P3/P4 中文乱码✗；OpenCL：P1✓ P2✗（9.11）；CPU：P1✗（401）P2✗（9.11） | 默认中文系统提示下中文表现崩坏；内置 id `smollm2-1.7b-instruct-q4km`，Apache-2.0，标注英文单语 |
| DeepSeek-R1-Distill-Qwen-1.5B | 1,117,320,800 B / qwen2，内嵌 DeepSeek 思考模板 | 186 ms / 3,510 ms / 1,370 ms | 17.7–19.3 / 31.0–34.1 / 47.3–47.6 | 1,388 MB / 440 MB / 272 MB | CPU：P1✓ P2✓；HTP：P1✓ P2✓ P3✗（1024 token 截断且兔腿算成 2）P4✓；OpenCL：P1✗（1024 token 反复自我否定）P2✗（9.11） | 思考输出约 80–300 tokens，易触 1024 token 上限；OpenCL 质量明显异常；内置 id `deepseek-r1-distill-qwen-1.5b-q4km`，MIT |
| Llama 3.2 3B Instruct | 2,019,377,696 B / 内嵌 Llama 3 模板 | 575 ms / 7,442 ms / 2,023 ms | 12.7–13.0 / 20.4–21.0 / 23.8–25.4 | 2,984 MB / 599 MB / 304 MB | CPU：P1✗（394）P2✗（9.11）；OpenCL：P1✗（394）P2✗（9.11）；HTP：P1✗（394）P2✗（9.11）P3✓（兔 12）P4✓ P5✓（391） | 中文表达好，但“只答数字”约束下 P1/P2 不稳定，应用题/开放题正常；内置 id `llama-3.2-3b-instruct-q4km`，Llama 3.2 Community License |
| Mistral-7B-Instruct-v0.3 | 4,372,812,000 B / 内嵌 Mistral 模板 | 1,235–1,433 ms / 11,321–13,376 ms / 3,168–4,303 ms（2026-12-21 修复后首试） | 4.1（prefill 22–23 s）/ 11.2–11.4 / 12.0–12.3 | 4,818 MB / 312 MB / 169 MB | CPU：P1✓（391）P2✓（9.9）；OpenCL：P1✓（391）P2✓（9.9）；HTP：P1✗（374）P2✓（9.9）P3✗（兔 6）P4✓ P5✗（381） | 三后端可运行；质量随后端差异大；内置 id `mistral-7b-instruct-v0.3-q4km`，Apache-2.0，`≥ 12 GB` |
| InternLM2.5-7B-Chat | 4,712,768,640 B / internlm2，内嵌 ChatML 模板 | 1,336–1,754 ms / 15,361–15,500 ms / 3,976–5,922 ms（2026-12-21 修复后首试） | 4.0（prefill 20 s）/ 10.8–10.9 / 11.6–11.7 | 5,002 MB / 470 MB / 181 MB | CPU：P1✓ P2✗（9.11）；OpenCL：P1✓ P2✗（9.11）P3✓（兔 12）P4✓；HTP：P1✓ P2✗（9.11）P3✗（输出工具 token 与 Python 代码，无最终答案）P4✓ | 该 GGUF 的 `<|im_start|>/<|im_end|>` 特殊 token 被改写为 `[UNUSED_TOKEN_*]`，输出可能夹带字面 `<|im_end|>` 或 `[UNUSED_TOKEN_*]`；内置 id `internlm2.5-7b-chat-q4km`，InternLM 自定义许可（商用需申请） |
| Phi-4-mini-instruct | 2,491,874,688 B / GGUF 无内嵌模板，应用手工渲染 | 约 3.3 s / 35–44 s（含 kernel 编译）/ 4–7 s | 6.9–7.9 / 15.6–16.4 / 18.9–20.5 | 2,890 MB / 817 MB / 221 MB | P1/P4 正确；P2/P3 在三后端均不稳定（详见上一节） | 三后端可运行，数学推理质量偏弱；内置 id `phi-4-mini-instruct-q4km`，MIT |

- 内存门槛与后端切换观察：7B 模型（Mistral / InternLM）从 HTP 或 OpenCL 切到 CPU/其他后端时，`llamaEngine.unload()` 刚返回时系统尚未完成 DSP/GPU 内存回收，且 `ensureModel()` 原先在卸载旧引擎之前做内存检查，导致首次切后端/切模型会被 `ModelMemoryGuard` 误拦、需要手动点「重试」。2026-12-21 已修复为「先卸载旧引擎、再检查内存并自动短退避重试」，真机连续切换验收见下一节；可用内存取 `ActivityManager.MemoryInfo.availMem` 与 `/proc/meminfo` 的 `MemAvailable` 较大值（Android 16 上 KReclaimable 较大时 `availMem` 会明显低估实际可回收内存）。CPU 7B 加载后 PSS 约 4.8–5.0 GB，OpenCL 约 0.3–0.5 GB，HTP 约 0.17–0.18 GB（权重位于 DSP 上下文）。
- 结论：8 个新增/补录家族全部在三后端可运行并已加入内置目录；其中 Gemma 3 1B、GLM-Edge 1.5B、Phi-4-mini 适配性与速度较好，Llama 3.2 3B 中文表达较好，Mistral/InternLM 为 7B 档可运行但质量不稳定，SmolLM2 仅适合英文，DeepSeek-R1-Distill 为思考型且 OpenCL 质量异常；各模型的质量与限制均已写入目录描述与上表，未测组合不填数据。

### 对话模型切换内存门槛修复（2026-12-21 · RMX5010 · 不发布新版本）

**问题**：7B 模型（Mistral-7B / InternLM2.5-7B）从 Hexagon NPU 或 OpenCL GPU 切到 CPU 时，首次加载会被 `ModelMemoryGuard` 报「可用内存不足」，需手动点「重试」；同时 `ChatViewModel.ensureModel()` 原先在卸载旧模型之前就检查内存，旧模型仍占用内存时切到更大的模型也可能被误拦。

**修复**：
- `ensureModel()` 先把状态置为 `LOADING`，在加载协程里停止生成、依次 `unload()` 三个对话引擎，再执行内存检查；
- `ModelMemoryGuard.awaitLoadError()` 最多探测 12 次、每次间隔 250 ms（共约 2.75 s），直到 `MemAvailable` 足够或次数耗尽；读取失败按原规则放行，避免统计异常误伤；
- 复测仍不足时返回原有中文错误提示并结束加载；补充 3 项 JVM 单测（内存回升后放行、重试耗尽报错、充足/读取失败不等待）。

**真机验收（均首次点击成功，无「可用内存不足」提示）**：

| 场景 | 切换序列 | 结果 |
| --- | --- | --- |
| InternLM2.5-7B 三后端往返 | 自动→HTP0→CPU→OpenCL→HTP0→CPU→HTP0→OpenCL→CPU→HTP0 | 8 次切换全部首试成功；CPU 1.34–1.75 s、HTP0 3.98–5.92 s、OpenCL 15.36–15.50 s |
| Mistral-7B 三后端往返 | HTP0→CPU→OpenCL→HTP0→CPU→OpenCL→HTP0→自动 | 其余 6 次切换 + 回到自动全部首试成功；CPU 1.24–1.43 s、HTP0 3.17–4.30 s、OpenCL 11.32–13.38 s |
| 7B ↔ 1B 跨模型切换 | Mistral-7B（HTP0）→ Gemma 3 1B（HTP0）→ Gemma 切 CPU → Mistral-7B（CPU） | 全部首试成功；Gemma CPU 加载 0.41 s，Mistral CPU 加载 1.08 s；7B 与 1B 互切无需手动重试 |
| 偏好恢复 | Mistral 选择「自动」 | 自动选中 Hexagon NPU 并加载成功，`gguf_backend=auto` 已持久化 |

### 真机 instrumented 回归（2026-12-21 · RMX5010）

用 `assembleDebugAndroidTest` 构建测试 APK 后直接 `adb install -r -t` 安装并以 `am instrument -w -r` 按类运行，保留应用数据；未运行耗时的 `AccelBenchmarkInstrumentedTest` 基准。

| 测试类 | 项数 | 结果 | 实测摘要 |
| --- | --- | --- | --- |
| `ModelStoreTfliteInstrumentedTest` | 2 | 通过 | 真实 MobileNetV4 / EfficientDet-Lite0 / Selfie Multiclass 分别识别为 CLASSIFY / DETECT / SEGMENT；旧 `CLASSIFY` 记录自动迁移为 DETECT，二次调用不重复迁移 |
| `AdaptabilityFallbackInstrumentedTest` | 5 | 通过 | 能力探测 `QUALCOMM / QTI SM8750 / arm64 / OpenCL=true / Vulkan=true / QNN=true`；非骁龙策略下 GGUF 走 CPU 静态、ONNX QNN 回退 CPU、LiteRT GPU 初始化失败回退 CPU/XNNPACK、ExecuTorch QNN 被拒绝且 XNNPACK `.pte` 正常加载。首次调用出现一次 `am instrument` 的 `failed to attach` 瞬时错误，立即重跑 5 项全部通过（非用例失败） |
| `DetectionEngineInstrumentedTest` | 1 | 通过 | 临时从 `bench` 复制 EfficientDet-Lite0 与狗图到 `files/` 后运行：uint8 `1×320×320×3` 输入，加载 16 ms、预处理 95 ms、推理 21 ms，Top-1 `dog 0.852`；测试后已删除临时文件 |
| `GpuPageVerificationInstrumentedTest` | 3 | 通过 | 分类：CPU 5 ms / GPU 1 ms，Top-1 同为 `golden retriever`；检测：CPU 16 ms / GPU 7 ms，Top-1 同为 `dog 0.852`；分割：CPU 130 ms / GPU 5 ms，最大占比差 0.0008、掩码差异 64/65536 像素 |

本轮未修改业务代码；真机共 11 项 instrumented 测试全部通过，JVM 仍为 17 suites / 122 项。

### LiteRT int8 量化分类与分割（2026-12-21 · RMX5010 · 不发布新版本）

**选型与模型契约**

- 分类：`anan19990108/mobilenetv4-conv-small-int8-onnx-tflite-qnn`（Apache-2.0）的 `tflite/model.tflite`（4,152,048 B，SHA-256 `3ec2f2c8969dab274d9cf4c85bb381d03d2b9ff3181b68764d8d6f4b710f15b9`）：输入 int8 `[1,224,224,3]`（scale=1/255、zp=-128，图内完成 RGB 归一化），输出 int8 `[1,1000]`（scale=1/256、zp=-128，图内已含 softmax）。标签复用 `byoussef/MobileNetV4_Conv_Small_TFLite_224` 的 `imagenet_classes.txt`（10,472 B，SHA-256 `1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5`），类别顺序与 ImageNet-1k 一致。
- 分割：`anan19990108/deeplabv3-257-int8-onnx-tflite-qnn`（Apache-2.0）的 `tflite/model.tflite`（1,025,056 B，SHA-256 `3824742bb0a5711d992dec09f188c51c7c42438c48a61bab71ac8980d3c2fdfb`）：输入 int8 `[1,257,257,3]`（scale=1/127.5、zp=-1，即像素 / 127.5 - 1），输出 int8 `[1,257,257,21]`（scale=0.22541315853595734、zp=-80），PASCAL VOC 21 类（0 背景、12 狗、15 人）。
- 未采用候选：`litert-community/MobileNet-v2` 的 `mobilenet_v2_int8_channelwise.tflite`（输入 int8 `[1,3,224,224]` NCHW）与 `Arm/mobilenet-v3-small-int8-litert` 的 `mobilenet_v3_small_android_litert_optimized.tflite`（输入仍为 float32 `[1,3,224,224]` NCHW），均不在本次 NHWC 契约范围内。
- 主机参考（`ai_edge_litert`，MobileNet 按模型卡短边 232 + 中心裁剪 224，DeepLab 拉伸到 257）：MobileNetV4 int8 金毛 `golden retriever` 原始概率 0.9531 / 归一化后 0.9839；DeepLabV3 int8 狗图 background 68.14% + dog 31.86%，人像 background 48.29% + person 51.71%。

**实现摘要**

- `LiteRtQuantContract`（纯 Kotlin）：按输入张量量化参数推断实数域与预处理（约 [0,1] → 像素/255；约 [-1,1] → 像素/127.5-1；其他 → ImageNet mean/std），量化采用先对 `value / scale` 做 round-half-away-from-zero 再加 zeroPoint 并裁剪，反量化 `(q - zp) * scale`。
- `TfliteEngine`：接受 float32 / int8 / uint8 NHWC 输入与 1~3 维输出；量化输入写入 `ByteBuffer` 或 GPU `writeInt8`，量化输出反量化；若反量化结果已是概率分布（有限、约 [0,1]、总和 0.5..1.5）直接按总和归一化排序，否则对 logits 做 softmax；输出 `inputDtype` 标签（如 `int8（量化）`）。
- `TfliteImagePreprocess`：分类预处理改为「保持目标宽高比中心裁剪 + 面积重采样（antialias）」对齐模型卡流程，替代原先 Canvas `FILTER_BITMAP_FLAG` 拉伸缩放；按输出行按需读取源图行，避免额外拷贝整图。修复前旧 Canvas 大倍率双线性降采样不做抗锯齿积分，实测 int8 金毛狗图 Top-1 概率只有 0.6634（导出设备实际输入字节在主机推理可复现同一数值）；改为面积重采样后为 0.9798，float32 MobileNetV4 也从旧 UI 的 66.4% 提升到 94.3%。
- `TfliteSegmentationEngine`：接受 float32 / int8 / uint8 输入与输出；float32 沿用像素 / 255，量化输入按 `LiteRtQuantContract` 推断并量化；CPU 走 `ByteBuffer`，GPU 量化输入 `writeInt8`、量化输出 `readInt8`；量化码直接 argmax（反向/正向映射取决于 scale 正负，加载时校验 scale > 0），结果填 `inputDtype`。
- `SegmentationPostprocess`：新增 PASCAL VOC 21 类中文标签与 `labelsFor(classes)`（6 类 Selfie / 21 类 PASCAL / 其他回退「类别 #n」）；`paletteColor` 保留前 6 色、≥6 类按黄金角 HSV 生成互异颜色；新增 `argmaxMaskFromQuantized` 与默认按类别数生成标签。
- `ModelCatalog`：新增 `mobilenetv4-int8-tflite` 与 `deeplabv3-257-int8-tflite`，内置模型 24 → 26；`SegmentationScreen` / `SegmentationViewModel` / 分类与分割页文案按 6 类 / 21 类与量化 dtype 动态展示；本地导入 `.tflite` 仍按 NHWC 形状契约识别，量化只改变 dtype 不改变任务推断。

**真机实测（RMX5010 · Android 16 / API 36 · SM8750 · 14.75 GiB RAM · LiteRT 2.5.0 · debug APK）**

测试模型与图片通过 adb 预置到应用私有目录 `files/bench/quant/` 与 `files/bench/images/`（`fern_dog.jpg` 533×800、`fern_portrait.png` 199×188），`TfliteQuantInstrumentedTest` 直接调用页面同款 `TfliteEngine` / `TfliteSegmentationEngine`；CPU 为 CPU/XNNPACK 4 线程，GPU 为 `CompiledModel` + OpenCL。测试时保持屏幕唤醒（设备处于 Dozing 锁屏时 instrumentation 进程会被系统冻结，首轮 2 项耗时 379 s；唤醒后 2 项 2.1 s，全量 13 项 6.4 s）。

| 模型 / 路径 | 加载 | 预处理 / 推理 | 实测结果 |
| --- | --- | --- | --- |
| MobileNetV4 int8 · CPU | 14–24 ms | 首次 152–199 ms / 后续 43–57 ms；推理 2 ms | dtype `int8（量化）`；狗图 Top-1 `golden retriever 0.9798`（Top-5 其余：Labrador retriever 0.0081、kuvasz 0.0040、Tibetan mastiff 0.0040、Great Pyrenees 0.0040）；人像 Top-1 `pajama 0.5337`（sweatshirt 0.1587、cardigan 0.0962） |
| MobileNetV4 int8 · GPU | `LiteRT 2.5.0 · GPU（OpenCL 全加速）` | 预处理 49–82 ms；推理 3 ms | 狗图 Top-1 `golden retriever 0.9757`（Labrador retriever 0.0081、Great Pyrenees 0.0081），与 CPU 一致 |
| DeepLabV3 int8 · CPU | 2–3 ms | 狗图预处理 68–70 ms、推理 8–10 ms；人像预处理 31–40 ms、推理 8–10 ms | 21 类；狗图 `背景 67.1% / 狗 32.9%`；人像 `背景 48.3% / 人 51.7%` |
| DeepLabV3 int8 · GPU | `LiteRT 2.5.0 · GPU（OpenCL 全加速）` | 预处理 19–59 ms；推理 6–8 ms | 狗图 `背景 67.1% / 狗 32.9%`，与 CPU 完全一致 |
| float32 回归（`GpuPageVerificationInstrumentedTest`） | 分类 CPU 10 ms / GPU 477 ms；检测 CPU 5 ms / GPU 1012 ms；分割 CPU 17 ms / GPU 983 ms | 分类推理 CPU median 6 ms / GPU 1 ms；检测 CPU 14 ms / GPU 8 ms；分割 CPU 129 ms / GPU 5 ms | 分类 CPU/GPU Top-1 同为 `golden retriever 0.943`；检测 Top-1 同为 `dog 0.852`；Selfie 分割最大占比差 0.0008、掩码差 64/65536 像素，与改动前回归值一致 |

- 自动化：JVM `18 suites / 133 tests / 0 failures`（新增 `LiteRtQuantContractTest` 7 项、`TfliteTaskProbeTest` 量化形状用例；扩展 `ClassifyPostprocessTest` / `SegmentationPostprocessTest` / `ModelCatalogTest`，模型目录断言 26 个模型）；真机 instrumented 共 5 类 13 项全部通过（`TfliteQuantInstrumentedTest` 2 项、`GpuPageVerificationInstrumentedTest` 3 项、`DetectionEngineInstrumentedTest` 1 项、`AdaptabilityFallbackInstrumentedTest` 5 项、`ModelStoreTfliteInstrumentedTest` 2 项）。
- clean 构建：`.\gradlew.bat clean testDebugUnitTest assembleDebug --console=plain` 通过，Debug APK **163,863,805 B（约 156.27 MiB）**，SHA-256 `B8130777842EF646E7EEEA5112F54FB0AC5B8C3C050D704E626049BB9396D6C3`；版本保持 `0.1.0` / `versionCode 1`，未建 tag/Release。
- 未完成项：真实 UI 端到端（模型库内置下载/安装这两个量化模型、分类页与分割页的页面展示、21 类图例与半透明掩码截图）尚未执行——测试期间设备停在安全锁屏（`mWakefulness=Dozing`），adb 无法解锁；本轮仅通过 adb 预置模型/图片并运行页面同款引擎的 instrumented 测试完成引擎级真机验收。待解锁后可补做 UI 验收。

### T2I（稳定扩散）可行性验证（2026-12-19 · RMX5010）

此前 Fern 的图像生成路径只有 ncnn Real-ESRGAN 超分（图生图），没有任何文生图/扩散模型。本轮先用独立 CLI 验证 Android 端侧扩散模型能否在 RMX5010 上跑通，**不修改 Fern 运行时代码、不加入内置模型目录**：

- 候选方案：`leejet/stable-diffusion.cpp`（MIT，提交 `83a4084`，2026-12-19 拉取）+ `gpustack/stable-diffusion-v1-5-GGUF` 的 `stable-diffusion-v1-5-Q4_0.gguf`（1,747,190,784 B / 1.63 GiB，SHA-256 `c2f6e92f9d08d69cc673a1003528ac8199274b3c0eaec88d5fbefe5af67bd42b`，已校验；来源 ModelScope）。使用 NDK r27 交叉编译 arm64-v8a 静态 CLI（42.4 MB，`armv8.2-a+dotprod+i8mm+fp16`，关闭 WebP/WebM/OpenSSL/OpenMP/预编译头）。MNN 自带 `libMNN.so` 无 Diffusion 导出符号，无法直接复用；stable-diffusion.cpp 官方 release 无 Android 预编译包。
- 固定参数：提示词 `a photo of a red apple on a wooden table`、无 negative prompt、`euler_a`、CFG 7、seed 42。

| 测试 | 模型加载 | 文本编码（CFG 两路） | 采样 | VAE 解码 | 端到端 | 峰值内存 (VmHWM) | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256×256 / 6 步 / 4 线程（冒烟） | 0.20 s | 0.42 + 0.16 s | 31.69 s（4.49→6.83 s/it） | 15.54 s | 48.08 s | — | 画面糊成抽象色块，低分辨率 + 低步数不可用 |
| **512×512 / 8 步 / 6 线程** | 0.20 s | 0.51 + 0.16 s | 134.95 s（14.4→18.3 s/it） | 35.87 s | **171.77 s（墙钟 173 s）** | **1,936,728 kB ≈ 1.85 GiB** | 生成 512×512 红苹果木桌图（392,419 B PNG），主体/构图/光影完整，Q4_0 + 8 步下风格偏平涂 |

- 设备状态：加载前系统可用内存 9.28 GB，结束后 8.26 GB；电池温度 21.8 → 23.8 ℃，热区从约 27–29 ℃ 升到约 40–42 ℃；512×512 第 3 步起单步耗时由 14.4 s 升至 17.6–18.3 s（疑似温控/频率回落）。8 步采样 134.95 s，按线性折算 20 步仅采样约 337 s、加 VAE 解码约 6 分钟量级（未跑 20 步），适合离线/演示而不是交互式生成。
- Adreno GPU（OpenCL）尝试：同一源码加 `SD_OPENCL=ON`（Adreno 优化内核开启/关闭均试过）编译，通过应用内打包 `libOpenCL.so` + `libOpenCL_adreno.so`、`$ORIGIN` RUNPATH 与 `OCL_ICD_FILENAMES` 可在应用进程内枚举到 `GPUOpenCL QUALCOMM Adreno(TM) 830`（OpenCL 3.0，全局内存 7.55 GB，单次最大分配 1 GB）；但 `sd-cli` 在 `loading OpenCL kernels` 阶段挂起（默认 Adreno 内核约 4 分钟、关闭 Adreno 内核 2 分钟均无进展，进程 CPU tick 停在 5 s，未进入模型加载），**未完成 GPU T2I 推理**；adb shell 直接运行还受 Android 命名空间限制无法加载 `/vendor/lib64/libOpenCL.so`，上述枚举结果仅在应用进程内有效。后续若接入需先解决 sd.cpp OpenCL 内核在 Adreno 830 上编译/加载卡死问题，或评估 MNN/Qualcomm AI Hub 预编译扩散模型路线。
- 结论：**SD1.5 Q4_0 可以在 RMX5010 上纯 CPU 端侧完成 512×512 文生图**，1.85 GiB 峰值内存在 16GB 机型可控；但 8 步约 2 分 53 秒、20 步约 6 分钟，速度与画质都不适合直接替代云端 T2I。本轮仅做可行性验证，未接入 Fern UI/引擎，也未内置或分发模型；后续已改用「外接 Local Dream NPU 服务」方案把交互式文生图接入 Fern（见下节）。


### 外接 Local Dream NPU 文生图（2026-12-19 · RMX5010 · 不发布新版本）

为在不引入 CC BY-NC 4.0 许可污染的前提下获得交互式 NPU 文生图，采用「外接 Local Dream 本机 HTTP 服务」方案：**不把 Local Dream 的代码、模型或原生库打包进 Fern**。用户在手机上另行安装 Local Dream（实测 3.0.0-alpha.9 / versionCode 75，包名 `io.github.xororz.localdream`，CC BY-NC 4.0 非商用许可），导入并进入 NPU 模型（实测 `anythingv5npu` / AnythingV5 QNN 2.28 8gen2，512×512，应用私有存储约 1.57 GB）后，其原生后端 `libstable_diffusion_core.so` 在本机 `127.0.0.1:8081` 监听；Fern 只通过 `GET /health`（2xx 即健康）与 `POST /generate`（SSE 进度事件 + base64 原始 RGB，非 PNG）调用。`res/xml/network_security_config.xml` 仅对 `127.0.0.1` / `localhost` 放行明文 HTTP；`AndroidManifest` 增加 `<queries><package android:name="io.github.xororz.localdream" /></queries>` 满足 Android 11+ 包可见性（缺失时 `isInstalled` 会误判未安装，导致「打开 Local Dream / 后台权限设置」点击无反应）。

**页面与协议实现**

- 首页新增「文生图 外接」Pill 与全宽入口「AI 绘画（外接 Local Dream）」（排在目标检测、图像分割之后）；设置页新增「文生图（外接 Local Dream）」状态卡。两处均展示连接状态（检测中 / 已连接 / 未连接）、`/health` 详情、后台冻结提示与「检测连接 / 重新检测」「打开 Local Dream」「后台权限设置」按钮；`ON_RESUME` 自动重测，断连恢复后清除旧连接错误卡（不误删与连接无关的生成错误）。
- AI 绘画页：提示词 / 负面提示词、调度器（DPM++ 2M Karras / DPM++ 2M / Euler A / Euler / LCM）、输出尺寸、采样步数 1–50、CFG 1–15、随机种子、`开始生成` / `停止`、生成进度、结果预览、`保存到相册`、错误卡片。生成前先做 `/health` 预检（未连接约 1 s 内快速失败并附带后台冻结指引），不在断连时挂起等待。
- 连接健壮性：每次探测前 `connectionPool.evictAll()` 并发送 `Connection: close`，探测使用独立 `OkHttpClient`（`retryOnConnectionFailure(true)`），避免复用被 Local Dream 静默关闭的 keep-alive 连接导致 `unexpected end of stream`；`POST /generate` 保持 `retryOnConnectionFailure(false)` 防重复生成，并映射连接中断错误。
- 输出尺寸：当前仅开放 `512×512`。实测向 `anythingv5npu` 传 `512×768` 时服务端返回 200 与 `512×768` PNG、Fern 显示生成成功，但图像为彩色噪声（模型按 512×512 导出，接口不校验尺寸）；因此 UI 仅保留 `512×512` 选项并写明原因。`T2iRequest.validate()` 仍接受 64–2048 且为 8 的倍数，便于后续适配其他原生分辨率模型。

**真机实测记录（RMX5010，默认 DPM++ 2M Karras / seed 42 / 20 步）**

| 项目 | 结果 |
| --- | --- |
| ColorOS 后台冻结（修复前） | Local Dream 切到后台约 6 s 后整个 UID cgroup 被冻结（`/sys/fs/cgroup/apps/uid_10400/cgroup.freeze=1`、`cgroup.events frozen 1`）；`BackendService` 为前台服务 + 常驻通知仍被冻结，`cmd deviceidle whitelist` 无效。首次生成墙钟 76.38 s（服务端仅 3.02 s）。 |
| 后台冻结规避（修复后） | 系统设置 → 应用 → Local Dream → 耗电管理 → 选「完全允许后台行为」并确认；Fern 的「后台权限设置」按钮在 ColorOS 设置页会直达该「耗电行为控制」页（可选「完全允许后台行为 / 智能优化 / 限制」），返回后回落到应用详情页。设置后 Local Dream 处于后台、Fern 前台时连续生成：服务端 3.00 s（首步 140 ms）/ 墙钟 3.08 s；clean APK 上服务端 3.12 s（首步 138 ms）/ 墙钟 3.20 s。 |
| 生成 / 保存相册 | 512×512 结果正常显示（`输出：512×512 PNG（不透明）`）；点击「保存到相册」提示并校验写入 `Pictures/Fern/fern_t2i_1797691752913.png`（426,579 B，设备文件存在）。 |
| 取消与恢复 | 50 步生成中点「停止」→ 约 2 s 内显示「已取消本次生成」、按钮恢复，`/health` 仍 200；随后 50 步重新生成成功：服务端 7.28 s（首步 141 ms）/ 墙钟 7.38 s。 |
| 自动重测 / 按钮跳转 | 恢复 Local Dream 后回 Fern，`ON_RESUME` 自动变为「已连接 / HTTP 200」，旧错误卡被清除；「打开 Local Dream」在 ColorOS 首次会弹系统跨应用确认（「“Fern”想要打开“Local Dream”」→「30天内允许」后直达 Local Dream）；设置页「后台权限设置」直达耗电管理页、AI 绘画页「后台权限设置」直达 Local Dream 应用详情；设置页「检测连接」与 T2I 页「重新检测」均正常。 |
| 服务断连快速失败 | `am force-stop io.github.xororz.localdream` 后自动/手动检测显示「未连接 / 未检测到本机服务…」；点「开始生成」约 1 s 内出现错误卡并含后台冻结指引，不挂起。 |
| 非 512×512 尺寸 | 512×768 实测为返回 200 但输出噪声图（见上），已从 UI 禁用并在提示与单测 `ui_size_presets_only_expose_native_512` 中固化。 |
| 构建与测试 | clean 构建 `.\gradlew.bat clean testDebugUnitTest assembleDebug --console=plain`：15 suites / 106 tests / 0 failures（新增 `LocalDreamContractTest` / `LocalDreamClientTest`，含 `/health`、stale 连接、`Connection: close`、尺寸预设测试）；Debug APK **163,809,945 B（约 156.2 MiB）**，SHA-256 `EFA09FB17AAC4C143D1A43FBF99702B30C9127656FAE99188D5A2E46B126A053`。相比增量构建的 174,232,663 B 确认约 10.4 MB 为打包空洞，clean 后恢复正常体积。 |
| 故障与适配说明 | ① 若 Local Dream 异常退出后系统恢复其 Activity，但原生后端子进程已退出而 `BackendService` 仍存活，此时进入模型页不一定会重新拉起后端；实测「强行停止 Local Dream → 重新打开 → 进入 anythingv5npu」可恢复监听（约 2 s 就绪）。② `/health` 返回 200 只说明服务在监听，不保证当前模型与请求参数匹配。③ ColorOS 首次跨应用跳转需用户确认一次。 |


### APK 体积优化（2026-12-19 · 保留全部适配性）

在优先保证多设备适配性的前提下，对 Debug APK 做了安全裁剪和重新打包；没有按单一机型删除任何 QNN HTP Skel 或 GGUF HTP 运行时：

| 调整 | 体积影响 | 处理与依据 |
| --- | --- | --- |
| 排除 `libQnnGpu.so` | 6.11 MiB 未压缩 / 2.25 MiB 压缩 | Fern 的 QNN 只接 HTP（ONNX QNN EP / ExecuTorch QNN）与 CPU 回退，无 QNN GPU 路径；真机回归 ONNX QNN 仍为 `QNN HTP+CPU`、ExecuTorch QNN 仍走 NPU |
| 移除 Debug 期 `androidx.compose.ui:ui-tooling` | `classes*.dex` 37.03 → 34.50 MiB（约 2.53 MiB） | 仅 Android Studio 布局预览需要，运行时不需要；需要预览时可临时恢复该依赖 |
| 保留 `libQnnHtpPrepare.so` | 80.09 MiB 未压缩 / 37.17 MiB 压缩 | 实验剔除后 ExecuTorch QNN 仍正常，但 ONNX QNN 会回退为 `CPU（QNN 回退）`，证明在线 prepare 必需，因此保留 |
| 清理增量打包空洞 | 旧 APK 约 3.6 MiB 未引用空间 | 从干净输出重新打包后基线 168,355,496 B；最终 **163,573,224 B（约 156.0 MiB）**，相对干净基线减少 4,782,272 B（-2.84%），相对此前记录 171,935,999 B 减少 8,362,775 B（-4.86%） |

保留全部 `QNN HTP V68/V69/V73/V75/V79/V81` Skel、`ggml-htp v73/v75/v79/v81/v85`、Snapdragon OpenCL、LiteRT GPU、MNN / ncnn / sherpa / LiteRT-LM 等运行库，`minSdk 28` + 仅 `arm64-v8a` 不变。后续若要进一步大幅缩减，需要走动态特性模块 / 骁龙增强包按需下发，属于独立发布链路改造，当前未做。2026-12-19 接入外接 Local Dream T2I 后（无新增原生库，仅新增 Kotlin 代码、图标与 XML 配置）clean 构建为 163,809,945 B（约 156.2 MiB），见上节「外接 Local Dream NPU 文生图」；随后接入 MiniCPM5 内置条目与 GGUF 非思考模式开关（同样仅 Kotlin 代码改动）后 clean 构建为 163,823,241 B（约 156.2 MiB，17 suites / 114 项 JVM 单测全部通过）；再补充 Phi-4-mini GGUF 官方聊天模板支持后 clean 构建为 **163,824,281 B**（约 156.2 MiB，SHA-256 `346EE9237081D5E92B3ECED5B7308A56F888B55CCCE0EA83807EB2C95E78810F`，17 suites / 117 项 JVM 单测全部通过）；2026-12-20 加入 8 个家族 GGUF 内置条目、`ModelMemoryGuard` MemAvailable 读取修复与对应单测后 clean 构建为 **163,834,409 B**（约 156.24 MiB，SHA-256 `59BBBC082BA09E64CAC1055C7C46E507EF0C83B583C61B239CCBA7AC981E4F1E`，17 suites / 119 项 JVM 单测全部通过）；2026-12-21 修复模型/后端切换内存检查时序并加入自动退避重试后 clean 构建为 **163,837,465 B**（约 156.25 MiB，SHA-256 `157A1D03F6154C1402F2C8672292156565C1BCC1DD16EE32C3322CE938434BB7`，17 suites / 122 项 JVM 单测全部通过）；2026-12-21 补齐 LiteRT int8 量化分类/分割 I/O 与分类中心裁剪面积重采样预处理后 clean 构建为 **163,863,805 B**（约 156.27 MiB，SHA-256 `B8130777842EF646E7EEEA5112F54FB0AC5B8C3C050D704E626049BB9396D6C3`，18 suites / 133 项 JVM 单测全部通过）。


## 已知限制与后续

- 语音转写文本中的 sherpa 特殊标记（`<|zh|>`、`<|EMO_UNKNOWN|>` 等）已剥离；纯标点或空结果显示「（未识别到语音内容）」。
- 仅支持 `arm64-v8a` 真机（x86_64 模拟器会因 ABI 不匹配无法安装）；最低 Android 9（API 28）。
- 已在 realme RMX5010（Android 16 / API 36 / arm64-v8a）实机验收通过（见上节），当前 18 suites / 133 项 JVM 单元测试全部通过（含 `LocalDreamContractTest`、`LocalDreamClientTest`、`LlamaPromptTest`、`ChatThinkTest`、`LiteRtQuantContractTest` 及下载/存储/探测/内存守卫/模型目录等用例；2026-12-20 加入 8 个家族 GGUF 与 `ModelMemoryGuard` MemAvailable 读取后 clean 构建并全量复跑 0 失败；2026-12-21 修复模型/后端切换内存检查时序并新增 `awaitLoadError` 退避单测后 clean 构建并全量复跑 0 失败；同日在 RMX5010 完成 `TfliteQuantInstrumentedTest` 2 项量化真机验收，并重跑 `AdaptabilityFallbackInstrumentedTest` 5 项、`ModelStoreTfliteInstrumentedTest` 2 项、`DetectionEngineInstrumentedTest` 1 项与 `GpuPageVerificationInstrumentedTest` 3 项全部通过，详见「LiteRT int8 量化分类与分割」与「真机 instrumented 回归」）。
- `app/src/main/cpp/CMakeLists.txt` 为 Debug 构建强制追加 `-O3 -DNDEBUG`：CMake 默认 Debug 下 ggml 无优化（实测仅 1.4 tok/s），加后在真机达到约 45–49 tok/s（最终 APK 实测 128 token 生成 49.34 / 49.44 tok/s）；接入 Snapdragon 运行时后 HTP0 路径实测 104.6–106.2 tok/s。若要进一步提速可开 `GGML_CPU_ALL_VARIANTS`（dotprod/i8mm 多版本动态 CPU 后端），当前 45 tok/s 已够用。
- ONNX 目前接入两条路径：语音（SenseVoice / VITS，`sherpa-onnx` JNI）与图像分类（`onnxruntime-android-qnn` 1.29.0 Java API）。图像分类支持单输入单输出、4 维图像输入网络：输入须为 NCHW `[1,3,H,W]`（或动态 batch `[-1,3,H,W]`）或 NHWC `[1,H,W,3]`（或动态 batch），通道数必须为 3，H/W 从模型读取、动态维度回退 224×224（单边上限 4096，batch > 1 拒绝）；输入/输出 dtype 支持 float32 / float16 / int8 / uint8，量化 I/O 须在模型内提供**标量** scale 与 zero_point（优先 graph `quantization_annotation`，否则取首层 DequantizeLinear / QuantizeLinear / QLinearConv / QLinearMatMul / QLinearAveragePool / QLinearGlobalAveragePool / QGemm 的输入参数，以及末层对应量化算子的输出参数；缺少参数或 zero_point 超出 dtype 范围时给出明确中文错误）；I/O 为 float32、内部含 Q/DQ 或 QLinear 算子的量化模型（如 `mobilenetv2-12-int8.onnx`）按普通 float32 模型运行；内部权重为 float16/量化的模型由 ONNX Runtime 按算子支持执行，应用只负责 I/O 转换；输出为任意秩张量（每次推理最多 100000 个元素类别，动态 batch 如 `[-1,1000]` 按 1 归一化，其余维度必须为静态正值），量化输出先反量化再做 softmax + Top-5；执行后端可选「自动（优先 XNNPACK，创建失败回退 CPU）/ CPU / XNNPACK / NNAPI / QNN NPU（HTP，创建失败或运行失败回退 CPU）」，使用 IntraOp 线程 1..8、InterOp 1、OptLevel.ALL_OPT，未接入 GPU EP 委托；QNN 版 AAR 未内置 XNNPACK / NNAPI EP，这两个选项及 `自动` 的 XNNPACK 尝试都会显示 CPU 回退；QNN 只对静态 QDQ 图真正走 HTP，动态 batch / 动态 shape 模型会被 QNN 静默回退 CPU（profiling `qnnRefs=0`）；预处理固定为拉伸缩放到 H×W（Canvas 双线性）+ ImageNet mean/std 归一化（与 torchvision 的 `Resize(256)+CenterCrop(224)` 不同，实测内置 MobileNetV2 对金毛照片仍给出正确 Top-1）；标签查找模型目录及上一级目录的 `imagenet_classes.txt` / `labels.txt` / `classes.txt`（≤ 4 MB，每行一个类别，截断到类别数），缺失时显示「类别 #n」；本地导入单个 `.onnx` 或同时多选 `.onnx` + 同名 `.onnx.data` 统一登记为 CLASSIFY 入口（仅凭目录探测无法区分语音/分类）；导入结果卡明确提示「仅单输入单输出 4 维图像分类模型可运行，语音模型 SenseVoice / VITS 请用内置下载，结构不符时页面会报错」，内置语音 ONNX 模型不走导入；外置权重仅支持与 `.onnx` 同目录、同名的单个 `.onnx.data`（不支持 `.onnx.data` 位于子目录或自定义 location 的模型），单独导入 `.onnx.data` 不会登记为模型，删除 ONNX 模型时同目录同名 `.onnx.data` 一并删除；`OrtEnvironment` 为进程级单例，卸载时只关闭 `OrtSession` 不关闭环境。
- LiteRT（TFLite）分类路径接单输入单输出图像分类网络：输入须为 NHWC `[1,H,W,3]`（H/W 从模型读取，内置 MobileNetV4 为 224×224），dtype 接受 float32 / int8 / uint8；输出秩 1~3，dtype 接受 float32 / int8 / uint8。默认 CPU/XNNPACK，分类页可开启「GPU 加速（OpenCL）」切到 `CompiledModel` GPU（失败自动回退 CPU/XNNPACK，Runtime 标签标注实际后端）。输入预处理为「保持 H:W 宽高比中心裁剪 → 面积重采样（antialias）到 H×W」，对齐 MobileNetV4 等模型卡流程（早期版本为 Canvas 拉伸缩放，大倍率降采样混叠会使 int8 金毛 Top-1 从约 0.98 跌到 0.66）；非量化 float32 输入归一化固定 ImageNet mean/std，int8/uint8 输入由 `LiteRtQuantContract` 按张量 scale / zeroPoint 推断实数域（约 [0,1] → 像素/255；约 [-1,1] → 像素/127.5-1；其他 → ImageNet mean/std）并量化写入缓冲（round-half-away-from-zero 加 zeroPoint 后裁剪）；量化输出先反量化，若已是概率分布（图内 softmax）则按总和归一化直接排序，否则对 logits 做 softmax 后取 Top-5；标签读取模型同目录 `imagenet_classes.txt` / `labels.txt` / `classes.txt`（≤4 MB，每行一个类别），缺失时显示「类别 #n」；内置标签为英文 ImageNet-1k 类名；不支持多输入/输出、非 NHWC 输入（如 NCHW 量化模型）或分割等其他任务结构。本地导入的单个 `.tflite` 由 `TfliteTaskProbe` 读取真实输入/输出张量形状契约后登记为 `CLASSIFY`（NHWC `[1,H,W,3]` + 1~3 维单输出，量化模型同样适用）、`DETECT`（4 输出 boxes/classes/scores/count 契约）、`SEGMENT`（单输出 `[1,H,W,C]` 且 H/W 与输入一致、C ∈ 2..64）或 `GENERIC`（仅保存，不进入任何任务页）；旧版本统一登记为 `CLASSIFY` 的导入记录首次进入模型库时自动迁移。`.task`（MediaPipe / LiteRT 任务包，ZIP 容器）会被明确拒绝为 `UNKNOWN` 并提示改用 `.tflite`；MNN 单文件导入仅保存为 `GENERIC`，不会显示可直接加载，只有内置下载的目录模型（`config.json` + `llm.mnn` + `llm.mnn.weight` + `tokenizer.mtok` + `llm_config.json`）可在对话页运行。
- 目标检测目前只接 EfficientDet-Lite0 这一种契约：模型必须自带 `TFLite_Detection_PostProcess` 后处理算子、输出 4 个张量（`[1,N,4]` boxes / `[1,N]` classes / `[1,N]` scores / `[1]` count，均为 float32）、输入为单张 NHWC 图像（H/W 从模型读取，内置 320×320）；输出张量在 FlatBuffer 里 shape 为空，需 `allocateTensors()` 之后才能读到尺寸；box 坐标按 `ymin,xmin,ymax,xmax` 归一化返回，代码裁剪到 0..1；类别下标等于 COCO labelmap 的 `id − 1`（官方 pbtxt 的 id 1..90 跳过 N/A 项），所以 `labels[index]` 才是类名，缺失标签时显示 `类别 #(index+1)`；默认 CPU/XNNPACK，检测页可开启「GPU 加速（OpenCL）」走 `CompiledModel`（266/267 节点加速，1 节点回退 CPU；GPU 候选框数量与次高分数与 CPU 略有差异但最高分一致，加载失败自动回退 CPU）；模型内置的 `use_regular_nms=0` 已是类别无关 fast NMS，应用层仍固定再做一次类别无关贪心 NMS（IoU 0.45，不可调，阈值过滤在 NMS 之前，最多取 `candidateCount` 个）作为去重兜底，`nmsDropped` 只统计应用层合并掉的数量；阈值滑杆只影响显示、不改变推理结果；标签查找顺序为 模型目录/上一级目录的 `labels.txt`（检测页导入的自定义标签）→ `coco_labels.txt` → `classes.txt` → 内置 COCO 90 类；自定义标签仅通过检测页「导入 labels.txt」写入当前模型文件所在目录（本地导入的模型共用 `imports/labels.txt`），文件 ≤ 256 KB、有效 1..1000 行、按行对应输出下标（从 0 开始），规范化写回时保留行序并丢弃空行，类别不足时回退「类别 #n」，不校验行数与模型类别数是否一致；「恢复默认标签」直接删除该 `labels.txt` 并重载模型；保存标注图使用当前阈值过滤后的可见框，烧录到预览解码图（最长边 ≤ 1024 px）的副本上（不导出原分辨率原图，0 个目标时不可保存），框线与标签样式与预览页共用 `DetectionAnnotator`（6 色轮换、`类别 置信度%`），Android 10+ 经 MediaStore 写入 `Pictures/Fern/fern_detect_<ts>.png`、Android 9 写入应用专属外部图片目录并触发 MediaScanner（与超分页共用 `GallerySaver`）；本地导入的 `.tflite` 一律按张量契约识别任务，检测页只列出 `formatId=tflite` 且 `task=DETECT` 的已安装模型，不再混入分类模型或提供跨任务入口；旧版本统一登记为 `CLASSIFY` 的导入记录会按真实契约自动迁移。
- 图像分割接单输入单输出、NHWC 的语义分割契约：模型输入须为 `[1,H,W,3]`（H/W 从模型读取，内置 MediaPipe Selfie 256×256、DeepLabV3 257×257），dtype 接受 float32 / int8 / uint8，输出须为与输入同高宽的 `[1,H,W,C]` 逐像素输出（C ∈ 2..64，dtype 接受 float32 / int8 / uint8；float32 为 logits，量化输出反量化后 argmax，正 scale 下直接按码值 argmax）。float32 输入归一化固定为像素 / 255 到 [0,1]（MediaPipe ImageToTensor 约定；该模型若直接传 raw 0..255 会输出 NaN），int8/uint8 输入由 `LiteRtQuantContract` 按 scale / zeroPoint 推断实数域（DeepLabV3 为像素 / 127.5 - 1）并量化；输入图片仍拉伸缩放到 H×W（语义分割保留全图视野，upright 不裁剪）。默认 CPU/XNNPACK（线程 `min(availableProcessors, 4)` 并限制在 1..8），分割页可开启「GPU 加速（OpenCL）」（Selfie 175/175 节点全加速，DeepLabV3 OpenCL 全加速，失败自动回退 CPU）；类别名与配色内置在 `SegmentationPostprocess`：6 类人像（0 背景 = 蓝灰 `#90A4AE` 仅图例不着色，1 头发红 / 2 身体皮肤橙 / 3 面部皮肤黄 / 4 衣服蓝 / 5 其他配饰紫）与 21 类 PASCAL VOC 中文标签（背景 / 飞机 / 自行车 / 鸟 / 船 / 瓶子 / 公交车 / 汽车 / 猫 / 椅子 / 牛 / 餐桌 / 狗 / 马 / 摩托车 / 人 / 盆栽 / 绵羊 / 沙发 / 火车 / 电视；保留前 6 色、≥6 类按黄金角 HSV 生成互异颜色，背景不着色，OVERLAY_ALPHA 0.55，掩码按最近邻放大到预览尺寸）；其他类别数回退「类别 #n」，类别数超出 64 或非 NHWC / 非单输出 / 量化 scale 非正时加载报错而不崩溃；不读取外部标签/调色板文件；本地导入的 `.tflite` 同样按张量形状契约识别任务，分割页只列出 `formatId=tflite` 且 `task=SEGMENT` 的已安装模型；旧版本 `CLASSIFY` 记录自动迁移，结构不符的模型不会误入分割页；不支持 MediaPipe `.task` 打包格式与非 NHWC 输入（如 NCHW 量化模型）；Selfie 模型针对人像训练，动物、风景等非人像图片可能被误分为其它类别（人物主体 < 1% 时提示几乎全是背景）；只展示占比、图例与掩码叠加，不导出掩码图或抠图结果。
- ExecuTorch 目前只接 EfficientNetV2-S 图像分类契约：要求 `Module.getMethods()` 含 `forward`，输入固定 float32 NCHW `[1,3,384,384]`、输出固定 1000 个 float32 logits（ExecuTorch Java API 不暴露输入/输出张量形状元数据，引擎无法像 TFLite 那样从模型读取尺寸，不符合该契约的 `.pte` 会加载失败或报错）；运行时为 `executorch-android-qnn:1.5.1`（含 XNNPACK CPU 与 QNN Hexagon NPU 后端），普通 XNNPACK 导出（内置 int8 模型）走 CPU，经 ExecuTorch QNN 导出的 `.pte`（文件头前 64 KB 含 `QnnBackend`）自动走 Hexagon NPU；QNN context binary 必须与 `qnn-runtime` 版本匹配（当前显式 `qnn-runtime:2.43.0` 对应 QNN SDK 2.43.0，2.42 会报 magic 不匹配）；QNN AAR 与 Vulkan AAR 共用同名 `libexecutorch.so` 互斥，切换后不再支持 Vulkan pte；QNN pte 目前需用户在外部用 QNN SDK 导出后通过本地导入使用（应用未内置分发）；不支持动态形状、多方法、LLM 等其它模型结构；`Module.load` 以 `LOAD_MODE_FILE` 整文件读入内存，32–46 MB 级分类模型可用，更大的 LLM `.pte` 不在当前范围；预处理为短边双线性缩放到 384 → 中心裁剪 384×384 → ImageNet mean/std 归一化（近似 torchvision `Resize(384)+CenterCrop(384)` 的 antialias 双线性）；输入预处理与推理均在调用线程同步执行；标签查找 `.pte` 所在目录及上一级目录的 `imagenet_classes.txt` / `labels.txt` / `classes.txt`（≤4 MB），缺失时显示「类别 #n」；`.pte` 以偏移 4 字节 `ET12` 识别为 B 级，无该标识时退回扩展名 C 级并警告；实测运行时 1.5.1 可加载 v1.4.1 导出的模型，但 ExecuTorch 官方不保证跨版本前向/后向兼容，升级运行时前需重新验证。
- ncnn 目前只接图像超分（Real-ESRGAN 类单输入单输出 ×4 网络）：输入最长边 ≤ 1024 px 且总像素 ≤ 1,048,576（超限在解码阶段等比缩小），输出最长边 ≤ 6144 px；仅支持 `scale=4`；输入 blob 名固定 `data`、输出固定 `output`，其它结构（多输入/多输出、检测/分割等 ncnn 网络）加载会失败；输入位图透明通道被忽略，输出为不透明 PNG；分块固定 `tile=256`、`pad=16`，取消在块间生效（当前块结束后中止）；CPU 线程数 `min(availableProcessors, 6)`；Vulkan GPU 实例 `create_gpu_instance()` 进程内只探测一次且常驻、不随模型卸载销毁；Vulkan 加载/推理失败会自动回退 CPU；仅打包 `arm64-v8a` 预编译库；超分页可在多个已安装的 ncnn 超分模型间切换（下拉选择），但放大倍数固定 ×4、tile 大小固定 256（界面不可调）；可通过本地导入同名 `.param` + `.bin` 使用结构兼容的模型。
- MNN 默认只接 CPU 后端（`backend_type=cpu`，线程数取设备推荐值；`MnnEngine.load` 预留 `preferOpenCl` 实验参数，基准实测 0.6B 模型 OpenCL decode 反而略慢且首次 prefill 有 1.2 s shader/权重上传开销，未接 UI）；固定 `reuse_kv=false` + `prompt_cache=false`，每轮都用最近 ≤12 条历史做全量重预填充（取消 / 清空绝对干净，代价是长对话预填充变慢：480 tokens 约 1.5 s）；为兼容 Qwen3 混合思考模型，模板上下文固定 `enable_thinking=false`（不展示思考段）；停止生成在 prefill 阶段无法打断，只在 decode 的 token 粒度生效。统计（输入 / 生成 tokens、预填充 / 解码耗时）取自 `LlmContext`（`prompt_len`、`output_tokens.size()`、`prefill_us`、`decode_us`）。
- LiteRT-LM 对话页提供「GPU 加速（OpenCL）」开关（默认关，持久化到 `fern_chat_prefs/litertlm_gpu`）：0.19.1 的 `Backend.GPU()` 已验证 decode +45–65%，但 load 从 0.77 s 增至 2.9–4.35 s，且 SDK 日志有 KV cache buffer edge case 警告，GPU 加载失败会自动释放并以 CPU 重试并在 `actualBackend` 标注。其生成的统计为近似值：首字延迟记为「预填充」，生成 token 数取流式增量文本块数，输入 token 数 = 会话 `tokenCount` 增量 − 生成块数。多轮历史由 SDK 内部保存，取消/清空重建会话时只回填最近 ≤12 条已完成消息。0.6B 动态 int4 模型质量有限（如会原样复述用户句子），属模型本身能力。
- GGUF 对话每次生成都会清空 KV 缓存并重建完整 prompt（无 token 级增量复用），长对话靠截断头部保证不超 `n_ctx`（默认 4096，最大生成 1024 tokens）；对话页「GGUF 后端」可选 自动 / CPU / OpenCL GPU / Hexagon NPU（持久化到 `fern_chat_prefs/gguf_backend`）：自动依次尝试 Snapdragon HTP0（ubatch 1024）→ OpenCL GPU → CPU 静态库，手动选择的后端失败也会回退 CPU；OpenCL 首次加载约 29.6 s（kernel 编译），HTP 加载约 0.6 s，CPU 静态库加载约 0.2 s；`libfern_llama_sd.so` 仅支持 Snapdragon 工具链对应的 arm64 设备，非 Snapdragon 设备自动回退 CPU 静态库。对话页对 Qwen3 / MiniCPM5 显示「关闭思考（更快）」开关（默认开启，持久化到 `fern_chat_prefs/gguf_disable_thinking`，生成中禁用，下次发送生效无需重载模型）：Qwen3 开启时系统提示词追加 `/no_think`，MiniCPM5 由 `LlamaPrompt.buildMiniCpm5Prompt` 按官方模板渲染（关闭时插入空 `<think>\n\n</think>\n\n`，开启时 prompt 以 `<think>\n` 结尾）。LiteRT-LM 的上下文由 SDK `Conversation` 累加，`maxNumTokens` 默认 2048、单轮最大输出 1024 tokens。
- 对话模型加载前会经 `ModelMemoryGuard` 做门槛检查：GGUF / LiteRT-LM / MNN 要求可用内存 ≥ 模型大小 + max(512 MiB, 模型大小/3)，非对话模型预留 256 MiB；可用内存取 `ActivityManager.MemoryInfo.availMem` 与 `/proc/meminfo` `MemAvailable` 的较大值（Android 16 上 KReclaimable 较大时 `availMem` 会低估实际可回收内存）。`ChatViewModel.ensureModel()` 先停止生成并卸载旧对话引擎，再以 `awaitLoadError()` 最多探测 12 次 × 250 ms 等待 DSP/GPU 内存回收；仍不足时以中文错误提示关闭后台应用或换小模型，不触发原生 OOM（`requiredBytes` / `memoryLoadError` / `awaitLoadError` / `MemAvailable` 解析均有 JVM 单测覆盖，2026-12-21 真机连续后端/跨模型切换验收通过）。
- GGUF 的 MoE 架构（`granitemoe` / `olmoe`）可以导入和探测，但当前 llama.cpp 运行时在这两个模型上不稳定：CPU 连续第二轮生成、OLMoE HTP0 较长生成长度会随机卡死，OpenCL 在加载阶段挂起；因此这 2 个 MoE 模型未收录进内置目录（实测数据见「MoE 架构 GGUF 实测」）。`minicpm5_moe`（MiniCPM5-15B-A2.5B）在 IQ2_S 上三后端均可稳定运行，已作为内置模型收录（IQ2_S，5.29 GB，需 16GB 内存）；官方 Q4_K_M（9.12 GB）在 16GB 机被内存门槛拦截，未收录（见「MiniCPM5-15B-A2.5B 实测」）。
- GGUF 若未内嵌 `tokenizer.chat_template`（如 `bartowski/microsoft_Phi-4-mini-instruct-GGUF`），Fern 会按路径/描述识别 Phi-4-mini 并手动套用官方 `<|role|>content<|end|><|assistant|>` 模板；其他未带模板的非 Qwen / MiniCPM / Phi-4-mini GGUF 仍走 ChatML 兜底，可能影响指令遵循质量。Phi-4-mini Q4_K_M 三后端可运行且 HTP0 约 19–20 tok/s，但数学推理测试偏弱，已按「能运行都加进去」收录进内置目录并在描述中标注质量限制（见「Microsoft Phi-4-mini-instruct 3.8B 实测」）。InternLM2.5 的 bartowski GGUF 存在特殊 token 被改写为 `[UNUSED_TOKEN_*]` 的转换瑕疵，输出可能夹带字面 `<|im_end|>` 或工具 token，亦已在目录描述标注。
- Fern 不内置 T2I/扩散模型，也不打包 Local Dream 的代码、模型或原生库；文生图仅通过外接本机 Local Dream（需用户自行安装，CC BY-NC 4.0）提供，详见「外接 Local Dream NPU 文生图」一节。当前界面只开放 512×512：`anythingv5npu` 等 SD1.5 NPU 模型按固定分辨率导出，实测传 512×768 虽返回 200 与 512×768 PNG，但内容是噪声；`/health` 200 只表示服务在监听，不保证模型与参数匹配；若 Local Dream 的后端原生子进程已退出而 ForegroundService 仍在，可能需强行停止 Local Dream 后重新打开并进入模型；ColorOS 等系统需给 Local Dream「完全允许后台行为」，首次跨应用跳转可能弹系统确认框。stable-diffusion.cpp + SD1.5 Q4_0 的独立 CPU 可行性验证见「T2I（稳定扩散）可行性验证」，未集成也未收录内置目录。
- 下载仅在前台运行（离开应用后协程随进程结束；`.part` 保留，下次点击可续传）；下载/登记完整性：每个目录文件校验大小与 SHA-256，206 续传校验 `Content-Range`，已有文件必须大小和哈希都匹配才跳过；`ModelStore` 登记目录模型时严格校验全部文件，`refresh()` 对缺失配套（目录文件、ncnn .bin、ONNX .data）自动隐藏；索引原子替换，损坏索引备份为 `installed.json.corrupt`，删除操作只作用于本仓库目录/imports 内的文件。
- 内置目录中对话模型有 GGUF（14 档：Qwen3-0.6B / Qwen3-1.7B / Qwen3-4B-Instruct-2507 / Qwen3-8B / Qwen2.5-1.5B / MiniCPM5-15B-A2.5B / Gemma 3 1B / GLM-Edge-1.5B / SmolLM2-1.7B / DeepSeek-R1-Distill-Qwen-1.5B / Llama 3.2 3B / Mistral-7B v0.3 / InternLM2.5-7B / Phi-4-mini）、LiteRT-LM（Qwen3-0.6B）与 MNN（Qwen3-0.6B），语音模型为 ONNX，图像超分为 ncnn，图像分类为 TFLite（float32 / int8 量化）、ExecuTorch 与 ONNX，目标检测为 TFLite（EfficientDet-Lite0），图像分割为 TFLite（MediaPipe Selfie Multiclass float32、DeepLabV3 int8 量化，共 26 个内置模型）；若需更多模型，只需往 `ModelCatalog.models` 追加条目（仓库、文件清单、字节数与 SHA-256）。

## 许可证

- 本项目源代码以 **Apache License 2.0** 发布，见 `LICENSE`。
- 随 APK 分发的第三方组件（llama.cpp 0e66cad（含 Snapdragon OpenCL/Hexagon 运行时与 Adreno OpenCL kernels 许可）、sherpa-onnx、ONNX Runtime（静态链接 1.28.2 + `onnxruntime-android-qnn` 1.29.0 / Qualcomm QNN Runtime 2.43.0）、litertlm-android / LiteRT-LM 0.19.1、LiteRT 2.5.0 + litert-gpu 2.5.0 / TFLite、executorch-android-qnn 1.5.1 / ExecuTorch、fbjni 0.7.0、nativeloader 0.10.5、MNN 3.6.2 prebuilt、ncnn 20261020 + glslang、AndroidX / Compose、OkHttp、Gson 等）及其静态链接依赖的署名与许可信息见 `THIRD_PARTY_NOTICES.md`。构建未启用 espeak-ng（GPL-3.0）。
- **Local Dream 不在 Fern 的 APK、代码或分发范围内**：Fern 不打包也不分发 Local Dream 的应用、代码、模型或原生库；Local Dream 是用户自行安装的独立应用（CC BY-NC 4.0，非商用许可），与 Fern（Apache-2.0）仅通过本机 HTTP 接口通信，不构成衍生或组合作品。Fern 内置模型目录亦不收录 Local Dream 的模型；需要文生图时请自行安装并遵守 Local Dream 的许可条款（仅限非商业用途）。
- 界面图标的路径形状参考 Google Material Icons（Apache-2.0），以 VectorDrawable 形式内嵌于 `app/src/main/res/drawable/ic_*.xml`。
- 内置目录的模型权重在运行期由用户自行下载、不随 APK 分发：Qwen3 / Qwen2.5 / Qwen3-0.6B-MNN（`MNN/Qwen3-0.6B-MNN` 仓库 LICENSE）、SmolLM2、Mistral-7B-Instruct-v0.3 为 Apache-2.0，MiniCPM5-15B-A2.5B IQ2_S（`bartowski/MiniCPM5-15B-A2.5B-GGUF`，沿用 OpenBMB/MiniCPM5-15B-A2.5B 的 Apache-2.0 许可）为 Apache-2.0，SenseVoice-Small 为 Apache-2.0（FunASR MODEL_LICENSE 要求署名并保留模型名），Real-ESRGAN x4plus anime 6B ncnn 版按上游 Real-ESRGAN / HF 仓库 `HNoise7676/RealESRGAN_x4plus_anime_6B_NCNN` 声明为 BSD-3-Clause，MobileNetV4 Conv Small TFLite（`byoussef/MobileNetV4_Conv_Small_TFLite_224`，原权重为 timm `mobilenetv4_conv_small.e2400_r224_in1k`，模型卡声明 Apache-2.0）为 Apache-2.0，EfficientNetV2-S ExecuTorch（`software-mansion/EfficientNetV2-S-ExecuTorch`，模型卡声明 Apache-2.0；底层网络与权重来自 PyTorch torchvision EfficientNetV2-S，BSD-3-Clause）为 Apache-2.0，MobileNetV2 ONNX（`onnxmodelzoo/mobilenet_v2_Opset17`，模型卡声明 Apache-2.0；由 PyTorch torchvision MobileNetV2 导出，torchvision 为 BSD-3-Clause）为 Apache-2.0，EfficientDet-Lite0 TFLite（`litert-community/efficientdet`，模型卡声明 Apache-2.0，与 TensorFlow Model Garden `efficientdet/lite0/int8/1` 为同一权重）为 Apache-2.0，MediaPipe Selfie Multiclass TFLite（`litert-community/MediaPipe-Selfie-Segmentation`，模型卡声明 Apache-2.0，权重来自 Google MediaPipe Selfie Segmentation）为 Apache-2.0，MobileNetV4 Conv Small int8 TFLite（`anan19990108/mobilenetv4-conv-small-int8-onnx-tflite-qnn`，模型卡声明 Apache-2.0，权重来自 timm `mobilenetv4_conv_small`）为 Apache-2.0，DeepLabV3 int8 TFLite（`anan19990108/deeplabv3-257-int8-onnx-tflite-qnn`，模型卡声明 Apache-2.0，权重来自 torchvision DeepLabV3）为 Apache-2.0；Gemma 3 1B 为 **Gemma Terms of Use**，GLM-Edge-1.5B 为 **GLM-Edge License**（商用需按上游要求登记并标注 Built with GLM-Edge），DeepSeek-R1-Distill-Qwen-1.5B 与 Phi-4-mini 为 **MIT**，Llama 3.2 3B Instruct 为 **Llama 3.2 Community License**，InternLM2.5-7B 为 **InternLM 自定义许可**（代码 Apache-2.0，权重商用需申请），**VITS-zh-ll 上游未声明许可证**，仅建议个人学习使用；商用或上架前请替换为许可证明确的 TTS 模型。