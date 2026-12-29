# Fern 真机实测与历史验证记录

> 本文件收容根 `README.md` 对外版拆分出的 2026-12-18 ~ 2026-12-23 真机实测、模型源下载校验与调试沿革（治理规范 §8「历史沿革不进对外版」）。
> 以下内容按原文保留，供复核与追溯；当前能力、安装与使用入口见根 `README.md`，引擎细节见 [`data-flow.md`](data-flow.md)。

## 模型源下载校验记录（原文）

> 2026-12-18 实测：两条通道均支持 `Range`（返回 206 与 `Content-Range` 总长度，与目录中登记的文件大小一致），
> 可断点续传；ModelScope CDN 要求带 `User-Agent`（不带会 403），下载器已统一附带 `User-Agent: Fern-Android/0.1`。
> 语音模型与 LiteRT-LM 官方容器在 ModelScope 上没有同名仓库，因此只能走 HF 镜像；MNN 官方目录模型（`MNN/Qwen3-0.6B-MNN`）目前登记的是 ModelScope 源（2026-12-18 实测 5 个文件均可下载、字节数一致）。
> ncnn 超分模型只登记 HF 镜像源 `HNoise7676/RealESRGAN_x4plus_anime_6B_NCNN`（2026-12-18 实测 `.param` 43,719 B 与 `.bin` 17,871,500 B 均可从 hf-mirror 下载，落盘字节数与远端一致）。
> TFLite 分类模型只登记 HF 镜像源 `byoussef/MobileNetV4_Conv_Small_TFLite_224`（2026-12-18 实测 `.tflite` 15,079,718 B 与 `imagenet_classes.txt` 10,472 B / 1000 行均可从 hf-mirror 下载，落盘字节数一致；该仓库仅提供 HF 镜像）。
> ExecuTorch 分类模型只登记 HF 镜像源 `software-mansion/EfficientNetV2-S-ExecuTorch`（2026-12-18 实测 `xnnpack/efficientnet_v2_s_xnnpack_int8.pte` 33,572,128 B 与经 `overrideRepo` 指向同一 hf-mirror 的共享标签 `imagenet_classes.txt` 10,472 B 均可下载，落盘字节数一致；模型卡标注对应 ExecuTorch runtime v1.4.1，实测 1.5.1 运行时可直接加载并推理）。
> ONNX 分类模型只登记 HF 镜像源 `onnxmodelzoo/mobilenet_v2_Opset17`（2026-12-19 实测 `mobilenet_v2_Opset17.onnx` 13,992,248 B / SHA-256 `1acdc7323ff91c6e47866b8507af26514b1c2d94f765afc0d210277ea084eb47` 与经 `overrideRepo` 指向同一 hf-mirror 的共享标签 `imagenet_classes.txt` 10,472 B 均可下载，落盘字节数一致；模型卡声明 apache-2.0，由 PyTorch torchvision MobileNetV2 导出，IR 8 / opset 17，输入 `x` `[1,3,224,224]` float32（NCHW），输出 `[1,1000]` logits，不随 APK 分发标签或权重）。
> EfficientDet-Lite0 检测模型只登记 HF 镜像源 `litert-community/efficientdet`（2026-12-18 实测 `efficientdet_lite0_detection.tflite` 4,561,184 B 可下载；模型卡标注 apache-2.0，并写明与 `tensorflow/efficientdet/lite0/int8/1` 为同一 TFLite 模型；仓库不含标签文件，类别名由 App 内置 COCO 映射提供）。
> MediaPipe Selfie 分割模型只登记 HF 镜像源 `litert-community/MediaPipe-Selfie-Segmentation`（2026-12-18 实测 `selfie_multiclass.tflite` 16,371,837 B 可下载，落盘字节数与 SHA-256 `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0` 与 hf-mirror 一致；仓库无独立标签/调色板文件，类别名与配色由 App 内置）。
> MobileNetV4 量化分类模型只登记 HF 镜像源 `anan19990108/mobilenetv4-conv-small-int8-onnx-tflite-qnn`（2026-12-21 实测 `tflite/model.tflite` 4,152,048 B、SHA-256 `3ec2f2c8969dab274d9cf4c85bb381d03d2b9ff3181b68764d8d6f4b710f15b9`；模型卡声明 Apache-2.0，输入 int8 `[1,224,224,3]`（scale=1/255、zp=-128，图内完成 RGB 归一化）、输出 int8 `[1,1000]` 概率（图内已含 softmax），标签经 `overrideRepo` 复用 `byoussef/MobileNetV4_Conv_Small_TFLite_224` 的 `imagenet_classes.txt` 10,472 B / SHA-256 `1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5`）。
> DeepLabV3 量化分割模型只登记 HF 镜像源 `anan19990108/deeplabv3-257-int8-onnx-tflite-qnn`（2026-12-21 实测 `tflite/model.tflite` 1,025,056 B、SHA-256 `3824742bb0a5711d992dec09f188c51c7c42438c48a61bab71ac8980d3c2fdfb`；模型卡声明 Apache-2.0，输入 int8 `[1,257,257,3]`（scale=1/127.5、zp=-1，即像素 / 127.5 - 1）、输出 int8 `[1,257,257,21]` logits（scale=0.22541315853595734、zp=-80），PASCAL VOC 21 类中文标签由 App 内置）。
> 原 MobileNetV2 int8 channelwise 分类模型（`litert-community/MobileNet-v2`）因上游模型卡未声明许可证，已于 2026-12-23 从内置目录移除（不再登记、不再内置）；NCHW 分类链路保留 MobileNetV3-Small int8。
> MeloTTS 中英 TTS 只登记 HF 镜像源 `csukuangfj/vits-melo-tts-zh_en`（`model.int8.onnx` 53,517,430 B，HF LFS 元数据 SHA-256 `f085f5079e05f039b800aeb542f5253c26a303211b0c6465d0d9387977855a63`；`tokens.txt` 655 B、`lexicon.txt` 6,837,671 B 与 4 个 `.fst` 已实测下载并核对大小与 SHA-256；仓库 LICENSE 为 MIT（Copyright (c) 2024 MyShell.ai），模型由 MyShell.ai MeloTTS 转换并做 int8 导出，单女声中英双语）。
> MobileNetV3-Small int8 分类模型只登记 HF 镜像源 `Arm/mobilenet-v3-small-int8-litert`（2026-12-21 实测 `mobilenet_v3_small_android_litert_optimized.tflite` 2,952,376 B、SHA-256 `6a6b1d103220c1c2b45e297c58659b8dad5664850c0234791311ea8de6bfbb6e`；模型卡声明 BSD-3-Clause，原模型 torchvision MobileNetV3-Small；输入 float32 `[1,3,224,224]` NCHW（ImageNet mean/std）、输出 int8 `[1,1000]` logits（scale=0.1655928939、zp=-14），模型卡 ImageNet Top-1 65.28% / Top-5 86.01%，标签经 `overrideRepo` 复用同一份 `imagenet_classes.txt`）。
> MiniCPM5-15B-A2.5B IQ2_S 同时登记 ModelScope 与 HF 镜像源（2026-12-19 实测 ModelScope 分片断点续传补齐到 5,289,284,896 B，SHA-256 `b6cba7ba0131a7aaab72d463a6ef2ca1c57ceb99f6ba805bd3f9b829147f6d5c` 与目录一致；模型卡沿用 OpenBMB/MiniCPM5-15B-A2.5B 的 Apache-2.0 许可）。
> 2026-12-20 新增的 8 个模型家族 GGUF（Gemma 3 / GLM-Edge / SmolLM2 / DeepSeek-R1-Distill / Llama 3.2 / Mistral / InternLM2.5 / Phi-4-mini）均同时登记 ModelScope 与 HF 镜像源，ModelScope 下载落盘文件的大小与 SHA-256 已逐一校验；GLM-Edge 在两个源上的仓库组织名不同（见上表），其余两源同仓库。
> DreamShaper 8 LCM 文生图模型只登记 HF 镜像源 `haven-ai-companion/dreamshaper8-lcm-gguf`（`DreamShaper8_LCM_q4_0.gguf` 1,625,373,856 B，SHA-256 `a59b01541f145b1f799390922d99eb1182274e05f9e3037b7f627c5577b78866` 与 HF LFS 元数据一致；模型卡声明 CreativeML OpenRAIL-M；ModelScope 无同名仓库）。hf-mirror 单连接速率约 150–250 KB/s，首次完整下载约 2–3 小时，支持 HTTP Range 断点续传与暂停/继续。

## 设备安装备注（原文）

> realme RMX5010（ColorOS）上 `adb install -r` 会被系统安装向导拦截，改用 `adb push app-debug.apk /data/local/tmp/fern.apk` + `adb shell pm install -r /data/local/tmp/fern.apk` 可直接安装；`pm grant` 授予 `RECORD_AUDIO` 会被 ColorOS 拒绝，需在录音时点系统弹窗「使用时允许」。

## 真机实测与验证沿革（原文）

### 真机复验（2026-12-23 · R8 release 包 · realme RMX5010 / Android 16）

> 被测包为 debug 签名（`-PfernUseDebugSigning=true`）的 R8 release 产物，覆盖安装保留原有 19 个模型数据。

| 项目 | 实测结果 |
| --- | --- |
| 内置模型目录 | 28 个内置模型；MeloTTS 中英 TTS（60.6 MB · MIT）卡片正常展示，内置目录中已无 MobileNetV2 int8 TFLite 条目（设备上此前安装的 `mobilenetv2-int8-tflite` 仍按已安装模型列出） |
| 首页 / 模型库 | 冷启动 COLD 179–208 ms 无崩溃；预置 MeloTTS 后首页「已安装 20 个模型 · 语音 1」、语音工具卡片「识别 0 · 合成 1」 |
| 语音合成（MeloTTS） | 设备当时无法解析 hf-mirror.com，改用 PC 下载 7 个文件（SHA-256 与内置目录一致）经 `run-as` 预置到 `files/models/vits-melo-tts-zh-en/` 并登记 `installed.json` → 语音页显示「已加载 · MeloTTS 中英 TTS · 57.8 MB · HF 镜像」→「合成并播放」→ 已合成 3.64 秒音频 · 采样率 44100 Hz · 耗时 6.15 秒，播放进度 0:03 / 0:03，无崩溃 |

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
- `TfliteEngine`：接受 float32 / int8 / uint8 NHWC 输入与 1~3 维输出；量化输入写入 `ByteBuffer` 或 GPU `writeInt8`，量化输出反量化；若反量化结果已是概率分布（有限、约 [0,1]、总和 0.5..1.5）直接按总和归一化排序，否则对 logits 做 softmax；输出 `inputDtype` 标签（如 `int8（量化）`）；`loadLabels` 按「模型文件同目录 → 上一级模型目录」查找 `imagenet_classes.txt / labels.txt / classes.txt`（适配内置 `tflite/model.tflite` + 根目录标签的目录布局）。
- `TfliteImagePreprocess`：分类预处理改为「保持目标宽高比中心裁剪 + 面积重采样（antialias）」对齐模型卡流程，替代原先 Canvas `FILTER_BITMAP_FLAG` 拉伸缩放；按输出行按需读取源图行，避免额外拷贝整图。修复前旧 Canvas 大倍率双线性降采样不做抗锯齿积分，实测 int8 金毛狗图 Top-1 概率只有 0.6634（导出设备实际输入字节在主机推理可复现同一数值）；改为面积重采样后为 0.9798，float32 MobileNetV4 也从旧 UI 的 66.4% 提升到 94.3%。
- `TfliteSegmentationEngine`：接受 float32 / int8 / uint8 输入与输出；float32 沿用像素 / 255，量化输入按 `LiteRtQuantContract` 推断并量化；CPU 走 `ByteBuffer`，GPU 量化输入 `writeInt8`、量化输出 `readInt8`；量化码直接 argmax（反向/正向映射取决于 scale 正负，加载时校验 scale > 0），结果填 `inputDtype`。
- `SegmentationPostprocess`：新增 PASCAL VOC 21 类中文标签与 `labelsFor(classes)`（6 类 Selfie / 21 类 PASCAL / 其他回退「类别 #n」）；`paletteColor` 保留前 6 色、≥6 类按黄金角 HSV 生成互异颜色；新增 `argmaxMaskFromQuantized` 与默认按类别数生成标签。
- `ModelCatalog`：新增 `mobilenetv4-int8-tflite` 与 `deeplabv3-257-int8-tflite`，内置模型 24 → 26；两个模型的远程文件与 `entryFile` 均按 HF 仓库实际子目录写为 `tflite/model.tflite`（修正原根路径 `model.tflite` 导致的 HTTP 404，单测断言下载 URL 以 `/resolve/main/tflite/model.tflite` 结尾）；`SegmentationScreen` / `SegmentationViewModel` / 分类与分割页文案按 6 类 / 21 类与量化 dtype 动态展示；本地导入 `.tflite` 仍按 NHWC 形状契约识别，量化只改变 dtype 不改变任务推断。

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
- clean 构建：`.\gradlew.bat clean testDebugUnitTest lintDebug assembleDebug --console=plain` 通过（2m22s），JVM `18 suites / 133 tests / 0 failures`、`:app:lintDebug` 通过，Debug APK **163,863,905 B（约 156.27 MiB）**，SHA-256 `558C0897BA71BDB9F8C341F3CD065547EB322C5EA68C03EAB9D3535B8C25CA71`；版本保持 `0.1.0` / `versionCode 1`，未建 tag/Release。
- UI 端到端验收（2026-12-21 第二次解锁后在 RMX5010 上真实操作完成，debug APK 为含 `tflite/model.tflite` 路径修复的构建）：
  - 模型库内置下载：UI 依次下载安装 `MobileNetV4 Conv Small · int8 · LiteRT`（4.0 MB，`tflite/model.tflite` + 根目录 `imagenet_classes.txt`，卡片显示「已安装到本机 / 分类」）与 `DeepLabV3 · int8 · LiteRT`（1001.0 KB，`tflite/model.tflite`，卡片显示「已安装到本机 / 分割」并出现「已安装到本机」提示）。
  - 分类页：由模型库点「分类」进入并自动选中 int8 模型，显示 `已加载`、`LiteRT 2.5.0 · CPU/XNNPACK · 4 线程 · 输入 1×224×224×3（NHWC · int8（量化））· 输出 1×1000 · 加载 18 ms`、`类别标签：imagenet_classes.txt（1000 类）`；Photo Picker 选入 `fern_dog.jpg`（533×800）→「开始分类」→ 页面显示 Top-1 `golden retriever`、`Top-1 置信度 98.0%`、Top-5（Labrador retriever 0.8%、kuvasz 0.4%、Tibetan mastiff 0.4%、Great Pyrenees 0.4%）与 `推理 4 ms（预处理 93 ms）· 输入 224×224 int8（量化） NHWC · softmax over 1000 类 · 标签 imagenet_classes.txt`。
  - 分割页：由模型库点「分割」进入并自动选中 DeepLabV3 int8，显示 `已加载`、`LiteRT 2.5.0 · CPU/XNNPACK · 输入 1×257×257×3（int8（量化） NHWC）· 输出 1×257×257×21 · 21 类 · 加载 6 ms`；选入同一张 533×800 狗图 →「开始分割」→ 预览图叠加蓝色半透明狗掩码，结果卡显示 `背景 67.1% / 狗 32.9%`、其余 19 类 0.0% 的 21 类中文图例及 `推理 5 ms（预处理 52 ms）· 输入 257×257 int8（量化） NHWC · 掩码 257×257×21 · LiteRT 2.5.0 · CPU/XNNPACK`；GPU OpenCL 路径由 `TfliteQuantInstrumentedTest` 引擎级真机测试覆盖且与 CPU 占比一致。

### LiteRT NCHW 输入适配（2026-12-21 · RMX5010 · 不发布新版本）

**选型与模型契约**

- 分类：`litert-community/MobileNet-v2` 的 `mobilenet_v2_int8_channelwise.tflite`（4,005,520 B，SHA-256 `8ec776c5b4cd99a024f7dd3f2c9eced750d80f5ebeca6de7bc8021ecf922c9c3`）：输入 int8 `[1,3,224,224]` NCHW（scale=0.0175858438、zp=-14，实数域约 [-2.00, 2.48] → `LiteRtQuantContract` 推断为 ImageNet mean/std 域），输出 int8 `[1,1000]` logits（scale=0.0659483671、zp=-82）；模型卡未声明许可证并注明原模型许可证缺失（原权重来自 torchvision MobileNetV2，BSD-3-Clause），App 许可证行按「未声明」展示并在 `THIRD_PARTY_NOTICES.md` 标注仅建议个人学习；模型卡标注 GPU Not supported。
- 分类：`Arm/mobilenet-v3-small-int8-litert` 的 `mobilenet_v3_small_android_litert_optimized.tflite`（2,952,376 B，SHA-256 `6a6b1d103220c1c2b45e297c58659b8dad5664850c0234791311ea8de6bfbb6e`）：输入 float32 `[1,3,224,224]` NCHW（ImageNet mean/std），输出 int8 `[1,1000]` logits（scale=0.1655928939、zp=-14）；模型卡 BSD-3-Clause，ImageNet Top-1 65.28% / Top-5 86.01%，`config.yaml` 为短边 resize 232 双线性 + 中心裁剪 224 + ImageNet mean/std。
- 标签：两个模型均经 `overrideRepo` 复用 `byoussef/MobileNetV4_Conv_Small_TFLite_224` 的 `imagenet_classes.txt`（10,472 B，SHA-256 `1f386e0d1cb6e28b9c2dac651c3dea6801e98ad1b41a14ce6bb1a093d72069f5`）。
- 主机参考（`ai_edge_litert` 2.x，复用 App 的中心裁剪 + BOX 重采样 224 预处理与 ImageNet mean/std）：MobileNetV2 狗图 `golden retriever 0.4706`、人像 `lab coat 0.0678`；MobileNetV3-Small 狗图 `golden retriever 0.9427`、人像 `lab coat 0.3849`。

**实现摘要**

- 新增 `core/engine/litert/TfliteInputContract.kt`（纯 Kotlin）：`resolveSpec` 校验输入 `shape[0] == 1` 且 4 维，`shape[1] == 3` 优先判 NCHW、否则 `shape[3] == 3` 判 NHWC（均不满足报「仅支持 3 通道 RGB 输入」；`[1,3,H,3]` 等歧义形状按 NCHW，与 ONNX 分类契约一致），H/W 必须 > 0；`packFloat` 按 NHWC 交错 / NCHW 平面（R、G、B 分平面）写入 float 缓冲，`packQuantized` 先按 `LiteRtQuantContract` 推断实数域并量化再按布局写入字节缓冲。`TfliteEngine` 与 `TfliteSegmentationEngine` 统一改用该契约，不再硬编码 NHWC / float32。
- `TfliteTaskProbe.inferTask`：识别 NCHW 分类（`[1,3,H,W]` + 1~3 维单输出）与 NCHW 分割（`[1,3,H,W]` + `[1,H,W,C]`、H/W 一致、C ∈ 2..64）为 `CLASSIFY` / `SEGMENT`；NCHW 四输出检测契约仍登记为 `GENERIC`（检测页仍只接 NHWC）。
- `TfliteEngine` 运行期 GPU 失败回退 CPU：GPU 推理抛异常时关闭 GPU 会话，按已加载模型路径重建 legacy Interpreter 与输入/输出缓冲后重试，Runtime 标注「GPU 运行失败回退」；加载期回退逻辑不变。`TfliteSegmentationEngine` 仅有加载期回退，未加运行期回退。
- 文案同步：`ModelProbe`、`ModelStore.tfliteSummary`、`ModelFormat.TFLITE.note`、`EngineAdapter.litert.note`、`SegmentationContract`、`ImageClassifyViewModel` 均按 NCHW / 量化 dtype 描述。
- `ModelCatalog`：内置模型 26 → 28，新增 `mobilenetv2-int8-tflite`、`mobilenetv3-small-int8-tflite`（仅 HF 镜像，标签 `overrideRepo` 复用 MobileNetV4 int8 的 `imagenet_classes.txt`）。

**真机实测（RMX5010 · Android 16 / API 36 · SM8750 · 14.75 GiB RAM · LiteRT 2.5.0 · debug APK）**

模型与图片预置在应用私有目录 `files/bench/quant/` 与 `files/bench/images/`，`TfliteNchwInstrumentedTest` 直接调用页面同款 `TfliteEngine`；CPU 为 CPU/XNNPACK 4 线程，GPU 为 `CompiledModel` + OpenCL（日志 tag `FERN_NCHW`）。

| 模型 / 路径 | 加载 | 预处理 / 推理（狗图） | 实测结果 |
| --- | --- | --- | --- |
| MobileNetV2 int8 · CPU | 16 ms | 138 ms / 3 ms（人像 39 ms / 3 ms） | `LiteRT 2.5.0 · CPU/XNNPACK · 4 线程 · 输入 1×3×224×224（NCHW · int8（量化））· 输出 1×1000`；狗图 Top-1 `golden retriever 0.5634`（Labrador retriever 0.0460、Great Pyrenees 0.0171）；人像 Top-1 `lab coat 0.0504`（sweatshirt 0.0504、pajama 0.0362） |
| MobileNetV2 int8 · GPU | 479 ms | 48 ms / 7 ms | `LiteRT 2.5.0 · GPU（OpenCL 全加速）`；狗图 `golden retriever 0.5637`（Labrador retriever 0.0491、Great Pyrenees 0.0160），与 CPU 一致；模型卡标注 GPU Not supported，但 SM8750 OpenCL 实测可加载并运行且结果一致 |
| MobileNetV3-Small int8 · CPU | 6 ms | 36 ms / 1 ms（人像 20 ms / 1 ms） | `输入 1×3×224×224（NCHW · float32）· 输出 1×1000`；狗图 Top-1 `golden retriever 0.9590`（Labrador retriever 0.0067、cocker spaniel 0.0067）；人像 Top-1 `lab coat 0.2355`（sweatshirt 0.1214、pajama 0.0872） |
| MobileNetV3-Small int8 · GPU | 770 ms | 28 ms / 2 ms | `LiteRT 2.5.0 · GPU（OpenCL 全加速）`；狗图 `golden retriever 0.9704`（Labrador retriever 0.0080、cocker spaniel 0.0041） |

- 回归：既有 4 类 12 项 instrumented 全部通过（`TfliteQuantInstrumentedTest` 2 项、`GpuPageVerificationInstrumentedTest` 3 项、`ModelStoreTfliteInstrumentedTest` 2 项、`AdaptabilityFallbackInstrumentedTest` 5 项）。本轮同一进程连续串跑 4 类时在 `GpuPageVerificationInstrumentedTest.verifyLitertClassifyCpuVsGpu` 偶发卡在 GPU 编译（Adreno 驱动线程睡眠、进程 0% CPU 超 3 分钟），`am force-stop` 后按测试类各自独立 instrument 进程重跑全部通过（4.607 s / 0.141 s / 0.519 s / 1.93 s），属连续多 GPU 会话后驱动偶发挂起而非代码回归；数值与上一轮一致（MobileNetV4 int8 狗图 CPU 0.9798 / GPU 0.9757、人像 pajama 0.5337；DeepLabV3 狗图 背景 67.1% / 狗 32.9%、人像 48.3% / 51.7%）。
- 自动化：JVM `19 suites / 143 tests / 0 failures`（新增 `TfliteInputContractTest` 9 项；`TfliteTaskProbeTest` 9 项增加 NCHW 分类/分割/检测用例、`ModelCatalogTest` 7 项断言 28 个模型与两个新条目的 SHA/size/overrideRepo/license）；真机新增 `TfliteNchwInstrumentedTest` 2 项（`OK (2 tests)`）。
- clean 构建：`.\gradlew.bat clean testDebugUnitTest lintDebug assembleDebug --console=plain` 通过（1m49s），JVM `19 suites / 143 tests / 0 failures`、`:app:lintDebug` 通过，Debug APK **163,875,441 B（约 156.28 MiB）**，SHA-256 `97B8084E23EF69722D2D871F77BEC15E29D923B33C1A88D96A6068B9A09C8074`；版本保持 `0.1.0` / `versionCode 1`，未建 tag/Release。
- UI 端到端验收（2026-12-21 · RMX5010 真实操作）：
  - 模型库：内置可下载模型标题为「内置可下载模型（28）」；「MobileNetV2 · int8 · LiteRT」与「MobileNetV3-Small · int8 · LiteRT」卡片分别显示 3.8 MB / 2.8 MB、许可证（未声明 / BSD-3-Clause）与仓库（`litert-community/MobileNet-v2` / `Arm/mobilenet-v3-small-int8-litert`，均仅 HF 镜像），点击「下载到本机 · HF 镜像」后校验通过并显示「已安装到本机 / 分类」。
  - MobileNetV2：由模型库点「分类」进入，显示 `已加载`、`LiteRT 2.5.0 · CPU/XNNPACK · 4 线程 · 输入 1×3×224×224（NCHW · int8（量化））· 输出 1×1000 · 加载 25 ms`、`类别标签：imagenet_classes.txt（1000 类）`；选入 `fern_dog.jpg`（533×800）→「开始分类」→ Top-1 `golden retriever`、`Top-1 置信度 56.3%`（Top-5：56.3% / 4.6% / 1.7% / 1.4% / 0.7%）、`推理 2 ms（预处理 89 ms）· 输入 224×224 int8（量化） NCHW · softmax over 1000 类 · 标签 imagenet_classes.txt`；开「GPU 加速（OpenCL）」后 runtime 变为 `LiteRT 2.5.0 · GPU（OpenCL 全加速） · 输入 1×3×224×224（NCHW · int8（量化））· 输出 1×1000 · 加载 432 ms`，再分类得 `golden retriever 56.4%`（Labrador retriever 4.9%）、`推理 2 ms（预处理 49 ms）`。
  - MobileNetV3-Small：由模型库点「分类」进入（沿用已开启的 GPU 开关），显示 `LiteRT 2.5.0 · GPU（OpenCL 全加速） · 输入 1×3×224×224（NCHW · float32）· 输出 1×1000 · 加载 610 ms`；同一张狗图 → Top-1 `golden retriever 97.0%`、`推理 2 ms（预处理 37 ms）· 输入 224×224 float32 NCHW`；关闭 GPU 后重载为 `CPU/XNNPACK · 4 线程 · 加载 10 ms`，再分类得 `golden retriever 95.9%`（`推理 1 ms（预处理 34 ms）`）。

### 分割结果导出：掩码叠加图与透明背景抠图 PNG（2026-12-21 · RMX5010 · 不发布新版本）

图像分割页结果卡新增两个导出按钮，复用与超分 / 检测页共用的 `GallerySaver` 写入系统相册 `Pictures/Fern/`；不新增依赖、不新增原生库、不改变版本号与内置模型目录。

**实现摘要**

- `SegmentationPostprocess` 新增纯函数：`compositePixels(sourcePixels, mask, maskWidth, maskHeight, outWidth, outHeight, alpha = OVERLAY_ALPHA)` 把掩码最近邻放大到输出尺寸，背景类或 `alpha ≤ 0` 的像素保留源图 RGB 并把 alpha 置为 0xFF，非背景类经私有 `blendOpaque` 按 `(src×(255−a) + color×a + 127) / 255` 逐通道混合调色板色、输出 alpha 固定 0xFF；`cutoutPixels(...)` 背景类输出 `0x00000000`，非背景类保留源图 RGB 并把 alpha 置为 0xFF。两者要求 `sourcePixels` 与输出同尺寸（`valid = min(size, sourcePixels.size)` 防越界），非法输出尺寸返回空数组。
- `SegmentationViewModel` 新增 `exporting: String?`（`EXPORT_OVERLAY = "overlay"` / `EXPORT_CUTOUT = "cutout"`）与 `savedMessage: String?`；`saveOverlay()` / `saveCutout()` 校验结果与前景占比后调用 `exportImage(...)`：在 `Dispatchers.IO` 中 `source.getPixels` → 构建像素 → `Bitmap.createBitmap(pixels, w, h, ARGB_8888)` → `GallerySaver.savePng(app, outBitmap, "fern_segment_overlay" / "fern_segment_cutout")`，`finally` 只回收临时输出 Bitmap，不回收、不改动输入图与 `overlayBitmap` / `result`；成功显示 `已保存掩码叠加图 / 透明背景抠图到相册：<路径>（W×H）`，失败显示 `保存掩码叠加图 / 透明背景抠图失败：…`。选新图、重新分割、切换模型或 GPU、`onScreenVisible` 重进等所有会重置结果的状态更新都会清空 `savedMessage`。
- `SegmentationScreen` 结果卡在「背景（第 1 类）不在预览图上叠加颜色…」说明后新增两个全宽 `OutlinedButton`：「保存掩码叠加图」（保存中「正在保存掩码叠加图…」）与「保存透明背景抠图 PNG」（保存中「正在保存透明背景抠图…」），`enabled = !state.running && state.exporting == null`，抠图另要求 `foregroundFraction > 0f`；下方显示导出说明文字、前景占比为 0 时的不可用提示，以及主色的 `savedMessage`。
- 文案与限制：无结果报「还没有分割结果，请先开始分割再保存掩码叠加图 / 透明背景抠图」；前景占比 ≤ 0 报「当前分割结果没有非背景区域，无法保存透明背景抠图（可换一张主体更清晰的图片再试）」。

**自动化与 clean 构建**

- JVM：`19 suites / 145 tests / 0 failures`（`SegmentationPostprocessTest` 7 → 9 项，新增 `composite_bakes_alpha_blend_over_source_into_opaque_pixels` 与 `cutout_makes_background_transparent_and_keeps_foreground_source_pixels`；`TfliteInputContractTest` 9 项、`TfliteTaskProbeTest` 9 项、`ModelCatalogTest` 7 项不变）。
- clean 构建：`.\gradlew.bat clean testDebugUnitTest lintDebug assembleDebug --console=plain` 通过（2m 5s，58 actionable tasks / 33 executed / 25 from cache；首次执行因残留 Gradle 守护进程占用 lint-cache 导致 `:app:clean` 失败，`gradlew --stop` 后重跑通过），`:app:lintDebug` 通过，Debug APK **163,895,077 B（约 156.30 MiB）**，SHA-256 `B5B87B9A7A073E03DB76EBAAE90F0CE2610CC462A05FCAA2E226CA842E9A5BF3`；版本保持 `0.1.0` / `versionCode 1`，未建 tag/Release。

**真机 UI 验收（RMX5010 · Android 16 / API 36 · 2026-12-21 · DeepLabV3 int8 · CPU/XNNPACK）**

- 进入图像分割页（默认选中已安装的 DeepLabV3 int8，模型卡显示 `LiteRT 2.5.0 · CPU/XNNPACK · 输入 1×257×257×3（int8（量化） NHWC）· 输出 1×257×257×21 · 21 类 · 加载 16 ms`）→ Photo Picker 选入 `fern_dog.jpg`（533×800）→「开始分割」→ 结果卡显示 `背景 67.1% / 狗 32.9%` 21 类图例与 `推理 5 ms（预处理 80 ms）· 输入 257×257 int8（量化） NHWC · 掩码 257×257×21 · LiteRT 2.5.0 · CPU/XNNPACK`。
- 「保存掩码叠加图」：结果卡出现 `已保存掩码叠加图到相册：Pictures/Fern/fern_segment_overlay_1797861855487.png（533×800）`，MediaStore 登记 `Pictures/Fern/`、533×800、621,006 B；保存后页面仍显示「分割掩码叠加层」、主类/图例与导出按钮（掩码状态保留）。
- 「保存透明背景抠图 PNG」：结果卡出现 `已保存透明背景抠图到相册：Pictures/Fern/fern_segment_cutout_1797861865019.png（533×800）`，MediaStore 登记 `Pictures/Fern/`、533×800、365,932 B。
- 拉回文件用 Python / PIL 逐像素校验：叠加图 533×800 RGBA，alpha 全为 255，67.07% 背景像素与原图逐像素一致（最大差 0），32.93% 狗身像素为调色板蓝半透明混合色（例：原图 `(171,157,148)` → `(124,156,190)`）；抠图 533×800 RGBA，alpha 分布 `{0: 285,998 像素（67.07%）, 255: 140,402 像素（32.93%）}`，前景 RGB 与原图逐像素一致（最大差 0），背景 RGB 全 0，前景掩码与叠加图变化区域 IoU = 1.0000；两图尺寸与预览图 533×800 一致，无额外缩放。

### ONNX 执行后端收敛：CPU / QNN NPU（2026-12-21 · RMX5010 · 不发布新版本）

先回答「能否用官方构件给 ONNX 补齐 XNNPACK / NNAPI / GPU EP」（P2-D 可行性调研），结论是**官方现成 AAR 不可行、自编合并包不划算**，因此不新增原生库，改为收敛选项与文档：

| 项 | 标准 `onnxruntime-android:1.29.0` | `onnxruntime-android-qnn:1.29.0`（当前使用） |
| --- | --- | --- |
| `classes.jar` | 141,135 B | 141,135 B（SHA 相同） |
| `jni/arm64-v8a/libonnxruntime.so` | 32,120,992 B（压缩 12,122,455 B） | 23,990,744 B（压缩 9,049,268 B） |
| `libonnxruntime4j_jni.so` | 111,648 B | 111,504 B |
| EP 符号 | XNNPACK / NNAPI 有（`XnnpackExecutionProvider` 类符号 3、`NnapiExecutionProvider` 类符号 7、`ANeuralNetworks` 90、`xnn_` 25、依赖 `libandroid.so`），无 QNN | QNN 有（`QNNExecutionProvider` 类符号 9、`libQnnHtp.so`），XNNPACK / NNAPI 为 0 |

- **不能共存**：两包都提供同路径同 SONAME 的 `libonnxruntime.so` 与 `libonnxruntime4j_jni.so`，打进同一 APK 会冲突，进程内也只能加载一份；官方既无 QNN + XNNPACK 组合 AAR，也无独立 XNNPACK / NNAPI 插件库（Plugin EP 需要独立 `CreateEpFactories` 库）。
- **自编不采用**：`onnxruntime` 1.29.0 `build.py` 支持同时传 `--use_qnn static_lib`、`--use_xnnpack`、`--use_nnapi`，理论上可自编合并包，但需要 QNN SDK + NDK + ORT 源码与长期维护（本机没有 QNN SDK），且 NNAPI 自 Android 15 起已废弃（真机 API 36）。
- **GPU**：唯一现成的 GPU 路线是 QNN GPU backend（`qnn-runtime:2.43.0` 内 `libQnnGpu.so` 6,406,456 B / 压缩 2,008,776 B），当前在 `app/build.gradle.kts` 被排除，未改动。

**实现摘要**

- `OnnxExecutionBackend` 仅保留 `CPU("CPU")` 与 `QNN("QNN NPU")`，新增 `internal fun parseStoredOnnxBackend(raw: String?): OnnxExecutionBackend`（匹配不到回退 CPU）；`planOnnxAttempts` 仅保留 CPU 与 QNN 分支（QNN 非 Qualcomm 显示 `CPU（非 Qualcomm 设备，QNN 不可用回退）`，成功 `QNN HTP+CPU`，失败 `CPU（QNN 回退）`）；默认 `backend = CPU`；`buildOptions` 仅 `CPU -> Unit`、`QNN -> addQnn(QNN_OPTIONS)`，删除 `addXnnpack` / `addNnapi` 调用。
- `ImageClassifyViewModel` 默认 `onnxBackend = CPU`；`init` 读取 `fern_litert_prefs/onnx_backend` 经 `parseStoredOnnxBackend` 解析，旧值 `AUTO` / `XNNPACK` / `NNAPI` 迁移为 `CPU` 并写回偏好。
- `ImageClassifyScreen`「执行后端」仅剩两枚胶囊「CPU / QNN NPU」，说明文案改为「当前 QNN 版 ONNX Runtime 仅内置 CPU 与 QNN EP，未内置 XNNPACK / NNAPI（已移除这两项）…」。
- 同步更新 `docs/accelerator-benchmark.md` §7（可行性结论、收敛前回归数据与收敛后真机回归数据）。

**自动化与 clean 构建**

- JVM：`19 suites / 147 tests / 0 failures`（`DeviceCapabilityTest` 9 → 11 项：移除 `onnxAutoAndOtherBackendsDoNotDependOnQnnSupport`，新增 `onnxCpuPlanIsAlwaysPlainCpu`、`onnxBackendEnumExposesOnlyCpuAndQnn`、`onnxStoredBackendMigratesLegacyValuesToCpu`）；`compileDebugAndroidTestKotlin` 通过。
- clean 构建：`.\gradlew.bat clean testDebugUnitTest lintDebug assembleDebug --console=plain` 通过（3m 1s，58 actionable tasks / 33 executed / 25 from cache；clean 前执行 `gradlew.bat --stop`），`:app:lintDebug` 0 errors / 41 warnings，Debug APK **163,895,001 B（约 156.30 MiB）**，SHA-256 `B5852B9F02805CBD70BB8B6E0AFF82A24D70409D96D034B5983ADFA8655DD4ED`；版本保持 `0.1.0` / `versionCode 1`，未建 tag/Release。

**真机 UI 验收（RMX5010 · Android 16 / API 36 · 2026-12-21 · 临时导入 `mobilenetv2-12-qdq-static.onnx`）**

- 「执行后端」仅两枚胶囊 `CPU`（选中）与 `QNN NPU`，新说明文案正常；默认显示 `ONNX Runtime 1.29.0 · CPU · 4 线程 · 输入 1×3×224×224（NCHW · float32）· 输出 1×1000 · 加载 62 ms`。
- 点 `QNN NPU` 后重载为 `ONNX Runtime 1.29.0 · QNN HTP+CPU · 4 线程 · … · 加载 422 ms`，偏好写入 `onnx_backend=QNN`。
- 旧值迁移：`am force-stop` 后把偏好改成 `XNNPACK` 重启，页面显示 `CPU`、引擎 `ONNX Runtime 1.29.0 · CPU · … · 加载 51 ms`，偏好自动改写为 `CPU`。
- CPU 推理：Photo Picker 选 `fern_dog.jpg`（533×800）→ Top-1 `golden retriever`（80.5%），Top-5 含 `Labrador retriever` 等，footer `推理 8 ms（预处理 12 ms）· 224×224 float32 NCHW · softmax over 1000 类 · 标签 imagenet_classes.txt`。
- 验收后已清理：UI 删除导入模型（已安装恢复 19 个），删除 `/sdcard/Download/Fern`、`/data/local/tmp/fern_litert_prefs.xml` 与 `files/models/imports/imagenet_classes.txt`；设备偏好保留 `onnx_backend=CPU`。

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
- 结论：**SD1.5 Q4_0 可以在 RMX5010 上纯 CPU 端侧完成 512×512 文生图**，1.85 GiB 峰值内存在 16GB 机型可控；但 8 步约 2 分 53 秒、20 步约 6 分钟，速度与画质都不适合直接替代云端 T2I。本轮仅做可行性验证，未接入 Fern UI/引擎，也未内置或分发模型。后续先改用「外接 Local Dream NPU 服务」方案，**2026-12-21 起已被「内置 CPU 文生图（P3）」方案取代**（移除全部外接依赖，重新以 stable-diffusion.cpp + LCM 4 步蒸馏模型内置实现，见「内置 CPU 文生图（P3）」一节）。


### 外接 Local Dream NPU 文生图（2026-12-19 · RMX5010 · 不发布新版本 · **已于 2026-12-21 被内置 CPU 方案取代并整体移除**）

> 历史记录：为在不引入 CC BY-NC 4.0 许可污染的前提下获得交互式 NPU 文生图，曾采用「外接 Local Dream 本机 HTTP 服务」方案。因用户要求 Fern 安装到任意设备即可独立使用、无需安装其他 App，2026-12-21（P3）已删除全部相关代码、测试、清单 `<queries>`、`network_security_config.xml`、页面入口与文档指引，改为内置 stable-diffusion.cpp CPU 引擎。以下内容仅作历史留档。用户在手机上另行安装 Local Dream（实测 3.0.0-alpha.9 / versionCode 75，包名 `io.github.xororz.localdream`，CC BY-NC 4.0 非商用许可），导入并进入 NPU 模型（实测 `anythingv5npu` / AnythingV5 QNN 2.28 8gen2，512×512，应用私有存储约 1.57 GB）后，其原生后端 `libstable_diffusion_core.so` 在本机 `127.0.0.1:8081` 监听；Fern 只通过 `GET /health`（2xx 即健康）与 `POST /generate`（SSE 进度事件 + base64 原始 RGB，非 PNG）调用。`res/xml/network_security_config.xml` 仅对 `127.0.0.1` / `localhost` 放行明文 HTTP；`AndroidManifest` 增加 `<queries><package android:name="io.github.xororz.localdream" /></queries>` 满足 Android 11+ 包可见性（缺失时 `isInstalled` 会误判未安装，导致「打开 Local Dream / 后台权限设置」点击无反应）。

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


### 内置 CPU 文生图（P3 · 2026-12-21 · 取代外接 Local Dream）

用户要求 Fern 成为一个独立的安装包：安装到任意 arm64 设备即可使用，不需要额外安装 Local Dream 或其他 App（模型仍在应用内模型库下载）。因此彻底移除「外接 Local Dream 本机 HTTP 服务」方案，改为 APK 内置开源 CPU 文生图引擎。

**引擎选型与验证**

- 候选：MNN-Diffusion 弃用（`libMNN.so` 无 Diffusion 导出符号、无公开预转换 SD 模型、需重编 MNN）；选用 **stable-diffusion.cpp 0.4.7**（MIT，源码取自 PyPI `stable-diffusion-cpp-python` 0.4.7 sdist 自带 vendor 快照，含内置 ggml；完整源码与本地 CLI 构建位于 agent 工作区 `p3/`，不入库）。
- 交叉编译：NDK r27 + CMake 3.22.1 + Ninja，`ANDROID_ABI=arm64-v8a`、`ANDROID_PLATFORM=android-28`、`ANDROID_STL=c++_shared`、Release，关闭 OpenSSL / WebP / WebM / OpenMP / 预编译头，`GGML_NATIVE=OFF`，**不指定 `-march`**（armv8-a 基线，任意 arm64 设备可运行；仅 CPU 后端，不启用 OpenCL / Vulkan / QNN）。构出 CLI 优化版（`-march=armv8.2-a+dotprod+i8mm+fp16`）与基线版用于真机测速。
- 默认模型改为 **DreamShaper 8 LCM**（`haven-ai-companion/dreamshaper8-lcm-gguf`：`DreamShaper8_LCM_q4_0.gguf`，1,625,373,856 B，SHA-256 `a59b01541f145b1f799390922d99eb1182274e05f9e3037b7f627c5577b78866`，CreativeML OpenRAIL-M）：SD1.5 LCM 蒸馏模型，4 步 / CFG 1.5 即可出图，相比 8 步 SD1.5（RMX5010 实测采样 152.27 s + VAE 31.20 s，墙钟 184.8 s）显著减少采样步数与文本编码次数；hf-mirror 单连接约 150–250 KB/s，完整模型由 16 路 Range 分片并行下载并校验后与 HF LFS SHA-256 一致（ModelScope 无同名仓库）。
- 真机测速（RMX5010 · SM8750 8 核 · 优化版 CLI · SD1.5 Q4_0 · 512×512 · seed 42）：8 步 euler_a cfg7 墙钟 184.8 s（采样 152.27 s + VAE 31.20 s）；4 步 + TAESD 解码墙钟 79.0 s（采样 74.48 s / TAESD 2.99 s），但 TAESD 画面明显模糊；线程对比（2 步 + TAESD）：4 线程 56.5 s、8 线程 29.2 s（≈12.8 s/步）、2 线程 105.7 s → **8 线程最优**。TAESD 暂不接入（全 VAE 质量优先）。
- 基线 armv8-a 静态库（实际入库的构建）在 RMX5010 上的 LCM 4 步 / CFG 1.5 全 VAE 实测：**512×512 / 4 步 / seed 42 单张耗时 105.79 s（8 线程 CPU，`nativeGenerate` 105.789 s；约 12 s 时 0/4、42 s 时 2/4、82 s 时 4/4，之后为 VAE 解码）**，模型加载 0.50 s；生成的红苹果木桌图构图、主体、光影清晰完整（明显优于此前 8 步 SD1.5 的画质，时间约为其 184.8 s 的 57%）。真机首测还发现并修复了线程数问题：ggml `sd_get_num_physical_cores()` 在 SM8750（8 核）上只返回 4，导致应用最初只用 4 线程；`SdEngine.recommendedThreads()` 改为优先 `Runtime.getRuntime().availableProcessors()`（上限 8）后确认 `threads=8`，上述成绩基于 8 线程。

**APK 内实现**

- `third_party/stable-diffusion/`：`include/stable-diffusion.h`、MIT 许可原文与 `lib/arm64-v8a/` 下 6 个静态库（`libstable_diffusion_01/02/03.a` 三个分卷 + `libggml.a` / `libggml-base.a` / `libggml-cpu.a`）；`app/src/main/cpp/CMakeLists.txt` 的 `fern_sd_jni` 目标静态链接产出 `libfern_sd_jni.so`（strip 22.11 MiB，APK 内压缩 9.32 MiB，NEEDED 仅 system 库 + `libc++_shared.so`）。
- `app/src/main/cpp/sd_jni.cpp`：`JNI_OnLoad` 注册 `sd_set_log_callback`（捕获 `SD_LOG_ERROR` 到 lastError）；`nativeLoad`（`sd_ctx_params_init`：`vae_decode_only=true`、`free_params_immediately=true`、`enable_mmap=false`、`flash_attn=false`）、`nativeFree`、`nativeGenerate`（`sd_img_gen_params_init`，`batch_count=1`、`clip_skip=-1`，采样进度回调 `SdNative$ProgressSink.onProgress(IIF)V`，返回 ARGB_8888 Bitmap）、`nativeLastError` / `nativeVersion` / `nativeSystemInfo` / `nativeNumPhysicalCores`。
- Kotlin：`engine/sd/SdNative.kt`、`engine/sd/SdEngine.kt`（串行化加载/生成/释放，seed<0 随机并回传实际值，推荐线程数 = 物理核数上限 8）；`core/engine/t2i/T2iConfig.kt`（参数范围：步数 2–12 默认 4，CFG 1.0–4.0 默认 1.5 步长 0.5，种子 0–2147483647，尺寸预设 512×512 / 512×768 / 768×512 / 768×768，`euler_a` + `discrete`）。
- 移除外接：删除 `LocalDreamClient` / `LocalDreamContract` / `LocalDreamLauncher` 及对应测试，`AndroidManifest.xml` 删除 `<queries>` 与 `networkSecurityConfig`，删除 `res/xml/network_security_config.xml`；首页入口改为「AI 绘画（内置文生图）」，模型库卡片与设置页（「文生图（内置 CPU 引擎）」）同步更新，应用内不再出现「外接 Local Dream」入口或依赖。
- 构建与自动化（clean）：`.\gradlew.bat clean testDebugUnitTest assembleDebug compileDebugAndroidTestKotlin lintDebug --console=plain` 通过（3m 37s）；JVM **18 suites / 137 tests / 0 failures**（新增 `T2iConfigTest` 6 项，`ModelCatalogTest` 更新为 29 个模型并新增 DreamShaper 校验用例）；`:app:lintDebug` 0 errors / 41 warnings；Debug APK **173,620,505 B（约 165.58 MiB）**，SHA-256 `F7E092E849B8E1756E8241550E6A16CCFFE580D17CB048F3798AC68583082B6C`；版本保持 `0.1.0` / `versionCode 1`，未建 tag/Release。
- 真机验收（RMX5010，2026-12-22，clean APK）：
  - 首页：新增 Pill「文生图 1」，全宽入口「AI 绘画（内置文生图）」副标题 `DreamShaper 8 LCM 已就绪 · 512×512 · 4 步 · 内置 CPU 引擎`；已安装卡片带 `T2I` 徽标与「绘画」按钮（20 个已安装模型）。
  - AI 绘画页：模型卡显示 `已就绪`、`DreamShaper 8 LCM`、`DreamShaper8_LCM_q4_0.gguf · 1.51 GB`、`模型已就绪（8 线程 CPU · 加载 0.50 s）`、`stable-diffusion.cpp 0.4.7 · CPU（euler_a / discrete）`，页面副标题注明全部离线生成、不需要安装任何其他 App。
  - 生成：提示词 `a photo of a red apple on a wooden table`、512×512、4 步、CFG 1.5、seed 42 → 按钮变「生成中…」并禁用，进度 `正在生成… 0/4 → 4/4 步`，logcat `FernSd: nativeGenerate ok: 512x512 4 steps cfg=1.50 seed=42 (105789 ms)`；结果卡显示预览、`输出：512×512 PNG（不透明）`、`512×512 · 4 步 · CFG 1.5 · euler_a · seed 42 · 用时 105.79 s（8 线程 CPU）`；图中红苹果、木桌、光影清晰完整。
  - 保存相册：提示 `已保存到相册：Pictures/Fern/fern_t2i_1797870061939.png`，设备落盘 190,684 B，pull 校验为 512×512 PNG、采样像素 alpha=255（不透明）。
  - 生命周期：返回首页后约 3 s 内 logcat 出现 `FernSd: nativeFree done`（引擎已释放）。
  - 设置页：出现「文生图（内置 CPU 引擎）」卡（引擎 `stable-diffusion.cpp 0.4.7（MIT 许可）+ ggml · libfern_sd_jni.so · arm64-v8a 静态链接`；推理后端 `CPU（armv8-a 基线指令集 + 8 线程…）`；采样参数 `euler_a / discrete · 默认 4 步（2–12）· CFG 1.5（1.0–4.0）`；模型 `已安装 1 个：DreamShaper 8 LCM`），引擎卡含「文生图（内置）」行，全页无 Local Dream 入口；首页/模型库/设置均不再出现外接依赖。
  - 无模型状态：临时换回 19 个模型索引（不含文生图）启动，首页入口仍显示下载引导；AI 绘画页模型卡显示 `未安装`、提示「尚未安装文生图模型…不需要再安装 Local Dream 等外部 App…约 1.55 GB」并提供「去模型库下载文生图模型」按钮，点击跳转模型库页。验证后已恢复 20 个模型索引。
  - 最终 clean APK 复验与清理：设备重连后已覆盖安装最终 APK（`173,620,505 B`），AI 绘画页显示 `模型已就绪（8 线程 CPU · 加载 0.70 s）`（logcat `threads=8`），耗时提示文案（`512×512 / 4 步实测约 1 分 46 秒（RMX5010，8 线程 CPU）`）已生效；随后已清理设备临时文件（`/data/local/tmp` 下的 `ds_lcm.gguf`、`fern.apk`、`installed_before/after.json`、`sd-cli`、`sd-cli-base`、`sd15.gguf`、`taesd.safetensors`、`t2i_*.png`、`fern_ui.*`）、移除测试用 `dreamshaper8-lcm-q4_0` 模型目录并恢复 19 个原有已安装模型索引、删除测试相册图 `fern_t2i_1797870061939.png`（设备需在模型库重新下载 DreamShaper 8 LCM 后才可生成，模型下载流程与校验已由目录单测与 hf-mirror 校验覆盖）。


### APK 体积优化（2026-12-19 · 保留全部适配性）

在优先保证多设备适配性的前提下，对 Debug APK 做了安全裁剪和重新打包；没有按单一机型删除任何 QNN HTP Skel 或 GGUF HTP 运行时：

| 调整 | 体积影响 | 处理与依据 |
| --- | --- | --- |
| 排除 `libQnnGpu.so` | 6.11 MiB 未压缩 / 2.25 MiB 压缩 | Fern 的 QNN 只接 HTP（ONNX QNN EP / ExecuTorch QNN）与 CPU 回退，无 QNN GPU 路径；真机回归 ONNX QNN 仍为 `QNN HTP+CPU`、ExecuTorch QNN 仍走 NPU |
| 移除 Debug 期 `androidx.compose.ui:ui-tooling` | `classes*.dex` 37.03 → 34.50 MiB（约 2.53 MiB） | 仅 Android Studio 布局预览需要，运行时不需要；需要预览时可临时恢复该依赖 |
| 保留 `libQnnHtpPrepare.so` | 80.09 MiB 未压缩 / 37.17 MiB 压缩 | 实验剔除后 ExecuTorch QNN 仍正常，但 ONNX QNN 会回退为 `CPU（QNN 回退）`，证明在线 prepare 必需，因此保留 |
| 清理增量打包空洞 | 旧 APK 约 3.6 MiB 未引用空间 | 从干净输出重新打包后基线 168,355,496 B；最终 **163,573,224 B（约 156.0 MiB）**，相对干净基线减少 4,782,272 B（-2.84%），相对此前记录 171,935,999 B 减少 8,362,775 B（-4.86%） |

保留全部 `QNN HTP V68/V69/V73/V75/V79/V81` Skel、`ggml-htp v73/v75/v79/v81/v85`、Snapdragon OpenCL、LiteRT GPU、MNN / ncnn / sherpa / LiteRT-LM 等运行库，`minSdk 28` + 仅 `arm64-v8a` 不变。后续若要进一步大幅缩减，需要走动态特性模块 / 骁龙增强包按需下发，属于独立发布链路改造，当前未做。2026-12-19 接入外接 Local Dream T2I 后（无新增原生库，仅新增 Kotlin 代码、图标与 XML 配置）clean 构建为 163,809,945 B（约 156.2 MiB），见上节「外接 Local Dream NPU 文生图」；随后接入 MiniCPM5 内置条目与 GGUF 非思考模式开关（同样仅 Kotlin 代码改动）后 clean 构建为 163,823,241 B（约 156.2 MiB，17 suites / 114 项 JVM 单测全部通过）；再补充 Phi-4-mini GGUF 官方聊天模板支持后 clean 构建为 **163,824,281 B**（约 156.2 MiB，SHA-256 `346EE9237081D5E92B3ECED5B7308A56F888B55CCCE0EA83807EB2C95E78810F`，17 suites / 117 项 JVM 单测全部通过）；2026-12-20 加入 8 个家族 GGUF 内置条目、`ModelMemoryGuard` MemAvailable 读取修复与对应单测后 clean 构建为 **163,834,409 B**（约 156.24 MiB，SHA-256 `59BBBC082BA09E64CAC1055C7C46E507EF0C83B583C61B239CCBA7AC981E4F1E`，17 suites / 119 项 JVM 单测全部通过）；2026-12-21 修复模型/后端切换内存检查时序并加入自动退避重试后 clean 构建为 **163,837,465 B**（约 156.25 MiB，SHA-256 `157A1D03F6154C1402F2C8672292156565C1BCC1DD16EE32C3322CE938434BB7`，17 suites / 122 项 JVM 单测全部通过）；2026-12-21 补齐 LiteRT int8 量化分类/分割 I/O 与分类中心裁剪面积重采样预处理后 clean 构建为 **163,863,805 B**（约 156.27 MiB，SHA-256 `B8130777842EF646E7EEEA5112F54FB0AC5B8C3C050D704E626049BB9396D6C3`，18 suites / 133 项 JVM 单测全部通过）；2026-12-21 接入 LiteRT NCHW 输入与 MobileNetV2 / MobileNetV3-Small int8 内置条目（含分类页运行期 GPU 失败回退）后 clean 构建为 **163,875,441 B**（约 156.28 MiB，SHA-256 `97B8084E23EF69722D2D871F77BEC15E29D923B33C1A88D96A6068B9A09C8074`，19 suites / 143 项 JVM 单测全部通过）；2026-12-21 分割结果支持导出掩码叠加图与透明背景抠图 PNG 后 clean 构建为 **163,895,077 B**（约 156.30 MiB，SHA-256 `B5B87B9A7A073E03DB76EBAAE90F0CE2610CC462A05FCAA2E226CA842E9A5BF3`，19 suites / 145 项 JVM 单测全部通过）；2026-12-21 收敛 ONNX 执行后端为 CPU / QNN NPU（旧 AUTO/XNNPACK/NNAPI 迁移为 CPU）并更新文档后 clean 构建为 **163,895,001 B**（约 156.30 MiB，SHA-256 `B5852B9F02805CBD70BB8B6E0AFF82A24D70409D96D034B5983ADFA8655DD4ED`，19 suites / 147 项 JVM 单测全部通过）；2026-12-21 P3 移除外接 Local Dream 并接入内置 CPU 文生图（新增 `libfern_sd_jni.so`，静态链接 stable-diffusion.cpp 0.4.7 + ggml）后 clean 构建为 **173,620,505 B**（约 165.58 MiB，SHA-256 `F7E092E849B8E1756E8241550E6A16CCFFE580D17CB048F3798AC68583082B6C`，18 suites / 137 项 JVM 单测全部通过，`:app:lintDebug` 0 errors / 41 warnings，`compileDebugAndroidTestKotlin` 通过）。

### 真机展示图来源清单（2026-12-29 · A 类截图）

按治理规范 §8.1.2「来源清单」与 §8.1.4「托管、画面与验收」登记根 `README.md` 新增三张 A 类真机运行截图：

| 项目 | 值 |
| --- | --- |
| 设备 / 系统 | realme RMX5010（ColorOS / Android 16 · API 36 · 1264×2780 · 横屏 `user_rotation=1`） |
| 被测包 | 设备已安装 `com.reserendipity.fern`，对应本地 `app/build/outputs/apk/debug/app-debug.apk` |
| 启动命令 | `adb shell am start -n com.reserendipity.fern/.MainActivity` |
| 截图工具 | `adb exec-out screencap -p`（原始 2780×1264 PNG，未注入/修改任何界面状态） |
| 模型加载状态 | `internlm2_5-7b-chat-Q4_K_M.gguf` · GGUF · Hexagon NPU · 4 线程 · ctx 4096 · 词表 92544；对话页显示「已加载到本机，可以开始对话了」 |
| 桌面 / 服务 / 端口 | 无（本机 USB 直连真机，不涉及云会话、云 OS、hostname、端口或后端服务） |

| 展示图 | 画面内容 | 来源 |
| --- | --- | --- |
| `docs/assets/readme-fern-3-home-20261229.png` | 首页总览：7 种端侧格式 / 4 类离线任务、已安装 20 个模型、可对话 11、语音 1、分类 5、检测 1 | 冷启动后首页真实界面 |
| `docs/assets/readme-fern-4-features-20261229.png` | 首页下滑：开始对话（`internlm2_5-7b-chat-Q4_K_M.gguf 已就绪`）、语音工具（识别 0 · 合成 1）、超分 / 分类 / 检测入口 | 首页向上滑动后真实界面 |
| `docs/assets/readme-fern-5-chat-20261229.png` | 对话页：GGUF 后端、自动（当前 Hexagon NPU）、模型加载完成欢迎语 | 点击「开始对话」等待模型加载完成后真实界面 |

采集时按 §8.1.4 排除了加载中、键盘遮挡、含 `<lim_end|>` 原始 token 的半完成回复等候选画面；设置页因显示设备型号 / SoC 等本机专属硬件信息（§8.1.2）未作为展示图。三张图均为新文件名，未覆盖既有 `readme-fern-*-20261229-r1.svg`。

### 竖屏展示图换版与来源清单（2026-12-29 · MuMu 模拟器 · A 类截图）

按所有者要求改用竖屏，替换上节三张真机横屏截图（旧文件 `readme-fern-3-home-20261229.png` / `readme-fern-4-features-20261229.png` / `readme-fern-5-chat-20261229.png` 在同一提交删除，新文件带 `-r2` 后缀避免 jsDelivr gcore 同名缓存；上节真机横屏核验数据作为历史沿革保留）：

| 项目 | 值 |
| --- | --- |
| 运行环境 | MuMu 模拟器 12（C 盘默认安装路径）；`23113RKC6C` · Android 15 / API 35 · `x86_64,arm64-v8a,x86`（ARM 翻译）· 1080×1920 竖屏 |
| 屏幕方向固定 | `settings put system accelerometer_rotation 0` + `settings put system user_rotation 0`（关闭自动旋转，消除 MuMu 默认横置） |
| adb 连接 | `adb connect 127.0.0.1:7555`（本机回环，无云会话 / 云 OS / hostname / 外部服务 / 外部端口） |
| 被测包 | `app/build/outputs/apk/debug/app-debug.apk`（173,620,505 B），`adb -s 127.0.0.1:7555 install -r` 安装成功 |
| 启动命令 | `adb -s 127.0.0.1:7555 shell am start -n com.reserendipity.fern/.MainActivity` |
| 截图工具 | `adb -s 127.0.0.1:7555 exec-out screencap -p`（原始 1080×1920 PNG，未注入或改动任何界面状态） |
| 模型加载状态 | 应用内由 ModelScope 内置目录下载 `Qwen3-0.6B`（`unsloth/Qwen3-0.6B-GGUF`，378.3 MB，0.6B · Q4_K_M · GGUF），登记为「已安装 1」；对话页显示 `GGUF · CPU · 2 线程 · ctx 4096 · 词表 151936`、后端「自动（当前 CPU）」、欢迎语「模型「Qwen3-0.6B」已加载到本机，可以开始对话了」 |

| 展示图 | 画面内容 | 采集时机 |
| --- | --- | --- |
| `docs/assets/readme-fern-3-home-20261229-r2.png` | 竖屏首页：能力总览、已安装 1 / 可对话 1、7 类功能入口卡片与底部导航 | 关闭自动旋转后首页稳定画面 |
| `docs/assets/readme-fern-4-library-20261229-r2.png` | 竖屏模型库：导入本地模型、已安装 `Qwen3-0.6B`、28 个内置可下载模型 | 模型下载完成后模型库页面 |
| `docs/assets/readme-fern-5-chat-20261229-r2.png` | 竖屏对话页：GGUF 后端、Qwen3-0.6B、CPU 2 线程、加载完成欢迎语 | 进入对话页等待模型加载完成后 |

按 §8.1.4 排除了自动旋转导致的横置画面、模型下载中 / 加载中画面；设置页同前未作为展示图。既有两张 B 类源码架构图 `readme-fern-*-20261229-r1.svg` 未覆盖。
