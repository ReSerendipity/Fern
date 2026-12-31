# 架构 — Fern

> 治理定位：`delivery=release`、`lifecycle=active`、`distribution=github-release`、`risk=signing-key`（`governance/desired-state.json`）。

## 1. 定位

Fern 是单模块 Android 应用（`com.reserendipity.fern`，Kotlin + Jetpack Compose，`minSdk 28` / `targetSdk 36`，仅 `arm64-v8a`）：把端侧模型「下载 / 导入 → 识别 → 加载 → 离线运行」做完整，覆盖 GGUF 对话、ONNX 语音（ASR / TTS）、图像超分、图像分类、目标检测、图像分割与文生图。模型与数据全部留在设备本地，不依赖外接 App 或本机服务。

## 2. 组件与依赖方向

```text
app/src/main/java/com/reserendipity/fern/ui/        （Compose 屏幕 + ViewModel）
        │ 只读状态 / 调用 ViewModel
        ▼
app/src/main/java/com/reserendipity/fern/core/      （model / data / engine / device）
        │ Kotlin 契约（EngineAdapter 等）
        ▼
app/src/main/java/com/reserendipity/fern/engine/    （JNI 声明：llama / llama.sd / mnn / ncnn / sd）
        │ System.loadLibrary
        ▼
app/src/main/cpp/                                   （llama_jni / mnn_jni / ncnn_jni / sd_jni + CMakeLists.txt）
        │ 静态/动态链接
        ▼
third_party/（mnn 头文件、ncnn 头文件+静态库、stable-diffusion 头文件+静态库）
app/src/main/jniLibs/arm64-v8a/（MNN / llama.cpp Snapdragon 预编译 .so、libsherpa-onnx-jni.so）
```

| 组件 | 目录 | 职责 | 是否入库 |
|---|---|---|---|
| UI 层 | `app/src/main/java/com/reserendipity/fern/ui/`、`ui/theme/` | 首页 / 模型库 / 设置 3 个底部 Tab 与对话、语音、超分、分类、检测、分割、AI 绘画二级页；`FernIcon` 矢量图标入口 | 是 |
| 领域与数据 | `core/model/`、`core/data/`、`core/device/` | `ModelProbe` 格式识别、`ModelCatalog` 内置目录、`ModelStore` / `DownloadManager` / `GallerySaver`、`AudioRecorder` / `DeviceCapabilityDetector` | 是 |
| 引擎适配 | `core/engine/` | `llama` / `litertlm` / `mnn` / `ncnn` / `tflite` / `tflite`（检测）/ `litert`（GPU 会话）/ `executorch` / `onnx` / `classify` / `detect` / `segment` / `speech` / `t2i` | 是 |
| JNI 声明 | `engine/llama/`、`engine/llama/sd/`、`engine/mnn/`、`engine/ncnn/`、`engine/sd/` | `LlamaNative` / `LlamaNativeSd` / `MnnNative` / `NcnnNative` / `SdNative` 与 `SdEngine` | 是 |
| 原生层 | `app/src/main/cpp/` | `CMakeLists.txt` + `llama_jni.cpp`、`mnn_jni.cpp`、`ncnn_jni.cpp`、`sd_jni.cpp` | 是 |
| 预编译原生库 | `app/src/main/jniLibs/arm64-v8a/` | MNN 3.6.2 prebuilt、llama.cpp Snapdragon 运行时、`libsherpa-onnx-jni.so`（Git LFS） | 是（LFS） |
| 第三方源码 / 静态库 | `third_party/` | `mnn/include`、`ncnn/`、`stable-diffusion/`、`licenses/` 入库；`llama.cpp`、`sherpa-onnx` 源码按需克隆（`.gitignore` 排除） | 部分 |
| 构建辅助 | `scripts/build-sherpa-android.ps1` | 重建 `libsherpa-onnx-jni.so` | 是 |
| 测试 | `app/src/test/`、`app/src/androidTest/` | JVM 单测 + 真机 instrumented 回归（debug 变体） | 是 |

依赖方向单向：`ui → core → engine(声明) → cpp → third_party`；`third_party/` 与 `jniLibs/` 不被上层反向引用，只由 CMake 消费。

## 3. 数据流

1. **输入**：`ModelProbe.probe(file)` 识别 GGUF / LiteRT-LM / TFLite(LiteRT) / ONNX / MNN / ncnn / ExecuTorch；内置目录 `ModelCatalog` 走 `DownloadManager`（ModelScope / hf-mirror，SHA-256 校验、断点续传）；导入经系统文件选择器（SAF）复制到 `filesDir/models/imports/<import-group>/` 独立子目录；`ModelStore` 写 `filesDir/models/installed.json`。
2. **处理**：ViewModel 按格式选引擎并 `load(...)` → `ui` 层以 `StateFlow` 收集进度 / 结果；JNI 层在 `Dispatchers.IO` 阻塞执行，回调按完整 UTF-8 字符刷新。
   - 对话：`LlamaEngine`（CPU / Snapdragon OpenCL / Hexagon HTP）、`LitertLmEngine`、`MnnEngine`；
   - 语音：`SpeechEngine`（sherpa-onnx `OfflineRecognizer` / `OfflineTts`）；
   - 超分：`NcnnEngine`（Vulkan 优先，失败回退 CPU）；文生图：`SdEngine`（stable-diffusion.cpp，纯 CPU）；
   - 分类 / 检测 / 分割：`TfliteEngine` / `TfliteDetectionEngine` / `TfliteSegmentationEngine` / `ExecuTorchEngine` / `OnnxClassifyEngine`，可切 `LiteRtGpuSession`（OpenCL），失败回退 CPU/XNNPACK。
3. **输出 / 持久化**：图片经 `GallerySaver.savePng` 写 `Pictures/Fern/fern_*_<ts>.png`；TTS 写 `cacheDir/tts/*.wav` 后 `MediaPlayer` 播放；偏好写 `SharedPreferences`（`fern_chat_prefs` / `fern_litert_prefs` 等）。

## 4. 外部依赖

| 依赖 | 用途 | 缺失或不可用时的行为 |
|---|---|---|
| Android SDK 36 / NDK 27.0.12077973 / CMake 3.22.1 / JDK 21 | 构建 | 构建失败（CI 用 runner 预装 `sdkmanager` 补装） |
| `third_party/llama.cpp`（commit `0e66cad`，CI 浅克隆） | GGUF CPU JNI 构建 | CMake 构建失败 |
| `third_party/sherpa-onnx`（commit `f33ae9e`，本地按需克隆） | 仅重建 `libsherpa-onnx-jni.so` 时需要 | 不影响常规构建（`.so` 已入库） |
| Git LFS（`*.so` / `*.a`） | 拉取原生二进制 | 未拉取时 CMake 链接拿到 LFS 指针文件并失败 |
| 模型下载源（ModelScope / hf-mirror） | 内置模型下载 | 下载页报错并可重试 / 换源；已导入模型不受影响 |
| 签名材料（`keystore.properties` + `keystore/fern-release.jks`，仅本地） | release 签名 | 缺失时产出未签名 release APK（debug 构建不受影响） |
| 设备能力（Vulkan / OpenCL / QNN HTP） | GPU / NPU 加速 | 引擎回退 CPU/XNNPACK 并在 Runtime 标签标注 |

## 5. 边界与非目标

- 明确不做的事：不做云端推理、不提供跨设备同步、不打包模型权重（运行期由用户在应用内下载或导入）、不打包 `x86_64` / `armeabi-v7a` ABI。
- 明确不承载的内容：签名 keystore 与口令（`.gitignore` 排除，仅本地 / 私有备份仓）、`third_party/llama.cpp` 与 `third_party/sherpa-onnx` 源码克隆、构建产物（`build/`、`.gradle/`、`*.apk`）、本地治理上下文（`local/` 除两份台账外）。
- 与相邻仓的分工：治理规范与模板由 `ReSerendipity/.github` 承载，本仓只引用不复述；签名备份走 §3 的 `Fern-KeyBackup` 私有仓（见 `docs/release-governance.md`）。

## 6. 变更影响面

| 改什么 | 必须同步 | 由谁校验 |
|---|---|---|
| `app/build.gradle.kts` 版本位（`versionName` / `versionCode`） | `CHANGELOG.md`、tag `vX.Y.Z` | 发布前检查清单（`docs/release-governance.md` §7） |
| `.github/workflows/android.yml` 的 `uses:` | 钉 40 位 SHA（§19.4） | `check-action-pins.py` / `drift-audit` |
| `app/src/main/cpp/` 或 `third_party/` | `THIRD_PARTY_NOTICES.md`、`README.md` 构建节 | 人工复核 + CI 构建 |
| `scripts/build-sherpa-android.ps1` 参数默认值 | `README.md`「重新构建 sherpa-onnx JNI」节 | 人工复核 |
| `docs/agent-contract.md` | 与 `ReSerendipity/.github/governance/templates/agent-contract.md` 逐字节一致 | `audit-drift.py` |
| 发布流程 / 产物 | `docs/release-governance.md`、`CHANGELOG.md` | `check-release-standard.sh`（周检） |
