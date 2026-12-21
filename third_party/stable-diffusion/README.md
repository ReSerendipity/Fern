# stable-diffusion.cpp（Fern 内置文生图引擎）

这里是 Fern 的 Android 内置文生图引擎所需的**头文件与预编译静态库**，用于在 APK 内离线生成图片，
不需要安装 Local Dream 等任何外部 App，也不依赖本机 HTTP 服务。

## 来源与版本

- 上游：[leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)（MIT，Copyright (c) 2023 leejet）
- 内置的 `ggml`：[ggml-org/ggml](https://github.com/ggml-org/ggml)（MIT，Copyright (c) 2023-2026 The ggml authors，见 `LICENSE-ggml`）
- 代码快照来源：PyPI `stable-diffusion-cpp-python` **0.4.7** sdist（2026-12 经清华 PyPI 镜像下载）内自带的
  `vendor/stable-diffusion.cpp/` 完整源码目录（含 `src/`、`include/`、`ggml/`）。该 sdist 未附带上游 git commit，
  版本号以 `stable-diffusion-cpp-python` 0.4.7 与 `CMakeLists.txt` 中的 `SDCPP_BUILD_VERSION` 为准；
  许可证原文见 `LICENSE`、`LICENSE-ggml`。
- 为什么不用 git clone 拉最新 master：本机对 GitHub 的 git / codeload 通道均被网络阻断（HTTP 502 / 0 字节），
  PyPI 镜像可稳定下载；0.4.7 的 C API 已具备 `sd_ctx_params_t` / `sd_img_params` / `sd_set_progress_callback` /
  `sd_set_log_callback` / 本地 GGUF 加载等集成所需的全部接口。

## 目录内容

```
third_party/stable-diffusion/
├── include/stable-diffusion.h   # 上游 C API 头文件（原样复制）
├── lib/arm64-v8a/
│   ├── libstable_diffusion_01.a # 拆分自 libstable-diffusion.a（成员 stable-diffusion.cpp.o）
│   ├── libstable_diffusion_02.a # 拆分卷 2（6 个目标文件）
│   ├── libstable_diffusion_03.a # 拆分卷 3（16 个目标文件）
│   ├── libggml.a                # ggml 通用
│   ├── libggml-base.a           # ggml 基础
│   └── libggml-cpu.a            # ggml CPU 后端
├── LICENSE                      # stable-diffusion.cpp MIT
└── LICENSE-ggml                 # ggml MIT
```

> 上游构建产出的 `libstable-diffusion.a` 约 109.9 MB，超过 GitHub 单文件 100 MiB 限制，因此用 NDK `llvm-ar`
> 按目标文件拆成 3 个分卷（成员无重复、无遗漏；`libfern_sd_jni.so` 链接时用 `-Wl,--start-group ... --end-group`
> 一并解析符号）。链接与裁剪由 `app/src/main/cpp/CMakeLists.txt` 完成，最终产出 `libfern_sd_jni.so`。

## 静态库构建参数

用 Android NDK **r27**（`27.0.12077973`）+ CMake 3.22.1 + Ninja 单独交叉编译，**Release**，`ANDROID_ABI=arm64-v8a`，
`ANDROID_PLATFORM=android-28`，`ANDROID_STL=c++_shared`，**不指定 `-march`**（armv8-a 基线指令集，任意 arm64-v8a
设备可用；优化版 `-march=armv8.2-a+dotprod+i8mm+fp16` 未入库，以换取通用性）：

```
-DCMAKE_BUILD_TYPE=Release
-DSD_BUILD_EXAMPLES=ON      # 仅用于同时产出 CLI 做真机测速；Fern 只使用静态库
-DSD_OPENSSL=OFF
-DSD_WEBP=OFF
-DSD_WEBM=OFF
-DGGML_OPENMP=OFF
-DGGML_NATIVE=OFF
-DSD_BUILD_PCH=OFF
```

只构建 CPU 后端（无 OpenCL / Vulkan / QNN）。产物 `libstable-diffusion.a`、`libggml.a`、`libggml-base.a`、
`libggml-cpu.a` 复制到本目录后原样打包；未修改 stable-diffusion.cpp / ggml 源码。

## 在 Fern 中的使用

- JNI 桥接：`app/src/main/cpp/sd_jni.cpp`，Gradle 通过 `app/src/main/cpp/CMakeLists.txt` 的 `fern_sd_jni` 目标
  静态链接上述 6 个 `.a`，产出 `libfern_sd_jni.so`（strip 后约 22.1 MB，APK 内压缩约 9.8 MB）。
- Kotlin 绑定：`app/src/main/java/com/reserendipity/fern/engine/sd/SdNative.kt` 与 `SdEngine.kt`。
- 默认模型：`haven-ai-companion/dreamshaper8-lcm-gguf` 的 `DreamShaper8_LCM_q4_0.gguf`（SD1.5 LCM，
  CreativeML OpenRAIL-M，约 1.55 GB，由 Fern 模型库从 hf-mirror 下载并校验 SHA-256，不随 APK 分发）；
  LCM 4 步 / CFG 1.5 / 512×512 / `euler_a` + `discrete`。

## 许可

- `stable-diffusion.cpp`：MIT（`LICENSE`）
- `ggml`：MIT（`LICENSE-ggml`）
- 两者均为宽松开源许可，可与 Fern（Apache-2.0）一起打包分发；不再包含 CC BY-NC 4.0 的 Local Dream 代码、模型或原生库。