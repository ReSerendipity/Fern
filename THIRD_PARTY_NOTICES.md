# 第三方组件与许可声明 / Third-Party Notices

Fern 自身以 **Apache License 2.0** 发布（见根目录 `LICENSE`）。
本项目再分发或使用了下列第三方组件，它们分别适用各自的许可证。本文件汇总署名信息与许可文本；未随本文件附全文的许可证可在对应项目仓库中查阅。

## 1. 随 APK 分发的组件

| 组件 | 版本 / 来源 | 许可证 | 版权 / 署名 |
| --- | --- | --- | --- |
| llama.cpp（CPU 静态编入 `libfern_llama_cpu.so`；Snapdragon 运行时 `libfern_llama_sd.so` + `libllama.so`、`libggml.so`、`libggml-base.so`、`libggml-cpu.so`、`libggml-opencl.so`、`libadreno-opencl-kernels.so`、`libggml-hexagon.so`、`libggml-htp-v73/75/79/81/85.so` 共 12 个库来自官方 Snapdragon 工具链构建产物；JNI 封装见 `app/src/main/cpp/llama_jni.cpp`） | commit `0e66cad`（2026-12-17）· https://github.com/ggml-org/llama.cpp | MIT（`libadreno-opencl-kernels.so` 的 Adreno OpenCL kernels 许可见 `third_party/licenses/LICENSE-adreno-opencl-kernels.txt`） | Copyright (c) 2023-2026 The ggml authors；Adreno OpenCL kernels 版权见许可文件 |
| sherpa-onnx（编译为 `libsherpa-onnx-jni.so`）及 Kotlin API（`app/src/main/java/com/k2fsa/sherpa/onnx/`，30 个文件） | commit `f33ae9e`（2026-12-18）· https://github.com/k2-fsa/sherpa-onnx | Apache-2.0 | Copyright 2022-2024 Xiaomi Corporation 及贡献者 |
| ONNX Runtime（静态链接进 `libsherpa-onnx-jni.so`） | 1.28.2 · https://github.com/microsoft/onnxruntime | MIT | Copyright (c) Microsoft Corporation. All rights reserved. |
| ONNX Runtime Android QNN（`com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0`，含 `libonnxruntime.so`、`libonnxruntime4j_jni.so` 与 `ai.onnxruntime.*` Java API） | 1.29.0 · https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android-qnn/ （https://github.com/microsoft/onnxruntime） | MIT | Copyright (c) Microsoft Corporation. All rights reserved. |
| Qualcomm QNN Runtime（`com.qualcomm.qti:qnn-runtime:2.43.0`，显式依赖覆盖 `onnxruntime-android-qnn` 传递的 2.42.0：`libQnnHtpPrepare.so`、`libQnnHtp*.so`、`libQnnGpu.so`、`libQnnDsp*.so`、`libQnnSystem.so` 等 19 个 QNN 原生库） | 2.43.0 · https://repo1.maven.org/maven2/com/qualcomm/qti/qnn-runtime/ | Qualcomm AI Hub Model License（POM 声明）· https://www.qualcomm.com/developer/software/qualcomm-ai-hub-model-license | Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries. All rights reserved. |
| LiteRT-LM Android SDK（`litertlm-android` 0.19.1，含 `liblitertlm_jni.so` 及内置的 LiteRT-LM 原生运行时） | 0.19.1 · https://dl.google.com/dl/android/maven2/com/google/ai/edge/litertlm/litertlm-android/ | Apache-2.0 | Copyright Google LLC |
| LiteRT / TFLite Android 运行时（`com.google.ai.edge.litert:litert:2.5.0` + `com.google.ai.edge.litert:litert-gpu:2.5.0`，含 `libLiteRt.so`、`liblitert_jni.so`、`libLiteRtClGlAccelerator.so`；依赖 `litert-api:2.5.0`，含 `org.tensorflow.lite.Interpreter` 等 Java API 与 `CompiledModel` API） | 2.5.0 · https://dl.google.com/dl/android/maven2/com/google/ai/edge/litert/litert/ | Apache-2.0 | Copyright Google LLC |
| ExecuTorch Android QNN 运行时（`org.pytorch:executorch-android-qnn:1.5.1`，含 `libexecutorch.so`（内置 XNNPACK 与 QNN 后端）、`libqnn_executorch_backend.so` 与 `org.pytorch.executorch.Module` / `Tensor` / `EValue` 等 API） | 1.5.1 · https://repo1.maven.org/maven2/org/pytorch/executorch-android-qnn/ （https://github.com/pytorch/executorch） | BSD-3-Clause（Maven POM 声明） | Copyright (c) Meta Platforms, Inc. and affiliates. |
| fbjni（`com.facebook.fbjni:fbjni:0.7.0`，含 `libfbjni.so`，随 `executorch-android-qnn` 传递依赖打包） | 0.7.0 · https://repo1.maven.org/maven2/com/facebook/fbjni/fbjni/ （https://github.com/facebookincubator/fbjni） | Apache-2.0 | Copyright (c) Facebook, Inc. and its affiliates. |
| Facebook Soloader / NativeLoader（`com.facebook.soloader:nativeloader:0.10.5`，随 `executorch-android-qnn` 传递依赖打包） | 0.10.5 · https://repo1.maven.org/maven2/com/facebook/soloader/nativeloader/ （https://github.com/facebookincubator/SoLoader） | Apache-2.0 | Copyright (c) Facebook, Inc. and its affiliates. |
| MNN 3.6.2 官方 Android prebuilt：`libllm.so`、`libMNN.so`、`libMNN_Express.so`、`libMNN_CL.so`、`libMNN_Vulkan.so`、`libMNNAudio.so`、`libMNNOpenCV.so`（`app/src/main/jniLibs/arm64-v8a/`）；公共头文件（`third_party/mnn/include/`）；JNI 封装 `app/src/main/cpp/mnn_jni.cpp` | tag `3.6.2`（2026-10-29）· https://github.com/alibaba/MNN/releases/tag/3.6.2 | Apache-2.0 | Copyright 2018-2026 Alibaba Group Holding Limited 及 MNN 贡献者 |
| ncnn 20261020 官方 Android Vulkan prebuilt（静态链接进 `libfern_ncnn_jni.so`，含 `libncnn.a` 及头文件 `third_party/ncnn/`；JNI 封装 `app/src/main/cpp/ncnn_jni.cpp`） | release `20261020` · https://github.com/Tencent/ncnn/releases/tag/20261020 | BSD-3-Clause | Copyright (C) 2017 Tencent. All rights reserved. |
| glslang（静态链接进 `libfern_ncnn_jni.so`：`libglslang.a`、`libglslang-default-resource-limits.a` 及 `libSPIRV.a` / `libOSDependent.a` / `libMachineIndependent.a` / `libGenericCodeGen.a`） | 随 ncnn `20261020` Android Vulkan prebuilt 分发 · https://github.com/KhronosGroup/glslang | BSD-3-Clause | Copyright (C) 2015-2020 The Khronos Group Inc.；Copyright (C) 2015-2020 Valve Corporation；Copyright (C) 2015-2020 LunarG, Inc.；Copyright (C) 2015-2020 Google, Inc. 等贡献者 |
| stable-diffusion.cpp 与内置 ggml（静态链接进 `libfern_sd_jni.so`：`libstable_diffusion_01/02/03.a`、`libggml.a`、`libggml-base.a`、`libggml-cpu.a`，头文件与静态库在 `third_party/stable-diffusion/`；JNI 封装 `app/src/main/cpp/sd_jni.cpp`） | 0.4.7（源码取自 PyPI `stable-diffusion-cpp-python` 0.4.7 sdist 内置的 vendor 快照）· https://github.com/leejet/stable-diffusion.cpp | MIT（stable-diffusion.cpp，`third_party/stable-diffusion/LICENSE`）；ggml MIT（`third_party/stable-diffusion/LICENSE-ggml`） | Copyright (c) 2023 leejet；ggml：Copyright (c) 2023-2026 The ggml authors |

> 以上第三方源码均以未修改的原样编译；Fern 仅新增 `llama_jni.cpp`、`mnn_jni.cpp`、`ncnn_jni.cpp`、`sd_jni.cpp` 等自有文件（`ncnn_jni.cpp` 内另含一个按 BSD/LLVM 风格编写的 FNV-1a 64-bit `__hash_memory` 兼容符号，用于衔接 NDK 27 libc++）。MNN 的 `.so` 为官方 release 产物原样打包，未修改；`libc++_shared.so` 使用 Android NDK 版本。GGUF Snapdragon 运行时（`libllama.so`、`libggml*.so`、`libadreno-opencl-kernels.so` 等 12 个库）由官方 `llama.cpp`（commit `0e66cad`）在 Snapdragon 工具链镜像中编译产出，原样打包、未修改其源码，随后由 AGP 自动 strip；`libfern_llama_cpu.so` 仍为 Fern 用 NDK 静态编入 llama.cpp 的 CPU 基线。LiteRT（TFLite）解释器为 Google Maven 官方 `litert:2.5.0` / `litert-gpu:2.5.0` AAR 原样打包（`libLiteRt.so`、`liblitert_jni.so`、`libLiteRtClGlAccelerator.so`），Fern 通过公开的 `org.tensorflow.lite.Interpreter` 与 `CompiledModel` API 调用，未修改其源码。ExecuTorch 运行时（`libexecutorch.so`、`libqnn_executorch_backend.so`）与 fbjni（`libfbjni.so`）为 Maven Central 官方 `executorch-android-qnn:1.5.1` AAR 及其传递依赖原样打包，Fern 通过公开的 `org.pytorch.executorch.Module` API 调用，未修改其源码。ONNX Runtime Android QNN（`libonnxruntime.so` / `libonnxruntime4j_jni.so` 与 QNN 厂商库）为 Maven Central 官方 `onnxruntime-android-qnn:1.29.0` AAR 原样打包（按 ABI 仅取 arm64-v8a，同时打包原生库与 `classes.jar` 中的 `ai.onnxruntime.*` API），Fern 通过公开的 `ai.onnxruntime.OrtEnvironment` / `OrtSession` / `OnnxTensor` API 调用，未修改其源码；QNN 厂商库显式使用 `com.qualcomm.qti:qnn-runtime:2.43.0`，使用需遵守 Qualcomm 的许可条款。fbjni AAR 虽自带一个 `libc++_shared.so`，但最终 APK 打包的是 Android NDK 27 自带的 `libc++_shared.so`（与 MNN / ncnn / llama.cpp 共用同一份），未打入 fbjni 自带版本。

### 静态链接进 `libfern_ncnn_jni.so` 的说明

- `libfern_ncnn_jni.so` 由 ncnn 20261020 prebuilt 的静态库（`libncnn.a`、glslang 系列 `.a`）与 Fern 的 `ncnn_jni.cpp` 组成；编译时通过 `-fopenmp -static-openmp` 静态链入 Android NDK 自带的 OpenMP 运行时（LLVM OpenMP，Apache-2.0 with LLVM Exception），并动态链接系统 `libandroid.so`、`liblog.so`、`libjnigraphics.so`、`libdl.so` 与 NDK `libc++_shared.so`。
- glslang 随 ncnn 官方 prebuilt 一起提供，用作 Vulkan 着色器的内嵌编译；ncnn 与 glslang 均采用 BSD-3-Clause（见第 5 节）。ncnn 上游 `LICENSE` 文件未随 release zip 一并打包，上述署名依据其仓库 `LICENSE.txt`。

### 静态链接进 `libfern_sd_jni.so` 的说明

- `libfern_sd_jni.so` 由 stable-diffusion.cpp 0.4.7（含其内置的 ggml）与 Fern 的 `sd_jni.cpp` 组成。第三方静态库用 Android NDK r27 在 `ANDROID_ABI=arm64-v8a`、`ANDROID_PLATFORM=android-28`、`ANDROID_STL=c++_shared` 下以 Release 编译，**不指定 `-march`**（armv8-a 基线指令集，任意 arm64-v8a 设备可用），仅启用 CPU 后端（关闭 OpenSSL / WebP / WebM / OpenMP / 预编译头）；`third_party/stable-diffusion/README.md` 记录了完整构建参数。
- `libstable-diffusion.a` 因超过 GitHub 单文件 100 MiB 限制，按目标文件原样拆成 3 个分卷（成员无增删改）；链接时动态依赖系统 `libandroid.so`、`liblog.so`、`libm.so`、`libdl.so`、`libc.so` 与 NDK `libc++_shared.so`。
- stable-diffusion.cpp 与 ggml 均采用 MIT 许可（见第 5 节）；Fern 不再包含 CC BY-NC 4.0 的 Local Dream 代码、模型或原生库。

### 静态链接进 `libsherpa-onnx-jni.so` 的依赖

| 组件 | 许可证 | 版权 / 署名 |
| --- | --- | --- |
| kaldi_decoder、kaldi_hmm_gmm、kaldi_native_fbank、kaldi_native_io（k2-fsa） | Apache-2.0 | Copyright 2009-2011 Microsoft Corporation 等 Kaldi 作者及 k2-fsa 贡献者 |
| kaldifst | Apache-2.0 | Copyright 2021-2024 k2-fsa 贡献者 |
| OpenFst | Apache-2.0 | Copyright 2005-2020 Google LLC 等 OpenFst 作者 |
| simple-sentencepiece | Apache-2.0 | Copyright 2018-2024 k2-fsa 贡献者 |
| Eigen | MPL-2.0（文件级；个别文件另为 BSD） | https://eigen.tuxfamily.org |
| kissfft | BSD-3-Clause | Copyright (c) 2003-2010 Mark Borgerding |
| utf8proc | MIT | Copyright (c) 2014-2021 by Steven G. Johnson, Jiahao Chen, Tony Kelman, Jonas Fonseca, and other contributors |
| nlohmann/json | MIT | Copyright (c) 2013-2025 Niels Lohmann |

> 构建未启用 espeak-ng（GPL-3.0）。后续若启用多语言 TTS 的 espeak-ng 支持，需重新评估整个 `libsherpa-onnx-jni.so` 的许可证合规性。

## 2. 与 APK 一同打包的运行时库（Maven 构件）

| 组件 | 许可证 | 版权 / 署名 |
| --- | --- | --- |
| Kotlin Standard Library、kotlin-reflect、kotlinx.coroutines | Apache-2.0 | Copyright JetBrains s.r.o. 及贡献者 |
| Gson（litertlm-android 传递依赖） | Apache-2.0 | Copyright Google LLC |
| AndroidX Core KTX、Lifecycle、Activity Compose、Navigation Compose、Compose（UI / Graphics / Foundation / Runtime / Material3） | Apache-2.0 | Copyright The Android Open Source Project |
| OkHttp | Apache-2.0 | Copyright Square, Inc. |
| libc++_shared.so（Android NDK） | Apache-2.0 with LLVM Exception | Copyright LLVM Project 及贡献者 |

仅用于单元测试、不随 APK 分发：JUnit 4（EPL-1.0）、org.json（JSON License）、kotlinx-coroutines-test（Apache-2.0）。

## 3. 模型权重（运行期由用户从 hf-mirror / ModelScope 下载，不随 APK 分发）

| 模型 | 许可证 | 说明 |
| --- | --- | --- |
| Qwen3-0.6B Q4_K_M、Qwen3-1.7B Q4_K_M（`unsloth/Qwen3-*-GGUF`） | Apache-2.0 | 量化衍生品沿用原模型许可 |
| Qwen3-4B-Instruct-2507 Q4_K_M（`unsloth/Qwen3-4B-Instruct-2507-GGUF`） | Apache-2.0 | 量化衍生品沿用原模型许可 |
| Qwen3-8B Q4_K_M（`Qwen/Qwen3-8B-GGUF`） | Apache-2.0 | 量化衍生品沿用原模型许可 |
| Qwen2.5-1.5B-Instruct Q4_K_M（`Qwen/Qwen2.5-1.5B-Instruct-GGUF`） | Apache-2.0 | 可商用 |
| MiniCPM5-15B-A2.5B IQ2_S（`bartowski/MiniCPM5-15B-A2.5B-GGUF`） | Apache-2.0 | 量化衍生品沿用 OpenBMB/MiniCPM5-15B-A2.5B 许可 |
| Gemma 3 1B IT Q4_K_M（`bartowski/google_gemma-3-1b-it-GGUF`） | Gemma Terms of Use | 量化衍生品沿用 Google Gemma 3 许可；商用/分发须遵守 Gemma Terms of Use |
| GLM-Edge-1.5B-Chat Q4_K_M（ModelScope `ZhipuAI/glm-edge-1.5b-chat-gguf` / HF 镜像 `zai-org/glm-edge-1.5b-chat-gguf`） | GLM-Edge License（自定义） | 商用需按上游要求登记并标注 Built with GLM-Edge；量化衍生品沿用原许可 |
| SmolLM2-1.7B-Instruct Q4_K_M（`bartowski/SmolLM2-1.7B-Instruct-GGUF`） | Apache-2.0 | 量化衍生品沿用 HuggingFace SmolLM2 许可；英文单语模型 |
| DeepSeek-R1-Distill-Qwen-1.5B Q4_K_M（`bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF`） | MIT | 量化衍生品沿用 DeepSeek-R1-Distill-Qwen 许可 |
| Llama 3.2 3B Instruct Q4_K_M（`bartowski/Llama-3.2-3B-Instruct-GGUF`） | Llama 3.2 Community License | 量化衍生品沿用 Meta Llama 3.2 许可；再分发须附许可与可接受使用政策 |
| Mistral-7B-Instruct-v0.3 Q4_K_M（`bartowski/Mistral-7B-Instruct-v0.3-GGUF`） | Apache-2.0 | 量化衍生品沿用 Mistral 许可 |
| InternLM2.5-7B-Chat Q4_K_M（`bartowski/internlm2_5-7b-chat-gguf`） | InternLM 自定义许可（代码 Apache-2.0，权重商用需申请） | 量化衍生品沿用 InternLM2.5 权重许可；GGUF 特殊 token 经转换被改写 |
| Phi-4-mini-instruct Q4_K_M（`bartowski/microsoft_Phi-4-mini-instruct-GGUF`） | MIT | 量化衍生品沿用 Microsoft Phi-4-mini 许可；GGUF 无内嵌 chat_template，由应用按官方模板渲染 |
| Qwen3-0.6B · LiteRT-LM 动态 int4（`litert-community/Qwen3-0.6B`，`Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm`） | Apache-2.0 | Google LiteRT 社区转换的官方容器版本，沿用 Qwen3 许可 |
| Qwen3-0.6B · MNN HQQ 4-bit（ModelScope `MNN/Qwen3-0.6B-MNN`：`config.json`、`llm_config.json`、`llm.mnn`、`llm.mnn.weight`、`tokenizer.mtok`） | Apache-2.0 | 阿里 MNN 官方导出的量化版本，仓库 LICENSE 为 Apache License 2.0，沿用 Qwen3 许可 |
| SenseVoice-Small int8（`csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`） | Apache-2.0；FunASR 另有 MODEL_LICENSE v1.1 | FunASR 协议要求注明出处、保留模型名称；Fern 的模型目录中已展示模型名与仓库 |
| VITS-zh-ll 中文 TTS（`csukuangfj/sherpa-onnx-vits-zh-ll`） | **上游未声明许可证** | 仅适合个人学习使用；商用或上架前请替换为许可证明确的 TTS 模型 |
| Real-ESRGAN x4plus anime 6B · ncnn（`HNoise7676/RealESRGAN_x4plus_anime_6B_NCNN`：`RealESRGAN_x4plus_anime_6B.param`、`RealESRGAN_x4plus_anime_6B.bin`） | BSD-3-Clause（Real-ESRGAN 原项目为 BSD-3-Clause，HF 镜像仓库 README 声明为 BSD-3-Clause） | Tencent ARC Lab / Real-ESRGAN 作者 Xintao Wang 等；Fern 仅从 hf-mirror 下载该权重，不随 APK 分发 |
| MobileNetV4 Conv Small · LiteRT（`byoussef/MobileNetV4_Conv_Small_TFLite_224`：`mobilenetv4_conv_small.e2400_r224_in1k_float32.tflite`、`imagenet_classes.txt`） | Apache-2.0（HF 模型卡声明；原权重为 timm `mobilenetv4_conv_small.e2400_r224_in1k`，Apache-2.0） | MobileNetV4 作者 Danfeng Qin 等（Google）；timm 权重 Ross Wightman；TFLite 转换 Youssef Boulaouane；Fern 仅从 hf-mirror 下载该权重与标签，不随 APK 分发 |
| EfficientNetV2-S · ExecuTorch（`software-mansion/EfficientNetV2-S-ExecuTorch`：`xnnpack/efficientnet_v2_s_xnnpack_int8.pte`；共享标签 `byoussef/MobileNetV4_Conv_Small_TFLite_224`：`imagenet_classes.txt`） | 模型卡声明 Apache-2.0（底层网络与权重来自 PyTorch torchvision EfficientNetV2-S，BSD-3-Clause） | EfficientNetV2 作者 Mingxing Tan、Quoc V. Le（Google）及 torchvision 贡献者；ExecuTorch 导出与 int8 XNNPACK 量化由 Software Mansion 完成；Fern 仅从 hf-mirror 下载，不随 APK 分发 |
| MobileNetV2 · ONNX（`onnxmodelzoo/mobilenet_v2_Opset17`：`mobilenet_v2_Opset17.onnx`；共享标签 `byoussef/MobileNetV4_Conv_Small_TFLite_224`：`imagenet_classes.txt`） | Apache-2.0（HF 模型卡声明；模型由 PyTorch torchvision MobileNetV2 导出，torchvision 为 BSD-3-Clause） | MobileNetV2 作者 Mark Sandler、Andrew Howard 等（Google）；torchvision 权重与 ONNX 导出 onnxmodelzoo；Fern 仅从 hf-mirror 下载该权重与共享标签，不随 APK 分发 |
| EfficientDet-Lite0 · LiteRT（`litert-community/efficientdet`：`efficientdet_lite0_detection.tflite`） | Apache-2.0（HF 模型卡声明；与 TensorFlow Model Garden `efficientdet/lite0/int8/1` 为同一 TFLite 权重） | EfficientDet 作者 Mingxing Tan、Ruoming Pang、Quoc V. Le（Google Research）；TFLite int8 导出 TensorFlow Model Garden；类别名使用 COCO 2017 80 类（内置映射，不随权重分发）；Fern 仅从 hf-mirror 下载该权重，不随 APK 分发 |
| MediaPipe Selfie Multiclass · LiteRT（`litert-community/MediaPipe-Selfie-Segmentation`：`selfie_multiclass.tflite`） | Apache-2.0（HF 模型卡声明；权重来自 Google MediaPipe Selfie Segmentation） | MediaPipe / Selfie Segmentation 作者 Google（MediaPipe Team）；类别名与配色使用 App 内置的 6 类映射（不随权重分发）；Fern 仅从 hf-mirror 下载该权重，不随 APK 分发 |
| MobileNetV4 Conv Small int8 · LiteRT（`anan19990108/mobilenetv4-conv-small-int8-onnx-tflite-qnn`：`tflite/model.tflite`；共享标签 `byoussef/MobileNetV4_Conv_Small_TFLite_224`：`imagenet_classes.txt`） | Apache-2.0（HF 模型卡声明；原权重为 timm `mobilenetv4_conv_small.e2400_r224_in1k`，Apache-2.0） | MobileNetV4 作者 Danfeng Qin 等（Google）；int8 ONNX/TFLite 转换 anan19990108；共享标签 Youssef Boulaouane；类顺序与 ImageNet-1k 一致（1000 类）；Fern 仅从 hf-mirror 下载权重与共享标签，不随 APK 分发 |
| DeepLabV3 int8 · LiteRT（`anan19990108/deeplabv3-257-int8-onnx-tflite-qnn`：`tflite/model.tflite`） | Apache-2.0（HF 模型卡声明；权重来自 torchvision DeepLabV3，BSD-3-Clause） | DeepLabV3 作者 Liang-Chieh Chen 等（Google）；int8 ONNX/TFLite 转换 anan19990108；257×257 int8 单输入单输出；类别名使用 PASCAL VOC 21 类中文映射（App 内置，不随权重分发）；Fern 仅从 hf-mirror 下载该权重，不随 APK 分发 |
| MobileNetV2 int8 channelwise · LiteRT（`litert-community/MobileNet-v2`：`mobilenet_v2_int8_channelwise.tflite`；共享标签 `byoussef/MobileNetV4_Conv_Small_TFLite_224`：`imagenet_classes.txt`） | **上游未声明许可证**（HF 模型卡注明原模型许可证缺失；权重来自 PyTorch torchvision MobileNetV2，torchvision 为 BSD-3-Clause） | MobileNetV2 作者 Mark Sandler、Andrew Howard 等（Google）；int8 channelwise LiteRT 转换 litert-community；输入 int8 `[1,3,224,224]` NCHW；仅建议个人学习使用；Fern 仅从 hf-mirror 下载该权重与共享标签，不随 APK 分发 |
| MobileNetV3-Small int8 · LiteRT（`Arm/mobilenet-v3-small-int8-litert`：`mobilenet_v3_small_android_litert_optimized.tflite`；共享标签 `byoussef/MobileNetV4_Conv_Small_TFLite_224`：`imagenet_classes.txt`） | BSD-3-Clause（HF 模型卡声明；原模型为 torchvision MobileNetV3-Small，BSD-3-Clause） | MobileNetV3 作者 Andrew Howard 等（Google）；torchvision MobileNetV3-Small 权重；Arm int8 LiteRT 优化与导出；输入 float32 `[1,3,224,224]` NCHW、输出 int8 logits；Fern 仅从 hf-mirror 下载该权重与共享标签，不随 APK 分发 |
| DreamShaper 8 LCM Q4_0（`haven-ai-companion/dreamshaper8-lcm-gguf`：`DreamShaper8_LCM_q4_0.gguf`，1,625,373,856 B） | CreativeML OpenRAIL-M（HF 模型卡声明；量化衍生品沿用 DreamShaper 8 / Stable Diffusion 1.5 许可，含使用限制条款） | DreamShaper 作者 Lykon 及 LCM LoRA 作者 Simian Luo 等；GGUF Q4_0 转换 haven-ai-companion；供 Fern 内置 CPU 文生图引擎（stable-diffusion.cpp）使用；Fern 仅从 hf-mirror 下载该权重并校验 SHA-256，不随 APK 分发 |

## 4. 界面图标

`app/src/main/res/drawable/ic_*.xml` 中的矢量图标（VectorDrawable）基于 Google Material Icons 的路径数据（https://github.com/google/material-design-icons ，Apache-2.0）绘制并内嵌。

## 5. 许可证全文

Apache License 2.0 全文见根目录 `LICENSE`。MPL-2.0 全文：https://www.mozilla.org/en-US/MPL/2.0/ 。

### MIT License（适用于 llama.cpp、ONNX Runtime（1.28.2 与 onnxruntime-android-qnn 1.29.0）、stable-diffusion.cpp、ggml、utf8proc、nlohmann/json）

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### BSD 3-Clause License（适用于 kissfft、ncnn、glslang、ExecuTorch）

版权声明：kissfft 为 `Copyright (c) 2003-2010 Mark Borgerding. All rights reserved.`；ncnn 为 `Copyright (C) 2017 Tencent. All rights reserved.`；glslang 为 `Copyright (C) 2015-2020 The Khronos Group Inc.`、`Copyright (C) 2015-2020 Valve Corporation`、`Copyright (C) 2015-2020 LunarG, Inc.`、`Copyright (C) 2015-2020 Google, Inc.` 等贡献者；ExecuTorch 为 `Copyright (c) Meta Platforms, Inc. and affiliates.`。许可条款如下：

```
Copyright (c) <year> <copyright holder>. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the author nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```