# Changelog

All notable changes to Fern will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/lang/zh-CN/).

## [Unreleased]

### Added
- 端侧 AI 工具箱初始版本（Kotlin + Compose，arm64-v8a）：7 种可运行格式的对话 / 语音 / 视觉 / 图像生成能力。
- 对话引擎：GGUF（llama.cpp）、LiteRT-LM、MNN、Snapdragon GGUF 运行时；内置 Qwen3-4B-Instruct-2507、Qwen3-8B、Phi-4-mini、MiniCPM5-15B-A2.5B 等模型家族。
- 语音：SenseVoice ASR 与 MeloTTS / VITS TTS，由自编译 `libsherpa-onnx-jni.so` 提供。
- 视觉：ncnn Real-ESRGAN ×4 超分、TFLite/LiteRT 图像分类与分割（支持 NCHW、int8 量化、掩码叠加图与透明抠图 PNG）、EfficientDet-Lite0 目标检测（NMS + 自定义 labels.txt + 保存标注图）、ExecuTorch EfficientNetV2-S 与 ONNX MobileNetV2 分类。
- 图像生成：内置 CPU / Local Dream NPU 文生图（已收敛为内置 CPU 路径）。
- 多格式 GPU/NPU 加速后端探测与安全降级（Snapdragon GGUF、LiteRT GPU、ExecuTorch QNN/HTP、ONNX QNN）。
- R8 release 签名打包链路、lint 门禁与 GitHub Actions CI（`android.yml`，checkout 开启 LFS 拉取 `*.so`/`*.a`）。

### Changed
- 底部导航收敛为 首页 / 模型库 / 设置 三个 Tab，对话与语音改为二级页面，图标改用 SVG 矢量绘制。
- ONNX 执行后端收敛为 CPU 与 QNN NPU；移除不支持的 safetensors 占位。
- 安全裁剪 APK 体积；模型切换改为先卸载再检查内存并自动重试。
- 治理对齐（2026-12-29）：补齐 `.editorconfig`、`CODEOWNERS`、`dependabot.yml`、`SECURITY.md`、`CODE_OF_CONDUCT.md`、`CONTRIBUTING.md`、`ARCHITECTURE.md`、`docs/agent-contract.md`、`docs/release-governance.md`、`docs/INDEX.md`；CI Actions 钉 40 位 SHA；`scripts/build-sherpa-android.ps1` 去除个人机器路径硬编码；`LICENSE` 版权行按治理 §11 规范。

### Fixed
- 移除无许可证的 MobileNetV2 int8 模型与 StaticFieldLeak 告警。
- 修正 LiteRT 量化模型下载路径与 ONNX 外置权重 `.onnx.data` 支持。
- 修复 `android-actions/setup-android@v3` 安装已下线 `tools` 包导致 CI exit 1，改用 runner 预装的 `sdkmanager`。
- 修复 CI LFS 未拉取导致 CMake 链接拿到 LFS 指针的问题。

## [0.1.0] - 2026-12-18

- 初始提交：Fern v0.1.0（当前 `app/build.gradle.kts` 版本位 `versionName = "0.1.0"` / `versionCode = 1`，尚无正式 GitHub Release）。
