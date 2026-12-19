# Fern 硬件加速调研与前后对比（2026-12-19）

> 目标：在 realme RMX5010 真机上逐个尝试 7 种端侧模型格式的现成 GPU / NPU 方案，记录启用前后的实测结果与代价。
> 本轮**不发布新版本**（不创建 tag / Release），只把验证过的能力与调查结论落在 `main`。

## 测试环境与口径

- 设备：realme RMX5010 · Android 16 / API 36 · 高通 SM8750（`ro.board.platform=sun`）· Adreno 830 GPU · Hexagon HTP v79 NPU · 14.75 GiB RAM
- 应用基线：`7a27f3c`（实验前 Debug APK 155,404,496 B）；实验后 Debug APK 166,202,809 B（158.5 MiB，arm64-v8a 原生库 40 个）
- 计时来源：应用内 `AccelBenchmarkInstrumentedTest`（`android.util.Log` `FERN_BENCH` 日志，Recycler/计时器为 `System.nanoTime()`，毫秒取整）；GGUF Snapdragon 结果来自官方 `llama-bench`（取 3 轮均值与标准差）
- **不可跨格式直接比较**：不同格式跑的是不同模型/不同任务（分类、分割、超分、0.6B 对话），且 `1 ms` 级结果受毫秒计时分辨率限制；下表只做**同格式、同模型、同输入下的前后对比**

## 总览

| 格式 / 方案 | 模型与任务 | 启用前（CPU / 基线） | 启用后（GPU / NPU） | 收益 | 代价 / 限制 | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| ONNX Runtime QNN | `mobilenetv2-12-qdq-static.onnx` 图像分类 | CPU：load 18 ms，infer 1 ms，Top-1 `golden retriever 0.805` | QNN HTP：load 473 ms，infer 1 ms，Top-1 `golden retriever 0.849` | 推理同为 1 ms 级；同模型不同后端 Top-1 略异（0.805→0.849） | 仅静态 QDQ 图真正走 HTP；动态 batch 模型静默回退 CPU；load 约 26×；QNN AAR 未内置 XNNPACK / NNAPI EP | ✅ 已接入手动后端（默认仍 CPU/AUTO） |
| LiteRT-LM 0.19.1 GPU | `Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm` 对话 | CPU：load 774 ms；decode 58.20 / 58.51 / 60.34 tok/s；prefill 72 tok 773 ms、17 tok 500–506 ms | GPU：load 4352 ms；decode 96.49 / 84.94 / 82.09 tok/s；prefill 72 tok 469 ms、17 tok 96 ms | decode +45–65%；短提示 prefill 约 5×，72 tok prefill 约 1.65× | load 从 0.77 s 增至 4.35 s；日志有 KV cache buffer edge case 警告但功能正常 | ✅ 引擎支持 `preferGpu`，默认仍 CPU（UI 未加开关） |
| LiteRT 2.5.0 CompiledModel GPU | MobileNetV4 分类 / Selfie 分割 / EfficientDet 检测 | CPU：分类 median 3 ms；分割 99 ms；检测 15 ms（load 3–5 ms） | GPU：分类 <1 ms（runs 全 0–1 ms）；分割 4 ms；检测 7 ms（load 403 / 762 / 981 ms） | 分割约 25×；检测约 2.1×；分类进入 <1 ms | 首次创建/编译 0.4–1.0 s；检测模型 266/267 节点进 delegate（1 个节点留 CPU，`fullyAccel=false`） | ✅ 已升级依赖并随包提供 GPU 加速器，页面仍走 legacy CPU 路径 |
| ExecuTorch Vulkan | EfficientNetV2-S fp32（随机权重，384×384） | XNNPACK fp32：load 9 ms，median 106 ms，runs `[100,102,106,106,179]` | Vulkan fp32：load 13 ms，median 56 ms，runs `[55,56,56,56,432]` | 同精度约 1.9× | 首次执行 432 ms（shader 编译）；原 int8 XNNPACK 模型 37–39 ms 仍更快（跨精度不可直接比较） | ✅ 已切 `executorch-android-vulkan` AAR；内置 int8 模型仍走 XNNPACK |
| ExecuTorch QNN | QNN `.pte` | — | 仅确认 Maven AAR 存在（含 `libqnn_executorch_backend.so`） | — | 导出需要 QNN SDK（`qnn-onnx-converter`）或 Qualcomm AI Hub 鉴权，本机与 Snapdragon 容器均无 QNN SDK | ⛔ 未产出可用 `.pte`，仅记录可行性 |
| MNN OpenCL | `Qwen3-0.6B` HQQ 4-bit MNN 对话 | CPU：load 512 ms；prefill 95–107 ms / 35 tok；decode 104.90–112.36 tok/s | OpenCL：load 793 ms；稳态 prefill 60 ms / 35 tok；稳态 decode 91.25–94.24 tok/s | 稳态 prefill 快约 1.6–1.8× | 首次 prefill 1206 ms（shader/权重上传）；decode 反而慢约 10%；0.6B 小模型整体不如 CPU | ✅ 引擎支持 `preferOpenCl`，默认仍 CPU（UI 未加开关） |
| ncnn Vulkan | Real-ESRGAN x4plus anime 6B 图像超分 | 256²：load 35 ms，median 1624 ms；512²：load 39 ms，median 6432 ms | 256²：load 1180 ms，median 1329 ms；512²：load 1280 ms，median 4655 ms | 256² 约 +18%（best 1360→1104 ms）；512² 约 +28%（best 6131→4235 ms） | load 多 1.1–1.2 s（Vulkan 初始化/管线）；小图收益有限，大图更明显 | ✅ 原 UI 已默认 Vulkan 优先、失败回退 CPU |
| GGUF Snapdragon（llama.cpp 0e66cad） | `Qwen3-0.6B-Q4_K_M.gguf`，`llama-bench -p 64 -n 32 -r 3 -t 4` | CPU（`-ngl 0`）：pp64 332.82 ± 7.79 tok/s；tg32 41.49 ± 0.18 tok/s | OpenCL GPU：pp64 1191.91 ± 12.60（3.58×）；tg32 71.32 ± 2.90（1.72×）<br>Hexagon HTP0：pp64 3618.97 ± 41.98（10.87×）；tg32 114.74 ± 0.38（2.77×） | NPU prefill 约 10.9×、decode 约 2.8×；GPU 约 3.6× / 1.7× | 需 Qualcomm Snapdragon 工具链（Docker 镜像 `snapdragon-toolchain/arm64-android:v0.8`），产物约 241 MB 原生库，未打进 Fern APK；仅在 `/data/local/tmp/llama.cpp` 以命令行实测 | ✅ 外部 CLI 跑通并验证 29/29 层卸载到 HTP0；暂不接入 APK |

## 分项详情

### 1. ONNX Runtime QNN（Hexagon NPU）

- 依赖：`com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0`，传递 `com.qualcomm.qti:qnn-runtime:2.42.0`
- Manifest 增加 `uses-native-library`：`libcdsprpc.so` / `libadsprpc.so` / `libOpenCL.so` / `libvndksupport.so`（`required=false`）；`FernApp` 设置 `ADSP_LIBRARY_PATH` 指向 `nativeLibraryDir`；`packaging.jniLibs.useLegacyPackaging = true` 让 QNN Skel/Stub 以真实文件路径存在
- `OnnxExecutionBackend` 新增 `QNN("QNN NPU")`，`SessionOptions.addQnn(mapOf("backend_type" to "htp"))`，失败自动回退 CPU
- 关键发现：
  - 静态 QDQ 图 `mobilenetv2-12-qdq-static.onnx` 真正进入 HTP：profiling `qnnRefs=6, cpuRefs=3`，日志出现 FastRPC 加载 `libQnnHtpV79Skel.so`
  - 动态 batch 模型（如 `mobilenet_v2_Opset17.onnx`）会被 QNN 静默回退 CPU（`qnnRefs=0`）
  - `onnxruntime-android-qnn` AAR 未内置 XNNPACK / NNAPI EP；升级后 `AUTO` / `XNNPACK` / `NNAPI` 均显示 `CPU（XNNPACK 回退）` / `CPU（NNAPI 回退）`，界面文案已如实标注
- 最终 APK 回归（`benchmarkImageModels`）：
  - `ONNX[AUTO]`：load 48 ms，infer 1 ms，`CPU（XNNPACK 回退）`
  - `ONNX[CPU]`：load 18 ms，infer 1 ms
  - `ONNX[XNNPACK]`：load 17 ms，infer 1 ms，`CPU（XNNPACK 回退）`
  - `ONNX[NNAPI]`：load 18 ms，infer 2 ms，`CPU（NNAPI 回退）`
  - `ONNX[QNN]`：load 473 ms，infer 1 ms，`QNN HTP+CPU`，Top-1 `golden retriever 0.849`

### 2. LiteRT-LM GPU

- `LitertLmEngine.load(..., preferGpu: Boolean = false)`：为 true 时 `backend = Backend.GPU()`（0.19.1 已提供该 API，无需升级到与 AGP 8.10 D8 不兼容的 0.20+）
- 日志确认加载 OpenCL：`Loaded OpenCL library with dlopen.`
- 数据：

| 后端 | load | round1（prompt 72 tok / gen 22 tok） | round2（prompt 17 tok / gen 22 tok） | round3（gen 22 tok） |
| --- | ---: | --- | --- | --- |
| CPU | 774 ms | prompt 773 ms，gen 378 ms（58.20 tok/s） | prompt 500 ms，gen 376 ms（58.51 tok/s） | gen 232 ms（60.34 tok/s） |
| GPU | 4352 ms | prompt 469 ms，gen 228 ms（96.49 tok/s） | prompt 96 ms，gen 259 ms（84.94 tok/s） | gen 268 ms（82.09 tok/s） |

### 3. LiteRT 2.5.0 + `litert-gpu`（CompiledModel GPU）

- 依赖升级：`com.google.ai.edge.litert:litert:2.5.0` + `com.google.ai.edge.litert:litert-gpu:2.5.0`
- 原生库变化：`libLiteRt.so`（6.2 MB）、`liblitert_jni.so`（0.24 MB）、`libLiteRtClGlAccelerator.so`（4.2 MB）；legacy `org.tensorflow.lite.Interpreter` 兼容保留，原有三个引擎不改业务代码仍可运行
- `CompiledModel.Options(Accelerator.GPU, Accelerator.CPU)` + `GpuOptions(backend = GPU_BACKEND_OPENCL)` 实测（5 次推理）：

| 模型 | CPU load / median / runs | GPU load / warm / median / runs | 加速 |
| --- | --- | --- | --- |
| `mobilenetv4.tflite` 1×224×224×3 FLOAT32 | 5 ms / 3 ms / `[3,3,3,3,3]` | 403 ms / 0 ms / 0 ms / `[0,0,1,0,0]` | <1 ms（65/65 节点进 `LITERT_CL`） |
| `selfie_multiclass.tflite` 1×256×256×3 FLOAT32 | 4 ms / 99 ms / `[84,89,99,114,128]` | 762 ms / 0 ms / 4 ms / `[0,0,4,4,4]` | 约 25×（175/175 节点） |
| `efficientdet_lite0_detection.tflite` 1×320×320×3 UINT8（4 输出） | 3 ms / 15 ms / `[15,15,15,15,15]` | 981 ms / 11 ms / 7 ms / `[7,7,8,7,7]` | 约 2.1×（266/267 节点；`fullyAccel=false`） |

- 日志确认加载 `libLiteRtClGlAccelerator.so`、`LiteRT GPU` accelerator 与 OpenCL device
- 同一 build 下 legacy 引擎回归（最终 APK）：检测 load 11 ms / median 17 ms；分割 load 13 ms / 129 ms；分类 load 6 ms / 5 ms（结果仍为 `dog 0.852` / 背景 50.0% / `golden retriever 0.664`）

### 4. ExecuTorch Vulkan / QNN

- 依赖切换到 `org.pytorch:executorch-android-vulkan:1.5.1`（11.25 MB，arm64 `libexecutorch.so` 18.2 MB），同时保留 XNNPACK 符号，原 int8 `.pte` 兼容（最终 APK：load 23 ms，median 37 ms，Top-1 `类别 #208 0.783`）
- 导出端：工作区 Python 3.12 venv + `executorch==1.5.1` + `flatc v25.9.23`（`FLATC_EXECUTABLE` 指向 `flatc.exe`），用 `VulkanPartitioner()` / `XnnpackFloatingPointPartitioner()` 导出 EfficientNetV2-S fp32（随机权重，仅比较耗时）
- 运行时确认 `libvulkan=true`、`AdrenoVK-0: Application Name : ExecuTorch Vulkan Delegate`、驱动 `/vendor/lib64/hw/vulkan.adreno.so`
- 数据：

| 导出分区 | 精度 | load | infer median | 5 次 runs |
| --- | --- | ---: | ---: | --- |
| XNNPACK | int8（原有内置模型） | 9–23 ms | 37–39 ms | `[37,37,37,40,100]` |
| XNNPACK | fp32（对照） | 9 ms | 106 ms | `[100,102,106,106,179]` |
| Vulkan | fp32 | 13 ms | 56 ms | `[55,56,56,56,432]` |

- QNN：Maven 存在 `executorch-android-qnn:1.5.1`（3.48 MB，含 `libqnn_executorch_backend.so` 1.05 MB），但导出 QNN `.pte` 需要 QNN SDK 或 Qualcomm AI Hub 鉴权；本机与 Snapdragon Docker 镜像（`/opt/hexagon/6.7.0.0` 不含 QNN）均未找到 QNN 工具链，因此没有可跑分的 QNN `.pte`

### 5. MNN OpenCL

- `MnnEngine.load(..., preferOpenCl: Boolean = false)`：true 时 `backend_type="opencl"`、`thread_num=68`（MNN 文档约定），desc 标注 `OpenCL GPU`
- `/proc/self/maps` 确认：CPU 运行 `libMNN_CL=true libOpenCL=false`；OpenCL 运行 `libMNN_CL=true libOpenCL=true`
- 数据（3 轮）：

| 后端 | load | round1 | round2 | round3 |
| --- | ---: | --- | --- | --- |
| CPU | 512 ms | prompt 35 tok / 95 ms，gen 20 tok / 178 ms（112.36 tok/s） | prompt 104 ms，gen 15 tok / 143 ms（104.90 tok/s） | prompt 107 ms，gen 14 tok / 130 ms（107.69 tok/s） |
| OpenCL | 793 ms | prompt 35 tok / 1206 ms（首次含 shader/权重上传），gen 23 tok / 525 ms（43.81 tok/s） | prompt 60 ms，gen 18 tok / 191 ms（94.24 tok/s） | prompt 60 ms，gen 24 tok / 263 ms（91.25 tok/s） |

### 6. ncnn Vulkan

- 既有 `NcnnEngine` 已支持 `preferGpu`（默认 `true`，失败自动回退 CPU）；本轮补充 512×512 大图测试（输出 2048×2048）
- 数据：

| 输入尺寸 | CPU load / median / runs | Vulkan load / median / runs | 后端 |
| --- | --- | --- | --- |
| 256×256（输出 1024×1024） | 35 ms / 1624 ms / `[1360,1624]` | 1180 ms / 1329 ms / `[1104,1329]` | Vulkan · Adreno (TM) 830 |
| 512×512（输出 2048×2048） | 39 ms / 6432 ms / `[6131,6432]` | 1280 ms / 4655 ms / `[4235,4655]` | Vulkan · Adreno (TM) 830 |

### 7. GGUF Snapdragon（llama.cpp OpenCL GPU / Hexagon NPU）

- 官方 `llama.cpp`（commit `0e66cad`）已自带 `docs/backend/snapdragon` 与 `scripts/snapdragon/build.py` / `run.py`，CMake preset 同时开启 `GGML_OPENCL=ON`（Adreno GPU）与 `GGML_HEXAGON=ON`（Hexagon HTP）
- 构建环境：Docker 镜像 `ghcr.nju.edu.cn/snapdragon-toolchain/arm64-android:v0.8`（`ghcr.io` 直连不稳定，南大镜像可用）；容器内 NDK r29、Hexagon SDK 6.7.0.0、`OPENCL_SDK_ROOT` 为空但 NDK sysroot 自带 `CL/cl.h` 与 `libOpenCL.so`，852 个编译目标全部成功
- 真机 `--list-devices`：
  - `GPUOpenCL: QUALCOMM Adreno(TM) 830 (7553 MiB, 6529 MiB free)`
  - `HTP0: Hexagon (0 MiB, 0 MiB free)`
- `llama-bench`（`Qwen3-0.6B-Q4_K_M.gguf`，`-p 64 -n 32 -r 3 -t 4`）：

| 后端 | 设备参数 | pp64（tok/s） | tg32（tok/s） | 相对 CPU |
| --- | --- | ---: | ---: | --- |
| CPU | `-ngl 0` | 332.82 ± 7.79 | 41.49 ± 0.18 | 1× |
| Adreno GPU | `-ngl 99 --device GPUOpenCL` | 1191.91 ± 12.60 | 71.32 ± 2.90 | prefill 3.58×，decode 1.72× |
| Hexagon NPU | `GGML_HEXAGON_DEVICES=HTP0 -ngl 99 --device HTP0 --ubatch-size 1024` | 3618.97 ± 41.98 | 114.74 ± 0.38 | prefill 10.87×，decode 2.77× |

- HTP0 详细日志：`offloaded 29/29 layers to GPU`、`HTP0 model buffer size = 406.58 MiB`、`HTP0-HOST model buffer size = 121.71 MiB`；`llama-cli` 实际生成 `[ Prompt: 478.8 t/s | Generation: 111.5 t/s ]`，输出正常
- 与 Fern 内置 GGUF 路径对比（内置 `libfern_llama.so` 仍是 NDK CPU 构建，无 Vulkan/OpenCL/Hexagon）：
  - 基线：load 224 ms，round1 48.65 tok/s（31 prompt / 128 gen），round2 47.89 tok/s
  - 最终 APK：load 355 ms，round1 49.34 tok/s，round2 49.44 tok/s，round3 41.36 tok/s（第 3 轮可能受温度/调度影响）
  - 口径不同（`llama-bench` 32 token 短生成 vs 应用内 128 token 长生成），但 HTP0 的 114.74 tok/s 相对应用内 ~49 tok/s 仍有约 2.3× 量级提升，Adreno OpenCL 约 1.5×
- 结论：GGUF 的 Snapdragon 官方工具链可同时跑通 GPU 与 NPU，且 **HTP0 NPU 是本轮所有方案中收益最大的**；但需要独立交叉编译、产物体积大（原生库约 241 MB）且与 Fern 现有 NDK CPU JNI 构建体系不同，本轮仅作为外部 CLI 实测与文档记录，不并入 APK

## 体积与依赖变化

- Debug APK：155,404,496 B（实验前）→ 166,202,809 B（最终），增加 10,798,313 B（约 +10.8 MB）
- 原生库：19 个 → 40 个；解压后原生库合计 303.4 MiB，其中 QNN 相关 19 个库解压后 180.2 MiB（压缩后 65.3 MiB）
- 由于 `packaging.jniLibs.useLegacyPackaging = true`（QNN FastRPC 需要真实文件路径，Skel/Stub 需解压），原有 native 库也改为压缩存储，抵消了 QNN 库的大部分 APK 增量；**设备安装后实际占用空间明显大于 APK 体积**
- 新增/变更依赖：
  - `com.google.ai.edge.litert:litert:2.5.0`
  - `com.google.ai.edge.litert:litert-gpu:2.5.0`
  - `org.pytorch:executorch-android-vulkan:1.5.1`
  - `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0`（传递 `com.qualcomm.qti:qnn-runtime:2.42.0`，POM 声明 Qualcomm AI Hub Model License）
- 默认行为保持不变：ONNX 默认 `AUTO`，MNN / LiteRT-LM 默认 CPU；QNN NPU 可在图像分类页「执行后端」手动选择；LiteRT-LM GPU / MNN OpenCL / LiteRT 2.5 GPU / ExecuTorch Vulkan 仅通过基准测试或参数入口验证，未新增 UI 开关

## 复现方式

- 应用内基准（需预先把模型放到 `/data/user/0/com.reserendipity.fern/files/bench/`，缺失项自动跳过）：

```powershell
adb -s dc57ebe3 shell am instrument -w `
  -e class com.reserendipity.fern.AccelBenchmarkInstrumentedTest#benchmarkImageModels `
  com.reserendipity.fern.test/androidx.test.runner.AndroidJUnitRunner
# 其他方法：benchmarkLitert2Gpu / benchmarkLitert2Cpu / benchmarkLitertLmGpu / benchmarkMnnOpenCl /
# benchmarkExecuTorchVulkan / benchmarkExecuTorchXnnFp32 / benchmarkNcnn / benchmarkNcnnLarge / benchmarkGguf
adb -s dc57ebe3 logcat -d | Select-String FERN_BENCH
```

- GGUF Snapdragon（产物推送到 `/data/local/tmp/llama.cpp`，模型放到 `/data/local/tmp/gguf/`）：

```sh
cd /data/local/tmp/llama.cpp
# CPU 基线
LD_LIBRARY_PATH=./lib ./bin/llama-bench -m /data/local/tmp/gguf/Qwen3-0.6B-Q4_K_M.gguf -p 64 -n 32 -r 3 -t 4 -ngl 0
# Adreno OpenCL GPU
LD_LIBRARY_PATH=./lib ./bin/llama-bench -m /data/local/tmp/gguf/Qwen3-0.6B-Q4_K_M.gguf -p 64 -n 32 -r 3 -t 4 -ngl 99 --device GPUOpenCL
# Hexagon NPU
LD_LIBRARY_PATH=./lib GGML_HEXAGON_DEVICES=HTP0 ./bin/llama-bench -m /data/local/tmp/gguf/Qwen3-0.6B-Q4_K_M.gguf -p 64 -n 32 -r 3 -t 4 -ngl 99 --device HTP0 --ubatch-size 1024
```

## 结论与建议

1. **最值得投入的加速**：GGUF → Hexagon HTP0（decode 2.77×、prefill 10.87×）；LiteRT 2.5 CompiledModel GPU 对分割/检测有明显收益（25× / 2.1×）。
2. **可开启但需接受代价**：LiteRT-LM GPU（decode +45–65%，但 load 4.35 s）、ExecuTorch Vulkan（同精度 1.9×，首次 0.43 s shader 编译）、ncnn Vulkan（512² 图快 28%，load +1.2 s）。
3. **默认保持 CPU 更合理**：MNN OpenCL（0.6B 模型 decode 反而慢）、ONNX QNN（load 26×、除静态 QDQ 外会回退 CPU，且 QNN AAR 丢失 XNNPACK/NNAPI EP）。
4. **受限于工具链**：ExecuTorch QNN 需要 QNN SDK / Qualcomm AI Hub 鉴权，本轮没有可用的 QNN `.pte`；GGUF Snapdragon 已通过官方 Docker 工具链验证可行，若后续要把 GGUF NPU 接入 Fern，需要评估以 Snapdragon 构建替换现有 `libfern_llama.so`（或增加可选的 Hexagon/OpenCL 动态库包），并接受 APK/安装体积显著增长。