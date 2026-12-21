# Fern 硬件加速调研与落地记录（2026-12-19）

> 目标：在 realme RMX5010 真机上逐个尝试 7 种端侧模型格式的现成 GPU / NPU 方案，记录启用前后的实测结果与代价，并把验证过的能力接进 Fern。
> 本轮**不发布新版本**（不创建 tag / Release），只把验证过的能力落在 `main`。

## 测试环境与口径

- 设备：realme RMX5010 · Android 16 / API 36 · 高通 SM8750（`ro.board.platform=sun`）· Adreno 830 GPU · Hexagon HTP v79 NPU · 14.75 GiB RAM
- 应用基线：`7a27f3c`（实验前 Debug APK 155,404,496 B）→ 调研提交 `6cb197b`（166,202,809 B，40 个 arm64-v8a `.so`）→ 本轮接入完成后 **173,145,378 B（54 个 arm64-v8a `.so`，解压 318.7 MiB / 压缩 124.7 MiB）**
- 计时来源：应用内 `AccelBenchmarkInstrumentedTest` / `GpuPageVerificationInstrumentedTest`（`android.util.Log` 的 `FERN_BENCH` / `FERN_VERIFY` 日志，`System.nanoTime()`，毫秒取整）；GGUF Snapdragon 基准来自官方 `llama-bench`（`-p 64 -n 32 -r 3 -t 4`）
- **不可跨格式直接比较**：不同格式跑的是不同模型/不同任务（分类、分割、超分、0.6B 对话），且 `1 ms` 级结果受毫秒计时分辨率限制；下表只做**同格式、同模型、同输入下的前后对比**
- 页面级对比均为 1 次预热（首次 GPU 执行包含 shader 编译，不计入）+ 多次取中位数（分类/检测 5 次，分割 CPU 3 次 / GPU 5 次）

## 总览

| 格式 / 方案 | 模型与任务 | 启用前（CPU / 基线） | 启用后（GPU / NPU） | 收益 | 代价 / 限制 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| GGUF Snapdragon（llama.cpp 0e66cad） | `Qwen3-0.6B-Q4_K_M.gguf` 对话 | 应用内 CPU：load 205 ms，round1 48.37 tok/s<br>`llama-bench` CPU：pp64 332.82 tok/s、tg32 41.49 tok/s | 应用内 HTP0：load 599 ms，round1–3 104.61 / 106.22 / 106.14 tok/s<br>`llama-bench` HTP0：pp64 3618.97 tok/s（10.87×）、tg32 114.74 tok/s（2.77×） | 应用内 decode 约 2.2×；同任务 `llama-bench` 10.9× / 2.8× | 首次 OpenCL GPU 加载约 29.6 s（kernel 编译），round1 68.12 tok/s；HTP 加载 0.6 s；APK 增加 12 个 Snapdragon 运行时库（strip 后约 23 MiB 解压 / 10.8 MiB 压缩） | ✅ 已接入 APK：双 JNI + 对话页「GGUF 后端」下拉（自动 / CPU / OpenCL GPU / Hexagon NPU） |
| LiteRT-LM 0.19.1 GPU | `Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm` 对话 | CPU：load 774 ms；decode 58.20 / 58.51 / 60.34 tok/s；prefill 72 tok 773 ms、17 tok 500–506 ms | GPU：load 4352 ms（应用内基准 2896 ms）；decode 96.49 / 84.94 / 82.09 tok/s（应用内 84.29 / 84.62 / 83.02）；prefill 72 tok 469 ms、17 tok 96–97 ms | decode +45–65%；短提示 prefill 约 5×，72 tok prefill 约 1.65× | load 从 0.77 s 增至 2.9–4.35 s；日志有 KV cache buffer edge case 警告但功能正常 | ✅ 已接入：对话页「GPU 加速（OpenCL）」开关 + 持久化，失败自动回退 CPU 并在界面标注 |
| LiteRT 2.5.0 CompiledModel GPU | MobileNetV4 分类 / Selfie 分割 / EfficientDet 检测 | 页面引擎 CPU：分类 9 ms、分割 129 ms、检测 12 ms；直接基准：3 ms / 99 ms / 15 ms | 页面引擎 GPU：分类 1 ms（load 443 ms）、分割 5 ms（load 976 ms）、检测 7 ms（load 1079 ms） | 分类约 9×、分割约 26×、检测约 1.7×（直接基准 25× / 2.1×） | 首次加载/编译 0.4–1.1 s；检测 266/267 节点进 delegate（1 节点留 CPU），GPU 候选框 18 个 vs CPU 21 个，最高分 `dog 0.852` 一致；分类/分割 top/占比一致（分类 0.664→0.659，分割最大占比差 0.0008） | ✅ 已接入：分类/检测/分割三页「GPU 加速（OpenCL）」开关 + 持久化 + 失败回退 |
| ExecuTorch QNN | EfficientNetV2-S fp16（随机权重，384×384，`efficientnet_v2_s_qnn_fp16.pte` 45,532,672 B） | XNNPACK fp32：load 11 ms，median 100 ms，runs `[77,87,100,104,198]`<br>XNNPACK int8（内置模型）：load 9–10 ms，median 37 ms，Top-1 `类别 #208 0.783` | QNN HTP（Hexagon NPU）：load 6–7 ms，median 7 ms，runs `[7,7,7,7,95]`（另一次首执行 167 ms） | 同模型 fp32 约 **14.3×**；相对 int8 XNNPACK 约 5.3×（跨精度）+ 模型体积 45.5 MB vs 85.2 MB | 需 QNN SDK 2.43.0 导出 + `qnn-runtime:2.43.0`（2.42 无法加载 2.43 context binary）；`executorch-android-qnn` 与 `-vulkan` 共用同名 `libexecutorch.so` 互斥，切换后不再含 Vulkan Delegate；仅支持该分类契约 | ✅ 已接入：依赖切到 `executorch-android-qnn:1.5.1`，QNN `.pte` 自动识别并走 NPU，XNNPACK `.pte` 仍走 CPU |
| ONNX Runtime QNN | `mobilenetv2-12-qdq-static.onnx` 图像分类 | CPU：load 17–18 ms，infer 1–2 ms，Top-1 `golden retriever 0.805` | QNN HTP：load 475 ms，infer 1 ms，Top-1 `golden retriever 0.849` | 推理同为 1 ms 级；同模型不同后端 Top-1 略异（0.805→0.849） | 仅静态 QDQ 图真正走 HTP；动态 batch 模型静默回退 CPU；load 约 26×；QNN AAR 未内置 XNNPACK / NNAPI EP | ✅ 已接入：图像分类页「执行后端」手动选择；qnn-runtime 升级到 2.43.0 后回归通过 |
| MNN OpenCL | `Qwen3-0.6B` HQQ 4-bit MNN 对话 | CPU：load 512 ms；prefill 95–107 ms / 35 tok；decode 104.90–112.36 tok/s | OpenCL：load 793 ms；稳态 prefill 60 ms / 35 tok；稳态 decode 91.25–94.24 tok/s | 稳态 prefill 快约 1.6–1.8× | 首次 prefill 1206 ms；decode 反而慢约 10%；0.6B 小模型整体不如 CPU | ⏸ 引擎支持 `preferOpenCl`，UI 保持 CPU（不暴露开关） |
| ncnn Vulkan | Real-ESRGAN x4plus anime 6B 图像超分 | 256²：load 35 ms，median 1624 ms；512²：load 39 ms，median 6432 ms | 256²：load 1180 ms，median 1329 ms；512²：load 1280 ms，median 4655 ms | 256² 约 +18%；512² 约 +28% | load 多 1.1–1.2 s（Vulkan 初始化/管线）；小图收益有限，大图更明显 | ✅ 原 UI 默认 Vulkan 优先、失败回退 CPU |

## 分项详情

### 1. GGUF Snapdragon（llama.cpp OpenCL GPU / Hexagon NPU）

- 官方 `llama.cpp`（commit `0e66cad`）自带 Snapdragon 工具链（`docs/backend/snapdragon` + `scripts/snapdragon/build.py`），CMake preset 同时开启 `GGML_OPENCL=ON`（Adreno GPU）与 `GGML_HEXAGON=ON`（Hexagon HTP）；Docker 镜像 `ghcr.nju.edu.cn/snapdragon-toolchain/arm64-android:v0.8`（`ghcr.io` 直连不稳定，南大镜像可用）构建成功
- 从产物 `pkg-android/llama.cpp/lib` 复制 12 个运行时库到 `app/src/main/jniLibs/arm64-v8a/`（未复制 CLI/server/common）：`libllama.so`、`libggml.so`、`libggml-base.so`、`libggml-cpu.so`、`libggml-opencl.so`、`libadreno-opencl-kernels.so`、`libggml-hexagon.so`、`libggml-htp-v73/v75/v79/v81/v85.so`；AGP 打包时自动 strip（最终 APK 内合计约 23 MiB 解压 / 10.8 MiB 压缩）
- 原生构建改动：`CMakeLists.txt` 全局 `-fvisibility=hidden` / `-fvisibility-inlines-hidden`；原 target 改名 `fern_llama_cpu`（`libfern_llama_cpu.so`，静态 CPU 基线），新增 `fern_llama_sd`（`libfern_llama_sd.so`，定义 `FERN_LLAMA_SNAPDRAGON=1` 与独立 JNI 前缀 `Java_com_reserendipity_fern_engine_llama_sd_LlamaNativeSd_`，链接 `libllama.so` + `libggml.so`）；`llama_jni.cpp` 的 `loadModel` 增加 `n_ubatch/gpu_layers/device`，Snapdragon 版对 HTP 设备设置 `GGML_HEXAGON_DEVICES=<device>` 并把 `model_params.devices` 指向对应 `ggml_backend_dev_t`；`modelInfo` JSON 增加 `backend`
- Kotlin：新增 `LlamaNativeSd`；`LlamaEngine` 新增 `GgufBackend { AUTO, CPU, OPENCL, HTP }`，`AUTO` 依次尝试 `SD HTP0（gpuLayers=99, ubatch=1024）→ SD GPUOpenCL（99, nBatch）→ CPU 静态库`，失败记录原因并继续；`LlamaModelInfo.backendDisplay` 映射为 `Hexagon NPU` / `OpenCL GPU` / `CPU`
- UI：对话页选择 GGUF 模型且 READY 时显示「GGUF 后端」下拉（自动 / CPU / OpenCL GPU / Hexagon NPU），持久化到 `fern_chat_prefs` 的 `gguf_backend`，切换时卸载并重载模型；生成过程中禁止切换
- 真机 `llama-bench`（`Qwen3-0.6B-Q4_K_M.gguf`，`-p 64 -n 32 -r 3 -t 4`）：

| 后端 | 设备参数 | pp64（tok/s） | tg32（tok/s） | 相对 CPU |
| --- | --- | ---: | ---: | --- |
| CPU | `-ngl 0` | 332.82 ± 7.79 | 41.49 ± 0.18 | 1× |
| Adreno GPU | `-ngl 99 --device GPUOpenCL` | 1191.91 ± 12.60 | 71.32 ± 2.90 | prefill 3.58×，decode 1.72× |
| Hexagon NPU | `GGML_HEXAGON_DEVICES=HTP0 -ngl 99 --device HTP0 --ubatch-size 1024` | 3618.97 ± 41.98 | 114.74 ± 0.38 | prefill 10.87×，decode 2.77× |

- HTP0 日志：`offloaded 29/29 layers to GPU`、`HTP0 model buffer size = 406.58 MiB`、`HTP0-HOST model buffer size = 121.71 MiB`；`llama-cli` 实际输出正常
- 应用内真机（最终 APK，`benchmarkGgufHtp / benchmarkGgufGpu / benchmarkGgufOpenCl / benchmarkGguf`）：

| 后端 | load | round1（31 prompt / 128 gen） | 说明 |
| --- | ---: | --- | --- |
| HTP（最终 APK） | 599 ms | 104.61 tok/s（prompt 39 ms / gen 1042 ms / 109 tok） | round2 106.22、round3 106.14 tok/s；`backend=HTP0` |
| AUTO（HTP 可用） | 593 ms | 104.75 tok/s | 自动命中 HTP0 |
| OpenCL GPU | 29,631 ms | 68.12 tok/s | 首次加载约 30 s（OpenCL kernel 编译），明显慢于 HTP |
| CPU（静态库） | 205 ms | 48.37 tok/s | 基线 |

### 2. LiteRT-LM GPU

- 依赖维持 `litertlm-android:0.19.1`（0.20+ 的 class 为 Java 25，AGP 8.10.1 D8 无法脱糖）
- `LitertLmEngine.load` 同一模型仅在 `preferGpu` 相同才复用；抽 `loadOnce`，GPU 加载失败时释放并以 CPU 重试，`actualBackend` 标注 `GPU` / `CPU` / `CPU（GPU 加载失败回退）`
- UI：对话页 LiteRT-LM READY 时显示「GPU 加速（OpenCL）」开关（默认关），持久化到 `fern_chat_prefs` 的 `litertlm_gpu`；切换时重载
- 基准 `benchmarkLitertLmGpu`（最终 APK）：load=2896 ms，round1/2/3 decode 84.29 / 84.62 / 83.02 tok/s（prompt 72/17/17 tok，promptMs 363/97/97，genMs 261/260/265），输出正常

| 后端 | load | round1（prompt 72 tok / gen 22 tok） | round2（prompt 17 tok / gen 22 tok） | round3（gen 22 tok） |
| --- | ---: | --- | --- | --- |
| CPU | 774 ms | prompt 773 ms，gen 378 ms（58.20 tok/s） | prompt 500 ms，gen 376 ms（58.51 tok/s） | gen 232 ms（60.34 tok/s） |
| GPU | 4352 ms（应用内 2896 ms） | prompt 469 ms，gen 228 ms（96.49 tok/s） | prompt 96 ms，gen 259 ms（84.94 tok/s） | gen 268 ms（82.09 tok/s） |

### 3. LiteRT 2.5.0 + `litert-gpu`（CompiledModel GPU）

- 依赖：`com.google.ai.edge.litert:litert:2.5.0` + `litert-gpu:2.5.0`（原生库 `libLiteRt.so`、`liblitert_jni.so`、`libLiteRtClGlAccelerator.so`）；legacy `org.tensorflow.lite.Interpreter` 兼容保留
- 新增 `LiteRtGpuSession`：`CompiledModel.Options(Accelerator.GPU, Accelerator.CPU)` + `GpuOptions(backend = OPENCL)`；`isNonCpuFullyAccelerated()` 生成运行标签「GPU（OpenCL 全加速）」/「GPU（OpenCL，部分节点回退 CPU）」
- 三个引擎 `TfliteEngine` / `TfliteDetectionEngine` / `TfliteSegmentationEngine`：load 先用 legacy Interpreter 完成契约校验，再在 `preferGpu` 时创建 GPU 会话，失败则关闭 GPU 会话继续 CPU 路径并标注「（GPU 不可用回退）」；解码分支 GPU 用 `writeFloat/writeInt8` + `model.run` + `readFloat`
- UI：图像分类（仅 TFLite 模型）、目标检测、图像分割三页新增「GPU 加速（OpenCL）」开关，持久化到 `fern_litert_prefs` 的 `gpu_enabled`；切换时重载当前模型
- 直接 `CompiledModel` 基准（上一轮，5 次推理）：

| 模型 | CPU load / median / runs | GPU load / median / runs | 加速 |
| --- | --- | --- | --- |
| `mobilenetv4.tflite` 1×224×224×3 FLOAT32 | 5 ms / 3 ms / `[3,3,3,3,3]` | 403 ms / 0 ms / `[0,0,1,0,0]` | <1 ms（65/65 节点） |
| `selfie_multiclass.tflite` 1×256×256×3 FLOAT32 | 4 ms / 99 ms / `[84,89,99,114,128]` | 762 ms / 4 ms / `[0,0,4,4,4]` | 约 25×（175/175 节点） |
| `efficientdet_lite0_detection.tflite` 1×320×320×3 UINT8 | 3 ms / 15 ms / `[15,15,15,15,15]` | 981 ms / 7 ms / `[7,7,8,7,7]` | 约 2.1×（266/267 节点，`fullyAccel=false`） |

- 页面引擎回归（最终 APK，`GpuPageVerificationInstrumentedTest`，预热 1 次 + 5 次中位数）：

| 页面 / 模型 | CPU load / median / runs | GPU load / median / runs | 结果一致性 |
| --- | --- | --- | --- |
| 分类 `mobilenetv4.tflite` | 13 ms / 9 ms / `[9,9,9,9,9]` | 443 ms / 1 ms / `[1,1,1,1,1]` | top1 均 `golden retriever`（0.664→0.659），全加速 |
| 分割 `selfie_multiclass.tflite` | 19 ms / 129 ms / `[129,129,128]` | 976 ms / 5 ms / `[5,5,5,5,5]` | 最大占比差 0.0008，mask 差异 64/65536 像素，全加速 |
| 检测 `efficientdet_lite0_detection.tflite` | 11 ms / 12 ms / `[11,11,12,12,12]` | 1079 ms / 7 ms / `[7,7,8,7,7]` | 最高分 `dog 0.852` 一致；GPU 候选框 18 vs CPU 21、次高 `frisbee` 0.078→0.094（1 节点回退 CPU + 浮点差异，未进一步修复） |

### 4. ExecuTorch QNN（Hexagon NPU）

- 依赖从 `org.pytorch:executorch-android-vulkan:1.5.1` 切换到 `org.pytorch:executorch-android-qnn:1.5.1`（含 `libexecutorch.so`（XNNPACK + QNN 后端）8.36 MiB 与 `libqnn_executorch_backend.so` 1.05 MiB）；两者共用同名 `libexecutorch.so`，无法同时打包，切换后不再包含 Vulkan Delegate
- 显式加入 `com.qualcomm.qti:qnn-runtime:2.43.0` 覆盖 ORT 1.29.0 默认传递的 2.42.0；升级后 ONNX QNN 回归通过（load 475 ms / infer 1 ms / top `golden retriever 0.849`）
- 导出端：
  - 下载官方 QAIRT/QNN SDK `2.43.0.260128`（`https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.43.0.260128/v2.43.0.260128.zip`，1.545 GB；HEAD 403，需 GET + 浏览器 UA + Referer）
  - Windows 版 `executorch` 缺少已编译的 `PyQnnManagerAdaptor`，改在 Linux Docker 容器（Snapdragon 工具链镜像）中用 Python 3.13 + `torch 2.11.0+cpu` + `torchvision 0.26.0+cpu` + `executorch==1.5.1` 导出；QNN Linux 工具额外需要 `libc++.so.1`、`libc++abi.so.1`、`libunwind.so.1`（解包 Debian 的 `libc++1-19`、`libc++abi1-19`、`libunwind-19` 到卷内，通过 `LD_LIBRARY_PATH` 加载）
  - `QnnConfig(soc_model="SM8750", backend="htp", compile_only=True)` + `build_executorch_binary(model, qnn_config, name, [sample], quant_dtype=None)` 导出 EfficientNetV2-S（随机权重，fp16，输入 1×3×384×384 float32）；`QnnPartitioner` 日志 612 个节点全部接受（`| True`）、0 个拒绝，110 个强制透传节点；产物 `efficientnet_v2_s_qnn_fp16.pte` 45,532,672 B
  - 兼容性：第一次运行时 APK 内还是 ORT 传递的 QNN 2.42.0，日志报 `QnnContextCustomProtocol expected magic number: 0x5678abcd but get: 0x2000000` / `Using newer context binary on old SDK` / err 5000；升级到 `qnn-runtime:2.43.0` 后成功
- 运行时日志确认：`Deserializing processed data using QnnContextCustomProtocol`、FastRPC 加载 `libQnnHtpV79Skel.so`（domain 3 / cdsp）、`Initialize Qnn backend parameters for Qnn executorch backend type 2`，随后推理成功
- `ExecuTorchEngine` 运行时标签：读取 `.pte` 前 64 KB，若含 `QnnBackend` 则标注 `ExecuTorch 1.5.1 · QNN（Hexagon NPU）`，否则 `ExecuTorch 1.5.1 · XNNPACK（CPU）`
- 真机数据（最终 APK）：

| 导出分区 | 精度 / 体积 | load | infer median | 5 次 runs | Top-1（随机权重） |
| --- | --- | ---: | ---: | --- | --- |
| QNN HTP（`efficientnet_v2_s_qnn_fp16.pte`） | fp16 / 45.5 MB | 6–7 ms | 7 ms | `[7,7,7,7,95]`（另一次 `[7,7,7,7,167]`） | `类别 #777 0.001` |
| XNNPACK（`efficientnet_v2_s_xnnpack_fp32.pte`） | fp32 / 85.2 MB | 11 ms | 100 ms | `[77,87,100,104,198]` | `类别 #777 0.001`（与 QNN 一致） |
| XNNPACK（内置 int8 模型） | int8 / 33.6 MB | 9–10 ms | 37 ms | `[35,36,37,37,103]` | `类别 #208 0.783` |

- 说明：QNN pte 与 XNNPACK fp32 pte 使用相同的随机权重（`torch.manual_seed(0)` + `efficientnet_v2_s(weights=None)`）导出，QNN 与 XNNPACK fp32 的 Top-1 一致（`类别 #777 0.001`），可佐证 QNN 分区输出数值未跑偏；QNN 与 int8 模型不是同一份权重，只比较耗时与体积
- 使用方式：应用内「图像分类」页导入符合 `1×3×384×384 float32 → 1000 类` 契约的 `.pte` 时会按文件头自动选择后端（QNN pte 走 NPU、XNNPACK pte 走 CPU），无需额外开关；当前未随应用分发 QNN pte，需用户用 QNN SDK 导出后导入
- 历史对照（上一轮 Vulkan AAR，已不再打包）：Vulkan fp32 load 13 ms / median 56 ms / runs `[55,56,56,56,432]`（首次 432 ms shader 编译），XNNPACK fp32 106 ms；QNN HTP 7 ms 明显更快且无需 shader 编译

### 5. MNN OpenCL

- `MnnEngine.load(..., preferOpenCl: Boolean = false)`：true 时 `backend_type="opencl"`、`thread_num=68`；`/proc/self/maps` 确认 OpenCL 运行映射 `libOpenCL.so=true`
- 数据（3 轮）：

| 后端 | load | round1 | round2 | round3 |
| --- | ---: | --- | --- | --- |
| CPU | 512 ms | prompt 35 tok / 95 ms，gen 20 tok / 178 ms（112.36 tok/s） | prompt 104 ms，gen 15 tok / 143 ms（104.90 tok/s） | prompt 107 ms，gen 14 tok / 130 ms（107.69 tok/s） |
| OpenCL | 793 ms | prompt 35 tok / 1206 ms（首次含 shader/权重上传），gen 23 tok / 525 ms（43.81 tok/s） | prompt 60 ms，gen 18 tok / 191 ms（94.24 tok/s） | prompt 60 ms，gen 24 tok / 263 ms（91.25 tok/s） |

- 结论：0.6B 小模型 OpenCL 稳态 decode 反而慢约 10%，默认保持 CPU，不新增 UI 开关

### 6. ncnn Vulkan

- 既有 `NcnnEngine` 已支持 `preferGpu`（默认 `true`，失败自动回退 CPU）；补充 512×512 大图测试（输出 2048×2048）

| 输入尺寸 | CPU load / median / runs | Vulkan load / median / runs | 后端 |
| --- | --- | --- | --- |
| 256×256（输出 1024×1024） | 35 ms / 1624 ms / `[1360,1624]` | 1180 ms / 1329 ms / `[1104,1329]` | Vulkan · Adreno (TM) 830 |
| 512×512（输出 2048×2048） | 39 ms / 6432 ms / `[6131,6432]` | 1280 ms / 4655 ms / `[4235,4655]` | Vulkan · Adreno (TM) 830 |

### 7. ONNX Runtime QNN（Hexagon NPU）

- 依赖：`com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0` + 显式 `com.qualcomm.qti:qnn-runtime:2.43.0`
- Manifest `uses-native-library`：`libcdsprpc.so` / `libadsprpc.so` / `libOpenCL.so` / `libvndksupport.so`（`required=false`）；`FernApp` 设置 `ADSP_LIBRARY_PATH`；`packaging.jniLibs.useLegacyPackaging = true`
- `OnnxExecutionBackend` 仅保留 `CPU("CPU")` 与 `QNN("QNN NPU")`：`QNN` 走 `SessionOptions.addQnn(mapOf("backend_type" to "htp"))`，失败自动回退 CPU；分类页「执行后端」为两枚胶囊「CPU / QNN NPU」，默认 CPU（2026-12-21 收尾，见下）
- 关键发现：
  - 静态 QDQ 图 `mobilenetv2-12-qdq-static.onnx` 真正进入 HTP：profiling `qnnRefs=6, cpuRefs=3`，日志出现 FastRPC 加载 `libQnnHtpV79Skel.so`
  - 动态 batch 模型（如 `mobilenet_v2_Opset17.onnx`）会被 QNN 静默回退 CPU（`qnnRefs=0`）
  - `onnxruntime-android-qnn` AAR 未内置 XNNPACK / NNAPI EP；此前 `AUTO` / `XNNPACK` / `NNAPI` 均会调用 `addXnnpack` / `addNnapi` 失败后回退 CPU（显示 `CPU（XNNPACK 回退）` / `CPU（NNAPI 回退）`），已从 UI 与枚举移除
- 最终 APK 回归（`benchmarkImageModels`，qnn-runtime 2.43.0，收敛前）：`ONNX[AUTO]` load 55 ms / infer 1 ms / CPU（XNNPACK 回退）；`ONNX[CPU]` 17 ms / 2 ms；`ONNX[XNNPACK]` 18 ms / 2 ms；`ONNX[NNAPI]` 19 ms / 2 ms；`ONNX[QNN]` 475 ms / 1 ms / `QNN HTP+CPU` / `golden retriever 0.849`
- 2026-12-21 多 EP 补齐可行性结论：官方 `onnxruntime-android:1.29.0`（标准包，含 XNNPACK / NNAPI，无 QNN）与 `onnxruntime-android-qnn:1.29.0`（含 CPU + QNN，无 XNNPACK / NNAPI）`classes.jar` 完全相同（141,135 B），且都提供同路径同 SONAME `jni/arm64-v8a/libonnxruntime.so`（标准版 32,120,992 B / 压缩 12,122,455 B，QNN 版 23,990,744 B / 压缩 9,049,268 B），不能在同一个 APK/进程共存；也没有官方组合 AAR 或独立 XNNPACK / NNAPI 插件库；自编合并包需 QNN SDK + NDK + ORT 源码长期维护，且 NNAPI 自 Android 15 起已废弃，不采用。因此枚举收敛为 `CPU` / `QNN`，旧持久化值 `AUTO` / `XNNPACK` / `NNAPI` 启动时迁移为 `CPU`（`parseStoredOnnxBackend`）
- 收敛后真机 UI 回归（RMX5010，2026-12-21，临时导入 `mobilenetv2-12-qdq-static.onnx`）：`CPU` 加载 51–62 ms、金毛照片 `golden retriever 80.5%`、推理 8 ms（预处理 12 ms）；`QNN NPU` 加载 422 ms 显示 `QNN HTP+CPU`；注入旧值 `XNNPACK` 重启后自动选中 `CPU` 并写回 `onnx_backend=CPU`

## 体积与依赖变化

- Debug APK：155,404,496 B（`7a27f3c` 实验前）→ 166,202,809 B（`6cb197b` 调研后）→ **173,145,378 B（本轮接入完成）**，本轮 +6,942,569 B（约 +6.6 MiB）
- arm64-v8a 原生库：40 个 → **54 个**；解压后 318.7 MiB / 压缩 124.7 MiB；其中 QNN 厂商库 19 个（181.2 MiB 解压 / 65.7 MiB 压缩，随 `qnn-runtime:2.43.0` 升级略增）
- 新增/变动：
  - 新增 12 个 GGUF Snapdragon 运行时 `.so` + `libfern_llama_sd.so`（`libfern_llama.so` 改名为 `libfern_llama_cpu.so`）
  - `org.pytorch:executorch-android-vulkan:1.5.1` → `org.pytorch:executorch-android-qnn:1.5.1`（新增 `libqnn_executorch_backend.so`）
  - 新增显式 `com.qualcomm.qti:qnn-runtime:2.43.0`（覆盖 ORT 传递的 2.42.0）
  - `com.google.ai.edge.litert:litert:2.5.0` + `litert-gpu:2.5.0` 保持不变
- 由于 `packaging.jniLibs.useLegacyPackaging = true`（QNN FastRPC 需要真实文件路径，Skel/Stub 需解压到 `nativeLibraryDir`），APK 内原生库均为压缩存储，但**设备安装后实际占用空间明显大于 APK 体积**
- 体积优化（动态特性模块、仅保留目标 HTP Skel、按需下发 GGUF/LLM 运行时库等）本轮未做，作为可选项后置

## 复现方式

- 应用内基准（模型放在 `/data/user/0/com.reserendipity.fern/files/bench/`，缺失项自动跳过）：

```powershell
adb -s dc57ebe3 shell am instrument -w `
  -e class com.reserendipity.fern.AccelBenchmarkInstrumentedTest#benchmarkImageModels `
  com.reserendipity.fern.test/androidx.test.runner.AndroidJUnitRunner
# 其他方法：benchmarkLitert2Gpu / benchmarkLitert2Cpu / benchmarkLitertLmGpu / benchmarkMnnOpenCl /
# benchmarkExecuTorchQnn / benchmarkExecuTorchXnnFp32 / benchmarkNcnn / benchmarkNcnnLarge /
# benchmarkGguf / benchmarkGgufOpenCl / benchmarkGgufHtp / benchmarkGgufGpu
adb -s dc57ebe3 shell am instrument -w `
  -e class com.reserendipity.fern.GpuPageVerificationInstrumentedTest `
  com.reserendipity.fern.test/androidx.test.runner.AndroidJUnitRunner
adb -s dc57ebe3 logcat -d | Select-String FERN_BENCH
```

- GGUF Snapdragon（产物推送到 `/data/local/tmp/llama.cpp`，模型放到 `/data/local/tmp/gguf/`）：

```sh
cd /data/local/tmp/llama.cpp
LD_LIBRARY_PATH=./lib ./bin/llama-bench -m /data/local/tmp/gguf/Qwen3-0.6B-Q4_K_M.gguf -p 64 -n 32 -r 3 -t 4 -ngl 0
LD_LIBRARY_PATH=./lib ./bin/llama-bench -m /data/local/tmp/gguf/Qwen3-0.6B-Q4_K_M.gguf -p 64 -n 32 -r 3 -t 4 -ngl 99 --device GPUOpenCL
LD_LIBRARY_PATH=./lib GGML_HEXAGON_DEVICES=HTP0 ./bin/llama-bench -m /data/local/tmp/gguf/Qwen3-0.6B-Q4_K_M.gguf -p 64 -n 32 -r 3 -t 4 -ngl 99 --device HTP0 --ubatch-size 1024
```

- ExecuTorch QNN 导出（Linux + QNN SDK 2.43.0.260128，`QNN_SDK_ROOT` 指向 `qairt/2.43.0.260128`，`LD_LIBRARY_PATH` 包含 QNN 的 `lib/x86_64-linux-clang` 与 libc++/libunwind 运行库）：

```python
import torch, torchvision
from executorch.backends.qualcomm.export_utils import QnnConfig, build_executorch_binary
model = torchvision.models.efficientnet_v2_s(weights=None).eval()
cfg = QnnConfig(soc_model="SM8750", build_folder="qnn_build", backend="htp", compile_only=True)
build_executorch_binary(model, cfg, "efficientnet_v2_s_qnn_fp16", [(torch.randn(1, 3, 384, 384),)], quant_dtype=None)
```

- 最后将 `.pte` 推送到真机应用私有目录 `files/bench/executorch/` 后运行 `benchmarkExecuTorchQnn`

## 页面 UI 人工验收（2026-12-19，RMX5010 真机）

- **目标检测**：导入 EfficientDet-Lite0 后页面默认显示「LiteRT 2.5.0 · CPU/XNNPACK」；打开「GPU 加速（OpenCL）」后变为「LiteRT 2.5.0 · GPU（OpenCL，部分节点回退 CPU）· 候选框 25 · 加载 867 ms」。
- **图像分割**：打开 GPU 开关后显示「LiteRT 2.5.0 · GPU（OpenCL 全加速）· 加载 779 ms」。
- **图像分类**：切换 mobilenetv4.tflite 时 GPU 开关生效显示「GPU（OpenCL 全加速）· 加载 344 ms」，关闭后回到「CPU/XNNPACK · 4 线程 · 加载 6 ms」；同一模型列表切到 QNN `.pte` 时显示「ExecuTorch 1.5.1 · QNN（Hexagon NPU）· 加载 13 ms」。
- **GGUF 对话**：默认后端显示「自动（当前 Hexagon NPU）」，切到 CPU 后标题变「GGUF · CPU」，再切回自动恢复「Hexagon NPU」。
- **LiteRT-LM 对话**：GPU 开关默认关（标题 CPU），打开后标题变「LiteRT-LM · GPU（OpenCL）· 4 线程 · max tokens 2048」；发送 `hi` 实际生成 13 tokens、92.2 tok/s（预填充 0.36 s）。
- 同步修正首页格式说明与模型目录中仍写「CPU/XNNPACK / CPU 对话推理」的过时文案。

## 适配性审计与降级回归（2026-12-19）

为避免把「在 RMX5010 上可用」等同于「所有安卓设备可用」，本轮对全部加速后端做了平台前提门控、失败回退与真机模拟回归，并且不做按单一机型裁剪 HTP 库的体积优化。

### 平台能力探测（`DeviceCapabilityDetector` / `DeviceCapability`）

- `SocVendor.fromHints` 只根据 SoC 相关线索（`Build.SOC_MANUFACTURER` / `SOC_MODEL` / `HARDWARE` / `BOARD` 与 `/proc/cpuinfo` 的 Hardware / model name）做保守分类，不用手机品牌推断芯片厂商。
- 新增能力字段：`socVendor`、`isArm64`、`supportsOpenCl`（`System.loadLibrary("OpenCL")` 探测，仅作前置提示）、`supportsVulkan`（系统声明 `FEATURE_VULKAN_HARDWARE_LEVEL` / `VERSION`）。
- 派生平台前提：`supportsQnnNpu = isArm64 && socVendor == QUALCOMM`；`supportsSnapdragonLlamaRuntime = isArm64 && socVendor == QUALCOMM`。
- 设置页新增「加速适配」卡片：显示 SoC 厂商 / arm64、OpenCL、Vulkan、GGUF / LiteRT / LiteRT-LM / ONNX / ExecuTorch 在该设备上的可用路径与降级行为。

### 各后端适配与降级策略

| 后端 | 平台前提 | 不满足 / 加载失败时的行为 |
| --- | --- | --- |
| GGUF Snapdragon 运行时 | Qualcomm arm64 | 非 Qualcomm 直接跳过 SD 运行时（不尝试加载 Adreno / Hexagon 库），`ggufBackendPlan` 对所有选项只返回 CPU 静态库；Qualcomm 上 AUTO 仍按 HTP0 → OpenCL → CPU 逐级尝试 |
| LiteRT 2.5 GPU（三页） | OpenCL 厂商库（尽力探测） | 未探测到 OpenCL 时 UI 提示；真正创建 GPU 会话失败由引擎捕获并回退 legacy CPU/XNNPACK，标签标注「GPU 不可用回退」 |
| LiteRT-LM GPU | OpenCL 厂商库（尽力探测） | GPU 初始化失败释放资源后用 CPU 重试，`actualBackend` 标「CPU（GPU 加载失败回退）」 |
| ONNX QNN | Qualcomm arm64 | 非 Qualcomm 时 `planOnnxAttempts(QNN)` 直接走 CPU，标签「CPU（非 Qualcomm 设备，QNN 不可用回退）」；Qualcomm 上 QNN EP 创建失败仍回退 CPU |
| ExecuTorch QNN `.pte` | Qualcomm arm64 + 匹配 HTP | 非 Qualcomm 在 `Module.load` 之前拒绝并给出中文提示（改用 XNNPACK 版 `.pte`）；Qualcomm 上加载失败会提示 context binary 与导出 SoC / HTP 绑定；XNNPACK `.pte` 不受影响 |
| LiteRT / ncnn GPU 通用 | OpenCL / Vulkan | 均保持原有失败回退 CPU；非目标平台不阻止用户尝试，但 UI 会提示未探测到 OpenCL |

### 真机降级回归（`AdaptabilityFallbackInstrumentedTest`，RMX5010，5 tests OK）

- 设备探测日志：`socVendor=QUALCOMM soc=QTI SM8750 hardware=qcom isArm64=true openCl=true vulkan=true qnn=true snapdragonLlama=true`。
- 注入「非 Qualcomm」策略（`LlamaEngine(snapdragonRuntimeAllowed=false)`）加载 Qwen3-0.6B GGUF：`backend=CPU native=CPU 静态`，未触发 Snapdragon 运行时。
- 模拟 LiteRT GPU 初始化失败（`TfliteEngine(null)` + `preferGpu=true`）：成功加载并显示 `LiteRT 2.5.0 · CPU/XNNPACK · 4 线程（GPU 不可用回退）`。
- 注入非 Qualcomm 策略 + 选择 ONNX QNN：加载成功并显示 `ONNX Runtime 1.29.0 · CPU（非 Qualcomm 设备，QNN 不可用回退） · 4 线程`。
- 非 Qualcomm 策略加载 QNN `.pte`：在原生加载前失败并提示 `仅支持 Qualcomm Snapdragon arm64 设备…请改用 XNNPACK 导出的 .pte`；同一策略下 XNNPACK int8 `.pte` 正常加载为 `ExecuTorch 1.5.1 · XNNPACK（CPU）`。

JVM 单测新增 `DeviceCapabilityTest` 9 项（SoC 厂商识别、arm64 + Qualcomm 平台前提、GGUF / ONNX / ExecuTorch 纯策略与提示文案），全量 62 项 0 失败。最终构建默认路径回归：`benchmarkExecuTorchQnn` OK（QNN 7 ms，`ExecuTorch 1.5.1 · QNN（Hexagon NPU）`），`benchmarkGgufHtp` OK（load 566 ms，HTP0 103.48 / 105.52 / 106.20 tok/s）；设置页「加速适配」卡片真机截图确认显示正常。

> 适配性边界：`QNN` context binary 与导出时的 SoC / HTP 架构绑定，本仓库验证的 SM8750 导出物不保证在其他骁龙机型上直接运行；`GGUF Snapdragon 运行时` 仅打包 arm64-v8a，非 Qualcomm 或非 arm64 设备无法使用其 OpenCL / HTP 路径。完整设备矩阵见 README「适配性矩阵与降级行为」。

## APK 体积优化（2026-12-19）

优化原则：只移除「确认不走的运行时路径」和「仅开发期工具」，保留全部跨设备加速库（各版本 QNN HTP Skel、ggml HTP v73–v85、Snapdragon OpenCL、LiteRT GPU 等）。

### 体积审计

- 优化前干净 Debug APK：**168,355,496 B（160.6 MiB）**；此前记录的 171,935,999 B 含约 3.6 MiB 增量打包空洞，删除旧 APK 后重新打包即可消除。
- 构成：原生库压缩后 130.75 MB（约 79%）、`classes*.dex` 37.03 MB、其余资源约 0.53 MB；54 个 arm64 `.so`。
- 最大单项是 `libQnnHtpPrepare.so`（80.09 MiB 未压缩 / 37.17 MiB 压缩）。

### 实验与结果

| 候选 | 结果 | 结论 |
| --- | --- | --- |
| 剔除 `libQnnHtpPrepare.so` | ExecuTorch QNN 仍 7 ms 走 HTP；但 ONNX QNN 从 `QNN HTP+CPU` 回退为 `CPU（QNN 回退）`（ONNX 图在线 prepare 需要） | ❌ 不可删除，保留 |
| 剔除 `libQnnGpu.so`（6.11 MiB / 2.25 MiB 压缩） | Fern 的 QNN 只接 HTP 与 CPU 回退，没有 QNN GPU 路径；回归 ONNX QNN `load=369 ms inferMedian=1 ms top=golden retriever 0.849`（`QNN HTP+CPU`），ExecuTorch QNN 7 ms（`QNN（Hexagon NPU）`） | ✅ 已排除 |
| 移除 `debugImplementation("androidx.compose.ui:ui-tooling")` | `classes*.dex` 37.03 → 34.50 MB（-2.53 MB）；Compose 运行时不受影响，应用启动与页面测试正常 | ✅ 已移除（需要本地布局预览时临时恢复） |
| 保留 QNN HTP V68/V69/V73/V75/V79/V81、ggml-htp v73/75/79/81/85 | 多档位 HTP 覆盖跨骁龙机型 | ✅ 全部保留 |

### 最终结果与回归

- 最终 Debug APK：**163,573,224 B（约 156.0 MiB）**，53 个 arm64 `.so`；相对干净基线减少 **4,782,272 B（-2.84%）**，相对优化前记录减少 **8,362,775 B（-4.86%）**。
- `testDebugUnitTest`：62 项 0 失败。
- `AdaptabilityFallbackInstrumentedTest`：5 项全过（日志同前）。
- `benchmarkExecuTorchQnn`：`load=8 ms inferMedian=7 ms`，`ExecuTorch 1.5.1 · QNN（Hexagon NPU）`。
- `benchmarkGgufHtp`：`load=666 ms`，三轮 **105.00 / 106.24 / 106.24 tok/s**（`backend=HTP0`）。
- `benchmarkImageModels`：ONNX QNN `load=369 ms inferMedian=1 ms`（`QNN HTP+CPU`，Top-1 0.849）；LiteRT 检测/分割/分类正常。
- `GpuPageVerificationInstrumentedTest`：3 项全过（LiteRT 三页 CPU/GPU 对比）；最终 APK 安装后启动 `MainActivity` 无崩溃。

### 后续可选

进一步显著缩减（把 `libQnnHtpPrepare.so` / QNN 运行时 / Snapdragon 运行时拆成「骁龙增强包」或动态特性模块按需下发）需要改发布链路（App Bundle / Play Feature Delivery 或独立增强包安装流程），本期未做；在不引入动态下发的条件下，继续保留 HTP 多档位库是适配性优先的合理取舍。

## 结论与建议

1. **已把收益最大的加速接入 APK**：GGUF → Hexagon HTP0（应用内 decode 约 2.2×，`llama-bench` 2.8× / prefill 10.9×）；ExecuTorch QNN → Hexagon NPU（同模型 fp32 14.3×，且模型体积减半）；LiteRT 2.5 CompiledModel GPU（页面分类 9×、分割 26×、检测 1.7×）；ONNX QNN（静态 QDQ 图 1 ms，界面可手动选 NPU，默认 AUTO 仍保守走 CPU）；LiteRT-LM GPU（decode +45–65%，代价是加载 2.9–4.3 s，对话页开关默认关）。
2. **默认值策略**：GGUF 默认 `自动`（HTP0 优先，失败回退 OpenCL/CPU）；LiteRT-LM 默认 CPU；LiteRT 三页默认 CPU/XNNPACK；MNN 保持 CPU 不暴露 UI；ncnn 维持 Vulkan 优先；ONNX 默认 AUTO（QNN 需手动选）。
3. **已知限制**：ExecuTorch QNN AAR 与 Vulkan AAR 互斥（同名 `libexecutorch.so`），切换后失去 Vulkan Delegate；QNN context binary 必须与 `qnn-runtime` 版本匹配（当前 2.43.0）；检测模型 GPU 路径 1 个节点回退 CPU 导致候选框数量与次高分数略有差异；ExecuTorch 当前仅支持 EfficientNetV2-S 分类契约，QNN 模型需外部导出后导入；MNN OpenCL 对 0.6B 模型无稳定收益。
4. **体积优化（本轮已完成安全部分）**：最终 Debug APK 约 156.0 MiB（163,573,224 B，较干净基线 -4.78 MB），移除了未使用的 `libQnnGpu.so` 与 Debug 期 `ui-tooling`，保留全部多档位 HTP Skel 与 `libQnnHtpPrepare.so`；进一步大幅缩减需要动态特性模块 / 骁龙增强包按需下发，后续单独立项。