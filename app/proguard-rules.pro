# Fern R8 / ProGuard 规则（release 构建启用 isMinifyEnabled + isShrinkResources）
#
# 说明：默认的 proguard-android-optimize.txt 已保留所有含 native 方法的类名与方法名
# （-keepclasseswithmembernames ... native <methods>），这里只补它覆盖不到的两类入口：
#   1) C++ 通过 GetObjectClass + GetMethodID 按名字回调的 Kotlin sink（engine 包）；
#   2) 各端侧推理运行时里由 JNI / 反射按类名查找的类。

# --- 1) JNI 声明与回调 sink（LlamaNative / LlamaNativeSd / MnnNative / NcnnNative / SdNative 及其 TokenSink / ProgressSink）---
-keep class com.reserendipity.fern.engine.** { *; }

# --- 2) 第三方推理运行时 ---
# LiteRT-LM（litertlm-android，Kotlin SDK + JNI，AAR 未自带 consumer 规则）
-keep class com.google.ai.edge.litertlm.** { *; }
# LiteRT（litert / litert-gpu：CompiledModel、TensorBuffer 等）
-keep class com.google.ai.edge.litert.** { *; }
# legacy TFLite Interpreter（LiteRT 2.5.0 兼容层）
-keep class org.tensorflow.lite.** { *; }
# ONNX Runtime Java API（JNI 入口为 native 方法，配合 AAR 自带的 telemetry 规则）
-keep class ai.onnxruntime.** { *; }
# sherpa-onnx Kotlin API（语音识别 / 合成 JNI）
-keep class com.k2fsa.sherpa.onnx.** { *; }
# ExecuTorch（AAR 已自带 consumer 规则，这里不重复声明）
#
# 注意：不要为「release 变体 androidTest」往这里加 testing 库 / kotlin stdlib 的 keep 规则。
# AGP 给 androidTest APK 的 R8 配置是 -applymapping + -keep class *（自身不混淆），但 app 的混淆类
# 对 test APK 是 library 输入，mapping 只改写了类名、没改写成员名，instrumented 会批量
# NoSuchMethodError；而 -keep class kotlin.** 会让 release APK 平白胖 ~4MB。
# 真机 instrumented 回归用 debug 变体（testBuildType 默认 debug）跑即可。