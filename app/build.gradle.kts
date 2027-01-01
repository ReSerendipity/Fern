import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("com.diffplug.spotless")
    id("io.gitlab.arturbosch.detekt")
}

spotless {
    kotlin {
        target("src/**/*.kt")
        // 第三方 sherpa-onnx Kotlin 桥接为上游拷贝，不参与本项目格式化
        targetExclude("src/main/java/com/k2fsa/**")
        ktlint("1.3.1")
    }
    kotlinGradle {
        target("*.gradle.kts")
        ktlint("1.3.1")
    }
}

detekt {
    buildUponDefaultConfig = true
    // 只检查本项目源码；src/main/java/com/k2fsa 是上游 sherpa-onnx Kotlin 桥接拷贝，不纳入
    source.setFrom(
        files(
            "src/main/java/com/reserendipity",
            "src/test/java",
            "src/androidTest/java",
        ),
    )
    config.setFrom(rootProject.file("config/detekt/detekt.yml"))
    baseline = rootProject.file("config/detekt/baseline.xml")
    parallel = true
}

// 发布签名来自仓库根目录的 keystore.properties（不入库，见 .gitignore）：
//   storeFile / storePassword / keyAlias / keyPassword
val keystorePropertiesFile = rootProject.file("keystore.properties")
val keystoreProperties = Properties().apply {
    if (keystorePropertiesFile.exists()) keystorePropertiesFile.inputStream().use { load(it) }
}
// 真机回归专用：-PfernUseDebugSigning=true 时 release 包改用 debug 签名，便于在已装 debug 版
// 的设备上覆盖安装（保留已装模型）验证 R8 压缩产物；正式发版不要带该参数。
val fernUseDebugSigning = (project.findProperty("fernUseDebugSigning") as String?) == "true"
// ASan 调试构建：./gradlew :app:assembleDebug -PfernAsan=true
// 仅给 Fern 自己的 JNI 目标启用 AddressSanitizer（CMake 中 FERN_ASAN），用于定位 JNI 越界/UAF/句柄生命周期问题
val fernAsan = (project.findProperty("fernAsan") as String?) == "true"

android {
    namespace = "com.reserendipity.fern"
    compileSdk = 36
    buildToolsVersion = "36.1.0"

    defaultConfig {
        applicationId = "com.reserendipity.fern"
        minSdk = 28
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"

        // 仪器化测试只在真机验证检测引擎/模型契约时使用（模型文件由 adb 预置，缺失时测试自动跳过）
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++17", "-fexceptions", "-frtti")
                arguments += listOf("-DANDROID_STL=c++_shared")
                if (fernAsan) {
                    arguments += listOf("-DFERN_ASAN=ON")
                }
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    lint {
        abortOnError = true
        checkReleaseBuilds = true
    }

    signingConfigs {
        if (keystorePropertiesFile.exists()) {
            create("release") {
                storeFile = rootProject.file(keystoreProperties.getProperty("storeFile"))
                storePassword = keystoreProperties.getProperty("storePassword")
                keyAlias = keystoreProperties.getProperty("keyAlias")
                keyPassword = keystoreProperties.getProperty("keyPassword")
            }
        }
    }

    sourceSets {
        getByName("main") {
            // ASan 调试构建额外打包 lib/arm64-v8a/wrap.sh（LD_PRELOAD 运行时），正常构建不包含
            if (fernAsan) {
                resources.srcDir("src/asan/resources")
            }
        }
    }

    buildTypes {
        release {
            // R8 压缩/混淆 + 资源压缩；JNI 回调与第三方推理运行时的 keep 规则见 proguard-rules.pro
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
            signingConfig = when {
                fernUseDebugSigning -> signingConfigs.getByName("debug")
                keystorePropertiesFile.exists() -> signingConfigs.getByName("release")
                else -> null // 无 keystore.properties 时产出未签名 APK（CI 只构建 debug）
            }
        }
    }

    packaging {
        jniLibs {
            // QNN HTP 的 Skel/Stub 需要真实文件路径（FASTrpc 把 Skel 推到 DSP），
            // 不能用 APK 内直读的 uncompressed 布局，因此提取 native 库到 lib 目录
            useLegacyPackaging = true
            // 体积优化：libQnnGpu.so 仅 QNN GPU 后端用；Fern 的 QNN 只接 HTP（ONNX QNN EP / ExecuTorch QNN）与 CPU 回退
            excludes += "**/libQnnGpu.so"
        }
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.20.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation(platform("androidx.compose:compose-bom:2025.04.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.navigation:navigation-compose:2.10.2")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    // LiteRT-LM：Google 官方端侧 LLM 运行时（.litertlm 模型）
    // 选 0.19.1 而非 0.21.0：后者 class 文件为 Java 25（major 69），AGP 8.10 的 D8 无法脱糖
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.21.0") {
        // SDK 声明 kotlin-reflect 2.4.0，与本项目 Kotlin 2.4.21 对齐，避免依赖图中的旧补丁版本
        exclude(group = "org.jetbrains.kotlin", module = "kotlin-reflect")
    }
    implementation("org.jetbrains.kotlin:kotlin-reflect:2.5.0")

    // LiteRT（原 TFLite）：Google 官方 .tflite 解释器（2.5.0：libLiteRt.so + litert-api；legacy Interpreter 兼容保留）
    implementation("com.google.ai.edge.litert:litert:2.5.0")
    // LiteRT GPU 加速器（OpenCL/OpenGL 原生库 libLiteRtClGlAccelerator.so）
    implementation("com.google.ai.edge.litert:litert-gpu:2.5.0")

    // ExecuTorch：PyTorch 官方端侧运行时（libexecutorch.so 内置 XNNPACK + QNN 后端，仅 arm64-v8a/x86_64）
    // 传递依赖 fbjni 0.7.0（libfbjni.so）、nativeloader 0.10.5（纯 jar）；1.5.1 的 class 为 Java 11
    // QNN AAR 携带 libqnn_executorch_backend.so，复用 APK 内经 qnn-runtime 打包的 QNN HTP 厂商库；与 Vulkan AAR 互斥（同名 libexecutorch.so）
    implementation("org.pytorch:executorch-android-qnn:1.7.0")

    // ONNX Runtime：微软官方 ONNX 推理运行时，QNN 版内置 QNN EP，并经 qnn-runtime 提供 HTP/GPU 厂商库
    implementation("com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0")
    // 显式升级 QNN 厂商库到 2.43.0，与 ExecuTorch QNN 导出所用 QAIRT 2.43 SDK 对齐（ORT 1.29.0 默认传递 2.42.0，无法加载 2.43 的 context binary）
    implementation("com.qualcomm.qti:qnn-runtime:2.53.0")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20231013")
    testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.11.0")

    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:runner:1.6.2")

    // 体积优化：Debug APK 不再打包 Compose 预览工具（ui-tooling，仅 Android Studio 布局预览需要），
    // 运行时不需要；需要本地预览时可临时恢复此行。
    // debugImplementation("androidx.compose.ui:ui-tooling")
}
