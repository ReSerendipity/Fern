cmake_minimum_required(VERSION 3.22)
project(fern_llama CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# AddressSanitizer 调试开关（Gradle 传 -DFERN_ASAN=ON，见 README「ASan 调试构建」）：
# 只给 Fern 自己的 JNI 目标加检测，第三方 prebuilt 库不需要重编。
option(FERN_ASAN "Enable AddressSanitizer instrumentation for Fern JNI targets" OFF)
if(FERN_ASAN)
    # 打包 ASan 运行时：JNI 库以 DT_NEEDED 依赖 libclang_rt.asan-<abi>-android.so，需随 APK 一起分发
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" --print-resource-dir
        OUTPUT_VARIABLE FERN_CLANG_RESOURCE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(ANDROID_ABI STREQUAL "arm64-v8a")
        set(FERN_ASAN_ARCH "aarch64")
    else()
        set(FERN_ASAN_ARCH "${ANDROID_ABI}")
    endif()
    set(FERN_ASAN_RUNTIME
        "${FERN_CLANG_RESOURCE_DIR}/lib/linux/libclang_rt.asan-${FERN_ASAN_ARCH}-android.so")
    if(EXISTS "${FERN_ASAN_RUNTIME}")
        if(NOT TARGET fern_asan_runtime)
            add_custom_target(fern_asan_runtime ALL
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${FERN_ASAN_RUNTIME}"
                    "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/libclang_rt.asan-${FERN_ASAN_ARCH}-android.so"
                COMMENT "Copying ASan runtime for ${ANDROID_ABI}")
        endif()
    else()
        message(WARNING "FERN_ASAN: ASan runtime not found: ${FERN_ASAN_RUNTIME}")
    endif()
endif()
function(fern_enable_asan target_name)
    if(FERN_ASAN)
        target_compile_options(${target_name} PRIVATE -fsanitize=address -fno-omit-frame-pointer)
        target_link_options(${target_name} PRIVATE -fsanitize=address)
        if(TARGET fern_asan_runtime)
            add_dependencies(${target_name} fern_asan_runtime)
        endif()
    endif()
endfunction()

# AGP 给 debug 变体传 CMAKE_BUILD_TYPE=Debug，llama.cpp 会被 -O0 编译（真机实测只有 ~1.4 tok/s）。
# 这里强制打开优化（-g 仍保留；APK 打包阶段会 strip，不影响体积）。
add_compile_options($<$<CONFIG:Debug>:-O3> $<$<CONFIG:Debug>:-DNDEBUG>)
# 同一进程会同时加载静态 CPU 版与 Snapdragon 动态链接版 JNI 库，隐藏内部符号避免冲突
add_compile_options(-fvisibility=hidden $<$<COMPILE_LANGUAGE:CXX>:-fvisibility-inlines-hidden>)

set(FERN_JNI_LIBS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI})

# ---------------------------------------------------------------------------
# llama.cpp 以源码方式编入（静态库），仅保留推理核心，关掉测试/工具/服务端
# ---------------------------------------------------------------------------
set(LLAMA_BUILD_TESTS   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER  OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON  OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP     OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL       OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS   OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP         OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE      OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN         OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE         OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL     OFF CACHE BOOL "" FORCE)

add_subdirectory(
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/llama.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/llama.cpp
)

# ---------------------------------------------------------------------------
# Fern 的 GGUF JNI 桥接层
# ---------------------------------------------------------------------------
add_library(fern_llama_cpu SHARED llama_jni.cpp)
target_link_libraries(fern_llama_cpu PRIVATE llama ggml android log)
target_compile_options(fern_llama_cpu PRIVATE -O2 -fexceptions -frtti)
fern_enable_asan(fern_llama_cpu)

# Snapdragon 版 JNI：链接 Snapdragon 官方工具链构建的 libllama.so / libggml*.so
# 运行时可选择 CPU、OpenCL GPU（GPUOpenCL）或 Hexagon NPU（HTP0）
add_library(fern_llama_sd SHARED llama_jni.cpp)
target_include_directories(fern_llama_sd PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/llama.cpp/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/llama.cpp/ggml/include
)
target_compile_definitions(fern_llama_sd PRIVATE
    FERN_LLAMA_SNAPDRAGON=1
    FERN_JNI_PREFIX=Java_com_reserendipity_fern_engine_llama_sd_LlamaNativeSd_
)
target_compile_options(fern_llama_sd PRIVATE -O2 -fexceptions -frtti)
target_link_libraries(fern_llama_sd PRIVATE
    ${FERN_JNI_LIBS_DIR}/libllama.so
    ${FERN_JNI_LIBS_DIR}/libggml.so
    android
    log
)
target_link_options(fern_llama_sd PRIVATE "-Wl,-rpath-link,${FERN_JNI_LIBS_DIR}")
fern_enable_asan(fern_llama_sd)

# ---------------------------------------------------------------------------
# Fern 的 MNN JNI 桥接层（链接 MNN 3.6.2 官方 Android prebuilt libllm.so）
# 头文件：third_party/mnn/include；预编译 .so：app/src/main/jniLibs/arm64-v8a
# ---------------------------------------------------------------------------
set(FERN_MNN_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/mnn/include)

add_library(fern_mnn_jni SHARED mnn_jni.cpp)
target_include_directories(fern_mnn_jni PRIVATE ${FERN_MNN_INCLUDE})
target_compile_options(fern_mnn_jni PRIVATE -O2 -fexceptions -frtti)
target_link_libraries(fern_mnn_jni PRIVATE
    ${FERN_JNI_LIBS_DIR}/libllm.so
    ${FERN_JNI_LIBS_DIR}/libMNN.so
    ${FERN_JNI_LIBS_DIR}/libMNN_Express.so
    android
    log
)
target_link_options(fern_mnn_jni PRIVATE "-Wl,-rpath-link,${FERN_JNI_LIBS_DIR}")
fern_enable_asan(fern_mnn_jni)

# ---------------------------------------------------------------------------
# Fern 的 ncnn 图像超分 JNI 桥接层（静态链接 ncnn 20261020 官方 Android Vulkan prebuilt）
# 头文件与静态库：third_party/ncnn/include、third_party/ncnn/lib/<abi>
# ncnn 依赖 glslang 在内嵌运行时编译 Vulkan shader，静态库需与 glslang 一起链接
# ---------------------------------------------------------------------------
set(FERN_NCNN_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/ncnn)
set(FERN_NCNN_LIB_DIR ${FERN_NCNN_DIR}/lib/${ANDROID_ABI})

add_library(fern_ncnn_jni SHARED ncnn_jni.cpp)
target_include_directories(fern_ncnn_jni PRIVATE ${FERN_NCNN_DIR}/include)
target_compile_options(fern_ncnn_jni PRIVATE -O2 -fexceptions -frtti)
target_link_libraries(fern_ncnn_jni PRIVATE
    -Wl,--start-group
    ${FERN_NCNN_LIB_DIR}/libncnn.a
    ${FERN_NCNN_LIB_DIR}/libglslang.a
    ${FERN_NCNN_LIB_DIR}/libglslang-default-resource-limits.a
    ${FERN_NCNN_LIB_DIR}/libSPIRV.a
    ${FERN_NCNN_LIB_DIR}/libOSDependent.a
    ${FERN_NCNN_LIB_DIR}/libMachineIndependent.a
    ${FERN_NCNN_LIB_DIR}/libGenericCodeGen.a
    -Wl,--end-group
    -fopenmp -static-openmp
    android
    log
    jnigraphics
    dl
)
fern_enable_asan(fern_ncnn_jni)

# ---------------------------------------------------------------------------
# Fern 的内置文生图 JNI 桥接层（静态链接 stable-diffusion.cpp 0.4.7 源码快照 + 其 ggml）
# 头文件与静态库：third_party/stable-diffusion/include、third_party/stable-diffusion/lib/<abi>
# 仅 CPU 后端（armv8-a 基线指令集，任意 arm64-v8a 设备可用）；libstable_diffusion 因单文件
# 超过 GitHub 100 MiB 限制被拆成 01/02/03 三个分卷，链接时按组一起解析符号。
# ---------------------------------------------------------------------------
set(FERN_SD_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/stable-diffusion)
set(FERN_SD_LIB_DIR ${FERN_SD_DIR}/lib/${ANDROID_ABI})

add_library(fern_sd_jni SHARED sd_jni.cpp)
target_include_directories(fern_sd_jni PRIVATE ${FERN_SD_DIR}/include)
target_compile_options(fern_sd_jni PRIVATE -O2 -fexceptions -frtti)
target_link_options(fern_sd_jni PRIVATE
    "-Wl,--gc-sections"
    "-Wl,--exclude-libs,ALL"
)
target_link_libraries(fern_sd_jni PRIVATE
    -Wl,--start-group
    ${FERN_SD_LIB_DIR}/libstable_diffusion_01.a
    ${FERN_SD_LIB_DIR}/libstable_diffusion_02.a
    ${FERN_SD_LIB_DIR}/libstable_diffusion_03.a
    ${FERN_SD_LIB_DIR}/libggml.a
    ${FERN_SD_LIB_DIR}/libggml-base.a
    ${FERN_SD_LIB_DIR}/libggml-cpu.a
    -Wl,--end-group
    android
    log
)
fern_enable_asan(fern_sd_jni)