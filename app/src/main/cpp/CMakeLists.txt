cmake_minimum_required(VERSION 3.22)
project(fern_llama CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# AGP 给 debug 变体传 CMAKE_BUILD_TYPE=Debug，llama.cpp 会被 -O0 编译（真机实测只有 ~1.4 tok/s）。
# 这里强制打开优化（-g 仍保留；APK 打包阶段会 strip，不影响体积）。
add_compile_options($<$<CONFIG:Debug>:-O3> $<$<CONFIG:Debug>:-DNDEBUG>)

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
add_library(fern_llama SHARED llama_jni.cpp)
target_link_libraries(fern_llama PRIVATE llama ggml android log)
target_compile_options(fern_llama PRIVATE -O2 -fexceptions -frtti)

# ---------------------------------------------------------------------------
# Fern 的 MNN JNI 桥接层（链接 MNN 3.6.2 官方 Android prebuilt libllm.so）
# 头文件：third_party/mnn/include；预编译 .so：app/src/main/jniLibs/arm64-v8a
# ---------------------------------------------------------------------------
set(FERN_MNN_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/mnn/include)
set(FERN_JNI_LIBS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI})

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