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