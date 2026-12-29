#requires -Version 7.0
<#
.SYNOPSIS
  从源码构建 sherpa-onnx Android JNI 库（libsherpa-onnx-jni.so，arm64-v8a）并安装到 app/src/main/jniLibs/arm64-v8a。

.DESCRIPTION
  Fern 的 ONNX 语音能力（ASR：SenseVoice；TTS：VITS）由自编译的 libsherpa-onnx-jni.so 提供。
  该库静态链接 sherpa-onnx-core、onnxruntime（arm64-v8a 静态库）、kaldi/fst 等依赖，strip 后约 25 MB。

  前置条件：
    1. third_party/sherpa-onnx 已克隆（浅克隆即可）。
    2. onnxruntime Android 静态库已解压到
         third_party/sherpa-onnx/build-android-arm64-v8a/1.28.2-static/{lib/libonnxruntime.a, include}
       （可用 -OnnxRuntimeStaticDir 指定其他位置）。
    3. CMake >= 3.24：sherpa-onnx 的 kaldifst 用到 $<LINK_LIBRARY:WHOLE_ARCHIVE>，SDK 自带 3.22.1 会配置失败；
       请安装 CMake >= 3.24 并通过 PATH 或 -CmakeExe 指定。注意安装路径不要含空格（toolchain 调 ninja 会失败）。
    4. Ninja：可通过 PATH 或 -NinjaExe 指定；默认从 ANDROID_HOME 下的 cmake/3.22.1/bin/ninja.exe 解析。
    5. Android NDK r27（27.0.12077973），从 ANDROID_HOME 或 -NdkDir 解析。
    6. sherpa-onnx 用 FetchContent 拉取 12 个依赖包，Windows 上 CMake 内置下载常因 schannel 拿到 0 字节文件。
       请用 Invoke-WebRequest 预先下载到 build 目录（脚本会检查并列出缺失项）。

.EXAMPLE
  pwsh -File scripts\build-sherpa-android.ps1
  pwsh -File scripts\build-sherpa-android.ps1 -Configure        # 先重新配置再编译
#>
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$NdkDir = '',
    [string]$CmakeExe = '',
    [string]$NinjaExe = '',
    [string]$JavaHome = '',
    [string]$OnnxRuntimeStaticDir = '',
    [int]$Jobs = 12,
    [switch]$Configure
)

$ErrorActionPreference = 'Stop'

# 工具链一律从环境变量 / PATH 解析，不写死个人机器路径（§14）
$androidSdk = $env:ANDROID_HOME
if (-not $androidSdk) { $androidSdk = $env:ANDROID_SDK_ROOT }
if (-not $androidSdk) { throw '缺少 ANDROID_HOME / ANDROID_SDK_ROOT，请设置或通过 -NdkDir / -NinjaExe 指定' }
if (-not $NdkDir) { $NdkDir = Join-Path $androidSdk 'ndk\27.0.12077973' }
if (-not $NinjaExe) { $NinjaExe = Join-Path $androidSdk 'cmake\3.22.1\bin\ninja.exe' }
if (-not $CmakeExe) {
    $cmakeCmd = Get-Command cmake -ErrorAction SilentlyContinue
    if ($cmakeCmd) { $CmakeExe = $cmakeCmd.Source } else { throw '找不到 cmake（>= 3.24），请加入 PATH 或通过 -CmakeExe 指定' }
}
if (-not $JavaHome) { $JavaHome = $env:JAVA_HOME }
if (-not $JavaHome) { throw '缺少 JAVA_HOME，请设置或通过 -JavaHome 指定' }

$sherpaSrc = Join-Path $RepoRoot 'third_party\sherpa-onnx'
$buildDir = Join-Path $RepoRoot 'third_party\sherpa-onnx-build\android-arm64-v8a'
if (-not $OnnxRuntimeStaticDir) {
    $OnnxRuntimeStaticDir = Join-Path $sherpaSrc 'build-android-arm64-v8a\1.28.2-static'
}
$ortLib = Join-Path $OnnxRuntimeStaticDir 'lib'
$ortInc = Join-Path $OnnxRuntimeStaticDir 'include'
$dstDir = Join-Path $RepoRoot 'app\src\main\jniLibs\arm64-v8a'
$dstSo = Join-Path $dstDir 'libsherpa-onnx-jni.so'

$expectedTarballs = @(
    'kaldi-native-fbank-1.24.0.tar.gz', 'kaldifst-1.9.2.tar.gz', 'kaldi-decoder-0.6.5.tar.gz',
    'kaldi-hmm-gmm-1.4.0.tar.gz', 'kaldi_native_io-1.23.2.tar.gz', 'openfst-1.8.5-2026-11-21.tar.gz',
    'simple-sentencepiece-0.7.tar.gz', 'utf8proc-2.12.0.tar.gz', 'json-3.12.0.tar.gz',
    'eigen-5.0.1.tar.gz', 'kissfft-febd4caeed32e33ad8b2e0bb5ea77542c40f18ec.zip', 'hclust-cpp-2026-02-25.tar.gz'
)

function Assert-File([string]$Path, [string]$What) {
    if (-not (Test-Path -LiteralPath $Path)) { throw "缺少 $What：$Path" }
}

Assert-File $sherpaSrc 'sherpa-onnx 源码目录'
Assert-File $CmakeExe 'CMake（>= 3.24）'
Assert-File $NinjaExe 'Ninja'
Assert-File (Join-Path $NdkDir 'build\cmake\android.toolchain.cmake') 'Android NDK toolchain'
Assert-File (Join-Path $ortLib 'libonnxruntime.a') 'onnxruntime 静态库'
Assert-File $ortInc 'onnxruntime 头文件目录'

if ($Configure -or -not (Test-Path -LiteralPath (Join-Path $buildDir 'build.ninja'))) {
    Write-Host '[1/3] CMake 配置 sherpa-onnx（arm64-v8a / Release / 静态链接 onnxruntime / 启用 JNI 与 TTS）'
    New-Item -ItemType Directory -Force -Path $buildDir | Out-Null
    $missing = $expectedTarballs | Where-Object { -not (Test-Path -LiteralPath (Join-Path $buildDir $_)) }
    if ($missing) {
        Write-Warning ("build 目录缺少 FetchContent 依赖包，CMake 可能会尝试自行下载（Windows 上可能失败）：`n  " + ($missing -join "`n  "))
    }

    $env:JAVA_HOME = $JavaHome
    $env:SHERPA_ONNXRUNTIME_LIB_DIR = $ortLib
    $env:SHERPA_ONNXRUNTIME_INCLUDE_DIR = $ortInc

    & $CmakeExe -S $sherpaSrc -B $buildDir -G Ninja `
        "-DCMAKE_TOOLCHAIN_FILE=$NdkDir\build\cmake\android.toolchain.cmake" `
        "-DCMAKE_MAKE_PROGRAM=$NinjaExe" `
        -DCMAKE_BUILD_TYPE=Release `
        -DBUILD_SHARED_LIBS=OFF `
        -DANDROID_ABI=arm64-v8a `
        -DANDROID_PLATFORM=android-28 `
        -DSHERPA_ONNX_ENABLE_PYTHON=OFF `
        -DSHERPA_ONNX_ENABLE_TESTS=OFF `
        -DSHERPA_ONNX_ENABLE_CHECK=OFF `
        -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF `
        -DSHERPA_ONNX_ENABLE_JNI=ON `
        -DSHERPA_ONNX_ENABLE_TTS=ON `
        -DSHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION=OFF `
        -DSHERPA_ONNX_ENABLE_BINARY=OFF `
        -DSHERPA_ONNX_ENABLE_C_API=OFF `
        -DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF `
        -DSHERPA_ONNX_LINK_LIBSTDCPP_STATICALLY=OFF `
        -DSHERPA_ONNX_USE_PRE_INSTALLED_ONNXRUNTIME_IF_AVAILABLE=ON
    if ($LASTEXITCODE -ne 0) { throw "CMake 配置失败（exit $LASTEXITCODE）" }
}

$env:JAVA_HOME = $JavaHome
$env:ANDROID_HOME = Split-Path -Parent (Split-Path -Parent $NdkDir)
$env:ANDROID_NDK = $NdkDir

Write-Host "[2/3] 编译 sherpa-onnx-jni（-j $Jobs）"
& $CmakeExe --build $buildDir --target sherpa-onnx-jni -j $Jobs
if ($LASTEXITCODE -ne 0) { throw "编译失败（exit $LASTEXITCODE）" }

$so = Join-Path $buildDir 'lib\libsherpa-onnx-jni.so'
Assert-File $so '构建产物 libsherpa-onnx-jni.so'

Write-Host '[3/3] 安装到 jniLibs 并 strip 调试符号'
New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
Copy-Item -LiteralPath $so -Destination $dstSo -Force
$strip = Join-Path $NdkDir 'toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-strip.exe'
if (Test-Path -LiteralPath $strip) {
    & $strip --strip-unneeded $dstSo
} else {
    Write-Warning "未找到 llvm-strip：$strip（未 strip 的 .so 约 860 MB，切勿直接打包）"
}
$item = Get-Item -LiteralPath $dstSo
Write-Host ("完成：{0}（{1:N1} MB）" -f $dstSo, ($item.Length / 1MB))
