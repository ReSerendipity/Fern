<#
.SYNOPSIS
  编译 Fern C++ 纯逻辑单元测试（fern_jni_utils_test.cpp）并在已连接的 Android 设备上执行。

.DESCRIPTION
  使用 Android NDK clang++ 交叉编译成 aarch64 原生可执行文件（不依赖 JNI/Android 运行时），
  通过 adb 推到 /data/local/tmp 执行并校验退出码。CI 或无设备环境可加 -CompileOnly 只验证编译。
#>
param(
    [switch]$CompileOnly,
    [switch]$SkipTidy,
    [string]$NdkPath = $env:ANDROID_NDK_HOME
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$testDir = Join-Path $repo 'app\src\test\cpp'
$src = Join-Path $testDir 'fern_jni_utils_test.cpp'
$outDir = Join-Path $repo 'app\build\native-tests'
$out = Join-Path $outDir 'fern_jni_utils_test'
$includeDir = Join-Path $repo 'app\src\main\cpp'

if ([string]::IsNullOrWhiteSpace($NdkPath)) {
    $roots = @()
    if ($env:ANDROID_HOME) { $roots += (Join-Path $env:ANDROID_HOME 'ndk') }
    if ($env:LOCALAPPDATA) { $roots += (Join-Path $env:LOCALAPPDATA 'Android\Sdk\ndk') }
    $candidates = foreach ($root in $roots) {
        if (Test-Path -LiteralPath $root) {
            Get-ChildItem -LiteralPath $root -Directory | Sort-Object Name -Descending
        }
    }
    $NdkPath = ($candidates | Select-Object -First 1).FullName
}
if (-not $NdkPath -or -not (Test-Path -LiteralPath $NdkPath)) {
    throw '未找到 Android NDK；请设置 ANDROID_NDK_HOME 或传入 -NdkPath。'
}

$prebuilt = Join-Path $NdkPath 'toolchains\llvm\prebuilt\windows-x86_64'
if (-not (Test-Path -LiteralPath $prebuilt)) {
    # 非 Windows 宿主：让 CI 使用 PATH 中的 NDK 工具链布局
    $prebuilt = Get-ChildItem -LiteralPath (Join-Path $NdkPath 'toolchains\llvm\prebuilt') -Directory | Select-Object -First 1 -ExpandProperty FullName
}
$clang = Join-Path $prebuilt 'bin\clang++.exe'
if (-not (Test-Path -LiteralPath $clang)) { $clang = Join-Path $prebuilt 'bin\clang++' }
$sysroot = Join-Path $prebuilt 'sysroot'

if (-not $SkipTidy) {
    $tidy = Join-Path $prebuilt 'bin\clang-tidy.exe'
    if (-not (Test-Path -LiteralPath $tidy)) { $tidy = Join-Path $prebuilt 'bin\clang-tidy' }
    if (-not (Test-Path -LiteralPath $tidy)) { throw "未找到 clang-tidy：$tidy" }
    Write-Host "Running clang-tidy with $tidy"
    Push-Location $repo
    try {
        & $tidy $src -- -std=c++17 --target=aarch64-linux-android28 "--sysroot=$sysroot" "-I$includeDir"
        $tidyCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($tidyCode -ne 0) { throw "clang-tidy failed ($tidyCode)" }
}

New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$clangArgs = @(
    '--target=aarch64-linux-android28',
    "--sysroot=$sysroot",
    '-std=c++17', '-O1', '-Wall', '-Wextra', '-Werror',
    "-I$includeDir", $src, '-o', $out
)
Write-Host "Compiling native tests with $clang"
& $clang @clangArgs
if ($LASTEXITCODE -ne 0) { throw "native test compile failed ($LASTEXITCODE)" }
Write-Host "Compiled: $out"

if ($CompileOnly) {
    Write-Host 'CompileOnly: skip running on device.'
    exit 0
}

$adb = $null
$candidates = @()
if ($env:LOCALAPPDATA) { $candidates += (Join-Path $env:LOCALAPPDATA 'Android\Sdk\platform-tools\adb.exe') }
$cmd = Get-Command adb -ErrorAction SilentlyContinue
if ($cmd) { $candidates += $cmd.Source }
$adb = $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
if (-not $adb) { throw '未找到 adb；无设备时可加 -CompileOnly。' }
$devices = & $adb devices | Select-String -Pattern '\tdevice$'
if (-not $devices) { throw '没有在线且已授权的 Android 设备；可加 -CompileOnly。' }

$remote = '/data/local/tmp/fern_jni_utils_test'
& $adb push $out $remote | Out-Null
& $adb shell chmod 755 $remote
try {
    & $adb shell $remote
    $code = $LASTEXITCODE
} finally {
    & $adb shell rm -f $remote | Out-Null
}
if ($code -ne 0) { throw "native tests failed on device ($code)" }
Write-Host 'Native tests passed on device.'
