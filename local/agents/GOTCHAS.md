# GOTCHAS（坑点台账）

> 本文件由自进化协议维护：每次踩坑 / 修 bug 后追加到表尾，不删不改历史行。
> 路径优先 `local/agents/GOTCHAS.md`；不得写密钥 / token / 口令 / 连接串。

| # | 坑点标题 | 触发场景 | 现象/报错 | 正确做法 | 首次发现日期 |
|---|---|---|---|---|---|
| 1 | `android-actions/setup-android@v3` 安装已下线 `tools` 包 | CI 首次配置 Android SDK | exit 1，setup-android 失败 | 用 GitHub runner 预装的 `sdkmanager` 补装 platforms / build-tools / NDK / CMake | 2026-12-23 |
| 2 | CMake 链接 LFS 指针而非真实 `.so` / `.a` | `actions/checkout` 未开 LFS | CMake 链接失败或产物异常 | `actions/checkout` 设 `lfs: true` | 2026-12-23 |
| 3 | `sherpa-onnx` 的 kaldifst 需要 CMake ≥ 3.24 | 用 SDK 自带 CMake 3.22.1 配置 | `$<LINK_LIBRARY:WHOLE_ARCHIVE>` 配置失败 | `-CmakeExe` 指向便携版 CMake ≥ 3.24，安装路径不要含空格 | 2026-12-23 |
| 4 | Windows FetchContent 下载 0 字节依赖包 | `Invoke-WebRequest` 经 schannel 下载 | CMake 配置报缺失/空包 | 预先下载 12 个依赖包到 `third_party/sherpa-onnx-build/android-arm64-v8a` | 2026-12-23 |
| 5 | 模型切换 OOM | 未卸载旧模型就检查内存并加载新模型 | 应用崩溃 / 加载失败 | 先卸载旧模型，再检查内存门槛并自动重试 | 2026-12-21 |
| 6 | 治理新仓漏登记 + 元数据未配置 | 2026-12-18 创建 Fern 后 | 两个注册表脚本判红、无 ruleset、无平台开关 | 按 §5 入账 desired-state / §4，并配 `delete_branch_on_merge` / `allow_auto_merge` / rulesets | 2026-12-29 |
