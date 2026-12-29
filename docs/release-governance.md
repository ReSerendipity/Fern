# Fern 发布 / 回滚 规范（Release Governance）

> **来源与权威**：公共条款见 `ReSerendipity/.github` 的 `REPOSITORY_GUIDELINES.md` §10（发布 / 分发统一规范）。
> 本文件由 `governance/templates/RELEASE_GOVERNANCE_TEMPLATE.md` 本地化而来，只填 Fern 特有项，不重写或抵触 §10 公共条款。
> 遵循 [Semantic Versioning 2.0.0](https://semver.org/lang/zh-CN/) 与 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

---

## 0. 远端优先（根原则，不可改写）

发布链的构建、打包、扫描、上传、推送**全部在 GitHub Actions 远端完成**；本地只做三件事：改版本位、落 CHANGELOG、`git tag` + `git push`。本地不执行打包 / 镜像构建 / 发布上传。

- **tag 驱动**：`push: tags: v*` 触发发布链；禁止在本地产出交付物后手工上传充当发布。
- **产物必须可校验**：Release 资产附 `SHA256SUMS.txt` 防传输损坏；不使用 GPG 分离签名（2026-10-18 裁决撤掉）。

## 1. 版本号规范

- 遵循 **SemVer** `MAJOR.MINOR.PATCH`；预发布用 `-alpha.N` / `-beta.N` / `-rc.N`。
- **唯一权威版本位**：`app/build.gradle.kts` 的 `android.defaultConfig.versionName`（当前 `0.1.0`）与 `versionCode`（当前 `1`）。
- 必须同步的其它版本位：无（本仓没有 `gradle.properties` 版本字段、`config.yaml` 或 release-please 配置；`versionCode` 随每次正式发布单调递增，不复用）。
- 版本位漂移由发布前检查清单（§7）钉住；当前尚无独立版本一致性单测，首次发版时补 `scripts/check_version_consistency.py` 或等价 CI 门禁。
- 自动化方式：手动 tag（人工）。不使用 release-please。
- 预发布标签用途：`-alpha.N` 内部真机测试；`-beta.N` 封闭测试；`-rc.N` 发布候选。

## 2. CHANGELOG 管理

- 遵循 **Keep a Changelog**：`Added / Changed / Fixed / Deprecated / Removed / Security`。
- 每次合并 `main` 在 `[Unreleased]` 追加；type 映射 `feat→Added`、`fix→Fixed`、`refactor→Changed`。
- 发版时 `[Unreleased]` → `[VERSION] - YYYY-MM-DD`。

## 3. 发布流程（远端）

1. 确认 `[Unreleased]` 条目完整
2. 同步版本位（`app/build.gradle.kts` 的 `versionName` / `versionCode`，见 §1）
3. 本地打 tag 并推送：`git tag v<X.Y.Z>` → `git push origin v<X.Y.Z>`
4. 远端凭 tag 触发 `.github/workflows/release.yml`（tag 驱动，待首次发版前落地）构建产物
5. 远端建 **draft Release** 并挂资产 → 人工审核后 `published`
6. 盯到终态：`gh run list` 确认绿；红了当场修或 revert 止损

> 当前状态（2026-12-29）：仓库尚无 tag 与 Release；`android.yml` 仅覆盖 `verify` 作业（单测 / lint / Debug APK），`release.yml` 与发布验证产物 `docs/execution/RELEASE_VERIFICATION.md` 在首次正式发版前补齐，不在本批治理整改中凭空伪造发布记录。

## 4. 分发产物与完整性

| 产物 | 构建位置 | 标签 / 命名 | 完整性手段 |
|---|---|---|---|
| `app-release.apk`（arm64-v8a，R8 + release 签名） | **远端** | `v<X.Y.Z>` / `fern-v<X.Y.Z>-release.apk` | `SHA256SUMS.txt` |
| `mapping.txt` / `lint-results-release.html` | **远端** | 同 tag 的 Release 资产 | 随 `SHA256SUMS.txt` 一并校验 |

- 签名材料来自仓库所有者单独持有的 `keystore.properties` + `keystore/`，备份按 §3 存于私有备份仓，**不入库**。
- 本仓不分发容器镜像：§10.3 floating `latest`、§10.4 Trivy / provenance / sbom 条款不适用。
- **不使用 GPG 分离签名**（2026-10-18 裁决）。

## 5. 回滚

- **判定**（满足任一即触发）：release 包在真机无法安装 / 启动崩溃；核心引擎（GGUF / sherpa-onnx / LiteRT / ONNX / ncnn）不可恢复失败；R8 压缩引入阻断性功能回退；`SHA256SUMS.txt` 校验失败。
- **执行**：`git revert <bad-commit>`（保历史、可再 forward）；从上一版 tag 重跑远端发布链；不可变产物按上一版 tag 重推。
- **破坏性动作**：重指向 / 删除 tag、移动任何远端 ref → **须仓库所有者单独授权**。
- **回滚后验证**：`gh run list -R ReSerendipity/Fern` 确认 CI 绿；真机覆盖安装上一版 release 包并跑通一次对话与一次 TTS 合成。

## 6. SLA / 错误预算

- 本仓为端侧离线工具，**不适用在线服务可用性 SLA**（无服务端 / 无健康端点）；发布质量以 §7 清单 + 真机回归为准。

## 7. 发布前检查清单

- [ ] `app/build.gradle.kts` 版本位（`versionName` / `versionCode`）已同步且与 tag 一致
- [ ] `CHANGELOG.md` `[Unreleased]` 已改版本 + 日期
- [ ] `./gradlew :app:testDebugUnitTest --console=plain --no-daemon` 通过
- [ ] `./gradlew :app:lintDebug :app:assembleRelease --console=plain --no-daemon` 全绿
- [ ] Release 资产附 `SHA256SUMS.txt`，且 `sha256sum -c SHA256SUMS.txt` 通过
- [ ] 本地未产出任何发布交付物（全部远端构建）

---

## 差异点采集清单（已逐项替换）

| 占位符 | 本仓取值 |
|---|---|
| 版本位文件与字段 | `app/build.gradle.kts`：`android.defaultConfig.versionName` / `versionCode` |
| 其它需同步版本位 | 无 |
| 版本一致性校验入口 | 发布前检查清单（§7）；首次发版补独立校验脚本 |
| 自动化方式 | 手动 tag（人工） |
| 发布 workflow 文件名 | `.github/workflows/release.yml`（首次发版前落地） |
| 产物形态与标签规则 | `app-release.apk`（arm64-v8a）+ `v<X.Y.Z>` tag |
| 完整性手段 | `SHA256SUMS.txt` |
| 回滚判定阈值 | 见 §5（安装 / 启动 / 核心引擎 / R8 回退 / 校验失败） |
| 回滚后验证命令 | `gh run list -R ReSerendipity/Fern` + 真机覆盖安装回归 |
| 技术栈 | Kotlin + Compose / Android SDK 36 / NDK r27 / CMake 3.22.1 |
| 部署目标 | GitHub Releases（无服务端部署） |
