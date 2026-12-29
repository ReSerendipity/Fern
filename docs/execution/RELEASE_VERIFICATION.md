# Fern 发布验证记录（§10.5）

> **状态（2026-12-29）：尚无正式 GitHub Release**（远端 tag 与 releases 均为空），本文为首次发布后的复核台账模板；下表在首次发版完成前不填「通过」，避免伪造验证结论。

## 发布链基线

- 触发：`.github/workflows/release.yml`（`push: tags: v*`，远端优先、tag 驱动）。
- 版本位：`app/build.gradle.kts` 的 `versionName` / `versionCode`；tag 名必须等于 `v` + `versionName`。
- 签名：`FERN_KEYSTORE_B64` / `FERN_KEYSTORE_PASSWORD` / `FERN_KEY_ALIAS` / `FERN_KEY_PASSWORD` 四个仓库 Secrets；材料备份按治理 §3 存私有仓。
- 资产：`fern-v<version>-release.apk`、`mapping.txt`、`lint-results-release.html`（如有）、`SHA256SUMS.txt`；Release 为 draft，人工审核后 published。
- 回滚与判定见 `docs/release-governance.md` §5。

## 发布记录

| 版本 / Tag | 发布日期 | CI Run | 资产与 SHA256SUMS | 真机覆盖安装回归 | 结论 |
|---|---|---|---|---|---|
| —（未发布） | — | — | — | — | 待首次发版填写 |

## 首次发版复核清单

1. `gh run list -R ReSerendipity/Fern` 确认 `Release` 作业绿。
2. `gh release view <tag> --json assets` 确认资产齐全且为 draft。
3. 下载资产执行 `sha256sum -c SHA256SUMS.txt` 通过。
4. 真机覆盖安装 release APK，验证对话与一次 MeloTTS 合成成功。
5. 人工审核无误后发布 Release。
