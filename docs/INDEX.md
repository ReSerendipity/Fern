# 文档索引（docs/INDEX）

> 最后核对：2027-01-01 ｜ 权威：`ReSerendipity/.github/governance/REPOSITORY_GUIDELINES.md`
> 本文件是 Fern `docs/` 下 tracked Markdown 的索引（当前 7 篇，不含本文件）。

## 一、仓根入口文档

| 文档 | 用途 | 状态 | 核对日期 |
|---|---|---|---|
| [`README.md`](../README.md) | 项目对外说明：能力、形态、用法、构建与真机实测 | 现行 | 2026-12-29 |
| [`ARCHITECTURE.md`](../ARCHITECTURE.md) | 架构、模块划分、引擎与构建链 | 现行 | 2026-12-29 |
| [`CHANGELOG.md`](../CHANGELOG.md) | Keep a Changelog 版本变更记录 | 现行 | 2026-12-29 |
| [`CONTRIBUTING.md`](../CONTRIBUTING.md) | 贡献指南 | 现行 | 2026-12-29 |
| [`CODE_OF_CONDUCT.md`](../CODE_OF_CONDUCT.md) | 行为准则 | 现行 | 2026-12-29 |
| [`SECURITY.md`](../SECURITY.md) | 安全漏洞披露渠道 | 现行 | 2026-12-29 |
| `AGENTS.md` / `local/**` | 编码代理契约与本地台账：**仅本地保留、不入库**（`.gitignore`） | 本地 | 2026-12-29 |

## 二、docs/ 顶层

| 文档 | 用途 | 状态 | 核对日期 |
|---|---|---|---|
| [`agent-contract.md`](agent-contract.md) | 公开契约（治理模板逐字节副本，供 fresh clone / CI / 云电脑兜底） | 现行 | 2026-12-29 |
| [`release-governance.md`](release-governance.md) | 发布 / 回滚规范（§10 公共条款的 Fern 本地化） | 现行 | 2026-12-29 |
| [`accelerator-benchmark.md`](accelerator-benchmark.md) | 多格式 GPU/NPU 加速后端实测与降级说明 | 现行 | 2026-12-29 |
| [`data-flow.md`](data-flow.md) | 逐模块数据流与引擎调用链（从根 README 拆出） | 现行 | 2026-12-29 |
| [`device-verification-log.md`](device-verification-log.md) | 真机实测、模型源下载校验与历史验证沿革（从根 README 拆出） | 历史 | 2026-12-29 |
| [`known-limitations.md`](known-limitations.md) | 各引擎契约与已知限制（从根 README 拆出） | 现行 | 2026-12-29 |
| [`execution/RELEASE_VERIFICATION.md`](execution/RELEASE_VERIFICATION.md) | §10.5 发布验证记录：发布链基线与首次发版复核清单（首版发布前为待填模板） | 现行 | 2027-01-01 |

## 三、展示图（B 类，依据真实源码绘制）

| 文件 | 图源 | 说明 |
|---|---|---|
| [`assets/readme-fern-1-overview-20261229-r1.svg`](assets/readme-fern-1-overview-20261229-r1.svg) | `ModelProbe.kt` / `ModelCatalog.kt` / `core/engine/` | 7 种格式 → 4 类离线任务总览 |
| [`assets/readme-fern-2-workflow-20261229-r1.svg`](assets/readme-fern-2-workflow-20261229-r1.svg) | `DownloadManager.kt` / `ModelStore.kt` / `EngineAdapter.kt` | 模型使用链路与内存守卫 |
