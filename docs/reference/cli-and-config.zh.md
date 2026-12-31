---
title: CLI、配置与路线图
description: 严格版本化 YAML 配置、CLI 工具入口、本地 CI 验证命令、公开演进路线图与 BibTeX 引用信息。
---

# CLI、配置与路线图

## 1. 严格版本化配置（`configs/`）

PostgreSQLCompany 采用 fail-closed 的 Pydantic v2 配置校验（`extra="forbid"`、`frozen=True`）：拼错键名、未知字段、明文 API Key 或已退役旧键都会直接报错并给出迁移提示，绝不静默退回默认值。

- **`configs/local.example.yaml`**：PostgreSQL 直连与 PgBouncer 池化 DSN、`5s`/`15s` 超时、CAS 对象目录、日志 Spool 目录及默认撤权策略（`strict_revoke`）；
- **`configs/llm.example.yaml`**：多厂商协议方言配置（`openai_responses`、`openai_chat`、`anthropic_messages`、`openai_embeddings`、`rerank`）、环境变量鉴权、Profile 能力声明、单企业预算硬上限与 Fallback 路由。

---

## 2. 内置 CLI 入口

### `pgcompany-db-upgrade`

PyPI 0.1.1 随包提供迁移脚本。此命令只管理**表结构**，不会安装 PostgreSQL、创建角色或启动服务。请先确认[数据库前置条件](../getting-started/quickstart.md)。使用仓库的默认 Compose 配置时：

```bash
pgcompany-db-upgrade heads --verbose  # 离线查看随包迁移版本
pgcompany-db-upgrade                 # 升级到随包最新版本
pgcompany-db-upgrade current         # 检查数据库当前版本
```

其他开发库可用 `PGCOMPANY_ALEMBIC_DSN` 设置管理员直连地址，或在 `--dsn` 和 `--config` 中**二选一**。后者读取本地 YAML 中的 `database.direct_dsn`。`downgrade -1` 会回退一次迁移，可能删除数据。

### `pgcompany-config-migrate`

无损迁移旧版 YAML 配置（如 `v1 -> v2`），原样保留配置值并拒绝静默丢弃未识别键：

```bash
# 仅预览精确的重命名差异，不改动磁盘文件
uv run pgcompany-config-migrate configs/my-legacy.yaml --dry-run

# 原地执行迁移
uv run pgcompany-config-migrate configs/my-legacy.yaml
```

### `pgcompany-llm-probe`

对指定模型 Profile 执行 4 步真实协议体检（连通性、工具调用、多轮 `tool_result` 与 Prompt Cache 遥测）。未显式传入 `--confirm-live` 时将以退出码 `2` 安全退出：

```bash
uv run pgcompany-llm-probe primary_reasoning \
  --config configs/llm.example.yaml \
  --confirm-live
```

### `pgcompany-create` {#pgcompany-create}

**仅 `main` 源码版，PyPI 0.1.1 不包含此命令。** 激活从源码安装的环境，或在仓库根目录给命令加上 `uv run` 前缀。[对应的 Python 接口](../guides/simulation-and-ops.md#create-company)是 `create_company()` 和 `run_company_simulation()`。默认标记为 `eval_holdout`，不得用于训练。

```bash
# 1. $0 极速轻企业合成（--json 便于脚本编排）
pgcompany-create --mode light --domain-pack knowledge_collab --json

# 2. 原子 tick-0 初始化（支持标量参数采样或严格 extra="forbid" YAML Spec）
pgcompany-create --mode bootstrap --domain-pack software_eng --actors 8 --days 5 --json
pgcompany-create --mode bootstrap --spec path/to/company_spec.yaml --json

# 3. $0 确定性虚拟时间模拟 + 冻结逻辑快照 + 置终态只读
pgcompany-create --mode simulate --domain-pack supply_chain --days 2 \
  --freeze-snapshot --snapshot-kind daily --mark-finished --json

# 4. 真实模型模拟（从源码安装 llm 可选依赖，须显式确认并设置预算上限；
#    未另传 --dsn/--config 时自动继承 --llm-config 中的 database.pooled_dsn）
pgcompany-create --mode simulate \
  --days 2 \
  --llm-config configs/llm.example.yaml \
  --env-file .env \
  --confirm-live \
  --max-usd 5.0 \
  --max-tokens 500000 \
  --log-dir .local-data/sim_logs \
  --freeze-snapshot --mark-finished --json
```

> **快照与终态语义说明**：`company_snapshots` 持久化的是 `snapshot_kind`（`tick_0` / `daily` / `pre_fork` / `manual`）；自定义 `--snapshot-label` 作为 CLI/Python 返回元数据回显，底层 `snapshot_kind` 默认落库为 `manual`。公司默认保持 `lifecycle_state='running'`，仅在显式传入 `--mark-finished`（`mark_finished=True`）时原子切换为只读终态 `'finished'`。

---

## 3. 本地开发与 CI 验证命令

贡献者可在本地运行与 GitHub Actions 完全同源的全部门禁：

```bash
# 快速门禁：ruff（含 S 安全规则）、mypy --strict（零 type: ignore）、11 条静态红线（R1–R11）与离线单测
uv run python scripts/ci_local.py fast

# 真机 PG 17 门禁：Alembic head -> base -> head（0 残留）、集成测试与黄金反事实套件
uv run python scripts/ci_local.py pg

# 10,000 文档同库混合检索压测
uv run python scripts/bench_retrieval.py --docs 10000

# 64 并发池化 UNLOGGED Overlay Rollout 压测
uv run python benchmarks/bench_overlay_rollout.py --rounds 5 --concurrency 64

# 本地预览本文档站
uv sync --extra docs --extra llm
uv run mkdocs serve
```

---

## 4. 版本对照与路线图 {#roadmap}

[PyPI 0.1.1](https://pypi.org/project/pgcompany/0.1.1/) 只包含上面前三个命令。标记为 `main` 的功能在该版本发布后才合入源码，为旧版 wheel 加装可选依赖并不能获得这些功能。

| 轨道 / 模块 | 当前状态 | 核心内容 |
|---|---|---|
| **共享核心：双时态权限、提交内核与 CAS** | **已实现** | 28 张核心表 + 12 张池化 `UNLOGGED` 叠加表（96 张叶子分区）、5 组触发器、五合一 ACID 提交、`current_epoch` Fencing、`tstzrange` GiST 排他、`O(1)` `observe()`、SHA-256 CAS、随包 `pgcompany-db-upgrade` CLI（`v0.1.1` 已上 PyPI） |
| **共享核心：行业包、检索与 SQL 验证** | **0.1.1** | `knowledge_collab`（14 工具）、`software_eng`（9 工具）、`supply_chain`（7 工具）、可见集 BM25 + `pgvector` HNSW、基底 `read_record_page()`、`EvidenceBundle`、`fork_company()`、三联 `SQLTaskVerifier` 与变异校准 |
| **路径 A：合成、诊断与池化 Overlay** | **已实现** | `quickstart_2min.py`、6 轴 LHS 程序化合成（`8.86 s` / 20 家公司）、`extract_rl_tasks_from_company()`、三行业 36 题五类诊断、8 槽 `UNLOGGED` Overlay（64 并发 `110.4 steps/s`） |
| **路径 B：多模型、虚拟时间、Director 与 Inspector** | **已实现** | `pgcompany[llm]`（纯 `httpx` 5 方言）、`LLMDecisionAdapter`、三层记忆、库外 zstd `log_segments`、`DiscreteEventScheduler`、三段式 `DecisionBarrier`、`bootstrap_company()`、`continue_company()`、受限 `Director`、双透镜 `Inspector` |
| **路径 A：OpenEnv / MCP 与轨迹** | **0.1.1** | HTTP/WS 和 MCP `2025-06-18`、`SplitTagFirewall`、`ToolShellRandomizer`、Parquet、RFT、DPO，以及供 `verl`、`TRL`、`OpenRLHF` 使用的训练清单 |
| **会话工具** | **`main`** | 基底和分支上的[可选检索与分页](../guides/rlvr-and-overlay.md#session-retrieval)、OpenEnv `POST /read_page` 和 WS `read_page`、MCP `env_read_page` |
| **出题与评测** | **`main`** | [四条出题路径](../guides/task-authoring-and-facets.md)、分离提问和求证视角、`QualityFacets`、断点续跑、[五字段成绩单与离线裁判校准](../guides/task-authoring-and-facets.md#scorecards) |
| **建企与体检** | **`main`** | `pgcompany-create`、`create_company()`、`run_company_simulation()` 和[五维体检报告](../guides/simulation-and-ops.md#health) |
| **数据导入** | **`main`** | 二进制批量复制、归档恢复与可续跑的语料导入 |
| **分布式扩容** | **规划中** | 双队列调度、前缀缓存网关与故障切换演练 |

---

## 5. 引用与开源协议

```bibtex
@software{postgresqlcompany2026,
  title   = {PostgreSQLCompany: A Bitemporal, Access-Controlled PostgreSQL 17 Kernel for Organization Simulation and Verifiable Agent Evaluation},
  author  = {PostgreSQLCompany Contributors},
  year    = {2026},
  url     = {https://github.com/sunbohit/PostgreSQLCompany},
  license = {Apache-2.0}
}
```

本项目基于 **Apache License 2.0** 开源。
