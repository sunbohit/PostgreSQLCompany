---
title: 命令行与版本
description: 核对发布版和源码版差异，使用四个命令行工具，区分数据库连接，并在调用付费模型前设置预算。
---

# 命令行与版本

**可选依赖只补充依赖库，不会升级功能。** 标为 `main` 的命令需要[从源码安装](../getting-started/quickstart.md#setup)。以下命令可以在已激活的环境中运行，也可以在仓库根目录加 `uv run` 前缀。

## 我需要哪个版本？ {#roadmap}

| 任务 | 可用版本 |
|---|---|
| 迁移数据库、生成公司、[验证一个回合](../getting-started/quickstart.md#python) | [PyPI 0.3.0](https://pypi.org/project/pgcompany/0.3.0/) 和 `main` |
| 运行隔离分支（`frozen_company` / `reactive_sim`）、接入 [OpenEnv 或 MCP](../guides/rlvr-and-overlay.md#clients)、导出 RFT / Step-DPO 训练数据 | 0.3.0 和 `main` |
| 合成 `rlvr_high_entropy` 高熵公司、反投机奖励整形或运行 `Work-Burst` 冲击与白盒故事审阅器 | 0.3.0 和 `main` |
| 使用 `pgcompany-create`、模拟高层接口、429 AIMD 韧性或[公司体检报告](../guides/simulation-and-ops.md#health) | 0.3.0 和 `main` |
| [在会话内检索、探索和分页](../guides/rlvr-and-overlay.md#session-retrieval)，读取分支上的改动 | 0.3.0 和 `main` |
| [生成评测任务](../guides/task-authoring-and-facets.md)、衡量可靠性、校准离线裁判 | 0.3.0 和 `main` |
| [导入文档、导出或恢复公司归档](../guides/import-and-restore.md) | 0.3.0 和 `main` |
| 运行演示、验收用例或基准脚本（含 `--breakdown`） | 需要对应版本的源码目录（`v0.3.0` / `main`），wheel 不包含脚本 |

两个版本都提供 Python 接口，不含网页控制台。发布记录见[更新日志](https://github.com/sunbohit/PostgreSQLCompany/blob/main/CHANGELOG.md)。本站 API 参考跟随 `main`。

??? note "如何选装依赖"
    - **基础库：** `pip install pgcompany==0.3.0`。`core` 不增加依赖。
    - **Parquet：** `pip install "pgcompany[env]==0.3.0"` 加装 `pyarrow`。基础库也能运行基于标准库的 OpenEnv 和 MCP 服务。
    - **模型：** `pip install "pgcompany[llm]==0.3.0"` 加装 `httpx`。使用 Entra ID 时另加 `azure-auth`。
    - **平台：** `platform` 加装 `httpx`、FastAPI 和 Uvicorn，不包含 `env` 的依赖。
    - **源码开发：** 使用 `uv sync --extra dev`。构建本站用 `uv sync --extra docs --extra llm`。

## 初始化数据库 {#pgcompany-db-upgrade}

`pgcompany-db-upgrade` 使用当前安装包里的迁移脚本。请先[准备 PostgreSQL 17、扩展和应用角色](../getting-started/quickstart.md#setup)。

```bash
pgcompany-db-upgrade heads --verbose
pgcompany-db-upgrade
pgcompany-db-upgrade current
```

`heads` 离线查看随包迁移版本。第二条命令将数据库升级到 `head`。`current` 读取数据库的实际版本。`downgrade` 必须指定目标版本，且**可能删除数据**。

| 连接 | 用途 |
|---|---|
| 管理员直连，本地端口 `5432` | 迁移命令使用 `PGCOMPANY_ALEMBIC_DSN`，或在 `--dsn` 和 `--config` 中**二选一**。后者读取 `database.direct_dsn`。 |
| 应用角色，本地端口 `6432` | 会话和 `pgcompany-create` 使用应用连接。`--config` 读取 `database.pooled_dsn`，本站的 Python 示例显式读取 `PGCOMPANY_POOLED_DSN`。 |

设置 `PGCOMPANY_ALEMBIC_DSN` 不会自动切换应用的目标库。运行演示脚本时，确保 `PGCOMPANY_POOLED_DSN` 和 `PGCOMPANY_DIRECT_DSN` 指向同一个开发库。

## 创建公司 {#pgcompany-create}

**`0.3.0` 与 `main` 均可用。** 以下三种模式任选其一（也可配合 `--resume --company-id` 断点续跑）。每条命令都会新建公司，不是对同一家公司依次执行三个步骤。默认分组都是 `eval_holdout`。

=== "快速合成"

    不推进时钟，直接合成可以使用的样本公司。只有这种模式支持 `--count`。

    ```bash
    uv run pgcompany-create --mode light --domain-pack knowledge_collab --count 2 --json
    ```

=== "初始化"

    创建初始状态。调度前可查看 `tick0_snapshot_id` 与 `tick0_commit_seq`。

    ```bash
    uv run pgcompany-create --mode bootstrap --domain-pack software_eng --actors 8 --days 5 --json
    ```

=== "模拟运转"

    创建并运行一家公司，最后记录快照，把公司置为只读终态。

    ```bash
    uv run pgcompany-create --mode simulate --domain-pack supply_chain --days 2 --freeze-snapshot --snapshot-kind daily --mark-finished --json
    ```

`bootstrap` 和 `simulate` 也接受经过校验的 YAML/JSON 规格文件 `--spec`。`--snapshot-kind` 和 `--snapshot-label` 都要求开启 `--freeze-snapshot`。前者会入库，默认 `manual`；后者出现在返回的摘要中。[查看对应的 Python 示例](../guides/simulation-and-ops.md#create-company)

## 迁移配置 {#pgcompany-config-migrate}

可从 [local.example.yaml](https://github.com/sunbohit/PostgreSQLCompany/blob/main/configs/local.example.yaml) 开始。未知或退役的键会被拒绝。迁移旧配置时，先预览差异，再另存新文件：

```bash
pgcompany-config-migrate my-legacy.yaml --dry-run
pgcompany-config-migrate my-legacy.yaml --output migrated.yaml
```

不指定 `--dry-run` 或 `--output` 时，命令会原地更新输入文件。

## 接入真实模型 {#live}

!!! warning "以下命令可能产生费用"
    本地演示不需要模型服务。协议测试和真实模型调用可能收费。下方的预算**按公司计算**，不是整个基准套件的总限额。

在版本控制之外准备 [llm.example.yaml](https://github.com/sunbohit/PostgreSQLCompany/blob/main/configs/llm.example.yaml) 的本地副本。下方示例称它为 `my-llm.yaml`。填写端点、部署、模型配置及环境变量引用，不要将密钥写入 YAML。示例的 `primary_reasoning` 指向 Azure，`actor_default` 是模拟时使用的角色。

### 检查模型配置 {#pgcompany-llm-probe}

`pgcompany-llm-probe` 依次检查连通性、工具调用、携带工具结果的后续对话以及缓存遥测。不加 `--confirm-live` 时拒绝发起真实请求。

```bash
uv run --extra llm pgcompany-llm-probe primary_reasoning --config my-llm.yaml --confirm-live
```

### 带预算运行

模拟时需要传入 `--llm-config`，显式确认调用，并将费用和 Token 上限**都设为正数**。若省略 `--dsn` 和 `--config`，模拟会使用 `--llm-config` 中的应用连接。

```bash
uv run --extra llm pgcompany-create --mode simulate --days 2 --llm-config my-llm.yaml --confirm-live --max-usd 5 --max-tokens 500000 --max-concurrency 12 --cached-token-weight 0.1 --json
```

若因限流熔断或进程崩溃中断，可传 `--resume --company-id <uuid>` 断点续跑（自动同步库内 `current_epoch` 并恢复 `in_flight` 事件）。真实模型模拟还支持 `--role-routing <selector>:<value>=<llm_role>`（可重复）、`--max-barrier-retries`、`--max-read-rounds`（默认 `4`）、`--max-cooldown-wait-s` 与 `--strict-raw-tokens`。

若要比较模型表现，请改用[诊断套件](../benchmarks.md#diagnostics)：

```bash
uv run --extra llm python benchmarks/cross_domain_model_diag.py --mode live-llm --config my-llm.yaml --profile primary_reasoning --confirm-live --max-usd 1
```

## 本地开发 {#local-ci}

在源码根目录运行：

```bash
uv run --extra dev python scripts/ci_local.py fast
uv run --extra docs --extra llm mkdocs build --strict
uv run --extra docs --extra llm mkdocs serve
```

PostgreSQL 检查（`uv run --extra dev python scripts/ci_local.py pg`）会**将数据库迁移回退到空库**，再重新升级。请只在隔离测试库中运行。单项复现命令见[基准实测](../benchmarks.md)。

??? info "研究引用与开源协议"
    引用时请注明实际评测的发布版或提交版本。项目采用 [Apache 2.0 协议](https://github.com/sunbohit/PostgreSQLCompany/blob/main/LICENSE)。

    ```bibtex
    @software{postgresqlcompany2026,
      title = {PostgreSQLCompany: A Bitemporal, Access-Controlled PostgreSQL 17 Kernel for Organization Simulation and Verifiable Agent Evaluation},
      author = {PostgreSQLCompany Contributors},
      year = {2026},
      url = {https://github.com/sunbohit/PostgreSQLCompany},
      license = {Apache-2.0}
    }
    ```
