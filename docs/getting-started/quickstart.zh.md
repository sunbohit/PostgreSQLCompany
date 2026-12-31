---
title: 运行演示
description: 在 PostgreSQL 17 上运行一笔模拟审批，或用 PyPI 安装包连接已有开发库。无需模型密钥。
---

# 第一次评测：完成一笔审批

员工能否查到受限文档、批准申请，同时不动其他记录？用脚本在 **PostgreSQL 17** 上跑一次就能看到结果。无需调用模型、配置密钥或接触生产数据。

## 选择安装方式 {#setup}

准备 **Python 3.12+** 和一个可丢弃的开发库。如果手头没有装好扩展的 PostgreSQL，建议用 Docker Compose v2 启动本地环境。

=== "Docker + uv"

    这条路径运行最新源码。请先[安装 uv](https://docs.astral.sh/uv/)。首次启动需要下载数据库镜像。

    ```bash
    git clone https://github.com/sunbohit/PostgreSQLCompany.git
    cd PostgreSQLCompany
    uv sync --python 3.12 --extra dev
    docker compose up -d --wait
    uv run pgcompany-db-upgrade
    uv run python examples/quickstart_2min.py
    ```

    Compose 会启动 ParadeDB 和 PgBouncer。接下来要跑 [Python 示例](#python)，请先保留这两个服务。

=== "Docker + pip"

    要复现发布版的演示，请先激活新的 Python 环境，再使用**同一版本的仓库和安装包**。

    ```bash
    git clone --branch v0.1.1 https://github.com/sunbohit/PostgreSQLCompany.git
    cd PostgreSQLCompany
    pip install pgcompany==0.1.1
    docker compose up -d --wait
    pgcompany-db-upgrade
    python examples/quickstart_2min.py
    ```

    如需运行最新源码 `main`，克隆时去掉 `--branch v0.1.1`，安装命令改为 `pip install -e ".[dev]"`。

=== "已有开发库"

    **无需克隆仓库。** [0.1.1 安装包](https://pypi.org/project/pgcompany/0.1.1/)包含 Python 库和迁移脚本，不包含数据库、Compose 文件和演示程序。

    1. 准备 `pg_search`、`vector`、`btree_gist`、`intarray` 扩展和 `pgcompany_app` 角色，参照[初始化脚本](https://github.com/sunbohit/PostgreSQLCompany/blob/v0.1.1/infra/postgres/init.sql)授予必要权限。
    2. 将 `PGCOMPANY_ALEMBIC_DSN` 设为这个开发库的**管理员直连地址**。另将 `PGCOMPANY_POOLED_DSN` 设为同一数据库的**应用角色连接地址**，供下方示例使用。
    3. 在新的 Python 环境里运行：

    ```bash
    pip install pgcompany==0.1.1
    pgcompany-db-upgrade heads
    pgcompany-db-upgrade
    pgcompany-db-upgrade current
    ```

    安装包的最新迁移版本和数据库当前版本应一致。无需运行仓库脚本，直接[用 Python 评测六道任务](#python)。

## 读懂演示输出 {#demo}

在[四人公司演示](https://github.com/sunbohit/PostgreSQLCompany/blob/main/examples/quickstart_2min.py)中，Helena 审批了一笔 **48,000 美元**的升级申请。重点看下面三行，数据库版本和耗时会因环境而异。

```text
ACL Hybrid Retrieval     : helena_saw_secret=True, maya_saw_secret=False
Triple SQL Verifier      : passed=True (score=1.0, collateral=0, policy=0)
Verifier Mutation Proof  : kill_rate=100% (all_discriminate=True)
```

<div class="pgc-flow" markdown>

1. **读权限** Helena 能搜到储备金文档，Maya 搜不到。
2. **写入结果** 审批已完成，没有额外改动，也没有违反策略。
3. **反例检验** 验证器识别了故意构造的错误结果。这里的 100% 不是模型准确率。

</div>

脚本默认清理演示公司。想保留它供后续检查，可加 `--keep`。首页的 [Meridian 预算对照](concepts.md)是另一组测试。

## 用 Python 评测六道任务 {#python}

**0.1.1 和 `main` 均可运行。** 将代码保存为 `first_run.py`。在已激活的 Python 环境中运行 `python first_run.py`，或在源码目录运行 `uv run python first_run.py`。与上面的演示不同，这段代码会**保留**生成的公司。

```python
import os

from psycopg_pool import ConnectionPool
from pgcompany import env_adapters as env
from pgcompany.contracts import DatabaseConfig

dsn = os.environ.get("PGCOMPANY_POOLED_DSN", DatabaseConfig().pooled_dsn)
with ConnectionPool(dsn) as pool:
    config = env.ProceduralSynthesisConfig(split_tag="eval_holdout")
    with pool.connection() as conn:
        (company,) = env.synthesize_light_companies(conn, config)

    batch = env.build_counterfactual_tasks_for_company(company)
    report = env.evaluate_tasks_sync(
        pool.connection, batch.tasks,
        env.GoldenStubRunner(), model_label="reference",
    )
    print(report.overall_passed_runs, report.overall_valid_runs)
```

预期输出 **`6 6`**：六题通过，六题有效。`GoldenStubRunner` 回放参考动作，验证评测流程能否跑通。换成自己的执行器时，只给模型题目、可见信息和工具，**不要提供参考动作**。这家公司的标签是 `eval_holdout`，请勿用于训练。

## 遇到问题时

| 现象 | 先检查这里 |
|---|---|
| 无法连接数据库 | 在源码目录运行 `docker compose ps`。迁移默认直连 `5432`，应用默认走连接池 `6432`。 |
| 缺少扩展或角色 | 核对[数据库初始化脚本](https://github.com/sunbohit/PostgreSQLCompany/blob/main/infra/postgres/init.sql)。迁移命令不会安装服务端扩展或创建登录角色。 |
| 找不到演示脚本 | 切到仓库根目录。只装了 wheel 时，请运行上面的 Python 示例。 |
| 找不到 `pgcompany-create` | 该命令需要[源码版 `main`](../reference/cli-and-config.md#pgcompany-create)。给 0.1.1 加装可选依赖无效。 |

用完自己启动的本地环境后，可运行 `docker compose stop` 停止服务，数据卷会保留。

**下一步：** [理解失败原因](concepts.md) · [隔离多次尝试](../guides/rlvr-and-overlay.md) · [设置预算并接入模型](../reference/cli-and-config.md#live)
