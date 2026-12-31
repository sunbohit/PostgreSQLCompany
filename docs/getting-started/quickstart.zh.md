---
title: 两分钟上手
description: 使用 Docker Compose 一键拉起 PostgreSQL 17，在 0.35 秒内、零 API Key 完成权限混合检索、Agent 受约束读写与确定性 SQL 验卷。
---

# 两分钟上手（无需任何 API Key）

在模拟公司中验证读取权限，再执行一次受约束的写入。演示使用脚本动作和真实 PostgreSQL 数据库，不调用模型。下方样例耗时不含安装和数据库启动。

## 环境要求

- **Python 3.12+**（内置 PEP 561 `py.typed`，原生支持下游 `mypy --strict`）
- **PostgreSQL 17**（含 ParadeDB `pg_search`、`vector` 即 `pgvector`、`btree_gist`、`intarray`），或用 **Docker Compose v2** 启动仓库提供的本地服务
- **`pip`** 或 **[`uv`](https://docs.astral.sh/uv/)**

## 1. 安装并初始化 PostgreSQL 17

=== "pip — PyPI v0.1.1（无需 git clone）"

    已有开发数据库时可直接安装 [PyPI 0.1.1](https://pypi.org/project/pgcompany/0.1.1/)。wheel 提供 Python 库和迁移脚本，**不包含数据库、Compose 文件、演示或基准脚本**。如需运行第 2 节演示，请选择源码安装。

    先配置扩展以及 `pgcompany_app` 角色及其权限，参见[本地初始化 SQL](https://github.com/sunbohit/PostgreSQLCompany/blob/main/infra/postgres/init.sql)。用 `PGCOMPANY_ALEMBIC_DSN` 指定目标数据库的管理员直连地址，不要使用 PgBouncer 应用连接。

    ```bash
    # 极简确定性核心（零 LLM / Web / Parquet 依赖）
    pip install pgcompany==0.1.1
    pgcompany-db-upgrade

    # 可选：加装路径 A RLVR 离线 Parquet 数据工厂（RFT / DPO / RLVR Manifest）
    pip install "pgcompany[env]==0.1.1"

    # 可选：加装零厂商 SDK 多模型传输层（仅依赖 httpx）
    pip install "pgcompany[llm]==0.1.1"
    ```

=== "源码 + Docker PG 17（uv）"

    如需使用仓库自带的 `docker-compose.yml`、演示脚本与基准压测套件：

    ```bash
    git clone https://github.com/sunbohit/PostgreSQLCompany.git
    cd PostgreSQLCompany

    uv sync --python 3.12 --extra dev
    docker compose up -d --wait
    uv run pgcompany-db-upgrade
    ```

=== "源码安装（pip）"

    ```bash
    git clone https://github.com/sunbohit/PostgreSQLCompany.git
    cd PostgreSQLCompany

    python -m venv .venv
    # Linux/macOS: source .venv/bin/activate
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    docker compose up -d --wait
    pgcompany-db-upgrade
    ```

!!! tip "随包数据库迁移与 Docker Compose"
    `pgcompany-db-upgrade` 直接读取 wheel 内置迁移目录（`pgcompany/_migrations/`），支持 `upgrade`、`downgrade`、`current`、`heads` 与 `--dsn` / `--config` 参数。本地通过 `docker-compose.yml` 拉起时，PostgreSQL 17（ParadeDB + `pgvector` + `btree_gist` + `intarray`）会挂在事务池化模式 **PgBouncer** 之后，并在角色层写死 `idle_in_transaction_session_timeout = '5s'` 与 `statement_timeout = '15s'`。

## 2. 运行端到端演示与跨行业诊断

从源码安装后，在仓库根目录运行。已激活 `pip` 环境时省略 `uv run`。本演示比较 Helena 和 Maya 对储备金文档的可见性，然后审批一笔 48,000 美元的升级申请。它与 [Maya/Priya 撤权实验](concepts.md)是两个不同案例。

```bash
# 1. 真机 PG 17 端到端演示：建 4 人公司、跑权限混合检索、执行 Agent 受约束读写、
#    三联 SQL 验卷并执行变异校准（~0.35s，$0）
uv run python examples/quickstart_2min.py

# 2. 跨三行业 36 题五类失败诊断基准（$0 离线套件自校）
uv run python benchmarks/cross_domain_model_diag.py
```

`examples/quickstart_2min.py` 的一次实际输出（数据库版本和耗时可能不同）：

```text
=== PostgreSQLCompany 2-Minute Core Quickstart ===
Built-in DomainPacks     : knowledge_collab, software_eng, supply_chain
PostgreSQL Version Num   : 170012
ACL Hybrid Retrieval     : helena_saw_secret=True, maya_saw_secret=False
Triple SQL Verifier      : passed=True (score=1.0, collateral=0, policy=0)
Verifier Mutation Proof  : kill_rate=100% (all_discriminate=True)
Elapsed Time             : 0.346s
```

---

## 3. 极简 Python API（100% 公开接口）

一键合成模拟公司、通过 `LocalEnvSession` 执行回合（模型思考期间不持有任何数据库连接），并以 `READ ONLY` SQL 验卷：

```python
import asyncio
from psycopg_pool import ConnectionPool

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts import load_config
from pgcompany.env_adapters import (
    ProceduralSynthesisConfig,
    build_counterfactual_tasks_for_company,
    synthesize_light_companies,
)
from pgcompany.evaluation import SQLTaskVerifier


async def main() -> None:
    cfg = load_config("configs/local.example.yaml")
    with ConnectionPool(cfg.database.pooled_dsn, min_size=1, max_size=4) as pool:
        with pool.connection() as conn:
            (company,) = synthesize_light_companies(
                conn, ProceduralSynthesisConfig(count=1, root_seed="quickstart-demo")
            )

        write_task = next(
            t
            for t in build_counterfactual_tasks_for_company(company).tasks
            if t.failure_focus == "constrained_write"
        )

        async with LocalEnvSession(pool.connection, verifier=SQLTaskVerifier()) as session:
            obs = await session.reset(write_task.contract.anchor)  # (1)!
            for action in write_task.golden_actions:  # (2)!
                await session.step(action)
            result = await session.verify(write_task.contract)
            assert result.overall_passed is True
            assert result.collateral_damage == () and result.policy_violations == ()


asyncio.run(main())
```

1. `reset()` 用短只读事务构造 `ObservationEnvelope`，随即把连接归还给连接池。
2. 将此处替换为你的 LLM Harness、ReAct 循环或 RL 策略输出 `ActionProposal`。

### 同库混合检索、定位分页读取与 `EvidenceBundle`

下例复用上方 `main()` 中的 `company` 和 `conn`，请缩进放在 `with pool.connection() as conn:` 内、合成公司之后。智能体执行期间的可选工具见 [`main` 会话检索](../guides/rlvr-and-overlay.md#session-retrieval)。

```python
from pgcompany.contracts.retrieval import CharSpan, RetrievalQuery
from pgcompany.retrieval import PgHybridRetriever, build_evidence_bundle, read_record_page

a = company.anchors
retriever = PgHybridRetriever()
res = retriever.search(
    conn,
    RetrievalQuery(
        company_id=company.company_id,
        principal_id=a.approver_id,
        snapshot_seq=a.early_seq,
        as_of=a.t_early,
        query_text=a.temporal_topic,
        limit=10,
    ),
)

# 精确字符偏移定位读取（诚实回传 read_scope='full' 或 'partial(start..end/total)'）
page = read_record_page(
    conn,
    company_id=company.company_id,
    principal_id=a.approver_id,
    entity_id=a.temporal_entity_id,
    snapshot_seq=a.early_seq,
    as_of=a.t_early,
    at=CharSpan(0, 200),
    clamp_end=True,
)

# 在单次 REPEATABLE READ READ ONLY 快照内冻结内容哈希绑定的证据包
bundle = build_evidence_bundle(
    conn,
    company_id=company.company_id,
    principal_id=a.approver_id,
    snapshot_seq=a.early_seq,
    as_of=a.t_early,
    seed_pages=(page,),
)
assert bundle.verify_integrity() is True
```

---

## 4. 按需选择安装 Extras

`pyproject.toml` 严格隔离了各层依赖，确保轻量沙盒与 RL 训练栈绝不会被重型 Web/HTTP 框架绑架：

| Extra | 安装命令 | 新增依赖 | 适用场景 |
|---|---|---|---|
| `core` | `pip install pgcompany` | 基础依赖，不含 HTTP SDK 和 Parquet | 确定性内核、3 套行业包、混合检索、三联 SQL 验证、`pgcompany-db-upgrade`、纯标准库 OpenEnv/MCP 服务 |
| `env` | `pip install "pgcompany[env]"` | 仅 `pyarrow`（`0` HTTP/Web 框架） | 完整路径 A RLVR 栈：程序化合成、池化 `UNLOGGED` Overlay、`ToolShellRandomizer`、Parquet RFT/DPO 数据工厂 |
| `llm` | `pip install "pgcompany[llm]"` | 仅 `httpx`（零厂商 SDK） | 多厂商大模型直连驱动（`openai_responses`、`openai_chat`、`anthropic_messages`、嵌入与重排） |
| `platform` | `pip install "pgcompany[platform]"` | `httpx`、`fastapi`、`uvicorn` | 多主体仿真、Director 和 Inspector，不含网页控制台 |
| `docs` | `uv sync --extra docs --extra llm` | MkDocs Material 插件与 `jieba` | 本地预览文档站（`uv run mkdocs serve`） |

---

## 5. 可选：真机大模型协议体检与实测

在源码目录中安装 `llm` 可选依赖。在示例配置的本地副本中设置实际服务地址、部署名和环境变量名。示例 `primary_reasoning` 指向 Azure，不是 OpenAI 公共端点。使用 Entra ID 时还需安装 `azure-auth`。这些命令可能产生模型费用。

`pgcompany[llm]` 强制拒绝明文 API Key（仅接受环境变量引用）。不带 `--confirm-live` 运行探活 CLI 会以退出码 `2` 安全退出，防止误扣费用：

```bash
uv sync --python 3.12 --extra llm

# 在终端环境变量中配置 Key（如 OPENAI_API_KEY / AZURE_OPENAI_API_KEY / ANTHROPIC_API_KEY）
uv run pgcompany-llm-probe primary_reasoning \
  --config configs/llm.example.yaml \
  --confirm-live
```

用自己的模型运行三行业 36 题。预算上限按**每家公司**计算，不是整轮实验的总额：

```bash
uv run python benchmarks/cross_domain_model_diag.py \
  --mode live-llm --confirm-live \
  --config configs/llm.example.yaml \
  --profile primary_reasoning \
  --max-usd 1.0
```
