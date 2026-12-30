---
title: 两分钟上手
description: 使用 Docker Compose 一键拉起 PostgreSQL 17，在 0.35 秒内、零 API Key 完成权限混合检索、Agent 受约束读写与确定性 SQL 验卷。
---

# 两分钟上手（无需任何 API Key）

在本地 PostgreSQL 17 中完整跑起一家模拟公司，验证权限隔离的混合检索、执行一次受约束的 Agent 写入，并用只读 SQL 完成终态与附带损伤验卷——全程仅需 **约 0.35 秒、`$0` 费用**。

## 环境要求

- **Python 3.12+**
- **[`uv`](https://docs.astral.sh/uv/)**（推荐）或 `pip`
- **Docker**（含 Docker Compose v2）

## 1. 安装依赖并拉起 PostgreSQL 17

=== "uv（推荐）"

    ```bash
    git clone https://github.com/sunbohit/PostgreSQLCompany.git
    cd PostgreSQLCompany

    uv sync --python 3.12 --extra dev
    docker compose up -d --wait
    uv run alembic upgrade head
    ```

=== "pip"

    ```bash
    git clone https://github.com/sunbohit/PostgreSQLCompany.git
    cd PostgreSQLCompany

    python -m venv .venv
    # Linux/macOS: source .venv/bin/activate
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    docker compose up -d --wait
    alembic upgrade head
    ```

!!! tip "Docker Compose 自动配置了什么"
    `docker-compose.yml` 会启动单实例 **PostgreSQL 17**（预装 `btree_gist`、`intarray`、`pgvector` 与 ParadeDB `pg_search`）以及事务池化模式的 **PgBouncer**，并在数据库角色层写死了 `idle_in_transaction_session_timeout = '5s'` 与 `statement_timeout = '15s'`。

## 2. 运行端到端演示与跨行业诊断

```bash
# 1. 真机 PG 17 端到端演示：建 4 人公司、跑权限混合检索、执行 Agent 受约束读写、
#    三联 SQL 验卷并执行变异校准（~0.35s，$0）
uv run python examples/quickstart_2min.py

# 2. 跨三行业 36 题五类失败诊断基准（$0 离线套件自校）
uv run python benchmarks/cross_domain_model_diag.py
```

`examples/quickstart_2min.py` 真实输出：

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

1. `reset()` 仅执行一次 `< 5 ms` 的短只读事务构造 `ObservationEnvelope`，随后立即归还数据库连接给 PgBouncer。
2. 将此处替换为你的 LLM Harness、ReAct 循环或 RL 策略输出 `ActionProposal`。

### 同库混合检索、定位分页读取与 `EvidenceBundle`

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
| `core` | `uv sync --extra core` | 仅基础 PG + Pydantic | 确定性双时态内核、3 套行业包、混合检索、三联 SQL 验卷 |
| `env` | `uv sync --extra env` | 零新增 HTTP/Web 依赖 | 程序化轻公司合成、任意 PG 公司抽题、池化 `UNLOGGED` Overlay、五类失败诊断 |
| `llm` | `uv sync --extra llm` | 仅 `httpx`（零厂商 SDK） | 多厂商大模型直连驱动（`openai_responses`、`openai_chat`、`anthropic_messages`、嵌入与重排） |
| `platform` | `uv sync --extra platform` | `httpx`、`fastapi`、`uvicorn` | 长周期多主体虚拟时间仿真、受限 Director、双透镜透视器与控制面 |
| `docs` | `uv sync --extra docs --extra llm` | MkDocs Material 插件与 `jieba` | 本地预览文档站（`uv run mkdocs serve`） |

---

## 5. 可选：真机大模型协议体检与实测

`pgcompany[llm]` 强制拒绝明文 API Key（仅接受环境变量引用）。不带 `--confirm-live` 运行探活 CLI 会以退出码 `2` 安全退出，防止误扣费用：

```bash
uv sync --python 3.12 --extra llm

# 在终端环境变量中配置 Key（如 OPENAI_API_KEY / AZURE_OPENAI_API_KEY / ANTHROPIC_API_KEY）
uv run pgcompany-llm-probe primary_reasoning \
  --config configs/llm.example.yaml \
  --confirm-live
```

在硬预算上限下实测你的模型在三行业 36 道反事实任务上的表现：

```bash
uv run python benchmarks/cross_domain_model_diag.py \
  --mode live-llm --confirm-live \
  --config configs/llm.example.yaml \
  --profile primary_reasoning \
  --max-usd 1.0
```
