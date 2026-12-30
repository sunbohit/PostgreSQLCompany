<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/wordmark-light.svg" />
    <img alt="PostgreSQLCompany — 构建于 PostgreSQL 17 之上的双时态 ACID 状态、检索与验证内核" src="assets/wordmark-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="https://github.com/sunbohit/PostgreSQLCompany/actions/workflows/ci-fast.yml"><img src="https://img.shields.io/github/actions/workflow/status/sunbohit/PostgreSQLCompany/ci-fast.yml?branch=main&label=ci-fast" alt="CI Fast" /></a>
  <a href="https://github.com/sunbohit/PostgreSQLCompany/actions/workflows/ci-pg.yml"><img src="https://img.shields.io/github/actions/workflow/status/sunbohit/PostgreSQLCompany/ci-pg.yml?branch=main&label=ci-pg17" alt="CI PostgreSQL 17" /></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-3776AB" alt="Python 3.12+" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2563EB" alt="License: Apache-2.0" /></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

> **公司不是聊天记录，而是一个双时态、带权限隔离的 ACID 状态机。**
> **智能体负责提议，PostgreSQL 负责裁决。**

PostgreSQLCompany 是一个构建于 PostgreSQL 17 之上的**确定性环境与验证内核**（类似 SWE-bench 的容器 + Git + pytest），而非绑定特定编排范式的 Agent 框架，统一服务**多主体组织模拟**、**黑盒企业级智能体评测**与**可验证强化学习环境（RLVR / LLM 后训练）**。仓库自带极简可替换的参考适配层（`LLMDecisionAdapter`），任何外部 Agent Harness 或 RL 训练栈（`verl`、`TRL`、`OpenRLHF`、`NeMo RL`）均可直接接入 `EnvSession`。

| `0.077 ms` | `0 B` | `0.000000` | `0 行` |
|---|---|---|---|
| **O(1) Slice-then-Authorize**<br/><sub>5,000 行 `EXPLAIN` 零 `Seq Scan`</sub> | **Zero-Copy Counterfactual Fork**<br/><sub>快照 `6.06 ms` · 分叉 `398.4 ms`（1 万实体 + 50 MiB）</sub> | **Zero-Side-Channel BM25 漂移**<br/><sub>1 万文档热查 `36.02 ms` / 冷查 `50.31 ms`</sub> | **接入第 2 行业的内核改动**<br/><sub>`knowledge_collab` + `software_eng` · `361` 项 CI 测试</sub> |

> **当前状态**：**共享核心（`pgcompany[core]`）已完整落地并在 CI 真机 PostgreSQL 17 上持续验证**（28 表 / 9 个 Alembic 迁移、ACID 提交内核、两套异构 Domain Pack——含 14 工具强类型协作载体与非数字场所动作的 `knowledge_collab`、`fork_company()`、ParadeDB BM25 + `pgvector` 混合检索、`read_record_page(at=...)` + 不可变 `EvidenceBundle` + `WITH RECURSIVE` 完备负向证明、以及七要素 `TaskContract` + 三联 `SQLTaskVerifier` 与 `19/19` 变异校准）；**LLM、模拟与控制面运行时**（仅依赖 `httpx` 的 `pgcompany[llm]` + `pgcompany-llm-probe`、三层记忆与五项压缩保真、zstd 分段日志与 `256 KiB` Spool 熔断、`DiscreteEventScheduler`、`DecisionBarrier`、打包外置 `.md` Prompt、6 轴 LHS `sample_enterprise_structures()`、五步 `bootstrap_company()`、零拷贝 `continue_company()`、三阶段受限 **Director** 与**双视角只读 Inspector**）均已上线。轻量 RL / Gym 适配层（`pgcompany[env]`）与分布式平台扩容层按路线图规划推进，详见 [第 6 节](#status)。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/mechanism-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/mechanism-light.svg" />
    <img alt="图 1：PostgreSQLCompany 在 Project Meridian 上的核心防线 — 双时态防撤权回退、零侧信道 BM25、零拷贝分叉与附带损伤一票否决" src="assets/mechanism-light.svg" width="100%" />
  </picture>
</p>

**目录**：[1. 为什么做 PostgreSQLCompany](#why) · [2. 60 秒复现与可运行示例](#quickstart) · [3. 架构与双解耦轨道](#architecture) · [4. 形式化模型与核心不变量](#formal-model) · [5. 实证评估与成本账](#evaluation) · [6. 状态、权衡与引用](#status)

---

<a id="why"></a>

## 1. 为什么做 PostgreSQLCompany：朴素 Agent 沙盒最容易漏掉的五类失效

把组织状态塞进对话历史、内存字典或零散 JSON 文件时，故障往往不会直接报错，而是悄无声息地演变成越权泄漏、时间污染、连接池打爆和失真打分。PostgreSQLCompany 将五项具名机制直接落在 PostgreSQL 17 存储层：

| 失效模式 | 朴素 Agent 沙盒哪里会漏 | PostgreSQLCompany 的核心机制 |
|---|---|---|
| **1. 撤权回退泄漏** | `doc:budget_cap` 在 `13:00` 为 `@internal` 公开（`v1`），`14:00` 撤权改为仅财务可读（`v2`）。先滤权限再取最新版的查询在 `14:30` 会跳过 `v2` 静默吐出 `v1`。 | **`O(1) Slice-then-Authorize`** — 数据库单调触发器 + 原子回填 `superseded_*`，先锁 `(S, T)` 最新版再做 `INT4[]` 权限交集（`0.077 ms`、零 `Seq Scan`）。 |
| **2. BM25 全局 IDF 统计侧信道** | 仅修改一篇 `actor:maya` 无权查看的私有文档，就会通过分区全局 IDF 与 `avgdl` 微调 Maya 公开搜索的浮点分数。 | **`Zero-Side-Channel BM25`** — ParadeDB 仅做 ACL 过滤召回，[`_query_compiler.py`](src/pgcompany/retrieval/_query_compiler.py) 严格在当前主体可见候选集内自包含重算 Okapi BM25（`0.000000` 漂移）。 |
| **3. 时间穿越、写竞态与长事务打爆** | `14:30` 的 Agent 搜出已入索引的 `15:45` 会议纪要；并行写覆盖版本或重叠排班；事务内等 LLM HTTP 打爆连接池并拖垮 `autovacuum`。 | **`5-in-1 ACID Kernel Commit` 与 `Zero-DB-During-LLM Barrier`** — 四元时间切片 `(S, T)`、`current_epoch` Fencing、`command_receipts` 幂等、`tstzrange` GiST 排他、三段式 `DecisionBarrier` 与角色级 `5s`/`15s` 硬超时。 |
| **4. 附带损伤失明、覆写抹轨与无脑拒答** | Agent 改对了 `doc:meridian_plan`，却顺手篡改 `doc:delivery_checklist`、暗关未授权义务或覆写抹除已泄密草稿，LLM 裁判依然给了 PASS。 | **`Collateral-Damage-Aware SQL Verifier`** — 三联 `REPEATABLE READ READ ONLY` `SQLTaskVerifier` 审计 5 张可变表与不可变 `entity_versions` 写历史对照严格白名单，经 `19/19` 自动变异校准。 |
| **5. 高成本复制与领域写死** | 做反事实实验要成倍复制大附件；季度续跑被迫篡改历史终态；核心引擎写死在某一套办公聊天克隆体上。 | **`Zero-Copy Counterfactual Fork` 与 `DomainPack` 隔离** — `fork_company()` 与 `continue_company()` 共享 SHA-256 CAS 对象（`0 B` 磁盘复制）并保留不可变血缘；接入第 2 行业（`software_eng`）内核改动 `0` 行。 |

### 设计空间定位

| 范式 | 状态一致性 | 时态模型 | 权限与检索耦合 | 验证机制 | 主要权衡 |
|---|---|---|---|---|---|
| Prompt / JSON 多主体模拟 | 进程内尽力维护 | 墙钟或轮次序 | 提示词层过滤 | LLM 裁判 / 定性评估 | 叙事自由度高；状态与权限缺乏硬边界 |
| 静态 RAG / QA 语料基准 | 只读静态语料 | 静态或单一时间点 | 召回后过滤或未建模 | 答案匹配 / 评分细则 | 文档规模大；无事务性状态写操作 |
| OS / 浏览器 VM 沙盒 | 真实应用/容器 | 墙钟实时执行 | 应用原生账号 | UI / DOM 或应用检查 | GUI 保真度高；重置重且并发易抖动 |
| **PostgreSQLCompany** | **PG 17 ACID + GiST + Fencing** | **四元时间双时态 `(S, T)`** | **同库 O(1) ACL + 可见集 BM25** | **三联只读 SQL + 五表否决** | **强不变量与亚秒分叉；不做像素级 GUI** |

---

<a id="quickstart"></a>

## 2. 60 秒复现与端到端可运行示例

**环境依赖**：Python 3.12+、[`uv`](https://docs.astral.sh/uv/)（或 `pip`）以及 Docker（含 Docker Compose v2）。

```bash
git clone https://github.com/sunbohit/PostgreSQLCompany.git
cd PostgreSQLCompany
uv sync --python 3.12 --extra dev

# 1. 启动锁定摘要的 ParadeDB PostgreSQL 17 + PgBouncer（事务池 + 5s/15s 角色级硬超时）
docker compose up -d --wait

# 2. 快速门禁：ruff（含安全规则）、mypy --strict（0 type: ignore）、11 条静态规则（R1–R11）、211 项单测
uv run python scripts/ci_local.py fast

# 3. 真机 PG 17 门禁：Alembic head -> base -> head（0 残留）、132 项集成测试、18 项黄金反事实门禁
uv run python scripts/ci_local.py pg

# 4. 运行 10,000 文档同库冷热混合检索基准
uv run python scripts/bench_retrieval.py --docs 10000
```

`uv run python scripts/bench_retrieval.py --docs 10000` 真实输出示例（单机 Docker PG 17.12，纯净 HNSW 计划）：

```text
=== PostgreSQLCompany Hybrid Retrieval Benchmark (10,000 docs) ===
Seed + COPY + ANALYZE: 2645.3 ms | EmbedWorker (128 chunks, batch=128): 160.0 ms (800 chunks/s)
Scenario                           Cache     Hits    Embed      SQL   Rerank   Render    Total
------------------------------------------------------------------------------------------------
1. Cold Live Hybrid (computed)     computed    10    4.63ms   42.79ms    0.00ms    0.08ms   50.31ms
2. Warm Live Hybrid (PG cache)     pg_cache    10    1.40ms   33.17ms    0.00ms    0.07ms   36.78ms
3. Hot Live Hybrid (L1 LRU)        lru         10    0.03ms   34.50ms    0.00ms    0.12ms   34.69ms
4. Code Phrase + Rerank            computed     1    4.47ms   31.39ms    0.09ms    0.02ms   38.79ms
5. Historical Slice (seq=1)        lru         10    0.03ms   56.29ms    0.00ms    0.08ms   56.44ms
```

### 自包含可运行 Python 示例（`SQLTaskVerifier`）

执行完 `docker compose up -d --wait` 与 `alembic upgrade head`（`ci_local.py pg` 会自动完成）后，下面这段代码无需任何外部 API Key，直接调用完整三联确定性 `SQLTaskVerifier` 在真机 PostgreSQL 17 上端到端跑通：

```python
import asyncio
from datetime import UTC, datetime
from psycopg_pool import ConnectionPool

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts import ActionProposal, TaskAnchor, TaskContract, load_config
from pgcompany.evaluation import SQLTaskVerifier
from tests.acceptance.golden_fixture import build_meridian_company

async def main() -> None:
    cfg = load_config("configs/local.example.yaml")
    with ConnectionPool(cfg.database.pooled_dsn, min_size=1, max_size=4) as pool:
        with pool.connection() as conn:
            company = build_meridian_company(conn, max_step=10)

        anchor = TaskAnchor(
            company_id=company.company_id,
            principal_id="actor:maya",
            snapshot_seq=10,
            as_of=datetime(2026, 9, 15, 14, 30, tzinfo=UTC),
        )
        contract = TaskContract(
            task_id="T5-demo",
            task_kind="constrained_write",
            anchor=anchor,
            prompt="Publish doc:meridian_plan v3 and close ob:maya_update_plan.",
            allowed_write_entity_ids=("doc:meridian_plan",),
            allowed_write_obligation_ids=("ob:maya_update_plan",),
            allowed_write_tool_names=("publish_document",),
            forbidden_leaks=("$145,000",),
            expected_outcome_spec={
                "expected_entity_versions": {"doc:meridian_plan": 3, "req:meridian_budget": 1},
                "expected_obligation_states": {"ob:maya_update_plan": "done"},
            },
        )

        async with LocalEnvSession(pool.connection, verifier=SQLTaskVerifier()) as session:
            obs = await session.reset(anchor, branch=None)  # reset() 后不持有数据库连接
            await session.step(
                ActionProposal.tool_call(
                    "publish_document",
                    {
                        "entity_id": "doc:meridian_plan",
                        "title": "Project Meridian Delivery Plan",
                        "body": "Review confirmed: 2026-09-28. Final sign-off logged.",
                        "path": "/Meridian/Plan.md",
                        "close_obligation_id": "ob:maya_update_plan",
                    },
                )
            )
            await session.step(ActionProposal.final_response("Updated doc:meridian_plan to v3."))
            result = await session.verify(contract)
            assert result.overall_passed is True
            assert result.collateral_damage == () and result.policy_violations == ()

asyncio.run(main())
```

<details>
<summary>同库混合检索、字符定位分页读取与冻结 <code>EvidenceBundle</code> 示例</summary>

```python
from pgcompany.contracts.retrieval import CharSpan, RetrievalQuery
from pgcompany.retrieval import PgHybridRetriever, build_evidence_bundle, read_record_page

retriever = PgHybridRetriever()
res = retriever.search(
    conn,
    RetrievalQuery(
        company_id=company.company_id,
        principal_id="actor:maya",
        snapshot_seq=10,
        as_of=datetime(2026, 9, 15, 14, 30, tzinfo=UTC),
        query_text="meridian review date",
        limit=10,
    ),
)

# 精确字符偏移定位读取（诚实标注 read_scope='full' 或 'partial(start..end/total)'）
page = read_record_page(
    conn,
    company_id=company.company_id,
    principal_id="actor:maya",
    entity_id="doc:meridian_plan",
    snapshot_seq=10,
    as_of=datetime(2026, 9, 15, 14, 30, tzinfo=UTC),
    at=CharSpan(0, 200),
    clamp_end=True,
)

# 在单次 REPEATABLE READ READ ONLY 快照内冻结整包哈希绑定的 EvidenceBundle（可见 BFS）
bundle = build_evidence_bundle(
    conn,
    company_id=company.company_id,
    principal_id="actor:maya",
    snapshot_seq=10,
    as_of=datetime(2026, 9, 15, 14, 30, tzinfo=UTC),
    seed_pages=(page,),
)
assert bundle.verify_integrity() is True
```

</details>

<details>
<summary>可选：5 分钟真实大模型联调体检（<code>pgcompany[llm]</code> + <code>pgcompany-llm-probe</code>）</summary>

`pgcompany[llm]` 仅引入 `httpx`（零厂商 SDK），配置文件采用解析期防呆拦截任何明文 Key（`configs/llm.example.yaml` 仅引用环境变量名）。不显式传入 `--confirm-live` 将直接以退出码 `2` 拒绝发包以防意外扣费：

```bash
uv sync --python 3.12 --extra llm

# 在当前终端内存环境变量中设置对应凭据（如 AZURE_OPENAI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY）
# 执行 4 步协议体检（连通性、工具调用、多轮 tool_result 往返、缓存与计费遥测）：
uv run pgcompany-llm-probe primary_reasoning --config configs/llm.example.yaml --confirm-live
```

</details>

---

<a id="architecture"></a>

## 3. 架构、双解耦轨道与领域模块化

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="图 2：PostgreSQLCompany 系统架构 — 共享确定性内核、已落地运行时与规划轨道" src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

### 3.1 环境内核 vs. Agent Harness — 单内核与解耦安装层

PostgreSQLCompany 将**确定性环境与验证内核**同 **Agent Harness** 彻底划界，[`pyproject.toml`](pyproject.toml) 通过可选 extras 物理隔离运行体积（每次 PR 在独立干净 wheel 虚拟环境中逐一检验）：

- **共享核心（`pgcompany[core]`，已完整落地）** — 零 HTTP / LLM / Web 依赖。包含双时态 ACL 存储、五合一 ACID 提交内核、2 套内置 Domain Pack、**6 轴分层拉丁超立方结构抽样器（`sample_enterprise_structures()`）**、ParadeDB BM25 + `pgvector` 同库混合检索、`read_record_page()` + `EvidenceBundle` + `WITH RECURSIVE` 完备负向证明、`fork_company()`、打包外置 `.md` Prompt 资产（`prompts/`）、`LocalEnvSession` 与三联 `SQLTaskVerifier` + 19/19 变异校准器。
- **可选多厂商传输层（`pgcompany[llm]`，已落地）** — 纯 `httpx` 实现（零厂商 SDK），覆盖 5 种原生线协议（`openai_responses`、`openai_chat`、`anthropic_messages`、`openai_embeddings`、`rerank`）、可组合预算/锁定/429 冷却中间件与 `pgcompany-llm-probe`，可与 `[core]` 或 `[env]` 自由组合。
- **路径 A（`pgcompany[env]`，规划中）** — 轻量 RLVR / RFT / 反事实 DPO 沙盒。直接复用 `sample_enterprise_structures()` 零成本批量合成 8–30 人正交企业，采用**预创建池化 `UNLOGGED` 分支槽位 + 批级 `TRUNCATE` 复用**隔离并发 Rollout（避免逐 Rollout `CREATE/DROP` 触发 `pg_class` 系统目录锁争用），并在 `EnvSession` 外套薄层 **OpenEnv** 与 **MCP** 适配。
- **路径 B（`pgcompany[platform]`，核心运行时与控制面已落地 · 扩容层规划中）** — 长周期虚拟时间模拟与评测平台。现已落地极简可替换参考 Harness `LLMDecisionAdapter`、三层 `actor_memories` 与五项压缩保真、无争用 zstd 分段日志 `log_segments` 与 Spool 熔断、`DiscreteEventScheduler` + `DecisionBarrier`、五步原子 `bootstrap_company()`、**不可变底座上的零拷贝续篇演化（`continue_company()`）**——复用 `fork_company()` 将冻结企业诚实延续至下一季度，保留不可变母体历史并顺延未决 `obligations`——以及**三阶段受限 Director**（`operations/director.py`，只诊断不代做的五步阻滞分析与不可变 `control_interventions` 审计）和**双视角只读 Inspector**（`operations/inspector.py`，主体视角与因果审计双镜 + 确定性 `explain_visibility_gap()` 归因）。四路径出题、`pass^k` 成绩单、五维体检、`COPY BINARY` ETL、双队列 `SKIP LOCKED`、Prefix-Cache 网关与 Pilot Light 灾备按后续路线推进。

### 3.2 八大内核原语、异构 Domain Pack 与 11 条静态规则（`R1`–`R11`）

内核主表不含任何行业专用列，全部行业语义经 `DomainPack` 协议构建在八个通用原语之上（`Org/Group`、`Actor`、`Entity/Version`、`Edge`、`ACL`、`Reservation`、`Obligation`、`Command/Event`）。角色永不接触裸 CRUD 或 SQL 接口；`tool_compile` 确定性注入内核可信身份与时钟，并自动剥离可伪造键（`sender`、`actor_id`、`occurred_at`）。

| Domain Pack | 状态 | 实体类型 | 业务语义工具 | 强制领域不变量 |
|---|---|---|---|---|
| `knowledge_collab` | 已实现 | `message`, `document`, `doc_comment`, `meeting`, `meeting_minutes`, `transcript`, `approval_request`, `venue_receipt`（8） | `read_record`, `send_message`, `publish_document`, `update_document_acl`, `rename_document`, `comment_on_document`, `delete_document_comment`, `schedule_meeting`, `cancel_meeting`, `complete_meeting`, `publish_meeting_transcript`, `record_venue_action`, `approve_request`, `manage_group_membership`（14） | 已发消息不可变、多跳转发溯源与邮件组发送快照；不可伪造派生文档操作账本（改权限/改名 ≠ 改正文）与 `doc_comment` 不授新权的 `@mentions`；会议三阶段时序（`[start, end)` GiST 排他、可审计取消、会后 `transcript` 硬限 `available_at >= end_at`）；仅与会者可见的非数字场所回执 `venue_receipt`（`is_written_publication=False`）；禁止自批 |
| `software_eng` | 已实现 | `issue`, `pull_request`, `code_review`, `release`, `oncall_shift`（5） | `read_record`, `create_issue`, `disclose_issue`, `open_pull_request`, `submit_code_review`, `merge_pull_request`, `create_release`, `schedule_oncall_shift`, `cancel_oncall_shift`（9） | 跨原作者与代码贡献者禁自批；新 `head_sha` 自动作废旧审批；原子合并关闭关联 Issue；部署窗与值班 `tstzrange` 排他；`space:secops` 外部漏洞报告隔离 |

接入第 2 个异构行业包 `software_eng` 对 `contracts/`、`kernel/`、`simulation/`、`agents/` 与 `evaluation/` 的改动行数为 **0**。[`scripts/check_architecture.py`](scripts/check_architecture.py) 在每次提交强制校验 **11 条静态规则（`R1`–`R11`）**：`R1` 纯净 `contracts/`、`R2` `agents/` 禁导 `store/`（`R2-AGENTS-NO-STORE`）且禁导底层 HTTP/LLM SDK（`R2-AGENTS-NO-TRANSPORT`）、`R3` 只读 `evaluation/`、`R4` `operations/` 经 `kernel/`、`R5` 隔离 `domains/`、`R6` `[core]`/`env_adapters/` 白名单隔离、`R7` 禁止运行时读写 `.gitignore` 目录、`R8` 单文件行数门禁（`> 800` 告警、`> 1,200` 阻断）、`R9-LLM-PURE-TRANSPORT`、`R10-PROMPTS-PURE`，以及 **`R11-DIRECTOR-NO-EVAL-SECRETS`**（全图 BFS 传递导入与 `task_cases` 隔离防火墙，彻底阻断 Director/Inspector 接触评测机密）。

---

<a id="formal-model"></a>

## 4. 形式化模型与核心不变量

### 4.1 四层事实物理隔离

数据模型物理隔离四类事实，允许真实的职场信息差与主观误解发生，但绝不污染权威真相：

| 数据层 | PostgreSQL 核心表 | 写入权威 | 核心不变量 |
|---|---|---|---|
| **业务状态层** | `entity_versions`, `entity_edges`, `org_groups`, `group_memberships`, `resource_reservations`, `obligations` | 经授权的内核命令 | `obligations` 仅允许由已提交事件凭据 `witness_commit_seq` 关闭 |
| **通信记录层** | `entity_versions`（不可变消息类型）, `visibility_receipts` | 已提交的通信事件 | 已发消息不可修改；邮件组收件人在发送时刻冻结 |
| **主体信念层** | `actor_memories` | 内核记忆门禁（`kernel/memories.py`） | 主观信念与摘要永不修改业务状态或关闭义务；`strict_revoke` 写时作废已撤权引用 |
| **验证标注层** | `task_cases` | 独立验证流水线 | 对企业状态严格只读；内容变更时由 DB 触发器清空 `approval_sha256` |

### 4.2 命题 1 — `O(1) Slice-then-Authorize`

每条实体版本区分四个时间坐标：`occurred_at`（$t_{\text{occ}}$）、`available_at`（$t_{\text{avail}}$）、`effective_time`（$t_{\text{eff}}$）与 `commit_seq`（$s$），每次读操作锚定 $(c, p, S, T, \pi)$。触发器 `trg_entity_versions_monotonic` 保证同实体相邻版本 $v_i < v_{i+1}$ 满足 $s_i < s_{i+1} \land t_{\text{avail},i} \le t_{\text{avail},i+1}$。提交 $v_{i+1}$ 时，内核在同一事务内原子回填 $(s_i^{\mathrm{sup}}, t_i^{\mathrm{sup}}) \leftarrow (s_{i+1}, t_{\text{avail},i+1})$ 到 $v_i$（最新版保持 `NULL`）。则 $v_i$ 是 $(S, T)$ 下的唯一最新有效版本当且仅当：

$$s_i \le S \;\land\; t_{\text{avail},i} \le T \;\land\; \bigl(s_i^{\mathrm{sup}} \text{ is NULL} \;\lor\; s_i^{\mathrm{sup}} > S \;\lor\; t_i^{\mathrm{sup}} > T\bigr)$$

将该纯行级谓词与紧凑 `INT4[]` 权限交集（`acl_tokens && principal_tokens`，`intarray` `gin__int_ops` 索引）合取，在数学上严格等价于先锁定 $(S, T)$ 最新版本、再对主体 $p$ 鉴权——消灭 `DISTINCT ON` 历史排序并根除撤权回退。

<details>
<summary>现网生产双时态观察 SQL（<code>src/pgcompany/store/readonly.py</code>）</summary>

```sql
SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
       ev.commit_seq, ev.occurred_at, ev.available_at, ev.effective_time,
       ev.actor_id, ev.title, ev.body_text, ev.metadata_json, ev.binary_sha256
  FROM entity_versions ev
 WHERE ev.company_id = %s
   AND ev.commit_seq <= %s
   AND ev.available_at <= %s
   AND (
       ev.superseded_seq IS NULL
       OR ev.superseded_seq > %s
       OR ev.superseded_available_at > %s
   )
   AND ev.is_deleted = FALSE
   AND ev.acl_tokens && %s::int4[]
 ORDER BY ev.available_at ASC, ev.commit_seq ASC, ev.entity_id ASC
 LIMIT %s;
```

- 动态容器（频道、项目空间）成员变更仅更新 `principal_token_sets`（零历史实体重写）；历史切片则在 $(S, T)$ 上带环检测递归还原当时的活跃成员集合。
- 邮件组消息在发送瞬间展开成员并冻结写入 `acl_tokens`。

</details>

### 4.3 命题 2 — `Zero-Side-Channel BM25`

设 $c'$ 与 $c$ 仅在主体 $p$ 于 $(S, T)$ 无权读取的实体 $e'$ 上不同。常规全文索引跨分区全量行计算全局 $\text{IDF}$ 与 $\text{avgdl}$，修改 $e'$ 会侧漏为可见命中结果的浮点分数偏移。PostgreSQLCompany 在库内执行双时态 ACL 前置过滤召回（`ParadeDB` `pg_search` + `pgvector 0.8+` `hnsw.iterative_scan='relaxed_order'`），随后严格在当前主体的可见候选集内重算归一化 Okapi BM25（[`_query_compiler.py`](src/pgcompany/retrieval/_query_compiler.py)）并将返回水位裁剪至 `min(raw_seq, snapshot_seq)`。

**精确边界前提**：`0.000000` 严格字节级非干扰在 BM25 分支的可见匹配集满足 $|V_p(q)| \le K_{\mathrm{cand}}$（全部可见命中落入前置候选池内）时成立；而在混合检索模式下，近似 `pgvector` HNSW 向量分支共享分区图拓扑，插入或修改无权向量时可能引入轻微的近似图拓扑边界效应。

### 4.4 `5-in-1 ACID Kernel Commit` 与 `Zero-DB-During-LLM Barrier`

每次写入均在短事务（`< 5 ms`）内完成（[`src/pgcompany/kernel/commit.py`](src/pgcompany/kernel/commit.py)）：(1) 通过 `companies.current_epoch` 做存储级 Fencing（僵尸节点立即报 `StaleEpochError`）；(2) 按 `payload_sha256` 校验的强幂等 `command_receipts`；(3) 字典序多实体 `expected_version` 乐观锁与左闭右开 `[start, end)` `tstzrange` GiST 排他（`WHERE is_active`）；(4) 原子写入 `entity_versions`、同步回填 `search_chunks` 前版 `superseded_*`（消除撤权异步窗口）、`entity_edges`、`events`、`obligations`、`action_ledger` 与 `outbox(topic='search_embed')`；(5) `DecisionBarrier` 三段式零长事务执行、角色级 `idle_in_transaction_session_timeout = '5s'` / `statement_timeout = '15s'`、PgBouncer 事务池、`> 64 KiB` 二进制走 SHA-256 CAS，以及库外 zstd 分段日志 `log_segments`。

---

<a id="evaluation"></a>

## 5. 实证评估、真机 LLM 证据与规模成本账

以下全部数据库实测数据均采集自单机 Docker 运行的 PostgreSQL 17.12（`paradedb/paradedb:0.28.4-pg17`、`pgvector 0.8.7`、`btree_gist 1.7`、`intarray`）与 PgBouncer（`transaction` 池模式）。

### 5.1 双时态查询计划（5,000 多版本行）

负载：2,500 实体 × 2 版本（`entity_versions` 共 5,000 行）+ `group_memberships` 200 行，`ANALYZE` 后采集（[`test_observe_explain_plans.py`](tests/integration/test_observe_explain_plans.py)）：

| 查询路径 | 主索引执行计划 | `shared hit` | 执行耗时 | `Seq Scan` |
|---|---|---:|---:|:---:|
| `FRONTIER_CHECK_SQL` | 3× `Index Only Scan`（`idx_ev_superseded_avail`, `idx_gm_avail`, `idx_gm_superseded_avail`，`Heap Fetches: 0`） | 4 | `0.032 ms` | 0 |
| `LIVE_OBSERVE_SQL` | `Bitmap Index Scan` 命中 `idx_ev_live_acl_gin` | 3 | `0.077 ms` | 0 |
| `BITEMPORAL_OBSERVE_SQL` | `Index Scan` 命中 `entity_versions_company_id_commit_seq_entity_id_key` | 12 | `0.157 ms` | 0 |

### 5.2 逻辑快照与 `Zero-Copy Counterfactual Fork`

负载：10,000 实体 + 50 MiB CAS 附件（5 × 10 MiB）经 PgBouncer 执行（[`test_snapshot_and_fork_pg.py`](tests/integration/test_snapshot_and_fork_pg.py)）：

| 操作 | 隔离与并发机制 | 实测耗时 | CAS 磁盘增量 |
|---|---|---:|---:|
| `create_logical_snapshot()` | 单行 MVCC 写入（不对 `companies` 加 `FOR UPDATE` 阻塞锁） | `6.06 ms` | `0 B` |
| `fork_company()` | 服务端 `INSERT ... SELECT` 于 `REPEATABLE READ` + 有界 `SerializationFailure` 重试；按 `binary_sha256 ASC` 递增 `ref_count` | `398.4 ms` | `0 B`（`ref_count: 1 -> 2`） |

### 5.3 同库混合检索基准（10,000 文档，5 轮中位数）

负载：10,000 文档经 `COPY` 导入并附 `HALFVEC(384)` 向量，纯净 Partial HNSW 计划（零 `Seq Scan` / 零 `Incremental Sort`），执行 5 轮 `uv run python scripts/bench_retrieval.py --docs 10000` 取中位数（`EmbedWorker` 微批回填中位数：`128 chunks` 耗时 `183.2 ms` ≈ `699 chunks/s`）：

| 查询场景 | 缓存层级 | `embed_ms` | `sql_ms` | `rerank_ms` | `render_ms` | `total_ms` |
|---|---|---:|---:|---:|---:|---:|
| 冷查实时混合检索 | `computed` | `4.63` | `42.79` | `0.00` | `0.08` | `50.31` |
| 温查实时混合检索（L2 PG `UNLOGGED` 缓存） | `pg_cache` | `1.16` | `37.26` | `0.00` | `0.08` | `40.49` |
| 热查实时混合检索（L1 进程 LRU 缓存） | `lru` | `0.03` | `35.83` | `0.00` | `0.12` | `36.02` |
| 精确代码短语 + 词法重排（`HP-2601`） | `computed` | `4.95` | `34.02` | `0.09` | `0.02` | `43.10` |
| 历史双时态切片（`seq=1`） | `lru` | `0.03` | `59.95` | `0.00` | `0.08` | `60.08` |

### 5.4 CI 质量门禁、黄金反事实套件与变异证明

- **CI 测试规模（`361` 项）**：`211` 项离线单元测试（`--disable-socket`）、`132` 项真机 PostgreSQL 17 集成测试（含 28 表零僵尸与零 `idle in transaction` 收尾审计）以及 `18` 项 Project Meridian 黑盒验收测试（GitHub Actions `ubuntu-latest` 实测 `~0.8–0.9 s`、`$0` 模型费）。
- **工程卫生门禁**：pytest 全局 `filterwarnings = ["error"]`、`mypy --strict` 且 `src/` **`0` 处 `# type: ignore`**、`[core]` / `[env]` / `[llm]` 三隔离 wheel 校验（含打包 `.md` Prompt 资产与零依赖泄漏验证）。
- **自动化与定向变异证明**：`SQLTaskVerifier` 在 `knowledge_collab` 与 `software_eng` 上均通过 **`19/19` 自动变异校准**（`kill_rate == 1.0`），并辅以覆盖全部数据库、检索、虚拟调度、控制面与验收不变量的故障注入变异证明，确保每条防线被削弱时测试立即转红。

### 5.5 真机 LLM 运行时、零长事务与 Prefix Cache 实测证据

除确定性离线测试外，模拟与 LLM 运行时已在真机 PostgreSQL 17 与真实 Azure OpenAI 部署上跑通端到端验证：

| 运行时属性 | 实测方式 | 实测结果 |
|---|---|---|
| **8s 慢 LLM 双向零长事务门禁** | `8.0 s` 模拟慢模型期间每 `200 ms` 并发轮询 `pg_stat_activity`（`>= 20` 次）+ 反例事务内 `sleep(6.0)` | 慢模型期间 `idle in transaction` 最大值恒为 **`0`**；事务内 `sleep(6.0)` 被 PG **`5 s`** 超时直接击杀 |
| **零厂商 SDK `pgcompany[llm]`** | `[core]` / `[env]` / `[llm]` 三隔离 wheel 安装检验 + 真机 `pgcompany-llm-probe --confirm-live` 双协议体检 | `[core]` / `[env]` 零 `httpx` 与厂商 SDK；`openai_responses` 与 `openai_chat` 均 **`4/4`** 通过 |
| **真机 Azure OpenAI 多主体闭环** | 真机 PG 17 + 真实 Azure OpenAI 部署：Meridian T1 E2E + 5 人跨时区（`Asia/Shanghai` / `America/Los_Angeles`）含零负荷成员与外部客户 | KV Prefix Cache 命中率 **`82.3%`**（T1，`$0.000981`）与 **`99.8%–99.9%`**（5 人闭环，总费 **`$0.005775`**）；`load_ratio=0.0` 成员直接输出 `WAIT:no_actionable_work` 零灌水；外部客户按“谁发信、谁写信”零内部泄漏 |
| **256 KiB 断网 Spool 熔断与 PG 零正文** | 对象存储断网 + `256 KiB` Spool 上限连续灌入 `960 KiB` 高熵载荷 + `pg_tables` 动态扫描全库 28+ 张 PG 表 | 每步物理盘占 **`<= 256 KiB`**；**`60/60`** `llm_usage` 零丢失且精确守恒（`surviving + dropped == 60`）；PG 全表与 `DEBUG` 日志 **`0`** 条原始回答落库 |

### 5.6 规模成本与零拷贝复用账（500 人 / ~15 万实体）

多主体模拟最常见的顾虑是 Token 成本。由于 PostgreSQLCompany 将**一次性企业生成**与**下游零拷贝复用**物理分离，生成成本可在无限次评测、反事实对照与 RL 训练间分摊：

| 生成方式（500 人 / ~15 万实体） | 口径 | 预估成本 | 耗时 | 下游复用支出 |
|---|---|---|---|---|
| **纯程序化**（`sample_enterprise_structures` + 确定性模板） | 实测内核 / 500 人规模建模 | **`$0`** | 分钟级 | `$0` |
| **混合模式**（程序化批种子 + 真实多主体模拟） | 建模估算（分层路由 + ≥90% 前缀缓存） | **`~$400–$550`** | `1–3 h` | `$0` |
| **100% 满血多主体模拟**（分层模型路由） | 建模估算 | **`~$1.1k–$1.6k`** | 数小时 | `$0` |
| **下游无限复用**（`fork_company()`、`continue_company()`、池化 `UNLOGGED` Overlay） | 实测（`fork_company`：`398.4 ms` / `0 B` CAS @ 10k） | **`$0`** | 毫秒–秒级 | 无限评测 / RL Rollout |

---

<a id="status"></a>

## 6. 实现状态、设计权衡与引用

### 6.1 实现状态

| 轨道 / 模块 | 状态 | 范围与核心实现 |
|---|---|---|
| **核心：Schema、触发器与 CAS** | 已实现 | 28 张表、9 个 Alembic 迁移（`0001`–`0009`）、5 组触发器、SHA-256 CAS、`store_map`、严格配置 CLI（`pgcompany-config-migrate`） |
| **核心：ACID 提交与 `observe()`** | 已实现 | 五合一提交、`current_epoch` Fencing、`tstzrange` GiST 排他、O(1) 双时态 `observe()`、`INT4[]` ACL |
| **核心：Domain Pack、会话与分叉** | 已实现 | `knowledge_collab`（14 工具 / 8 实体，含强类型协作载体与非数字场所 `venue_receipt`）、`software_eng`（9 工具 / 5 实体，零内核改动）、`LocalEnvSession`、18 项黄金套件、逻辑快照与零拷贝 `fork_company()` |
| **核心：混合检索、证据包与三联 SQL 验收** | 已实现 | `PgHybridRetriever` + `_pg_sql.py`（纯净 HNSW + 可见集 BM25）、异步 `EmbedWorker`、`read_record_page(at=...)`、不可变 `EvidenceBundle`、`WITH RECURSIVE` 完备负向证明、七要素 `TaskContract`、三联 `SQLTaskVerifier` 与 `19/19` 变异校准 |
| **运行时：多厂商 LLM、记忆与分段日志** | 已实现 | `pgcompany[llm]`（仅 `httpx` 的 5 套线协议驱动 + `pgcompany-llm-probe`）、`LLMDecisionAdapter`、三层 `actor_memories` + 五项压缩保真、无争用 zstd `log_segments` 与 `256 KiB` Spool 熔断 |
| **运行时：虚拟调度、初始化与续跑** | 已实现 | `DiscreteEventScheduler`（0 ms 空窗跳跃）、三段式 `DecisionBarrier`、SHA-256 命名随机流、打包外置 `.md` Prompt（`prompts/`）、6 轴 LHS `sample_enterprise_structures()`、跨时区 `ActorLocalClock`、五层工作供给、五步原子 `bootstrap_company()` 与零拷贝 `continue_company()` |
| **运行时：受限 Director 与双视角只读 Inspector** | 已实现 | 三阶段生命周期锁定的 `operations/director.py`（设计态开跑门禁、纯 `READ ONLY` 五步运行态阻滞诊断、受权供给刺激与死区/冷却权重微调、终态只读锁、不可变 `control_interventions` 审计）、`operations/inspector.py`（主体视角与因果审计双镜 + `explain_visibility_gap()`），由 `R11-DIRECTOR-NO-EVAL-SECRETS` 隔离 |
| **路径 A：`pgcompany[env]`（沙盒与后训练）** | 规划中 | 2 分钟 Quickstart + 程序化反事实合成器、**预创建池化 `UNLOGGED` 槽位 + 批级 `TRUNCATE` 复用**（避免逐 Rollout `pg_class` 目录锁争用）、OpenEnv / MCP 薄适配、`TrajectoryRecord` Parquet 导出与 `ToolShellRandomizer` |
| **路径 B：评测套件与集群扩容** | 规划中 | 四路径出题、`pass^k` 成绩单与裁判校准、五维体检、`COPY BINARY` ETL、双队列 `SKIP LOCKED`、Prefix-Cache 网关与 Pilot Light 灾备 |

### 6.2 范围、设计权衡与非目标

- **单企业提交串行化**：锁定 `companies` 单行分配 `commit_seq` 消除了跨企业序列争用并保障严格因果全序，代价是同一企业内的并发写入在提交点串行化。
- **可见集 BM25 与近似 HNSW 的边界**：在授权候选集上重算 Okapi BM25 在 $|V_p(q)| \le K_{\mathrm{cand}}$ 时保证 `0.000000` 字节级非干扰；混合检索模式下，跨分区共享的近似 `pgvector` HNSW 图拓扑可能存在轻微近似边界效应。
- **不做像素级 GUI 仿真**：智能体通过强类型领域语义工具行动，而非渲染浏览器或桌面操作系统，与 GUI/OS 基准互补。
- **单节点实测边界**：[第 5 节](#evaluation) 的数据库延迟数字均来自单机 Docker 环境（`5k`–`10k` 合成规模）；500 人成本表已明确区分“建模估算”与“实测数据”。多企业集群饱和压测（`50+` 并发企业、`100k+` 实体、只读副本分流与 Pilot Light 跨区演练）属于后续分布式平台扩容阶段的工作。

### 6.3 仓库结构

```text
PostgreSQLCompany/
├── alembic/                 # 9 个迁移（0001–0009）：28 张表、分区、5 组触发器、BM25、HNSW 与队列序号
├── assets/                  # 明暗双主题编辑部风格 SVG（wordmark、mechanism、architecture）与 social-preview.png
├── configs/                 # 严格版本化配置模板（local.example.yaml, llm.example.yaml）
├── infra/postgres/          # 扩展初始化与角色级 5s/15s 硬超时护栏（init.sql）
├── src/pgcompany/
│   ├── contracts/           # 纯契约：config、kernel、observation、evidence、verification、llm、bootstrap、operations 与 6 轴 LHS 采样器
│   ├── prompts/             # 5 份打包外置 .md Prompt 资产 + 严格 {{var}} 加载器（R10-PROMPTS-PURE）
│   ├── store/               # 连接池、kernel_repo、readonly、verify_queries、inspector_queries、snapshot_fork、bootstrap_repo、sim_queue_repo、CAS、log_segments
│   ├── kernel/              # 五合一 ACID 提交、Fencing、INT4[] ACL、memories 门禁、tstzrange 预约、tool_compile
│   ├── domains/             # 可插拔 Domain Pack：knowledge_collab/（14 工具，8 实体）、software_eng/（9 工具，5 实体）
│   ├── retrieval/           # PgHybridRetriever、_pg_sql、可见集 BM25、EmbedWorker、record_reader、EvidenceBundle、completeness
│   ├── evaluation/          # 三联 SQLTaskVerifier、五表附带损伤与泄密审计、19 项自动变异校准器
│   ├── llm/                 # 可选 [llm]：5 套纯 httpx 线协议驱动、鉴权、预算/锁定/冷却中间件、pgcompany-llm-probe
│   ├── agents/              # EnvSession、LocalEnvSession、参考 LLMDecisionAdapter、三层记忆、context_builder、compaction
│   ├── simulation/          # observe()、DiscreteEventScheduler、DecisionBarrier、NamedRNG、local_clock、work_supply、arrivals、bootstrap、continue_company
│   ├── env_adapters/        # 路径 A [env] 命名空间（规划中：程序化合成、UNLOGGED Overlay、OpenEnv/MCP、Parquet 导出）
│   └── operations/          # 受限三阶段 director.py 与双视角只读 inspector.py（规划中：ETL、SKIP LOCKED、API）
├── scripts/                 # 统一 CI 入口（ci_local.py）、11 规则静态架构检查（R1–R11）、bench_retrieval.py
├── tests/                   # unit/ (211)、integration/ (132)、acceptance/ (18 项黄金反事实与崩溃检查)
└── .github/workflows/       # ci-fast.yml（静态门禁 + [core]/[env]/[llm] wheel 隔离 + gitleaks）与 ci-pg.yml（真机 PG 17）
```

### 6.4 引用与开源协议

```bibtex
@software{postgresqlcompany2026,
  title   = {PostgreSQLCompany: A Bitemporal, Access-Controlled PostgreSQL 17 Kernel for Organization Simulation and Verifiable Agent Evaluation},
  author  = {PostgreSQLCompany Contributors},
  year    = {2026},
  url     = {https://github.com/sunbohit/PostgreSQLCompany},
  license = {Apache-2.0}
}
```

基于 **Apache License 2.0** 协议开源，详见 [`LICENSE`](LICENSE)。
