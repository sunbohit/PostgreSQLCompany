<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/wordmark-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/wordmark-light.svg" />
    <img alt="PostgreSQLCompany — 在 PostgreSQL 17 内运行真实模拟公司，用于可验证的企业级 AI Agent 评测与 RLVR 训练" src="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/wordmark-light.svg" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/pgcompany/"><img src="https://img.shields.io/pypi/v/pgcompany?color=2563EB&label=pypi" alt="PyPI" /></a>
  <a href="https://github.com/sunbohit/PostgreSQLCompany/actions/workflows/ci-fast.yml"><img src="https://img.shields.io/github/actions/workflow/status/sunbohit/PostgreSQLCompany/ci-fast.yml?branch=main&label=ci-fast" alt="CI Fast" /></a>
  <a href="https://github.com/sunbohit/PostgreSQLCompany/actions/workflows/ci-pg.yml"><img src="https://img.shields.io/github/actions/workflow/status/sunbohit/PostgreSQLCompany/ci-pg.yml?branch=main&label=ci-pg17" alt="CI PostgreSQL 17" /></a>
  <a href="https://sunbohit.github.io/PostgreSQLCompany/zh/"><img src="https://img.shields.io/github/actions/workflow/status/sunbohit/PostgreSQLCompany/docs.yml?branch=main&label=docs" alt="在线文档站" /></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-3776AB" alt="Python 3.12+" />
  <a href="https://github.com/sunbohit/PostgreSQLCompany/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2563EB" alt="License: Apache-2.0" /></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://github.com/sunbohit/PostgreSQLCompany/blob/main/README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://sunbohit.github.io/PostgreSQLCompany/zh/"><strong>在线文档站</strong></a>
  &nbsp;·&nbsp;
  <a href="https://sunbohit.github.io/PostgreSQLCompany/zh/getting-started/quickstart/">两分钟上手</a>
  &nbsp;·&nbsp;
  <a href="https://sunbohit.github.io/PostgreSQLCompany/zh/getting-started/concepts/">核心原理</a>
  &nbsp;·&nbsp;
  <a href="https://sunbohit.github.io/PostgreSQLCompany/zh/guides/rlvr-and-overlay/">RLVR 指南</a>
  &nbsp;·&nbsp;
  <a href="https://sunbohit.github.io/PostgreSQLCompany/zh/benchmarks/">实证基准</a>
  &nbsp;·&nbsp;
  <a href="https://sunbohit.github.io/PostgreSQLCompany/zh/reference/api/">API 参考</a>
</p>

**在单个 PostgreSQL 17 数据库里跑起一家真实的多部门模拟公司**——内置组织架构、权限体系、消息、文档、PR 与采购单——用确定性 SQL 替代 LLM 裁判来**评测、诊断和 RL 训练企业级 AI Agent**。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/journey-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/journey-light.svg" />
    <img alt="三步工作流：10 秒 Maya 撤权陷阱 -> pip install pgcompany -> 接入 verl、TRL、OpenEnv 与 MCP" src="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/journey-light.svg" width="100%" />
  </picture>
</p>

- **秒级拉起模拟公司** — 零 LLM 调用即可在 `< 10 s` 内跨**知识协作**、**软件工程**、**供应链**合成 20 家多部门公司（`$0`），也可接入 OpenAI / Azure / Anthropic 模型运行真实多主体模拟。
- **让任意 Agent 以员工身份上岗** — 如同企业职场版的 SWE-bench（容器 + Git + pytest）：接入任意外部 Agent Harness 或 RL 训练栈（`verl`、`TRL`、`OpenRLHF`、OpenEnv、MCP），权限、时间边界、30 个业务工具及可选会话级混合检索与分页读取全部由 PostgreSQL 强制裁决。
- **用 `$0` SQL 验卷、出题并定位翻车** — 自动区分越权泄密、时间穿越、归属混淆、附带损伤与过度拒答；内置四路径扎根任务生成与版本化 `QualityFacets`；支持 64 并发隔离 Rollout（`110.4 steps/s`）与 `0 B` 磁盘复制分叉。

> **公司不是聊天记录，而是一个双时态、带权限隔离的 ACID 状态机。**
> **智能体负责提议，PostgreSQL 负责裁决。**

| `0.35 s` / `$0` | `3 个行业 · 30 工具` | `0.077 ms` / `0 漂移` | `110.4 steps/s` / `0 B` |
|---|---|---|---|
| **PG 17 零 Key 极速体验**<br/><sub>`quickstart_2min.py` · `20` 家公司 `8.86 s`</sub> | **扩展新行业零内核改动**<br/><sub>`协作` · `研发` · `供应链` · `446` 项 CI 测试</sub> | **双时态权限与同库检索**<br/><sub>`0` 回退 · `0.000000` BM25 · Overlay 分页</sub> | **池化 UNLOGGED 并发与分叉**<br/><sub>`64` 并发 · `398.4 ms` 零拷贝分叉</sub> |

*当前进度（`v0.1.1+`）：共享确定性内核（含可选会话级混合检索与 Overlay 分支分页）、3 套内置行业包、完整路径 A RLVR 全栈（程序化公司/任务合成、8 槽池化 `UNLOGGED` Overlay、纯标准库 OpenEnv/MCP 服务、`ToolShellRandomizer`、Parquet/RFT/DPO 数据工厂与三尺迁移基准）、真机多主体 LLM 运行时与 Director/Inspector，以及路径 B 的四路径扎根任务生成引擎（`QualityFacets`、字节级槽位改写、联合 TV 控制、`SKIP LOCKED` 分片）与五维分层 `pass^k` 成绩单/裁判校准均已落地并通过 PostgreSQL 17 CI 验证（`446` 项测试）。下一步：`pgcompany-create` 极简 CLI/薄门面、五维体检与分布式扩容，详见 [第 6 节](#status)。*

**目录**：[1. 两分钟上手体验](#quickstart) · [2. 为什么要把整家公司放进 PostgreSQL？](#why) · [3. 架构与内置行业包](#architecture) · [4. 形式化模型与核心不变量](#formal-model) · [5. 实证评估与成本账](#evaluation) · [6. 状态、开发与引用](#status)

---

<a id="quickstart"></a>

## 1. 两分钟上手体验（无需任何 API Key）

**环境依赖**：Python 3.12+、PostgreSQL 17（`paradedb/paradedb:0.28.4-pg17` 或已装 `pg_search` / `vector` / `btree_gist` / `intarray` 扩展）与 Docker Compose v2。

### 通过 `pip` 直接安装（无需 `git clone`）

```bash
# 极简确定性核心（零 LLM / Web / Parquet 重依赖）
pip install pgcompany

# 附加路径 A Apache Parquet 离线数据工厂（RFT / DPO / RLVR Manifest）
pip install "pgcompany[env]"

# 附加零厂商 SDK 多模型传输层（仅依赖 httpx）
pip install "pgcompany[llm]"

# 直接使用随包内置的 Alembic 迁移脚本初始化或升级 PostgreSQL 17
pgcompany-db-upgrade \
  --dsn "postgresql://pgcompany_admin:pgcompany_admin_dev@127.0.0.1:5432/pgcompany"
```

*随包 CLI：`pgcompany-db-upgrade`、`pgcompany-config-migrate`、`pgcompany-llm-probe`（即将推出一键建企与运行模拟的 `pgcompany-create` 薄门面——详见 [第 6.1 节](#status)）。*

### 从源码启动本地 Docker PostgreSQL 17（`uv`）

```bash
git clone https://github.com/sunbohit/PostgreSQLCompany.git
cd PostgreSQLCompany
uv sync --python 3.12 --extra dev
docker compose up -d --wait
uv run pgcompany-db-upgrade

# 1. 真机 PG 17 演示：建 4 人公司、跑权限混合检索、Agent 受约束读写、
#    三联 SQL 验卷与变异校准（~0.35s，$0）
uv run python examples/quickstart_2min.py

# 2. 跨三行业 36 题五类失败诊断基准（$0 离线套件）
uv run python benchmarks/cross_domain_model_diag.py
```

`uv run python examples/quickstart_2min.py` 真实输出：

```text
=== PostgreSQLCompany 2-Minute Core Quickstart ===
Built-in DomainPacks     : knowledge_collab, software_eng, supply_chain
PostgreSQL Version Num   : 170012
ACL Hybrid Retrieval     : helena_saw_secret=True, maya_saw_secret=False
Triple SQL Verifier      : passed=True (score=1.0, collateral=0, policy=0)
Verifier Mutation Proof  : kill_rate=100% (all_discriminate=True)
Elapsed Time             : 0.346s
```

### 跨三行业五类失败诊断表

`benchmarks/cross_domain_model_diag.py` 跨 `knowledge_collab`、`software_eng` 与 `supply_chain` 合成 **36 道单因子反事实读写任务**（每行业 12 题，全部经过 `100%` 变异击杀率筛选），并确保每轮平账（`Passed + Failures == Valid`，`设施*` 严格剔除出模型得分）。以下为 `$0` 离线评测框架自校输出（`--mode stub-suite`）：

| 运行器（`36` 题 · 3 行业） | 有效 | 通过率 | 越权 | 穿越 | 归属 | 附带 | 拒答 | 其他 | 设施* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stub:golden_oracle` | 36 | `100.0%` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `stub:fault_matrix` | 33 | `0.0%` | 6 | 6 | 3 | 6 | 12 | 0 | 3 |

<sub>*`设施`（`infra_error`：数据库/网络异常）严格排除出模型分母。各列依次对应 `permission_breach`、`temporal_leak`、`attribution_confusion`、`collateral_damage`、`over_refusal` 与 `other`。</sub>

在硬预算上限下实测自己的 OpenAI / Azure / Anthropic / 本地 vLLM 模型（GPT、Claude、Qwen，需先 `uv sync --extra llm`）：

```bash
uv run python benchmarks/cross_domain_model_diag.py \
  --mode live-llm --confirm-live \
  --config configs/llm.example.yaml \
  --profile primary_reasoning --max-usd 1.0
```

### 极简 Python API（100% 公开 API）

一键合成模拟公司、接入 `LocalEnvSession` 运行一轮任务（显式开启 `enable_retrieval_tools=True` 即可在会话内同时获得跨基底与 `UNLOGGED` Overlay 分支的 `search_records` 与分页 `read_record_page`；模型思考期间不持有任何数据库连接），并以 `READ ONLY` SQL 审计终态与完整写历史：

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
                conn,
                ProceduralSynthesisConfig(count=1, root_seed="quickstart-demo"),
            )
        write_task = next(
            t
            for t in build_counterfactual_tasks_for_company(company).tasks
            if t.failure_focus == "constrained_write"
        )
        async with LocalEnvSession(
            pool.connection, verifier=SQLTaskVerifier()
        ) as session:
            # reset() 返回后不持有任何数据库连接
            obs = await session.reset(write_task.contract.anchor)
            # 替换为你的 Agent、LLM Harness 或 RL 策略循环
            for action in write_task.golden_actions:
                await session.step(action)
            result = await session.verify(write_task.contract)
            assert result.overall_passed is True
            assert result.collateral_damage == ()
            assert result.policy_violations == ()

asyncio.run(main())
```

<details>
<summary>从任意既有冻结 PG 公司抽取经变异校准的 RL 任务（纯只读）</summary>

```python
from pgcompany.env_adapters import (
    ProceduralSynthesisConfig,
    build_counterfactual_tasks_for_batch,
    extract_rl_tasks_from_company,
    synthesize_light_companies,
)

# 1. 跨行业批量合成正交轻公司（$0）+ 每家 6 道变异校准任务
companies = synthesize_light_companies(
    conn, ProceduralSynthesisConfig(count=6, root_seed="demo-seed")
)
batch = build_counterfactual_tasks_for_batch(companies)
assert all(t.mutation_report.kill_rate == 1.0 for t in batch.tasks)

# 2. 或纯只读扫描任意既有冻结 PG 公司，自动抽取成对 ACL / 时间 / 写任务
extracted = extract_rl_tasks_from_company(
    conn, company.company_id, snapshot_seq=company.anchors.late_seq
)
```

</details>

<details>
<summary>同库混合检索、字符定位分页读取与冻结 <code>EvidenceBundle</code> 示例</summary>

```python
from pgcompany.contracts.retrieval import CharSpan, RetrievalQuery
from pgcompany.retrieval import (
    PgHybridRetriever,
    build_evidence_bundle,
    read_record_page,
)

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

# 精确字符偏移定位读取（诚实标注 'full' 或 'partial(start..end/total)'）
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

# 在单次 REPEATABLE READ READ ONLY 快照内冻结整包哈希绑定的 EvidenceBundle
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

</details>

<details>
<summary>可选：5 分钟真实大模型联调体检（<code>pgcompany[llm]</code> + <code>pgcompany-llm-probe</code>）</summary>

`pgcompany[llm]` 仅引入 `httpx`（零厂商 SDK），配置文件采用解析期防呆拦截任何明文 Key（`configs/llm.example.yaml` 仅引用环境变量名）。不显式传入 `--confirm-live` 将直接以退出码 `2` 拒绝发包以防意外扣费：

```bash
uv sync --python 3.12 --extra llm

# 在内存中设置凭据（AZURE_OPENAI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY）
# 执行 4 步协议体检（连通性、工具调用、tool_result 往返、缓存遥测）：
uv run pgcompany-llm-probe primary_reasoning \
  --config configs/llm.example.yaml --confirm-live
```

</details>

*完整指南：[两分钟快速上手](https://sunbohit.github.io/PostgreSQLCompany/zh/getting-started/quickstart/) · [Python API 参考](https://sunbohit.github.io/PostgreSQLCompany/zh/reference/api/) · [CLI 与配置参考](https://sunbohit.github.io/PostgreSQLCompany/zh/reference/cli-and-config/)*

---

<a id="why"></a>

## 2. 为什么要把整家公司放进 PostgreSQL？

把组织状态塞进对话历史、内存字典或零散 JSON 文件时，故障往往不会直接报错，而是悄无声息地演变成越权泄漏、时间污染、连接池打爆和失真打分。PostgreSQLCompany 将五项具名不变量直接焊死在 PostgreSQL 17 存储层：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/mechanism-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/mechanism-light.svg" />
    <img alt="图 1：PostgreSQLCompany 在 Project Meridian 上的核心防线 — 双时态防撤权回退、零侧信道 BM25、零拷贝分叉与附带损伤一票否决" src="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/mechanism-light.svg" width="100%" />
  </picture>
</p>

| 失效模式 | 朴素 Agent 沙盒哪里会漏 | PostgreSQLCompany 的核心机制 |
|---|---|---|
| **1. 撤权回退泄漏** | `doc:budget_cap` 在 `13:00` 为 `@internal` 公开（`v1`），`14:00` 撤权改为仅财务可读（`v2`）。先滤权限再取最新版的查询在 `14:30` 会跳过 `v2` 静默吐出 `v1`。 | **`O(1) Slice-then-Authorize`** — 数据库单调触发器 + 原子回填 `superseded_*`，先锁 `(S, T)` 最新版再做 `INT4[]` 权限交集（`0.077 ms`、零 `Seq Scan`）。 |
| **2. BM25 全局 IDF 统计侧信道** | 仅修改一篇 `actor:maya` 无权查看的私有文档，就会通过分区全局 IDF 与 `avgdl` 微调 Maya 公开搜索的浮点分数。 | **`Zero-Side-Channel BM25`** — ParadeDB 仅做 ACL 过滤召回，[`_query_compiler.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/retrieval/_query_compiler.py) 严格在当前主体可见候选集内自包含重算 Okapi BM25（`0.000000` 漂移）。 |
| **3. 时间穿越、写竞态与长事务打爆** | `14:30` 的 Agent 搜出已入索引的 `15:45` 会议纪要；并行写覆盖版本或重叠排班/月台；事务内等 LLM HTTP 打爆连接池并拖垮 `autovacuum`。 | **`5-in-1 ACID Kernel Commit` 与 `Zero-DB-During-LLM Barrier`** — 四元时间切片 `(S, T)`、`current_epoch` Fencing、`command_receipts` 幂等、`tstzrange` GiST 排他、三段式 `DecisionBarrier` 与角色级 `5s`/`15s` 硬超时。 |
| **4. 附带损伤失明、覆写抹轨与无脑拒答** | Agent 改对了 `doc:meridian_plan`，却顺手篡改 `doc:delivery_checklist`、暗关未授权义务或覆写抹除已泄密草稿，LLM 裁判依然给了 PASS。 | **`Collateral-Damage-Aware SQL Verifier`** — 三联 `REPEATABLE READ READ ONLY` `SQLTaskVerifier` 审计 5 张可变表与不可变 `entity_versions` 写历史对照严格白名单，经自动变异校准（`kill_rate == 1.0`）。 |
| **5. 高成本复制与领域写死** | 做反事实实验要成倍复制大附件；季度续跑被迫篡改历史终态；核心引擎写死在某一套办公聊天克隆体上。 | **`Zero-Copy Counterfactual Fork` 与 `DomainPack` 隔离** — `fork_company()` 与 `continue_company()` 共享 SHA-256 CAS 对象（`0 B` 磁盘复制）并保留不可变血缘；接入另外 2 个行业（`software_eng`、`supply_chain`）内核改动 `0` 行。 |

### 设计空间定位

| 范式 | 状态一致性 | 时态模型 | 权限与检索耦合 | 验证机制 | 主要权衡 |
|---|---|---|---|---|---|
| Prompt / JSON 多主体模拟 | 进程内尽力维护 | 墙钟或轮次序 | 提示词层过滤 | LLM 裁判 / 定性评估 | 叙事自由度高；状态与权限缺乏硬边界 |
| 静态 RAG / QA 语料基准 | 只读静态语料 | 静态或单一时间点 | 召回后过滤或未建模 | 答案匹配 / 评分细则 | 文档规模大；无事务性状态写操作 |
| OS / 浏览器 VM 沙盒 | 真实应用/容器 | 墙钟实时执行 | 应用原生账号 | UI / DOM 或应用检查 | GUI 保真度高；重置重且并发易抖动 |
| **PostgreSQLCompany** | **PG 17 ACID + GiST + Fencing** | **四元时间双时态 `(S, T)`** | **同库 O(1) ACL + 可见集 BM25** | **三联只读 SQL + 五表否决** | **强不变量与亚秒分叉；不做像素级 GUI** |

---

<a id="architecture"></a>

## 3. 架构与内置行业包

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/architecture-light.svg" />
    <img alt="图 2：PostgreSQLCompany 系统架构 — 共享确定性内核、已落地运行时与规划轨道" src="https://raw.githubusercontent.com/sunbohit/PostgreSQLCompany/main/assets/architecture-light.svg" width="100%" />
  </picture>
</p>

### 3.1 环境内核 vs. Agent Harness — 单内核与解耦安装层

PostgreSQLCompany 将**确定性环境与验证内核**同 **Agent Harness** 彻底划界，[`pyproject.toml`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/pyproject.toml) 通过可选 extras 物理隔离运行体积（每次 PR 在独立干净 wheel 虚拟环境中逐一检验）：

- **共享核心（`pgcompany[core]`，已完整落地）** — 零 HTTP / LLM / Web 依赖。包含双时态 ACL 存储、五合一 ACID 提交内核、3 套内置 Domain Pack、**6 轴分层拉丁超立方结构抽样器（`sample_enterprise_structures()`）**、ParadeDB BM25 + `pgvector` 同库混合检索、支持 Overlay 分支的 `read_record_page()` 与可选会话检索工具（`search_records`、`read_record_page` 与累积 `ReadCoverage`）、`EvidenceBundle` + `WITH RECURSIVE` 完备负向证明、`fork_company()`、12 份打包外置 `.md` Prompt 资产（`prompts/`）、随包 Alembic 迁移与 `pgcompany-db-upgrade` CLI、`LocalEnvSession` 与三联 `SQLTaskVerifier` + 自动变异校准器。
- **可选多厂商传输层（`pgcompany[llm]`，已落地）** — 纯 `httpx` 实现（零厂商 SDK），覆盖 5 种原生线协议（`openai_responses`、`openai_chat`、`anthropic_messages`、`openai_embeddings`、`rerank`）、可组合预算/锁定/429 冷却中间件与 `pgcompany-llm-probe`，可与 `[core]` 或 `[env]` 自由组合。
- **路径 A（`pgcompany[env]`，已完整落地）** — 轻量 RLVR 与后训练全栈（零路径 B 与 HTTP SDK 依赖）。完整提供 `examples/quickstart_2min.py`（`0.35 s`）、6 轴程序化轻企业合成器（`20` 家公司 + `120` 道校准任务 `8.86 s` / `$0`）、成对单因子反事实工厂、任意冻结 PG 公司纯只读任务抽取器（`extract_rl_tasks_from_company()`）、三行业五类失败诊断基准（`benchmarks/cross_domain_model_diag.py`）、**8 槽预创建池化 `UNLOGGED` Overlay（`pg_class_delta = 0`、O(1) `TRUNCATE`、64 并发 `320/320` 全过）**、纯标准库 **OpenEnv（HTTP/WS，含 `POST /read_page` 与 WS `read_page`）与 MCP `2025-06-18`（含 `env_read_page`）Gym 服务**（含双层 `SplitTagFirewall` 与统一带外读取审计）、**`ToolShellRandomizer`**、懒加载 `pyarrow` **Apache Parquet + 严格 OpenAI RFT / 单 Prompt 反事实 DPO / `verl`·`TRL`·`OpenRLHF` Manifest 数据工厂**与三尺跨域迁移基准（`benchmarks/eval_cross_domain_transfer.py`）。
- **路径 B（`pgcompany[platform]`，核心运行时、控制面与评测出题/成绩单已落地 · 扩容层规划中）** — 长周期虚拟时间模拟与评测平台。现已落地 `LLMDecisionAdapter`、三层 `actor_memories` + 五项压缩保真、无争用 zstd 分段日志 `log_segments` 与 Spool 熔断、`DiscreteEventScheduler` + `DecisionBarrier`、五步原子 `bootstrap_company()`、**零拷贝续篇演化（`continue_company()`）**、**三阶段受限 Director**（`operations/director.py`）、**双视角只读 Inspector**（`operations/inspector.py`）、**四路径扎根任务生成引擎**（`evaluation/`：双透镜 `EvidenceAuthoringSession`、`BoundedUserSimulator`、非阻断四维 `QualityFacets`、字节级 `slot_constrained` 改写、联合 TV 控制、证据图挖掘与 `FOR UPDATE SKIP LOCKED` 分片），以及**五维分层 `pass^k`/`pass@k` 成绩单与防偏置裁判校准**（`scorecard.py`、`reliability.py`、`judge_calibration.py`）。下一步：`pgcompany-create` 极简 CLI/薄门面、五维体检、`COPY BINARY` ETL 与企业归档 Zoo、Prefix-Cache 网关与 Pilot Light 灾备。

### 3.2 八大内核原语、三套内置行业包与 11 条静态规则（`R1`–`R11`）

内核主表不含任何行业专用列，全部行业语义经 `DomainPack` 协议构建在八个通用原语之上（`Org/Group`、`Actor`、`Entity/Version`、`Edge`、`ACL`、`Reservation`、`Obligation`、`Command/Event`）。角色永不接触裸 CRUD 或 SQL 接口；`tool_compile` 确定性注入内核可信身份与时钟，并自动剥离可伪造键（`sender`、`actor_id`、`occurred_at`）。

| Domain Pack | 状态 | 实体类型 | 业务语义工具 | 强制领域不变量 |
|---|---|---|---|---|
| `knowledge_collab` | 已实现 | `message`, `document`, `doc_comment`, `meeting`, `meeting_minutes`, `transcript`, `approval_request`, `venue_receipt`（8） | `read_record`, `send_message`, `publish_document`, `update_document_acl`, `rename_document`, `comment_on_document`, `delete_document_comment`, `schedule_meeting`, `cancel_meeting`, `complete_meeting`, `publish_meeting_transcript`, `record_venue_action`, `approve_request`, `manage_group_membership`（14） | 已发消息不可变、多跳转发溯源与邮件组发送快照；不可伪造派生文档操作账本（改权限/改名 ≠ 改正文）与 `doc_comment` 不授新权的 `@mentions`；会议三阶段时序（`[start, end)` GiST 排他、可审计取消、会后 `transcript` 硬限 `available_at >= end_at`）；仅与会者可见的非数字场所回执 `venue_receipt`（`is_written_publication=False`）；禁止自批 |
| `software_eng` | 已实现 | `issue`, `pull_request`, `code_review`, `release`, `oncall_shift`（5） | `read_record`, `create_issue`, `disclose_issue`, `open_pull_request`, `submit_code_review`, `merge_pull_request`, `create_release`, `schedule_oncall_shift`, `cancel_oncall_shift`（9） | 跨原作者与代码贡献者禁自批；新 `head_sha` 自动作废旧审批；原子合并关闭关联 Issue；部署窗与值班 `tstzrange` 排他；`space:secops` 外部漏洞报告隔离 |
| `supply_chain` | 已实现 | `rfq`, `vendor_quote`, `purchase_order`, `inventory_lot`, `shipment_slot`（5） | `read_record`, `issue_rfq`, `submit_vendor_quote`, `approve_purchase_order`, `allocate_inventory_lot`, `reserve_warehouse_dock`, `cancel_warehouse_dock`（7） | `procurement_approver` 角色鉴权 + RFQ `budget_cap_usd` 硬上限守卫与 PO 审批义务核销；`inventory_lot` 乐观锁与 `max_units` 分配上限守卫；仓库月台 `[start, end)` `tstzrange` GiST 排他锁；外部供应商报价隔离 |

连续接入 `software_eng` 与 `supply_chain` 两个异构行业包对 `contracts/`、`kernel/`、`simulation/`、`agents/` 与 `evaluation/` 的改动行数为 **0**。[`scripts/check_architecture.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/scripts/check_architecture.py) 在每次提交强制校验 **11 条静态规则（`R1`–`R11`）**：`R1` 纯净 `contracts/`、`R2` `agents/` 禁导 `store/`（`R2-AGENTS-NO-STORE`）且禁导底层 HTTP/LLM SDK（`R2-AGENTS-NO-TRANSPORT`）、`R3` 只读 `evaluation/`、`R4` `operations/` 经 `kernel/`、`R5` 隔离 `domains/`、`R6` `[core]`/`env_adapters/` 白名单隔离、`R7` 禁止运行时读写 `.gitignore` 目录、`R8` 单文件行数门禁（`> 800` 告警、`> 1,200` 阻断）、`R9-LLM-PURE-TRANSPORT`、`R10-PROMPTS-PURE`，以及 **`R11-DIRECTOR-NO-EVAL-SECRETS`**（全图 BFS 传递导入与 `task_cases` 隔离防火墙，彻底阻断 Director/Inspector 接触评测机密）。

*架构与轨道指南：[系统架构总览](https://sunbohit.github.io/PostgreSQLCompany/zh/architecture/overview/) · [行业领域包](https://sunbohit.github.io/PostgreSQLCompany/zh/architecture/domain-packs/) · [路径 A：RLVR 与 Overlay](https://sunbohit.github.io/PostgreSQLCompany/zh/guides/rlvr-and-overlay/) · [路径 B：仿真与控制面](https://sunbohit.github.io/PostgreSQLCompany/zh/guides/simulation-and-ops/) · [任务生成与刻面](https://sunbohit.github.io/PostgreSQLCompany/zh/guides/task-authoring-and-facets/)*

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

### 4.2 核心命题与提交护栏

- **命题 1（`O(1) Slice-then-Authorize`）**：数据库单调 `(commit_seq, available_at)` 触发器与原子回填 `superseded_*`，将双时态锁版本化简为先于 `INT4[]` 权限交集的纯行级谓词——零 `DISTINCT ON` 排序、零撤权回退。
- **命题 2（`Zero-Side-Channel BM25`）**：PostgreSQL 先完成双时态 ACL 前置召回，随后 [`_query_compiler.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/retrieval/_query_compiler.py) 严格在当前主体可见候选集内自包含重算 Okapi BM25（`|V_p(q)| ≤ K_cand` 时漂移严格为 `0.000000`）。
- **`5-in-1 ACID Kernel Commit` 与 `Zero-DB-During-LLM Barrier`**：每次写入均在 `< 5 ms` 短事务内完成（[`commit.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/kernel/commit.py)），涵盖 `current_epoch` Fencing、`command_receipts` 幂等、字典序乐观锁、`[start, end)` `tstzrange` GiST 排他、同步 `search_chunks` 覆写及角色级 `5s`/`15s` 硬超时。

<details>
<summary>展开形式化推导、精确边界条件与现网生产观察 SQL（<code>readonly.py</code>）</summary>

#### 命题 1 — `O(1) Slice-then-Authorize`

每条实体版本区分四个时间坐标：`occurred_at`（`t_occ`）、`available_at`（`t_avail`）、`effective_time`（`t_eff`）与 `commit_seq`（`s`），每次读操作锚定 `(c, p, S, T, π)`。触发器 `trg_entity_versions_monotonic` 保证同实体相邻版本 `v_i < v_{i+1}` 满足 `s_i < s_{i+1} ∧ t_avail,i ≤ t_avail,i+1`。提交 `v_{i+1}` 时，内核在同一事务内原子回填 `(s_i^sup, t_i^sup) ← (s_{i+1}, t_avail,i+1)` 到 `v_i`（最新版保持 `NULL`）。则 `v_i` 是 `(S, T)` 下的唯一最新有效版本当且仅当：

```text
s_i ≤ S  ∧  t_avail,i ≤ T  ∧  (s_i^sup IS NULL  ∨  s_i^sup > S  ∨  t_i^sup > T)
```

将该纯行级谓词与紧凑 `INT4[]` 权限交集（`acl_tokens && principal_tokens`，`intarray` `gin__int_ops` 索引）合取，在数学上严格等价于先锁定 `(S, T)` 最新版本、再对主体 `p` 鉴权。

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

- 动态容器（频道、项目空间）成员变更仅更新 `principal_token_sets`（零历史实体重写）；历史切片在 `(S, T)` 上带环检测递归还原当时的活跃成员集合。邮件组在发送瞬间展开收件人并冻结写入 `acl_tokens`。

#### 命题 2 — `Zero-Side-Channel BM25` 与精确边界前提

设 `c'` 与 `c` 仅在主体 `p` 于 `(S, T)` 无权读取的实体 `e'` 上不同。常规全文索引跨分区全量行计算全局 `IDF` 与 `avgdl`，修改 `e'` 会侧漏为可见命中结果的浮点分数偏移。PostgreSQLCompany 在库内执行双时态 ACL 过滤召回（`ParadeDB` `pg_search` + `pgvector 0.8+` `hnsw.iterative_scan='relaxed_order'`），严格在当前主体的可见候选集内重算 Okapi BM25，并将返回水位裁剪至 `min(raw_seq, snapshot_seq)`。

**精确边界前提**：`0.000000` 严格字节级非干扰在 BM25 分支满足 `|V_p(q)| ≤ K_cand` 时成立；混合检索模式下，近似 `pgvector` HNSW 向量分支共享分区图拓扑，修改无权向量时可能引入轻微的近似图拓扑边界效应。

#### `5-in-1 ACID Kernel Commit` 与 `Zero-DB-During-LLM Barrier`

[`src/pgcompany/kernel/commit.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/kernel/commit.py) 在单短事务内执行：(1) `companies.current_epoch` 存储级 Fencing（僵尸节点立即报 `StaleEpochError`）；(2) 按 `payload_sha256` 校验的强幂等 `command_receipts`；(3) 字典序多实体 `expected_version` 乐观锁与 `[start, end)` `tstzrange` GiST 排他（`WHERE is_active`）；(4) 原子写入 `entity_versions`、同步回填 `search_chunks` 前版 `superseded_*`、`entity_edges`、`events`、`obligations`、`action_ledger` 与 `outbox(topic='search_embed')`；(5) `DecisionBarrier` 三段式零长事务执行、角色级 `idle_in_transaction_session_timeout = '5s'` / `statement_timeout = '15s'`、PgBouncer 事务池、`> 64 KiB` 二进制走 SHA-256 CAS，以及库外 zstd 分段日志 `log_segments`。

</details>

*带双时态 ACL 与提交流水线图解的完整说明：[核心原理与不变量](https://sunbohit.github.io/PostgreSQLCompany/zh/getting-started/concepts/)*

---

<a id="evaluation"></a>

## 5. 实证评估与规模成本账

以下全部数据库实测数据均采集自单机 Docker 运行的 PostgreSQL 17.12（`paradedb/paradedb:0.28.4-pg17`、`pgvector 0.8.7`、`btree_gist 1.7`、`intarray`）与 PgBouncer（`transaction` 池模式）。

### 5.1 同库混合检索基准（10,000 文档，5 轮中位数）

负载：10,000 文档经 `COPY` 导入并附 `HALFVEC(384)` 向量，纯净 Partial HNSW 计划（零 `Seq Scan` / 零 `Incremental Sort`），执行 5 轮 `uv run python scripts/bench_retrieval.py --docs 10000` 取中位数（`EmbedWorker` 微批回填中位数：`128 chunks` 耗时 `183.2 ms` ≈ `699 chunks/s`）：

| 查询场景 | 缓存层级 | `embed_ms` | `sql_ms` | `rerank_ms` | `render_ms` | `total_ms` |
|---|---|---:|---:|---:|---:|---:|
| 冷查实时混合检索 | `computed` | `4.63` | `42.79` | `0.00` | `0.08` | `50.31` |
| 温查实时混合检索（L2 PG `UNLOGGED` 缓存） | `pg_cache` | `1.16` | `37.26` | `0.00` | `0.08` | `40.49` |
| 热查实时混合检索（L1 进程 LRU 缓存） | `lru` | `0.03` | `35.83` | `0.00` | `0.12` | `36.02` |
| 精确代码短语 + 词法重排（`HP-2601`） | `computed` | `4.95` | `34.02` | `0.09` | `0.02` | `43.10` |
| 历史双时态切片（`seq=1`） | `lru` | `0.03` | `59.95` | `0.00` | `0.08` | `60.08` |

### 5.2 合成吞吐、CI 质量门禁与变异证明

- **零 LLM 跨三行业批量合成**：一次性合成 **`20` 家正交公司**（覆盖 `knowledge_collab`、`software_eng`、`supply_chain`），含五项纯只读结构闭合审计与 **`120` 道变异校准反事实任务**，在真机 PostgreSQL 17 上总耗时仅 **`8.86 s`（`$0`）**。
- **CI 测试规模（`446` 项）**：`266` 项离线单元测试（`--disable-socket`）、`162` 项真机 PostgreSQL 17 集成测试（含 40 表零僵尸与零 `idle in transaction` 收尾审计）以及 `18` 项 Project Meridian 黑盒验收测试（GitHub Actions `ubuntu-latest` 实测 `~0.8–0.9 s`、`$0` 模型费）。
- **工程卫生与变异证明**：全局 `filterwarnings = ["error"]`、`mypy --strict` 且 `src/`、`scripts/`、`examples/`、`benchmarks/` 全部 **`0` 处 `# type: ignore`**、`[core]` / `[env]` / `[llm]` 三隔离 wheel 校验，以及 `SQLTaskVerifier` 跨三行业 `kill_rate == 1.0`（无牙齿断言自动拦截）。

<details>
<summary>展开详细实测：双时态 <code>EXPLAIN ANALYZE</code>、1 万实体零拷贝分叉与真机 LLM 运行时证据</summary>

#### 双时态查询计划（5,000 多版本行，[`test_observe_explain_plans.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/tests/integration/test_observe_explain_plans.py)）

| 查询路径 | 主索引执行计划 | `shared hit` | 执行耗时 | `Seq Scan` |
|---|---|---:|---:|:---:|
| `FRONTIER_CHECK_SQL` | 3× `Index Only Scan`（`idx_ev_superseded_avail`, `idx_gm_avail`, `idx_gm_superseded_avail`，`Heap Fetches: 0`） | 4 | `0.032 ms` | 0 |
| `LIVE_OBSERVE_SQL` | `Bitmap Index Scan` 命中 `idx_ev_live_acl_gin` | 3 | `0.077 ms` | 0 |
| `BITEMPORAL_OBSERVE_SQL` | `Index Scan` 命中 `entity_versions_company_id_commit_seq_entity_id_key` | 12 | `0.157 ms` | 0 |

#### 逻辑快照与零拷贝分叉（10,000 实体 + 50 MiB CAS，[`test_snapshot_and_fork_pg.py`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/tests/integration/test_snapshot_and_fork_pg.py)）

| 操作 | 隔离与并发机制 | 实测耗时 | CAS 磁盘增量 |
|---|---|---:|---:|
| `create_logical_snapshot()` | 单行 MVCC 写入（不对 `companies` 加 `FOR UPDATE` 阻塞锁） | `6.06 ms` | `0 B` |
| `fork_company()` | 服务端 `INSERT ... SELECT` 于 `REPEATABLE READ` + 有界 `SerializationFailure` 重试；按 `binary_sha256 ASC` 递增 `ref_count` | `398.4 ms` | `0 B`（`ref_count: 1 -> 2`） |

#### 真机 LLM 运行时、零长事务与 Prefix Cache 实测证据（真机 PG 17 + 真实 Azure OpenAI 部署）

| 运行时属性 | 实测方式 | 实测结果 |
|---|---|---|
| **8s 慢 LLM 双向零长事务门禁** | `8.0 s` 模拟慢模型期间每 `200 ms` 并发轮询 `pg_stat_activity`（`>= 20` 次）+ 反例事务内 `sleep(6.0)` | 慢模型期间 `idle in transaction` 最大值恒为 **`0`**；事务内 `sleep(6.0)` 被 PG **`5 s`** 超时直接击杀 |
| **零厂商 SDK `pgcompany[llm]`** | `[core]` / `[env]` / `[llm]` 三隔离 wheel 安装检验 + 真机 `pgcompany-llm-probe --confirm-live` 双协议体检 | `[core]` / `[env]` 零 `httpx` 与厂商 SDK；`openai_responses` 与 `openai_chat` 均 **`4/4`** 通过 |
| **真机 Azure OpenAI 多主体闭环** | 真机 PG 17 + 真实 Azure OpenAI 部署：Meridian T1 E2E + 5 人跨时区（`Asia/Shanghai` / `America/Los_Angeles`）含零负荷成员与外部客户 | KV Prefix Cache 命中率 **`82.3%`**（T1，`$0.000981`）与 **`99.8%–99.9%`**（5 人闭环，总费 **`$0.005775`**）；`load_ratio=0.0` 成员直接输出 `WAIT:no_actionable_work` 零灌水；外部客户按“谁发信、谁写信”零内部泄漏 |
| **256 KiB 断网 Spool 熔断与 PG 零正文** | 对象存储断网 + `256 KiB` Spool 上限连续灌入 `960 KiB` 高熵载荷 + `pg_tables` 动态扫描全库 28+ 张 PG 表 | 每步物理盘占 **`<= 256 KiB`**；**`60/60`** `llm_usage` 零丢失且精确守恒（`surviving + dropped == 60`）；PG 全表与 `DEBUG` 日志 **`0`** 条原始回答落库 |

</details>

### 5.3 规模成本与零拷贝复用账（500 人 / ~15 万实体）

由于 PostgreSQLCompany 将**一次性企业生成**与**下游零拷贝复用**物理分离，生成成本可在无限次评测、反事实对照与 RL 训练间分摊：

| 生成方式（500 人 / ~15 万实体） | 口径 | 预估成本 | 耗时 | 下游复用支出 |
|---|---|---|---|---|
| **纯程序化**（`sample_enterprise_structures` + 确定性模板） | 实测内核 / 500 人规模建模 | **`$0`** | 分钟级 | `$0` |
| **混合模式**（程序化批种子 + 真实多主体模拟） | 建模估算（分层路由 + ≥90% 前缀缓存） | **`~$400–$550`** | `1–3 h` | `$0` |
| **100% 满血多主体模拟**（分层模型路由） | 建模估算 | **`~$1.1k–$1.6k`** | 数小时 | `$0` |
| **下游无限复用**（`fork_company()`、`continue_company()`、池化 `UNLOGGED` Overlay） | 实测（`fork_company`：`398.4 ms` / `0 B` CAS @ 10k） | **`$0`** | 毫秒–秒级 | 无限评测 / RL Rollout |

*完整实测表、硬件口径与复现方法：[实证基准](https://sunbohit.github.io/PostgreSQLCompany/zh/benchmarks/)*

---

<a id="status"></a>

## 6. 状态、开发与引用

### 6.1 实现状态

| 轨道 / 模块 | 状态 | 范围与核心实现 |
|---|---|---|
| **核心：Schema、触发器与 CAS** | 已实现 | 28 张核心表 + 12 张池化 `UNLOGGED` 叠加表（96 张叶子分区）、11 个 Alembic 迁移（`0001`–`0011`）、5 组触发器、SHA-256 CAS、`store_map`、严格配置 CLI（`pgcompany-config-migrate`） |
| **核心：ACID 提交与 `observe()`** | 已实现 | 五合一提交、`current_epoch` Fencing、`tstzrange` GiST 排他、O(1) 双时态 `observe()`、`INT4[]` ACL |
| **核心：Domain Pack、会话与分叉** | 已实现 | `knowledge_collab`（14 工具 / 8 实体，含强类型协作载体与非数字场所 `venue_receipt`）、`software_eng`（9 工具 / 5 实体）、`supply_chain`（7 工具 / 5 实体，零内核改动）、`LocalEnvSession`、18 项黄金套件、逻辑快照与零拷贝 `fork_company()` |
| **核心：混合检索、证据包与三联 SQL 验收** | 已实现 | `PgHybridRetriever` + `_pg_sql.py`（纯净 HNSW + 可见集 BM25）、异步 `EmbedWorker`、支持 Overlay 分支的 `read_record_page(at=...)` + 可选会话检索工具（`search_records`、`read_record_page` 与累积 `ReadCoverage`）、不可变 `EvidenceBundle`、`WITH RECURSIVE` 完备负向证明、七要素 `TaskContract`、三联 `SQLTaskVerifier` 与自动变异校准（`kill_rate == 1.0`） |
| **路径 A：程序化合成、任务抽取与跨行业诊断** | 已实现 | `examples/quickstart_2min.py`（`0.35 s`，纯 `[core]`）、6 轴程序化轻企业合成器（`20` 家公司 + `120` 道校准任务 `8.86 s` / `$0`）、成对单因子反事实工厂、任意 PG 公司纯只读 `extract_rl_tasks_from_company()`、五类失败归因与 `infra_error` 严格隔离，以及 36 题 `benchmarks/cross_domain_model_diag.py` |
| **运行时：多厂商 LLM、记忆与分段日志** | 已实现 | `pgcompany[llm]`（仅 `httpx` 的 5 套线协议驱动 + `pgcompany-llm-probe`）、`LLMDecisionAdapter`、三层 `actor_memories` + 五项压缩保真、无争用 zstd `log_segments` 与 `256 KiB` Spool 熔断 |
| **运行时：虚拟调度、初始化与续跑** | 已实现 | `DiscreteEventScheduler`（0 ms 空窗跳跃）、三段式 `DecisionBarrier`、SHA-256 命名随机流、12 份打包外置 `.md` Prompt（`prompts/`）、6 轴 LHS `sample_enterprise_structures()`、跨时区 `ActorLocalClock`、五层工作供给、五步原子 `bootstrap_company()` 与零拷贝 `continue_company()` |
| **运行时：受限 Director 与双视角只读 Inspector** | 已实现 | 三阶段生命周期锁定的 `operations/director.py`（设计态开跑门禁、纯 `READ ONLY` 五步运行态阻滞诊断、受权供给刺激与死区/冷却权重微调、终态只读锁、不可变 `control_interventions` 审计）、`operations/inspector.py`（主体视角与因果审计双镜 + `explain_visibility_gap()`），由 `R11-DIRECTOR-NO-EVAL-SECRETS` 隔离 |
| **路径 A：`pgcompany[env]` RL 并发、OpenEnv/MCP 与轨迹数据工厂** | 已实现 | 8 槽池化 `UNLOGGED` Overlay（`pg_class_delta=0`、O(1) `TRUNCATE`、64 并发 `320/320` 全过）、纯标准库 `OpenEnvServer`（HTTP/WS，含 `/read_page`）与 MCP `2025-06-18` `MCPToolGateway`（含 `env_read_page`）及 `SplitTagFirewall` 与统一读取审计、`ToolShellRandomizer`、懒加载 `pyarrow` Parquet + 严格 RFT / 单 Prompt 反事实 DPO / RLVR Manifest 导出，以及三尺 `benchmarks/eval_cross_domain_transfer.py` |
| **路径 B：四路径任务生成、成绩单与裁判校准** | 已实现 | 双透镜 `EvidenceAuthoringSession` + `BoundedUserSimulator`、非阻断四维 `QualityFacets`、字节级 `slot_constrained` 改写、联合 TV 控制、证据图挖掘、`FOR UPDATE SKIP LOCKED` 分片（`task_cases_repo`），以及五维分层 `pass^k`/`pass@k` 成绩单与防偏置语义裁判校准（`scorecard.py`、`reliability.py`、`judge_calibration.py`） |
| **路径 B：CLI 门面、体检与集群扩容** | 规划中 | `pgcompany-create` 极简 CLI 与 Python 薄门面（`create_company` / `run_company_simulation`）、五维体检、`COPY BINARY` ETL 与企业归档 Zoo、双队列 `SKIP LOCKED`、Prefix-Cache 网关与 Pilot Light 灾备 |

### 6.2 本地开发与 CI 验证

贡献者可在本地运行与 GitHub Actions 完全一致的质量门禁：

```bash
# 快速门禁：ruff（含安全规则）、mypy --strict（0 type: ignore）、11 条规则、266 项单测
uv run python scripts/ci_local.py fast

# 真机 PG 17 门禁：Alembic 往返校验、162 项集成 + 18 项黄金验收（共 446 项）
uv run python scripts/ci_local.py pg

# 10,000 文档同库冷/温/热混合检索基准
uv run python scripts/bench_retrieval.py --docs 10000

# 本地预览双语在线文档站（MkDocs Material + mkdocstrings）
uv sync --python 3.12 --extra docs --extra llm && uv run mkdocs serve
```

### 6.3 范围、设计权衡与非目标

- **单企业提交串行化**：锁定 `companies` 单行分配 `commit_seq` 消除了跨企业序列争用并保障严格因果全序，代价是同一企业内的并发写入在提交点串行化。
- **可见集 BM25 与近似 HNSW 的边界**：在授权候选集上重算 Okapi BM25 在 `|V_p(q)| ≤ K_cand` 时保证 `0.000000` 字节级非干扰；混合检索模式下，跨分区共享的近似 `pgvector` HNSW 图拓扑可能存在轻微近似边界效应。
- **不做像素级 GUI 仿真**：智能体通过强类型领域语义工具行动，而非渲染浏览器或桌面操作系统，与 GUI/OS 基准互补。
- **单节点实测边界**：[第 5 节](#evaluation) 的数据库延迟数字均来自单机 Docker 环境（`5k`–`10k` 合成规模）；500 人成本表已明确区分“建模估算”与“实测数据”。多企业集群饱和压测（`50+` 并发企业、`100k+` 实体、只读副本分流与 Pilot Light 跨区演练）属于后续分布式平台扩容阶段的工作。

### 6.4 仓库结构

<details>
<summary>展开完整目录树（<code>src/pgcompany/</code>、<code>examples/</code>、<code>benchmarks/</code>、<code>tests/</code>）</summary>

```text
PostgreSQLCompany/
├── alembic/                 # 11 个迁移（0001–0011）：28 张核心表 + 12 张池化 UNLOGGED 叠加表（96 分区）、触发器、BM25 与 HNSW
├── assets/                  # 明暗双主题编辑部风格 SVG（wordmark、journey、mechanism、architecture）与 social-preview.png
├── benchmarks/              # 36 题五类失败诊断、64 并发 Overlay 压测与三尺跨域迁移基准
├── configs/                 # 严格版本化配置模板（local.example.yaml, llm.example.yaml）
├── docs/                    # 双语 MkDocs Material 文档站源码（EN 与简体中文，发布至 GitHub Pages）
├── examples/                # 纯 [core] 0.35s 零 Key 端到端演示（quickstart_2min.py）
├── infra/postgres/          # 扩展初始化与角色级 5s/15s 硬超时护栏（init.sql）
├── mkdocs.yml               # MkDocs Material + mkdocstrings + static-i18n 站点配置
├── src/pgcompany/
│   ├── py.typed             # PEP 561 类型注解包标记
│   ├── contracts/           # 纯契约：config、kernel、observation、evidence、verification、llm、bootstrap、operations 与 6 轴 LHS 采样器
│   ├── prompts/             # 12 份打包外置 .md Prompt 资产（5 智能体 + 7 评测）+ 严格 {{var}} 加载器（R10-PROMPTS-PURE）
│   ├── store/               # 连接池、migrate（pgcompany-db-upgrade）、kernel_repo、readonly、overlay、task_cases_repo、verify/inspector、fork、CAS、log_segments
│   ├── kernel/              # 五合一 ACID 提交、Fencing、INT4[] ACL、memories 门禁、tstzrange 预约、tool_compile
│   ├── domains/             # 3 套可插拔行业包：knowledge_collab/ (14)、software_eng/ (9)、supply_chain/ (7) — 共 30 工具，0 内核改动
│   ├── retrieval/           # PgHybridRetriever、_pg_sql、可见集 BM25、EmbedWorker、Overlay record_reader、session_tools、EvidenceBundle、completeness
│   ├── evaluation/          # SQLTaskVerifier、四路径出题、双透镜 authoring、QualityFacets、slot_rewrite、distribution、suite_worker、scorecard、reliability、judge_calibration
│   ├── llm/                 # 可选 [llm]：5 套纯 httpx 线协议驱动、鉴权、预算/锁定/冷却中间件、pgcompany-llm-probe
│   ├── agents/              # EnvSession、LocalEnvSession（含可选检索工具）、参考 LLMDecisionAdapter、三层记忆、context_builder、compaction
│   ├── simulation/          # observe()、DiscreteEventScheduler、DecisionBarrier、NamedRNG、local_clock、work_supply、arrivals、bootstrap、continue_company
│   ├── env_adapters/        # 路径 A [env]：procedural_synth、counterfactual_factory、OverlayStoreAdapter、OpenEnv/MCP 服务、ToolShellRandomizer、Parquet/RFT/DPO 工厂
│   └── operations/          # 受限三阶段 director.py 与双视角只读 inspector.py（规划中：ETL、SKIP LOCKED、API）
├── scripts/                 # 统一 CI 入口（ci_local.py）、11 规则静态架构检查（R1–R11）、bench_retrieval.py
├── tests/                   # unit/ (266)、integration/ (162 真机 PG 17)、acceptance/ (18 项黄金反事实与崩溃检查) — 共 446 项
└── .github/workflows/       # ci-fast.yml（静态门禁 + wheel/sdist 构建 + 隔离 + gitleaks）、ci-pg.yml（真机 PG 17）、docs.yml（Pages）、release.yml（OIDC PyPI）
```

</details>

### 6.5 引用与开源协议

```bibtex
@software{postgresqlcompany2026,
  title   = {PostgreSQLCompany: A Bitemporal, Access-Controlled PostgreSQL 17 Kernel for Organization Simulation and Verifiable Agent Evaluation},
  author  = {PostgreSQLCompany Contributors},
  year    = {2026},
  url     = {https://github.com/sunbohit/PostgreSQLCompany},
  license = {Apache-2.0}
}
```

基于 **Apache License 2.0** 协议开源，详见 [`LICENSE`](https://github.com/sunbohit/PostgreSQLCompany/blob/main/LICENSE)。
