---
title: 架构总览
description: 以单一极简 PostgreSQL 17 确定性内核同时支撑轻量化 RLVR 沙盒与长周期仿真平台，建立 8 个领域无关原语、分层存储与 11 条静态依赖红线。
---

# 系统架构总览

PostgreSQLCompany 通过**“一个极简共享确定性内核 × 两条物理可解耦消费路径”**，同时满足两类看似冲突的需求——既可以作为**极轻、可嵌入的开源评测与 RLVR 后训练环境**，也可以平滑演进为**团队级长周期多主体模拟与评测平台**。

![图 4：PostgreSQLCompany 总体架构——共享确定性内核与双解耦消费路径](../assets/images/architecture-light.svg#only-light)
![图 4：PostgreSQLCompany 总体架构——共享确定性内核与双解耦消费路径](../assets/images/architecture-dark.svg#only-dark)
<p class="pgc-caption">图 4. 共享 PostgreSQL 17 确定性内核与解耦的路径 A（<code>pgcompany[env]</code>）、路径 B（<code>pgcompany[llm]</code> + <code>pgcompany[platform]</code>）。路径 B 演化冻结的富背景企业可零修改直接交由路径 A 复用。</p>

---

## 1. 单内核 × 双解耦路径

每次 Pull Request 都会在**独立隔离的 wheel 虚拟环境**中分别验证 `pgcompany[core]`、`pgcompany[env]` 与 `pgcompany[llm]`，杜绝隐性依赖泄漏：

- **共享极简核心（`pgcompany[core]`）**——零 HTTP / LLM / Web 框架依赖。包含双时态 ACL 存储、五合一 ACID 提交内核、3 套内置行业 Domain Pack（`knowledge_collab`、`software_eng`、`supply_chain`）、6 轴分层拉丁超立方结构抽样器、ParadeDB BM25 + `pgvector` 混合检索、字符定位分页读取、内容哈希绑定的 `EvidenceBundle`、`WITH RECURSIVE` 完备性缺失证明、零拷贝 `fork_company()`、外置 `.md` Prompt 资产底座、`LocalEnvSession` 以及三联 `SQLTaskVerifier` + 自动化变异校准。
- **可选多厂商传输层（`pgcompany[llm]`）**——纯 `httpx` 实现（`0` 厂商 SDK），原生支持 5 种协议方言（`openai_responses`、`openai_chat`、`anthropic_messages`、`openai_embeddings`、`rerank`）、可组合预算/模型钉死/429 冷却中间件与 `pgcompany-llm-probe` 体检工具。
- **路径 A（`pgcompany[env]`）**——完整的轻内核开源沙盒与 RLVR 后训练栈，**严禁依赖路径 B 重平台模块或任何 HTTP/Web 框架**（仅懒加载 `pyarrow` 用于 Parquet 导出）。已全量交付 6 轴程序化轻公司合成器（`8.86 s` / `$0` 产出 20 家公司 + 120 道校准题）、成对单因子反事实任务工厂、只读抽题器 `extract_rl_tasks_from_company()`、跨行业五类失败诊断、**预建 8 槽池化 `UNLOGGED` Overlay**（96 张叶子分区，64 并发通过）、**纯标准库 `OpenEnvServer`（HTTP/WS）与 `MCPToolGateway`（`2025-06-18`）**及双层 `SplitTagFirewall`、可选 `search_records` / `read_record_page`（`POST /read_page`、`env_read_page` 与诚实 `read_scope`）、**`ToolShellRandomizer`** 以及 **Parquet / RFT / 单 Prompt 反事实 DPO 离线数据工厂**。
- **路径 B（`pgcompany[platform]`）**——长周期虚拟时间仿真与评测平台。已落地 `LLMDecisionAdapter`、三层 `actor_memories` + 五点压缩保真、无争用 zstd `log_segments` + Spool 熔断、`DiscreteEventScheduler`（0 ms 空窗跳跃）+ 三段式 `DecisionBarrier`、原子五步 `bootstrap_company()`、零拷贝跨季续写 `continue_company()`、三阶段受限 `Director`、双透镜只读透视器 `Inspector`（含确定性 `explain_visibility_gap()`），以及**双透镜四路径评测任务生成体系**（字节级槽位改写、边际 + 成对联合 TV 控制、非阻断四维 `QualityFacets`、成对盲答防误杀与 `FOR UPDATE SKIP LOCKED` 多 Worker 分片）。

---

## 2. 八个领域无关的通用内核原语

内核主表**不包含任何行业专用列**（绝不硬编码 `pr_branch`、`po_currency` 或 `email_cc`）。任意行业组织均由 8 个通用原语组合表达：

| # | 内核原语 | 内核永久负责 | `DomainPack` 插件注入 |
|---|---|---|---|
| **1** | **`Org / Group`** | 双时态组织单元、团队、动态容器与递归隶属关系 | 行业部门拓扑模板、容器与邮件组发信规则 |
| **2** | **`Actor`** | 永久 `actor_id`、内外/系统三类分账计数、时区与本地工时窗口 | 岗位说明、能力画像与审批权力边界 |
| **3** | **`Entity / Version`** | 不可变多版本存储、乐观锁、四类时间、`O(1)` 取代指针、CAS 指针、`origin_kind` | 具体 `entity_type`、Pydantic 结构化 `metadata`、可变性策略 |
| **4** | **`Edge`** | 带类型有向双时态边、防环检查与 `WITH RECURSIVE` 图遍历 | 合法边语义（`review_of`、`attaches`、`quote_for`）及端点校验 |
| **5** | **`ACL`** | 紧凑 `INT4[]` 令牌（`gin__int_ops`）、零写放大容器权限、发信时刻冻结快照 | 默认可见性策略与基于角色的写入门禁 |
| **6** | **`Reservation`** | `[start, end)` `tstzrange` GiST 排他约束（`WHERE is_active`）与审计取消 | 资源种类（会议室、值班、发布窗口、仓库月台） |
| **7** | **`Obligation`** | 仅允许通过已提交 `witness_commit_seq` 闭合的承诺账本 | 哪些业务动作开启、履行或超时关闭义务 |
| **8** | **`Command / Event`** | `command_receipts` 幂等、`current_epoch` Fencing、因果血缘与 Outbox | 语义业务工具集与确定性 `tool_compile` |

---

## 3. 分层存储边界：各司其职

PostgreSQL 只承担真正需要 **ACID 一致性、双时态索引与关系连接** 的热数据，坚决拒绝会拖垮关系库的负载：

| 数据类型 | 存储介质 | 工程红线 |
|---|---|---|
| 热业务状态、ACL、边、预约、义务账本 | **PostgreSQL 17**（按 `company_id` 哈希分区） | 单事务 `< 5 ms`；严禁事务内等 LLM |
| 混合检索分块（`pg_search` BM25 + `pgvector` `HALFVEC(384)`） | **PostgreSQL 17**（同步取代 + Outbox 异步 `EmbedWorker`） | 钳制水位；绝不返回陈旧索引行 |
| 高并发 RL Rollout 分支增量 | **PostgreSQL 17 `UNLOGGED` Overlay 池**（8 槽 × 12 表） | 零 WAL；零 `pg_class` DDL；O(1) `TRUNCATE` 回收 |
| 大于 `64 KiB` 的附件与二进制 | **内容寻址对象存储（CAS）**（`blobs/ab/cd/<sha256>`） | 不可变；`fork_company()` / `continue_company()` `0 B` 复制 |
| 全量 LLM 调用日志与轨迹流 | **库外 `zstd` 分段 `log_segments`** + `256 KiB` Spool 熔断 | 严禁原始大模型正文入 PG 或进 `DEBUG` 日志 |

---

## 4. 十一条强制静态架构红线（`R1`–`R11`）

每次提交均由 `scripts/check_architecture.py` 执行 fail-closed 的 AST 与传递导入图检查，防止架构腐化：

| 规则编号 | 强制约束 |
|---|---|
| **`R1-CONTRACTS-PURE`** | `contracts/` 对其余 `pgcompany.*` 模块零依赖 |
| **`R2-AGENTS-NO-STORE` & `NO-TRANSPORT`** | `agents/` 禁导 `store/` 写接口，且禁导底层 HTTP/LLM/Web 库（`httpx`、`openai`、`anthropic`、`fastapi`） |
| **`R3-EVAL-READONLY`** | `evaluation/` 禁导 `kernel/` 或任何非只读 `store/` 模块 |
| **`R4-OPERATIONS-VIA-KERNEL`** | `operations/` 禁止绕过 `kernel/` 直接改写业务表 |
| **`R5-DOMAINS-ISOLATED`** | `domains/` 仅允许依赖 `contracts/`、`kernel/` 及自身行业包 |
| **`R6-PACKAGE-DECOUPLING`** | 共享核心与路径 A（`env_adapters/`）严禁导入路径 B 仿真/Director 模块或重 Web 框架 |
| **`R7-NO-GITIGNORED-IO`** | 追踪源码禁止硬编码读写本地忽略目录 |
| **`R8-LINE-LIMIT` / `R8-LINE-WARN`** | 单文件行数门禁：`> 800` 行预警（`R8-LINE-WARN`）、`> 1,200` 行阻断 CI（`R8-LINE-LIMIT`） |
| **`R9-LLM-PURE-TRANSPORT`** | `llm/` 仅允许依赖 `contracts/` 与 `httpx` |
| **`R10-PROMPTS-PURE`** | 外置 `.md` Prompt 加载器（`prompts/`）零内部业务层导入 |
| **`R11-DIRECTOR-NO-EVAL-SECRETS`** | 全图 BFS 传递隔离防火墙，严禁 Director / Inspector 触碰 `evaluation/` 或查询 `task_cases` |
