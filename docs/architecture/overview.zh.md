---
title: 架构总览
description: 跟随一笔审批，从员工视角走到 PostgreSQL 事务，再用同一份快照进行评测或训练。
---

# 同一家公司，两种用法

**模拟**生成一段工作历史。**评测**则问：在这段历史的某一刻，换一种策略会怎样做？两者共用同一套 PostgreSQL 记录、权限判断和事务规则。

[![路径 B 把冻结快照交给路径 A。两者共用时间和权限检查、事务写入与 SQL 验证。](../assets/images/architecture-light.svg#only-light)](../assets/images/architecture-light.svg)
[![路径 B 把冻结快照交给路径 A。两者共用时间和权限检查、事务写入与 SQL 验证。](../assets/images/architecture-dark.svg#only-dark)](../assets/images/architecture-dark.svg)

<div class="pgc-columns" markdown>
<div markdown>

### 路径 A · 比较不同尝试

直接生成小公司，或复用已冻结的公司。让不同策略在隔离分支上执行任务，再验证各自的改动。[运行一次分支回合](../guides/rlvr-and-overlay.md#branches)

</div>
<div markdown>

### 路径 B · 生成工作历史

推进虚拟时间，安排员工工作，把未完成的承诺带到下一期。等公司出现值得评测的场景，冻结一份快照。[运行一次模拟](../guides/simulation-and-ops.md)

</div>
</div>

## 追踪一笔审批 {#commit}

员工要批准一笔采购。智能体提出业务动作，而不是直接执行 SQL。[供应链行业包](domain-packs.md)会核对审批角色，并检查报价是否超过授权预算。

<div class="pgc-flow" markdown>

1. **观察** 用短事务读取指定快照和时刻下，这位员工能看到的信息。
2. **决策** 将连接归还连接池。即便策略要调用模型，也不必一直开着数据库事务。
3. **提交** 按当前版本重新检查提议。要么一起写入，要么拒绝执行。

</div>

回执记录了操作实际产生的结果。接下来，[SQL 验证器](../getting-started/concepts.md#verification)核对目标、附带改动和策略约束。发一条“已批准”的消息，并不等于真正批准了订单。

??? example "两名员工同时操作会怎样？"
    - 持过期任期编号的执行进程会被拒绝。若相同命令 ID 携带相同内容重试，则返回原回执，不重复执行。
    - `expected_version` 检查并发编辑冲突。PostgreSQL 的时间区间约束拒绝对同一资源的重复预约。由于区间不含结束时点，前后相邻的两场预约可以共存。
    - 提交成功时，版本、关系、义务、事件和索引更新任务一起落库。每家公司各自分配提交序号，代价是同一家公司的并发写入需要按序提交。

## 内核负责什么？ {#core}

内核提供八个通用概念。[行业包](domain-packs.md#extend)赋予它们具体的业务含义。

| 通用概念 | 在采购场景中对应什么 |
|---|---|
| 组织与群组 | 采购部门及其成员变动历史 |
| 行动主体 | 本次操作的审批人 |
| 实体与版本 | 一份报价和历次修订 |
| 关系边 | 报价和询价单之间的关系 |
| 访问控制列表（ACL） | 指定时刻谁有权阅读报价 |
| 资源预约 | 某个装卸月台的独占时段 |
| 义务 | 一项待办审批，以及证明它已完成的提交 |
| 命令与事件 | 审批提议及其实际产生的变更 |

## 复用时，哪些数据会复制？ {#storage}

| 操作 | 实际写入的内容 |
|---|---|
| 逻辑快照 | 记下公司历史中的一个位置，不复制全部记录。 |
| 分叉或续跑 | 新建关系表记录，重映射相关引用。已保存的附件字节可以共享。 |
| 隔离回合 | 临时 `UNLOGGED` 分区里只写分支增量。分支不能替代持久化的公司副本。 |

PostgreSQL 同时保存业务记录、权限和检索分块。大文件进入内容寻址存储（CAS），模型原始日志则在库外分段压缩。复用文件能节省存储，不会免除后续推理费用。参见[分叉实测](../benchmarks.md#forks)或[恢复公司归档](../guides/import-and-restore.md)。

## 仓库结构 {#repository-map}

[源码仓库](https://github.com/sunbohit/PostgreSQLCompany)包含本地服务、脚本和测试。wheel 提供 Python 库、提示模板和迁移脚本。[查看哪些功能需要 `main`](../reference/cli-and-config.md#roadmap)

| 想找什么 | 从哪里开始 |
|---|---|
| 首次运行 | `examples/quickstart_2min.py`、`docker-compose.yml`、`infra/postgres/` |
| 配置与迁移 | `configs/`、`alembic/`、`pyproject.toml` |
| 数据、事务与业务工具 | `src/pgcompany/` 下的 `contracts/`、`store/`、`kernel/`、`domains/` |
| 决策与检索 | 同一包内的 `agents/`、`retrieval/`、`llm/`、`prompts/` |
| 模拟与观察 | `simulation/`、`operations/` |
| 验证、分支回合与导出 | `evaluation/`、`env_adapters/` |
| 复现与检查 | `benchmarks/`、`tests/`、`scripts/`、`.github/workflows/` |
| 本文档站 | `docs/`、`mkdocs.yml` |

??? note "贡献者参考：架构检查"
    快速 CI 会运行[架构检查脚本](https://github.com/sunbohit/PostgreSQLCompany/blob/main/scripts/check_architecture.py)。

    - **R1–R5：** 契约层保持独立。智能体不能导入存储层或底层模型传输库。评测层可写评测元数据，不得改动业务状态。运维操作经过内核，行业包彼此独立。
    - **R6–R8：** 共享核心和路径 A 不依赖较重的模拟运行时。不依赖仅在本地存在的文件。单文件超过 800 行告警，超过 1,200 行阻断。
    - **R9–R11：** 隔离模型传输和提示模板加载。Director 和 Inspector 都不能接触隐藏的评测答案。
    - **R12–R13：** 存储层的项目内依赖限于 `store` 和 `contracts`。源码和脚本中禁用 `# type: ignore`。
