---
title: 核心原理与不变量
description: 深入理解四层事实分离、双时态权限 (S, T) 先切片再鉴权、零侧信道 BM25 以及零事务等待 LLM 五合一 ACID 提交与三联 SQL 验卷流水线。
---

# 核心原理与不变量

当多主体沙盒用聊天记录或零散 JSON 拼凑公司状态时，缺陷往往不会报错崩溃，而是静默演变为**撤权回退泄密、未来时间穿越、并发写脏与漏检附带损伤**。PostgreSQLCompany 将五条核心不变量直接焊死在 PostgreSQL 17 存储层。

---

## 1. 四层事实分离：允许误解发生，绝不污染真相

真实组织里，员工经常误解需求、记住过时草稿，或口头宣称“预算已批”而实际仍在待批。PostgreSQLCompany 在数据库物理表层面将四类事实彻底隔离：

| 事实层 | PostgreSQL 物理表 | 写入权威 | 核心不变量 |
|---|---|---|---|
| **业务事实层** | `entity_versions`、`entity_edges`、`org_groups`、`group_memberships`、`resource_reservations`、`obligations` | 经授权的内核命令 | `obligations` 仅能通过已提交的 `witness_commit_seq` 关闭 |
| **通信留痕层** | `entity_versions`（不可变消息类）、`visibility_receipts` | 已提交的通信事件 | 发出的消息不可篡改；邮件组收件人按发送时刻冻结 |
| **主体主观记忆层** | `actor_memories` | 内核记忆门控 | 主观摘要绝不篡改业务状态；`strict_revoke` 写时自动失效被撤权引用 |
| **评测元数据层** | `task_cases` | 独立评测管线 | 对企业状态纯只读；数据库触发器在内容修改时自动清空 `approval_sha256` |

---

## 2. 双时态权限：`(S, T)` 二维切片与 `O(1)` 先切片再鉴权

在数据库领域，“**双时态（Bitemporal）**”指用**两条彼此独立的时间坐标轴**共同定位一条事实的生命周期：

1. **第 1 轴：因果提交序 `commit_seq`（查询参数 $S$，系统/事务时间）**——每次原子提交由数据库分配的严格单调递增序号，解决同一时刻并发写入的因果先后与精确回放/分叉；
2. **第 2 轴：可见时刻 `available_at`（查询参数 $T$，业务可见时间）**——该记录在模拟企业里真正发布或投递进入可见域的时刻（例如会议预约 `14:20` 可见，会后转写 `15:45` 才可见）。

!!! note "四类时间各司其职"
    记录同时保存 `occurred_at`（事件发生时刻）与 `effective_time`（正文讨论的业务目标日期，如 `10:15` 讨论“下周二评审”完全合法，绝不会被误伤为未来穿越）。构成双时态截断切片的是 `(commit_seq, available_at)` 这两条轴。

![双时态权限：二维 (S, T) 切片平面与 O(1) 先切片再鉴权](../assets/images/bitemporal-acl-light.svg#only-light)
![双时态权限：二维 (S, T) 切片平面与 O(1) 先切片再鉴权](../assets/images/bitemporal-acl-dark.svg#only-dark)
<p class="pgc-caption">图 2. 左图：二维 <code>(commit_seq, available_at)</code> 可见象限将每次读取钉死在 <code>(S, T)</code>；右图：普通“先判权限”写法为何会导致撤权回退泄密，以及行级取代指针如何 O(1) 达成“先锁切片、再判权限”。</p>

### 命题 1 — `O(1)` 行级先切片再鉴权（Slice-then-Authorize）

一次读取由 $(c, p, S, T, \pi)$ 确定：公司、员工身份、快照序号、业务可见时刻和策略版本 `policy_version`。常数时间指**每行的版本判断**，不是整条查询的耗时。

在 [Meridian 验收案例](https://github.com/sunbohit/PostgreSQLCompany/blob/main/tests/acceptance/test_golden_tasks.py)中，Maya 在 13:00 读过草稿。14:00 发布的新版只允许 Priya 和 Helena 查看，`strict_revoke` 同时使 Maya 的记忆引用失效。14:30 查询时，若先按权限过滤再选版本，就会错误返回旧草稿。对照测试还会判定以 Priya 身份拒答的智能体失败。

触发器 `trg_entity_versions_monotonic` 保证同一实体的递增版本 $v_i < v_{i+1}$ 满足单调不变量：

$$s_i < s_{i+1} \;\land\; t_{\text{avail},i} \le t_{\text{avail},i+1}$$

提交 $v_{i+1}$ 时，内核在同一事务内将 $(s_i^{\mathrm{sup}}, t_i^{\mathrm{sup}}) \leftarrow (s_{i+1}, t_{\text{avail},i+1})$ 原子回填至前版 $v_i$（当前最新版为 `NULL`）。于是，$v_i$ 成为切片 $(S, T)$ 下该实体的**唯一最新有效版本**，当且仅当满足纯行级谓词：

$$s_i \le S \;\land\; t_{\text{avail},i} \le T \;\land\; \bigl(s_i^{\mathrm{sup}} \text{ is NULL} \;\lor\; s_i^{\mathrm{sup}} > S \;\lor\; t_i^{\mathrm{sup}} > T\bigr)$$

在同一 `WHERE` 中直接追加紧凑 `INT4[]` 权限交集（`acl_tokens && principal_tokens`，走 `intarray` `gin__int_ops` 索引），在数学上 **100% 等价于“先按 `(S, T)` 锁版本、再对该版本鉴权”**——彻底消灭 `DISTINCT ON` 全历史排序与撤权回退旧版漏洞。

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

### 人员群组归属同样支持 `(S, T)` 时光回溯

- **动态容器（频道、项目空间、部门）**：增删成员仅写入带双时态列的 `group_memberships` 并更新实时 `principal_token_sets`，**0 条历史文档重写**。查询历史切片 `(S, T)` 时，递归 CTE（`WITH RECURSIVE`，带防环检查）精准还原该员工在 `(S, T)` 那一刻所属的全部嵌套父群组令牌；
- **邮件组（`mail_group`）**：发送消息那一刻展开当前收件人并冻结写入消息的 `acl_tokens`，事后新入群成员不会倒看入群前的旧邮件。

---

## 3. 零侧信道 BM25 与同库混合检索

传统全文检索引擎会在全分区文档上计算全局 $\text{IDF}$ 与 $\text{avgdl}$。即便 Maya 无权阅读某份财务机密文档，修改该文档仍会悄悄扰动全局 IDF，导致 Maya 搜索公开文档时的浮点 BM25 得分漂移——形成隐蔽的权限侧信道。

### 命题 2 — 可见集 BM25 非干扰性

设企业 $c'$ 与 $c$ 仅在某条对主体 $p$ 不可见的实体 $e'$ 上存在差异。PostgreSQLCompany 在数据库内完成双时态 ACL 过滤召回（ParadeDB `pg_search` + `pgvector 0.8+` `hnsw.iterative_scan = 'relaxed_order'`），随后仅在主体 $p$ 的合法可见候选集 $V_p(q)$ 内重新计算归一化 Okapi BM25，并将索引水位钳制为 $\min(\text{raw\_seq}, S)$：

- 当 $|V_p(q)| \le K_{\mathrm{cand}}$ 时，BM25 路径满足严格的 **`0.000000` 字节级非干扰**；
- **诚实边界披露**：混合检索模式下，近似 `pgvector` HNSW 图跨分区共享，增删未授权向量时可能存在微弱近似图拓扑边界效应（详见[实证基准](../benchmarks.md#scope-and-trade-offs)）。

---

## 4. 零事务等待 LLM 与五合一 ACID 提交流水线

在数据库事务开启期间等待大模型 HTTP 返回（5–30 秒）会瞬间打爆连接池、阻塞 `autovacuum` 并引发严重 MVCC 膨胀。PostgreSQLCompany 强制执行**四段式执行流水线**：

![零事务等待 LLM 与五合一 ACID 提交验卷流水线](../assets/images/episode-commit-flow-light.svg#only-light)
![零事务等待 LLM 与五合一 ACID 提交验卷流水线](../assets/images/episode-commit-flow-dark.svg#only-dark)
<p class="pgc-caption">图 3. 每次 Agent 回合均经 PgBouncer 执行 &lt; 5 ms 的短读/短写事务，模型推理阶段持有 0 个数据库连接，最后由 $0 三联只读 SQL 完成验收。</p>

在 **五合一 ACID 内核提交**（`pgcompany.kernel.commit`）内部，单事务原子完成五项守卫：

1. **存储级 Fencing（`current_epoch`）**：过期主节点或僵尸节点写入在存储层 `0 ms` 拒写（`StaleEpochError`）；
2. **命令幂等（`command_receipts`）**：网络抖动重试相同 `(company_id, command_id)` + `payload_sha256` 直接返回原回执，零重复副作用；
3. **多实体乐观锁与区间排他**：按字典序校验 `expected_version` 防并发覆盖；`[start, end)` `tstzrange` GiST 排他约束（`WHERE is_active`）在物理层根绝会议、值班或仓库月台双重预订；
4. **单事务多表落盘**：原子写入 `entity_versions`（同步回填前版 `superseded_*`）、同步失效旧 `search_chunks`、`entity_edges`、`events`、`obligations`、`action_ledger` 与 `outbox(topic='search_embed')`；
5. **硬性基础设施红线**：角色级 `idle_in_transaction_session_timeout = '5s'`、`statement_timeout = '15s'`、超过 `64 KiB` 二进制进 SHA-256 CAS 对象存储、全量 LLM 原始日志走库外 zstd 分段上传（`log_segments`）。

---

## 5. 三联只读 SQL 验卷与先红后绿变异校准

`SQLTaskVerifier` 不依赖容易被“流畅胡说”欺骗的 LLM 裁判，而是在单次 `REPEATABLE READ READ ONLY` 事务中执行**三联独立审计**：

- **第 1 联（终态 SQL 断言）**：验证目标实体版本、关系边、资源预约、义务闭合（`witness_commit_seq`）及事实断言；
- **第 2 联（五表附带损伤一票否决）**：扫描 `entity_versions`、`entity_edges`、`obligations`、`resource_reservations`、`group_memberships` 相对白名单的全部变更，悄悄改动无关清单或错关义务一律 **FAIL**；
- **第 3 联（权限/时序/反抹痕审计）**：核查 `visibility_receipts` 与不可变 `entity_versions` 写历史（拦截先写泄密内容再覆盖抹痕），并结合正负成对切片根除靠“一律拒答”刷分的**过度拒答**。

所有合成任务必须通过**自动化变异校准**（`kill_rate == 1.0`）——故意破坏黄金解或断言时，验证器必须精准变红，确保零“放水题”。
