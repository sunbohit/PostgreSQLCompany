---
title: 导入资料与恢复公司
description: 区分文档导入和公司归档恢复，了解资料来源、访问范围、断点续跑和恢复前的校验。
---

# 导入文档，还是恢复整家公司？

一批文档能告诉你**写过什么**。公司归档还能还原**谁能读、当时是哪一版、哪些工作没做完**。先确定要评测的问题，再选择输入。

这些 Python 接口需要[源码版 `main`](../getting-started/quickstart.md#setup) 和已完成数据库迁移的开发库。PyPI 0.1.1 不提供这些导入功能。

| 你手头有 | 选择 | 得到什么 |
|---|---|---|
| 一批文档 | [导入语料](#corpus) | 可检索的初始快照，不虚构员工工作历史 |
| 导出的公司目录 | [恢复归档](#archive) | 多版本记录、角色、关系与模拟状态 |
| 暂时没有数据 | [程序化合成](../getting-started/quickstart.md#python) | 一家模拟公司和六道参考任务 |

## 导入一份文本文件 {#corpus}

!!! warning "先确认谁能看这批资料"
    导入的记录面向内部员工（`@internal`）。来源 ID 能追溯出处，**不会继承原系统的访问权限**。请使用合成或已获准使用的材料，不要导入权限不同的私有文件夹。

在仓库外的练习目录中新建 `sample/handbook.txt`，写入一句话，例如“项目评审安排在 9 月 28 日”。脚本和本地内容寻址存储（CAS）都要放在 `sample/` **之外**。用从 `main` 安装的 Python 环境运行脚本。

```python
import os
from uuid import uuid4
import psycopg
from pgcompany.contracts import DatabaseConfig
from pgcompany.contracts.archive import ExternalCorpusFileSpec
from pgcompany.store.cas import LocalCASStore
from pgcompany.store.corpus_importer import import_external_corpus

dsn = os.environ.get("PGCOMPANY_POOLED_DSN", DatabaseConfig().pooled_dsn)
file = ExternalCorpusFileSpec(
    source_system="demo", source_id="handbook", rel_path="handbook.txt"
)
company_id = uuid4()
print(company_id, flush=True)
with psycopg.connect(dsn) as conn:
    result = import_external_corpus(
        conn, corpus_dir="sample", files=[file], org_name="Example",
        company_id=company_id, cas_store=LocalCASStore("cas"),
        split_tag="eval_holdout",
    )
print(result.entities_imported, result.never_ticked)
print(result.source_id_map)
```

预期看到 **`1 True`**：导入了 1 条记录，模拟时钟从未推进。保留输出的公司 ID 和 CAS 目录。`source_id_map` 可用来查找来源文件对应的新实体。如果知道原始发生和发布时间，请用带时区的 `occurred_at` 和 `available_at` 指定。

### 解析中断了怎么办？

<div class="pgc-flow" markdown>

1. **准备** 扫描文件，按内容去重，只为缺少解析结果的文件创建作业。
2. **解析** 工作进程用短事务认领作业，在事务外解析。缓存键包含解析器版本。
3. **完成导入** 全部作业完成后，统一写入记录，重建 BM25 检索数据，把公司置为 `finished`。

</div>

若导入**尚未完成**，保留同一批文件、解析器版本和 CAS 路径。从 `uuid` 导入 `UUID`，将 `uuid4()` 换成填有原公司 ID 的 `UUID("…")`。待中断进程的租约过期后再重试。生成新 ID 会另建公司。对照 `cache_hits` 和 `parser_invocations` 可以看出哪些工作被复用。

## 从归档恢复公司 {#archive}

准备可信的归档目录，包括 `manifest.json`、必要的 Parquet 表，以及清单声明的附件和向量文件。源码版的 `dev` 依赖包含 `pyarrow`；也可以**从源码**安装 `env` 可选依赖。

### 1. 写入前先核对清单

这一步不连接数据库。示例假定目录名为 `archive`。文件摘要能检查内容是否一致，但不能证明归档来自谁。

```python
from pgcompany.store.archive_importer import verify_enterprise_archive

manifest = verify_enterprise_archive("archive")
print(manifest.company_id, manifest.domain_pack, manifest.split_tag)
print(manifest.alembic_revision, manifest.final_snapshot_seq)
```

如果从独立渠道取得了可信的清单摘要，校验和恢复时都传入 `expected_manifest_sha256`。遇到文件缺失、多余或内容变动，应先停止并核对。还要确认数据分组符合预期用途。

### 2. 恢复一份独立副本

以下代码**每次都会新建一家公司**。它分配新的公司 ID，同步重映射预约引用，并在不加载向量的情况下重建词法检索。

```python
import os
import psycopg
from pgcompany.contracts import DatabaseConfig
from pgcompany.store.archive_importer import restore_enterprise_archive

dsn = os.environ.get("PGCOMPANY_POOLED_DSN", DatabaseConfig().pooled_dsn)
with psycopg.connect(dsn) as conn:
    restored = restore_enterprise_archive(
        conn, "archive", remap_company_id=True,
        load_embeddings=False, cas_root="cas",
    )
print(restored.company_id, restored.snapshot_seq, restored.embeddings_mode)
print(restored.final_lifecycle_state, restored.skipped_existing)
```

预期检索模式为 `rebuilt_bm25_only`，`skipped_existing=False`。设置 `load_embeddings=True` 后，若归档含兼容的 384 维向量文件，可直接加载。若兼容性检查失败，请核对数据库迁移版本和行业包版本。

不重映射 ID 时，遇到已有公司默认**跳过**，不会刷新其内容。需要报错时用 `on_existing="error"`。使用新连接时，附件会在数据库事务提交后写到本地。若这一步失败，请在重试前分别核对数据库和 CAS。

??? note "二进制批量写入如何保留版本历史"
    `COPY BINARY` 按表的依赖顺序流式写入，不关闭数据库触发器。同一实体的版本必须连续排列且从 1 开始，提交序号严格递增，可见时间不得倒退。恢复时还会检查行数、汇报关系环路、附件引用并抽查内容哈希。

**下一步：** [检查可见性](simulation-and-ops.md#inspector) · [检查任务供给](simulation-and-ops.md#health) · [导入接口](../reference/api.md#imports)
