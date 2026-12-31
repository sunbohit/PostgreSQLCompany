---
title: Import and restore data
description: Choose between importing documents and restoring a simulated company. Verify the archive, preserve provenance and resume interrupted parsing.
---

# Import records or restore a company

A folder of documents tells you **what was written**. A company archive can also tell you **who could read it, which version was current and what work was pending**. Choose the input that supports the question you want to test.

These Python APIs require the [source checkout on `main`](../getting-started/quickstart.md#setup) and a migrated development database. They are not commands in PyPI 0.1.1.

| Starting point | Use | Result |
|---|---|---|
| A set of documents | [Corpus import](#corpus) | A searchable starting snapshot, no invented work history |
| An exported company directory | [Archive restore](#archive) | Versioned records, roles, relationships and simulation state |
| No data yet | [Procedural synthesis](../getting-started/quickstart.md#python) | A synthetic company and six reference tasks |

## Import one text file {#corpus}

!!! warning "Check the audience before importing"
    Imported records use the internal audience (`@internal`). A source ID preserves provenance, **not** the source system’s permissions. Use synthetic or approved material, never a private folder with mixed access rules.

In a scratch directory outside the repository, create `sample/handbook.txt` with one line such as “The review is on September 28.” Keep the script and the local content-addressed store (CAS) **outside** `sample/`. Run the script with the Python environment installed from `main`.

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

Look for **`1 True`**. One record was imported; the simulation clock has never advanced. Save the printed ID and the CAS directory. `source_id_map` links the source to its new entity. Supply timezone-aware `occurred_at` and `available_at` when those times are known.

### What if parsing stops?

<div class="pgc-flow" markdown>

1. **Prepare** Scan files, identify duplicate bytes and queue missing parses.
2. **Parse** Workers claim jobs in a short transaction. Parsing runs outside it. The cache key includes the parser version.
3. **Finalize** Once all jobs finish, write the records together, rebuild BM25 and mark the company `finished`.

</div>

To resume an **unfinished** import, keep the same files, parser version and CAS location. Replace `uuid4()` with `UUID("…")` using the saved ID and import `UUID` from `uuid`. Wait for any interrupted worker’s lease to expire before retrying. Generating a new ID starts another company. Check `cache_hits` and `parser_invocations` to distinguish reuse from new work.

## Restore an archive {#archive}

Use a trusted archive directory containing `manifest.json`, the required Parquet tables and any declared attachments or vector sidecars. The checkout’s `dev` extra includes `pyarrow`; otherwise install the `env` extra **from source**.

### 1. Inspect before writing

This step does not open a database connection. The directory name `archive` is an example. File digests check consistency; they do not establish who produced an archive.

```python
from pgcompany.store.archive_importer import verify_enterprise_archive

manifest = verify_enterprise_archive("archive")
print(manifest.company_id, manifest.domain_pack, manifest.split_tag)
print(manifest.alembic_revision, manifest.final_snapshot_seq)
```

If you obtained the expected manifest digest independently, pass it as `expected_manifest_sha256` to **both** verification and restore. Stop on missing, unexpected or modified files. Confirm the split is appropriate for the intended use.

### 2. Restore an isolated copy

The following **writes** a new company each time. It selects a new ID, remaps reservation references and rebuilds lexical search without loading embeddings.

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

Expect `rebuilt_bm25_only` and `skipped_existing=False`. With `load_embeddings=True`, a compatible 384-dimensional sidecar can be loaded instead. Check the database revision and domain pack version if compatibility checks fail.

Without remapping, an existing ID is **skipped** by default, not refreshed. Use `on_existing="error"` to make that a failure. When using a fresh connection, attachment hydration runs after the database commit. If it fails, check both the company and the CAS before retrying.

??? note "How binary loading preserves history"
    `COPY BINARY` streams rows in table dependency order with database triggers enabled. For each entity, versions must be contiguous starting at 1, commit sequences must increase and availability times cannot move backwards. Checks include row counts, reporting cycles, attachment references and sampled content hashes.

**Next:** [Inspect visibility](simulation-and-ops.md#inspector) · [Check task supply](simulation-and-ops.md#health) · [Import APIs](../reference/api.md#imports)
