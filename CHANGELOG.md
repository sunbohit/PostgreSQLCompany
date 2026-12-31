# Changelog

All notable changes to **PostgreSQLCompany** (`pgcompany`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-31

PyPI packaging & domain hardening patch release following `v0.1.0`.

### Added
- **Zero-Clone Packaged Alembic Migrations & `pgcompany-db-upgrade` CLI**: All 11 PostgreSQL 17 migrations (`0001`–`0011`) are now bundled directly inside the wheel (`pgcompany/_migrations/`) via Hatchling single-source `force-include`, paired with `pgcompany-db-upgrade` (`upgrade [head]`, `current`, `heads`, `downgrade <rev>`, `--dsn`, `--config`) so pure `pip install pgcompany` users can initialize databases without `git clone`.
- **PEP 561 Typed Package Marker**: Bundled `pgcompany/py.typed` so downstream consumers using `mypy --strict` or `pyright` receive full inline type checking.
- **OIDC Trusted Publishing Workflow (`.github/workflows/release.yml`)**: Automated build verification + TestPyPI staging + manual-approval PyPI release workflow using zero static API tokens.

### Fixed
- **PyPI Long-Description Rendering**: Rewrote all relative SVG and repository links in `README.md` / `README_zh.md` to absolute GitHub URLs and added `pip install` + `pgcompany-db-upgrade` quickstart instructions.
- **Graceful `pgcompany-llm-probe` CLI Without `httpx`**: Wrapped `pgcompany-llm-probe` with a pure-stdlib entrypoint (`pgcompany._cli_llm_probe:main`) so `--help` exits `0` in `[core]`-only installs and real invocations print an actionable `pip install 'pgcompany[llm]'` hint instead of a raw `ModuleNotFoundError` traceback.
- **Domain & Extractor Bug Fixes**:
  - `supply_chain.approve_purchase_order` and `extract_rl_tasks_from_company()` now accept/query the valid `ObligationState` value `'waiting'` (replacing non-existent `'in_progress'`).
  - `software_eng.create_release` now verifies `ctx.blob_exists(binary_sha256)` against CAS `blob_objects` before committing a release binary reference (returning `ERR_ATTACHMENT_UNAVAILABLE` on dangling hashes).
- **Dynamic CI Version & Public Docstring Polish**: `ci-fast.yml` `build-dist` now reads the package version dynamically from `pyproject.toml`, and residual internal references in public docstrings were replaced with self-explanatory descriptions.

## [0.1.0] - 2026-12-31

First public beta release of **PostgreSQLCompany** (`pgcompany[core]`, `pgcompany[env]`, `pgcompany[llm]`), featuring the **Shared Deterministic Core**, complete **Track A RLVR & Post-Training Stack**, and **Track B Multi-Agent Runtime & Control Plane**.

### Added

#### Shared Deterministic Core (`pgcompany[core]`)
- **Bitemporal ACID Kernel on PostgreSQL 17**: 28 core tables + 11 Alembic migrations (`0001`–`0011`), 5 trigger groups, 5-in-1 `commit_command()` with `current_epoch` fencing, idempotent `command_receipts`, optimistic multi-entity versioning, `[start, end)` `tstzrange` GiST exclusion, SHA-256 CAS (`> 64 KiB`), and `O(1)` read-only `observe()` over `INT4[]` ACLs and recursive bitemporal group memberships.
- **Three Built-In Industry Domain Packs (Zero Kernel Edits)**:
  - `knowledge_collab` (14 tools / 8 entities, including typed carriers and non-digital `venue_receipt`)
  - `software_eng` (9 tools / 5 entities)
  - `supply_chain` (7 tools / 5 entities)
- **In-Database Hybrid Retrieval & Evidence**: `PgHybridRetriever` (ACL-filtered ParadeDB BM25 + `pgvector 0.8+` HNSW with visible-set BM25 rescoring), async `EmbedWorker`, `read_record_page(at=...)`, immutable `EvidenceBundle`, and `WITH RECURSIVE` negative absence proofs.
- **Deterministic SQL Verification & Zero-Copy Forking**: Seven-element `TaskContract`, triple `SQLTaskVerifier` (outcome, collateral damage, policy/leak/probe/spoofing compliance) with automated mutation calibration (`kill_rate == 1.0`), `LocalEnvSession`, logical snapshots, `fork_company()` (`0 B` CAS copy), and 18 black-box Project Meridian golden acceptance & crash-injection checks.

#### Track A: Lightweight RLVR Sandbox & Post-Training Factory (`pgcompany[env]`)
- **Zero-LLM Procedural Synthesis & Diagnostics**: 6-axis LHS `synthesize_light_companies()` (`20` orthogonal companies + `120` calibrated tasks in `< 10 s` at `$0`), paired single-factor `build_counterfactual_tasks_for_company()`, read-only `extract_rl_tasks_from_company()` for arbitrary PG companies, 5-category failure attribution with strict `infra_error` exclusion, `examples/quickstart_2min.py`, and 36-task `benchmarks/cross_domain_model_diag.py`.
- **Pooled `UNLOGGED` Overlay Engine**: 12 pre-allocated `LIST(slot_id)` × 8 slots = 96 `UNLOGGED` leaf partitions (`pg_class_delta = 0`), transparent `base ⊕ branch_delta` merging across reads/search/tools/verifier with zero `domains/` edits, deadlock-free canonical slot `TRUNCATE` recycling, and `benchmarks/bench_overlay_rollout.py` (`320/320` passed @ 64 concurrency).
- **Pure-Stdlib OpenEnv & MCP Gym Servers**: Zero-third-party-Web-SDK `OpenEnvServer` (RFC 9112 chunked HTTP/1.1 + RFC 6455 WebSocket + RFC 8259 strict JSON) and MCP `2025-06-18` JSON-RPC 2.0 `MCPToolGateway` (Streamable HTTP with strict 404 terminated-session enforcement + stdio), dual-layer `SplitTagFirewall` blocking `eval_holdout`, `AsyncRLVREpisodeManager` with zombie-slot retry queue, `env_error -> reward=None` enforcement, and `verl` / `TRL` / `OpenRLHF` manifest export.
- **Tool Shell Randomization & Offline Data Factory**: `ToolShellRandomizer` (OpenAI/Anthropic-compliant `double_underscore` / `camelCase` / `kebab-case` naming, collision-free argument synonyms, dual-key hijack rejection, 4 receipt layouts, resettable `StatefulFaultInjector`), lazy-`pyarrow` Zstd Apache Parquet round-trip (`_parquet_io.py`), strict OpenAI RFT / single-prompt Counterfactual DPO / RLVR Manifest exporters with dual-layer code+SQL `eval_holdout` walls and four honest data ledgers, plus 3-ruler transfer benchmark `benchmarks/eval_cross_domain_transfer.py` with safety/collateral/policy Pareto vetoes.

#### Track B Runtime & Control Plane (`pgcompany[llm]` / `pgcompany[platform]`)
- **Multi-Provider Zero-SDK LLM Transport**: `httpx`-only `LLMRegistry` supporting 5 wire dialects (`openai_responses`, `openai_chat`, `anthropic_messages`, `openai_embeddings`, `rerank`), strict USD/token budget caps, `pgcompany-llm-probe` CLI, `LLMDecisionAdapter`, 3-tier `actor_memories` with 5-point compaction, and contention-free zstd `log_segments` with `256 KiB` spool circuit breaker.
- **Discrete-Event Virtual Simulation & Operations**: `DiscreteEventScheduler`, 3-phase Zero-DB-During-LLM `DecisionBarrier`, packaged Markdown prompt assets (`pgcompany.prompts`), cross-timezone `ActorLocalClock`, atomic `bootstrap_company()`, zero-copy `continue_company()`, restricted `Director` control plane (`R11-DIRECTOR-NO-EVAL-SECRETS`), and Dual-Lens read-only `Inspector`.

### Packaging & Quality Bar
- Strict dependency isolation verified in CI across `pgcompany[core]`, `pgcompany[env]`, and `pgcompany[llm]`; `pgcompany.env_adapters` imports cleanly without optional `pyarrow`.
- `416` automated tests (`243` offline unit + `155` live PostgreSQL 17 integration + `18` acceptance), `mypy --strict` with `0 # type: ignore` across production/scripts/examples/benchmarks, `ruff` (including `S` security rules), `check_architecture.py` (`0 errors, 0 warnings`), and pinned `gitleaks` scanning.

[0.1.1]: https://github.com/sunbohit/PostgreSQLCompany/releases/tag/v0.1.1
[0.1.0]: https://github.com/sunbohit/PostgreSQLCompany/releases/tag/v0.1.0
