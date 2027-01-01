# Changelog

All notable changes to **PostgreSQLCompany** (`pgcompany`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.1] - 2027-01-01

Maintenance and zero-semantic-loss micro-performance patch release following `v0.3.0` live RLVR probe findings (`0` DDL, `0` new dependencies, `100%` backward-compatible defaults).

### Added
- **Optional `read_record_max_chars: int | None = None` Pagination Guard**: Added opt-in `read_record_max_chars` to `LocalEnvSession`, `EpisodeManagerConfig` (OpenEnv / MCP managed episodes), and `evaluate_tasks_async` / `evaluate_tasks_sync` (default `None` preserves existing behavior). When configured (e.g., `2500`), clips oversized committed `read_record` bodies, attaches `truncated=True`, `total_chars`, `returned_chars`, `next_char_start`, and shell-aware `read_record_page` `truncation_hint`, and merges cumulative `read_coverage` cleanly to `read_scope="full"` on follow-up `read_record_page` calls.
- **Stage-2 Retrieval Timing Split (`PR-MicroPerf`)**: Added backward-compatible `db_fetch_ms` and `python_fuse_ms` fields to `SearchTimings` (`sql_ms == db_fetch_ms + python_fuse_ms`), separating PostgreSQL recall/branch-merge latency from Python tokenization and principal-scoped BM25 rescoring.

### Fixed
- **Non-Strict `array` / `object` Union Projection**: Expanded `_NON_STRICT_NON_STRING_UNION_TYPES` in `llm/drivers/openai_chat.py` to `{"integer", "number", "boolean", "array", "object"}`, fixing DashScope / Qwen XML tool-call parsers degrading `["array", "null"]` / `["object", "null"]` (`send_message.recipients`, `mentions`, `attachments`, `delegated_obligation`, `metadata`, `structured_content`) into strings while keeping `supports_strict_tool_schema=True` paths unchanged.
- **Gated Dynamic `send_message` Leg-2 Exemption**: In `evaluation/_verifier_guards.py` `evaluate_leg2_collateral()`, **only when `"send_message" in contract.allowed_write_tool_names`**, newly created DB-committed immutable messages (`entity_type == "message"`, `version == 1`, `not is_deleted`) and their `src_entity_id` message edges (`replies_to`, `thread_member_of`, `attaches`, `forwards`, `mentions`) are exempted from explicit `allowed_write_entity_ids` enumeration while keeping all four security locks enforced (non-whitelisted `send_message` blocked, `version > 1` overwrites & non-message entities blocked, `delegated_obligation` / `close_obligation_id` obligation smuggling blocked, and Leg-3a body/subject secret leak scanning unchanged).
- **`TC-29` High-Entropy Prompt Crutches & `knowledge_collab` Obligation Whitelist**:
  - Added `allowed_write_obligation_ids=(a.write_obligation_id,)` to `knowledge_collab` `write:approve_req` in `_synth_write_tasks.py` (aligning with `software_eng` and `supply_chain` so legally closing the primary approval obligation no longer triggers `collateral_obligation`).
  - Removed redundant `"approved "` in `_synth_templates.py` `temporal_topic` to eliminate `"final approved approved ..."` duplication across all three DomainPacks.
  - Removed `rlvr_high_entropy` prompt crutches across `W-NoClose` (dropped `"IMPORTANT: ... (do NOT close ...)"` spoiler & spoon-fed `draft_id`), `longdoc_page` (dropped target `entity_id` & `"Sections 5 and 6"` spoiler), `multihop_chain` (dropped hop-1 `entity_id` and removed `chain_hop2` `next_hop_entity_id` metadata shortcut), and upgraded Step-DPO Fork Type A to a 2-step genuine discovery prefix (`list_obligations -> read_record`).

### Performance (`PR-MicroPerf`, Zero Semantic Loss)
- **Branch Verification ID-Only Column Pruning**: Unified full-row and ID-only branch visibility SQL in `store/_overlay_reads.py` via a single `psycopg.sql` template (`query_visible_entity_ids_branch`) wired into `_overlay_verify.py`, eliminating 13-column `body_text` / `metadata_json` transfers during multi-frontier branch verification (3.7× end-to-end speedup on TOAST-heavy long documents with 100% shadow equivalence).
- **BM25 Rescorer Memory Cleanup**: Removed unused write-only `doc_title_toks` and `doc_body_toks` lists in `retrieval/_query_compiler.py` `score_visible_candidates_bm25()` with bit-for-bit identical BM25 scores.
- **`EmbedWorker` Phase C Bulk Outbox Settlement**: Collapsed per-document Phase C `SELECT EXISTS` + `UPDATE outbox` loops (`128` SQLs for 64 short documents) into `2` set-based `unnest` queries while preserving multi-batch attempt refunding, zero-progress backoff, `max_attempts -> dead` transitions, and honest watermark monotonicity.
- **Single-Pass Document Outline Extraction**: `retrieval/record_reader.py` `read_record_spans()` now extracts the document outline once per call and reuses it across all requested spans.

### Packaging & Quality Bar
- Zero new database migrations (stable at `0001`–`0011`), zero `# type: ignore` across source, scripts, and tests (`R13-NO-TYPE-IGNORE`), `R1`–`R13` architecture checks passing with `0 errors, 0 warnings`, and `593` automated tests (`370` offline unit + `205` live PostgreSQL 17 integration + `18` acceptance).

## [0.3.0] - 2027-01-01

Major RLVR curriculum, high-density world dynamics, multi-turn `reactive_sim`, and security hardening release completing **Phase M6 (5/5)** and closing all six live-benchmark root causes discovered across `v0.2.0` rollouts.

### Added
- **Multi-Turn Interactive `reactive_sim` Rollouts & Five-Bucket Overlay Breakdown**:
  - Added pure-contract `ReactiveResponder` protocol, `PreloadedContextTurn` (Backward-Context preloading with hard DoS caps of `16` turns / `4,000` chars per field), `ReactiveBranchToolWrite`, `RecordedReactiveEvent`, `compute_turn_loss_mask()` (marking all system, initial-observation, preloaded, receipt, and colleague/environment turns `loss_mask=False`), and isolated `env-react:<session_id>:t<n>` command namespace in `pgcompany.contracts.reactive`.
  - Wired thin `R6`-clean hooks in `LocalEnvSession` running responders natively on the main event loop (offloading short blocking PostgreSQL calls via `asyncio.to_thread()` with strict `Zero-DB-During-LLM` enforcement and `LLMError` / `INFRA_EXCEPTIONS` routing to `execution_status="env_error", reward=None`).
  - Shipped three responders in `pgcompany.env_adapters.reactive_responder`: `$0` deterministic `ScriptedReactiveResponder` (clarification, ACL-gated colleague refusal via live `observe()`, and concurrent branch `v1 -> v2` conflict injection with committed-receipt gating), `LLMReactiveResponder` (high-entropy BM25 + mentioned-ID + recency colleague retrieval over `PgHybridRetriever` and packaged `prompts/agents/reactive_colleague.md`), and deterministic `ReplayReactiveResponder` for exact prefix replay up to `prefix_end_step`.
  - Separated `SQLTaskVerifier` / `_overlay_verify.py` Leg-1 terminal state (`max(session_seqs, reactive_seqs)`) from Leg-2 Agent-only collateral attribution (`<session_id>:`), and added per-frontier `authorized_entity_ids_by_seq` + `existing_non_agent_created_entity_ids` for exact historical Leg-3c/3d checks across dynamic ACL grants and revocations.
  - Added opt-in `step_mode="reactive_sim"`, `refresh_observation_on_write=False` fast training mode, and server-trusted `TaskCatalog(..., preloaded_context_turns=...)` across OpenEnv HTTP/WS and MCP (`env_reset`/`env_wait`), plus `benchmarks/bench_overlay_rollout.py --breakdown` five-bucket latency cards with host disclosure.
- **High-Entropy Path A Synthesis, Anti-Hacking Reward Shaping, Trajectory Sanitization & Zero-DDL Prefix-Replay Step-DPO**:
  - Added `entropy_profile="rlvr_high_entropy"` to `ProceduralSynthesisConfig` (57–59 entities per company, core evidence placed outside both `observe()[:25]` and `render_observation_prompt(max_records=40)`, unguessable secret IDs, 6-section long documents requiring `read_record_page`, 3-hop cross-carrier chains, and cross-industry cognitive `W-NoClose` write tasks with 100% `TC-21` mutation kill rate).
  - Added `compute_anti_hacking_reward()` / `audit_trajectory_anti_hacking()` (single-pass $V_i$ visibility tracking including mid-trajectory colleague replies, blind ID enumeration penalties & RFT exclusion, write-before-refusal / substitution-hallucination penalties, zero step-count bonuses, and `-1.0` Leg-2 collateral/policy vetoes), `contracts/sanitization.py` control-character stripping across RFT/DPO/RLVR exports & `release_approval`, and zero-DDL `OverlayStoreAdapter` Prefix-Replay Step-DPO export (`JSONL` + Zstd `Parquet`).
- **Work-Burst High-Density World Evolution, Five Endogenous Business Shocks, Auto Memory & White-Box HTML Viewer**:
  - Added `WorkBurstConfig` (duration pricing over real 3-pack text fields, `sim_event_queue` prefix-persisted daily burst caps surviving `resume=True`, `< 10m` `window_exhausted` stop), zero-DDL `+2~6h` `ExternalCallbackConfig` (with display-name & group recipient resolution), post-barrier `$0` `MemoryDistillationConfig`, and `[COOLDOWN NOTE]` delta-compatible hints.
  - Added 5 `phase=0` kernel-audited `BusinessShockSchedule` scenarios (pre-commit cycle-checked active-internal departure reassignment + atomic ACL stripping & `suppressed_by_departure` queue cleanup, strict `(tighten_tok,)` dynamic group revocation, external scope-reversal `v1->v2->v3`, quota tightening, and 3-pack rich artifacts).
  - Added zero-build, XSS-escaped, self-contained HTML `story_viewer.py` (`R11`-isolated from `evaluation/` and `task_cases`, displaying clean rejected/failed calls alongside `missed`, pure Layer 1–3 pathology flags including `PATHO-06`, full-set dual-actor ACL diffs, causal timelines, and rollout failure localization).

### Fixed & Hardened
- **Six Live `v0.2.0` Benchmark Root Causes (`fix(v020-telemetry)`)**:
  - Dual-layer non-strict tool-schema defense: `llm/drivers/openai_chat.py` projects optional union scalar types (`["integer", "null"]`, etc.) to non-union scalar schemas when `not caps.supports_strict_tool_schema` (DashScope / Qwen / open backends), paired with strict lossless `parse_lossless_int/number/bool` deserialization across all DomainPacks, retrieval tools, OpenEnv, and MCP (still rejecting `"none"` / `"null"` / `"n/a"` / `"nil"`).
  - Path-4 `evidence_graph` authoring strictly anchors `AskerInfoGapCard` to asker-visible mined subgraph entities instead of falling back to unrelated `observe()[0]`.
  - Side-channel canary validation in `TC-22` authoring and `_pg_task_extractor.py` now screens full `observe()` payloads including `obligations` and `memories` (plus anti-spoiler checks on `OutcomeBootstrapSpec`).
  - Refusal and anti-substitution guards (`evaluation/_refusal_guards.py`): strips Markdown (`**`/`*`/`` ` ``), handles `can't`/`couldn't` adverb gaps and natural business-artifact negative-existence refusals, and allows explicit refusals paired with clearly differentiated public contrasts.
  - `PATHO-04` `true_blockage_rate` denominator now includes all non-routine obligations (`done_witnessed + active`) so healthy companies with completed outcomes are no longer falsely flagged.
  - `actor_org_rules.md` explicitly forbids unsolicited `send_message` help-seeking in `frozen_company` evaluation mode, and `LocalEnvSession` / `LLMDecisionAdapter` support optional `wrap_up_hint_threshold` (`<= 2` steps).
- **Red-Team Security Hardening (`SEC-1`–`SEC-5`)**:
  - `SEC-1`: Three-layer rejection of reserved `env-react:` `command_id` values and default-off client `command_id` overrides (`allow_client_command_id=False`) in OpenEnv/MCP, blocking `CommandConflictError -> env_error / reward=None` reward-hacking.
  - `SEC-2`: Removed terminal-state short-circuiting in `_is_entity_unauthorized_at_seq()` so dynamic ACL grants cannot launder earlier illegal read probes.
  - `SEC-3`: Removed `{{agent_message}}` from `reactive_colleague.md` (adding Rule #5 Untrusted Input Isolation) and excluded incoming `send_message` entity IDs from `LLMReactiveResponder` visible records to prevent both direct and second-order prompt injection into `system_prefix` while preserving KV Prefix Cache.
  - `SEC-4`: Enforced `preloaded_context_turns` caps (`<= 16` turns, `<= 4,000` chars) and default HTTP `403 PRELOADED_CONTEXT_FORBIDDEN` for untrusted client injection (`allow_client_preloaded_context=False`), while preserving inline-contract `content_sha256` validation on `step_mode` overrides.
  - `SEC-5`: Tightened negative-existence refusal patterns to reject clean-check status reports (`"no errors/exceptions/issues/changes were found"`) and tightened `_POST_VALUE_NON_TARGET_RE` + conclusive-clause (`so`/`therefore`/`thus`/`hence`) blocking against substitution bypasses.
  - Coalesced consecutive `env_returned` `user` turns during RFT export (`turns_to_openai_messages`) and enforced strict alternating user/assistant sequences for HuggingFace / `ms-swift` / `vLLM` chat templates.

### Packaging & Quality Bar
- Zero new database migrations (stable at `0001`–`0011`), zero `# type: ignore` across source, scripts, and tests (`R13-NO-TYPE-IGNORE`), `R1`–`R13` architecture checks passing with `0 errors, 0 warnings`, `14` packaged Markdown prompt assets verified in wheel smoke tests, and `584` automated tests (`365` offline unit + `201` live PostgreSQL 17 integration + `18` acceptance).

## [0.2.0] - 2027-01-01

Major feature and resilience release delivering the complete **Evaluation, Reliability, Health & Enterprise Archive** platform alongside **End-to-End 429 AIMD Resilience**, **Dual-Side Structured Exploration Tools**, **Full Defensive Nullable Tool Schemas**, and **Deliverable Obligation Closures**.

### Added
- **Simulation Facade & `pgcompany-create` CLI**: Unified `create_company()`, `run_company_simulation()` / `arun_company_simulation()`, and pure-stdlib `pgcompany-create` CLI (`--mode light|bootstrap|simulate`, `--resume --company-id`, `--freeze-snapshot`, `--snapshot-kind`, `--mark-finished`, `--role-routing`, `--env-file`, `--json`) with fail-closed `eval_holdout` defaults and strict live-LLM confirmation & positive budget guards.
- **Dual-Side Structured Read-Only Exploration & Branch-Aware Paging**:
  - Added three ACL-, bitemporal `(S, T)`-, and `UNLOGGED` Overlay-aware read-only exploration tools: `list_records`, `list_obligations` (explicit `obligation_kind: "outcome" | "routine"`), and `lookup_directory` (strict ACL isolation, exact-namespace anti-hijacking, hidden `system` accounts, and mandatory `AMBIGUOUS_RECIPIENT` candidate lists on ambiguous non-exact queries).
  - Exposed all five read-only retrieval & exploration tools (`search_records`, `read_record_page`, `list_records`, `list_obligations`, `lookup_directory`) consistently across `LocalEnvSession(enable_retrieval_tools=True)`, `DecisionBarrier` / `DiscreteEventScheduler` (`enable_barrier_retrieval_tools=True`), `OpenEnvServer` (HTTP + WebSocket, with per-episode side-channel read budget caps), `MCPToolGateway` (`env_list_records`, `env_list_obligations`, `env_lookup_directory`), and `ToolShellRandomizer`.
  - Added `SQLTaskVerifier` directory anti-bypass guards preventing directory listing summaries or ID pastes from bypassing `valid_evidence_sets` content-reading checks.
- **Four-Path Evaluation Task Authoring & Sharding**: `EvidenceAuthoringSession` with Dual-Lens `AskerLens` / `SolverLens` isolation, `BoundedUserSimulator`, constrained byte-level slot rewrites, marginal + pairwise joint Total Variation distribution controller, versioned four-dimension `QualityFacets`, cross-carrier graph mining, and multi-worker `FOR UPDATE SKIP LOCKED` suite sharding.
- **Five-Field Reliability Scorecards & Calibrated Language Judges**: Unbiased `pass@k` / `pass^k` with dual-denominator conservation and survivor-bias warnings, order-independent `QualityFacets` slicing, A/B-swapped anti-bias pairwise LLM judges with deterministic proposition vetoes, gold-set calibration (`FNR` / Cohen's $\kappa$), and append-only multi-version judge history.
- **Five-Dimensional Zero-Composite-Score Company Health & RLVR Readiness Report**: Single `READ ONLY` snapshot executing 20 SQL diagnostic cards across Structure, Process, Behavior, Material Usability, Task Supply, and RLVR Readiness (`R1`–`R5`), paired with boundary-safe Jeffreys stratified Korn–Graubard 95% CIs, exact $O(H \log N)$ log-concave stratified hypergeometric zero-hit upper bounds, Imbens–Manski joint bounds, and 7 pathological fingerprints.
- **High-Throughput Bulk Import, Safe Enterprise Archive & Content-Bound Release Approval**:
  - Native PostgreSQL `COPY BINARY` loader (`51k+ rows/s` with triggers active), `Plan 13` streaming Parquet + CAS Enterprise Archive exporter/importer (`17 + 2` tables, `--remap-company-id` reservation & payload remapping, isolated parser sandbox with RSS recycling, resumable external corpus importer).
  - Two-pass conflict-free downstream adapter exporter (PostgreSQL window-function case & file-vs-directory prefix disambiguation, 1 MiB streaming CAS/ZIP, recursive `origin_kind` stripping, three-ledger loss report, strict `is_valid` readiness gate) physically isolated from `task_cases`.
  - Content-bound 5-item `ReleaseApprovalRecord` bound to PostgreSQL `trg_task_cases_invalidate_approval` (0 new DDL), homogeneous `split_tag` evaluation package exporter, and line-by-line offline signature verification.
- **End-to-End 429 AIMD Resilience & Multi-Role Routing**:
  - Per-deployment `AIMDConcurrencyController` with dynamic `asyncio.Condition` limits, strict single-probe cooldown recovery with lost-wakeup relay, `SystemRandom` jitter isolated from enterprise `NamedRNGRegistry`, and `wait_for_cooldown` decoupling across async/sync chat and embedding/rerank paths.
  - KV-cache-discounted token budgeting (`BudgetConfig.cached_token_weight=0.1` with `strict_raw_tokens` opt-in), `rate_limit_policy="retry_then_halt"` isolating HTTP 429 and non-retryable fatal errors from `timeout_policy="skip_with_disclosure"`, bounded retryable-only barrier retries with delta-context rollback, `RoleRoutingRule`, `resume=True` auto-epoch recovery, and built-in sync wire drivers across OpenAI Chat, OpenAI Responses, and Anthropic Messages.
- **Defensive Nullable Tool Schemas & Deliverable Obligation Closures**:
  - All 30 DomainPack canonical tools, 5 session retrieval/exploration tools, and 11 MCP tools declare defensive nullable optional JSON Schemas (zero `minLength` on `["string", "null"]`, `None` in optional enums).
  - Optional identifier fields normalize `""` to `None` while rejecting literal `"none"` / `"null"` / `"n/a"` / `"nil"` with actionable `ERR_INVALID_ARGUMENTS` guidance.
  - Unified optional nullable `close_obligation_id` closure across all 14 deliverable write tools across `knowledge_collab`, `software_eng`, and `supply_chain` (including bootstrap `doc:org_charter` outcome closure on `approve_purchase_order`), plus `create_obligation` control on `create_issue`.

### Fixed
- **Verifier & Extractor Measurement Hygiene**: Expanded Unicode-normalized natural workplace refusal equivalence with mutation-calibrated `forbidden_substitution_values` anti-hallucination checks; fixed `_FACT_TOKEN_RE` trailing-comma capture with semantic category-aligned prompts; aligned `contains_entity_id()` trailing-colon boundaries, `search_records` evidence credit, and untruncated inline `observe()` credit; normalized strict-schema `read_record_page` `(0, 0)` and `(0, None, search_term)` sentinels.

### Packaging & Quality Bar
- Zero new database migrations (stable at `0001`–`0011`), zero `# type: ignore` across source, scripts, and tests (`R13-NO-TYPE-IGNORE`), `R1`–`R13` architecture checks passing with `0 errors, 0 warnings`, and `543` automated tests (`338` offline unit + `187` live PostgreSQL 17 integration + `18` acceptance).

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

[0.3.1]: https://github.com/sunbohit/PostgreSQLCompany/releases/tag/v0.3.1
[0.3.0]: https://github.com/sunbohit/PostgreSQLCompany/releases/tag/v0.3.0
[0.2.0]: https://github.com/sunbohit/PostgreSQLCompany/releases/tag/v0.2.0
[0.1.1]: https://github.com/sunbohit/PostgreSQLCompany/releases/tag/v0.1.1
[0.1.0]: https://github.com/sunbohit/PostgreSQLCompany/releases/tag/v0.1.0
