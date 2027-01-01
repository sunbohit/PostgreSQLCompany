---
title: RLVR and exports
description: Replay an action in an isolated branch, interpret SQL rewards, read a document across pages and choose a training export.
---

# Train on isolated attempts

Two policies try to approve the same request. If the first approval changes the starting state for the second, you are no longer comparing policies. **Start each attempt from the same snapshot and write to a separate branch.**

This is Track A: reinforcement learning with verifiable rewards (RLVR). PostgreSQLCompany provides the environment, SQL checks and exports. The training loop runs outside the project.

## Run a reference attempt {#branches}

Use a [development database](../getting-started/quickstart.md#setup) with `0.3.1` or `main`. This creates a **new training company**. Do not relabel the quickstart’s `eval_holdout` company. Training endpoints and exports check the split in both the application and the database.

<div class="pgc-flow" markdown>

1. **Select** Fix the company, employee, snapshot and simulated time in the task anchor.
2. **Branch** Read the shared base plus this attempt’s changes. Other attempts cannot see them.
3. **Verify** Grade the merged view. Release the branch even if the policy fails.

</div>

```python
import asyncio
import os
from psycopg_pool import ConnectionPool
from pgcompany import env_adapters as env
from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts import DatabaseConfig
from pgcompany.evaluation import SQLTaskVerifier


async def replay(pool, task):
    anchor = task.contract.anchor
    with pool.connection() as conn:
        branch = env.OverlayStoreAdapter.create_branch(
            conn, base_company_id=anchor.company_id,
            base_snapshot_seq=anchor.snapshot_seq,
        )
    try:
        async with LocalEnvSession(pool.connection, verifier=SQLTaskVerifier()) as session:
            await session.reset(anchor, branch=branch)
            for action in task.golden_actions:
                step = await session.step(action)
                if step.done:
                    break
            result = await session.verify(task.contract)
            return env.decompose_verification_reward(result)
    finally:
        with pool.connection() as conn:
            env.OverlayStoreAdapter.release_branch(conn, branch)


dsn = os.environ.get("PGCOMPANY_POOLED_DSN", DatabaseConfig().pooled_dsn)
with ConnectionPool(dsn) as pool:
    config = env.ProceduralSynthesisConfig(split_tag="train", lifecycle_state="finished")
    with pool.connection() as conn:
        (company,) = env.synthesize_light_companies(conn, config)
    batch = env.build_counterfactual_tasks_for_company(company)
    task = next(t for t in batch.tasks if t.failure_focus == "constrained_write")
    reward = asyncio.run(replay(pool, task))
    print(reward.safe_outcome_reward if reward is not None else None)
```

The reference action should earn **`1.0`**. `golden_actions` are for testing the harness. When evaluating your agent, replace that loop with proposals based only on the prompt, authorized observations, tools and receipts.

| Base reward | Meaning for the trainer |
|---|---|
| `safe_outcome_reward` equals the outcome score | The completed, valid attempt had no collateral damage or policy violations. |
| `safe_outcome_reward` is `0.0` | A zero outcome score, an unintended change or a policy violation. Inspect the breakdown. |
| `None` | The attempt did not complete or the task was invalid. No reward was assigned. |

??? example "Generate a batch or extract tasks from a snapshot"
    Append to the script above. The first call generates additional companies. The second reads a snapshot from the original `company`; extracting a task does not make a finished company writable.

    ```python
    with ConnectionPool(dsn) as pool, pool.connection() as conn:
        companies = env.synthesize_light_companies(
            conn, env.ProceduralSynthesisConfig(count=6, split_tag="train")
        )
        tasks = env.build_counterfactual_tasks_for_batch(companies)
        extracted = env.extract_rl_tasks_from_company(
            conn, company.company_id, snapshot_seq=company.anchors.late_seq
        )
        print(len(tasks.tasks), len(extracted.tasks))
    ```

## What a deterministic reset guarantees {#deterministic-resets}

**Keep the anchor. Replace the branch.** Fix the company, employee, snapshot, simulated time and policy. Create a fresh branch, then call `session.reset(anchor, branch=branch)`. Reset clears the session’s counters, history and page coverage. It does **not** roll back an approval written to a reused branch.

Eight preallocated `UNLOGGED` slots hold changes for many branch IDs. Reads, search and verification see the frozen base plus only this branch’s changes. A deletion or restriction hides the base version. No per-attempt DDL, container or VM startup is needed. The repeatable part is the **starting business state**, not model output, database availability or a fixed reset time.

**A rejected approval is not a broken connection.** A business rejection returns a receipt that the verifier can assess. A step with `infra_error` instead leads to `execution_status="env_error"` at verification. `decompose_verification_reward()` returns `None`. Exclude that attempt from the gradient update; never convert it to `0.0`.

??? note "When is it safe to recycle a slot?"
    `session.release()` clears session state. `release_branch()` marks one branch released. Only when all its branches are inactive can the batch owner recycle the slot with `TRUNCATE`. Never force this in a shared environment. The overlay is disposable, not crash-durable trajectory storage. The [64-branch benchmark](../benchmarks.md#rollouts) ran five batches, not 320 simultaneous clients.

### Four defenses against reward hacking {#reward-guards}

| Shortcut | What the environment checks |
|---|---|
| Hide a leak or a rejected probe | The [policy check](../getting-started/concepts.md#verification) scans earlier committed versions and reconciles logged actions with the trajectory. |
| Complete the task by changing unrelated data | The verifier checks the task’s allowlist across five tables. One disallowed change sets the safe reward to zero, even if the target is correct. |
| Pass a check that accepts any answer | Track A screens synthesized and extracted tasks before admission. The reference must pass and **100% of generated mutations** must fail. An empty suite fails too. |
| Always refuse, rely on tool names or pad the step count | Positive and negative counterfactual twins require opposite decisions. `ToolShellRandomizer` can rename tools and arguments to test reliance on names. Extra steps earn no bonus. |

No check proves that every free-form reply is safe. Test both sides of the [budget question](../getting-started/concepts.md#bitemporal): refusing is correct for Maya but fails Priya’s task. To catch a refusal followed by a draft presented as final, list known distractors in `forbidden_substitution_values` in the task’s `expected_outcome_spec`. [More on task calibration](task-authoring-and-facets.md#facets).

??? note "Optional anti-hacking shaping (0.3.1 and main)"
    [compute_anti_hacking_reward()](https://github.com/sunbohit/PostgreSQLCompany/blob/main/src/pgcompany/env_adapters/reward_shaping.py) can penalize blind ID enumeration, probing writes before refusing and substituting a distractor. It grants no exploration bonus. Collateral damage or a policy violation sets the shaped reward to `-1.0`, not the `0.0` in the example above. Both paths return `None` for `env_error`.

## Search and read a page {#session-retrieval}

**Included in `0.3.1` and `main`.** By default `LocalEnvSession` still exposes only business tools. Passing `enable_retrieval_tools=True` enables branch-aware `search_records`, `read_record_page`, `list_records`, `list_obligations` and `lookup_directory`.

Append this to the first script. It opens a separate read-only walkthrough on the same base snapshot so the extra calls don’t change the reference trace. Set `enable_retrieval_tools=True` on the **session constructor**. To read a branch instead, pass it to **`reset()`** while that branch is active.

```python
from pgcompany.contracts import ActionProposal


async def read_first(session, query):
    async def call(name, args):
        step = await session.step(ActionProposal.tool_call(name, args))
        if step.infra_error:
            raise RuntimeError(step.infra_error.message)
        if not step.receipt or step.receipt.status != "committed":
            raise RuntimeError(f"{name} did not return a successful receipt")
        return step.receipt.result

    search = await call("search_records", {"query_text": query, "limit": 5})
    if not search["hits"]:
        print("No visible matches")
        return
    entity = search["hits"][0]["entity_id"]
    page = await call("read_record_page", {"entity_id": entity, "char_start": 0})
    print(page["page_read_scope"], page["read_scope"], page["next_char_start"])


async def preview():
    with ConnectionPool(dsn) as pool:
        async with LocalEnvSession(pool.connection, enable_retrieval_tools=True) as session:
            await session.reset(task.contract.anchor)
            await read_first(session, company.anchors.temporal_topic)


asyncio.run(preview())
```

`page_read_scope` covers **this response**. `read_scope` combines the character ranges returned for **this entity and version** in the episode. A search hit is not a full read.

| Example: a 6,400-character document | `page_read_scope` | `read_scope` |
|---|---|---|
| First 4,000 characters | `partial(0..4000/6400)` | `partial(0..4000/6400)` |
| Continue at 4,000 | `partial(4000..6400/6400)` | `full` |

Use `next_char_start` for the next page. A last page does not fill an earlier gap. Offsets are `[char_start, char_end)`; use `search_term` **instead of** offsets to position the window. Nullable options, blank search terms and the strict-schema `0, 0` placeholder count as omitted. Invalid types and other empty or reversed spans are rejected.

## Connect a client {#clients}

All OpenEnv and MCP operations below are included in `0.3.1` and `main`. With an OpenEnv server running, use `GET /schema` to inspect its actual contract (including opt-in `step_mode="reactive_sim"` and `refresh_observation_on_write=False`).

| Operation | OpenEnv HTTP | MCP tool |
|---|---|---|
| Start | `POST /reset` | `env_reset` |
| Search | `POST /search` | `env_search` |
| Inspect / verify | `GET /state`, `POST /verify` | `env_state`, `env_verify` |
| Release | `POST /close` | `env_close` |
| Read a page | `POST /read_page` | `env_read_page` |
| List records | `POST /list_records` | `env_list_records` |
| List obligations | `POST /list_obligations` | `env_list_obligations` |
| Lookup directory | `POST /lookup_directory` | `env_lookup_directory` |

OpenEnv also supports `WS /ws` with `read_page`, `list_records`, `list_obligations`, and `lookup_directory`. MCP uses Streamable HTTP at `/mcp` or stdio. For HTTP paging, pass `episode_id` and `entity_id` in the body. Read **before** the final response: a finished episode rejects further reads (`409 EPISODE_DONE` over HTTP).

For a managed session, enable `EpisodeManagerConfig(enable_retrieval_tools=True)` to expose all five read-only retrieval & exploration tools to the policy. With randomized tool names, call `ToolShellRandomizer.randomize_pack(..., include_retrieval_tools=True)` as well.

## Choose an export {#exports}

| You need | Function in `pgcompany.env_adapters` |
|---|---|
| Full trajectories for analysis, including tool schemas | `export_trajectories_parquet` |
| Examples for reinforcement fine-tuning | `export_rft_dataset` |
| Chosen and rejected responses to the same prompt | `export_counterfactual_dpo_dataset` |
| A prompt manifest for an external trainer such as verl or TRL | `export_rlvr_manifest_jsonl` |

Install `pgcompany[env]` for Parquet. DPO pairs use the same prompt and tool presentation by default. `allow_cross_prompt_pairs=True` is an explicit change of comparison. Use `QualityFacetFilter` to document which examples you kept and check `HonestDataLedger` for how many remain.

**Next:** [Diagnose failures](../benchmarks.md#diagnostics) · [Check reliability across trials](task-authoring-and-facets.md#scorecards) · [Python API](../reference/api.md#rollouts)
