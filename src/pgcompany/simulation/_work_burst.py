"""Work-Burst self-continuation, Promises Callback & ``$0`` memory distillation (TC-30).

Preserves all Decision Barrier concurrency invariants:
- Zero wall-clock ``sleep`` and zero global ``random`` (all jitter derived strictly from
  ``NamedRNGRegistry``).
- Enqueues follow-up ``work_burst`` and ``external_promise_callback`` rows strictly into
  ``sim_event_queue`` (0 new DDL) at future simulated timestamps so frozen-snapshot optimistic
  locking and cross-step causal dependencies remain 100% authentic.
- Distills lightweight factual ``actor_memories`` strictly through ``kernel.memories``
  (Layer-3 isolated, bound to ``source_entity_refs`` so dynamic revocations & departures
  organically trigger ``strict_revoke`` invalidation).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.observation import MemoryRevocationMode
from pgcompany.contracts.shocks import (
    ExternalCallbackConfig,
    MemoryDistillationConfig,
    WorkBurstConfig,
)
from pgcompany.contracts.simulation import (
    PHASE_DECISION,
    BarrierCommitRecord,
    BarrierProposal,
    SimEvent,
)
from pgcompany.contracts.tools import ToolExecutionReceipt
from pgcompany.kernel.acl import record_visibility_receipt
from pgcompany.kernel.memories import record_actor_memory
from pgcompany.simulation.local_clock import ActorLocalClock
from pgcompany.simulation.observe import observe_actor_obligations
from pgcompany.simulation.rng import NamedRNGRegistry, NamedRNGStream
from pgcompany.store import sim_queue_repo

ConnFactory = Callable[[], AbstractContextManager[psycopg.Connection[Any]]]

_READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "read_record",
        "read_record_page",
        "search_records",
        "list_records",
        "list_obligations",
        "lookup_directory",
        "noop",
        "wait",
    }
)
_TEXT_WORD_ARG_KEYS: tuple[str, ...] = (
    "body",
    "body_text",
    "content",
    "content_text",
    "minutes_body",
    "minutes_title",
    "minutes_text",
    "transcript_body",
    "transcript_title",
    "transcript_text",
    "note",
    "notes",
    "merge_note",
    "title",
    "subject",
    "summary",
    "rationale",
    "comment",
    "reason",
)
_TOOL_BASE_OVERHEAD: dict[str, float] = {
    "publish_document": 10.0,
    "open_pull_request": 10.0,
    "submit_code_review": 8.0,
    "merge_pull_request": 6.0,
    "create_release": 10.0,
    "create_issue": 6.0,
    "approve_request": 5.0,
    "approve_purchase_order": 7.0,
    "submit_vendor_quote": 9.0,
    "issue_rfq": 9.0,
    "complete_meeting": 12.0,
    "publish_meeting_transcript": 8.0,
    "send_message": 5.0,
}


def count_proposal_words(arguments: Mapping[str, Any] | None) -> int:
    """Count total whitespace-delimited words across text-bearing tool arguments."""
    if not arguments:
        return 0
    total = 0
    for key in _TEXT_WORD_ARG_KEYS:
        val = arguments.get(key)
        if isinstance(val, str) and val.strip():
            total += len(val.split())
    return total


def compute_workload_delta_minutes(
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    *,
    config: WorkBurstConfig,
    rng_stream: NamedRNGStream | None = None,
) -> int:
    """Deterministic workload-minute pricing: ``clamp(min, max, base + words / wpm + jitter)``."""
    return compute_barrier_workload_delta_minutes(
        [(tool_name, arguments)],
        config=config,
        rng_stream=rng_stream,
    )


def compute_barrier_workload_delta_minutes(
    committed_writes: Sequence[tuple[str, Mapping[str, Any] | None]],
    *,
    config: WorkBurstConfig,
    rng_stream: NamedRNGStream | None = None,
) -> int:
    """Price total simulated work minutes across ALL committed writes in one barrier."""
    if not committed_writes:
        return config.min_delta_minutes
    total_words = sum(count_proposal_words(args) for _tname, args in committed_writes)
    total_base = sum(
        max(config.base_overhead_minutes, _TOOL_BASE_OVERHEAD.get(tname, 0.0))
        for tname, _args in committed_writes
    )
    raw_minutes = total_base + (total_words / config.words_per_minute)
    jitter = (
        rng_stream.uniform(0.0, config.jitter_max_minutes)
        if rng_stream is not None and config.jitter_max_minutes > 0.0
        else 0.0
    )
    rounded = int(round(raw_minutes + jitter))
    return max(config.min_delta_minutes, min(config.max_delta_minutes, rounded))


def _query_daily_prefix_usage(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    event_kind: str,
    token_prefix: str,
) -> tuple[int, int]:
    """Return ``(existing_count, max_numeric_suffix)`` from PG ``sim_event_queue``.

    Uses exact ``left(dedup_token, length(prefix)) = prefix`` (zero ``LIKE`` wildcard bugs
    on actor IDs containing ``_``) so process restarts / ``resume=True`` never collide.
    """
    cur.execute(
        """
        SELECT dedup_token
          FROM sim_event_queue
         WHERE company_id = %s
           AND actor_id = %s
           AND event_kind = %s
           AND left(dedup_token, length(%s)) = %s
        """,
        (company_id, actor_id, event_kind, token_prefix, token_prefix),
    )
    rows = cur.fetchall()
    max_suffix = 0
    for (tok,) in rows:
        tail = str(tok).rsplit(":", 1)[-1]
        if tail.isdigit():
            max_suffix = max(max_suffix, int(tail))
    return len(rows), max_suffix


@dataclass(frozen=True)
class WindowExhaustedRecord:
    """Auditable record that an actor stopped daily Work-Burst due to shift exhaustion."""

    actor_id: str
    at_sim_time: datetime
    local_day: str
    remaining_work_minutes: float


@dataclass(frozen=True)
class BarrierPostActionBundle:
    """Per-actor committed proposals and tool receipts collected during Phase 3."""

    event: SimEvent
    proposal: BarrierProposal
    records: tuple[BarrierCommitRecord, ...]
    receipts: tuple[ToolExecutionReceipt, ...]


class PostBarrierEvolutionController:
    """Coordinates post-barrier Work-Burst, Promises Callback, and ``$0`` memory distillation."""

    def __init__(
        self,
        *,
        conn_factory: ConnFactory,
        company_id: UUID,
        worker_epoch: int,
        root_seed: str = "pgcompany",
        work_burst_config: WorkBurstConfig | None = None,
        external_callback_config: ExternalCallbackConfig | None = None,
        memory_distillation_config: MemoryDistillationConfig | None = None,
        memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
        allowed_lifecycle_states: Sequence[str] = sim_queue_repo.DEFAULT_SCHEDULER_WRITABLE_STATES,
    ) -> None:
        self._conn_factory = conn_factory
        self._company_id = company_id
        self._worker_epoch = worker_epoch
        self._rng = NamedRNGRegistry(root_seed=root_seed, company_id=company_id)
        self._burst_cfg = work_burst_config
        self._cb_cfg = external_callback_config
        self._mem_cfg = memory_distillation_config
        self._rev_mode = memory_revocation_mode
        self._allowed_states = tuple(allowed_lifecycle_states)

        self._bursts_per_actor_day: dict[tuple[str, str], int] = {}
        self._callbacks_per_actor_day: dict[tuple[str, str], int] = {}
        self._window_exhausted: list[WindowExhaustedRecord] = []
        self.work_bursts_enqueued: int = 0
        self.external_callbacks_enqueued: int = 0
        self.memories_distilled: int = 0

    @property
    def window_exhausted_records(self) -> tuple[WindowExhaustedRecord, ...]:
        return tuple(self._window_exhausted)

    def _distill_memories_and_shown_for_actor(
        self,
        conn: psycopg.Connection[Any],
        *,
        bundle: BarrierPostActionBundle,
        barrier_time: datetime,
        observed_seq: int,
        latest_commit_seq: int,
    ) -> int:
        cfg = self._mem_cfg
        if cfg is None or not cfg.enabled:
            return 0
        actor_id = bundle.event.actor_id or ""
        if not actor_id:
            return 0

        # Collect distinct entities touched: Phase-2 reads + Phase-3 reads + Phase-3 writes
        candidates: list[tuple[str, int, str, str, int]] = []
        seen_eids: set[str] = set()

        for eid, ver, title in bundle.proposal.phase2_read_entities:
            if eid and eid not in seen_eids:
                seen_eids.add(eid)
                candidates.append((eid, max(1, ver), title or eid, "read", observed_seq))

        for rcpt in bundle.receipts:
            if rcpt.status not in ("committed", "scheduled"):
                continue
            eid_raw = rcpt.result.get("entity_id")
            if not isinstance(eid_raw, str) or not eid_raw.strip():
                continue
            eid = eid_raw.strip()
            if eid in seen_eids:
                continue
            seen_eids.add(eid)
            ver_raw = rcpt.result.get("version")
            ver = int(ver_raw) if isinstance(ver_raw, int) and ver_raw >= 1 else 1
            title = str(rcpt.result.get("title") or eid)
            verb = (
                "read" if rcpt.canonical_tool_name in _READ_ONLY_TOOLS else rcpt.canonical_tool_name
            )
            seq_val = rcpt.commit_seq if rcpt.commit_seq is not None else latest_commit_seq
            candidates.append((eid, ver, title, verb, seq_val))

        if not candidates:
            return 0

        written = 0
        if cfg.record_shown_receipts:
            with conn.transaction(), conn.cursor() as cur:
                for eid, ver, _title, verb, seq_val in candidates:
                    if verb == "read":
                        record_visibility_receipt(
                            cur,
                            company_id=self._company_id,
                            principal_id=actor_id,
                            entity_id=eid,
                            version=ver,
                            receipt_kind="shown",
                            at_sim_time=barrier_time,
                            commit_seq=seq_val,
                        )

        for eid, ver, title, verb, seq_val in candidates[: cfg.max_memories_per_barrier_per_actor]:
            summary_text = (
                f"Observed {eid}@v{ver} ({title}) during {bundle.event.event_kind}"
                if verb == "read"
                else f"Executed {verb} on {eid}@v{ver} ({title}) during {bundle.event.event_kind}"
            )
            record_actor_memory(
                conn,
                company_id=self._company_id,
                actor_id=actor_id,
                memory_kind="episodic",
                content_text=summary_text,
                observed_seq=seq_val,
                observed_at=barrier_time,
                source_entity_refs=(eid,),
                confidence=0.9,
                metadata={"distilled_by": "post_barrier_rule", "verb": verb},
                memory_revocation_mode=self._rev_mode,
            )
            written += 1
        return written

    def _maybe_enqueue_work_burst(
        self,
        conn: psycopg.Connection[Any],
        *,
        bundle: BarrierPostActionBundle,
        barrier_time: datetime,
        latest_commit_seq: int,
        horizon_end: datetime,
        actor_kind: str,
        is_active: bool,
        tz_name: str,
        ws_json: dict[str, Any] | None,
    ) -> None:
        cfg = self._burst_cfg
        if cfg is None or not cfg.enabled or not is_active or actor_kind != "internal":
            return
        actor_id = bundle.event.actor_id or ""
        if not actor_id:
            return

        # Must have committed >= 1 effective write action in this barrier
        committed_writes: list[tuple[str, Mapping[str, Any]]] = []
        for idx, rcpt in enumerate(bundle.receipts):
            if (
                rcpt.status in ("committed", "scheduled")
                and rcpt.canonical_tool_name not in _READ_ONLY_TOOLS
            ):
                prop_args: Mapping[str, Any] = {}
                if idx < len(bundle.proposal.proposals):
                    prop_args = bundle.proposal.proposals[idx].arguments
                committed_writes.append((rcpt.canonical_tool_name, prop_args))
        if not committed_writes:
            return

        clk = ActorLocalClock.from_work_schedule_json(ws_json, default_timezone=tz_name)
        win = clk.current_working_window(barrier_time)
        local_day = barrier_time.astimezone(clk.tz).date().isoformat()
        if not win.is_working_hours or win.remaining_work_minutes < cfg.min_remaining_work_minutes:
            self._window_exhausted.append(
                WindowExhaustedRecord(
                    actor_id=actor_id,
                    at_sim_time=barrier_time,
                    local_day=local_day,
                    remaining_work_minutes=round(win.remaining_work_minutes, 2),
                )
            )
            return

        day_key = (actor_id, local_day)
        token_prefix = f"work_burst:{actor_id}:{local_day}:"
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            db_count, db_max_idx = _query_daily_prefix_usage(
                cur,
                company_id=self._company_id,
                actor_id=actor_id,
                event_kind="work_burst",
                token_prefix=token_prefix,
            )
        used = max(self._bursts_per_actor_day.get(day_key, 0), db_count)
        if used >= cfg.max_bursts_per_actor_per_day:
            self._bursts_per_actor_day[day_key] = used
            return

        # Require >= 1 actionable open/waiting obligation owned by this actor
        active_obs = observe_actor_obligations(
            conn,
            company_id=self._company_id,
            principal_id=actor_id,
            snapshot_seq=latest_commit_seq,
            as_of=barrier_time,
            active_only=True,
        )
        actionable = [ob for ob in active_obs if ob.owner_id == actor_id]
        if not actionable:
            return

        next_idx = max(used, db_max_idx) + 1
        primary_tool = committed_writes[0][0]
        stream = self._rng.stream("work_burst", f"{actor_id}:{local_day}:{next_idx}")
        delta_min = compute_barrier_workload_delta_minutes(
            committed_writes, config=cfg, rng_stream=stream
        )
        next_time = barrier_time + timedelta(minutes=delta_min)
        if next_time >= horizon_end or not clk.is_working_time(next_time):
            self._window_exhausted.append(
                WindowExhaustedRecord(
                    actor_id=actor_id,
                    at_sim_time=barrier_time,
                    local_day=local_day,
                    remaining_work_minutes=round(win.remaining_work_minutes, 2),
                )
            )
            return

        with conn.transaction(), conn.cursor() as cur:
            ev = sim_queue_repo.enqueue_sim_event(
                cur,
                company_id=self._company_id,
                worker_epoch=self._worker_epoch,
                scheduled_time=next_time,
                phase=PHASE_DECISION,
                event_kind="work_burst",
                actor_id=actor_id,
                dedup_token=f"{token_prefix}{next_idx:02d}",
                payload={
                    "burst_index": next_idx,
                    "delta_minutes": delta_min,
                    "prev_tool": primary_tool,
                    "prev_tools": [t for t, _ in committed_writes],
                    "open_obligation_ids": [ob.obligation_id for ob in actionable[:5]],
                    "summary": (
                        f"Work-burst #{next_idx} (+{delta_min}m after {primary_tool}); "
                        f"you still own {len(actionable)} open obligation(s): "
                        + ", ".join(ob.obligation_id for ob in actionable[:4])
                    ),
                },
                allowed_states=self._allowed_states,
            )
        if not ev.replayed:
            self._bursts_per_actor_day[day_key] = used + 1
            self.work_bursts_enqueued += 1

    def _maybe_enqueue_external_callbacks(
        self,
        conn: psycopg.Connection[Any],
        *,
        bundle: BarrierPostActionBundle,
        barrier_time: datetime,
        horizon_end: datetime,
        sender_kind: str,
    ) -> None:
        cfg = self._cb_cfg
        if cfg is None or not cfg.enabled:
            return
        sender_id = bundle.event.actor_id or ""
        if not sender_id:
            return

        # Case A: Internal actor sent a message to >= 1 active external actor -> wake external!
        # Case B: External actor wrote a message with follow_up_delay_minutes -> schedule follow-up!
        targets: list[tuple[str, str, int | None]] = []
        for idx, rcpt in enumerate(bundle.receipts):
            if rcpt.status not in ("committed", "scheduled"):
                continue
            if rcpt.canonical_tool_name != "send_message":
                continue
            msg_eid = str(rcpt.result.get("entity_id") or "")
            prop_args: Mapping[str, Any] = (
                bundle.proposal.proposals[idx].arguments
                if idx < len(bundle.proposal.proposals)
                else {}
            )
            raw_delay = prop_args.get("follow_up_delay_minutes")
            explicit_delay = (
                int(raw_delay) if isinstance(raw_delay, int) and raw_delay > 0 else None
            )

            if sender_kind == "internal":
                raw_recips = rcpt.result.get("recipients")
                if (
                    not isinstance(raw_recips, Sequence) or isinstance(raw_recips, (str, bytes))
                ) and msg_eid:
                    with conn.transaction(), conn.cursor() as cur:
                        cur.execute("SET LOCAL TRANSACTION READ ONLY")
                        cur.execute(
                            """
                            SELECT metadata_json->'recipients'
                              FROM entity_versions
                             WHERE company_id = %s
                               AND entity_id = %s
                             ORDER BY version DESC
                             LIMIT 1
                            """,
                            (self._company_id, msg_eid),
                        )
                        mrow = cur.fetchone()
                        if mrow is not None and isinstance(mrow[0], list):
                            raw_recips = mrow[0]
                if not isinstance(raw_recips, Sequence) or isinstance(raw_recips, (str, bytes)):
                    raw_recips = prop_args.get("recipients") or ()
                recip_ids = [str(r).strip() for r in raw_recips if isinstance(r, str) and r.strip()]
                if recip_ids:
                    with conn.transaction(), conn.cursor() as cur:
                        cur.execute("SET LOCAL TRANSACTION READ ONLY")
                        cur.execute(
                            """
                            SELECT actor_id
                              FROM actors
                             WHERE company_id = %s
                               AND actor_id = ANY(%s::text[])
                               AND actor_kind = 'external'
                               AND is_active = TRUE
                            """,
                            (self._company_id, recip_ids),
                        )
                        for (ext_aid,) in cur.fetchall():
                            targets.append((str(ext_aid), msg_eid, explicit_delay))
            elif sender_kind == "external" and explicit_delay is not None:
                targets.append((sender_id, msg_eid, explicit_delay))

        for ext_aid, msg_eid, explicit_delay in targets:
            day_str = barrier_time.date().isoformat()
            cb_key = (ext_aid, day_str)
            cb_prefix = f"ext_cb:{ext_aid}:{day_str}:"
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                db_cb_count, db_cb_max_idx = _query_daily_prefix_usage(
                    cur,
                    company_id=self._company_id,
                    actor_id=ext_aid,
                    event_kind="external_promise_callback",
                    token_prefix=cb_prefix,
                )
            used = max(self._callbacks_per_actor_day.get(cb_key, 0), db_cb_count)
            if used >= cfg.max_callbacks_per_actor_per_day:
                self._callbacks_per_actor_day[cb_key] = used
                continue
            next_idx = max(used, db_cb_max_idx) + 1
            if explicit_delay is not None:
                delay_min = explicit_delay
            else:
                stream = self._rng.stream("external_callback", f"{ext_aid}:{msg_eid}:{next_idx}")
                delay_min = stream.randint(cfg.min_delay_minutes, cfg.max_delay_minutes)
            cb_time = barrier_time + timedelta(minutes=delay_min)
            if cb_time >= horizon_end:
                continue
            with conn.transaction(), conn.cursor() as cur:
                ev = sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=self._company_id,
                    worker_epoch=self._worker_epoch,
                    scheduled_time=cb_time,
                    phase=PHASE_DECISION,
                    event_kind="external_promise_callback",
                    actor_id=ext_aid,
                    dedup_token=f"{cb_prefix}{next_idx:02d}",
                    payload={
                        "callback_day": day_str,
                        "in_reply_to_entity_id": msg_eid,
                        "internal_actor_id": sender_id if sender_kind == "internal" else None,
                        "delay_minutes": delay_min,
                        "summary": (
                            f"External promise follow-up (+{delay_min}m) regarding "
                            f"{msg_eid or 'recent correspondence'} from {sender_id}; "
                            "review and reply via send_message or domain tool."
                        ),
                    },
                    allowed_states=self._allowed_states,
                )
            if not ev.replayed:
                self._callbacks_per_actor_day[cb_key] = used + 1
                self.external_callbacks_enqueued += 1

    def on_barrier_completed(
        self,
        *,
        barrier_time: datetime,
        observed_seq: int,
        latest_commit_seq: int,
        bundles: Sequence[BarrierPostActionBundle],
    ) -> None:
        """Process memory distillation, Work-Burst & external callbacks after Phase 3."""
        if not bundles:
            return
        if (
            (self._burst_cfg is None or not self._burst_cfg.enabled)
            and (self._cb_cfg is None or not self._cb_cfg.enabled)
            and (self._mem_cfg is None or not self._mem_cfg.enabled)
        ):
            return

        with self._conn_factory() as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                _seq, _clk, horizon_end = sim_queue_repo.fetch_company_clock_and_horizon(
                    cur, company_id=self._company_id
                )
                actor_ids = sorted({b.event.actor_id for b in bundles if b.event.actor_id})
                cur.execute(
                    """
                    SELECT actor_id, actor_kind, is_active, timezone, work_schedule_json
                      FROM actors
                     WHERE company_id = %s
                       AND actor_id = ANY(%s::text[])
                    """,
                    (self._company_id, actor_ids),
                )
                actor_meta: dict[str, tuple[str, bool, str, dict[str, Any] | None]] = {
                    str(r[0]): (
                        str(r[1]),
                        bool(r[2]),
                        str(r[3] or "UTC"),
                        dict(r[4]) if isinstance(r[4], dict) else None,
                    )
                    for r in cur.fetchall()
                }

            for bundle in bundles:
                aid = bundle.event.actor_id or ""
                meta = actor_meta.get(aid)
                if meta is None:
                    continue
                actor_kind, is_active, tz_name, ws_json = meta
                self.memories_distilled += self._distill_memories_and_shown_for_actor(
                    conn,
                    bundle=bundle,
                    barrier_time=barrier_time,
                    observed_seq=observed_seq,
                    latest_commit_seq=latest_commit_seq,
                )
                self._maybe_enqueue_work_burst(
                    conn,
                    bundle=bundle,
                    barrier_time=barrier_time,
                    latest_commit_seq=latest_commit_seq,
                    horizon_end=horizon_end,
                    actor_kind=actor_kind,
                    is_active=is_active,
                    tz_name=tz_name,
                    ws_json=ws_json,
                )
                self._maybe_enqueue_external_callbacks(
                    conn,
                    bundle=bundle,
                    barrier_time=barrier_time,
                    horizon_end=horizon_end,
                    sender_kind=actor_kind,
                )


__all__ = [
    "BarrierPostActionBundle",
    "PostBarrierEvolutionController",
    "WindowExhaustedRecord",
    "compute_barrier_workload_delta_minutes",
    "compute_workload_delta_minutes",
    "count_proposal_words",
]
