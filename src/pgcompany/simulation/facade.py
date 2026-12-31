"""Thin high-level Python facade for one-command company creation & simulation.

Pure assembly glue over ``bootstrap_sampler``, ``bootstrap_company``, ``DiscreteEventScheduler``,
all three built-in phase handlers, ``LLMBarrierDecider``, ``LogSegmentWriter``, and
``create_logical_snapshot``. Zero new DDL, zero ``kernel/`` or ``domains/`` changes, and
strict lazy import of ``pgcompany.llm`` so ``pgcompany[core]`` never leaks ``httpx``.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
import yaml
from pydantic import ValidationError

from pgcompany.contracts.bootstrap import BootstrapResult, CompanyBootstrapSpec
from pgcompany.contracts.bootstrap_sampler import (
    SamplingBounds,
    VisibilityPosture,
    sample_enterprise_structures,
)
from pgcompany.contracts.config import AppConfig, BudgetConfig, LLMConfig, load_config
from pgcompany.contracts.kernel import StaleEpochError
from pgcompany.contracts.observation import MemoryRevocationMode
from pgcompany.contracts.simulation import BarrierDecisionContext, SchedulerRunResult
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import SplitTag
from pgcompany.domains import build_default_registry
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.simulation._barrier_deciders import (
    BarrierDecider,
    LLMBarrierDecider,
    StubBarrierDecider,
)
from pgcompany.simulation.arrivals import (
    build_arrival_deadline_phase0_handler,
    build_arrival_phase2_handler,
)
from pgcompany.simulation.barrier import ConnFactory
from pgcompany.simulation.bootstrap import bootstrap_company
from pgcompany.simulation.scheduler import DiscreteEventScheduler
from pgcompany.simulation.work_supply import build_routine_phase2_handler
from pgcompany.store import bootstrap_repo
from pgcompany.store.log_segments import (
    LocalLogObjectStore,
    LogSegmentWriter,
    build_llm_audit_hook,
)
from pgcompany.store.snapshot_fork import (
    CompanyNotFoundError,
    LogicalSnapshot,
    SnapshotKind,
    create_logical_snapshot,
)

_VALID_SPLIT_TAGS: frozenset[str] = frozenset({"train", "val", "eval_holdout"})
_VALID_VIS_POSTURES: frozenset[str] = frozenset({"open", "need_to_know", "strict"})
_VALID_SNAPSHOT_KINDS: frozenset[str] = frozenset({"tick_0", "daily", "pre_fork", "manual"})


@dataclass(frozen=True)
class SimulationRunResult:
    """Summary returned by ``run_company_simulation`` / ``arun_company_simulation``."""

    company_id: UUID
    org_name: str
    domain_pack: str
    split_tag: SplitTag
    lifecycle_state: str
    scheduler_result: SchedulerRunResult
    final_commit_seq: int
    frozen_snapshot: LogicalSnapshot | None = None
    snapshot_kind: SnapshotKind | None = None
    snapshot_label: str | None = None
    log_segments_uploaded: int = 0
    log_segments_failed: int = 0
    llm_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        sr = self.scheduler_result
        return {
            "company_id": str(self.company_id),
            "org_name": self.org_name,
            "domain_pack": self.domain_pack,
            "split_tag": self.split_tag,
            "lifecycle_state": self.lifecycle_state,
            "start_clock": sr.start_clock.isoformat(),
            "end_clock": sr.end_clock.isoformat(),
            "timestamps_processed": sr.timestamps_processed,
            "total_events_processed": sr.total_events_processed,
            "total_decisions_attempted": sr.total_decisions_attempted,
            "stop_reason": sr.stop_reason,
            "final_commit_seq": self.final_commit_seq,
            "snapshot_id": (
                str(self.frozen_snapshot.snapshot_id) if self.frozen_snapshot is not None else None
            ),
            "snapshot_seq": (
                self.frozen_snapshot.snapshot_seq if self.frozen_snapshot is not None else None
            ),
            "snapshot_kind": self.snapshot_kind,
            "snapshot_label": self.snapshot_label,
            "log_segments_uploaded": self.log_segments_uploaded,
            "log_segments_failed": self.log_segments_failed,
            "llm_enabled": self.llm_enabled,
        }


def load_bootstrap_spec_file(path: str | Path) -> CompanyBootstrapSpec:
    """Load and strictly validate (``extra="forbid"``) a YAML/JSON ``CompanyBootstrapSpec``."""
    spec_path = Path(path)
    if not spec_path.is_file():
        raise FileNotFoundError(f"Bootstrap spec file not found: {spec_path}")
    try:
        raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse bootstrap spec {spec_path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError(f"Bootstrap spec root must be a mapping, got {type(raw).__name__}")
    try:
        return CompanyBootstrapSpec.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Invalid bootstrap spec in {spec_path}:\n{exc}") from exc


def resolve_company_bootstrap_spec(
    *,
    spec: CompanyBootstrapSpec | str | Path | None = None,
    domain_pack: str | None = None,
    actors: int | None = None,
    external_actors: int | None = None,
    days: int | None = None,
    seed: str | None = None,
    visibility_posture: VisibilityPosture | None = None,
    split_tag: SplitTag = "eval_holdout",
    registry: DomainPackRegistry | None = None,
    start_time: datetime | None = None,
) -> tuple[CompanyBootstrapSpec, DomainPackRegistry]:
    """Validate parameters and resolve a ``CompanyBootstrapSpec`` without touching PostgreSQL."""
    if split_tag not in _VALID_SPLIT_TAGS:
        raise ValueError(
            f"Unsupported split_tag={split_tag!r}; expected one of {sorted(_VALID_SPLIT_TAGS)}"
        )
    eff_reg = registry or build_default_registry()

    if spec is not None:
        overrides = [
            name
            for name, val in (
                ("domain_pack", domain_pack),
                ("actors", actors),
                ("external_actors", external_actors),
                ("days", days),
                ("seed", seed),
                ("visibility_posture", visibility_posture),
                ("start_time", start_time),
            )
            if val is not None
        ]
        if overrides:
            raise ValueError(
                f"Cannot combine explicit 'spec' with scalar sampling argument(s): "
                f"{', '.join(overrides)}"
            )
        resolved = (
            spec if isinstance(spec, CompanyBootstrapSpec) else load_bootstrap_spec_file(spec)
        )
        if resolved.domain_pack not in eff_reg.list_packs():
            raise ValueError(
                f"Unknown domain_pack={resolved.domain_pack!r}; "
                f"registered: {list(eff_reg.list_packs())}"
            )
        return resolved, eff_reg

    eff_pack = "knowledge_collab" if domain_pack is None else domain_pack
    eff_actors = 8 if actors is None else actors
    eff_ext = 1 if external_actors is None else external_actors
    eff_days = 7 if days is None else days
    eff_seed = "default" if seed is None else seed
    eff_vis: VisibilityPosture = (
        "need_to_know" if visibility_posture is None else visibility_posture
    )

    if eff_pack not in eff_reg.list_packs():
        raise ValueError(
            f"Unknown domain_pack={eff_pack!r}; registered: {list(eff_reg.list_packs())}"
        )
    if type(eff_actors) is not int or eff_actors < 2:
        raise ValueError(f"actors must be an integer >= 2, got {eff_actors!r}")
    if type(eff_ext) is not int or eff_ext < 0:
        raise ValueError(f"external_actors must be an integer >= 0, got {eff_ext!r}")
    if type(eff_days) is not int or eff_days < 1:
        raise ValueError(f"days must be an integer >= 1, got {eff_days!r}")
    if eff_vis not in _VALID_VIS_POSTURES:
        raise ValueError(
            f"Unsupported visibility_posture={eff_vis!r}; "
            f"expected one of {sorted(_VALID_VIS_POSTURES)}"
        )

    depth_lo = min(2, eff_actors)
    depth_hi = min(eff_actors, max(depth_lo, min(4, eff_actors)))
    bounds = SamplingBounds(
        internal_size_range=(eff_actors, eff_actors),
        hierarchy_depth_range=(depth_lo, depth_hi),
        external_count_range=(eff_ext, eff_ext),
        visibility_postures=(eff_vis,),
        domain_packs=(eff_pack,),
        horizon_days=eff_days,
    )
    sampled = sample_enterprise_structures(
        root_seed=eff_seed, count=1, start_time=start_time, bounds=bounds
    )[0].spec
    return sampled, eff_reg


def create_company(
    conn: psycopg.Connection[Any],
    *,
    spec: CompanyBootstrapSpec | str | Path | None = None,
    domain_pack: str | None = None,
    actors: int | None = None,
    external_actors: int | None = None,
    days: int | None = None,
    seed: str | None = None,
    visibility_posture: VisibilityPosture | None = None,
    split_tag: SplitTag = "eval_holdout",
    memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
    registry: DomainPackRegistry | None = None,
    company_id: UUID | None = None,
    start_time: datetime | None = None,
) -> BootstrapResult:
    """Create and atomically bootstrap one company with fail-closed ``split_tag='eval_holdout'``."""
    resolved, eff_reg = resolve_company_bootstrap_spec(
        spec=spec,
        domain_pack=domain_pack,
        actors=actors,
        external_actors=external_actors,
        days=days,
        seed=seed,
        visibility_posture=visibility_posture,
        split_tag=split_tag,
        registry=registry,
        start_time=start_time,
    )
    return bootstrap_company(
        conn,
        resolved,
        registry=eff_reg,
        company_id=company_id,
        memory_revocation_mode=memory_revocation_mode,
        split_tag=split_tag,
    )


def validate_live_llm_guard(
    *,
    llm_config: LLMConfig | AppConfig | str | Path,
    confirm_live: bool,
    max_usd: float | None,
    max_tokens: int | None,
    llm_role: str | None = None,
) -> tuple[LLMConfig, BudgetConfig]:
    """Fail-closed live LLM confirmation, budget & role guard (runs before any DB/network I/O)."""
    if not confirm_live:
        raise ValueError(
            "Live LLM simulation requires explicit confirm_live=True to prevent accidental spend"
        )
    if (
        max_usd is None
        or type(max_usd) is bool
        or not isinstance(max_usd, (int, float))
        or not math.isfinite(float(max_usd))
        or float(max_usd) <= 0.0
    ):
        raise ValueError(
            f"Live LLM simulation requires an explicit positive max_usd (> 0), got {max_usd!r}"
        )
    if max_tokens is None or type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError(
            "Live LLM simulation requires an explicit positive integer max_tokens (> 0), "
            f"got {max_tokens!r}"
        )
    if isinstance(llm_config, LLMConfig):
        resolved_llm = llm_config
    elif isinstance(llm_config, AppConfig):
        if llm_config.llm is None:
            raise ValueError("Provided AppConfig has no 'llm' section configured")
        resolved_llm = llm_config.llm
    else:
        app_cfg = load_config(llm_config)
        if app_cfg.llm is None:
            raise ValueError(f"Config file {llm_config} has no 'llm' section configured")
        resolved_llm = app_cfg.llm
    if llm_role is not None:
        if not isinstance(llm_role, str) or not llm_role.strip():
            raise ValueError("llm_role must be a non-empty string")
        if llm_role not in resolved_llm.roles:
            raise ValueError(
                f"Unknown llm_role={llm_role!r}; configured roles: {sorted(resolved_llm.roles)}"
            )
    budget = BudgetConfig(
        mode="live_llm",
        max_usd_per_company=float(max_usd),
        max_tokens_per_company=int(max_tokens),
    )
    return resolved_llm, budget


def _resolve_snapshot_kind(
    *,
    freeze_snapshot: bool,
    snapshot_kind: SnapshotKind | None,
    snapshot_label: str | None,
) -> SnapshotKind | None:
    if snapshot_kind is not None and snapshot_kind not in _VALID_SNAPSHOT_KINDS:
        raise ValueError(
            f"Unsupported snapshot_kind={snapshot_kind!r}; "
            f"expected one of {sorted(_VALID_SNAPSHOT_KINDS)}"
        )
    if snapshot_label is not None and (
        not isinstance(snapshot_label, str) or not snapshot_label.strip()
    ):
        raise ValueError("snapshot_label must be a non-empty string when provided")
    if not freeze_snapshot:
        if snapshot_kind is not None:
            raise ValueError("snapshot_kind requires freeze_snapshot=True")
        if snapshot_label is not None:
            raise ValueError("snapshot_label requires freeze_snapshot=True")
        return None
    if snapshot_kind is not None:
        return snapshot_kind
    if snapshot_label == "tick_0":
        return "tick_0"
    if snapshot_label == "daily":
        return "daily"
    if snapshot_label == "pre_fork":
        return "pre_fork"
    return "manual"


def _default_stub_handler(_ctx: BarrierDecisionContext) -> ActionProposal:
    return ActionProposal.wait(
        "no_actionable_work",
        content_text="WAIT:no_actionable_work — deterministic $0 facade stub",
    )


def _fetch_company_meta(
    conn_factory: ConnFactory, company_id: UUID
) -> tuple[str, str, SplitTag, int, str]:
    with conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        cur.execute(
            """
            SELECT org_name, domain_pack, config_json, current_commit_seq, lifecycle_state
              FROM companies
             WHERE company_id = %s
            """,
            (company_id,),
        )
        row = cur.fetchone()
    if row is None:
        raise CompanyNotFoundError(f"Company {company_id} does not exist")
    cfg = row[2] if isinstance(row[2], Mapping) else {}
    raw_split = cfg.get("split_tag")
    split_val: SplitTag = (
        raw_split if raw_split in ("train", "val", "eval_holdout") else "eval_holdout"
    )
    return str(row[0]), str(row[1]), split_val, int(row[3]), str(row[4])


async def arun_company_simulation(
    conn_factory: ConnFactory,
    *,
    company_id: UUID,
    until: datetime | None = None,
    max_ticks: int | None = None,
    decider: BarrierDecider | None = None,
    llm_config: LLMConfig | AppConfig | str | Path | None = None,
    llm_role: str = "actor_default",
    confirm_live: bool = False,
    max_usd: float | None = None,
    max_tokens: int | None = None,
    log_dir: str | Path | None = None,
    freeze_snapshot: bool = False,
    snapshot_kind: SnapshotKind | None = None,
    snapshot_label: str | None = None,
    mark_finished: bool = False,
    registry: DomainPackRegistry | None = None,
    worker_epoch: int = 1,
    memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
    llm_transport: Any = None,
    llm_environ: Mapping[str, str] | None = None,
) -> SimulationRunResult:
    """Async thin simulation runner wiring all 3 Phase Handlers, optional LLM/logs & snapshot.

    Note on snapshots & lifecycle:
    - ``company_snapshots`` persists ``snapshot_kind`` (``tick_0 | daily | pre_fork | manual``);
      custom ``snapshot_label`` values are echoed in ``SimulationRunResult`` output metadata while
      persisting ``snapshot_kind`` (defaulting to ``'manual'`` unless ``snapshot_kind`` or a valid
      kind name is supplied).
    - Companies remain in ``lifecycle_state='running'`` unless ``mark_finished=True`` is passed,
      which atomically transitions the company to read-only terminal ``lifecycle_state='finished'``.
    """
    if decider is not None and llm_config is not None:
        raise ValueError("Specify at most one of 'decider' or 'llm_config'")
    if until is not None and until.tzinfo is None:
        raise ValueError("until must be timezone-aware (UTC recommended)")
    eff_max_ticks = 10_000 if max_ticks is None else max_ticks
    if type(eff_max_ticks) is not int or eff_max_ticks < 1:
        raise ValueError(f"max_ticks must be an integer >= 1, got {eff_max_ticks!r}")
    if type(worker_epoch) is not int or worker_epoch < 1:
        raise ValueError(f"worker_epoch must be an integer >= 1, got {worker_epoch!r}")
    eff_snap_kind = _resolve_snapshot_kind(
        freeze_snapshot=freeze_snapshot,
        snapshot_kind=snapshot_kind,
        snapshot_label=snapshot_label,
    )

    resolved_llm: LLMConfig | None = None
    budget_cfg: BudgetConfig | None = None
    if llm_config is not None:
        resolved_llm, budget_cfg = validate_live_llm_guard(
            llm_config=llm_config,
            confirm_live=confirm_live,
            max_usd=max_usd,
            max_tokens=max_tokens,
            llm_role=llm_role,
        )

    eff_reg = registry or build_default_registry()
    org_name, domain_pack, split_tag, _, _ = _fetch_company_meta(conn_factory, company_id)

    log_writer: LogSegmentWriter | None = None
    if log_dir is not None:
        root = Path(log_dir)
        obj_store = LocalLogObjectStore(root / "objects")
        log_writer = LogSegmentWriter(
            spool_dir=root / "spool",
            object_store=obj_store,
            writer_id=f"facade-{company_id.hex[:8]}",
        )

    phase0 = {"arrival_deadline_check": build_arrival_deadline_phase0_handler()}
    phase2 = {
        "arrival_trigger": build_arrival_phase2_handler(org_name=org_name),
        "routine_due": build_routine_phase2_handler(),
    }

    uploaded = 0
    failed = 0
    try:
        if resolved_llm is not None:
            try:
                from pgcompany.llm.registry import LLMRegistry
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "Live LLM simulation requires optional extra [llm] (httpx). "
                    "Install it with: pip install 'pgcompany[llm]'"
                ) from exc

            audit_hook = (
                build_llm_audit_hook(log_writer, default_company_id=company_id)
                if log_writer is not None
                else None
            )
            async with LLMRegistry(
                resolved_llm,
                budget_cfg=budget_cfg,
                transport=llm_transport,
                environ=llm_environ,
                audit_hook=audit_hook,
            ) as llm_reg:
                eff_decider: BarrierDecider = LLMBarrierDecider(llm_reg.provider, role=llm_role)
                sched = DiscreteEventScheduler(
                    conn_factory=conn_factory,
                    company_id=company_id,
                    worker_epoch=worker_epoch,
                    registry=eff_reg,
                    decider=eff_decider,
                    phase0_handlers=phase0,
                    phase2_handlers=phase2,
                    memory_revocation_mode=memory_revocation_mode,
                )
                sched_res = await sched.run_until(until=until, max_timestamps=eff_max_ticks)
        else:
            eff_decider = decider or StubBarrierDecider(_default_stub_handler)
            sched = DiscreteEventScheduler(
                conn_factory=conn_factory,
                company_id=company_id,
                worker_epoch=worker_epoch,
                registry=eff_reg,
                decider=eff_decider,
                phase0_handlers=phase0,
                phase2_handlers=phase2,
                memory_revocation_mode=memory_revocation_mode,
            )
            sched_res = await sched.run_until(until=until, max_timestamps=eff_max_ticks)
    finally:
        if log_writer is not None:
            up = log_writer.flush()
            uploaded = up.uploaded_new
            failed = up.failed_count

    if mark_finished:
        with conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
            bootstrap_repo.set_company_lifecycle_state(
                cur,
                company_id=company_id,
                worker_epoch=worker_epoch,
                new_state="finished",
            )
            if cur.rowcount != 1:
                cur.execute(
                    "SELECT current_epoch FROM companies WHERE company_id = %s",
                    (company_id,),
                )
                erow = cur.fetchone()
                if erow is None:
                    raise CompanyNotFoundError(f"Company {company_id} does not exist")
                raise StaleEpochError(company_id, worker_epoch, int(erow[0]))

    _, _, _, final_seq, final_lifecycle = _fetch_company_meta(conn_factory, company_id)
    frozen_snap: LogicalSnapshot | None = None
    if eff_snap_kind is not None:
        with conn_factory() as conn:
            frozen_snap = create_logical_snapshot(
                conn, company_id=company_id, snapshot_kind=eff_snap_kind
            )

    return SimulationRunResult(
        company_id=company_id,
        org_name=org_name,
        domain_pack=domain_pack,
        split_tag=split_tag,
        lifecycle_state=final_lifecycle,
        scheduler_result=sched_res,
        final_commit_seq=final_seq,
        frozen_snapshot=frozen_snap,
        snapshot_kind=eff_snap_kind,
        snapshot_label=snapshot_label,
        log_segments_uploaded=uploaded,
        log_segments_failed=failed,
        llm_enabled=(resolved_llm is not None),
    )


def run_company_simulation(
    conn_factory: ConnFactory,
    *,
    company_id: UUID,
    until: datetime | None = None,
    max_ticks: int | None = None,
    decider: BarrierDecider | None = None,
    llm_config: LLMConfig | AppConfig | str | Path | None = None,
    llm_role: str = "actor_default",
    confirm_live: bool = False,
    max_usd: float | None = None,
    max_tokens: int | None = None,
    log_dir: str | Path | None = None,
    freeze_snapshot: bool = False,
    snapshot_kind: SnapshotKind | None = None,
    snapshot_label: str | None = None,
    mark_finished: bool = False,
    registry: DomainPackRegistry | None = None,
    worker_epoch: int = 1,
    memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
    llm_transport: Any = None,
    llm_environ: Mapping[str, str] | None = None,
) -> SimulationRunResult:
    """Sync entrypoint wrapping ``arun_company_simulation`` (safe zero-LLM default)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "run_company_simulation() cannot be called inside a running asyncio event loop; "
            "await arun_company_simulation(...) instead"
        )
    return asyncio.run(
        arun_company_simulation(
            conn_factory,
            company_id=company_id,
            until=until,
            max_ticks=max_ticks,
            decider=decider,
            llm_config=llm_config,
            llm_role=llm_role,
            confirm_live=confirm_live,
            max_usd=max_usd,
            max_tokens=max_tokens,
            log_dir=log_dir,
            freeze_snapshot=freeze_snapshot,
            snapshot_kind=snapshot_kind,
            snapshot_label=snapshot_label,
            mark_finished=mark_finished,
            registry=registry,
            worker_epoch=worker_epoch,
            memory_revocation_mode=memory_revocation_mode,
            llm_transport=llm_transport,
            llm_environ=llm_environ,
        )
    )


__all__ = [
    "SimulationRunResult",
    "arun_company_simulation",
    "create_company",
    "load_bootstrap_spec_file",
    "resolve_company_bootstrap_spec",
    "run_company_simulation",
    "validate_live_llm_guard",
]
