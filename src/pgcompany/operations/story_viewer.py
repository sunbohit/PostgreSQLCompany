"""Zero-build white-box read-only HTML company story reviewer (TC-30, hard cap ``< 500L``).

Architecture & Security Redlines:
- Pure Python stdlib + ``SET LOCAL TRANSACTION READ ONLY`` (ZERO Node/TS/Vite, ZERO CDN).
- Strictly governed by ``R4-OPS-VIA-KERNEL`` and ``R11-DIRECTOR-NO-EVAL-SECRETS``: ZERO
  imports of ``evaluation/`` and ZERO queries against hidden ``task_cases``.
- Anti-whitewashing rule: top-of-page panels ALWAYS surface ① rejected/failed tool calls &
  ``missed`` arrivals/events, ② ``TC-24`` pathological red-flag summary, ③ dual-actor
  same-moment ``observe()`` permission diff, ④ causal event timeline + multi-version diffs,
  and ⑤ optional ``rollouts.jsonl`` failed-step replay.
- All rendered strings pass through ``html.escape(..., quote=True)`` (strict XSS defense)
  with bounded slicing caps (``max_events=500``, ``max_entities=200``, ``focus_actor_ids``).
"""

from __future__ import annotations

import difflib
import html
import json
import os
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.simulation._blockage_diag import diagnose_company_blockages_on_cursor
from pgcompany.simulation.observe import observe
from pgcompany.store import _story_queries

_CSS = (
    "body{font-family:system-ui,-apple-system,sans-serif;margin:0;padding:18px 24px;"
    "background:#0f172a;color:#e2e8f0;line-height:1.45}"
    "h1,h2,h3{color:#f8fafc;margin:14px 0 8px}h1{font-size:1.45rem}h2{font-size:1.15rem;"
    "border-bottom:1px solid #334155;padding-bottom:4px}"
    ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}"
    ".card{background:#1e293b;border:1px solid #334155;border-radius:8px;padding:12px 14px}"
    ".badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:.78rem;"
    "font-weight:600;margin-right:6px}"
    ".sev-quarantine,.sev-critical{background:#7f1d1d;color:#fecaca}"
    ".sev-warning,.sev-rlvr_not_ready{background:#78350f;color:#fde68a}"
    ".sev-ok{background:#14532d;color:#bbf7d0}"
    "table{width:100%;border-collapse:collapse;font-size:.84rem;margin-top:6px}"
    "th,td{border:1px solid #334155;padding:5px 7px;text-align:left;vertical-align:top}"
    "th{background:#0f172a;color:#94a3b8}code,pre{font-family:ui-monospace,Consolas,monospace;"
    "font-size:.8rem}pre{background:#020617;padding:8px;border-radius:6px;overflow-x:auto;"
    "white-space:pre-wrap;word-break:break-word;max-height:280px}"
    ".muted{color:#94a3b8;font-size:.84rem}"
)


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


@dataclass(frozen=True)
class StoryViewerResult:
    """Summary returned by ``export_company_story_html()``."""

    company_id: UUID
    output_path: Path | None
    html_text: str
    rejected_action_count: int
    missed_item_count: int
    pathological_flag_count: int
    events_rendered: int
    entities_rendered: int
    compare_actors: tuple[str, str] | None
    rollout_failures_rendered: int


def _select_compare_pair(
    actors: Sequence[Mapping[str, Any]],
    explicit: tuple[str, str] | None,
) -> tuple[str, str] | None:
    if explicit is not None:
        return explicit
    active_int = [a["actor_id"] for a in actors if a["actor_kind"] == "internal" and a["is_active"]]
    active_ext = [a["actor_id"] for a in actors if a["actor_kind"] == "external" and a["is_active"]]
    if len(active_int) >= 2:
        return (str(active_int[0]), str(active_int[1]))
    if active_int and active_ext:
        return (str(active_int[0]), str(active_ext[0]))
    return None


def _compute_dual_actor_diff(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    pair: tuple[str, str],
    snapshot_seq: int,
    as_of: datetime,
    max_entities: int,
) -> dict[str, Any]:
    actor_a, actor_b = pair
    obs_a = observe(
        conn,
        company_id=company_id,
        principal_id=actor_a,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        limit=max_entities,
    )
    obs_b = observe(
        conn,
        company_id=company_id,
        principal_id=actor_b,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        limit=max_entities,
    )
    map_a = {r.entity_id: f"v{r.version} ({r.title})" for r in obs_a.records}
    map_b = {r.entity_id: f"v{r.version} ({r.title})" for r in obs_b.records}
    only_a = sorted(set(map_a) - set(map_b))
    only_b = sorted(set(map_b) - set(map_a))
    shared = sorted(set(map_a) & set(map_b))
    return {
        "actor_a": actor_a,
        "actor_b": actor_b,
        "count_a": len(map_a),
        "count_b": len(map_b),
        "shared_count": len(shared),
        "only_a": [(eid, map_a[eid]) for eid in only_a[:40]],
        "only_b": [(eid, map_b[eid]) for eid in only_b[:40]],
        "only_a_total": len(only_a),
        "only_b_total": len(only_b),
    }


def _load_rollout_failures(path: Path | None, *, max_items: int) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    failures: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            if len(failures) >= max_items:
                break
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                failures.append(
                    {
                        "task_id": f"line:{line_no}",
                        "trajectory_id": "<malformed-json>",
                        "failed_steps": ["JSON decode error"],
                        "reasons": ["malformed_jsonl"],
                    }
                )
                continue
            if not isinstance(obj, Mapping):
                continue
            raw_ver = obj.get("verification")
            ver: Mapping[str, Any] = raw_ver if isinstance(raw_ver, Mapping) else {}
            if ver.get("overall_passed") is True:
                continue
            reasons: list[str] = []
            for k in ("collateral_damage", "policy_violations"):
                raw_list = ver.get(k)
                if isinstance(raw_list, list):
                    reasons.extend(f"{k}:{v}" for v in raw_list[:3])
            if not reasons and ver.get("overall_passed") is False:
                reasons.append("outcome_failed")
            elif not reasons and ver.get("execution_status") not in (None, "completed"):
                reasons.append(f"exec:{ver.get('execution_status')}")
            failed_steps = [
                f"step {i}: {rcpt.get('canonical_tool_name')} -> "
                f"{rcpt.get('error_code')}: {rcpt.get('message')}"
                for i, turn in enumerate(obj.get("turns") or obj.get("messages") or ())
                if isinstance(turn, Mapping)
                and isinstance(rcpt := turn.get("tool_receipt"), Mapping)
                and rcpt.get("status") == "rejected"
            ]
            if reasons or failed_steps:
                failures.append(
                    {
                        "task_id": str(obj.get("task_id") or f"line:{line_no}"),
                        "trajectory_id": str(obj.get("trajectory_id") or f"row-{line_no}"),
                        "failed_steps": failed_steps[:6],
                        "reasons": reasons[:6],
                    }
                )
    return failures


def _build_version_diffs(entity_versions: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in entity_versions:
        grouped[str(row["entity_id"])].append(row)
    return [
        {
            "entity_id": eid,
            "label": (
                f"v{p['version']} -> v{c['version']} "
                f"({c['title']}; seq {c['commit_seq']}, by {c['actor_id']})"
            ),
            "diff_text": "\n".join(
                difflib.unified_diff(
                    str(p["body_preview"]).splitlines(),
                    str(c["body_preview"]).splitlines(),
                    fromfile=f"{eid}@v{p['version']}",
                    tofile=f"{eid}@v{c['version']}",
                    lineterm="",
                )
            )
            or "(metadata/ACL-only version transition)",
        }
        for eid, vers in sorted(grouped.items())
        for p, c in zip(vers[:-1], vers[1:], strict=False)
    ]


def _render_html(
    snap: _story_queries.StorySnapshot,
    *,
    flags: Sequence[_story_queries.StoryPathologyReading],
    blockage_summary: dict[str, Any],
    dual_diff: dict[str, Any] | None,
    version_diffs: Sequence[Mapping[str, str]],
    rollout_failures: Sequence[Mapping[str, Any]],
    max_events: int,
    max_entities: int,
    focus_actor_ids: Sequence[str],
) -> str:
    blk_cat = _esc(blockage_summary["overall_category"])
    parts: list[str] = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>PGCompany White-Box Story — {_esc(snap.org_name)}</title>",
        f"<style>{_CSS}</style></head><body>",
        f"<h1>White-Box Company Reviewer — {_esc(snap.org_name)}</h1>",
        f"<p class='muted'>company_id=<code>{_esc(snap.company_id)}</code> | "
        f"pack=<code>{_esc(snap.domain_pack)}</code> | "
        f"lifecycle=<code>{_esc(snap.lifecycle_state)}</code> | "
        f"seq=<code>{snap.current_commit_seq}</code> | "
        f"clock=<code>{_esc(snap.sim_clock.isoformat())}</code> | "
        f"caps=(max_events={max_events}, max_entities={max_entities}, "
        f"focus={_esc(','.join(focus_actor_ids) or 'ALL')})</p>",
        "<div class='grid'><section class='card' id='panel-failures'>",
        f"<h2>1. Rejected / Failed Tool Calls ({snap.rejected_actions_total}) &amp; "
        f"Missed Queue/Obligations ({len(snap.missed_events) + len(snap.missed_obligations)})</h2>",
    ]
    if snap.rejected_actions:
        parts.append(
            "<table><thead><tr><th>Time</th><th>Actor</th><th>Tool</th>"
            "<th>Error</th><th>Message</th></tr></thead><tbody>"
        )
        for ra in snap.rejected_actions:
            parts.append(
                f"<tr><td>{_esc(ra['at_sim_time'])}</td><td><code>{_esc(ra['actor_id'])}</code>"
                f"</td><td><code>{_esc(ra['tool_name'])}</code></td>"
                f"<td><code>{_esc(ra['error_code'] or ra['status'])}</code></td>"
                f"<td>{_esc(ra['message'])}</td></tr>"
            )
        parts.append("</tbody></table>")
    else:
        parts.append("<p class='muted'>Zero rejected/failed tool calls in slice.</p>")

    if snap.missed_events or snap.missed_obligations:
        parts.append("<h3>Missed Arrivals / Queue Events</h3><ul>")
        parts.extend(
            f"<li><code>{_esc(m['event_kind'])}</code> @ {_esc(m['scheduled_time'])} "
            f"actor=<code>{_esc(m['actor_id'])}</code> — {_esc(m['summary'])}</li>"
            for m in snap.missed_events
        )
        parts.extend(
            f"<li>Obligation <code>{_esc(m['obligation_id'])}</code> "
            f"owner=<code>{_esc(m['owner_id'])}</code> due={_esc(m['due_at'])} — "
            f"{_esc(m['required_artifact'])}</li>"
            for m in snap.missed_obligations
        )
        parts.append("</ul>")
    else:
        parts.append("<p class='muted'>Zero missed arrivals/events in slice.</p>")

    parts.append("</section><section class='card' id='panel-pathologies'>")
    parts.append(f"<h2>2. TC-24 Pathological Red-Flag Summary ({len(flags)})</h2>")
    if flags:
        parts.append("<ul>")
        parts.extend(
            f"<li><span class='badge sev-{_esc(f.severity)}'>{_esc(f.flag_id)} "
            f"[{_esc(f.severity)}]</span> <strong>{_esc(f.prototype_name)}</strong>: "
            f"{_esc(f.summary)}</li>"
            for f in flags
        )
        parts.append("</ul>")
    else:
        parts.append("<p><span class='badge sev-ok'>CLEAN</span> Zero Layer 1-3 red flags.</p>")
    s_html = ", ".join(f"<code>{_esc(k)}={v}</code>" for k, v in snap.structural_counts.items())
    r_html = ", ".join(f"<code>{_esc(k)}={v}</code>" for k, v in snap.rlvr_counts.items())
    parts.append(
        f"<p class='muted'><strong>Structural S1-S5</strong>: {s_html}"
        f"<br><strong>RLVR R1-R5</strong>: {r_html}"
        f"<br><strong>Blockage</strong>: <code>{blk_cat}</code> "
        f"(true_blocked={blockage_summary['true_blocked']}, "
        f"reasonable_wait={blockage_summary['reasonable_wait']}) | "
        f"<strong>Memories</strong>: active={snap.memories_summary['active']}, "
        f"invalidated={snap.memories_summary['invalidated']}</p></section></div>"
    )

    parts.append("<section class='card' id='panel-permission-diff' style='margin-top:14px'>")
    parts.append("<h2>3. Dual-Actor Same-Moment observe() Permission Diff</h2>")
    if dual_diff is None:
        parts.append("<p class='muted'>Fewer than 2 active actors available.</p>")
    else:
        aa, ab = _esc(dual_diff["actor_a"]), _esc(dual_diff["actor_b"])
        parts.append(
            f"<p>Comparing <code>{aa}</code> ({dual_diff['count_a']} visible) vs "
            f"<code>{ab}</code> ({dual_diff['count_b']} visible) at seq={snap.current_commit_seq}: "
            f"shared={dual_diff['shared_count']}, only_A={dual_diff['only_a_total']}, "
            f"only_B={dual_diff['only_b_total']}.</p>"
            f"<div class='grid'><div><h3>Visible ONLY to {aa}</h3><ul>"
            + "".join(
                f"<li><code>{_esc(e)}</code> — {_esc(t)}</li>" for e, t in dual_diff["only_a"]
            )
            + f"</ul></div><div><h3>Visible ONLY to {ab}</h3><ul>"
            + "".join(
                f"<li><code>{_esc(e)}</code> — {_esc(t)}</li>" for e, t in dual_diff["only_b"]
            )
            + "</ul></div></div>"
        )
    parts.append("</section><section class='card' id='panel-timeline' style='margin-top:14px'>")
    parts.append(
        f"<h2>4. Causal Event Timeline ({len(snap.events)}/{snap.events_total}) &amp; "
        f"Multi-Version Diffs ({len(version_diffs)})</h2>"
        "<table><thead><tr><th>Seq</th><th>Time</th><th>Actor</th><th>Event</th>"
        "<th>Origin</th><th>Entity Refs</th></tr></thead><tbody>"
    )
    parts.extend(
        f"<tr><td>{ev['commit_seq']}</td><td>{_esc(ev['occurred_at'])}</td>"
        f"<td><code>{_esc(ev['actor_id'])}</code></td><td><code>{_esc(ev['event_type'])}</code>"
        f"</td><td>{_esc(ev['origin_kind'])}</td>"
        f"<td><code>{_esc(', '.join(str(x) for x in ev['entity_refs'][:6]))}</code></td></tr>"
        for ev in snap.events
    )
    parts.append("</tbody></table>")
    parts.extend(
        f"<h3><code>{_esc(vd['entity_id'])}</code> — {_esc(vd['label'])}</h3>"
        f"<pre>{_esc(vd['diff_text'])}</pre>"
        for vd in version_diffs[:60]
    )
    parts.append("</section>")

    if rollout_failures:
        parts.append(
            "<section class='card' id='panel-rollouts' style='margin-top:14px'>"
            f"<h2>5. Rollouts Failed-Step Locator ({len(rollout_failures)})</h2>"
            "<table><thead><tr><th>Task ID</th><th>Trajectory</th>"
            "<th>Failure Reasons</th><th>Failed Steps</th></tr></thead><tbody>"
        )
        parts.extend(
            f"<tr><td><code>{_esc(rf['task_id'])}</code></td>"
            f"<td><code>{_esc(rf['trajectory_id'])}</code></td>"
            f"<td>{_esc('; '.join(rf['reasons']))}</td>"
            f"<td><pre>{_esc(chr(10).join(rf['failed_steps']) or '(none)')}</pre></td></tr>"
            for rf in rollout_failures
        )
        parts.append("</tbody></table></section>")

    parts.append("</body></html>")
    return "\n".join(parts)


def export_company_story_html(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    output_path: str | Path | None = None,
    compare_actors: tuple[str, str] | None = None,
    focus_actor_ids: Sequence[str] = (),
    max_events: int = 500,
    max_entities: int = 200,
    rollouts_jsonl: str | Path | None = None,
    extra_pathological_flags: Sequence[Mapping[str, Any]] = (),
) -> StoryViewerResult:
    """Export a zero-build, offline, XSS-safe white-box HTML reviewer for one company."""
    if type(max_events) is not int or max_events < 1:
        raise ValueError(f"max_events must be an integer >= 1, got {max_events!r}")
    if type(max_entities) is not int or max_entities < 1:
        raise ValueError(f"max_entities must be an integer >= 1, got {max_entities!r}")

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        snap = _story_queries.fetch_story_snapshot_cur(
            cur,
            company_id=company_id,
            max_events=max_events,
            max_entities=max_entities,
            focus_actor_ids=focus_actor_ids,
        )
        blockage = diagnose_company_blockages_on_cursor(
            cur,
            company_id=company_id,
            snapshot_seq=snap.current_commit_seq,
            as_of=snap.sim_clock,
        )

    non_routine = [d for d in blockage.obligation_diagnoses if d.obligation_kind != "routine"]
    blocked_cats = {
        "acl_deadlock",
        "approval_bottleneck",
        "infeasible_constraint",
        "unexplained_stall",
    }
    true_blocked = sum(1 for d in non_routine if d.category in blocked_cats)
    blockage_summary = {
        "overall_category": blockage.overall_category,
        "true_blocked": true_blocked,
        "reasonable_wait": sum(1 for d in non_routine if d.category == "reasonable_wait"),
    }
    all_flags = list(snap.raw_flags)
    seen_fids = {f.flag_id for f in all_flags}
    if non_routine and (true_blocked / len(non_routine)) > 0.30 and "PATHO-04" not in seen_fids:
        seen_fids.add("PATHO-04")
        all_flags.append(
            _story_queries.StoryPathologyReading(
                "PATHO-04",
                "critical",
                "spin_loop_zombie_org",
                f"true_blockage_rate={true_blocked}/{len(non_routine)}",
            )
        )
    for raw_fl in extra_pathological_flags:
        fid = str(raw_fl.get("flag_id") or "")
        if fid and fid not in seen_fids:
            seen_fids.add(fid)
            all_flags.append(
                _story_queries.StoryPathologyReading(
                    fid,
                    str(raw_fl.get("severity") or "warning"),
                    str(raw_fl.get("prototype_name") or fid),
                    str(raw_fl.get("observed_summary") or ""),
                )
            )

    chosen_pair = _select_compare_pair(snap.actors, compare_actors)
    dual_diff = (
        _compute_dual_actor_diff(
            conn,
            company_id=company_id,
            pair=chosen_pair,
            snapshot_seq=snap.current_commit_seq,
            as_of=snap.sim_clock,
            max_entities=max_entities,
        )
        if chosen_pair is not None
        else None
    )
    rollout_failures = _load_rollout_failures(
        Path(rollouts_jsonl) if rollouts_jsonl is not None else None, max_items=max_events
    )
    html_text = _render_html(
        snap,
        flags=all_flags,
        blockage_summary=blockage_summary,
        dual_diff=dual_diff,
        version_diffs=_build_version_diffs(snap.entity_versions),
        rollout_failures=rollout_failures,
        max_events=max_events,
        max_entities=max_entities,
        focus_actor_ids=focus_actor_ids,
    )
    resolved_out = Path(output_path) if output_path is not None else None
    if resolved_out is not None:
        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = resolved_out.with_name(f".{resolved_out.name}.tmp.{uuid.uuid4().hex[:8]}")
        try:
            tmp.write_text(html_text, encoding="utf-8")
            os.replace(tmp, resolved_out)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    return StoryViewerResult(
        company_id=company_id,
        output_path=resolved_out,
        html_text=html_text,
        rejected_action_count=snap.rejected_actions_total,
        missed_item_count=len(snap.missed_events) + len(snap.missed_obligations),
        pathological_flag_count=len(all_flags),
        events_rendered=len(snap.events),
        entities_rendered=len({str(r["entity_id"]) for r in snap.entity_versions}),
        compare_actors=chosen_pair,
        rollout_failures_rendered=len(rollout_failures),
    )


__all__ = ["StoryViewerResult", "export_company_story_html"]
