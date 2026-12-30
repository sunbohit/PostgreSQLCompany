"""Per-actor local timezone working-hours clock, holiday calendar & routine recurrence (TC-15).

Zero third-party dependencies (uses Python 3.12+ stdlib ``zoneinfo.ZoneInfo``).
All public inputs and outputs use timezone-aware UTC ``datetime`` instances while shift
boundaries, workdays, personal days off, and organization holidays are evaluated in each
actor's local calendar timezone (accurately handling cross-timezone shifts like UTC-8 vs UTC+8
and DST transitions).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pgcompany.agents.context_builder import WorkingHoursWindow
from pgcompany.contracts.bootstrap import RoutineCadenceSpec, WorkScheduleSpec


def validate_timezone_name(tz_name: str) -> ZoneInfo:
    """Resolve an IANA timezone name (or fail closed with ``ValueError``)."""
    cleaned = tz_name.strip()
    if not cleaned:
        raise ValueError("Timezone name must be non-empty")
    try:
        return ZoneInfo(cleaned)
    except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
        raise ValueError(f"Unknown IANA timezone {tz_name!r}") from exc


def _parse_hhmm(hhmm: str) -> time:
    h_s, m_s = hhmm.strip().split(":")
    return time(hour=int(h_s), minute=int(m_s))


@dataclass(frozen=True)
class ActorLocalClock:
    """Immutable local-time schedule calculator for a single actor."""

    timezone_name: str
    tz: ZoneInfo
    shift_start: time
    shift_end: time
    workdays: frozenset[int]
    holidays: frozenset[date]
    daily_meeting_overhead_minutes: float

    @classmethod
    def from_schedule(
        cls,
        schedule: WorkScheduleSpec,
        *,
        org_holidays: Iterable[date] = (),
    ) -> ActorLocalClock:
        tz = validate_timezone_name(schedule.timezone)
        holidays = frozenset((*schedule.personal_days_off, *org_holidays))
        return cls(
            timezone_name=schedule.timezone,
            tz=tz,
            shift_start=_parse_hhmm(schedule.shift_start),
            shift_end=_parse_hhmm(schedule.shift_end),
            workdays=frozenset(schedule.workdays),
            holidays=holidays,
            daily_meeting_overhead_minutes=schedule.daily_meeting_overhead_minutes,
        )

    @classmethod
    def from_work_schedule_json(
        cls,
        raw: dict[str, object] | None,
        *,
        default_timezone: str = "UTC",
        org_holidays: Iterable[date] = (),
    ) -> ActorLocalClock:
        data: dict[str, object] = dict(raw) if isinstance(raw, dict) else {}
        if "timezone" not in data:
            data["timezone"] = default_timezone
        extra_org = data.pop("org_holidays", None)
        merged_holidays: list[date] = list(org_holidays)
        if isinstance(extra_org, list):
            for item in extra_org:
                if isinstance(item, str):
                    merged_holidays.append(date.fromisoformat(item))
        spec = WorkScheduleSpec.model_validate(data)
        return cls.from_schedule(spec, org_holidays=merged_holidays)

    def is_working_day(self, local_day: date) -> bool:
        return local_day.weekday() in self.workdays and local_day not in self.holidays

    def shift_bounds_utc(self, local_day: date) -> tuple[datetime, datetime]:
        """Return half-open ``[shift_start_utc, shift_end_utc)`` for ``local_day``."""
        start_local = datetime.combine(local_day, self.shift_start, tzinfo=self.tz)
        end_local = datetime.combine(local_day, self.shift_end, tzinfo=self.tz)
        return start_local.astimezone(UTC), end_local.astimezone(UTC)

    def is_working_time(self, at_utc: datetime) -> bool:
        if at_utc.tzinfo is None:
            raise ValueError("at_utc must be timezone-aware")
        utc_dt = at_utc.astimezone(UTC)
        local_dt = utc_dt.astimezone(self.tz)
        local_day = local_dt.date()
        if not self.is_working_day(local_day):
            return False
        s_utc, e_utc = self.shift_bounds_utc(local_day)
        return s_utc <= utc_dt < e_utc

    def current_working_window(self, at_utc: datetime) -> WorkingHoursWindow:
        """Build Section-3 ``WorkingHoursWindow`` for ``HierarchicalContextBuilder``."""
        if at_utc.tzinfo is None:
            raise ValueError("at_utc must be timezone-aware")
        utc_dt = at_utc.astimezone(UTC)
        local_dt = utc_dt.astimezone(self.tz)
        local_day = local_dt.date()
        shift_start_s = self.shift_start.strftime("%H:%M")
        shift_end_s = self.shift_end.strftime("%H:%M")

        if not self.is_working_day(local_day):
            return WorkingHoursWindow(
                timezone_name=self.timezone_name,
                shift_start_local=shift_start_s,
                shift_end_local=shift_end_s,
                remaining_work_minutes=0.0,
                is_working_hours=False,
            )

        s_utc, e_utc = self.shift_bounds_utc(local_day)
        if s_utc <= utc_dt < e_utc:
            raw_remaining = (e_utc - utc_dt).total_seconds() / 60.0
            shift_total = max(1.0, (e_utc - s_utc).total_seconds() / 60.0)
            # Prorate daily meeting overhead over the remaining fraction of today's shift
            prorated_overhead = self.daily_meeting_overhead_minutes * (raw_remaining / shift_total)
            effective_rem = max(0.0, round(raw_remaining - prorated_overhead, 1))
            return WorkingHoursWindow(
                timezone_name=self.timezone_name,
                shift_start_local=shift_start_s,
                shift_end_local=shift_end_s,
                remaining_work_minutes=effective_rem,
                is_working_hours=True,
            )
        return WorkingHoursWindow(
            timezone_name=self.timezone_name,
            shift_start_local=shift_start_s,
            shift_end_local=shift_end_s,
            remaining_work_minutes=0.0,
            is_working_hours=False,
        )

    def next_working_start(self, at_utc: datetime, *, max_search_days: int = 366) -> datetime:
        """Return ``at_utc`` if currently in working hours, else the next shift start in UTC."""
        if at_utc.tzinfo is None:
            raise ValueError("at_utc must be timezone-aware")
        utc_dt = at_utc.astimezone(UTC)
        local_dt = utc_dt.astimezone(self.tz)
        local_day = local_dt.date()

        for delta_days in range(max_search_days):
            day = local_day + timedelta(days=delta_days)
            if not self.is_working_day(day):
                continue
            s_utc, e_utc = self.shift_bounds_utc(day)
            if utc_dt < s_utc:
                return s_utc
            if s_utc <= utc_dt < e_utc:
                return utc_dt
        raise ValueError(
            f"No working day found within {max_search_days} days from {at_utc.isoformat()}"
        )

    def available_work_minutes(
        self,
        start_utc: datetime,
        end_utc: datetime,
        *,
        subtract_meeting_overhead: bool = True,
    ) -> float:
        """Compute exact net available working minutes in ``[start_utc, end_utc)``."""
        if start_utc.tzinfo is None or end_utc.tzinfo is None:
            raise ValueError("start_utc and end_utc must be timezone-aware")
        s_all = start_utc.astimezone(UTC)
        e_all = end_utc.astimezone(UTC)
        if e_all <= s_all:
            return 0.0

        first_local_day = s_all.astimezone(self.tz).date() - timedelta(days=1)
        last_local_day = e_all.astimezone(self.tz).date() + timedelta(days=1)
        total_min = 0.0
        cur_day = first_local_day
        while cur_day <= last_local_day:
            if self.is_working_day(cur_day):
                sh_s, sh_e = self.shift_bounds_utc(cur_day)
                ov_s = max(s_all, sh_s)
                ov_e = min(e_all, sh_e)
                if ov_e > ov_s:
                    ov_min = (ov_e - ov_s).total_seconds() / 60.0
                    shift_min = max(1.0, (sh_e - sh_s).total_seconds() / 60.0)
                    if subtract_meeting_overhead and self.daily_meeting_overhead_minutes > 0.0:
                        overhead = self.daily_meeting_overhead_minutes * (ov_min / shift_min)
                        ov_min = max(0.0, ov_min - overhead)
                    total_min += ov_min
            cur_day += timedelta(days=1)
        return round(total_min, 2)

    def iter_routine_occurrences(
        self,
        cadence: RoutineCadenceSpec,
        start_utc: datetime,
        end_utc: datetime,
        *,
        series_origin: datetime | None = None,
    ) -> tuple[datetime, ...]:
        """Enumerate deterministic UTC trigger timestamps for ``cadence`` in ``[start, end]``.

        When ``series_origin`` is provided, ``biweekly`` even/odd calendar-week parity stays
        pinned to ``series_origin`` across crash restarts instead of drifting to ``start_utc``.
        """
        if start_utc.tzinfo is None or end_utc.tzinfo is None:
            raise ValueError("start_utc and end_utc must be timezone-aware")
        if series_origin is not None and series_origin.tzinfo is None:
            raise ValueError("series_origin must be timezone-aware")
        s_all = start_utc.astimezone(UTC)
        e_all = end_utc.astimezone(UTC)
        if e_all < s_all:
            return ()

        target_t = _parse_hhmm(cadence.local_time)
        first_day = s_all.astimezone(self.tz).date() - timedelta(days=1)
        last_day = e_all.astimezone(self.tz).date() + timedelta(days=1)
        anchor_src = series_origin.astimezone(UTC) if series_origin is not None else s_all
        anchor_day = anchor_src.astimezone(self.tz).date()
        anchor_monday = anchor_day - timedelta(days=anchor_day.weekday())

        occurrences: list[datetime] = []
        cur_day = first_day
        while cur_day <= last_day:
            matches_freq = False
            if cadence.frequency == "daily":
                matches_freq = True
            elif cadence.frequency == "weekly":
                target_wd = cadence.weekday if cadence.weekday is not None else min(self.workdays)
                matches_freq = cur_day.weekday() == target_wd
            elif cadence.frequency == "biweekly":
                target_wd = cadence.weekday if cadence.weekday is not None else min(self.workdays)
                cur_monday = cur_day - timedelta(days=cur_day.weekday())
                week_delta = (cur_monday - anchor_monday).days // 7
                matches_freq = cur_day.weekday() == target_wd and (week_delta % 2 == 0)
            elif cadence.frequency == "monthly":
                target_dom = cadence.day_of_month if cadence.day_of_month is not None else 1
                matches_freq = cur_day.day == target_dom

            if matches_freq:
                if cadence.respect_holidays and not self.is_working_day(cur_day):
                    cur_day += timedelta(days=1)
                    continue
                trig_utc = datetime.combine(cur_day, target_t, tzinfo=self.tz).astimezone(UTC)
                if s_all <= trig_utc <= e_all:
                    occurrences.append(trig_utc)
            cur_day += timedelta(days=1)

        return tuple(sorted(set(occurrences)))


def build_actor_local_clocks(
    schedules: Sequence[tuple[str, WorkScheduleSpec]],
    *,
    org_holidays: Iterable[date] = (),
) -> dict[str, ActorLocalClock]:
    """Construct an ``actor_id -> ActorLocalClock`` lookup sharing ``org_holidays``."""
    hols = tuple(org_holidays)
    return {
        actor_id: ActorLocalClock.from_schedule(sched, org_holidays=hols)
        for actor_id, sched in schedules
    }


__all__ = [
    "ActorLocalClock",
    "build_actor_local_clocks",
    "validate_timezone_name",
]
