"""Strict causal stream cutoff guard preventing future blast-temp leakage."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from .contracts import (
    CAUSAL_HORIZONS_SEC,
    FORBIDDEN_FUTURE_FIELDS,
    CausalGuardReport,
    CausalWindowStats,
    StreamTick,
    parse_utc_epoch,
)


def _extract_finite_dome_temp(payload: Mapping[str, Any]) -> float | None:
    """Extract Celsius dome temperature if present and physically finite."""
    val = payload.get("dome_temp_c")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        temp = float(val)
        if -50.0 <= temp <= 2200.0:
            return temp
    vault_f = payload.get("vault_temp_f")
    if isinstance(vault_f, (int, float)) and not isinstance(vault_f, bool) and math.isfinite(float(vault_f)):
        temp_c = (float(vault_f) - 32.0) * (5.0 / 9.0)
        if -50.0 <= temp_c <= 2200.0:
            return temp_c
    return None


def _compute_slope_c_per_min(points: list[tuple[float, float]]) -> float | None:
    """Compute ordinary least squares temperature slope in C/min over valid points."""
    if len(points) < 2:
        return 0.0 if len(points) == 1 else None
    t0 = points[0][0]
    xs = [(ts - t0) / 60.0 for ts, _ in points]
    ys = [temp for _, temp in points]
    n = float(len(xs))
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom <= 1e-12:
        return 0.0
    numer = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    return round(numer / denom, 8)


def _sanitize_tick(tick: StreamTick) -> tuple[StreamTick, list[str]]:
    """Remove forbidden post-swap or future label columns from a tick payload."""
    stripped: list[str] = []
    safe_payload: dict[str, Any] = {}
    for key in sorted(tick.payload):
        if key in FORBIDDEN_FUTURE_FIELDS or key.startswith("future_") or key.startswith("post_swap_"):
            stripped.append(key)
            continue
        safe_payload[key] = tick.payload[key]
    cleaned = StreamTick(
        tick_id=tick.tick_id,
        furnace_id=tick.furnace_id,
        stove_id=tick.stove_id,
        phase=tick.phase,
        schema_version=tick.schema_version,
        epoch_utc=tick.epoch_utc,
        timestamp_utc=tick.timestamp_utc,
        timestamp_raw=tick.timestamp_raw,
        payload=safe_payload,
    )
    return cleaned, stripped


class StoveStreamGuard:
    """Enforces strict pre-decision causal cutoffs on hot-blast stove streams."""

    def __init__(self, forbidden_fields: tuple[str, ...] = FORBIDDEN_FUTURE_FIELDS) -> None:
        self._forbidden = set(forbidden_fields)

    def filter_causal_stream(
        self,
        raw_ticks: Sequence[Mapping[str, Any]],
        decision_ts: str | int | float,
        horizon_seconds: int = 1800,
        furnace_id: str = "BF2",
        stove_id: str | None = None,
    ) -> CausalGuardReport:
        """Keep only ticks strictly before decision_ts and within [decision_ts - horizon, decision_ts)."""
        if horizon_seconds <= 0:
            raise ValueError(f"horizon_seconds must be positive, got {horizon_seconds}")

        decision_epoch, decision_iso = parse_utc_epoch(decision_ts)
        min_epoch = decision_epoch - float(horizon_seconds)

        parsed: list[StreamTick] = []
        for row in raw_ticks:
            tick = StreamTick.from_mapping(row, default_furnace=furnace_id, default_stove=stove_id or "BF2-S1")
            if stove_id is not None and tick.stove_id != stove_id:
                continue
            parsed.append(tick)

        # Deterministic chronological sort independent of raw arrival order
        parsed.sort(key=lambda item: (item.epoch_utc, item.tick_id))

        accepted: list[StreamTick] = []
        dropped_future_ids: list[str] = []
        dropped_stale_count = 0
        stripped_fields_set: set[str] = set()

        for tick in parsed:
            if tick.epoch_utc >= decision_epoch:
                dropped_future_ids.append(tick.tick_id)
                continue
            if tick.epoch_utc < min_epoch:
                dropped_stale_count += 1
                continue
            cleaned, stripped = _sanitize_tick(tick)
            for field_name in stripped:
                stripped_fields_set.add(field_name)
            for key in list(cleaned.payload):
                if key in self._forbidden:
                    cleaned.payload.pop(key, None)
                    stripped_fields_set.add(key)
            accepted.append(cleaned)

        window_summaries: dict[str, CausalWindowStats] = {}
        for name, win_sec in CAUSAL_HORIZONS_SEC.items():
            eff_sec = min(win_sec, horizon_seconds)
            win_start = decision_epoch - float(eff_sec)
            win_ticks = [t for t in accepted if t.epoch_utc >= win_start]
            dome_points: list[tuple[float, float]] = []
            for t in win_ticks:
                temp = _extract_finite_dome_temp(t.payload)
                if temp is not None:
                    dome_points.append((t.epoch_utc, temp))
            temps = [temp for _, temp in dome_points]
            window_summaries[name] = CausalWindowStats(
                horizon_name=name,
                horizon_seconds=eff_sec,
                tick_count=len(win_ticks),
                mean_dome_c=round(sum(temps) / len(temps), 6) if temps else None,
                min_dome_c=round(min(temps), 6) if temps else None,
                max_dome_c=round(max(temps), 6) if temps else None,
                cooling_slope_c_per_min=_compute_slope_c_per_min(dome_points),
            )

        canonical_accepted = [
            {
                "tick_id": t.tick_id,
                "stove_id": t.stove_id,
                "epoch_utc": t.epoch_utc,
                "phase": t.phase,
                "schema_version": t.schema_version,
                "payload": t.payload,
            }
            for t in accepted
        ]
        digest_src = json.dumps(
            {
                "decision_epoch_utc": decision_epoch,
                "horizon_seconds": horizon_seconds,
                "accepted": canonical_accepted,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        causal_digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()

        reasons: list[str] = []
        if dropped_future_ids or stripped_fields_set:
            reasons.append("FUTURE_LEAK_STRIPPED")
        if dropped_stale_count > 0:
            reasons.append("STALE_PRE_HORIZON_DROPPED")
        if not accepted:
            reasons.append("NO_CAUSAL_TICKS_IN_WINDOW")

        target_stove = stove_id or (accepted[-1].stove_id if accepted else "BF2-S1")
        return CausalGuardReport(
            furnace_id=furnace_id,
            stove_id=target_stove,
            decision_epoch_utc=decision_epoch,
            decision_ts_utc=decision_iso,
            horizon_seconds=horizon_seconds,
            accepted_ticks=tuple(accepted),
            dropped_future_count=len(dropped_future_ids),
            dropped_stale_count=dropped_stale_count,
            dropped_tick_ids=tuple(dropped_future_ids),
            stripped_leak_fields=tuple(sorted(stripped_fields_set)),
            window_summaries=window_summaries,
            causal_digest=causal_digest,
            reason_codes=tuple(reasons),
        )

    def verify_future_immutability(
        self,
        base_ticks: Sequence[Mapping[str, Any]],
        future_augmented_ticks: Sequence[Mapping[str, Any]],
        decision_ts: str | int | float,
        horizon_seconds: int = 1800,
        furnace_id: str = "BF2",
        stove_id: str | None = None,
    ) -> dict[str, Any]:
        """Verify adding or altering post-decision ticks produces identical causal digest and windows."""
        base_report = self.filter_causal_stream(
            base_ticks,
            decision_ts=decision_ts,
            horizon_seconds=horizon_seconds,
            furnace_id=furnace_id,
            stove_id=stove_id,
        )
        aug_report = self.filter_causal_stream(
            future_augmented_ticks,
            decision_ts=decision_ts,
            horizon_seconds=horizon_seconds,
            furnace_id=furnace_id,
            stove_id=stove_id,
        )
        immutable = (
            base_report.causal_digest == aug_report.causal_digest
            and base_report.window_summaries == aug_report.window_summaries
        )
        return {
            "immutable": immutable,
            "base_digest": base_report.causal_digest,
            "augmented_digest": aug_report.causal_digest,
            "base_accepted_count": len(base_report.accepted_ticks),
            "augmented_dropped_future_count": aug_report.dropped_future_count,
        }
