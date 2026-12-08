"""Causal stream guard public contracts and timestamp normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping


FORBIDDEN_FUTURE_FIELDS: tuple[str, ...] = (
    "post_swap_drop_rate",
    "future_blast_temp_c",
    "next_cycle_drop_c",
    "post_swap_pressure_kpa",
    "realized_swap_outcome",
    "future_label_temp",
    "post_decision_temp_c",
)

CAUSAL_HORIZONS_SEC: dict[str, int] = {
    "window_5m": 300,
    "window_15m": 900,
    "window_30m": 1800,
}

NUMERIC_SENSOR_KEYS: tuple[str, ...] = (
    "dome_temp_c",
    "checker_upper_c",
    "checker_lower_c",
    "blast_pressure_kpa",
    "blast_flow_km3h",
    "gas_calorific_kj",
    "vault_temp_f",
    "checker_mid_c",
    "flue_temp_c",
    "wind_press_bar",
    "adjacent_dome_c",
    "tuyere_bus_temp_c",
)


class CausalTimestampError(ValueError):
    """Raised when a telemetry tick timestamp is missing or unparseable."""


def parse_utc_epoch(raw_ts: str | int | float) -> tuple[float, str]:
    """Normalize ISO-8601 (Z / +/-HH:MM) or epoch seconds into UTC epoch and ISO text."""
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        epoch = float(raw_ts)
        dt = datetime.fromtimestamp(epoch, tz=timezone.utc)
        return epoch, dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise CausalTimestampError("Timestamp must be a non-empty ISO-8601 string or epoch number")

    text = raw_ts.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise CausalTimestampError(f"Invalid ISO-8601 timestamp: {raw_ts!r}") from exc

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp(), dt.strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class StreamTick:
    """Single stove telemetry record normalized to UTC."""

    tick_id: str
    furnace_id: str
    stove_id: str
    phase: str
    schema_version: str
    epoch_utc: float
    timestamp_utc: str
    timestamp_raw: str
    payload: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, record: Mapping[str, Any], default_furnace: str = "BF2", default_stove: str = "BF2-S1") -> "StreamTick":
        raw_ts = record.get("timestamp") or record.get("timestamp_utc") or record.get("ts")
        if raw_ts is None:
            raise CausalTimestampError(f"Record {record.get('tick_id', '<unknown>')} lacks timestamp")
        epoch_utc, iso_utc = parse_utc_epoch(raw_ts)
        tick_id = str(record.get("tick_id") or f"tick-{int(epoch_utc)}")
        furnace_id = str(record.get("furnace_id") or default_furnace)
        stove_id = str(record.get("stove_id") or default_stove)
        phase = str(record.get("phase") or "BOTTLED").upper()
        schema_version = str(record.get("schema_version") or "v3").lower()
        clean_payload: dict[str, Any] = {}
        for key, value in record.items():
            if key in {"tick_id", "furnace_id", "stove_id", "phase", "schema_version", "timestamp", "timestamp_utc", "ts"}:
                continue
            clean_payload[key] = value
        return cls(
            tick_id=tick_id,
            furnace_id=furnace_id,
            stove_id=stove_id,
            phase=phase,
            schema_version=schema_version,
            epoch_utc=epoch_utc,
            timestamp_utc=iso_utc,
            timestamp_raw=str(raw_ts),
            payload=clean_payload,
        )


@dataclass(frozen=True)
class CausalWindowStats:
    """Rolling summary strictly within [decision_ts - horizon, decision_ts)."""

    horizon_name: str
    horizon_seconds: int
    tick_count: int
    mean_dome_c: float | None
    min_dome_c: float | None
    max_dome_c: float | None
    cooling_slope_c_per_min: float | None


@dataclass(frozen=True)
class CausalGuardReport:
    """Result of causal cutoff filtering and future field sanitization."""

    furnace_id: str
    stove_id: str
    decision_epoch_utc: float
    decision_ts_utc: str
    horizon_seconds: int
    accepted_ticks: tuple[StreamTick, ...]
    dropped_future_count: int
    dropped_stale_count: int
    dropped_tick_ids: tuple[str, ...]
    stripped_leak_fields: tuple[str, ...]
    window_summaries: dict[str, CausalWindowStats]
    causal_digest: str
    reason_codes: tuple[str, ...]
