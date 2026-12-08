"""Offline leakage and drift probe contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


PSI_ALERT_THRESHOLD: float = 0.25
PSI_BIN_COUNT: int = 5


@dataclass(frozen=True)
class ProbeSample:
    """Offline evaluation sample carrying causal timestamps, features, prediction, and label."""

    sample_id: str
    stove_id: str
    slice_key: str
    decision_ts_utc: str
    max_input_tick_ts_utc: str
    raw_fields: dict[str, Any]
    features: dict[str, float]
    predicted_prob: float
    label: int

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ProbeSample":
        return cls(
            sample_id=str(raw.get("sample_id") or "sample-0"),
            stove_id=str(raw.get("stove_id") or "BF2-S1"),
            slice_key=str(raw.get("slice_key") or "default"),
            decision_ts_utc=str(raw.get("decision_ts_utc") or ""),
            max_input_tick_ts_utc=str(raw.get("max_input_tick_ts_utc") or ""),
            raw_fields=dict(raw.get("raw_fields") or {}),
            features={str(k): float(v) for k, v in dict(raw.get("features") or {}).items()},
            predicted_prob=float(raw.get("predicted_prob", 0.0)),
            label=int(raw.get("label", 0)),
        )


@dataclass(frozen=True)
class SliceBucketMetrics:
    """Safe offline quality metrics for a single slice bucket (handles empty/all-negative slices)."""

    slice_name: str
    total_count: int
    positive_count: int
    negative_count: int
    status_code: str
    pr_auc: float
    ndcg_at_3: float
    ece: float
    mean_prob: float


@dataclass(frozen=True)
class LeakageDriftReport:
    """Full offline causal leakage, PSI distribution drift, and slice evaluation report."""

    leakage_detected: bool
    causal_violation_ids: tuple[str, ...]
    forbidden_field_hits: dict[str, list[str]]
    psi_by_feature: dict[str, float]
    max_psi: float
    drift_alert: bool
    overall_status: str
    slice_reports: tuple[SliceBucketMetrics, ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)
