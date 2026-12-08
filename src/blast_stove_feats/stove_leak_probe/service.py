"""Offline causal leakage detector, PSI drift probe, and empty/all-negative safe evaluator."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from ..stove_stream_guard.contracts import FORBIDDEN_FUTURE_FIELDS, parse_utc_epoch
from .contracts import (
    PSI_ALERT_THRESHOLD,
    PSI_BIN_COUNT,
    LeakageDriftReport,
    ProbeSample,
    SliceBucketMetrics,
)


def _safe_pr_auc(samples: Sequence[ProbeSample]) -> float:
    """Compute step-wise PR-AUC; caller must ensure positive_count > 0."""
    pos_total = sum(1 for s in samples if s.label == 1)
    if pos_total <= 0:
        return 0.0
    ordered = sorted(samples, key=lambda s: s.predicted_prob, reverse=True)
    tp = 0
    fp = 0
    prev_recall = 0.0
    auc = 0.0
    for item in ordered:
        if item.label == 1:
            tp += 1
        else:
            fp += 1
        recall = float(tp) / float(pos_total)
        precision = float(tp) / float(tp + fp)
        auc += (recall - prev_recall) * precision
        prev_recall = recall
    return round(auc, 6)


def _safe_ndcg_at_k(samples: Sequence[ProbeSample], k: int = 3) -> float:
    """Compute NDCG@k; returns 0.0 safely when no positives exist."""
    pos_total = sum(1 for s in samples if s.label == 1)
    if not samples or pos_total <= 0:
        return 0.0
    ordered = sorted(samples, key=lambda s: s.predicted_prob, reverse=True)[:k]
    dcg = 0.0
    for idx, item in enumerate(ordered):
        rel = 1.0 if item.label == 1 else 0.0
        dcg += rel / math.log2(float(idx) + 2.0)
    ideal_hits = min(k, pos_total)
    idcg = sum(1.0 / math.log2(float(idx) + 2.0) for idx in range(ideal_hits))
    if idcg <= 1e-12:
        return 0.0
    return round(dcg / idcg, 6)


def _safe_ece(samples: Sequence[ProbeSample], bins: int = 5) -> float:
    """Compute Expected Calibration Error across probability bins."""
    if not samples:
        return 0.0
    n = float(len(samples))
    ece = 0.0
    for b in range(bins):
        lo = float(b) / float(bins)
        hi = float(b + 1) / float(bins)
        bucket = [
            s
            for s in samples
            if (lo <= s.predicted_prob < hi) or (b == bins - 1 and abs(s.predicted_prob - 1.0) <= 1e-12)
        ]
        if not bucket:
            continue
        avg_conf = sum(s.predicted_prob for s in bucket) / float(len(bucket))
        avg_acc = sum(float(s.label) for s in bucket) / float(len(bucket))
        ece += (float(len(bucket)) / n) * abs(avg_conf - avg_acc)
    return round(ece, 6)


def _compute_psi(ref_vals: Sequence[float], cur_vals: Sequence[float], bins: int = PSI_BIN_COUNT) -> float:
    """Compute Population Stability Index with quantile-like uniform range binning and eps floor."""
    if not ref_vals or not cur_vals:
        return 0.0
    low = min(min(ref_vals), min(cur_vals))
    high = max(max(ref_vals), max(cur_vals))
    if abs(high - low) <= 1e-12:
        return 0.0

    step = (high - low) / float(bins)
    ref_counts = [0] * bins
    cur_counts = [0] * bins
    for val in ref_vals:
        idx = min(bins - 1, max(0, int((val - low) / step)))
        ref_counts[idx] += 1
    for val in cur_vals:
        idx = min(bins - 1, max(0, int((val - low) / step)))
        cur_counts[idx] += 1

    eps = 1e-6
    ref_total = float(len(ref_vals))
    cur_total = float(len(cur_vals))
    psi = 0.0
    for rc, cc in zip(ref_counts, cur_counts):
        p_ref = max(eps, float(rc) / ref_total)
        p_cur = max(eps, float(cc) / cur_total)
        psi += (p_cur - p_ref) * math.log(p_cur / p_ref)
    return round(max(0.0, psi), 6)


class StoveLeakProbe:
    """Offline leakage & distribution drift probe with safe empty/all-negative bucket metrics."""

    def __init__(self, psi_alert_threshold: float = PSI_ALERT_THRESHOLD) -> None:
        self._psi_alert_threshold = float(psi_alert_threshold)

    def evaluate_slice(self, slice_name: str, samples: Sequence[ProbeSample]) -> SliceBucketMetrics:
        """Compute slice metrics safely without division by zero on empty or all-negative buckets."""
        total = len(samples)
        if total == 0:
            return SliceBucketMetrics(
                slice_name=slice_name,
                total_count=0,
                positive_count=0,
                negative_count=0,
                status_code="EMPTY_SLICE",
                pr_auc=0.0,
                ndcg_at_3=0.0,
                ece=0.0,
                mean_prob=0.0,
            )

        pos = sum(1 for s in samples if s.label == 1)
        neg = total - pos
        mean_prob = round(sum(s.predicted_prob for s in samples) / float(total), 6)
        ece = _safe_ece(samples)

        if pos == 0:
            return SliceBucketMetrics(
                slice_name=slice_name,
                total_count=total,
                positive_count=0,
                negative_count=neg,
                status_code="ALL_NEGATIVE_BUCKET",
                pr_auc=0.0,
                ndcg_at_3=0.0,
                ece=ece,
                mean_prob=mean_prob,
            )

        status = "ALL_POSITIVE_BUCKET" if neg == 0 else "OK"
        return SliceBucketMetrics(
            slice_name=slice_name,
            total_count=total,
            positive_count=pos,
            negative_count=neg,
            status_code=status,
            pr_auc=_safe_pr_auc(samples),
            ndcg_at_3=_safe_ndcg_at_k(samples, k=3),
            ece=ece,
            mean_prob=mean_prob,
        )

    def run_probe(
        self,
        raw_samples: Sequence[ProbeSample | Mapping[str, Any]],
        reference_features: Mapping[str, Sequence[float]] | None = None,
        explicit_empty_slices: Sequence[str] = (),
    ) -> LeakageDriftReport:
        """Run causal timestamp check, forbidden field scan, PSI drift check, and bucketed eval."""
        samples = [
            s if isinstance(s, ProbeSample) else ProbeSample.from_mapping(s)
            for s in raw_samples
        ]
        causal_violations: list[str] = []
        forbidden_hits: dict[str, list[str]] = {}

        for item in samples:
            if item.decision_ts_utc and item.max_input_tick_ts_utc:
                dec_ep, _ = parse_utc_epoch(item.decision_ts_utc)
                tick_ep, _ = parse_utc_epoch(item.max_input_tick_ts_utc)
                if tick_ep >= dec_ep:
                    causal_violations.append(item.sample_id)

            bad_keys = [
                k
                for k in sorted(item.raw_fields)
                if k in FORBIDDEN_FUTURE_FIELDS or k.startswith("future_") or k.startswith("post_swap_")
            ]
            if bad_keys:
                forbidden_hits[item.sample_id] = bad_keys

        psi_by_feature: dict[str, float] = {}
        if reference_features:
            for feat_name, ref_vals in reference_features.items():
                cur_vals = [s.features[feat_name] for s in samples if feat_name in s.features]
                psi_by_feature[feat_name] = _compute_psi([float(v) for v in ref_vals], cur_vals)

        max_psi = max(psi_by_feature.values(), default=0.0)
        drift_alert = max_psi > self._psi_alert_threshold
        leakage_detected = bool(causal_violations or forbidden_hits)

        buckets: dict[str, list[ProbeSample]] = {}
        for slice_name in explicit_empty_slices:
            buckets.setdefault(slice_name, [])
        for item in samples:
            buckets.setdefault(item.slice_key, []).append(item)

        slice_reports = tuple(
            self.evaluate_slice(name, buckets[name]) for name in sorted(buckets)
        )

        if leakage_detected:
            overall = "LEAKAGE_DETECTED"
        elif drift_alert:
            overall = "DRIFT_ALERT"
        elif not samples:
            overall = "EMPTY_EVAL_SET"
        else:
            overall = "PASS"

        return LeakageDriftReport(
            leakage_detected=leakage_detected,
            causal_violation_ids=tuple(causal_violations),
            forbidden_field_hits=forbidden_hits,
            psi_by_feature=psi_by_feature,
            max_psi=round(max_psi, 6),
            drift_alert=drift_alert,
            overall_status=overall,
            slice_reports=slice_reports,
            diagnostics={
                "total_samples": len(samples),
                "slice_count": len(slice_reports),
                "psi_threshold": self._psi_alert_threshold,
            },
        )
