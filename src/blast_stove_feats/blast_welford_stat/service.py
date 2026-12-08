"""Single-pass Welford variance/z-score scaler stable under 1e5 offsets and constant rows."""

from __future__ import annotations

from decimal import Decimal, getcontext
import math
from typing import Any, Mapping, Sequence

from .contracts import (
    DEFAULT_WELFORD_EPS,
    TRACKED_STREAM_FEATURES,
    WelfordChannelState,
    WelfordNormalizedFrame,
)


def _is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def welford_update_one(state: WelfordChannelState, value: float) -> WelfordChannelState:
    """Update mean and M2 with a single sample using Welford's recurrence."""
    x = float(value)
    state.count += 1
    delta = x - state.mean
    state.mean += delta / float(state.count)
    delta2 = x - state.mean
    state.m2 += delta * delta2
    if state.min_value is None or x < state.min_value:
        state.min_value = x
    if state.max_value is None or x > state.max_value:
        state.max_value = x
    return state


def welford_merge(left: WelfordChannelState, right: WelfordChannelState) -> WelfordChannelState:
    """Merge two disjoint Welford accumulators without scanning raw samples again."""
    if left.feature_name != right.feature_name:
        raise ValueError(f"Cannot merge mismatched channels: {left.feature_name} vs {right.feature_name}")
    if right.count == 0:
        return WelfordChannelState(
            feature_name=left.feature_name,
            count=left.count,
            mean=left.mean,
            m2=left.m2,
            min_value=left.min_value,
            max_value=left.max_value,
        )
    if left.count == 0:
        return WelfordChannelState(
            feature_name=right.feature_name,
            count=right.count,
            mean=right.mean,
            m2=right.m2,
            min_value=right.min_value,
            max_value=right.max_value,
        )
    total = left.count + right.count
    delta = right.mean - left.mean
    combined_mean = left.mean + delta * (float(right.count) / float(total))
    combined_m2 = left.m2 + right.m2 + (delta * delta) * (float(left.count) * float(right.count) / float(total))
    min_val = min(v for v in (left.min_value, right.min_value) if v is not None)
    max_val = max(v for v in (left.max_value, right.max_value) if v is not None)
    return WelfordChannelState(
        feature_name=left.feature_name,
        count=total,
        mean=combined_mean,
        m2=combined_m2,
        min_value=min_val,
        max_value=max_val,
    )


def decimal_reference_stats(values: Sequence[float], eps: float = DEFAULT_WELFORD_EPS) -> tuple[float, float, float]:
    """Compute 50-digit Decimal oracle mean, population variance, and regularized std."""
    if not values:
        return 0.0, 0.0, math.sqrt(eps)
    getcontext().prec = 50
    dec_vals = [Decimal(str(v)) for v in values]
    n = Decimal(len(dec_vals))
    mean_d = sum(dec_vals) / n
    var_d = sum((x - mean_d) ** 2 for x in dec_vals) / n
    std_d = (var_d + Decimal(str(eps))).sqrt()
    return float(mean_d), float(var_d), float(std_d)


class BlastWelfordScaler:
    """Frozen-inference Welford normalizer for dome temperature and blast pressure streams."""

    def __init__(
        self,
        features: tuple[str, ...] = TRACKED_STREAM_FEATURES,
        eps: float = DEFAULT_WELFORD_EPS,
    ) -> None:
        if eps <= 0.0:
            raise ValueError(f"eps must be strictly positive, got {eps}")
        self._features = tuple(features)
        self._eps = float(eps)
        self._states: dict[str, WelfordChannelState] = {
            name: WelfordChannelState(feature_name=name) for name in self._features
        }
        self._frozen: bool = False

    @property
    def eps(self) -> float:
        return self._eps

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def fit(self, records: Sequence[Mapping[str, Any]], freeze: bool = True) -> dict[str, dict[str, float | int | str | None]]:
        """Fit channel mean/variance in one pass and optionally lock stats for inference."""
        fresh = {name: WelfordChannelState(feature_name=name) for name in self._features}
        for row in records:
            for name in self._features:
                val = row.get(name)
                if _is_valid_number(val):
                    welford_update_one(fresh[name], float(val))
        self._states = fresh
        self._frozen = freeze
        return self.export_states()

    def update_one(self, record: Mapping[str, Any]) -> None:
        """Incrementally update accumulators if scaler is not frozen."""
        if self._frozen:
            raise RuntimeError("Cannot mutate Welford scaler after inference freeze")
        for name in self._features:
            val = record.get(name)
            if _is_valid_number(val):
                welford_update_one(self._states[name], float(val))

    def export_states(self) -> dict[str, dict[str, float | int | str | None]]:
        return {name: state.snapshot(eps=self._eps) for name, state in self._states.items()}

    def transform(self, record: Mapping[str, Any], stove_id: str = "BF2-S1") -> WelfordNormalizedFrame:
        """Normalize one record using locked baseline mean and sqrt(var + eps)."""
        z_scores: dict[str, float] = {}
        constant_channels: list[str] = []
        missing_channels: list[str] = []
        channel_means: dict[str, float] = {}
        channel_stds: dict[str, float] = {}

        sq_sum = 0.0
        min_count = min((s.count for s in self._states.values()), default=0)
        for name in self._features:
            state = self._states[name]
            var = state.variance(ddof=0)
            denom = math.sqrt(max(0.0, var) + self._eps)
            channel_means[name] = round(state.mean, 8)
            channel_stds[name] = round(denom, 10)
            if state.count > 0 and var <= 1e-15:
                constant_channels.append(name)

            raw_val = record.get(name)
            if not _is_valid_number(raw_val) or state.count == 0:
                missing_channels.append(name)
                z_val = 0.0
            else:
                z_val = (float(raw_val) - state.mean) / denom
                if not math.isfinite(z_val):
                    z_val = 0.0
            z_scores[name] = round(z_val, 8)
            sq_sum += z_val * z_val

        return WelfordNormalizedFrame(
            stove_id=stove_id,
            z_scores=z_scores,
            constant_channels=tuple(constant_channels),
            missing_channels=tuple(missing_channels),
            l2_norm=round(math.sqrt(sq_sum), 8),
            eps=self._eps,
            fitted_sample_count=min_count,
            channel_means=channel_means,
            channel_stds=channel_stds,
        )
