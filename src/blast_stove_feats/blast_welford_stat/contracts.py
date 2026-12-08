"""Welford online blast telemetry statistics contracts."""

from __future__ import annotations

from dataclasses import dataclass, field


DEFAULT_WELFORD_EPS: float = 1e-8

TRACKED_STREAM_FEATURES: tuple[str, ...] = (
    "dome_temp_c",
    "checker_upper_c",
    "checker_lower_c",
    "blast_pressure_kpa",
    "blast_flow_km3h",
)


@dataclass
class WelfordChannelState:
    """Mutable single-pass Welford accumulator state for one telemetry feature."""

    feature_name: str
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    min_value: float | None = None
    max_value: float | None = None

    def variance(self, ddof: int = 0) -> float:
        if self.count <= ddof:
            return 0.0
        raw = self.m2 / float(self.count - ddof)
        return max(0.0, raw)

    def std(self, eps: float = DEFAULT_WELFORD_EPS, ddof: int = 0) -> float:
        import math

        return math.sqrt(self.variance(ddof=ddof) + eps)

    def snapshot(self, eps: float = DEFAULT_WELFORD_EPS) -> dict[str, float | int | str | None]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": round(self.mean, 8),
            "m2": round(self.m2, 8),
            "variance": round(self.variance(), 10),
            "std": round(self.std(eps=eps), 10),
            "min_value": self.min_value,
            "max_value": self.max_value,
        }


@dataclass(frozen=True)
class WelfordNormalizedFrame:
    """Normalized stove feature frame produced using frozen Welford statistics."""

    stove_id: str
    z_scores: dict[str, float]
    constant_channels: tuple[str, ...]
    missing_channels: tuple[str, ...]
    l2_norm: float
    eps: float
    fitted_sample_count: int
    channel_means: dict[str, float] = field(default_factory=dict)
    channel_stds: dict[str, float] = field(default_factory=dict)
