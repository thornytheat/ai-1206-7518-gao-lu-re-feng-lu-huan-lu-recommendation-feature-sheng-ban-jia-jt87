"""Thermocouple 3-tier outage fallback and OOD free-energy contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class FallbackTier(str, Enum):
    """Priority tiers for thermocouple and pressure sensor resolution."""

    LIVE_SENSOR = "LIVE_SENSOR"
    ADJACENT_PROXY = "ADJACENT_PROXY"
    STOVE_BASELINE = "STOVE_BASELINE"


TIER_CONFIDENCE_WEIGHTS: dict[FallbackTier, float] = {
    FallbackTier.LIVE_SENSOR: 1.0,
    FallbackTier.ADJACENT_PROXY: 0.78,
    FallbackTier.STOVE_BASELINE: 0.52,
}

PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "dome_temp_c": (200.0, 1650.0),
    "checker_upper_c": (150.0, 1550.0),
    "checker_lower_c": (40.0, 680.0),
    "blast_pressure_kpa": (20.0, 650.0),
    "blast_flow_km3h": (10.0, 480.0),
}

CRITICAL_CHANNELS: tuple[str, ...] = (
    "dome_temp_c",
    "checker_upper_c",
    "checker_lower_c",
    "blast_pressure_kpa",
)

DEFAULT_PROXY_COUPLING: dict[str, float] = {
    "dome_from_adjacent_alpha": 0.985,
    "dome_from_adjacent_beta": 18.0,
    "checker_upper_from_tuyere_alpha": 0.91,
    "checker_upper_from_tuyere_beta": 65.0,
    "checker_lower_from_dome_alpha": 0.24,
    "checker_lower_from_dome_beta": -22.0,
    "pressure_from_flow_alpha": 1.18,
    "pressure_from_flow_beta": 42.0,
}

DEFAULT_PHASE_BASELINES: dict[str, dict[str, float]] = {
    "ON_GAS": {
        "dome_temp_c": 1310.0,
        "checker_upper_c": 1195.0,
        "checker_lower_c": 290.0,
        "blast_pressure_kpa": 398.0,
        "blast_flow_km3h": 300.0,
    },
    "BOTTLED": {
        "dome_temp_c": 1350.0,
        "checker_upper_c": 1245.0,
        "checker_lower_c": 332.0,
        "blast_pressure_kpa": 410.0,
        "blast_flow_km3h": 312.0,
    },
    "ON_BLAST": {
        "dome_temp_c": 1260.0,
        "checker_upper_c": 1140.0,
        "checker_lower_c": 242.0,
        "blast_pressure_kpa": 408.0,
        "blast_flow_km3h": 316.0,
    },
}


@dataclass(frozen=True)
class ChannelResolution:
    """Resolution provenance for a single thermocouple or pressure channel."""

    channel: str
    value: float
    tier: FallbackTier
    confidence_weight: float
    source_detail: str
    outage_detected: bool


@dataclass(frozen=True)
class OutageFallbackDecision:
    """Complete 3-tier fallback, calibration, and OOD anomaly assessment."""

    furnace_id: str
    stove_id: str
    phase: str
    resolved_values: dict[str, float]
    channel_details: dict[str, ChannelResolution]
    effective_confidence: float
    raw_logits: tuple[float, float]
    calibrated_swap_prob: float
    uncalibrated_swap_prob: float
    free_energy: float
    z_norm_distance: float
    ood_rejected: bool
    reason_codes: tuple[str, ...]
    config_hash: str
    cache_hit: bool = False
    diagnostics: dict[str, float] = field(default_factory=dict)
