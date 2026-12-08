"""Public facade for thermocouple outage fallback and OOD anomaly rejection."""

from .contracts import (
    CRITICAL_CHANNELS,
    DEFAULT_PHASE_BASELINES,
    DEFAULT_PROXY_COUPLING,
    PHYSICAL_BOUNDS,
    TIER_CONFIDENCE_WEIGHTS,
    ChannelResolution,
    FallbackTier,
    OutageFallbackDecision,
)
from .service import ThermoOutageResolver, get_default_resolver, invalidate_outage_cache

__all__ = [
    "CRITICAL_CHANNELS",
    "DEFAULT_PHASE_BASELINES",
    "DEFAULT_PROXY_COUPLING",
    "PHYSICAL_BOUNDS",
    "TIER_CONFIDENCE_WEIGHTS",
    "ChannelResolution",
    "FallbackTier",
    "OutageFallbackDecision",
    "ThermoOutageResolver",
    "get_default_resolver",
    "invalidate_outage_cache",
]
