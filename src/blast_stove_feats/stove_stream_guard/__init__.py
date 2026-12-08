"""Public facade for causal stove stream guard."""

from .contracts import (
    CAUSAL_HORIZONS_SEC,
    FORBIDDEN_FUTURE_FIELDS,
    CausalGuardReport,
    CausalTimestampError,
    CausalWindowStats,
    StreamTick,
    parse_utc_epoch,
)
from .service import StoveStreamGuard

__all__ = [
    "CAUSAL_HORIZONS_SEC",
    "FORBIDDEN_FUTURE_FIELDS",
    "CausalGuardReport",
    "CausalTimestampError",
    "CausalWindowStats",
    "StreamTick",
    "StoveStreamGuard",
    "parse_utc_epoch",
]
