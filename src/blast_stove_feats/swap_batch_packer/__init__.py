"""Public facade for batch-invariant swap feature frame packing."""

from .contracts import (
    BATCH_INVARIANCE_TOL,
    DEFAULT_FRAME_DIM,
    PackedFeatureBatch,
    PackedStoveFrame,
    StoveSequenceSample,
)
from .service import SwapBatchPacker

__all__ = [
    "BATCH_INVARIANCE_TOL",
    "DEFAULT_FRAME_DIM",
    "PackedFeatureBatch",
    "PackedStoveFrame",
    "StoveSequenceSample",
    "SwapBatchPacker",
]
