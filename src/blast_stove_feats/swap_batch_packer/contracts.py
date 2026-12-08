"""Batch-invariant swap feature frame packing contracts."""

from __future__ import annotations

from dataclasses import dataclass, field


DEFAULT_FRAME_DIM: int = 4
BATCH_INVARIANCE_TOL: float = 1e-9


@dataclass(frozen=True)
class StoveSequenceSample:
    """Variable-length sequence of stove telemetry feature vectors."""

    sample_id: str
    stove_id: str
    ticks: tuple[tuple[float, ...], ...]
    valid_mask: tuple[int, ...] | None = None

    def normalized_mask(self) -> tuple[int, ...]:
        if self.valid_mask is not None:
            if len(self.valid_mask) != len(self.ticks):
                raise ValueError(
                    f"Sample {self.sample_id}: mask len {len(self.valid_mask)} != ticks len {len(self.ticks)}"
                )
            return tuple(1 if int(m) > 0 else 0 for m in self.valid_mask)
        return tuple(1 for _ in self.ticks)


@dataclass(frozen=True)
class PackedStoveFrame:
    """Batch-invariant summary frame for a single stove sequence."""

    sample_id: str
    stove_id: str
    valid_steps: int
    padded_steps: int
    masked_mean: tuple[float, ...]
    masked_last: tuple[float, ...]
    masked_slope: tuple[float, ...]
    masked_l2: float
    frame_digest: str


@dataclass(frozen=True)
class PackedFeatureBatch:
    """Padded 3D tensor (B, L_max, D) with explicit mask matrix and invariant per-sample frames."""

    batch_size: int
    max_len: int
    feature_dim: int
    padded_tensor: tuple[tuple[tuple[float, ...], ...], ...]
    mask_matrix: tuple[tuple[int, ...], ...]
    frames: tuple[PackedStoveFrame, ...]
    diagnostics: dict[str, int] = field(default_factory=dict)
