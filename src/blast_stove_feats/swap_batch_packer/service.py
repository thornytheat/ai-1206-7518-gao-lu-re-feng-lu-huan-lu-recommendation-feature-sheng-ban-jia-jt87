"""Batch-invariant feature frame packer guaranteeing batch=1 equals padded batch=8."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from .contracts import (
    BATCH_INVARIANCE_TOL,
    DEFAULT_FRAME_DIM,
    PackedFeatureBatch,
    PackedStoveFrame,
    StoveSequenceSample,
)


def _coerce_sample(item: StoveSequenceSample | Mapping[str, Any]) -> StoveSequenceSample:
    if isinstance(item, StoveSequenceSample):
        return item
    sample_id = str(item.get("sample_id") or "sample-0")
    stove_id = str(item.get("stove_id") or "BF2-S1")
    raw_ticks = item.get("ticks") or []
    ticks = tuple(tuple(float(v) for v in row) for row in raw_ticks)
    raw_mask = item.get("valid_mask")
    mask = tuple(int(m) for m in raw_mask) if raw_mask is not None else None
    return StoveSequenceSample(sample_id=sample_id, stove_id=stove_id, ticks=ticks, valid_mask=mask)


def _sanitize_feature_vec(vec: Sequence[float], dim: int) -> tuple[float, ...]:
    if len(vec) != dim:
        raise ValueError(f"Expected feature vector dim {dim}, got {len(vec)}")
    return tuple(float(v) if math.isfinite(float(v)) else 0.0 for v in vec)


class SwapBatchPacker:
    """Packs mixed-length stove sequences into padded batches with zero cross-sample contamination."""

    def __init__(self, feature_dim: int = DEFAULT_FRAME_DIM, pad_fill_value: float = 0.0) -> None:
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}")
        self._feature_dim = int(feature_dim)
        self._pad_fill_value = float(pad_fill_value)

    def _summarize_row(
        self,
        sample_id: str,
        stove_id: str,
        padded_rows: tuple[tuple[float, ...], ...],
        mask_row: tuple[int, ...],
        dim: int,
    ) -> PackedStoveFrame:
        # Strictly filter to mask==1 indices so arbitrary poison values in padded slots are ignored
        valid_indices = [idx for idx, flag in enumerate(mask_row) if flag == 1]
        valid_steps = len(valid_indices)
        padded_steps = len(mask_row) - valid_steps

        if valid_steps == 0:
            zeros = tuple(0.0 for _ in range(dim))
            digest = hashlib.sha256(f"{sample_id}:empty:{dim}".encode("utf-8")).hexdigest()[:16]
            return PackedStoveFrame(
                sample_id=sample_id,
                stove_id=stove_id,
                valid_steps=0,
                padded_steps=padded_steps,
                masked_mean=zeros,
                masked_last=zeros,
                masked_slope=zeros,
                masked_l2=0.0,
                frame_digest=digest,
            )

        means: list[float] = []
        lasts: list[float] = []
        slopes: list[float] = []

        last_idx = valid_indices[-1]
        for d in range(dim):
            vals = [padded_rows[idx][d] for idx in valid_indices]
            mean_d = sum(vals) / float(valid_steps)
            means.append(round(mean_d, 10))
            lasts.append(round(padded_rows[last_idx][d], 10))
            if valid_steps >= 2:
                xs = list(range(valid_steps))
                mean_x = float(valid_steps - 1) / 2.0
                denom = sum((float(x) - mean_x) ** 2 for x in xs)
                numer = sum((float(x) - mean_x) * (v - mean_d) for x, v in zip(xs, vals))
                slopes.append(round(numer / denom, 10) if denom > 1e-12 else 0.0)
            else:
                slopes.append(0.0)

        l2 = math.sqrt(sum(m * m for m in means))
        digest_payload = json.dumps(
            {
                "sample_id": sample_id,
                "stove_id": stove_id,
                "valid_steps": valid_steps,
                "masked_mean": means,
                "masked_last": lasts,
                "masked_slope": slopes,
            },
            sort_keys=True,
        )
        frame_digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:16]
        return PackedStoveFrame(
            sample_id=sample_id,
            stove_id=stove_id,
            valid_steps=valid_steps,
            padded_steps=padded_steps,
            masked_mean=tuple(means),
            masked_last=tuple(lasts),
            masked_slope=tuple(slopes),
            masked_l2=round(l2, 10),
            frame_digest=frame_digest,
        )

    def pack_batch(
        self,
        samples: Sequence[StoveSequenceSample | Mapping[str, Any]],
        force_max_len: int | None = None,
        poison_pad_value: float | None = None,
    ) -> PackedFeatureBatch:
        """Pack samples into (B, L_max, D) padded tensor and compute per-sample masked frames."""
        coerced = [_coerce_sample(item) for item in samples]
        if not coerced:
            return PackedFeatureBatch(
                batch_size=0,
                max_len=0,
                feature_dim=self._feature_dim,
                padded_tensor=(),
                mask_matrix=(),
                frames=(),
                diagnostics={"total_valid_steps": 0, "total_padded_steps": 0},
            )

        inferred_dim = self._feature_dim
        for sample in coerced:
            if sample.ticks:
                inferred_dim = len(sample.ticks[0])
                break

        natural_max = max((len(s.ticks) for s in coerced), default=0)
        max_len = max(natural_max, int(force_max_len)) if force_max_len is not None else natural_max
        fill_val = float(poison_pad_value) if poison_pad_value is not None else self._pad_fill_value
        pad_vec = tuple(fill_val for _ in range(inferred_dim))

        padded_tensor: list[tuple[tuple[float, ...], ...]] = []
        mask_matrix: list[tuple[int, ...]] = []
        frames: list[PackedStoveFrame] = []
        total_valid = 0
        total_padded = 0

        for sample in coerced:
            base_mask = sample.normalized_mask()
            rows: list[tuple[float, ...]] = []
            mask_row: list[int] = []
            for idx, raw_vec in enumerate(sample.ticks):
                if base_mask[idx] == 1:
                    rows.append(_sanitize_feature_vec(raw_vec, inferred_dim))
                else:
                    # Masked-out input slot may carry arbitrary values; keep verbatim or pad_vec
                    rows.append(tuple(float(v) for v in raw_vec) if len(raw_vec) == inferred_dim else pad_vec)
                mask_row.append(base_mask[idx])

            while len(rows) < max_len:
                rows.append(pad_vec)
                mask_row.append(0)

            t_rows = tuple(rows)
            t_mask = tuple(mask_row)
            frame = self._summarize_row(sample.sample_id, sample.stove_id, t_rows, t_mask, inferred_dim)
            padded_tensor.append(t_rows)
            mask_matrix.append(t_mask)
            frames.append(frame)
            total_valid += frame.valid_steps
            total_padded += frame.padded_steps

        return PackedFeatureBatch(
            batch_size=len(coerced),
            max_len=max_len,
            feature_dim=inferred_dim,
            padded_tensor=tuple(padded_tensor),
            mask_matrix=tuple(mask_matrix),
            frames=tuple(frames),
            diagnostics={"total_valid_steps": total_valid, "total_padded_steps": total_padded},
        )

    def verify_batch_invariance(
        self,
        samples: Sequence[StoveSequenceSample | Mapping[str, Any]],
        poison_pad_value: float = 999999.0,
        tol: float = BATCH_INVARIANCE_TOL,
    ) -> dict[str, Any]:
        """Verify each sample packed as batch=1 matches mixed-length padded batch=N within tol."""
        coerced = [_coerce_sample(item) for item in samples]
        if not coerced:
            return {"invariant": True, "batch_size": 0, "max_abs_diff": 0.0}

        batched = self.pack_batch(coerced, poison_pad_value=poison_pad_value)
        max_diff = 0.0
        digest_mismatches: list[str] = []

        for idx, sample in enumerate(coerced):
            single = self.pack_batch([sample])
            f_single = single.frames[0]
            f_batch = batched.frames[idx]
            if f_single.frame_digest != f_batch.frame_digest:
                digest_mismatches.append(sample.sample_id)
            for a, b in zip(f_single.masked_mean, f_batch.masked_mean):
                max_diff = max(max_diff, abs(a - b))
            for a, b in zip(f_single.masked_last, f_batch.masked_last):
                max_diff = max(max_diff, abs(a - b))
            for a, b in zip(f_single.masked_slope, f_batch.masked_slope):
                max_diff = max(max_diff, abs(a - b))
            max_diff = max(max_diff, abs(f_single.masked_l2 - f_batch.masked_l2))

        return {
            "invariant": max_diff <= tol and not digest_mismatches,
            "batch_size": len(coerced),
            "max_len": batched.max_len,
            "max_abs_diff": max_diff,
            "tolerance": tol,
            "digest_mismatches": digest_mismatches,
        }
