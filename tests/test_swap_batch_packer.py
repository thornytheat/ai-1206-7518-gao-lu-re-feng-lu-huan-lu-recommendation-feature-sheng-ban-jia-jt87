"""Unit tests for swap_batch_packer batch invariance and mask isolation."""

from __future__ import annotations

import unittest

from blast_stove_feats.swap_batch_packer import StoveSequenceSample, SwapBatchPacker


class TestSwapBatchPacker(unittest.TestCase):
    def setUp(self) -> None:
        self.packer = SwapBatchPacker(feature_dim=4)

    def test_batch1_equals_padded_batch8(self) -> None:
        samples = [
            StoveSequenceSample("S1", "BF2-S1", ((1.0, 2.0, 3.0, 4.0),)),
            StoveSequenceSample("S2", "BF2-S2", ((1.1, 2.1, 3.1, 4.1), (1.3, 2.3, 3.3, 4.3))),
            StoveSequenceSample(
                "S3",
                "BF2-S3",
                ((0.5, 1.5, 2.5, 3.5), (0.7, 1.7, 2.7, 3.7), (0.9, 1.9, 2.9, 3.9), (1.1, 2.1, 3.1, 4.1)),
            ),
            StoveSequenceSample("S4", "BF2-S4", ((2.0, 1.0, 0.5, -0.5), (1.8, 0.9, 0.4, -0.4), (1.6, 0.8, 0.3, -0.3))),
            StoveSequenceSample(
                "S5",
                "BF3-S1",
                (
                    (1.2, 0.8, 0.2, 0.1),
                    (1.4, 0.9, 0.3, 0.2),
                    (1.6, 1.0, 0.4, 0.3),
                    (1.8, 1.1, 0.5, 0.4),
                    (2.0, 1.2, 0.6, 0.5),
                    (2.2, 1.3, 0.7, 0.6),
                ),
            ),
            StoveSequenceSample("S6", "BF3-S2", ((0.0, 0.0, 0.0, 0.0), (0.2, 0.4, 0.6, 0.8))),
            StoveSequenceSample("S7", "BF3-S3", ((-1.0, -0.5, 0.5, 1.0),)),
            StoveSequenceSample(
                "S8",
                "BF3-S4",
                ((0.9, 1.1, 1.3, 1.5), (1.0, 1.2, 1.4, 1.6), (1.1, 1.3, 1.5, 1.7), (1.2, 1.4, 1.6, 1.8)),
            ),
        ]
        verdict = self.packer.verify_batch_invariance(samples, poison_pad_value=1e9)
        self.assertTrue(verdict["invariant"])
        self.assertEqual(verdict["batch_size"], 8)
        self.assertEqual(verdict["max_len"], 6)
        self.assertLess(verdict["max_abs_diff"], 1e-9)
        self.assertEqual(verdict["digest_mismatches"], [])

    def test_poison_in_explicit_masked_slots_ignored(self) -> None:
        s_clean = StoveSequenceSample(
            "SC",
            "BF2-S1",
            ((1.0, 2.0, 3.0, 4.0), (2.0, 4.0, 6.0, 8.0)),
            valid_mask=(1, 1),
        )
        s_poison = StoveSequenceSample(
            "SC",
            "BF2-S1",
            ((1.0, 2.0, 3.0, 4.0), (999999.0, -999999.0, float("nan"), float("inf")), (2.0, 4.0, 6.0, 8.0)),
            valid_mask=(1, 0, 1),
        )
        b1 = self.packer.pack_batch([s_clean])
        b2 = self.packer.pack_batch([s_poison])
        self.assertEqual(b1.frames[0].masked_mean, b2.frames[0].masked_mean)
        self.assertEqual(b1.frames[0].masked_last, b2.frames[0].masked_last)
        self.assertEqual(b1.frames[0].masked_slope, b2.frames[0].masked_slope)
        self.assertEqual(b1.frames[0].frame_digest, b2.frames[0].frame_digest)

    def test_all_masked_or_empty_ticks_safe_zeros(self) -> None:
        empty_sample = StoveSequenceSample("E1", "BF2-S1", ())
        all_zero_mask = StoveSequenceSample("E2", "BF2-S2", ((5.0, 5.0, 5.0, 5.0),), valid_mask=(0,))
        batch = self.packer.pack_batch([empty_sample, all_zero_mask], force_max_len=3)
        self.assertEqual(batch.frames[0].valid_steps, 0)
        self.assertEqual(batch.frames[0].masked_mean, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(batch.frames[1].valid_steps, 0)
        self.assertEqual(batch.frames[1].masked_l2, 0.0)

    def test_linear_slope_and_last_step_exact(self) -> None:
        sample = StoveSequenceSample(
            "SLOPE",
            "BF2-S2",
            ((10.0, 0.0, 1.0, 2.0), (12.0, 0.0, 2.0, 4.0), (14.0, 0.0, 3.0, 6.0)),
        )
        batch = self.packer.pack_batch([sample])
        frame = batch.frames[0]
        self.assertEqual(frame.masked_last, (14.0, 0.0, 3.0, 6.0))
        self.assertEqual(frame.masked_slope, (2.0, 0.0, 1.0, 2.0))

    def test_mismatched_mask_length_raises(self) -> None:
        bad = StoveSequenceSample("BAD", "BF2-S1", ((1.0, 2.0, 3.0, 4.0),), valid_mask=(1, 0))
        with self.assertRaises(ValueError):
            self.packer.pack_batch([bad])

    def test_empty_batch_returns_zero_metadata(self) -> None:
        empty = self.packer.pack_batch([])
        self.assertEqual(empty.batch_size, 0)
        self.assertEqual(empty.frames, ())
        verdict = self.packer.verify_batch_invariance([])
        self.assertTrue(verdict["invariant"])


if __name__ == "__main__":
    unittest.main()
