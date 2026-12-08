"""Unit tests for blast_welford_stat online variance stability and constant rows."""

from __future__ import annotations

import math
import unittest

from blast_stove_feats.blast_welford_stat import (
    BlastWelfordScaler,
    WelfordChannelState,
    decimal_reference_stats,
    welford_merge,
    welford_update_one,
)


class TestBlastWelfordStat(unittest.TestCase):
    def test_large_offset_and_zero_variance_constant_rows(self) -> None:
        # 1e5 offset with 1e-3 perturbations + constant blast_pressure_kpa channel
        records = [
            {
                "dome_temp_c": 100000.001,
                "checker_upper_c": 1240.0,
                "checker_lower_c": 325.0,
                "blast_pressure_kpa": 408.0,
                "blast_flow_km3h": 310.0,
            },
            {
                "dome_temp_c": 100000.003,
                "checker_upper_c": 1244.0,
                "checker_lower_c": 327.0,
                "blast_pressure_kpa": 408.0,
                "blast_flow_km3h": 312.0,
            },
            {
                "dome_temp_c": 100000.005,
                "checker_upper_c": 1248.0,
                "checker_lower_c": 329.0,
                "blast_pressure_kpa": 408.0,
                "blast_flow_km3h": 314.0,
            },
        ]
        scaler = BlastWelfordScaler(eps=1e-8)
        stats = scaler.fit(records, freeze=True)
        ref_mean, ref_var, ref_std = decimal_reference_stats([r["dome_temp_c"] for r in records], eps=1e-8)
        self.assertLess(abs(stats["dome_temp_c"]["mean"] - ref_mean), 1e-8)
        self.assertLess(abs(stats["dome_temp_c"]["variance"] - ref_var), 1e-8)
        self.assertLess(abs(stats["dome_temp_c"]["std"] - ref_std), 1e-8)

        frame = scaler.transform(records[1], stove_id="BF2-S1")
        self.assertIn("blast_pressure_kpa", frame.constant_channels)
        self.assertEqual(frame.z_scores["blast_pressure_kpa"], 0.0)
        self.assertTrue(all(math.isfinite(v) for v in frame.z_scores.values()))

    def test_parallel_welford_merge_matches_single_pass(self) -> None:
        vals = [1310.5, 1322.0, 1345.2, 1351.8, 1298.4, 1333.1, 1340.0]
        full = WelfordChannelState("dome_temp_c")
        for v in vals:
            welford_update_one(full, v)

        left = WelfordChannelState("dome_temp_c")
        right = WelfordChannelState("dome_temp_c")
        for v in vals[:3]:
            welford_update_one(left, v)
        for v in vals[3:]:
            welford_update_one(right, v)

        merged = welford_merge(left, right)
        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(merged.mean, full.mean, places=10)
        self.assertAlmostEqual(merged.variance(), full.variance(), places=10)

    def test_frozen_scaler_blocks_incremental_mutation(self) -> None:
        scaler = BlastWelfordScaler()
        scaler.fit([{"dome_temp_c": 1340.0, "blast_pressure_kpa": 408.0}], freeze=True)
        with self.assertRaises(RuntimeError):
            scaler.update_one({"dome_temp_c": 1350.0})

    def test_missing_and_nonfinite_inputs_produce_finite_zero_z(self) -> None:
        scaler = BlastWelfordScaler()
        scaler.fit(
            [
                {"dome_temp_c": 1340.0, "checker_upper_c": 1240.0, "checker_lower_c": 325.0, "blast_pressure_kpa": 408.0, "blast_flow_km3h": 310.0},
                {"dome_temp_c": 1350.0, "checker_upper_c": 1250.0, "checker_lower_c": 335.0, "blast_pressure_kpa": 412.0, "blast_flow_km3h": 314.0},
            ],
            freeze=True,
        )
        frame = scaler.transform({"dome_temp_c": float("nan"), "blast_pressure_kpa": None}, stove_id="BF2-S3")
        self.assertIn("dome_temp_c", frame.missing_channels)
        self.assertIn("blast_pressure_kpa", frame.missing_channels)
        self.assertEqual(frame.z_scores["dome_temp_c"], 0.0)
        self.assertTrue(math.isfinite(frame.l2_norm))

    def test_unfitted_scaler_transform_safe(self) -> None:
        scaler = BlastWelfordScaler()
        frame = scaler.transform({"dome_temp_c": 1350.0}, stove_id="BF2-S4")
        self.assertEqual(frame.fitted_sample_count, 0)
        self.assertEqual(frame.z_scores["dome_temp_c"], 0.0)

    def test_invalid_eps_or_mismatched_merge_raises(self) -> None:
        with self.assertRaises(ValueError):
            BlastWelfordScaler(eps=0.0)
        with self.assertRaises(ValueError):
            welford_merge(WelfordChannelState("dome_temp_c"), WelfordChannelState("blast_pressure_kpa"))


if __name__ == "__main__":
    unittest.main()
